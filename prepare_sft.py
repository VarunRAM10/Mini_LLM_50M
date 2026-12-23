"""Stream instruction data and build right-padded, assistant-only training rows."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BASE = ROOT / "checkpoints" / "best"
SOURCES = {
    "tinystories_instruct": ("roneneldan/TinyStoriesInstruct", "train", "validation"),
    "everyday_chat": ("HuggingFaceTB/everyday-conversations-llama3.1-2k", "train_sft", "test_sft"),
}


def chat_prompt(instruction):
    return f"User: {instruction.strip()}\nAssistant:"


def records(rows):
    """HF text rows are lines. A separator can also occur inside a row."""
    lines = []
    for row in rows:
        for i, part in enumerate((row["text"] or "").split("<|endoftext|>")):
            if i:
                if lines:
                    yield "\n".join(lines)
                lines = []
            lines.append(part)
    if lines:
        yield "\n".join(lines)


def story_pair(record, index):
    parts = re.split(r"(?im)^[ \t]*Story:", record, maxsplit=1)
    if len(parts) != 2 or not parts[1].strip():
        return None
    fields = {}
    for line in parts[0].splitlines():
        key, _, value = line.partition(":")
        if value.strip():
            fields[key.strip().lower()] = value.strip()
    options = []
    for key, prefix in [
        ("summary", "Write a story about the following: "),
        ("words", "Write a short story using the words: "),
        ("random sentence", "Tell a story that includes this sentence: "),
        ("features", "Write a children's story with these features: "),
    ]:
        if key in fields:
            options.append(prefix + fields[key])
    if not options:
        options.append("Tell me a short story.")
    return options[index % len(options)], parts[1].strip()


def conversations(rows, source):
    if source == "tinystories_instruct":
        for i, record in enumerate(records(rows)):
            pair = story_pair(record, i)
            if pair:
                yield [pair]
        return
    for row in rows:
        messages = list(row["messages"])
        if messages and messages[0]["role"] == "system":
            messages = messages[1:]
        pairs = []
        for user, reply in zip(messages[::2], messages[1::2]):
            if (user["role"], reply["role"]) != ("user", "assistant"):
                break
            pairs.append((user["content"], reply["content"]))
        if pairs:
            yield pairs


def encode_example(tok, pairs, limit):
    ids, mask = [], []
    eos, pad = (tok.token_to_id(s) for s in ("<|eos|>", "<|pad|>"))
    for user, reply in pairs:
        if not user or not reply or not user.strip() or not reply.strip():
            break
        if any(t in user or t in reply for t in ("<|bos|>", "<|eos|>", "<|pad|>")):
            break
        # The response owns its leading space, exactly as in byte-level BPE.
        prompt = ("\n" if ids else "") + chat_prompt(user)
        prefix = tok.encode(prompt, add_special_tokens=False).ids
        target = tok.encode(" " + reply.strip(), add_special_tokens=False).ids + [eos]
        if len(ids) + len(prefix) + len(target) > limit:
            break  # Never label a cut-off answer as complete.
        ids.extend(prefix + target)
        mask.extend([0] * len(prefix) + [1] * len(target))
    if not ids:
        return None
    padding = limit - len(ids)
    return ids + [pad] * padding, mask + [0] * padding


def preview(tok, ids, mask):
    n = int(np.flatnonzero(mask)[-1]) + 1
    bounds = [0, *(np.flatnonzero(np.diff(mask[:n])) + 1), n]
    for lo, hi in zip(bounds, bounds[1:]):
        text = tok.decode(ids[lo:hi].tolist(), skip_special_tokens=False)
        print(f"[{mask[lo]}] {text!r}")
    print(f"[0] {len(ids) - n} padding tokens")


def build(tok, source, split, cap, limit, dest, digest):
    from datasets import load_dataset
    from tqdm import tqdm
    rows = load_dataset(SOURCES[source][0], split=split, streaming=True)
    ids = np.empty((cap, limit), dtype=np.uint16)
    masks = np.empty_like(ids, dtype=np.uint8)
    n = 0
    with tqdm(total=cap, desc=split, unit="example") as bar:
        for pairs in conversations(rows, source):
            row = encode_example(tok, pairs, limit)
            if row is None:
                continue
            ids[n], masks[n] = row
            n += 1
            bar.update()
            if n == cap:
                break
    if not n:
        raise ValueError(f"No complete examples fit {limit} tokens in {split}")
    preview(tok, ids[0], masks[0])
    np.savez(dest, input_ids=ids[:n], loss_mask=masks[:n], source=source,
             tokenizer_sha256=digest)
    print(f"{dest.name} — {n:,} examples")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=SOURCES, default="tinystories_instruct")
    p.add_argument("--max-train-examples", type=int, default=50000)
    p.add_argument("--max-val-examples", type=int, default=2000)
    p.add_argument("--base-checkpoint", type=Path, default=BASE)
    a = p.parse_args()
    if min(a.max_train_examples, a.max_val_examples) < 1:
        p.error("Example caps must be positive.")
    path = a.base_checkpoint / "train_state.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    limit = state.get("config", {}).get("max_seq_len", 512)
    file = DATA / "tokenizer.json"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    tok = Tokenizer.from_file(str(file))
    if (tok.get_vocab_size() != 8192 or state.get("tokenizer_sha256", digest) != digest
            or any(tok.token_to_id(s) is None for s in ("<|eos|>", "<|pad|>"))):
        p.error("Expected the original 8192-token tokenizer with EOS and PAD.")
    _, train, val = SOURCES[a.source]
    print("Mask preview: 0 = ignored, 1 = trained")
    for name, split, cap in [("train", train, a.max_train_examples), ("val", val, a.max_val_examples)]:
        build(tok, a.source, split, cap, limit, DATA / f"sft_{name}.npz", digest)


if __name__ == "__main__":
    main()
