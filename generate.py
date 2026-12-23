"""Shared completion and chat inference engine and streaming terminal client."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from threading import RLock

import mlx.core as mx
from tokenizers import Tokenizer

from prepare_sft import chat_prompt
from model import ModelConfig, TinyLLM

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"
TOKENIZER = ROOT / "data" / "tokenizer.json"
DTYPES = {"float32": mx.float32, "bfloat16": mx.bfloat16}
# Streamlit sessions share weights and MLX's global random seed.
DEVICE_LOCK = RLock()


@dataclass(frozen=True)
class Engine:
    model: TinyLLM
    tokenizer: Tokenizer
    path: Path
    step: int
    dtype: str
    mode: str = "base"


@dataclass
class Stats:
    prompt_tokens: int = 0
    truncated: int = 0
    generated: int = 0
    ttft: float | None = None
    elapsed: float = 0.0
    stop: str = ""

    @property
    def rate(self):
        return self.generated / self.elapsed if self.elapsed else 0.0


def checkpoints(root=None):
    """List only directly loadable snapshots, excluding temporary save folders."""
    root = CHECKPOINTS if root is None else root
    if not root.is_dir():
        return []
    dirs = [d for d in root.iterdir() if not d.name.startswith(".")
            and (d / "model.safetensors").is_file() and (d / "train_state.json").is_file()]
    return sorted(dirs, key=lambda d: ({"best": 0, "latest": 1}.get(d.name, 2), d.name))


def load_engine(checkpoint_dir=None, dtype=None):
    if checkpoint_dir is None:
        path = CHECKPOINTS / "best"
        if not path.is_dir():
            path = CHECKPOINTS / "latest"
    else:
        path = Path(checkpoint_dir).expanduser().resolve()
    state = json.loads((path / "train_state.json").read_text())
    cfg = ModelConfig(**state["config"])
    dtype = dtype or state.get("args", {}).get("dtype") or state.get("dtype") or "bfloat16"
    if dtype not in DTYPES:
        raise ValueError(f"Unsupported compute dtype: {dtype}")
    digest = state.get("tokenizer_sha256")
    if digest and hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() != digest:
        raise ValueError("Tokenizer differs from the one used for this checkpoint.")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    if tokenizer.get_vocab_size() != cfg.vocab_size or tokenizer.token_to_id("<|eos|>") is None:
        raise ValueError("Check tokenizer vocabulary size and EOS token.")
    with DEVICE_LOCK:
        model = TinyLLM(cfg)
        model.load_weights(str(path / "model.safetensors"), strict=True)
        model.set_dtype(DTYPES[dtype])
        model.eval()
        mx.eval(model.parameters())
    return Engine(model, tokenizer, path, state.get("step", 0), dtype, state.get("mode", "base"))


def sample(logits, history, temperature, top_k, top_p, repetition_penalty):
    """Penalize each seen ID once. Keep the token that crosses the nucleus cutoff."""
    scores = logits.astype(mx.float32)
    if repetition_penalty != 1.0:
        seen = mx.array(sorted(set(history)), dtype=mx.int32)
        old = scores[seen]
        scores[seen] = mx.where(old < 0, old * repetition_penalty, old / repetition_penalty)
    if temperature == 0:
        return mx.argmax(scores)
    scores = (scores - mx.max(scores)) / temperature
    if not top_k and top_p == 1:
        return mx.random.categorical(scores)
    order = mx.argsort(-scores)
    if top_k:
        order = order[:top_k]
    kept = scores[order]
    if top_p < 1:
        mass = mx.cumsum(mx.softmax(kept, axis=-1))
        before = mx.concatenate([mx.zeros((1,), dtype=mx.float32), mass[:-1]])
        kept = mx.where(before < top_p, kept, -float("inf"))
    return order[mx.random.categorical(kept)]


def stream_generate(engine, prompt, *, max_new_tokens=200, temperature=0.8,
                    top_k=40, top_p=0.9, repetition_penalty=1.1, seed=None,
                    use_cache=True, add_bos=False, stats=None, chat=None):
    """Yield continuation text only. Each call starts an independent context."""
    if max_new_tokens < 0 or top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("Use nonnegative token limits and 0 < top_p <= 1.")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Temperature must be finite and nonnegative.")
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError("Repetition penalty must be finite and positive.")
    if seed is not None and not 0 <= seed < 2**32:
        raise ValueError("Use a seed between 0 and 4294967295.")
    model, tok = engine.model, engine.tokenizer
    chat = engine.mode == "chat" if chat is None else chat
    if chat:
        prompt = chat_prompt(prompt)
    marker = "\nUser:"
    limit = model.cfg.max_seq_len
    eos = tok.token_to_id("<|eos|>")
    stats = stats if stats is not None else Stats()
    stats.generated, stats.ttft, stats.elapsed, stats.stop = 0, None, 0.0, ""
    with DEVICE_LOCK:
        start = time.perf_counter()
        if seed is not None:
            mx.random.seed(seed)
        ids = tok.encode(prompt, add_special_tokens=False).ids
        # Phase 1 appended EOS only. An explicit BOS is optional, never doubled.
        if add_bos:
            bos = tok.token_to_id("<|bos|>")
            if bos is None:
                raise ValueError("Tokenizer has no BOS token.")
            if not ids or ids[0] != bos:
                ids.insert(0, bos)
        if not ids:
            raise ValueError("Enter a story starter or use --bos.")
        if limit < 2:
            raise ValueError("Generation requires at least two context positions.")
        stats.truncated = max(0, len(ids) - (limit - 1))
        ids = ids[stats.truncated:]
        stats.prompt_tokens = len(ids)
        remaining = limit - len(ids)
        cache = model.make_cache() if use_cache else None
        generated, shown, text = [], "", ""
        try:
            for i in range(min(max_new_tokens, remaining)):
                # First call prefills all layers. Later calls append only the previous ID.
                inputs = ids[-1:] if use_cache and i else ids
                x = mx.array([inputs], dtype=mx.int32)
                logits = model(x, cache=cache)[0, -1, :]
                choice = sample(logits, ids, temperature, top_k, top_p, repetition_penalty)
                mx.eval(choice)
                if stats.ttft is None:
                    stats.ttft = time.perf_counter() - start
                token = int(choice.item())
                if token == eos:
                    stats.stop = "EOS"
                    break
                ids.append(token)
                generated.append(token)
                stats.generated += 1
                # A token can end halfway through a UTF-8 character. Wait until
                # the byte-level decoder can render the complete trailing character.
                text = tok.decode(generated, skip_special_tokens=True).rstrip("\ufffd")
                visible = text
                if chat:
                    if marker in text:
                        text = text.split(marker, 1)[0]
                        stats.stop = "next user"
                        break
                    # Hold back partial role markers even when split across tokens.
                    for size in range(len(marker) - 1, 0, -1):
                        if text.endswith(marker[:size]):
                            visible = text[:-size]
                            break
                if len(visible) > len(shown):
                    delta, shown = visible[len(shown):], visible
                    yield delta
            else:
                stats.stop = "context limit" if remaining <= max_new_tokens else "token limit"
            if len(text) > len(shown):
                yield text[len(shown):]
        finally:
            stats.elapsed = time.perf_counter() - start


def format_stats(s):
    first = f"{s.ttft * 1000:.0f} ms" if s.ttft is not None else "—"
    trim = f" · {s.truncated} prompt tokens trimmed" if s.truncated else ""
    return (f"TTFT {first} · {s.generated} generated tokens · {s.rate:.1f} tokens/s"
            f" · {s.stop}{trim}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, help="Default: checkpoints/best, then latest")
    parser.add_argument("--dtype", choices=DTYPES)
    parser.add_argument("--prompt", help="Omit for interactive mode")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-cache", dest="use_cache", action="store_false")
    parser.add_argument("--bos", dest="add_bos", action="store_true")
    parser.add_argument("--chat", action=argparse.BooleanOptionalAction, default=None,
                        help="Override checkpoint mode with --chat or --no-chat")
    opts = vars(parser.parse_args())
    prompt = opts.pop("prompt")
    try:
        engine = load_engine(opts.pop("checkpoint_dir"), opts.pop("dtype"))
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        parser.error(f"Cannot load model: {e}")
    print(f"{engine.path.name} · step {engine.step:,} · {engine.dtype} · "
          f"KV cache {'on' if opts['use_cache'] else 'off'}", file=sys.stderr)

    def complete(starter):
        stats = Stats()
        for piece in stream_generate(engine, starter, stats=stats, **opts):
            print(piece, end="", flush=True)
        print()
        print(format_stats(stats), file=sys.stderr, flush=True)

    try:
        if prompt is not None:
            complete(prompt)
            return
        chat = engine.mode == "chat" if opts["chat"] is None else opts["chat"]
        print("Each prompt starts a new context. Type exit or quit to leave.")
        while True:
            starter = input("\nUser › " if chat else "\nStory › ")
            if starter.strip().lower() in {"exit", "quit"}:
                return
            if starter.strip():
                print("Assistant ›" if chat else starter, end="", flush=True)
                complete(starter)
    except (KeyboardInterrupt, EOFError):
        print()
    except ValueError as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
