"""Fine-tune TinyLLM on complete replies using fresh AdamW state."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import signal

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from generate import Engine, stream_generate
from model import ModelConfig, TinyLLM
from prepare_sft import BASE, DATA
from train import learning_rate, save, sync_compute_weights


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-checkpoint", default=str(BASE))
    p.add_argument("--output-dir", default=None,
                   help="Output prefix. Defaults to sft beside the selected base snapshot.")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    defaults = dict(batch_size=8, grad_accum=4, lr=1e-4, min_lr=1e-5,
                    warmup_steps=50, max_steps=1000, weight_decay=0.01,
                    eval_interval=100, save_interval=250)
    for name, value in defaults.items():
        p.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    a = p.parse_args()
    if min(a.batch_size, a.grad_accum, a.max_steps, a.eval_interval, a.save_interval) < 1:
        p.error("Batch sizes, steps and intervals must be positive.")
    if not 0 <= a.warmup_steps < a.max_steps or not 0 <= a.min_lr <= a.lr or a.lr <= 0:
        p.error("Use warmup_steps < max_steps and 0 <= min_lr <= lr with positive lr.")
    if a.weight_decay < 0 or not all(map(math.isfinite, (a.lr, a.min_lr, a.weight_decay))):
        p.error("Check learning rates and weight decay.")
    return a


def load_data(name, cfg, digest):
    with np.load(DATA / f"sft_{name}.npz", allow_pickle=False) as f:
        ids, mask = f["input_ids"], f["loss_mask"]
        source = f["source"].item()
        if f["tokenizer_sha256"].item() != digest:
            raise ValueError("Tokenizer changed. Rebuild the SFT examples.")
    if (ids.ndim != 2 or ids.shape != mask.shape or not ids.size
            or ids.shape[1] > cfg.max_seq_len or ids.max() >= cfg.vocab_size
            or ids.dtype != np.uint16 or mask.dtype != np.uint8 or mask.max() > 1
            or mask[:, 0].any() or not mask[:, 1:].any(axis=1).all()):
        raise ValueError(f"Invalid {name} rows. Run prepare_sft.py again.")
    return (ids, mask), source


def masked_loss(model, batch_ids, batch_mask):
    x, targets = batch_ids[:, :-1], batch_ids[:, 1:]
    target_mask = batch_mask[:, 1:].astype(mx.float32)
    logits = model(x).astype(mx.float32)
    per_token_loss = nn.losses.cross_entropy(logits, targets, reduction="none")
    return (per_token_loss * target_mask).sum() / mx.maximum(target_mask.sum(), 1.0)


def batch(data, indices):
    ids, mask = (array[indices] for array in data)
    # Last trained token is EOS. Discard only shared trailing padding.
    end = np.flatnonzero(mask.any(axis=0))[-1] + 1
    return tuple(mx.array(a[:, :end].copy(), dtype=mx.int32) for a in (ids, mask))


def gradients(model, value_grad, data, indices, accum):
    total = int(data[1][indices, 1:].sum())
    loss, summed = mx.array(0.0), None
    for rows in np.split(indices, accum):
        # Averages over different numbers of answer tokens need different weights.
        weight = int(data[1][rows, 1:].sum()) / total
        part, grads = value_grad(model, *batch(data, rows))
        grads = tree_map(lambda g: g.astype(mx.float32) * weight, grads)
        summed = grads if summed is None else tree_map(lambda u, v: u + v, summed, grads)
        loss = loss + weight * part
        mx.eval(loss, summed)
        del grads, part
    clipped, norm = optim.clip_grad_norm(summed, max_norm=1.0)
    mx.eval(clipped, norm, loss)
    if not math.isfinite(norm.item()) or not math.isfinite(loss.item()):
        raise FloatingPointError("Nonfinite gradient or loss before optimizer update")
    return loss, clipped


def evaluate(model, val, rows, a):
    total, count = 0.0, 0
    for i in range(0, len(rows), a.batch_size):
        ix = rows[i:i + a.batch_size]
        n = int(val[1][ix, 1:].sum())
        total += n * masked_loss(model, *batch(val, ix)).item()
        count += n
    result = total / count
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite validation loss")
    return result


def main():
    a = arguments()
    base = Path(a.base_checkpoint).expanduser().resolve()
    if a.output_dir is None:
        a.output_dir = str(base.parent / "sft")
    prefix = Path(a.output_dir).expanduser()
    root, name = prefix.parent.resolve(), prefix.name
    if not name or name.startswith("."):
        raise ValueError("Use a named output prefix such as checkpoints/sft")
    best, latest = name + "_best", name + "_latest"
    metrics = root / (name + "_metrics.csv")
    for path in (root / best, root / latest, metrics):
        for protected in (base, BASE.resolve()):
            if (path.is_symlink() or path.is_relative_to(protected)
                    or protected.is_relative_to(path)):
                raise ValueError(f"Unsafe output path {path}")
        if path.exists():
            raise FileExistsError(f"{path} exists. Choose a new --output-dir prefix.")
    root.mkdir(parents=True, exist_ok=True)
    old = json.loads((base / "train_state.json").read_text())
    cfg = ModelConfig(**old["config"])
    file = DATA / "tokenizer.json"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    tok = Tokenizer.from_file(str(file))
    if (old.get("tokenizer_sha256", digest) != digest or
            cfg.vocab_size != 8192 or tok.get_vocab_size() != cfg.vocab_size):
        raise ValueError("Tokenizer or model vocabulary differs from Phase 3")
    train, source = load_data("train", cfg, digest)
    val, val_source = load_data("val", cfg, digest)
    if source != val_source:
        raise ValueError("Different train and validation sources. Rebuild both.")
    state = dict(config=asdict(cfg), args=vars(a), mode="chat", source=source,
                 step=0, base_step=old.get("step"), best_val_loss=None, tokenizer_sha256=digest)
    mx.random.seed(42)
    master = TinyLLM(cfg)
    master.load_weights(str(base / "model.safetensors"), strict=True)
    master.set_dtype(mx.float32)
    # Reuse Phase 3's warmup + cosine schedule, FP32 master and snapshot writer.
    optimizer = optim.AdamW(learning_rate=learning_rate(a), betas=(0.9, 0.95),
                            eps=1e-8, weight_decay=a.weight_decay, bias_correction=True)
    optimizer.init(master.trainable_parameters())
    mx.eval(master.parameters(), optimizer.state)
    model = master if a.dtype == "float32" else TinyLLM(cfg)
    sync_compute_weights(master, model)
    model.train()
    value_grad = nn.value_and_grad(model, masked_loss)
    prompt = ("Hi!" if source == "everyday_chat" else
              "Write a story about a brave little dog who gets lost.")
    rng = np.random.default_rng(42)
    # Same held-out subset at every evaluation for comparable loss estimates.
    val_rows = rng.permutation(len(val[0]))[:20 * a.batch_size]
    width = a.batch_size * a.grad_accum
    def shuffled_rows():
        while True:
            yield from rng.permutation(len(train[0]))
    order = shuffled_rows()
    print(f"{source} | {len(train[0]):,} examples | {len(val_rows)} validation examples | "
          f"{a.max_steps * width / len(train[0]):.2f} training passes")
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    previous = signal.signal(signal.SIGINT, request_stop)
    try:
        with metrics.open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "train_loss", "val_loss", "lr"])
            for step in range(1, a.max_steps + 1):
                indices = np.fromiter(order, dtype=np.int64, count=width)
                loss, grads = gradients(model, value_grad, train, indices, a.grad_accum)
                optimizer.update(master, grads)
                mx.eval(master.parameters(), optimizer.state, loss)
                del grads
                sync_compute_weights(master, model)
                state["step"] = step
                lr, score = optimizer.learning_rate.item(), None
                last = step == a.max_steps
                if (step % a.eval_interval == 0 or last) and not stop:
                    model.eval()
                    score = evaluate(model, val, val_rows, a)
                    print(f"Validation {step}: {score:.4f}", flush=True)
                    if state["best_val_loss"] is None or score < state["best_val_loss"]:
                        state["best_val_loss"] = score
                        save(root, best, master, optimizer, state)
                    engine = Engine(model, tok, root / latest, step, a.dtype, mode="chat")
                    reply = "".join(stream_generate(engine, prompt, max_new_tokens=80, seed=42))
                    print(f"User: {prompt}\nAssistant: {reply.strip()}", flush=True)
                    model.train()
                writer.writerow([step, loss.item(), score, lr])
                f.flush()
                if step == 1 or step % 10 == 0 or last:
                    print(f"Step {step} | loss {loss.item():.4f} | lr {lr:.3g}", flush=True)
                if step % a.save_interval == 0 or last or stop:
                    save(root, latest, master, optimizer, state)
                if stop:
                    break
    finally:
        signal.signal(signal.SIGINT, previous)


if __name__ == "__main__":
    main()
