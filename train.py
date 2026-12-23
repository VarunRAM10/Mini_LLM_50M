"""Validate or train a TinyLLM architecture. Run from a terminal, Ctrl-C to pause."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np
from tokenizers import Tokenizer

from model import ModelConfig, TinyLLM, count_parameters

DATA = Path(__file__).resolve().parent / "data"
SEED = 42
FIELDS = ("step", "train_loss", "val_loss", "lr", "step_seconds", "tokens_per_sec")
DEFAULTS = dict(max_steps=5000, batch_size=8, seq_len=256, grad_accum=4,
                lr=6e-4, min_lr=None, warmup_steps=200, log_interval=10,
                eval_interval=250, save_interval=250, dtype="bfloat16")


def read_config(path):
    """Use the existing model dataclass and its attention shape checks."""
    raw = json.loads(path.read_text())
    defaults = asdict(ModelConfig())
    if not isinstance(raw, dict) or raw.keys() != defaults.keys():
        raise ValueError(f"Expected exactly these configuration keys: {list(defaults)}")
    for key, default in defaults.items():
        value = raw[key]
        if type(default) is float:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        elif type(value) is not type(default):
            raise ValueError(f"{key} must be {type(default).__name__}")
    if raw["vocab_size"] != 8192:
        raise ValueError("Keep the original 8192-token vocabulary")
    return ModelConfig(**raw)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in DEFAULTS.items():
        p.add_argument("--" + name.replace("_", "-"), default=argparse.SUPPRESS,
                       type=float if name == "min_lr" else type(default),
                       choices=["float32", "bfloat16"] if name == "dtype" else None,
                       help=f"default: {default if default is not None else '10% of lr'}")
    p.add_argument("--config", type=Path, help="Architecture JSON, e.g. configs/50m.json")
    p.add_argument("--check-only", action="store_true", help="Test random weights and exit without writing")
    p.add_argument("--checkpoint-dir", type=Path, help="Defaults to checkpoints or checkpoints_<config>")
    p.add_argument("--resume", action="store_true", help="Continue latest in checkpoint-dir")
    args = vars(p.parse_args())
    path = args.pop("config")
    check = args.pop("check_only")
    try:
        cfg = read_config(path) if path else ModelConfig()
    except (OSError, ValueError, TypeError) as exc:
        p.error(str(exc))
    project = DATA.parent
    folder = "checkpoints" if cfg == ModelConfig() else f"checkpoints_{path.stem}"
    root = (args.pop("checkpoint_dir") or project / folder).expanduser().resolve()
    resume = args.pop("resume")
    if check and resume:
        p.error("--check-only tests a fresh architecture. Omit --resume.")
    latest = root / "latest"
    if check:
        check_model(cfg, root)
        p.exit()
    if path and cfg != ModelConfig() and root.is_relative_to((project / "checkpoints").resolve()):
        p.error("The original checkpoints directory is reserved for the 29M model.")
    if not latest.exists() and (root / ".latest.old").exists():
        (root / ".latest.old").rename(latest)
    if not (root / "best").exists() and (root / ".best.old").exists():
        (root / ".best.old").rename(root / "best")
    state = None
    if resume:
        if not (latest / "train_state.json").is_file():
            p.error(f"No latest checkpoint in {root}")
        state = json.loads((latest / "train_state.json").read_text())
        if path and asdict(cfg) != state["config"]:
            p.error("Requested architecture differs from the saved checkpoint.")
        cfg = ModelConfig(**state["config"])
        for key, value in args.items():
            if key not in ("log_interval", "eval_interval", "save_interval") and value != state["args"][key]:
                p.error(f"Resume keeps the saved {key}. Omit this flag or use a new run directory.")
    elif any((root / f).exists() for f in ("latest", "best", "metrics.csv")):
        p.error("Run already exists. Use --resume or a new --checkpoint-dir.")
    a = argparse.Namespace(**{**DEFAULTS, **(state["args"] if state else {}), **args})
    if a.min_lr is None:
        a.min_lr = a.lr * 0.1
    if "warmup_steps" not in args and not state and a.max_steps <= a.warmup_steps:
        a.warmup_steps = a.max_steps // 10
    if not 0 <= a.warmup_steps < a.max_steps:
        p.error("Require 0 <= warmup-steps < max-steps")
    if min(a.batch_size, a.seq_len, a.grad_accum, a.log_interval, a.eval_interval, a.save_interval) < 1:
        p.error("Batch size, sequence length, accumulation and intervals must be positive")
    if not (math.isfinite(a.lr) and a.lr > 0 and 0 <= a.min_lr <= a.lr):
        p.error("Require 0 <= min-lr <= lr and a positive finite lr")
    return root, a, state, cfg


def check_model(cfg, root):
    """No dataset, optimizer, gradients or files are needed for this test."""
    mx.random.seed(SEED)
    model = TinyLLM(cfg)
    model.eval()
    n = min(64, cfg.max_seq_len)
    ids = mx.random.randint(0, cfg.vocab_size, shape=(2, n))
    logits = model(ids)
    mx.eval(logits)
    total = count_parameters(model)
    d = cfg.d_model
    attention = 2 * d * (d + cfg.n_kv_heads * cfg.head_dim)
    per_layer = attention + 3 * d * cfg.ffn_hidden_dim + 2 * d
    expected = d * cfg.vocab_size * (1 if cfg.tie_embeddings else 2) + cfg.n_layers * per_layer + d
    print(f"{cfg.n_layers} layers | FFN {cfg.ffn_hidden_dim} | {total:,} parameters")
    print(f"Logits {logits.shape} | Future output {root}")
    if total != expected or logits.shape != (2, n, cfg.vocab_size):
        raise AssertionError("Unexpected parameter count or output dimensions")
    if not mx.all(mx.isfinite(logits)).item():
        raise FloatingPointError("Nonfinite logits")
    cache = model.make_cache()
    start = 0
    for end in sorted({max(1, n // 2), max(1, n - 1), n}):
        part = model(ids[:, start:end], cache=cache)
        if not mx.allclose(part, logits[:, start:end], rtol=1e-4, atol=1e-4).item():
            raise AssertionError(f"Cache mismatch at {start}:{end}. Try MLX_ENABLE_TF32=0.")
        start = end
    print("PASS — count, shape, finite logits and KV cache. No training or writes.")


def batch(data, a, rng):
    # The last legal starting index is len(data) - seq_len - 1.
    starts = rng.integers(0, len(data) - a.seq_len, size=a.batch_size)
    windows = np.stack([data[i:i + a.seq_len + 1] for i in starts]).astype(np.int32)
    ids = mx.array(windows)
    return ids[:, :-1], ids[:, 1:]


def learning_rate(a):
    # AdamW calls its schedule with zero-based update indices.
    warm = a.warmup_steps
    decay = optim.cosine_decay(a.lr, max(1, a.max_steps - 1 - warm), end=a.min_lr)
    if not warm:
        return decay
    ramp = optim.linear_schedule(a.lr / warm, a.lr, max(1, warm - 1))
    return optim.join_schedules([ramp, decay], [warm])


def loss_fn(model, x, targets):
    logits = model(x).astype(mx.float32)
    return nn.losses.cross_entropy(logits, targets, reduction="mean")


def sync_compute_weights(master, model):
    # Keep FP32 master weights and Adam moments even during BF16 computation.
    if master is not model:
        model.update(tree_map(lambda w: w.astype(mx.bfloat16), master.parameters()))
        mx.eval(model.parameters())


def gradients(model, value_grad, data, a, step):
    # A separate deterministic stream per update makes interrupted steps replayable.
    rng = np.random.default_rng([SEED, step, 0])
    acc, loss = None, mx.array(0.0)
    for _ in range(a.grad_accum):
        micro_loss, grads = value_grad(model, *batch(data, a, rng))
        grads = tree_map(lambda g: g.astype(mx.float32), grads)
        acc = grads if acc is None else tree_map(lambda u, v: u + v, acc, grads)
        loss = loss + micro_loss
        mx.eval(acc, loss)  # Release each micro-batch's activation graph now.
        del grads, micro_loss
    mean = tree_map(lambda g: g / a.grad_accum, acc)
    clipped, norm = optim.clip_grad_norm(mean, max_norm=1.0)
    loss = loss / a.grad_accum
    mx.eval(loss, clipped, norm)
    if not (math.isfinite(loss.item()) and math.isfinite(norm.item())):
        raise FloatingPointError(f"Nonfinite loss or gradient before update {step + 1}")
    return loss, clipped


def evaluate(model, data, tokenizer, a, step):
    """Plain forward calls, without value_and_grad. A fresh cache per sample."""
    rng = np.random.default_rng([SEED, step, 1])
    model.eval()
    try:
        losses = [loss_fn(model, *batch(data, a, rng)).item() for _ in range(20)]
        val = sum(losses) / len(losses)
        if not math.isfinite(val):
            raise FloatingPointError("Nonfinite validation loss")
        prompt = "Once upon a time"
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        cache = model.make_cache()
        x = mx.array([ids], dtype=mx.int32)
        eos = tokenizer.token_to_id("<|eos|>")
        mx.random.seed(SEED + step)
        for _ in range(min(60, model.cfg.max_seq_len - len(ids))):
            logits = model(x, cache=cache)[0, -1].astype(mx.float32)
            token = int(mx.random.categorical(logits / 0.8).item())
            if token == eos:
                break
            ids.append(token)
            x = mx.array([[token]], dtype=mx.int32)
        print(f"Validation {step}: {val:.4f}\nSample: {tokenizer.decode(ids)}", flush=True)
        return val
    finally:
        model.train()


def save(root, name, master, optimizer, state):
    """Stage the entire snapshot before replacing the previous one."""
    target, stage, old = root / name, root / f".{name}.tmp", root / f".{name}.old"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    master.save_weights(str(stage / "model.safetensors"))
    flat = tree_flatten(optimizer.state, destination={})
    mx.save_safetensors(str(stage / "optimizer.safetensors"), flat)
    (stage / "train_state.json").write_text(json.dumps(state, indent=2, allow_nan=False))
    if old.exists():
        shutil.rmtree(old)
    if target.exists():
        target.rename(old)
    stage.rename(target)
    if old.exists():
        shutil.rmtree(old)
    print(f"Saved {target} at step {state['step']}", flush=True)


def restore(root, master, optimizer, state):
    latest = root / "latest"
    master.load_weights(str(latest / "model.safetensors"), strict=True)
    flat = mx.load(str(latest / "optimizer.safetensors"))
    optimizer.state = tree_unflatten(list(flat.items()))
    mx.eval(master.parameters(), optimizer.state)
    if int(optimizer.state["step"].item()) != state["step"]:
        raise ValueError("Optimizer and checkpoint step disagree")


def log(root, step, train, val, lr, seconds, tokens):
    path = root / "metrics.csv"
    rate = tokens / seconds
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(FIELDS)
        writer.writerow([step, train, val, lr, seconds, rate])
    print(f"Step {step} | loss {train:.4f} | lr {lr:.3g} | "
          f"{seconds:.3f} s/step | {rate:,.0f} tokens/s", flush=True)


def main():
    root, a, saved, cfg = arguments()
    if a.seq_len > cfg.max_seq_len:
        raise ValueError(f"seq-len must be <= {cfg.max_seq_len}")
    train = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(DATA / "val.bin", dtype=np.uint16, mode="r")
    if min(len(train), len(val)) <= a.seq_len:
        raise ValueError("Each split needs at least seq_len + 1 tokens")
    path = DATA / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.get_vocab_size() != cfg.vocab_size or tokenizer.token_to_id("<|eos|>") is None:
        raise ValueError("Tokenizer does not match the model or lacks EOS")
    identity = dict(config=asdict(cfg), seed=SEED, train_tokens=len(train), val_tokens=len(val),
                    tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if saved and any(saved.get(k) != v for k, v in identity.items()):
        raise ValueError("Model configuration, tokenizer, seed or dataset length changed")
    state = saved or dict(**identity, step=0, best_val_loss=None)
    state["args"] = vars(a)
    root.mkdir(parents=True, exist_ok=True)
    mx.random.seed(SEED)
    master = TinyLLM(cfg)
    optimizer = optim.AdamW(learning_rate=learning_rate(a), betas=(0.9, 0.95),
                            eps=1e-8, weight_decay=0.1, bias_correction=True)
    optimizer.init(master.trainable_parameters())
    if saved:
        restore(root, master, optimizer, state)
    mx.eval(master.parameters(), optimizer.state)
    model = master if a.dtype == "float32" else TinyLLM(cfg)
    sync_compute_weights(master, model)
    model.train()
    value_grad = nn.value_and_grad(model, loss_fn)
    tokens = a.batch_size * a.seq_len * a.grad_accum
    print(f"{count_parameters(master):,} parameters | {a.dtype} | {tokens:,} tokens/update | "
          f"starting at {state['step']}/{a.max_steps} | {root}", flush=True)

    # Defer Ctrl-C to a safe boundary: never serialize half an AdamW update.
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    previous = signal.signal(signal.SIGINT, request_stop)
    try:
        while state["step"] < a.max_steps:
            start = time.perf_counter()
            loss, grads = gradients(model, value_grad, train, a, state["step"])
            optimizer.update(master, grads)
            mx.eval(master.parameters(), optimizer.state, loss)
            del grads
            sync_compute_weights(master, model)
            state["step"] += 1
            step = state["step"]
            elapsed = time.perf_counter() - start
            last = step == a.max_steps
            val_loss = None
            improved = False
            if step % a.eval_interval == 0 or last:
                val_loss = evaluate(model, val, tokenizer, a, step)
                if state["best_val_loss"] is None or val_loss < state["best_val_loss"]:
                    state["best_val_loss"] = val_loss
                    improved = True
            if step % a.log_interval == 0 or val_loss is not None or step == 1 or stop:
                log(root, step, loss.item(), val_loss, optimizer.learning_rate.item(), elapsed, tokens)
            if improved:
                save(root, "best", master, optimizer, state)
            if stop:
                raise KeyboardInterrupt
            if step % a.save_interval == 0 or val_loss is not None or last:
                save(root, "latest", master, optimizer, state)
    except KeyboardInterrupt:
        print("\nPausing at the last completed update.", flush=True)
        save(root, "latest", master, optimizer, state)
    finally:
        signal.signal(signal.SIGINT, previous)


if __name__ == "__main__":
    main()

#MLX_ENABLE_TF32=0 python train.py \
#--config configs/50m.json \
#--checkpoint-dir checkpoints_50m \
#--resume