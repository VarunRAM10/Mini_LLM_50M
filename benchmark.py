"""Phase 8. Read existing Mini LLM checkpoints and produce an offline report."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import gc
import hashlib
from html import escape
import json
import math
from pathlib import Path
import re
from statistics import median
import numpy as np

ROOT = Path(__file__).resolve().parent
FAMILIES = {"29M": "checkpoints", "50M": "checkpoints_50m"}
TASKS = [
    ("Write a story about a boy named Varun who builds a robot.", "Varun robot"),
    ("Write a short story using the words: apple, river, monkey.", "apple river monkey"),
    ("Tell a story about a girl named Mira who finds a key.", "Mira key"),
    ("Write a short story using the words: kite, rain, rabbit.", "kite rain rabbit"),
    ("Tell a story about a dog named Bruno who visits a farm.", "Bruno farm"),
    ("Write a short story using the words: boat, moon, duck.", "boat moon duck"),
    ("Tell a story about a boy named Ravi who loses a shoe.", "Ravi shoe"),
    ("Write a short story using the words: cake, garden, frog.", "cake garden frog"),
]


def samples(n, seed):
    from sft import load_data
    from model import ModelConfig
    data = ROOT / "data"
    digest = hashlib.sha256((data / "tokenizer.json").read_bytes()).hexdigest()
    cfg = ModelConfig(**json.loads((ROOT / "configs/50m.json").read_text()))
    val, source = load_data("val", cfg, digest)
    raw = np.memmap(data / "val.bin", mode="r", dtype=np.uint16)
    rng = np.random.default_rng(seed)
    count = min(n, len(raw) // 257, len(val[0]))
    if not count:
        raise ValueError("Validation data is too short.")
    blocks = rng.choice(len(raw) // 257, count, replace=False)
    rows = rng.choice(len(val[0]), count, replace=False)
    windows = raw[blocks[:, None] * 257 + np.arange(257)].astype(np.int32)
    if windows.max() >= cfg.vocab_size:
        raise ValueError("Validation token exceeds vocabulary.")
    return windows, tuple(a[rows] for a in val), dict(
        source=source, tokenizer_sha256=digest, blocks=blocks.tolist(), rows=rows.tolist())


def losses(model, windows, val):
    import mlx.core as mx
    from train import loss_fn
    from sft import batch, masked_loss
    total = supervised = 0.
    tokens = 0
    for i in range(0, len(windows), 4):
        ix = slice(i, i + 4)
        ids = mx.array(windows[ix])
        total += len(windows[ix]) * loss_fn(model, ids[:, :-1], ids[:, 1:]).item()
        n = int(val[1][ix, 1:].sum())
        supervised += n * masked_loss(model, *batch(val, ix)).item()
        tokens += n
    ce, reply = total / len(windows), supervised / tokens
    if not all(map(math.isfinite, (ce, reply))):
        raise ValueError("Nonfinite validation loss.")
    return dict(story_ce=ce, story_ppl=math.exp(ce), reply_ce=reply,
                reply_ppl=math.exp(reply), story_tokens=len(windows)*256, reply_tokens=tokens)


def timing(engine, runs):
    # Force the same decode length even if EOS is predicted. No UI or decoding overhead.
    import mlx.core as mx
    from time import perf_counter
    ids = engine.tokenizer.encode("Once upon a time, a little girl found a red ball.",
                                  add_special_tokens=False).ids
    first, rates = [], []
    for trial in range(runs + 1):
        cache = engine.model.make_cache()
        x = mx.array([ids], dtype=mx.int32)
        mx.eval(x)
        start = perf_counter()
        for j in range(65):
            x = mx.argmax(engine.model(x, cache=cache)[:, -1, :], axis=-1)[:, None]
            mx.eval(x)
            if j == 0:
                ready = perf_counter()
        end = perf_counter()
        if trial:
            first.append(1000 * (ready-start))
            rates.append(64 / (end-ready))
        del cache, x
    return dict(ttft_ms=median(first), decode_tps=median(rates))


def evaluate(name, path, windows, val, args, details):
    from generate import load_engine, Stats, stream_generate
    from model import count_parameters
    import mlx.core as mx
    engine = load_engine(path, dtype="bfloat16")
    chat = path.name == "sft_best"
    if (engine.mode == "chat") != chat:
        raise ValueError(f"Unexpected checkpoint mode at {path}")
    params = count_parameters(engine.model)
    if params != {"29M": 29368832, "50M": 49625600}[name.split()[0]]:
        raise ValueError(f"Unexpected parameter count at {path}: {params}")
    row = dict(model=name, parameters=params, step=engine.step,
               **losses(engine.model, windows, val), **timing(engine, args.runs))
    measure = hasattr(mx, "reset_peak_memory") and hasattr(mx, "get_peak_memory")
    if measure:
        mx.reset_peak_memory()
    for mode in (["chat"] if chat else ["raw", "chat"]):
        scores = []
        for i, (prompt, words) in enumerate(TASKS[:args.prompts]):
            stats = Stats()
            text = "".join(stream_generate(engine, prompt, chat=mode == "chat",
                    seed=args.seed+i, temperature=.7, top_k=40, top_p=.9,
                    repetition_penalty=1.1, max_new_tokens=200, stats=stats))
            missing = [w for w in words.split() if not re.search(
                r"\b"+re.escape(w)+r"\b", text, re.I)]
            scores.append(not missing)
            details.append(dict(model=name, mode=mode, prompt=prompt, seed=args.seed+i,
                                required=words, missing=missing, text=text, stats=asdict(stats)))
        row[mode+"_passes"] = sum(scores)
    row.setdefault("raw_passes", None)
    row["peak_mib"] = mx.get_peak_memory()/2**20 if measure else None
    return row


def chart(title, filename, field):
    series = []
    for name, folder in FAMILIES.items():
        path = ROOT / folder / filename
        points = {}
        if path.exists():
            with path.open() as f:
                for r in csv.DictReader(f):
                    if r.get(field):
                        value = float(r[field])
                        if math.isfinite(value):
                            points[int(r["step"])] = value
        if points:
            series.append((name, sorted(points.items())))
    result = f"<section><h3>{title}</h3>"
    if not series:
        return result+"No logged values available.</section>"
    xmax = max(p[-1][0] for _, p in series) or 1
    ymax = max(v for _, p in series for _, v in p)
    ymin = min(v for _, p in series for _, v in p)
    pad = max(.01, (ymax-ymin)*.07)
    ymin, ymax = ymin-pad, ymax+pad
    svg = '<svg viewBox="0 0 540 240" role="img" aria-label="'+title+'">'
    for i in range(5):
        y = 16 + 45*i
        svg += f'<path d="M52 {y}H512" stroke="#344354"/><text x="4" y="{y+4}">{ymax-(ymax-ymin)*i/4:.2f}</text>'
        svg += f'<text text-anchor="middle" x="{52+i*115}" y="216">{round(xmax*i/4):,}</text>'
    for name, p in series:
        color = "#6fe5c4" if name=="29M" else "#ffaf72"
        # Average adjacent training points for legibility. Validation points are raw.
        width = 10 if field=="train_loss" else 1
        coords = []
        for j in range(0, len(p), width):
            chunk = p[j:j+width]
            x = 52 + 460*chunk[-1][0]/xmax
            y = 16 + 180*(ymax-sum(v for _,v in chunk)/len(chunk))/(ymax-ymin)
            coords.append(f"{x:.2f},{y:.2f}")
        svg += f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="2"/>'
        svg += f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>'
        result += f'<span style="color:{color}">{name} · last {p[-1][1]:.4f} &nbsp; </span>'
    return result+svg+'<text x="260" y="237">Step</text></svg></section>'


def report(rows, details, meta, args):
    html = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Mini LLM · Evaluation</title><style>
body{background:#10151d;color:#eef4fb;font:16px/1.55 system-ui;margin:5% auto;padding:0 4%;max-width:1140px}
h1{font-size:clamp(32px,5vw,55px);letter-spacing:-2px;margin:0}h2{margin-top:36px}
b{color:#6fe5c4}p,small{color:#b6c4d5}table{border-collapse:collapse;width:100%;white-space:nowrap}
td,th{padding:12px;text-align:right;border-bottom:1px solid #344354;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}th{color:#b6c4d5}section,details{background:#192330;padding:18px;border-radius:12px;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr));gap:14px}
svg{width:100%;margin-top:14px}text{fill:#b6c4d5;font-size:12px}summary{cursor:pointer}
article{border-top:1px solid #344354;margin-top:12px;padding:14px 0;white-space:pre-wrap}
</style><b>MINI LLM &nbsp; / &nbsp; PHASE 08</b><h1>Checkpoint comparison</h1>"""
    html += "<b>Quick check · small sample</b>" if args.quick else ""
    html += f'<p>{len(meta["rows"])} story windows × 256 targets and {len(meta["rows"])} masked reply examples from {escape(meta["source"])}. Seed {args.seed} · BF16.</p>'
    html += """<div style="overflow:auto"><table><tr><th>Checkpoint</th><th>Step</th><th>Story CE</th><th>Story PPL</th><th>Reply CE</th><th>Reply PPL</th><th>First token (ms)</th><th>Decode (tok/s)</th><th>Chat hits</th><th>Raw hits</th><th>MLX peak (MiB)</th></tr>"""
    for r in rows:
        html += f'<tr><td>{r["model"]}</td><td>{r["step"]:,}</td>'
        for k in ("story_ce","story_ppl","reply_ce","reply_ppl","ttft_ms","decode_tps"):
            html += f'<td>{r[k]:.4f}</td>' if k.endswith("ce") else f'<td>{r[k]:.2f}</td>'
        for k in ("chat_passes","raw_passes"):
            html += "<td>—</td>" if r[k] is None else f'<td>{r[k]}/{args.prompts}</td>'
        html += f'<td>{r["peak_mib"]:.1f}</td></tr>' if r["peak_mib"] is not None else "<td>—</td></tr>"
    html += f"""</table></div><p>Lower cross-entropy (CE, nats per token) and perplexity (PPL) are better within each column. Reply loss counts assistant tokens and EOS only. All models see the same samples. Validation helped select checkpoints, so these are estimates on familiar splits. Model sizes also had different training budgets.</p>
<p>Timing uses one warm-up and the median of {args.runs} cached greedy runs on the same input. First token includes prefill. Decode measures 64 further tokens ignoring EOS, excluding text handling and UI. MLX peak covers prompt generation including resident weights where supported. Results may differ from Streamlit.</p>
<h2>Training history</h2><p>Training curves average groups of 10 logged points. Validation curves show the original logged values. Each legend gives the last raw value, which may differ from the selected checkpoint.</p><div class="grid">"""
    for field, label in [("train_loss","Training"),("val_loss","Validation")]:
        for filename, phase in [("metrics.csv","Pretraining"),("sft_metrics.csv","Fine-tuning")]:
            html += chart(phase+" · "+label+" loss",filename,field)
    html += """</div><h2>Read the responses</h2><p>A hit requires every listed word in the output, ignoring case. Check the plot and character roles yourself. Compare chat against chat to hold formatting fixed. Raw uses the base model without the chat template. One sample per condition, temperature 0.7, top-k 40, top-p 0.9, repetition penalty 1.1, limit 200.</p>"""
    for prompt, words in TASKS[:args.prompts]:
        html += f'<details><summary>{escape(prompt)}</summary><p>Required words · {words}</p>'
        for d in details:
            if d["prompt"] == prompt:
                status = "Missing "+", ".join(d["missing"]) if d["missing"] else "All words present"
                html += f'<article><b>{d["model"]} · {d["mode"]}</b> &nbsp; {status} · {escape(d["stats"]["stop"])}<br>{escape(d["text"]) or "(empty)"}</article>'
        html += "</details>"
    return html


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="8 validation rows, 2 prompts, 1 timing trial")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if not 0 <= a.seed <= 2**32-8:
        p.error("Seed must be between 0 and 4294967288.")
    a.prompts, a.runs = (2,1) if a.quick else (8,5)
    paths = [(size+" "+label, ROOT/folder/sub) for size,folder in FAMILIES.items()
             for label,sub in [("Base","best"),("SFT","sft_best")]]
    for _, path in paths:
        for file in ("train_state.json","model.safetensors"):
            if not (path/file).is_file():
                p.error(f"Missing {path/file}")
    windows, val, meta = samples(8 if a.quick else 128, a.seed)
    rows, details = [], []
    for name, path in paths:
        print(f"Evaluating {name} ...", flush=True)
        row = evaluate(name, path, windows, val, a, details)
        rows.append(row)
        print(f"Story PPL {row['story_ppl']:.2f} | Reply PPL {row['reply_ppl']:.2f} | "
              f"Chat hits {row['chat_passes']}/{a.prompts} | {row['decode_tps']:.1f} tok/s", flush=True)
        gc.collect()
    out = ROOT/"reports"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    with (out/"metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/"results.json").write_text(json.dumps(dict(settings=vars(a), samples=meta,
        metrics=rows, responses=details), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    (out/"report.html").write_text(report(rows,details,meta,a), encoding="utf8")
    print("Report saved to",out/"report.html")


if __name__ == "__main__":
    main()
