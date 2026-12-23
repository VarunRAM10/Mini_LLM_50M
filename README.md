# Mini LLM on Apple Silicon

Two small language models trained from random weights on a MacBook Air M5 with 16 GB of unified memory. The project follows a story from byte-level tokenization through a decoder-only Transformer to a streaming local demo built with MLX and Streamlit.

**Can a model get better at predicting replies while still missing instructions?** In this experiment, fine-tuning the 50M model reduced reply perplexity from 6.43 to 4.16. It still included every requested keyword in only one of eight prompts.

[Run the models](#run-the-project) · [Architecture](#architecture) · [Evaluation notes](docs/evaluation.md) · [Results CSV](docs/results.csv)

![Story and assistant reply perplexity for the four checkpoints. Lower is better.](docs/perplexity.svg)

| Checkpoint | Story PPL ↓ | Reply PPL ↓ | All keywords | Cached decode, tokens/s |
|---|---:|---:|---:|---:|
| 29M base | 5.66 | 8.02 | 0/8 | 1,101.0 |
| 29M fine-tuned | 6.78 | 5.18 | 1/8 | 1,129.2 |
| 50M base | **4.65** | 6.43 | 0/8 | 721.1 |
| 50M fine-tuned | 5.58 | **4.16** | 1/8 | 716.9 |

The larger model processed three times as many pretraining tokens. The runs also used different learning rates. These results compare complete training runs and cannot isolate the effect of size. Decode speed excludes rendering and text conversion.

## Architecture

Both configurations use the same [MLX implementation](model.py). Each block has two residual connections. During generation each layer caches rotated keys and values so the next step only needs one new input token.

```mermaid
flowchart TD
    A["Byte-level BPE · 8,192 tokens"] --> B["Token embeddings · width 512"]
    subgraph Block["Decoder block · repeat 8 or 14 times"]
        C["Block input"] --> D["RMSNorm"]
        D --> E["Causal grouped-query attention · RoPE"]
        K["Per-layer KV cache"] <--> E
        C --> F((+))
        E --> F
        F --> G["RMSNorm"]
        G --> H["SwiGLU feed-forward"]
        H --> I((+))
        F --> I
    end
    B --> C
    I --> J["Final RMSNorm"]
    J --> L["Tied output projection · 8,192 logits"]
    B -. shared weights .-> L
```

| Configuration | Parameters | Layers | FFN width | Query / KV heads | Context |
|---|---:|---:|---:|---:|---:|
| [29M](configs/29m.json) | 29,368,832 | 8 | 1,536 | 8 / 4 | 512 |
| [50M](configs/50m.json) | 49,625,600 | 14 | 1,600 | 8 / 4 | 512 |

## Run the project

This source release excludes weights, tokenizer artifacts and datasets. Run the following commands from a fresh checkout on Apple Silicon. If you already have trained checkpoints, keep their original tokenizer and skip data preparation and training.

### 1. Set up and check the architecture

Use native arm64 Python 3.12. The two checks run on random inputs without downloading data or starting training. They verify the parameter count, output dimensions, finite logits and cached versus full forward passes.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MLX_ENABLE_TF32=0
python train.py --config configs/29m.json --check-only
python train.py --config configs/50m.json --check-only
```

### 2. Prepare the training data once

The tokenizer learns BPE merges from the training split of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Each story ends with EOS. The packed files store unsigned 16-bit IDs, with no padding between stories. Dataset preparation needs internet access.

```bash
python tokenizer.py
python prepare_data.py
python verify_data.py
```

### 3. Pretrain from scratch

Start with the smaller run for a single-model demo. The full benchmark needs both. Each optimizer update processes 8 × 256 × 4 = 8,192 next-token targets with gradient accumulation. The trainer uses AdamW, gradient clipping, linear warmup, cosine decay and BF16 computation with FP32 master weights.

```bash
python train.py --config configs/29m.json --max-steps 5000
python train.py --config configs/50m.json --max-steps 15000 \
  --lr 4e-4 --min-lr 4e-5 --warmup-steps 500
```

Press Ctrl+C once and wait for the save message to pause pretraining. Resume with the same config and `--resume`. The 29M run writes to `checkpoints/` and the 50M run to `checkpoints_50m/`. Each keeps the lowest measured validation loss in `best/` and the last saved step in `latest/`.

### 4. Fine-tune for story prompts

[prepare_sft.py](prepare_sft.py) streams [TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct) and turns story metadata into instructions. [sft.py](sft.py) loads the base weights with a fresh optimizer. Only assistant response tokens and EOS contribute to the loss. Both sizes share the prepared data.

```bash
python prepare_sft.py
python sft.py --base-checkpoint checkpoints/best --max-steps 1000
python sft.py --base-checkpoint checkpoints_50m/best --max-steps 1500
```

Each run creates `sft_best/` and `sft_latest/` beside its base checkpoint. Use a fresh output prefix for repeat experiments.

### 5. Generate a story

```bash
python generate.py --checkpoint-dir checkpoints/best --prompt "One day, a tiny robot"
python generate.py --checkpoint-dir checkpoints_50m/sft_best --seed 42 \
  --prompt "Write a story about a boy named Varun who builds a robot."
python -m streamlit run app.py
```

Open [the local app](http://127.0.0.1:8501). Select a size and enable **Compare best and sft_best** to see a raw completion and a chat-formatted response side by side. Each prompt starts a fresh context. The models specialize in short children's stories and frequently miss names or plot details. They are unreliable for factual questions and programming.

### 6. Evaluate all four checkpoints

```bash
python benchmark.py --quick
python benchmark.py --seed 42
```

Open the printed HTML path for training curves and responses. Each run also writes CSV metrics and JSON results under `reports/`. See [evaluation notes](docs/evaluation.md) for the protocol and limitations.

## Project background

This is an AI-assisted learning project. The training runs, fine-tuning and local evaluation used Apple MLX. The implementation draws on established Transformer techniques. Dataset credits and source links appear in the preparation steps above.
