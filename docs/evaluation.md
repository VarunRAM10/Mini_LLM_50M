# Evaluation notes

[Back to Mini LLM](../README.md) · [Benchmark code](../benchmark.py) · [Measured values](results.csv)

## What changed after fine-tuning?

On the 50M run, reply perplexity fell by about 35% while story perplexity rose by 20%. These scores measure different tasks. Compare models within a column. Lower perplexity means the model assigned higher geometric mean probability to the observed next tokens.

In a separate interactive example the prompt asked for a boy named Varun who builds a robot. The base model repeated the name and described Varun as a toy truck. The fine-tuned model told a more consistent story about Timmy and a robot but missed the requested name. This illustrates why a fluent answer can still fail an instruction.

## Training history

These are the final logged losses from the local training dashboard. The benchmark instead loads the checkpoint with the lowest measured validation loss in each run.

| Run | Updates | Last training loss | Last validation loss | Selected step |
|---|---:|---:|---:|---:|
| 29M pretraining | 5,000 | 1.8618 | 1.7340 | 5,000 |
| 50M pretraining | 15,000 | 1.4550 | 1.5993 | 11,750 |
| 29M supervised fine-tuning | 1,000 | 1.5091 | 1.6525 | 1,000 |
| 50M supervised fine-tuning | 1,500 | 1.3785 | 1.4281 | 1,500 |

The pretraining runs processed 40.96M and 122.88M token targets respectively. Random windows can overlap. The 50M validation curve flattened late in pretraining, while both fine-tuning validation curves continued to decline. Training loss fluctuates with batch composition.

## Full benchmark protocol

The published table transcribes the full local run on an M5 MacBook Air with 16 GB of unified memory. The quick check uses fewer samples and is excluded. Dependencies and dataset revisions were not fully pinned, so a rerun can differ.

- **Story prediction** uses 128 fixed validation windows with 256 targets each. Reply prediction uses 128 validation examples with the chat template and counts only assistant tokens and EOS. The seed is 42. Each checkpoint receives the same samples. Perplexity is the exponential of mean token cross-entropy.
- **Instruction checks** use eight story prompts, one generation per prompt and condition, with seeds 42 through 49. Each chat hit requires every target word as a whole word, ignoring case. The benchmark also saves raw completions from both base models. Sampling uses temperature 0.7, top-k 40, top-p 0.9, repetition penalty 1.1 and up to 200 new tokens.
- **Speed** uses BF16 and greedy cached decoding. The benchmark discards one warm-up, then reports the median of five trials. It measures prefill through the first token separately and times 64 further tokens, ignoring EOS. Generation in the UI includes additional work.
- **Limits** include validation reuse for checkpoint selection, unequal training budgets and a small prompt set. A keyword hit cannot establish plot consistency or general instruction-following ability. A stronger comparison would match training budgets, reserve a separate test split and score character identity and requested actions across multiple seeds.
