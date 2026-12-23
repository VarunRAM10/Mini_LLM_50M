"""Learn the byte-level BPE vocabulary using only TinyStories training text."""
from pathlib import Path

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATASET = "roneneldan/TinyStories"
DATA_DIR = Path(__file__).resolve().parent / "data"
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"
VOCAB_SIZE = 8192
BOS, EOS, PAD = "<|bos|>", "<|eos|>", "<|pad|>"
BATCH_SIZE = 1024


def train_tokenizer() -> Tokenizer:
    train = load_dataset(DATASET, split="train")
    tokenizer = Tokenizer(models.BPE())
    # Preserve leading whitespace exactly, even for text starting without a space.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=[BOS, EOS, PAD],
        # Include all 256 byte values, even those absent from the stories.
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    batches = (batch["text"] for batch in train.iter(batch_size=BATCH_SIZE))
    tokenizer.train_from_iterator(batches, trainer=trainer, length=len(train))
    if tokenizer.get_vocab_size() != VOCAB_SIZE:
        raise ValueError("Training did not reach the requested vocabulary size.")
    return tokenizer


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = train_tokenizer()
    tokenizer.save(str(TOKENIZER_PATH))
    print(f"Saved {tokenizer.get_vocab_size():,} tokens to {TOKENIZER_PATH}")

    # Test the serialized version that prepare_data.py will actually use.
    saved = Tokenizer.from_file(str(TOKENIZER_PATH))
    sentence = "Once upon a time, a little fox visited Mysuru. 🦊"
    ids = saved.encode(sentence).ids
    decoded = saved.decode(ids)
    print("Token IDs:", ids)
    print("Decoded:", decoded)
    assert decoded == sentence, "Tokenizer round trip failed"


if __name__ == "__main__":
    main()
