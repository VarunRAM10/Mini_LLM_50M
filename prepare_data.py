"""Pack each split as consecutive uint16 IDs, with one EOS after each story."""
from itertools import chain
from pathlib import Path

import numpy as np
from datasets import Dataset, load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm

from tokenizer import BATCH_SIZE, DATA_DIR, DATASET, EOS, TOKENIZER_PATH


def write_split(split: Dataset, tokenizer: Tokenizer, path: Path) -> int:
    eos_id = tokenizer.token_to_id(EOS)
    if eos_id is None:
        raise ValueError(f"Missing special token {EOS}")
    if max(tokenizer.get_vocab().values()) > np.iinfo(np.uint16).max:
        raise ValueError("A token ID exceeds uint16 capacity.")

    # Publish only complete files, so an interrupted run can be retried safely.
    temp = path.with_suffix(".bin.tmp")
    total = 0
    with temp.open("wb") as output, tqdm(
        total=len(split), desc=path.name, unit="story"
    ) as progress:
        for batch in split.iter(batch_size=BATCH_SIZE):
            encoded = tokenizer.encode_batch(batch["text"], add_special_tokens=False)
            # Flatten this batch only. No padding, BOS, or file header.
            stories = (item.ids + [eos_id] for item in encoded)
            ids = np.fromiter(chain.from_iterable(stories), dtype=np.uint16)
            ids.tofile(output)
            total += ids.size
            progress.update(len(encoded))

    if not total or temp.stat().st_size != total * np.dtype(np.uint16).itemsize:
        raise ValueError(f"Unexpected binary size for {path}")
    temp.replace(path)
    return total


def main() -> None:
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError("Run python tokenizer.py first.")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    dataset = load_dataset(DATASET)
    train = write_split(dataset["train"], tokenizer, DATA_DIR / "train.bin")
    val = write_split(dataset["validation"], tokenizer, DATA_DIR / "val.bin")
    print(f"Train tokens:      {train:,}")
    print(f"Validation tokens: {val:,}")


if __name__ == "__main__":
    main()
