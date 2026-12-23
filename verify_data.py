"""Check the first few stories and final boundary without loading entire files."""
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

from tokenizer import DATA_DIR, DATASET, EOS, TOKENIZER_PATH, VOCAB_SIZE


def main() -> None:
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    assert tokenizer.get_vocab_size() == VOCAB_SIZE
    eos = tokenizer.token_to_id(EOS)
    assert eos is not None
    dataset = load_dataset(DATASET)
    for split, filename in [("train", "train.bin"), ("validation", "val.bin")]:
        tokens = np.memmap(DATA_DIR / filename, dtype=np.uint16, mode="r")
        offset = 0
        for story in dataset[split][:3]["text"]:
            end = offset + len(tokenizer.encode(story).ids)
            decoded = tokenizer.decode(tokens[offset:end].tolist(), skip_special_tokens=False)
            assert decoded == story, f"{split}: text mismatch at token {offset}"
            assert tokens[end] == eos, f"{split}: missing EOS at {end}"
            offset = end + 1
        assert tokens[-1] == eos, f"{split}: missing final EOS"
        print(f"{filename}: {tokens.size:,} tokens, sample checks passed")


if __name__ == "__main__":
    main()
