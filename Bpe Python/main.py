import argparse
import json
import regex as re

from pathlib import Path
from time import perf_counter

from gptbpe.trainer import train

from gptbpe.core import (
    EOT,
    gpt2pat,
    build_vocab,
    register_special_tokens,
    encode,
    decode,
    save,
    load
)

# ==========================================
# 1. Project configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "fineweb_edu.jsonl"

MODELS_DIR = BASE_DIR / "gptbpe" / "models"


# ==========================================
# 2. Read training documents
# ==========================================

def read_documents(path):

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            yield json.loads(line)["text"]


# ==========================================
# 3. Main execution
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=50257
    )

    parser.add_argument(
        "--load-only",
        action="store_true"
    )

    parser.add_argument(
        "--text",
        default="Hello world!"
    )

    args = parser.parse_args()

    vocab_size = args.vocab_size

    model_path = (
        MODELS_DIR / f"gptbpe_{vocab_size}.json"
    )

    # ======================================
    # 4. Train tokenizer
    # ======================================

    if not args.load_only:

        if not DATA_PATH.exists():

            raise FileNotFoundError(
                "Run download.py before training"
            )

        start = perf_counter()

        documents = read_documents(DATA_PATH)

        merges = train(documents, vocab_size)

        if len(merges) != vocab_size - 257:

            raise ValueError(
                "Not enough pairs for requested vocabulary size"
            )

        # ==================================
        # 5. Register special tokens
        # ==================================

        special_tokens = register_special_tokens(
            vocab_size
        )

        # ==================================
        # 6. Construct final vocabulary
        # ==================================

        vocab = build_vocab(
            merges,
            special_tokens
        )

        # ==================================
        # 7. Save trained tokenizer
        # ==================================

        save(
            model_path,
            gpt2pat,
            merges,
            special_tokens
        )

        print("Training completed")

        print(
            "Training time:",
            round(perf_counter() - start, 2),
            "seconds"
        )

        print("Saved model:", model_path)

    # ======================================
    # 8. Load trained tokenizer
    # ======================================

    pattern, merges, special_tokens = load(model_path)

    vocab = build_vocab(merges, special_tokens)

    compiled_pattern = re.compile(pattern)

    # ======================================
    # 9. Encode text
    # ======================================

    text = args.text

    ids = encode(
        text,
        merges,
        special_tokens,
        compiled_pattern
    )

    # ======================================
    # 10. Decode tokens
    # ======================================

    decoded_text = decode(ids, vocab)

    # ======================================
    # 11. Display results
    # ======================================

    print("\nVocabulary size:", len(vocab))

    print("Number of merges:", len(merges))

    print("Special tokens:", special_tokens)

    print("Original text:", text)

    print("Token IDs:", ids)

    print("Token bytes:", [vocab[idx] for idx in ids])

    print("Decoded text:", decoded_text)

    # ======================================
    # 12. Verify tokenizer
    # ======================================

    assert decoded_text == text

    assert encode(
        EOT,
        merges,
        special_tokens,
        compiled_pattern,
        allowed_special=True
    ) == [vocab_size - 1]

    print("Tokenizer verification passed")


if __name__ == "__main__":

    main()