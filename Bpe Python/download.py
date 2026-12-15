import argparse
import json

from pathlib import Path
from datasets import load_dataset
from tqdm.auto import tqdm


# Dataset path

DATA_PATH = Path(__file__).resolve().parent / "data" / "fineweb_edu.jsonl"


# Download training data

def download_data(mib=300):

    if mib <= 0:
        raise ValueError("Dataset size must be positive")

    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True
    )

    target_size = mib * 1024 * 1024

    total_size = 0

    DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with DATA_PATH.open("w", encoding="utf-8") as f:

        with tqdm(
            total=target_size,
            unit="B",
            unit_scale=True,
            desc="Downloading text"
        ) as pbar:

            for sample in dataset:

                text = sample["text"]

                size = len(text.encode("utf-8"))

                if total_size + size > target_size:
                    break

                f.write(
                    json.dumps(
                        {"text": text},
                        ensure_ascii=False
                    ) + "\n"
                )

                total_size += size

                pbar.update(size)

    print(f"Downloaded {total_size / 1024**2:.2f} MiB of text")
    print(f"Saved to: {DATA_PATH}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mib",
        type=int,
        default=300
    )

    args = parser.parse_args()

    download_data(args.mib)