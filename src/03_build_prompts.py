import argparse
from pathlib import Path

from utils import build_prompt, read_jsonl, write_jsonl


def convert(in_file, out_file):
    rows = read_jsonl(in_file)
    converted = []
    for row in rows:
        converted.append({
            "prompt": build_prompt(row["history_texts"]),
            "completion": row["target_id"],
        })
    write_jsonl(out_file, converted)
    print(f"Converted {len(converted):,} -> {out_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", type=str, default="data/processed")
    parser.add_argument("--out_dir", type=str, default="data/processed")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    convert(in_dir / "train_samples.jsonl", out_dir / "train_sft.jsonl")
    convert(in_dir / "val_samples.jsonl", out_dir / "val_sft.jsonl")
    convert(in_dir / "test_samples.jsonl", out_dir / "test_sft.jsonl")


if __name__ == "__main__":
    main()
