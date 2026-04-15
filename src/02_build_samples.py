import argparse
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from utils import write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactions", type=str, default="data/processed/interactions.csv")
    parser.add_argument("--out_dir", type=str, default="data/processed")
    parser.add_argument("--max_history", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=20000)
    parser.add_argument("--max_val_samples", type=int, default=500)
    parser.add_argument("--max_test_samples", type=int, default=1000)
    args = parser.parse_args()

    random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        args.interactions,
        dtype={"customer_id": str, "article_id": str, "item_id": str, "item_text": str},
        parse_dates=["t_dat"],
    )

    user_seqs = defaultdict(list)
    print("Grouping sequences...")
    for row in tqdm(df.itertuples(index=False), total=len(df)):
        user_seqs[row.customer_id].append(
            {"item_id": row.item_id, "item_text": row.item_text}
        )

    train_samples, val_samples, test_samples = [], [], []

    print("Building samples...")
    for uid, seq in tqdm(user_seqs.items(), total=len(user_seqs)):
        if len(seq) < 5:
            continue

        for i in range(1, len(seq) - 2):
            hist = seq[max(0, i - args.max_history): i]
            tgt = seq[i]
            if hist:
                train_samples.append({
                    "user_id": uid,
                    "history_texts": [x["item_text"] for x in hist],
                    "target_id": tgt["item_id"],
                })

        val_hist = seq[max(0, len(seq) - 2 - args.max_history): len(seq) - 2]
        if val_hist:
            val_samples.append({
                "user_id": uid,
                "history_texts": [x["item_text"] for x in val_hist],
                "target_id": seq[-2]["item_id"],
            })

        test_hist = seq[max(0, len(seq) - 1 - args.max_history): len(seq) - 1]
        if test_hist:
            test_samples.append({
                "user_id": uid,
                "history_texts": [x["item_text"] for x in test_hist],
                "target_id": seq[-1]["item_id"],
            })

    random.shuffle(train_samples)
    random.shuffle(val_samples)
    random.shuffle(test_samples)

    train_samples = train_samples[:args.max_train_samples]
    val_samples = val_samples[:args.max_val_samples]
    test_samples = test_samples[:args.max_test_samples]

    write_jsonl(out_dir / "train_samples.jsonl", train_samples)
    write_jsonl(out_dir / "val_samples.jsonl", val_samples)
    write_jsonl(out_dir / "test_samples.jsonl", test_samples)

    print(f"train: {len(train_samples):,}")
    print(f"val:   {len(val_samples):,}")
    print(f"test:  {len(test_samples):,}")


if __name__ == "__main__":
    main()
