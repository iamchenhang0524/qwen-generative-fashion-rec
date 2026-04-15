import argparse
import json
from collections import Counter
from pathlib import Path

from utils import read_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, default="data/processed/train_samples.jsonl")
    parser.add_argument("--test_file", type=str, default="data/processed/test_samples.jsonl")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--out", type=str, default="outputs/popularity_metrics.json")
    args = parser.parse_args()

    train_rows = read_jsonl(args.train_file)
    test_rows = read_jsonl(args.test_file)

    counter = Counter(x["target_id"] for x in train_rows)
    top_items = [k for k, _ in counter.most_common(args.topk)]

    hits = sum(1 for x in test_rows if x["target_id"] in top_items)
    hr10 = hits / max(len(test_rows), 1)

    result = {
        "num_test": len(test_rows),
        "topk": args.topk,
        "hr_at_k": hr10,
        "top_items": top_items
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
