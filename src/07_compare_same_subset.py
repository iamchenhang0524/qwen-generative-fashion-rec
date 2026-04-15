import argparse
import json
from collections import Counter
from pathlib import Path

from utils import read_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, default="data/processed/train_sft.jsonl")
    parser.add_argument("--test_file", type=str, default="data/processed/test_sft.jsonl")
    parser.add_argument("--qwen_eval_file", type=str, default="outputs/qwen_eval.json")
    parser.add_argument("--max_test_samples", type=int, default=300)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--out", type=str, default="outputs/fair_compare.json")
    args = parser.parse_args()

    train_rows = read_jsonl(args.train_file)
    test_rows = read_jsonl(args.test_file)[: args.max_test_samples]

    # 训练集 item pool，与 Qwen 评测脚本保持一致
    item_pool = sorted(list({row["completion"] for row in train_rows}))
    item_pool_set = set(item_pool)

    # 热门榜
    counter = Counter(row["completion"] for row in train_rows)
    popular_topk = [item for item, _ in counter.most_common(args.topk)]

    # 与 Qwen 一致：只保留 target 在训练 item_pool 中的样本
    filtered_test = [row for row in test_rows if row["completion"] in item_pool_set]

    pop_hits = sum(1 for row in filtered_test if row["completion"] in popular_topk)
    pop_hr = pop_hits / max(len(filtered_test), 1)

    result = {
        "subset_num_eval": len(filtered_test),
        "topk": args.topk,
        "popularity_hr_at_k_same_subset": pop_hr,
        "popularity_top_items": popular_topk,
    }

    qwen_eval_path = Path(args.qwen_eval_file)
    if qwen_eval_path.exists():
        with open(qwen_eval_path, "r", encoding="utf-8") as f:
            qwen_eval = json.load(f)
        result["qwen_eval"] = qwen_eval

        if len(filtered_test) == qwen_eval.get("num_eval", -1):
            result["fair_comparison_ready"] = True
        else:
            result["fair_comparison_ready"] = False
            result["warning"] = (
                f"subset_num_eval={len(filtered_test)} but qwen num_eval={qwen_eval.get('num_eval')}; "
                "check whether max_test_samples or filtering logic differs."
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
