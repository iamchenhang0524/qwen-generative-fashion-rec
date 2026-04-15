import json
from pathlib import Path

files = {
    "ID-only": "outputs/fair_compare_id_only.json",
    "ID+Type": "outputs/fair_compare_id_type.json",
    "ID+Type+Color": "outputs/fair_compare_id_type_color.json",
    "ID+Text(full)": "outputs/fair_compare.json",
}

result = {}

for name, path in files.items():
    p = Path(path)
    if not p.exists():
        result[name] = {"status": "missing"}
        continue

    with open(p, "r", encoding="utf-8") as f:
        x = json.load(f)

    result[name] = {
        "subset_num_eval": x["subset_num_eval"],
        "pop_hr@10": x["popularity_hr_at_k_same_subset"],
        "qwen_hr@10": x["qwen_eval"]["hr_at_k"],
        "qwen_mrr": x["qwen_eval"]["mrr"],
        "qwen_ndcg@10": x["qwen_eval"]["ndcg_at_k"],
    }

print(json.dumps(result, ensure_ascii=False, indent=2))
