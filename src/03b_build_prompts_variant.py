import argparse
from pathlib import Path

from utils import read_jsonl, write_jsonl


def parse_item_text(item_text: str):
    # 格式: item_xxx | product_type | color | index_group
    parts = [x.strip() for x in item_text.split(" | ")]
    item_id = parts[0] if len(parts) > 0 else "unknown_item"
    product_type = parts[1] if len(parts) > 1 else "unknown_type"
    color = parts[2] if len(parts) > 2 else "unknown_color"
    index_group = parts[3] if len(parts) > 3 else "unknown_group"
    return item_id, product_type, color, index_group


def format_item(item_text: str, mode: str) -> str:
    item_id, product_type, color, index_group = parse_item_text(item_text)

    if mode == "id_only":
        return f"{item_id}"
    elif mode == "id_type":
        return f"{item_id} | {product_type}"
    elif mode == "id_type_color":
        return f"{item_id} | {product_type} | {color}"
    elif mode == "id_text":
        return f"{item_id} | {product_type} | {color} | {index_group}"
    else:
        raise ValueError(f"Unsupported mode: {mode}")


def build_prompt(history_texts, mode="id_only"):
    lines = []
    for i, text in enumerate(history_texts, 1):
        lines.append(f"{i}. {format_item(text, mode)}")
    history_block = "\n".join(lines)

    return (
        "You are a fashion e-commerce recommender.\n"
        "Given the user's purchase history, predict the next item ID.\n\n"
        f"Purchase history:\n{history_block}\n\n"
        "Next item ID:\n"
    )


def convert(in_file, out_file, mode):
    rows = read_jsonl(in_file)
    converted = []
    for row in rows:
        converted.append({
            "prompt": build_prompt(row["history_texts"], mode=mode),
            "completion": row["target_id"],
        })
    write_jsonl(out_file, converted)
    print(f"[{mode}] Converted {len(converted):,} -> {out_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", type=str, default="data/processed")
    parser.add_argument("--out_dir", type=str, default="data/processed")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["id_only", "id_type", "id_type_color", "id_text"],
        required=True,
    )
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = args.mode

    convert(in_dir / "train_samples.jsonl", out_dir / f"train_sft_{suffix}.jsonl", args.mode)
    convert(in_dir / "val_samples.jsonl", out_dir / f"val_sft_{suffix}.jsonl", args.mode)
    convert(in_dir / "test_samples.jsonl", out_dir / f"test_sft_{suffix}.jsonl", args.mode)


if __name__ == "__main__":
    main()
