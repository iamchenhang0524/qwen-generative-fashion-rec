import json
from pathlib import Path


def normalize_text(x):
    if x is None:
        return "unknown"
    s = str(x).strip().lower()
    if s == "" or s == "nan" or s == "none":
        return "unknown"
    return s.replace("\n", " ").replace("\r", " ")


def build_prompt(history_texts):
    lines = []
    for i, text in enumerate(history_texts, 1):
        lines.append(f"{i}. {text}")
    history_block = "\n".join(lines)

    return (
        "You are a fashion e-commerce recommender.\n"
        "Given the user's purchase history, predict the next item ID.\n\n"
        f"Purchase history:\n{history_block}\n\n"
        "Next item ID:\n"
    )


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
