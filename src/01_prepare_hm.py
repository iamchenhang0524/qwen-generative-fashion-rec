import argparse
from pathlib import Path

import pandas as pd
from utils import normalize_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transactions", type=str, default="data/raw/transactions_train.csv")
    parser.add_argument("--articles", type=str, default="data/raw/articles.csv")
    parser.add_argument("--out", type=str, default="data/processed/interactions.csv")
    parser.add_argument("--min_item_freq", type=int, default=5)
    parser.add_argument("--min_user_inter", type=int, default=5)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading transactions...")
    tx = pd.read_csv(
        args.transactions,
        usecols=["t_dat", "customer_id", "article_id"],
        dtype={"customer_id": str, "article_id": str},
        parse_dates=["t_dat"],
    )

    print("Loading articles...")
    art = pd.read_csv(
        args.articles,
        usecols=["article_id", "product_type_name", "colour_group_name", "index_group_name"],
        dtype={"article_id": str},
    )

    for col in ["product_type_name", "colour_group_name", "index_group_name"]:
        art[col] = art[col].map(normalize_text)

    print("Merging...")
    df = tx.merge(art, on="article_id", how="left")

    for col in ["product_type_name", "colour_group_name", "index_group_name"]:
        df[col] = df[col].map(normalize_text)

    df["item_id"] = "item_" + df["article_id"].astype(str)
    df["item_text"] = (
        df["item_id"]
        + " | "
        + df["product_type_name"]
        + " | "
        + df["colour_group_name"]
        + " | "
        + df["index_group_name"]
    )

    print("Filtering items...")
    item_cnt = df["article_id"].value_counts()
    keep_items = set(item_cnt[item_cnt >= args.min_item_freq].index)
    df = df[df["article_id"].isin(keep_items)].copy()

    print("Filtering users...")
    user_cnt = df["customer_id"].value_counts()
    keep_users = set(user_cnt[user_cnt >= args.min_user_inter].index)
    df = df[df["customer_id"].isin(keep_users)].copy()

    df = df.sort_values(["customer_id", "t_dat", "article_id"]).reset_index(drop=True)
    df = df[["customer_id", "t_dat", "article_id", "item_id", "item_text"]]

    df.to_csv(out_path, index=False)

    print(f"Saved to {out_path}")
    print(f"Rows:  {len(df):,}")
    print(f"Users: {df['customer_id'].nunique():,}")
    print(f"Items: {df['article_id'].nunique():,}")


if __name__ == "__main__":
    main()
