#!/usr/bin/env bash
set -e

cd /data/home/ch/genrec_v1
source .venv/bin/activate

mkdir -p data/raw

kaggle competitions download \
  -c h-and-m-personalized-fashion-recommendations \
  -f transactions_train.csv \
  -p data/raw

kaggle competitions download \
  -c h-and-m-personalized-fashion-recommendations \
  -f articles.csv \
  -p data/raw

cd data/raw

[ -f transactions_train.csv.zip ] && unzip -o transactions_train.csv.zip
[ -f articles.csv.zip ] && unzip -o articles.csv.zip

ls -lh transactions_train.csv articles.csv
