# Lightweight Qwen-based Generative Sequential Recommendation for Fashion E-commerce

> A lightweight generative recommender built on **Qwen2.5-1.5B + QLoRA**, reformulating next-item recommendation as **item ID generation** in the fashion e-commerce setting.

## Highlights

- Reformulates **sequential recommendation** as a **generative next-item prediction** task
- Built on the **H&M fashion transaction dataset**
- Trained with **Qwen2.5-1.5B + 4-bit QLoRA** on a single GPU
- Systematically compares multiple input formulations:
  - `ID-only`
  - `ID+Type`
  - `ID+Type+Color`
  - `ID+Text(full)`
- Shows that under a lightweight training budget, **pure item-ID sequences provide the strongest signal**

---

## Problem Setup

Given a user's historical purchase sequence, predict the **next item ID**.

### Example

**Input**

```text
1. item_123456
2. item_987654
3. item_456789
```

**Output**

```text
item_135790
```

This project also explores metadata-augmented variants such as:

```text
item_123456 | dress
item_123456 | dress | black
item_123456 | dress | black | ladieswear
```

------

## Method

### Model

- **Base model:** Qwen2.5-1.5B
- **Fine-tuning:** QLoRA
- **Quantization:** 4-bit
- **Task:** causal language modeling over the target item ID

### Data

- Dataset: **H&M Personalized Fashion Recommendations**
- Files used:
  - `transactions_train.csv`
  - `articles.csv`

### Features

- Transaction sequence
- Item ID
- Product type
- Color group
- Index group

### Evaluation

- Ranking protocol: **1 positive + 99 negatives**
- Metrics:
  - **HR@10**
  - **MRR**
  - **NDCG@10**

------

## Main Results

### Same evaluation subset

| Variant             | HR@10     | MRR       | NDCG@10   |
| ------------------- | --------- | --------- | --------- |
| **ID-only**         | **0.616** | 0.369     | **0.416** |
| ID+Type             | 0.600     | **0.371** | 0.413     |
| ID+Type+Color       | 0.568     | 0.340     | 0.379     |
| ID+Text(full)       | 0.600     | 0.341     | 0.390     |
| Popularity baseline | 0.000     | -         | -         |

### Key Finding

Under the current lightweight setting:

- **ID-only** achieves the best overall performance
- `ID+Type` remains competitive
- adding more coarse metadata does **not** consistently improve recommendation quality
- naive text augmentation may introduce **noise** rather than gain

This suggests that in lightweight generative recommendation, **more metadata is not always better**.

------

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── src
│   ├── 01_prepare_hm.py
│   ├── 02_build_samples.py
│   ├── 03_build_prompts.py
│   ├── 03b_build_prompts_variant.py
│   ├── 04_train_lora.py
│   ├── 05_eval_hr10.py
│   ├── 06_pop_baseline.py
│   ├── 07_compare_same_subset.py
│   └── 08_merge_variant_results.py
└── outputs
    ├── popularity_metrics.json
    ├── qwen_eval.json
    ├── qwen_eval_id_only.json
    ├── qwen_eval_id_type.json
    ├── qwen_eval_id_type_color.json
    ├── fair_compare.json
    ├── fair_compare_id_only.json
    ├── fair_compare_id_type.json
    └── fair_compare_id_type_color.json
```

------

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare raw data

Place the following files under `data/raw/`:

- `transactions_train.csv`
- `articles.csv`

### 3. Build data

```bash
python src/01_prepare_hm.py
python src/02_build_samples.py
python src/03_build_prompts.py
```

### 4. Build prompt variants

```bash
python src/03b_build_prompts_variant.py --in_dir data/processed --out_dir data/processed --mode id_only
python src/03b_build_prompts_variant.py --in_dir data/processed --out_dir data/processed --mode id_type
python src/03b_build_prompts_variant.py --in_dir data/processed --out_dir data/processed --mode id_type_color
```

### 5. Train

```bash
python src/04_train_lora.py \
  --model_name /path/to/Qwen2.5-1.5B \
  --train_file data/processed/train_sft_id_only.jsonl \
  --val_file data/processed/val_sft_id_only.jsonl \
  --output_dir outputs/qwen_lora_id_only \
  --max_length 384 \
  --batch_size 2 \
  --grad_accum 8 \
  --lr 2e-4 \
  --epochs 1
```

### 6. Evaluate

```bash
python src/05_eval_hr10.py \
  --base_model /path/to/Qwen2.5-1.5B \
  --adapter_path outputs/qwen_lora_id_only \
  --train_file data/processed/train_sft_id_only.jsonl \
  --test_file data/processed/test_sft_id_only.jsonl \
  --out outputs/qwen_eval_id_only.json \
  --max_test_samples 300 \
  --num_negatives 99 \
  --topk 10 \
  --max_length 384 \
  --chunk_size 20
```

------

## Notes

- Raw data is **not included** in this repository
- Model checkpoints are **not included**
- This repository focuses on the **training / evaluation pipeline**
- All comparisons are reported on the **same evaluation subset**

------

## Limitations

- Only one main LLM family is tested
- No classical sequential recommendation baseline such as SASRec yet
- Evaluation uses sampled negatives instead of full-catalog ranking
- Effective evaluation subset is still relatively small

------

## Future Work

- Add stronger baselines such as **SASRec**
- Increase evaluation subset size
- Study **history length** effects
- Explore better metadata selection and compression
- Add user-side features
- Use harder negatives

------

## Takeaway

This project demonstrates that a lightweight LLM can serve as a practical **generative sequential recommender** for fashion e-commerce.

A key experimental takeaway is:

> In a lightweight setup, **pure item-ID sequences may already contain the strongest predictive signal**, while coarse metadata augmentation does not automatically improve performance.
