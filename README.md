# Lightweight Qwen-based Generative Sequential Recommendation for Fashion E-commerce

This project reformulates next-item recommendation as a conditional item ID generation task.

## Task
Given a user's historical purchase sequence, predict the next item ID.

## Dataset
- H&M Personalized Fashion Recommendations
- Transaction sequence + article metadata

## Method
- Base model: Qwen2.5-1.5B
- Fine-tuning: QLoRA
- Input variants:
  - ID-only
  - ID+Type
  - ID+Type+Color
  - ID+Text(full)

## Evaluation
- Ranking protocol: 1 positive + 99 negatives
- Metrics: HR@10, MRR, NDCG@10

## Main Results (same evaluation subset)
| Variant | HR@10 | MRR | NDCG@10 |
|---|---:|---:|---:|
| ID-only | 0.616 | 0.369 | 0.416 |
| ID+Type | 0.600 | 0.371 | 0.413 |
| ID+Type+Color | 0.568 | 0.340 | 0.379 |
| ID+Text(full) | 0.600 | 0.341 | 0.390 |
| Popularity baseline | 0.000 | - | - |

## Project Structure
- `src/01_prepare_hm.py`: preprocess H&M data
- `src/02_build_samples.py`: build train/val/test sequence samples
- `src/03_build_prompts.py`: build SFT prompts
- `src/03b_build_prompts_variant.py`: build prompt variants
- `src/04_train_lora.py`: QLoRA training
- `src/05_eval_hr10.py`: ranking evaluation
- `src/06_pop_baseline.py`: popularity baseline
- `src/07_compare_same_subset.py`: fair comparison on same subset
- `src/08_merge_variant_results.py`: merge variant results

## Notes
Raw data, model checkpoints, and private credentials are excluded from this repository.
