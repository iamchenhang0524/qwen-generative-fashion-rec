import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from utils import read_jsonl


@torch.no_grad()
def score_candidates(model, tokenizer, prompt, candidates, max_length=384):
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    batch_input_ids = []
    batch_attention_mask = []
    batch_labels = []

    for cand in candidates:
        cand_ids = tokenizer(cand, add_special_tokens=False).input_ids + [eos_id]
        max_prompt_len = max_length - len(cand_ids)
        if max_prompt_len <= 0:
            continue

        cur_prompt_ids = prompt_ids[-max_prompt_len:] if len(prompt_ids) > max_prompt_len else prompt_ids
        input_ids = cur_prompt_ids + cand_ids
        labels = [-100] * len(cur_prompt_ids) + cand_ids
        attention_mask = [1] * len(input_ids)

        batch_input_ids.append(input_ids)
        batch_labels.append(labels)
        batch_attention_mask.append(attention_mask)

    max_len = max(len(x) for x in batch_input_ids)

    input_ids_t = []
    labels_t = []
    attention_mask_t = []

    for input_ids, labels, attention_mask in zip(batch_input_ids, batch_labels, batch_attention_mask):
        pad_len = max_len - len(input_ids)
        input_ids_t.append(input_ids + [pad_id] * pad_len)
        labels_t.append(labels + [-100] * pad_len)
        attention_mask_t.append(attention_mask + [0] * pad_len)

    device = model.device
    input_ids_t = torch.tensor(input_ids_t, dtype=torch.long, device=device)
    labels_t = torch.tensor(labels_t, dtype=torch.long, device=device)
    attention_mask_t = torch.tensor(attention_mask_t, dtype=torch.long, device=device)

    outputs = model(input_ids=input_ids_t, attention_mask=attention_mask_t)
    logits = outputs.logits

    shift_logits = logits[:, :-1, :]
    shift_labels = labels_t[:, 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    mask = shift_labels != -100
    gather_labels = shift_labels.masked_fill(~mask, 0)

    token_logps = log_probs.gather(-1, gather_labels.unsqueeze(-1)).squeeze(-1)
    seq_logps = (token_logps * mask).sum(dim=-1)

    return seq_logps.detach().float().cpu().tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--adapter_path", type=str, default="outputs/qwen_lora")
    parser.add_argument("--train_file", type=str, default="data/processed/train_sft.jsonl")
    parser.add_argument("--test_file", type=str, default="data/processed/test_sft.jsonl")
    parser.add_argument("--out", type=str, default="outputs/qwen_eval.json")
    parser.add_argument("--max_test_samples", type=int, default=300)
    parser.add_argument("--num_negatives", type=int, default=99)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--chunk_size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    print("Loading tokenizer...")
    tok_source = args.adapter_path if Path(args.adapter_path).exists() else args.base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    print("Loading base model in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map={"": 0},
        trust_remote_code=True,
        torch_dtype=compute_dtype,
        local_files_only=True,
    )

    print("Loading adapter...")
    model = PeftModel.from_pretrained(
    base_model,
    args.adapter_path,
    autocast_adapter_dtype=False,
)
    model.eval()

    train_rows = read_jsonl(args.train_file)
    test_rows = read_jsonl(args.test_file)[: args.max_test_samples]

    item_pool = sorted(list({row["completion"] for row in train_rows}))
    item_pool_set = set(item_pool)

    hits = 0
    reciprocal_ranks = []
    ndcgs = []
    valid_count = 0

    print("Evaluating...")
    for row in tqdm(test_rows):
        prompt = row["prompt"]
        pos_item = row["completion"]

        if pos_item not in item_pool_set:
            continue

        negatives = []
        while len(negatives) < args.num_negatives:
            x = random.choice(item_pool)
            if x != pos_item and x not in negatives:
                negatives.append(x)

        candidates = [pos_item] + negatives
        random.shuffle(candidates)

        scores = []
        for i in range(0, len(candidates), args.chunk_size):
            chunk = candidates[i:i + args.chunk_size]
            chunk_scores = score_candidates(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                candidates=chunk,
                max_length=args.max_length,
            )
            scores.extend(list(zip(chunk, chunk_scores)))

        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        ranked_items = [x[0] for x in scores]

        rank = ranked_items.index(pos_item) + 1
        valid_count += 1

        if rank <= args.topk:
            hits += 1
            ndcgs.append(1.0 / math.log2(rank + 1))
        else:
            ndcgs.append(0.0)

        reciprocal_ranks.append(1.0 / rank)

    hr = hits / max(valid_count, 1)
    mrr = sum(reciprocal_ranks) / max(valid_count, 1)
    ndcg = sum(ndcgs) / max(valid_count, 1)

    result = {
        "num_eval": valid_count,
        "num_negatives": args.num_negatives,
        "topk": args.topk,
        "hr_at_k": hr,
        "mrr": mrr,
        "ndcg_at_k": ndcg,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
