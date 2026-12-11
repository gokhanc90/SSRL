"""Supervised fine-tuning baseline with the LoRA setup, prompt and training sources of the RL runs.

Every source-reference pair of ASSET validation is one example, and the loss covers only the reference and the closing
<|eot_id|>. The adapter is saved to <out>-Final.
  python train_sft.py --model meta-llama/Llama-3.2-1B-Instruct --lr 3e-4 --seed 42 --out runs/llama1b_sft_s42
Learning-rate choice: --dev-holdout 200 keeps a fixed sample of 200 sources out of training and reports the corpus
SARI of the final adapter on them (greedy outputs as in generate.py).
"""
import argparse
import json
import random

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments

from ssrl.data import training_items
from ssrl.prompts import build_messages


def examples(tok, items):
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    rows = []
    for _, src, refs in items:
        prompt = tok.apply_chat_template(build_messages("train", src), tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        for ref in refs:
            if ref:
                c_ids = tok(ref, add_special_tokens=False)["input_ids"] + [eot]
                rows.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids})
    return rows


def collate(pad_id):
    def f(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k], labels[i, :k], mask[i, :k] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}
    return f


def dev_sari(model_path, adapter, items):
    """Corpus SARI of the adapter's greedy outputs on held-out sources (fresh model, as in generate.py)."""
    from easse.sari import corpus_sari
    from peft import PeftModel

    from generate import generate, load_model
    from ssrl.prompts import LLAMA_DATE, clean_generation, render
    tok, base = load_model(model_path, "nf4")
    model = PeftModel.from_pretrained(base, adapter).eval()
    prompts = [render(tok, build_messages("train", s), LLAMA_DATE) for _, s, _ in items]
    preds = [clean_generation(r).replace("\n", " ").strip() for r in generate(tok, model, prompts, 32)]
    return corpus_sari([s for _, s, _ in items], preds, [[refs[r] for _, _, refs in items] for r in range(10)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dev-holdout", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    items = training_items()
    dev_ids = set(random.Random(0).sample([i for i, _, _ in items], args.dev_holdout)) if args.dev_holdout else set()
    train_items = [it for it in items if it[0] not in dev_ids]

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map="auto",
                                                 attn_implementation="sdpa", torch_dtype=torch.float32)
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                                             task_type="CAUSAL_LM"))
    targs = TrainingArguments(output_dir=args.out, learning_rate=args.lr, per_device_train_batch_size=16,
                              gradient_accumulation_steps=1, num_train_epochs=3, lr_scheduler_type="linear",
                              warmup_ratio=0.0, weight_decay=0.0, bf16=False, fp16=False, logging_steps=50,
                              save_strategy="epoch", seed=args.seed, data_seed=args.seed, report_to="none",
                              remove_unused_columns=False, dataloader_num_workers=0)
    trainer = Trainer(model=model, args=targs, train_dataset=Dataset.from_list(examples(tok, train_items)),
                      data_collator=collate(tok.pad_token_id))
    trainer.train()
    final = f"{args.out}-Final"
    trainer.save_model(final)
    tok.save_pretrained(final)

    if dev_ids:
        del trainer, model
        torch.cuda.empty_cache()
        sari = dev_sari(args.model, final, [it for it in items if it[0] in dev_ids])
        with open(f"{final}/dev_sari.json", "w") as f:
            json.dump({"lr": args.lr, "dev_sources": len(dev_ids), "sari": sari}, f)
        print(f"dev SARI (lr {args.lr:g}): {sari:.2f}")


if __name__ == "__main__":
    main()
