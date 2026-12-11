"""Greedy outputs of a prompted model or of a trained LoRA adapter, one cleaned line per test source.

  python generate.py --model meta-llama/Llama-3.2-3B-Instruct --adapter runs/llama3b_grpo_sari-mb_s42-Final \
      --out outputs/rl/llama3b_grpo_sari-mb_s42.txt
  python generate.py --model Qwen/Qwen3-4B-Instruct-2507 --prompt asset5 --out outputs/prompted/qwen3_4b_5shot.txt
  python generate.py --model ... --dataset medeasi --out medeasi_outputs/<name>.txt     (see README)
"""
import argparse
import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from ssrl.data import load_asset_valid, load_test, write_lines
from ssrl.prompts import LLAMA_DATE, build_messages, clean_generation, few_shot_examples, render

EOS_TOKENS = ["<|eot_id|>", "<|end_of_text|>", "<end_of_turn>", "<|im_end|>", "<|endoftext|>", "<|end|>"]


def load_model(path, precision):
    """Llama models (and every adapter) in 4-bit NF4 with fp16 compute, the other families in bf16."""
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    kw = dict(device_map="auto")
    if precision == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
        kw["dtype"] = torch.float16
    else:
        kw["dtype"] = torch.bfloat16
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **kw)
    except (ValueError, KeyError):                     # Gemma 3 4B is a multimodal checkpoint
        from transformers import Gemma3ForConditionalGeneration
        model = Gemma3ForConditionalGeneration.from_pretrained(path, **kw)
    return tok, model.eval()


def eos_ids(tok, model):
    ids = set()
    g = model.generation_config.eos_token_id
    ids.update(g if isinstance(g, (list, tuple)) else [g] if g is not None else [])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    for t in EOS_TOKENS:
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id and i >= 0:
            ids.add(i)
    return sorted(ids)


@torch.no_grad()
def generate(tok, model, prompts, batch_size, max_new_tokens=64, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    kw = dict(max_new_tokens=max_new_tokens, min_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id,
              eos_token_id=eos_ids(tok, model))
    out = []
    for b in range(0, len(prompts), batch_size):
        # the chat template already contains the special tokens (e.g. BOS)
        enc = tok(prompts[b:b + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, **kw)
        out += [tok.decode(row, skip_special_tokens=True) for row in gen[:, enc["input_ids"].shape[1]:]]
        print(f"  {min(b + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face id or local folder of the (base) model")
    ap.add_argument("--adapter", help="LoRA adapter folder (<run>-Final of train_rl.py / train_sft.py)")
    ap.add_argument("--prompt", default="train", choices=["train", "asset0", "asset5"])
    ap.add_argument("--dataset", default="asset", choices=["asset", "medeasi"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    is_llama = "llama" in args.model.lower()
    precision = "nf4" if (is_llama or args.adapter) else "bf16"
    tok, model = load_model(args.model, precision)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()

    sources = load_test(args.dataset)[0]           # ASSET and TurkCorpus share the 359 test sources
    shots = None
    if args.prompt == "asset5":
        shots = few_shot_examples(*load_asset_valid())
    prompts = [render(tok, build_messages(args.prompt, s, shots), LLAMA_DATE if is_llama else None) for s in sources]
    batch_size = max(4, args.batch_size // 2) if args.prompt == "asset5" else args.batch_size
    raw = generate(tok, model, prompts, batch_size, max_new_tokens=256 if args.dataset == "medeasi" else 64)
    write_lines(args.out, [clean_generation(r).replace("\n", " ").strip() for r in raw])
    print(f"saved {args.out} ({len(raw)} lines)")


if __name__ == "__main__":
    main()
