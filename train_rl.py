"""GRPO or RLOO training of a LoRA adapter on the ASSET validation set (trl 0.25.1).

  python train_rl.py --model meta-llama/Llama-3.2-3B-Instruct --trainer grpo --reward sari-mb --seed 42 \
      --out runs/llama3b_grpo_sari-mb_s42
The adapter is saved to <out>-Final. Without --beta, each trainer keeps its trl default KL coefficient
(GRPO 0.0, RLOO 0.05); the paper also trains RLOO with --beta 0.
"""
import argparse

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer, RLOOConfig, RLOOTrainer

from ssrl.data import training_items
from ssrl.prompts import build_messages
from ssrl.rewards import MeaningBERT, make_meaningbert_reward, sari_reward

TRAINERS = {"grpo": (GRPOConfig, GRPOTrainer), "rloo": (RLOOConfig, RLOOTrainer)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face id or local folder (Llama-3.2-1B/3B-Instruct)")
    ap.add_argument("--trainer", choices=list(TRAINERS), default="grpo")
    ap.add_argument("--reward", choices=["sari", "mb", "sari-mb"], default="sari-mb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--beta", type=float, default=None, help="KL coefficient (default: the trl default)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map="auto",
                                                 attn_implementation="sdpa", torch_dtype=torch.float32)
    model = prepare_model_for_kbit_training(model)
    # Kept from the paper's script, without effect on sampling: the trainers build their own generation config from
    # the trl defaults (temperature 1.0, top-p 1.0). transformers 4.57 replaces these defaults with the model's values
    # only for checkpoints saved with transformers 4.50 or later, and the Llama 3.2 files are older.
    gc = model.generation_config
    gc.do_sample, gc.temperature, gc.top_p, gc.repetition_penalty = True, 0.9, 0.95, 1.0
    gc.max_new_tokens, gc.pad_token_id = 64, tok.pad_token_id
    gc.eos_token_id = [tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")]

    # The prompts are rendered without a fixed date, so the Llama template writes the date of the run into them.
    dataset = Dataset.from_list([
        {"prompt": tok.apply_chat_template(build_messages("train", src), tokenize=False, add_generation_prompt=True),
         "complex_raw": src, "simple": refs}
        for _, src, refs in training_items()])

    rewards = []
    if args.reward in ("sari", "sari-mb"):
        rewards.append(sari_reward)
    if args.reward in ("mb", "sari-mb"):
        rewards.append(make_meaningbert_reward(MeaningBERT()))

    config_cls, trainer_cls = TRAINERS[args.trainer]
    cfg = dict(output_dir=args.out, learning_rate=1e-5, per_device_train_batch_size=4, gradient_accumulation_steps=1,
               num_generations=4, max_completion_length=64, bf16=False, logging_steps=1000, num_train_epochs=3,
               save_strategy="epoch", seed=args.seed)
    if args.beta is not None:
        cfg["beta"] = args.beta
    trainer = trainer_cls(model=model, reward_funcs=rewards, args=config_cls(**cfg), train_dataset=dataset,
                          peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                                                 task_type="CAUSAL_LM"),
                          processing_class=tok)
    trainer.train()
    trainer.save_model(f"{args.out}-Final")
    tok.save_pretrained(f"{args.out}-Final")


if __name__ == "__main__":
    main()
