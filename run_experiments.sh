#!/usr/bin/env bash
# Every run of the paper, in order. Run from the repository root with the main environment (requirements.txt).
# LENS runs in its own environment (requirements-lens.txt); set LENS_PYTHON to its interpreter.
set -euo pipefail
LLAMA1B=meta-llama/Llama-3.2-1B-Instruct
LLAMA3B=meta-llama/Llama-3.2-3B-Instruct
LENS_PYTHON=${LENS_PYTHON:-.venv-lens/bin/python}
base() { [ "${1:0:7}" = llama1b ] && echo "$LLAMA1B" || echo "$LLAMA3B"; }

# 1. RL with the SARI+MB reward: GRPO (trl default beta 0), RLOO (trl default beta 0.05) and RLOO with beta 0, three
#    seeds; the single-reward runs (SARI only, MB only) with seed 42.
for m in 1b 3b; do
  for seed in 42 1 2; do
    python train_rl.py --model "$(base llama$m)" --trainer grpo --reward sari-mb --seed $seed --out runs/llama${m}_grpo_sari-mb_s$seed
    python train_rl.py --model "$(base llama$m)" --trainer rloo --reward sari-mb --seed $seed --out runs/llama${m}_rloo_sari-mb_s$seed
    python train_rl.py --model "$(base llama$m)" --trainer rloo --reward sari-mb --seed $seed --beta 0 \
        --out runs/llama${m}_rloo_sari-mb_b0_s$seed
  done
  for trainer in grpo rloo; do
    for reward in sari mb; do
      python train_rl.py --model "$(base llama$m)" --trainer $trainer --reward $reward --seed 42 \
          --out runs/llama${m}_${trainer}_${reward}_s42
    done
  done
done

# 2. SFT. Learning rate: the dev SARI of 200 held-out sources (3e-4 was the best for both models); then three seeds.
for m in 1b 3b; do
  for lr in 2e-5 1e-4 3e-4 1e-3; do
    python train_sft.py --model "$(base llama$m)" --lr $lr --dev-holdout 200 --out runs/dev/llama${m}_sft_lr$lr
  done
  for seed in 42 1 2; do
    python train_sft.py --model "$(base llama$m)" --lr 3e-4 --seed $seed --out runs/llama${m}_sft_s$seed
  done
done

# 3. Greedy outputs on the 359 test sources of ASSET and TurkCorpus.
for adapter in runs/*-Final; do
  name=$(basename "$adapter" -Final)
  folder=$([[ $name == *_sft_* ]] && echo sft || echo rl)
  python generate.py --model "$(base "$name")" --adapter "$adapter" --out outputs/$folder/$name.txt
done
python generate.py --model $LLAMA1B --out outputs/prompted/llama1b_start.txt
python generate.py --model $LLAMA3B --out outputs/prompted/llama3b_start.txt
python generate.py --model $LLAMA3B --prompt asset5 --out outputs/prompted/llama3b_5shot.txt
python generate.py --model google/gemma-3-4b-it --prompt asset5 --out outputs/prompted/gemma3_4b_5shot.txt
python generate.py --model Qwen/Qwen3-4B-Instruct-2507 --prompt asset5 --out outputs/prompted/qwen3_4b_5shot.txt
python generate.py --model microsoft/Phi-4-mini-instruct --prompt asset0 --out outputs/prompted/phi4mini_0shot.txt
python generate.py --model microsoft/Phi-4-mini-instruct --prompt asset5 --out outputs/prompted/phi4mini_5shot.txt

# 4. Per-sentence scores and the tables (a new scores folder, since the released scores/ is skipped file by file).
python evaluate_outputs.py --scores new_scores
"$LENS_PYTHON" evaluate_lens.py --scores new_scores
python analyze.py --scores new_scores --out tables

# 5. Out-of-domain test on Med-EASi (test.csv of https://huggingface.co/datasets/cbasu/Med-EASi; see README).
python -m ssrl.data data/medeasi/test.csv
for adapter in runs/*-Final; do
  name=$(basename "$adapter" -Final)
  python generate.py --model "$(base "$name")" --adapter "$adapter" --dataset medeasi --out medeasi_outputs/$name.txt
done
for spec in "$LLAMA1B train llama1b_start" "$LLAMA3B train llama3b_start" "$LLAMA3B asset5 llama3b_5shot" \
            "google/gemma-3-4b-it asset5 gemma3_4b_5shot" "Qwen/Qwen3-4B-Instruct-2507 asset5 qwen3_4b_5shot" \
            "microsoft/Phi-4-mini-instruct asset0 phi4mini_0shot" "microsoft/Phi-4-mini-instruct asset5 phi4mini_5shot"; do
  read -r model prompt name <<< "$spec"
  python generate.py --model "$model" --prompt "$prompt" --dataset medeasi --out medeasi_outputs/$name.txt
done
python evaluate_outputs.py --dataset medeasi --outputs medeasi_outputs --scores medeasi_scores
"$LENS_PYTHON" evaluate_lens.py --dataset medeasi --outputs medeasi_outputs --scores medeasi_scores
python analyze.py --dataset medeasi --outputs medeasi_outputs --scores medeasi_scores --out tables_medeasi
