# Critic-Free RL for Sentence Simplification

Code, system outputs and per-sentence scores of the paper *A Controlled and Risk-Sensitive Comparison of Critic-Free
Reinforcement Learning with Supervised Fine-Tuning and Prompting for Sentence Simplification*.

Llama-3.2-1B/3B-Instruct models are trained with GRPO and RLOO on the ASSET validation set (LoRA on 4-bit NF4 models,
`trl` 0.25.1). The reward combines SARI with a composite MeaningBERT v2 term. The trained models are compared with
supervised fine-tuning (SFT), prompted LLMs and classic systems on ASSET and TurkCorpus. The Med-EASi test split is an
out-of-domain test without the classic systems.

## Contents

```
ssrl/
  data.py              ASSET and TurkCorpus (files of easse), Med-EASi
  prompts.py           prompts, few-shot examples, output cleaning
  rewards.py           SARI reward and composite MeaningBERT v2 reward (Algorithms 1 and 2)
  metrics.py           NLI, CoLA, edit operations, sentence-level SARI statistics
  stats.py             TRisk, paired bootstrap, Welch's t-test
train_rl.py            GRPO and RLOO training
train_sft.py           SFT training and the dev-set learning-rate choice
generate.py            greedy outputs of a trained adapter or a prompted model
evaluate_outputs.py    per-sentence MeaningBERT v2, NLI and CoLA scores
evaluate_lens.py       per-sentence LENS and LENS-SALSA scores (separate environment)
analyze.py             tables, tests and the TRisk figure
run_experiments.sh     every run of the paper, in order
outputs/               outputs on the ASSET/TurkCorpus test sources; aggregate Med-EASi scores
scores/                per-sentence scores of every system
data/asset_test_metric_overlap.json   test sources that occur in the public data of MeaningBERT and LENS
```

## Outputs and scores

Each output file has one line per test source, in the order of the 359 sources that ASSET and TurkCorpus share
(easse `asset_test` and `turkcorpus_test`). All outputs use greedy decoding, and `_s<seed>` is the training seed.

| Files | System |
|---|---|
| `outputs/rl/llama{1b,3b}_grpo_sari-mb_s{42,1,2}.txt` | GRPO, SARI+MB reward, β = 0 (the `trl` default) |
| `outputs/rl/llama{1b,3b}_rloo_sari-mb_s{42,1,2}.txt` | RLOO, SARI+MB reward, β = 0.05 (the `trl` default) |
| `outputs/rl/llama{1b,3b}_rloo_sari-mb_b0_s{42,1,2}.txt` | RLOO, SARI+MB reward, β = 0 |
| `outputs/rl/llama{1b,3b}_{grpo,rloo}_{sari,mb}_s42.txt` | single-reward runs (SARI only, MB only), default β |
| `outputs/sft/llama{1b,3b}_sft_s{42,1,2}.txt` | SFT |
| `outputs/prompted/llama{1b,3b}_start.txt` | Llama start models with the prompt of the trained models |
| `outputs/prompted/{llama3b,gemma3_4b,qwen3_4b,phi4mini}_5shot.txt`, `phi4mini_0shot.txt` | prompted LLMs with the ASSET instruction (demonstrations in `few_shot_examples.json`) |

`scores/<system>.csv` has the columns `mb_asset` and `mb_turk` (MeaningBERT v2, best score over the ASSET and the
TurkCorpus references), `nli` (entailment probability from the source to the output) and `cola` (probability of an
acceptable sentence). `scores/<system>.lens.csv` has `lens` (against the ASSET references) and `salsa` (LENS-SALSA).
The scores cover every output file and the four classic systems shipped with easse (Hybrid, Dress, Dress-Ls, ACCESS),
whose tokenized outputs are detokenized before NLI, CoLA and LENS.

Med-EASi does not state a license, so its outputs are not redistributed. `outputs/med_easi_scores.csv` gives the
scores of every configuration on its 300 test sources (means and standard deviations over the seeds).

## Reproducing the tables

```bash
python analyze.py          # outputs/ + scores/ -> tables/ (CPU, about two minutes)
```

| File | Content |
|---|---|
| `tables/scores.csv` | every metric per configuration, mean and standard deviation over the seeds (Tables 1-4) |
| `tables/runs.csv` | every metric per output file |
| `tables/bootstrap_sari.csv` | paired bootstrap of the SARI differences (10,000 resamples) |
| `tables/welch.csv` | Welch's t-tests over the seeds |
| `tables/paired_t.csv` | paired t-tests of the seed-42 runs with different rewards (Section 5.3) and of the trained models against their start models (Section 5.5 for Med-EASi) |
| `tables/truncation.csv` | deletion-only outputs against a length-matched truncation (Section 5.4) |
| `tables/subsets.csv` | MeaningBERT and NLI on the 27 sources outside CSMD and SimpEval, LENS on the 259 sources outside SimpEval (Section 4.4) |
| `tables/trisk.csv`, `tables/trisk_curves.pdf` | TRisk of the 3B GRPO model (Table 6 and the TRisk figure) |

`data/asset_test_metric_overlap.json` lists the test sources (`asset_test-<line number>`) that occur in the public data of the
learned metrics. `csmd` has 319 sources and refers to the train, dev and test files of
[CSMD](https://huggingface.co/datasets/davebulaval/CSMD) (MeaningBERT, revision 4d64b42f). `simpeval_asset` has 100 sources and
refers to `data/simpeval_past.csv` of the [LENS repository](https://github.com/Yao-Dou/LENS) (commit 8779d9b6). `clean` has the
27 sources that occur in neither. Two sentences match when they are equal after lower-casing and removing everything except
letters and digits. The training split of MeaningBERT v2 is not published, so the lists give an upper bound.

## Environments

Main environment (Python 3.12 and a CUDA GPU for training and scoring):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

LENS environment (Python 3.11), used only by `evaluate_lens.py`:

```bash
python3.11 -m venv .venv-lens
.venv-lens/bin/pip install -r requirements-lens.txt
.venv-lens/bin/pip install --no-deps -e "git+https://github.com/feralvam/easse.git@6a4352ec299ed03fda8ee45445ca43d9c7673e89#egg=easse"
```

The NLI and CoLA scores of the paper were computed with `transformers` 5.17 and `torch` 2.6; `evaluate_outputs.py`
also runs in the main environment.

## Running the experiments

`run_experiments.sh` lists every run in order: RL, SFT, generation, scoring, analysis and the Med-EASi test. Example:

```bash
python train_rl.py --model meta-llama/Llama-3.2-3B-Instruct --trainer grpo --reward sari-mb --seed 42 \
    --out runs/llama3b_grpo_sari-mb_s42
python generate.py --model meta-llama/Llama-3.2-3B-Instruct --adapter runs/llama3b_grpo_sari-mb_s42-Final \
    --out outputs/rl/llama3b_grpo_sari-mb_s42.txt
```

- RL: LoRA (r 16, alpha 32, dropout 0.05) on the 4-bit NF4 model, learning rate 1e-5, 3 epochs, batch size 4, 4
  completions per prompt of up to 64 tokens, sampled with the `trl` defaults (temperature 1.0, top-p 1.0). Without
  `--beta`, `trl` uses β = 0 for GRPO and β = 0.05 for RLOO.
- SFT: the same LoRA setup, prompt and training sources, one example per source-reference pair, learning rate 3e-4
  (chosen on 200 held-out sources), 3 epochs, batch size 16.
- Generation: greedy decoding with up to 64 new tokens (256 on Med-EASi). The Llama chat template writes the current
  date into the prompt; generation fixes it to 29 Jul 2026, whereas the training prompts contain the date of the run.
- MeaningBERT v2: `davebulaval/MeaningBERT`, subfolder `large`, revision 6c4bde0f (reward and evaluation). NLI:
  `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`. CoLA: `textattack/roberta-base-CoLA`.

## Med-EASi

Download `test.csv` of [cbasu/Med-EASi](https://huggingface.co/datasets/cbasu/Med-EASi) to `data/medeasi/test.csv` and
run

```bash
python -m ssrl.data data/medeasi/test.csv      # writes data/medeasi/medeasi.test.src and medeasi.test.ref
```

Step 5 of `run_experiments.sh` then generates, scores and analyzes the Med-EASi outputs.

## Earlier version

The outputs and scripts of the earlier version of this repository are available at commit `a4b12a0`.
