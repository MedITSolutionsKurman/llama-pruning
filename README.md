# Llama-Pruning

![Llama-pruning-image](/assets/llama-pruning.jpg "Llama pruning")

A structured pruning toolkit for **dense** and **Mixture-of-Experts (MoE)** LLMs — supporting automatic architecture discovery, activation-aware width pruning with closed-form Ridge reconstruction, Base-vs-Final (SFT movement) pruning, hybrid depth + width pruning, logit distillation recovery, and **lossless REAP expert slicing** for natively quantized NVFP4/MXFP8 MoE checkpoints.

Originally based on the work of [Pere Martra](https://github.com/peremartra) and expanded by [Mariusz Kurman](https://github.com/mkurman).

- Blog post: [Model Pruning: A New Approach](https://mkurman.substack.com/p/model-pruning-a-new-approach)
- Original work: [Large-Language-Model-Notebooks-Course](https://github.com/peremartra/Large-Language-Model-Notebooks-Course/blob/main/6-PRUNING/6_3_pruning_structured_llama3.2-1b_OK.ipynb)
- Pere Martra's book: [Large Language Models: Apply and Implement Strategies for Large Language Models](https://amzn.to/4eanT1g)

## Table of Contents

- [Highlights](#highlights)
- [Published Pruned Models](#published-pruned-models)
- [Installation](#installation)
- [Dense Pruning Quickstart](#dense-pruning-quickstart)
- [MoE Expert Pruning (REAP + Lossless NVFP4/MXFP8 Slicing)](#moe-expert-pruning-reap--lossless-nvfp4mxfp8-slicing)
- [Pruning Methods](#pruning-methods)
- [Key CLI Arguments](#key-cli-arguments)
- [Running Tests](#running-tests)
- [License](#license)

## Highlights

- **Automatic Architecture Discovery**: Detects dense MLP topologies automatically without hardcoded Llama layer names — `GATED_SEPARATE` (`gate_proj`/`up_proj`/`down_proj`: Llama, Qwen, Qwen3.5, Mistral, Gemma, SmolLM), `GATED_FUSED` (`gate_up_proj`/`down_proj`: Phi-3/4, BrainCell), and `STANDARD_2LAYER` (`fc1`/`fc2`: GPT-2, OPT, Falcon), including multimodal VLM decoder wrappers.
- **Activation-Aware Dense Pruning + Ridge Reconstruction**: Exact post-SiLU output saliency (`swiglu_output`), OBS (`obs`), Wanda (`wanda`), 1D activation-Taylor (`taylor_act`), and closed-form damped Ridge `down_proj` compensation (`--use_ridge_reconstruction`) with sequential layer-by-layer calibration (`--sequential_calibration`).
- **Base-vs-Final SFT Pruning**: Compares a post-trained model against its pre-SFT base (`--base_model_path`) via weight-decay-adjusted signed movement (`sft_movement`) and hybrid `sft_wanda` / `sft_obs` scorers so fine-tuned capabilities are preserved.
- **Hybrid Depth + Width Pruning**: Drop redundant decoder layers (`--prune_layers`) via greedy leave-one-out forward KL or Block Influence before MLP width pruning, with automatic `layer_idx` re-indexing and per-layer config list slicing (e.g. `layer_types`).
- **MoE REAP Expert Pruning & Lossless Safetensors Slicing**: Generic MoE discovery for 3D-fused (`Inkling2Loop`, `Qwen3Moe`, `Qwen3.5Moe`, `Mixtral`) and `ModuleList` (`DeepSeek`, `BailingMoe`, `OLMoE`) models, supporting looped transformers, `accelerate` CPU/GPU offload hooks, direct NVFP4/MXFP8 expert slicing with zero requantization loss, and optional vision-tower stripping.
- **Evaluation & Recovery**: Multi-sample `CorpusEvaluator` (perplexity, top-K forward KL, top-1 agreement, final-layer hidden cosine) and Minitron-style logit KD recovery (`kd_mlp_only`, `kd_full`).

## Published Pruned Models

Zero-shot pruned checkpoints built with this repository and ready for vLLM / Transformers:

| Model | Base Model | Compression | Size | Method & Notes |
|---|---|---|---|---|
| [`mkurman/Qwen3.5-4B-llama-prune-20`](https://huggingface.co/mkurman/Qwen3.5-4B-llama-prune-20) | `Qwen/Qwen3.5-4B` | `4.54B → 4.10B` (`32L × 7424`) | `7.7 GB` BF16 | `swiglu_output` + seq Ridge (`d=0.5`), `65k` cal toks; MMLU-200 `67.0%` vs `71.0%` (`94.4%` retained), `KL=0.2617` |
| [`mkurman/Inkling-2-Mini-llama-prune-38`](https://huggingface.co/mkurman/Inkling-2-Mini-llama-prune-38) | `thinkingmachines/Inkling-2-Mini` | `26.4B → 17.21B` (`80/128` experts) | `13.64 GB` NVFP4/MXFP8 | Lossless REAP expert slicing (`93.42%` energy retained), **multimodal (vision intact)**, fits 24 GB GPU |
| [`mkurman/Inkling-2-Mini-llama-prune-38-text`](https://huggingface.co/mkurman/Inkling-2-Mini-llama-prune-38-text) | `thinkingmachines/Inkling-2-Mini` | `26.4B → 16.89B` (`80/128` experts) | `13.01 GB` NVFP4/MXFP8 | Lossless REAP expert slicing + vision stripped; `91.9%` on completed MMLU-50 chains, 64k context on 24 GB GPU |

## Installation

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```sh
git clone https://github.com/MedITSolutionsKurman/llama-pruning.git
cd llama-pruning
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
```

Or with standard `venv` + `pip`:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** For `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`), install `transformers>=5.23.0` (and `vllm>=0.35.0` for serving).

## Dense Pruning Quickstart

### 1. Recommended: `swiglu_output` + Sequential Ridge Reconstruction

```sh
PYTHONPATH=.:src .venv/bin/python src/main.py \
  --model_name Qwen/Qwen3.5-4B \
  --dtype bfloat16 \
  --prune_method swiglu_output \
  --prune_percent 0.2 \
  --use_ridge_reconstruction --ridge_damping 0.5 \
  --sequential_calibration \
  --calibration_dataset angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k \
  --calibration_dataset_size 64 --calibration_max_length 1024 \
  --eval_dataset angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k \
  --eval_dataset_size 32 --eval_max_length 512 \
  --output ./pruned_qwen35_4b_20pct
```

### 2. Base-vs-Final SFT Pruning (`sft_movement` / `sft_obs`)

Protect neurons changed during post-training when the pre-SFT base checkpoint is available:

```sh
PYTHONPATH=.:src .venv/bin/python src/main.py \
  --model_name Qwen/Qwen3.5-9B \
  --base_model_path Qwen/Qwen3.5-9B-Base \
  --dtype bfloat16 \
  --prune_method sft_obs --sft_delta_beta 0.15 \
  --prune_percent 0.25 \
  --use_ridge_reconstruction --ridge_damping 0.5 \
  --sequential_calibration \
  --calibration_dataset angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k \
  --calibration_dataset_size 64 --calibration_max_length 512 \
  --output ./pruned_qwen35_9b_sft_obs
```

### 3. Hybrid Depth + Width Pruning

Drop redundant layers by greedy forward-KL leave-one-out before MLP width pruning:

```sh
PYTHONPATH=.:src .venv/bin/python src/main.py \
  --model_name Qwen/Qwen3.5-4B \
  --dtype bfloat16 \
  --prune_layers 4 --depth_prune_strategy greedy_loss \
  --protect_first_layers 2 --protect_last_layers 2 \
  --prune_method swiglu_output --prune_percent 0.2 \
  --use_ridge_reconstruction --sequential_calibration \
  --calibration_dataset angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k \
  --output ./pruned_hybrid
```

### 4. YAML Config / Grid Search

```sh
PYTHONPATH=.:src .venv/bin/python src/main.py --config examples/grid_search.yaml
```

## MoE Expert Pruning (REAP + Lossless NVFP4/MXFP8 Slicing)

`src/moe_main.py` separates **REAP calibration** from **safetensors slicing**, so you calibrate once, inspect the exact energy retention curve across expert counts, and slice multiple target sizes in seconds without dequantizing or requantizing packed weights.

### Step 1: Calibrate REAP stats (supports looped cores & CPU/GPU offload)

```sh
PYTHONPATH=.:src .venv/bin/python -m src.moe_main \
  --model thinkingmachines/Inkling-2-Mini \
  --stats_path logs/inkling2_reap_80x512.pt \
  --num_samples 80 --max_length 512 \
  --max_gpu_mem 18GiB --max_cpu_mem 65GiB
```

### Step 2: Losslessly slice safetensors to target expert count

Keep `80/128` experts (retaining vision):

```sh
PYTHONPATH=.:src .venv/bin/python -m src.moe_main \
  --model thinkingmachines/Inkling-2-Mini \
  --stats_path logs/inkling2_reap_80x512.pt --load_stats \
  --kept_experts 80 --metric reap \
  --output_dir ./pruned_inkling2_mini_80e_vl
```

Add `--strip_vision --strip_vision_config` to drop the vision encoder (`model.visual.*`) for an even smaller text-only checkpoint, or `--inplace_save` for standard BF16 HF models.

## Pruning Methods

### Dense Width Methods (`--prune_method`)

| Category | Method (Aliases) | Calibration | Description |
|---|---|---|---|
| **Data-aware (Recommended)** | `swiglu_output` (`out`, `flap`) | Forward | Exact post-SiLU output saliency `‖z_k‖₂ · ‖W_down[:,k]‖₂` |
| | `obs` (`obs_ridge`) | Forward + Gram | Optimal Brain Surgeon saliency `‖W_down[:,k]‖₂² / (2[G⁻¹]_kk)` |
| | `wanda` (`wd`) | Forward | Per-element `|W_ij| · ‖X_:,j‖₂` reduced per neuron |
| | `taylor_act` (`tla`, `act_taylor`) | Fwd + 1D bwd | Lightweight 1D activation-Taylor `|z · ∂L/∂z|` |
| | `taylor` (`tl`) | Fwd + full bwd | First-order weight Taylor `(W ⊙ ∂L/∂W)²` |
| | `wanda_taylor` (`wt`) | Fwd + full bwd | Geometric combination of Wanda and Taylor |
| **Base-vs-Final (SFT)** | `sft_movement` (`sftm`, `movement`) | None | Weight-decay-adjusted signed movement + rotation vs. base |
| | `sft_wanda` (`swd`) | Forward | Hybrid `swiglu_output` + functional SFT movement |
| | `sft_obs` (`sobs`, `sft_hybrid`) | Forward + Gram | Hybrid OBS + SFT movement (pairs with Ridge reconstruction) |
| | `sft_delta` (`sft`), `sft_delta_magnitude` (`sdfm`) | None | Direct `‖W_final - W_base‖` delta baselines |
| **Calibration-free / Legacy** | `magnitude_l2` (`mag`) | None | Per-neuron L2 weight norm baseline |
| | `mk_prune` (`mk`), `mk_prune_adjusted` (`mka`), `mk_prune_adjusted_2` (`mka2`), `mk_prune_adjusted_2_with_gradients` (`mka2g`) | None / Grads | Original Martra / Kurman structured MLP heuristics |

### MoE Expert Methods (`src/moe_main.py --metric`)

- `reap` (default): $\sum_{t} w_{\ell,e}(t) \|E_{\ell,e}(x_t)\|_2$ (router-weighted residual L2 contribution)
- `reap_l2`: $\sqrt{\sum_t (w_{\ell,e}(t) \|E_{\ell,e}(x_t)\|_2)^2}$ (RMS energy, protects bursty specialist experts)
- `reap_hybrid`: `0.65 * norm(reap) + 0.35 * norm(reap_l2)`
- `router_mass`: $\sum_t w_{\ell,e}(t)$
- `frequency`: token routing count

## Key CLI Arguments

### Dense (`src/main.py`)
- `--config`: YAML config path (overrides CLI flags).
- `--model_name`, `--base_model_path`, `--dtype`, `--device`, `--output`, `--test_only`.
- `--prune_method`, `--prune_percent`, `--target_size`, `--gate_up_down_weight_weights`.
- `--use_ridge_reconstruction`, `--ridge_damping` (default `0.5`), `--sequential_calibration`, `--sft_delta_beta` (default `0.15`).
- `--prune_layers` (default `0`), `--depth_prune_strategy` (`greedy_loss`, `iterative_bi`, `bi`), `--protect_first_layers`, `--protect_last_layers`.
- `--calibration_dataset`, `--calibration_dataset_size` (`64`), `--calibration_max_length` (`512`), `--calibration_batch_size` (`1`).
- `--eval_dataset`, `--eval_dataset_size` (`20`), `--eval_max_length` (`128`), `--eval_batch_size` (`1`).
- `--train_method` (`mlp_only`, `full`, `kd_mlp_only`, `kd_full`), `--train_dataset`, `--train_epochs`, `--kd_temperature`, `--kd_alpha`, `--kd_top_k`.

### MoE (`src/moe_main.py`)
- `--model`, `--output_dir`, `--stats_path`, `--load_stats`.
- `--kept_experts`, `--metric` (`reap`, `reap_l2`, `reap_hybrid`, `router_mass`, `frequency`).
- `--dataset`, `--split`, `--num_samples`, `--max_length`, `--seed`.
- `--max_gpu_mem`, `--max_cpu_mem`, `--strip_vision`, `--strip_vision_config`, `--inplace_save`.

## Running Tests

```sh
PYTHONPATH=.:src .venv/bin/python -m unittest discover -s tests -v
```

Covers architecture auto-discovery, padding exclusion, OBS/Ridge reconstruction, SFT movement, 1D activation-Taylor, corpus evaluation, logit KD recovery, hybrid depth + width pruning, and MoE REAP + lossless NVFP4/MXFP8 safetensors slicing (`17` tests).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
