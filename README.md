# Comparative LLM Optimization Pipeline: Baseline vs. SFT vs. GRPO RL

This repository contains a comparative framework for fine-tuning and optimizing Small Language Models (SLMs) on mathematical reasoning tasks using the GSM8K dataset. 

The pipeline compares:
1. **Zero-Shot Baseline**: Evaluates raw `Qwen/Qwen2.5-3B-Instruct` model accuracy.
2. **Supervised Fine-Tuning (SFT)**:
   * **Hugging Face PEFT / QLoRA**: Standard SFT baseline using Hugging Face modules.
   * **Unsloth (PEFT / QLoRA)**: Memory-optimized SFT adapter training.
3. **Reinforcement Learning (GRPO)**: Reasoning optimization via Group Relative Policy Optimization (GRPO) using Unsloth and Hugging Face TRL with rule-based rewards.

---

## Project Structure

```
├── evaluate_gsm8k.py       # GSM8K accuracy evaluation with numeric regex extraction
├── train_sft_hf.py         # Hugging Face PEFT/QLoRA training loop
├── train_sft_unsloth.py    # Unsloth-accelerated QLoRA training loop
├── train_grpo_rl.py        # GRPO training loop with formatting & correctness rewards
├── visualize_comparison.py # Matplotlib visualization comparison script
├── requirements.txt        # PIP dependencies list
└── README.md               # Documentation and execution instructions
```

---

## Environment Setup

Unsloth and PyTorch fine-tuning require a GPU. Recommended configurations include Linux, WSL2, Google Colab (T4 or L4 GPU), or Kaggle environments.

### 1. Colab or Kaggle Environment Setup
Unsloth is highly optimized and requires a specific dependency installation sequence. Execute the following commands in the notebook environment:

```bash
# Install PyTorch and Unsloth dependencies
pip install --no-deps "xformers<0.0.27" "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# Install other required tools
pip install trl peft datasets bitsandbytes accelerate matplotlib pandas
```

### 2. Local Setup (Linux / WSL2 with CUDA)
Ensure CUDA 12.1 or 12.4 is installed, then execute:

```bash
# Install requirements
pip install -r requirements.txt

# Install Unsloth (for CUDA 12.1)
pip install "unsloth[cu121-ampere] @ git+https://github.com/unslothai/unsloth.git"
```

---

## Execution Guide

### Step 1: Run Baseline Evaluation
Evaluate the raw Qwen instruction model on the first 100 questions of GSM8K:
```bash
python evaluate_gsm8k.py --model Qwen/Qwen2.5-3B-Instruct --samples 100 --output eval_baseline.json
```

### Step 2: Hugging Face PEFT SFT Training
Run standard QLoRA fine-tuning:
```bash
python train_sft_hf.py --model Qwen/Qwen2.5-3B-Instruct --max_steps 100 --output_dir results_hf_sft
```
Evaluate the fine-tuned checkpoint:
```bash
python evaluate_gsm8k.py --model results_hf_sft/adapter --samples 100 --output eval_hf_sft.json
```

### Step 3: Unsloth SFT Training
Run the optimized Unsloth QLoRA script:
```bash
python train_sft_unsloth.py --model Qwen/Qwen2.5-3B-Instruct --max_steps 100 --output_dir results_unsloth_sft
```
Evaluate the optimized fine-tuned checkpoint:
```bash
python evaluate_gsm8k.py --model results_unsloth_sft/adapter --samples 100 --output eval_unsloth_sft.json
```

### Step 4: GRPO Reinforcement Learning
Train the model using Group Relative Policy Optimization (GRPO) to enforce step-by-step reasoning using `<reasoning>` and `<answer>` XML tags:
```bash
python train_grpo_rl.py --model Qwen/Qwen2.5-3B-Instruct --max_steps 250 --output_dir results_grpo_rl
```
Evaluate the GRPO-optimized model:
```bash
python evaluate_gsm8k.py --model results_grpo_rl/adapter --samples 100 --output eval_grpo_rl.json
```

### Step 5: Generate Comparison Plots
Generate comparative charts summarizing Peak VRAM Usage, Training Speed, and Evaluation Accuracy:
```bash
python visualize_comparison.py
```
This output is saved to `comparison_results.png`.

---

## GRPO Reward Functions

GRPO is a reinforcement learning algorithm designed to optimize LLM reasoning parameters without a separate critic model. It generates a group of $G$ outputs (e.g. $G = 8$) for each prompt, evaluates each completion using rule-based reward functions, and scales the policy updates relative to the average group score:

1. **Correctness Reward**: Validates if the content inside the `<answer>` tag matches the numeric ground truth (GSM8K). Returns $+2.0$ for success, $0.0$ for failure.
2. **Format Reward**: Enforces the formatting template `^<reasoning>.*?</reasoning>\s*<answer>.*?</answer>$` using XML tags. Returns $+0.5$ or $+1.0$ for correct syntax.
3. **Numeric/Int Reward**: Encourages outputting numeric values in the `<answer>` block to prevent text-rambling.

