#!/usr/bin/env python3
"""
Hugging Face PEFT / QLoRA SFT training script for Qwen-2.5 models on GSM8K.
Uses standard Hugging Face Transformers, TRL, PEFT, and BitsAndBytes.
Tracks VRAM consumption and training speed for comparison.
"""

import os
import time
import json
import torch
import argparse
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from trl import SFTTrainer


def format_gsm8k_sft(example):
    """
    Formats GSM8K dataset items for instruction tuning.
    Converts question and answer into a chat template structure.
    """
    prompt = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Solve the math problem step-by-step. "
                       "At the very end of your response, write the final answer in the format: '#### <number>'."
        },
        {
            "role": "user",
            "content": example["question"]
        },
        {
            "role": "assistant",
            "content": example["answer"]
        }
    ]
    return {"messages": prompt}


def main(args):
    print("--------------------------------------------------")
    print(f"Starting HF SFT (QLoRA) on model: {args.model}")
    print("--------------------------------------------------")
    
    # 1. Start VRAM tracking
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        initial_memory = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"Initial VRAM Allocation: {initial_memory:.2f} GB")
    
    start_time = time.time()

    # 2. Setup Quantization Config for QLoRA (4-bit)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    # 3. Load Tokenizer & Model
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    # 4. Prepare model for LoRA training
    model = prepare_model_for_kbit_training(model)
    
    # 5. Define LoRA Target Modules and Config
    # Qwen-2.5 target modules usually include q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM"
    )

    # 6. Load and format GSM8K dataset
    print("Loading and preparing dataset...")
    dataset = load_dataset("gsm8k", "main")
    train_dataset = dataset["train"].map(format_gsm8k_sft)
    if args.max_samples > 0:
        train_dataset = train_dataset.select(range(min(args.max_samples, len(train_dataset))))

    # 7. Define Training Arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        max_steps=args.max_steps,
        optim="paged_adamw_8bit", # Use 8bit optimizer for memory savings
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        fp16=True,
        save_strategy="no",
        report_to="none" # Disable logging to external tracking by default
    )

    # 8. SFT Trainer Setup
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=peft_config,
        dataset_text_field="messages", # TRL automatically handles list of messages via chat template
        max_seq_length=args.max_seq_len,
        tokenizer=tokenizer,
        args=training_args,
    )

    # 9. Train
    print("Beginning training loop...")
    trainer.train()
    
    # 10. Record metrics
    end_time = time.time()
    duration = end_time - start_time
    
    peak_memory = 0.0
    if torch.cuda.is_available():
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"Peak VRAM used: {peak_memory:.2f} GB")
        
    print(f"Training completed in: {duration:.2f} seconds")
    
    # Save base stats for visualization script
    stats = {
        "framework": "Hugging Face PEFT",
        "model": args.model,
        "training_time_sec": duration,
        "peak_vram_gb": peak_memory,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
    }
    
    stats_file = os.path.join(args.output_dir, "hf_sft_stats.json")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=4)
        
    # Save the adapter model
    trainer.save_model(os.path.join(args.output_dir, "adapter"))
    print(f"Adapters and training logs saved in {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HF PEFT SFT on Qwen")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="HF model hub identifier")
    parser.add_argument("--output_dir", type=str, default="./results_hf_sft", help="Where to save outputs")
    parser.add_argument("--max_steps", type=int, default=100, help="Number of training steps")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size per GPU")
    parser.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--max_seq_len", type=int, default=1024, help="Max sequence length")
    parser.add_argument("--max_samples", type=int, default=500, help="Subset dataset size for quick demonstration")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA Rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA Alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA Dropout")
    
    args = parser.parse_args()
    main(args)
