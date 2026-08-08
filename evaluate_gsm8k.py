#!/usr/bin/env python3
"""
GSM8K Dataset Evaluation Script for Qwen-2.5 Models.
Loads Qwen (or any other Hugging Face model), runs zero-shot or few-shot evaluation,
extracts the final numeric answer, and calculates accuracy.
"""

import argparse
import json
import re
import os
from typing import List, Dict, Any
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset


def extract_gold_answer(target_text: str) -> str:
    """
    Extracts the numerical answer from the GSM8K ground truth label.
    Example ground truth format: '... cost $12. #### 12' -> returns '12'
    """
    if "####" in target_text:
        return target_text.split("####")[-1].strip().replace(",", "")
    return ""


def extract_predicted_answer(completion: str) -> str:
    """
    Extracts the final numerical answer from the model's generated response.
    Looks for the last number mentioned or standard patterns like '<answer>...</answer>',
    '#### <number>', or 'The answer is <number>'.
    """
    # Clean completion text
    text = completion.strip()
    
    # 1. Search for explicit XML tags <answer>...</answer> (used by GRPO models)
    answer_match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if answer_match:
        answer_text = answer_match.group(1).strip()
        numbers = re.findall(r"(-?\d+(?:\.\d+)?)", answer_text)
        if numbers:
            return numbers[-1].replace(",", "")
            
    # 2. Search for explicit '#### <number>' formatting (often used by reasoning/R1 models or instruction models)
    math_tags = re.findall(r"####\s*(-?\d+(?:\.\d+)?)", text)
    if math_tags:
        return math_tags[-1].replace(",", "")
        
    # 3. Search for common phrasing 'the answer is <number>' (case-insensitive)
    answer_phrases = re.findall(r"the answer is\s*[:\-\s]*\$?(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if answer_phrases:
        return answer_phrases[-1].replace(",", "")

    # 4. Fallback: Find the last numerical sequence in the text
    # This filters out units like '$', '%', etc.
    numbers = re.findall(r"(-?\d+(?:\.\d+)?)", text)
    if numbers:
        return numbers[-1].replace(",", "")
        
    return ""


def build_zero_shot_prompt(question: str) -> List[Dict[str, str]]:
    """
    Builds the conversational message structure for Qwen instruction models.
    """
    return [
        {
            "role": "system",
            "content": "You are a helpful assistant. Solve the math problem step-by-step. "
                       "At the very end of your response, write the final answer in the format: '#### <number>'."
        },
        {
            "role": "user",
            "content": question
        }
    ]


def run_evaluation(
    model_name_or_path: str,
    num_samples: int = 100,
    batch_size: int = 4,
    device: str = "cuda",
    output_file: str = "eval_results.json"
):
    print(f"Loading tokenizer and model: {model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    
    # Configure default padding side to left for batch generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True
    )
    model.eval()

    print(f"Loading GSM8K dataset...")
    dataset = load_dataset("gsm8k", "main", split="test")
    
    # Subset dataset if requested
    if num_samples > 0:
        dataset = dataset.select(range(min(num_samples, len(dataset))))

    results = []
    correct_count = 0

    print(f"Running evaluation on {len(dataset)} samples...")
    
    # Process in batches
    for i in tqdm(range(0, len(dataset), batch_size)):
        batch_data = dataset.select(range(i, min(i + batch_size, len(dataset))))
        
        prompts = [build_zero_shot_prompt(item["question"]) for item in batch_data]
        
        # Apply chat template
        formatted_prompts = [
            tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        
        inputs = tokenizer(formatted_prompts, return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                top_p=0.9,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )
            
        # Get completion text (excluding input prompt)
        input_len = inputs["input_ids"].shape[1]
        completions = tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)

        for item, prompt_str, completion in zip(batch_data, formatted_prompts, completions):
            gold_answer = extract_gold_answer(item["answer"])
            pred_answer = extract_predicted_answer(completion)
            
            is_correct = (gold_answer == pred_answer)
            if is_correct:
                correct_count += 1
                
            results.append({
                "question": item["question"],
                "gold_reasoning": item["answer"],
                "gold_answer": gold_answer,
                "model_output": completion,
                "predicted_answer": pred_answer,
                "correct": is_correct
            })

    accuracy = (correct_count / len(dataset)) * 100
    print(f"\n--- Evaluation Results ---")
    print(f"Model: {model_name_or_path}")
    print(f"Total Evaluated: {len(dataset)}")
    print(f"Correct Answers: {correct_count}")
    print(f"Accuracy: {accuracy:.2f}%")
    
    # Save results to disk
    output_data = {
        "model_name": model_name_or_path,
        "num_samples": len(dataset),
        "correct": correct_count,
        "accuracy": accuracy,
        "detailed_results": results
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)
        
    print(f"Results saved to {output_file}")
    return accuracy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Hugging Face LLM on GSM8K")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="Hugging Face model name or local path")
    parser.add_argument("--samples", type=int, default=100, help="Number of samples to evaluate (0 for all)")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for generation")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device to use")
    parser.add_argument("--output", type=str, default="eval_results.json", help="File to save JSON results")
    
    args = parser.parse_args()
    
    run_evaluation(
        model_name_or_path=args.model,
        num_samples=args.samples,
        batch_size=args.batch_size,
        device=args.device,
        output_file=args.output
    )
