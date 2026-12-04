# cellrl_grpo.py
# GRPO training with CellRL marker-based reward functions
# Reward functions are configured via a JSON file (--reward_config)
# Model-specific settings are configured via a JSON file (--model_config)

import argparse
import os
import sys
from datetime import datetime

def now():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

print("Script starting", now())


def parse_args():
    parser = argparse.ArgumentParser(description="GRPO training with CellRL marker-overlap reward")

    # --- dataset / output ---
    parser.add_argument("--prompt_dir", type=str, required=True, help="Path to the prompt directory containing prompt_df.csv, deg_tracker.pkl, pseudobulk_tracker.pkl (e.g. .../prompts_pc/)")
    parser.add_argument("--output", type=str, required=True, help="Output directory for model adapter")

    # --- model ---
    parser.add_argument(
        "--model_config",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "model_config.json"),
        help="Path to JSON file with model_name, model_init_kwargs, generation_kwargs and lora_target_modules.",
    )

    # --- training params ---
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--num_generations", type=int, default=8)
    parser.add_argument("--max_completion_length", type=int, default=1024)
    parser.add_argument("--max_model_length", type=int, default=4584)
    parser.add_argument("--temperature", type=float, default=1.4, help="Sampling temperature for generation during GRPO")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to a checkpoint directory to resume training from.")
    parser.add_argument("--max_steps", type=int, default=-1, help="Stop after this many steps (-1: train for num_train_epochs)")
    parser.add_argument("--optim", type=str, default="adamw_8bit", help="Optimizer (e.g. adamw_torch for CPU tests)")
    parser.add_argument("--use_cpu", action="store_true", help="Train on CPU (for tests)")

    # --- LoRA ---
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)

    # --- quantization ---
    parser.add_argument("--no_quantize", action="store_true", help="Disable 4-bit quantization (default: quantize)")

    # --- vLLM ---
    parser.add_argument("--vllm_mode", type=str, default="colocate", choices=["colocate", "none"])
    parser.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.3)

    # --- CellRL data ---
    parser.add_argument("--marker_fn", type=str, required=True, help="Path to marker CSV (e.g. cellrl_harmonized_markers_v1.csv)")
    parser.add_argument("--cl_fn", type=str, required=True, help="Path to Cell Ontology .owl file")

    # --- Rewards ---
    parser.add_argument("--reward_config", type=str, required=True, help="Path to JSON file defining reward functions. Keys are reward names; values are kwargs including required 'weight'.")

    return parser.parse_args()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    params = parse_args()
    print(params)

    import json
    from trl import GRPOTrainer, GRPOConfig
    from transformers import AutoTokenizer, BitsAndBytesConfig
    import torch
    from peft import LoraConfig

    from cellrl.cellrl.cellrl_train_data import CellRLTrainData
    from cellrl.cellrl.cellrl_reward import CellRLRewardFun

    # -----------------------------------------------------------------------
    # Load model config
    # -----------------------------------------------------------------------
    with open(params.model_config) as f:
        model_config = json.load(f)
    model_name = model_config["model_name"]
    print("model_name:", model_name)

    # -----------------------------------------------------------------------
    # Load shared CellRL data
    # -----------------------------------------------------------------------
    print("Loading CellRL train data...", now())
    train_data = CellRLTrainData(
        prompt_dir=params.prompt_dir,
        marker_fn=params.marker_fn,
        cl_fn=params.cl_fn,
    )
    print("  CellRL train data loaded", now())

    # -----------------------------------------------------------------------
    # Compose reward functions
    # -----------------------------------------------------------------------
    with open(params.reward_config) as f:
        reward_config = json.load(f)
    reward_funs = [
        (name, args["weight"], {k: v for k, v in args.items() if k != "weight"})
        for name, args in reward_config.items()
    ]

    reward_fun = CellRLRewardFun(
        train_data=train_data,
        reward_funs=reward_funs,
    )

    reward_label = " + ".join(name for name, _, _ in reward_funs)
    print(f"Reward function: {reward_label}", now())

    # -----------------------------------------------------------------------
    # Load tokenizer + dataset
    # -----------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print("Tokenizer loaded", now())

    # Apply chat template so vLLM sees a proper prompt
    def _apply_chat_template(prompt):
        messages = [{"role": "user", "content": prompt["prompt"]}]
        prompt["prompt"] = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return prompt

    train_data.prompt_dataset = train_data.prompt_dataset.map(_apply_chat_template)
    print("Chat template applied to prompts", now())

    print(train_data.prompt_dataset)
    print("Loaded dataset", now())

    # -----------------------------------------------------------------------
    # LoRA config
    # -----------------------------------------------------------------------
    lora_config = LoraConfig(
        r=params.lora_r,
        lora_alpha=params.lora_alpha,
        target_modules=model_config["lora_target_modules"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # -----------------------------------------------------------------------
    # GRPOConfig
    # -----------------------------------------------------------------------
    model_init_kwargs = dict(model_config.get("model_init_kwargs") or {})
    if not params.no_quantize:
        model_init_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    generation_kwargs = model_config.get("generation_kwargs")

    # main config
    use_vllm = params.vllm_mode != "none"
    training_args = GRPOConfig(
        output_dir=params.output,
        model_init_kwargs=model_init_kwargs,
        per_device_train_batch_size=params.per_device_train_batch_size,
        gradient_accumulation_steps=params.gradient_accumulation_steps,
        gradient_checkpointing=True,
        num_generations=params.num_generations,
        temperature=params.temperature,
        learning_rate=params.learning_rate,
        max_grad_norm=1.0,
        num_train_epochs=params.num_train_epochs,
        max_steps=params.max_steps,
        max_completion_length=params.max_completion_length,
        optim=params.optim,
        bf16=True,
        use_cpu=params.use_cpu,
        logging_steps=1,
        remove_unused_columns=False,
        use_vllm=use_vllm,
        vllm_max_model_length=params.max_model_length,
        generation_kwargs=generation_kwargs,
    )

    if use_vllm:
        training_args.vllm_mode = "colocate"
        training_args.vllm_gpu_memory_utilization = params.vllm_gpu_memory_utilization

    # -----------------------------------------------------------------------
    # Train
    # -----------------------------------------------------------------------
    print("Start training", now())
    trainer = GRPOTrainer(
        model=model_name,
        processing_class=tokenizer,
        reward_funcs=reward_fun,
        train_dataset=train_data.prompt_dataset,
        args=training_args,
        peft_config=lora_config,
    )
    trainer.train(resume_from_checkpoint=params.resume_from_checkpoint)
    print("Finished training", now())

    adapter_path = os.path.join(params.output, "lora_adapter")
    trainer.model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"Adapter saved to {adapter_path}", now())


if __name__ == "__main__":
    main()
