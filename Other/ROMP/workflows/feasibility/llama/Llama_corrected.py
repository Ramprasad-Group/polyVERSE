import os
import gc
import json
import torch
from transformers import set_seed as hf_set_seed
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig
from trl import SFTTrainer

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

model_name = "meta-llama/Meta-Llama-3-8B"
import argparse
parser = argparse.ArgumentParser(description="LLaMA LoRA training using a user-supplied outer training CSV.")
parser.add_argument("--train", default="train.csv")
parser.add_argument("--out", default="./lora_grid_results")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
csv_file_path = args.train
output_root = args.out
seed = args.seed
validation_size = 0.1

hf_token = os.environ.get("HF_TOKEN")

use_4bit = True
bnb_4bit_compute_dtype = "float16"
bnb_4bit_quant_type = "nf4"
use_nested_quant = False
compute_dtype = getattr(torch, bnb_4bit_compute_dtype)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=use_4bit,
    bnb_4bit_quant_type=bnb_4bit_quant_type,
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=use_nested_quant,
)

df = pd.read_csv(csv_file_path)

if "Monomer_smiles" not in df.columns and "smiles" in df.columns:
    df = df.rename(columns={"smiles": "Monomer_smiles"})

required_columns = ["Monomer_smiles", "label"]
missing = [col for col in required_columns if col not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}. Found columns: {list(df.columns)}")
if df[required_columns].isnull().any().any():
    raise ValueError("CSV file contains missing values in required columns.")

df["label"] = df["label"].astype(str)

train_idx, val_idx = train_test_split(
    range(len(df)),
    test_size=validation_size,
    random_state=seed,
    stratify=df["label"],
)

train_df = df.iloc[train_idx].reset_index(drop=True)
val_df = df.iloc[val_idx].reset_index(drop=True)

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)
dataset_field = "prompt"

def instruction_format(row):
    row[dataset_field] = (
        f"<s>USER: What is the reaction template required to synthesize polymer "
        f"with smiles {row['Monomer_smiles']} ?\nASST: {row['label']}</s>"
    )
    return row

train_dataset = train_dataset.map(instruction_format)
val_dataset = val_dataset.map(instruction_format)

num_train_epochs = 40
fp16 = True
bf16 = False
per_device_train_batch_size = 1
per_device_eval_batch_size = 1
gradient_accumulation_steps = 8
gradient_checkpointing = False
max_grad_norm = 0.3
learning_rate = 2e-4
weight_decay = 0.001
optim = "paged_adamw_32bit"
lr_scheduler_type = "constant"
save_steps = 100
logging_steps = 10
eval_steps = 100
group_by_length = True
max_steps = -1
warmup_ratio = 0.03
max_seq_length = 256
packing = False

lora_r_values = [128]
alpha_multipliers = [2]

hf_set_seed(seed)

os.makedirs(output_root, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

all_results = []

for lora_r in lora_r_values:
    for multiplier in alpha_multipliers:
        lora_alpha = lora_r * multiplier
        model_name_suffix = f"r{lora_r}_alpha{lora_alpha}"
        output_dir = os.path.join(output_root, f"results_{model_name_suffix}")
        new_model = os.path.join(output_root, f"polymer_class_{model_name_suffix}")

        print("=" * 80)
        print(f"Training LoRA setting: r={lora_r}, alpha={lora_alpha}")
        print(f"Output dir: {output_dir}")
        print("=" * 80)

        hf_set_seed(seed)

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map={"": 0},
            token=hf_token,
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model.config.pretraining_tp = 1

        peft_config = LoraConfig(
            lora_alpha=lora_alpha,
            lora_dropout=0.01,
            r=lora_r,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )

        training_arguments = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            gradient_checkpointing=gradient_checkpointing,
            optim=optim,
            save_steps=save_steps,
            logging_steps=logging_steps,
            eval_steps=eval_steps,
            evaluation_strategy="epoch",
            save_strategy="no",
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            fp16=fp16,
            bf16=bf16,
            max_grad_norm=max_grad_norm,
            max_steps=max_steps,
            warmup_ratio=warmup_ratio,
            group_by_length=group_by_length,
            lr_scheduler_type=lr_scheduler_type,
            report_to="none",
            seed=seed,
            data_seed=seed,
        )

        trainer = SFTTrainer(
            model=model,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            peft_config=peft_config,
            dataset_text_field=dataset_field,
            max_seq_length=max_seq_length,
            tokenizer=tokenizer,
            args=training_arguments,
            packing=packing,
        )

        trainer.train()
        eval_metrics = trainer.evaluate()
        eval_loss = float(eval_metrics.get("eval_loss", "nan"))

        trainer.model.save_pretrained(new_model)
        tokenizer.save_pretrained(new_model)

        result = {
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "alpha_multiplier": multiplier,
            "eval_loss": eval_loss,
            "model_dir": new_model,
            "output_dir": output_dir,
        }
        all_results.append(result)

        pd.DataFrame(all_results).to_csv(os.path.join(output_root, "lora_grid_summary.csv"), index=False)
        with open(os.path.join(output_root, "lora_grid_summary.json"), "w") as f:
            json.dump(all_results, f, indent=2)

        print(f"Finished {model_name_suffix}; eval_loss = {eval_loss:.6f}")
        print(f"Model saved as {new_model}")

        del trainer
        del model
        gc.collect()
        torch.cuda.empty_cache()

summary = pd.DataFrame(all_results).sort_values("eval_loss", ascending=True)
summary_path = os.path.join(output_root, "lora_grid_summary.csv")
summary.to_csv(summary_path, index=False)

best = summary.iloc[0].to_dict()
print("=" * 80)
print("LoRA grid search finished.")
print(f"Summary saved to: {summary_path}")
print("Best setting based on lowest validation eval_loss:")
print(best)
print("=" * 80)
