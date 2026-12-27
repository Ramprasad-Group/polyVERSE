#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import gc
import json
import argparse
from pathlib import Path

import torch
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


PROMPT_TEMPLATE = (
    "<s>USER: What is the reaction template required to synthesize polymer "
    "with smiles {smiles} ?\nASST:"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation_csv", required=True, help="Validation CSV with smiles/Monomer_smiles and label columns.")
    parser.add_argument("--model_root", default="./lora_grid_results", help="Root folder containing polymer_class_* adapter folders.")
    parser.add_argument("--adapter_dir", default=None, help="Evaluate one specific adapter directory instead of all polymer_class_* folders.")
    parser.add_argument("--base_model", default="meta-llama/Meta-Llama-3-8B", help="Base Llama model name/path.")
    parser.add_argument("--output_dir", default="./lora_grid_eval", help="Directory to save evaluation outputs.")
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--load_in_4bit", action="store_true", help="Load base model in 4-bit to reduce GPU memory.")
    parser.add_argument("--device_map", default="auto", help="Use 'auto' or '{\"\": 0}' style device map. Default: auto.")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--hf_token", default=None, help="Optional HF token. Prefer huggingface-cli login instead of passing token here.")
    return parser.parse_args()


def normalize_validation_csv(path):
    df = pd.read_csv(path)
    if "Monomer_smiles" not in df.columns and "smiles" in df.columns:
        df = df.rename(columns={"smiles": "Monomer_smiles"})

    required = ["Monomer_smiles", "label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing}. Found columns: {list(df.columns)}")

    df = df[required].copy()
    df = df.dropna(subset=required).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    return df


def find_adapters(model_root, adapter_dir=None):
    if adapter_dir is not None:
        p = Path(adapter_dir)
        if not p.exists():
            raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
        return [p]

    root = Path(model_root)
    adapters = sorted([p for p in root.glob("polymer_class_*") if p.is_dir()])
    if not adapters:
        raise FileNotFoundError(f"No adapter folders matching polymer_class_* found under {model_root}")
    return adapters


def parse_binary_prediction(generated_text):
    text = generated_text.strip()

    if "ASST:" in text:
        text = text.split("ASST:", 1)[-1].strip()

    m = re.search(r"\b([01])\b", text)
    if m:
        return int(m.group(1))

    lower = text.lower()
    if "active" in lower or "feasible" in lower or "yes" in lower:
        return 1
    if "inactive" in lower or "not feasible" in lower or "no" in lower:
        return 0

    return None


def get_quant_config(load_in_4bit):
    if not load_in_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
    )


def load_model_and_tokenizer(base_model, adapter_path, args):
    tokenizer_path = adapter_path if (adapter_path / "tokenizer_config.json").exists() else base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, token=args.hf_token, trust_remote_code=args.trust_remote_code)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    quant_config = get_quant_config(args.load_in_4bit)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quant_config,
        device_map=args.device_map,
        token=args.hf_token,
        trust_remote_code=args.trust_remote_code,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return model, tokenizer


def evaluate_one_adapter(adapter_path, df, args):
    print("=" * 80)
    print(f"Evaluating adapter: {adapter_path}")
    print("=" * 80)

    model, tokenizer = load_model_and_tokenizer(args.base_model, adapter_path, args)

    rows = []
    prompts = [PROMPT_TEMPLATE.format(smiles=s) for s in df["Monomer_smiles"].tolist()]

    for start in tqdm(range(0, len(prompts), args.batch_size), desc=adapter_path.name):
        batch_prompts = prompts[start:start + args.batch_size]
        batch_df = df.iloc[start:start + args.batch_size]

        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        generated_ids = outputs[:, input_len:]
        decoded_answers = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        full_decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        for (_, r), prompt, ans, full in zip(batch_df.iterrows(), batch_prompts, decoded_answers, full_decoded):
            pred = parse_binary_prediction(ans)
            rows.append({
                "Monomer_smiles": r["Monomer_smiles"],
                "true_label": int(r["label"]),
                "pred_label": pred,
                "raw_generated_answer": ans,
                "full_decoded_text": full,
                "prompt": prompt,
            })

    pred_df = pd.DataFrame(rows)

    pred_df["parse_failed"] = pred_df["pred_label"].isna()
    n_parse_failed = int(pred_df["parse_failed"].sum())
    pred_df["pred_label_filled"] = pred_df["pred_label"].fillna(-1).astype(int)

    valid_mask = pred_df["pred_label"].notna()
    y_true_valid = pred_df.loc[valid_mask, "true_label"].astype(int)
    y_pred_valid = pred_df.loc[valid_mask, "pred_label"].astype(int)

    if len(y_true_valid) == 0:
        metrics = {
            "adapter": adapter_path.name,
            "n_samples": len(pred_df),
            "n_parse_failed": n_parse_failed,
            "accuracy": None,
            "precision_active_1": None,
            "recall_active_1": None,
            "f1_active_1": None,
            "macro_f1": None,
            "confusion_matrix_labels_0_1": None,
        }
        report_txt = "No parseable predictions.\n"
    else:
        cm = confusion_matrix(y_true_valid, y_pred_valid, labels=[0, 1])
        metrics = {
            "adapter": adapter_path.name,
            "n_samples": len(pred_df),
            "n_parseable": int(valid_mask.sum()),
            "n_parse_failed": n_parse_failed,
            "accuracy": float(accuracy_score(y_true_valid, y_pred_valid)),
            "precision_active_1": float(precision_score(y_true_valid, y_pred_valid, pos_label=1, zero_division=0)),
            "recall_active_1": float(recall_score(y_true_valid, y_pred_valid, pos_label=1, zero_division=0)),
            "f1_active_1": float(f1_score(y_true_valid, y_pred_valid, pos_label=1, zero_division=0)),
            "macro_f1": float(f1_score(y_true_valid, y_pred_valid, average="macro", zero_division=0)),
            "confusion_matrix_labels_0_1": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        }
        report_txt = classification_report(y_true_valid, y_pred_valid, labels=[0, 1], digits=4, zero_division=0)

    out_dir = Path(args.output_dir) / adapter_path.name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    with open(out_dir / "metrics_summary.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(out_dir / "classification_report.txt", "w") as f:
        f.write(report_txt)

    print(report_txt)
    print(f"Saved predictions to: {out_dir / 'predictions.csv'}")

    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = normalize_validation_csv(args.validation_csv)
    adapters = find_adapters(args.model_root, args.adapter_dir)

    all_metrics = []
    for adapter in adapters:
        metrics = evaluate_one_adapter(adapter, df, args)
        all_metrics.append(metrics)

    summary = pd.DataFrame(all_metrics)
    sort_cols = [c for c in ["f1_active_1", "macro_f1", "accuracy"] if c in summary.columns]
    if sort_cols:
        summary = summary.sort_values(sort_cols, ascending=False)

    summary_path = Path(args.output_dir) / "grid_eval_summary.csv"
    summary.to_csv(summary_path, index=False)
    with open(Path(args.output_dir) / "grid_eval_summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("=" * 80)
    print("Evaluation finished.")
    print(f"Grid summary saved to: {summary_path}")
    if len(summary) > 0:
        print("Best model by available classification metrics:")
        print(summary.iloc[0].to_dict())
    print("=" * 80)


if __name__ == "__main__":
    main()
