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
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

try:
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


PROMPT_TEMPLATE = (
    "<s>USER: What is the reaction template required to synthesize polymer "
    "with smiles {smiles} ?\nASST:"
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True, help="External CSV with SMILES/smiles/Monomer_smiles column; label optional.")
    parser.add_argument("--model_root", default="./lora_grid_results", help="Root folder containing polymer_class_* adapter folders.")
    parser.add_argument("--adapter_dir", default=None, help="Predict using one adapter directory instead of all polymer_class_* folders.")
    parser.add_argument("--base_model", default="meta-llama/Meta-Llama-3-8B", help="Base Llama model name/path.")
    parser.add_argument("--output_dir", default="./external_grid_predictions", help="Output directory.")
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--load_in_4bit", action="store_true", help="Load base model in 4-bit to reduce GPU memory.")
    parser.add_argument("--device_map", default="auto", help="Usually 'auto'.")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--hf_token", default=None, help="Optional HF token. Prefer huggingface-cli login instead.")
    parser.add_argument("--no_generate", action="store_true", help="Skip text generation and classify only by next-token 0/1 probabilities.")
    return parser.parse_args()


def normalize_external_csv(path):
    df = pd.read_csv(path)

    if "Monomer_smiles" not in df.columns:
        if "SMILES" in df.columns:
            df = df.rename(columns={"SMILES": "Monomer_smiles"})
        elif "smiles" in df.columns:
            df = df.rename(columns={"smiles": "Monomer_smiles"})

    if "Monomer_smiles" not in df.columns:
        raise ValueError(f"Missing SMILES column. Expected SMILES/smiles/Monomer_smiles. Found columns: {list(df.columns)}")

    if "ID" not in df.columns:
        if "id" in df.columns:
            df = df.rename(columns={"id": "ID"})
        else:
            df.insert(0, "ID", [f"sample_{i+1}" for i in range(len(df))])

    keep_cols = ["ID", "Monomer_smiles"]
    if "label" in df.columns:
        keep_cols.append("label")
    elif "target_property" in df.columns:
        df = df.rename(columns={"target_property": "label"})
        keep_cols.append("label")

    df = df[keep_cols].copy()
    df = df.dropna(subset=["Monomer_smiles"]).reset_index(drop=True)
    df["Monomer_smiles"] = df["Monomer_smiles"].astype(str)

    if "label" in df.columns:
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
    text = str(generated_text).strip()
    if "ASST:" in text:
        text = text.split("ASST:", 1)[-1].strip()

    m = re.search(r"\b([01])\b", text)
    if m:
        return int(m.group(1))

    lower = text.lower()
    if "inactive" in lower or "not feasible" in lower or "no" == lower:
        return 0
    if "active" in lower or "feasible" in lower or "yes" == lower:
        return 1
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


def single_token_id(tokenizer, candidates):
    for c in candidates:
        ids = tokenizer.encode(c, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0], c
    ids = tokenizer.encode(candidates[0], add_special_tokens=False)
    return ids[-1], candidates[0]


def predict_one_adapter(adapter_path, df, args):
    print("=" * 80)
    print(f"Predicting with adapter: {adapter_path}")
    print("=" * 80)

    model, tokenizer = load_model_and_tokenizer(args.base_model, adapter_path, args)

    token0, token0_str = single_token_id(tokenizer, [" 0", "0"])
    token1, token1_str = single_token_id(tokenizer, [" 1", "1"])
    print(f"Using label tokens: inactive={repr(token0_str)} -> {token0}; active={repr(token1_str)} -> {token1}")

    rows = []
    prompts = [PROMPT_TEMPLATE.format(smiles=s) for s in df["Monomer_smiles"].tolist()]

    for start in tqdm(range(0, len(prompts), args.batch_size), desc=adapter_path.name):
        batch_prompts = prompts[start:start + args.batch_size]
        batch_df = df.iloc[start:start + args.batch_size]

        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            out = model(**inputs)
            next_logits = out.logits[:, -1, :]
            label_logits = torch.stack([next_logits[:, token0], next_logits[:, token1]], dim=1)
            label_probs = torch.softmax(label_logits, dim=1)
            prob_inactive = label_probs[:, 0].detach().float().cpu().numpy()
            prob_active = label_probs[:, 1].detach().float().cpu().numpy()
            prob_pred = (prob_active >= prob_inactive).astype(int)

            decoded_answers = [None] * len(batch_prompts)
            gen_pred = [None] * len(batch_prompts)
            full_decoded = [None] * len(batch_prompts)

            if not args.no_generate:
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
                gen_pred = [parse_binary_prediction(x) for x in decoded_answers]

        for i, (_, r) in enumerate(batch_df.iterrows()):
            final_pred = gen_pred[i] if gen_pred[i] is not None else int(prob_pred[i])
            row = {
                "ID": r["ID"],
                "Monomer_smiles": r["Monomer_smiles"],
                "pred_label": final_pred,
                "prob_active_1": float(prob_active[i]),
                "prob_inactive_0": float(prob_inactive[i]),
                "pred_label_from_next_token_prob": int(prob_pred[i]),
                "raw_generated_answer": decoded_answers[i],
                "full_decoded_text": full_decoded[i],
            }
            if "label" in df.columns:
                row["true_label"] = int(r["label"])
            rows.append(row)

    pred_df = pd.DataFrame(rows)

    out_dir = Path(args.output_dir) / adapter_path.name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"Saved predictions to: {pred_path}")

    metrics = {"adapter": adapter_path.name, "n_samples": int(len(pred_df)), "predictions_csv": str(pred_path)}
    if "true_label" in pred_df.columns and SKLEARN_AVAILABLE:
        y_true = pred_df["true_label"].astype(int)
        y_pred = pred_df["pred_label"].astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        metrics.update({
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_active_1": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "recall_active_1": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "f1_active_1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "confusion_matrix_labels_0_1": cm.tolist(),
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        })
        with open(out_dir / "classification_report.txt", "w") as f:
            f.write(classification_report(y_true, y_pred, labels=[0, 1], digits=4, zero_division=0))
        with open(out_dir / "metrics_summary.json", "w") as f:
            json.dump(metrics, f, indent=2)

    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return pred_df, metrics


def make_wide_and_ensemble(df, adapter_predictions, output_dir):
    base = df.copy()
    wide = base.copy()

    pred_cols = []
    prob_cols = []

    for adapter_name, pred_df in adapter_predictions.items():
        safe_name = adapter_name.replace("polymer_class_", "").replace("-", "_")
        tmp = pred_df[["ID", "Monomer_smiles", "pred_label", "prob_active_1", "prob_inactive_0", "raw_generated_answer"]].copy()
        rename = {
            "pred_label": f"model_pred_label_{safe_name}",
            "prob_active_1": f"model_prob_active_1_{safe_name}",
            "prob_inactive_0": f"model_prob_inactive_0_{safe_name}",
            "raw_generated_answer": f"raw_generated_answer_{safe_name}",
        }
        tmp = tmp.rename(columns=rename)
        wide = wide.merge(tmp, on=["ID", "Monomer_smiles"], how="left")
        pred_cols.append(rename["pred_label"])
        prob_cols.append(rename["prob_active_1"])

    wide_path = Path(output_dir) / "external_grid_predictions_wide.csv"
    wide.to_csv(wide_path, index=False)

    ensemble = wide.copy()
    ensemble["mean_prob_active_1"] = ensemble[prob_cols].mean(axis=1)
    ensemble["std_prob_active_1"] = ensemble[prob_cols].std(axis=1)
    ensemble["n_models_pred_active"] = ensemble[pred_cols].sum(axis=1)
    ensemble["n_models_total"] = ensemble[pred_cols].notna().sum(axis=1)
    ensemble["consensus_fraction_active"] = ensemble["n_models_pred_active"] / ensemble["n_models_total"]
    ensemble["consensus_label"] = (ensemble["consensus_fraction_active"] >= 0.5).astype(int)

    front_cols = [
        "ID", "Monomer_smiles",
        "mean_prob_active_1", "std_prob_active_1",
        "n_models_pred_active", "n_models_total",
        "consensus_fraction_active", "consensus_label",
    ]
    if "label" in ensemble.columns:
        front_cols.insert(2, "label")
    other_cols = [c for c in ensemble.columns if c not in front_cols]
    ensemble = ensemble[front_cols + other_cols]

    ensemble_path = Path(output_dir) / "external_grid_predictions_ensemble.csv"
    ensemble.to_csv(ensemble_path, index=False)

    return str(wide_path), str(ensemble_path), pred_cols, prob_cols


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    df = normalize_external_csv(args.input_csv)
    adapters = find_adapters(args.model_root, args.adapter_dir)

    print(f"External set: {args.input_csv}")
    print(f"n_samples = {len(df)}")
    print(f"n_adapters = {len(adapters)}")
    for a in adapters:
        print(f"  - {a}")

    adapter_predictions = {}
    all_metrics = []
    for adapter in adapters:
        pred_df, metrics = predict_one_adapter(adapter, df, args)
        adapter_predictions[adapter.name] = pred_df
        all_metrics.append(metrics)

    wide_path, ensemble_path, pred_cols, prob_cols = make_wide_and_ensemble(df, adapter_predictions, args.output_dir)

    summary = {
        "input_csv": args.input_csv,
        "n_samples": int(len(df)),
        "n_adapters": int(len(adapters)),
        "adapters": [a.name for a in adapters],
        "wide_predictions_csv": wide_path,
        "ensemble_predictions_csv": ensemble_path,
        "per_adapter_metrics": all_metrics,
    }
    with open(Path(args.output_dir) / "external_grid_prediction_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if any("accuracy" in m for m in all_metrics):
        metrics_df = pd.DataFrame(all_metrics)
        metrics_df.to_csv(Path(args.output_dir) / "external_grid_metrics_summary.csv", index=False)

    print("=" * 80)
    print("External grid prediction finished.")
    print(f"Wide per-model predictions: {wide_path}")
    print(f"Ensemble predictions:       {ensemble_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
