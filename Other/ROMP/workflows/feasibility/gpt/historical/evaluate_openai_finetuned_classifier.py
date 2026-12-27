#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from openai import OpenAI
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


DEFAULT_SYSTEM_PROMPT = (
    "You are a ROMP feasibility classifier. "
    "Given a monomer SMILES, predict whether it is ROMP-polymerizable. "
    "Return only 0 or 1."
)

DEFAULT_USER_TEMPLATE = (
    "SMILES: {smiles}\n"
    "Predict target_property as 0 or 1. Return only 0 or 1."
)


def read_model_id(model: Optional[str], model_file: Optional[str]) -> str:
    if model:
        return model.strip()
    if model_file:
        path = Path(model_file)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        model_id = path.read_text().strip()
        if not model_id:
            raise ValueError(f"Model file is empty: {path}")
        return model_id
    raise ValueError("Please provide either --model or --model_file.")


def load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")

    suffix = p.suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(p)
    if suffix in [".csv", ".txt"]:
        return pd.read_csv(p)

    raise ValueError(f"Unsupported input file type: {suffix}. Use CSV/XLSX or JSONL.")


def normalize_label(x: Any) -> Optional[int]:
    if x is None:
        return None
    if isinstance(x, float) and pd.isna(x):
        return None

    s = str(x).strip()
    if s == "":
        return None

    try:
        f = float(s)
        if f == 0.0:
            return 0
        if f == 1.0:
            return 1
    except Exception:
        pass

    low = s.lower()
    if low in {"inactive", "nonactive", "negative", "false", "no", "not polymerizable"}:
        return 0
    if low in {"active", "positive", "true", "yes", "polymerizable"}:
        return 1

    m = re.search(r"\b([01])\b", s)
    if m:
        return int(m.group(1))

    return None


def parse_prediction(text: str) -> Optional[int]:
    if text is None:
        return None

    s = text.strip()
    if s == "":
        return None

    if s in {"0", "1"}:
        return int(s)

    low = s.lower()
    has_0 = bool(re.search(r"\b0\b", low))
    has_1 = bool(re.search(r"\b1\b", low))
    if has_0 and not has_1:
        return 0
    if has_1 and not has_0:
        return 1

    inactive_words = ["inactive", "not polymerizable", "non-polymerizable", "nonpolymerizable", "negative"]
    active_words = ["active", "polymerizable", "positive"]

    inactive_hit = any(w in low for w in inactive_words)
    active_hit = any(w in low for w in active_words)

    if inactive_hit:
        return 0
    if active_hit and not inactive_hit:
        return 1

    return None


def call_model(
    client: OpenAI,
    model_id: str,
    messages: List[Dict[str, str]],
    max_retries: int = 5,
    sleep_base: float = 2.0,
) -> str:
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=0,
                max_tokens=8,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_err = e
            print(f"[WARN] API call failed on attempt {attempt + 1}/{max_retries}: {e}")
            if attempt < max_retries - 1:
                time.sleep(sleep_base * (2 ** attempt))
    raise RuntimeError(f"API call failed after {max_retries} attempts: {last_err}")


def build_messages_from_row(
    row: pd.Series,
    smiles_col: str,
    system_prompt: str,
    user_template: str,
) -> List[Dict[str, str]]:
    smiles = str(row[smiles_col]).strip()
    user_content = user_template.format(smiles=smiles)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def load_jsonl_examples(eval_jsonl: str) -> List[Dict[str, Any]]:
    examples = []
    with open(eval_jsonl, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                raise ValueError(f"Invalid JSON at line {line_no}: {e}")

            if "messages" not in obj or not isinstance(obj["messages"], list):
                raise ValueError(f"Line {line_no} does not contain a valid messages list.")

            messages = obj["messages"]
            assistant_idxs = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
            if not assistant_idxs:
                raise ValueError(f"Line {line_no} has no assistant message containing the true label.")

            target_idx = assistant_idxs[-1]
            y_true = normalize_label(messages[target_idx].get("content", ""))

            if y_true is None:
                raise ValueError(
                    f"Could not parse true label from assistant content at line {line_no}: "
                    f"{messages[target_idx].get('content', '')!r}"
                )

            prompt_messages = messages[:target_idx]
            examples.append({
                "line_no": line_no,
                "messages": prompt_messages,
                "y_true": y_true,
                "true_answer": messages[target_idx].get("content", ""),
            })

    return examples


def evaluate_table(args: argparse.Namespace, client: OpenAI, model_id: str) -> pd.DataFrame:
    df = load_table(args.input_file)

    if args.smiles_col not in df.columns:
        raise ValueError(f"SMILES column '{args.smiles_col}' not found. Available columns: {list(df.columns)}")
    if args.label_col not in df.columns:
        raise ValueError(f"Label column '{args.label_col}' not found. Available columns: {list(df.columns)}")

    work = df.copy()
    work["_y_true"] = work[args.label_col].apply(normalize_label)
    work = work[work[args.smiles_col].notna()]
    work = work[work["_y_true"].notna()].reset_index(drop=True)

    if args.max_samples is not None:
        work = work.head(args.max_samples).copy()

    print(f"[INFO] Evaluating {len(work)} labeled rows from table.")

    rows = []
    for i, row in work.iterrows():
        messages = build_messages_from_row(
            row=row,
            smiles_col=args.smiles_col,
            system_prompt=args.system_prompt,
            user_template=args.user_template,
        )
        raw = call_model(client, model_id, messages)
        y_pred = parse_prediction(raw)

        result = row.to_dict()
        result["y_true"] = int(row["_y_true"])
        result["raw_prediction"] = raw
        result["y_pred"] = y_pred
        result["is_parse_error"] = y_pred is None
        rows.append(result)

        if (i + 1) % args.progress_every == 0 or (i + 1) == len(work):
            print(f"[INFO] Finished {i + 1}/{len(work)}")

    return pd.DataFrame(rows)


def evaluate_jsonl(args: argparse.Namespace, client: OpenAI, model_id: str) -> pd.DataFrame:
    examples = load_jsonl_examples(args.eval_jsonl)

    if args.max_samples is not None:
        examples = examples[: args.max_samples]

    print(f"[INFO] Evaluating {len(examples)} examples from JSONL.")

    rows = []
    for i, ex in enumerate(examples):
        raw = call_model(client, model_id, ex["messages"])
        y_pred = parse_prediction(raw)
        rows.append({
            "line_no": ex["line_no"],
            "y_true": ex["y_true"],
            "true_answer": ex["true_answer"],
            "raw_prediction": raw,
            "y_pred": y_pred,
            "is_parse_error": y_pred is None,
            "messages_json": json.dumps(ex["messages"], ensure_ascii=False),
        })

        if (i + 1) % args.progress_every == 0 or (i + 1) == len(examples):
            print(f"[INFO] Finished {i + 1}/{len(examples)}")

    return pd.DataFrame(rows)


def compute_and_save_metrics(pred_df: pd.DataFrame, outdir: Path) -> Dict[str, Any]:
    total = len(pred_df)
    parse_errors = int(pred_df["is_parse_error"].sum())

    valid = pred_df[pred_df["y_pred"].notna()].copy()
    valid["y_pred"] = valid["y_pred"].astype(int)
    valid["y_true"] = valid["y_true"].astype(int)

    if len(valid) == 0:
        raise ValueError("No valid predictions could be parsed. Check prompt format and model outputs.")

    y_true = valid["y_true"].tolist()
    y_pred = valid["y_pred"].tolist()

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "n_total": total,
        "n_valid_predictions": int(len(valid)),
        "n_parse_errors": parse_errors,
        "parse_error_rate": parse_errors / total if total else None,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_pos_label_1": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_pos_label_1": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_pos_label_1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "precision_label_0": precision_score(y_true, y_pred, pos_label=0, zero_division=0),
        "recall_label_0": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1_label_0": f1_score(y_true, y_pred, pos_label=0, zero_division=0),
        "confusion_matrix_labels_0_1": cm.tolist(),
        "tn_true0_pred0": int(tn),
        "fp_true0_pred1": int(fp),
        "fn_true1_pred0": int(fn),
        "tp_true1_pred1": int(tp),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=["inactive_0", "active_1"], zero_division=0
        ),
    }

    with open(outdir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with open(outdir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(metrics["classification_report"])

    return metrics


def print_metrics(metrics: Dict[str, Any]) -> None:
    print("\n========== Evaluation Summary ==========")
    print(f"N total             : {metrics['n_total']}")
    print(f"N valid predictions : {metrics['n_valid_predictions']}")
    print(f"N parse errors      : {metrics['n_parse_errors']}")
    print(f"Parse error rate    : {metrics['parse_error_rate']:.4f}")
    print("----------------------------------------")
    print(f"Accuracy            : {metrics['accuracy']:.4f}")
    print(f"Precision label 1   : {metrics['precision_pos_label_1']:.4f}")
    print(f"Recall label 1      : {metrics['recall_pos_label_1']:.4f}")
    print(f"F1 label 1          : {metrics['f1_pos_label_1']:.4f}")
    print("----------------------------------------")
    print(f"Precision label 0   : {metrics['precision_label_0']:.4f}")
    print(f"Recall label 0      : {metrics['recall_label_0']:.4f}")
    print(f"F1 label 0          : {metrics['f1_label_0']:.4f}")
    print("----------------------------------------")
    print("Confusion matrix, labels=[0,1]:")
    print(metrics["confusion_matrix_labels_0_1"])
    print("Rows=true labels, columns=predicted labels")
    print("========================================\n")


def main():
    parser = argparse.ArgumentParser()

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input_file", help="CSV/XLSX test set with SMILES and target_property columns.")
    input_group.add_argument("--eval_jsonl", help="OpenAI chat fine-tuning style JSONL with messages.")

    parser.add_argument("--model", default=None, help="Fine-tuned model ID, e.g. <YOUR_FINE_TUNED_MODEL_ID>")
    parser.add_argument("--model_file", default=None, help="Text file containing fine-tuned model ID.")

    parser.add_argument("--smiles_col", default="SMILES", help="SMILES column for tabular input.")
    parser.add_argument("--label_col", default="target_property", help="True label column for tabular input.")

    parser.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--user_template", default=DEFAULT_USER_TEMPLATE,
                        help="Template for tabular input. Must contain {smiles}.")

    parser.add_argument("--output_dir", default="gpt_feasibility_eval")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--progress_every", type=int, default=10)

    args = parser.parse_args()

    if args.input_file and "{smiles}" not in args.user_template:
        raise ValueError("--user_template must contain {smiles}")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    model_id = read_model_id(args.model, args.model_file)
    print(f"[INFO] Using model: {model_id}")

    client = OpenAI()

    if args.input_file:
        pred_df = evaluate_table(args, client, model_id)
    else:
        pred_df = evaluate_jsonl(args, client, model_id)

    pred_path = outdir / "predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"[INFO] Saved predictions to: {pred_path}")

    metrics = compute_and_save_metrics(pred_df, outdir)
    print_metrics(metrics)

    print(f"[INFO] Saved metrics to: {outdir / 'metrics_summary.json'}")
    print(f"[INFO] Saved classification report to: {outdir / 'classification_report.txt'}")


if __name__ == "__main__":
    main()
