#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import glob
import json
import os
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, classification_report

LABEL_COLUMNS = ["target_property", "reactivity", "reactivity.1"]


def read_table(path: str, sheet_name=0) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path, sheet_name=sheet_name)
    if ext == ".csv":
        return pd.read_csv(path)
    raise ValueError("Input must be .xlsx, .xls, or .csv")


def find_model_paths(model_dir: str, seed: str | None = None) -> List[str]:
    if seed is not None:
        path = os.path.join(model_dir, f"seed{seed}", "model_dft_gpc.joblib")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Cannot find model: {path}")
        return [path]

    paths = sorted(glob.glob(os.path.join(model_dir, "seed*", "model_dft_gpc.joblib")))
    if not paths:
        direct = os.path.join(model_dir, "model_dft_gpc.joblib")
        if os.path.exists(direct):
            paths = [direct]
    if not paths:
        raise FileNotFoundError(f"No model_dft_gpc.joblib found under: {model_dir}")
    return paths


def seed_name_from_path(path: str) -> str:
    parent = os.path.basename(os.path.dirname(path))
    return parent if parent.startswith("seed") else "model"


def impute_from_training(df: pd.DataFrame, feature_columns: List[str], training_medians=None):
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing DFT descriptor columns required by the model: {missing}")
    X_df = df[feature_columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    nan_counts = {c: int(X_df[c].isna().sum()) for c in feature_columns}
    n_nan_rows = int(X_df.isna().any(axis=1).sum())
    used = {}
    if n_nan_rows:
        required = [c for c in feature_columns if nan_counts[c]]
        if not isinstance(training_medians, dict):
            raise ValueError("Missing descriptors require saved training_medians; use the original training medians or retrain. No prediction-batch fallback is used.")
        for c in required:
            try:
                value = float(training_medians[c])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Missing or invalid training median for {c}") from exc
            if not np.isfinite(value):
                raise ValueError(f"Non-finite training median for {c}")
            used[c] = value
        X_df = X_df.fillna(used)
    return X_df, n_nan_rows, nan_counts, used


def build_dft_matrix(df: pd.DataFrame, feature_columns: List[str], training_medians=None) -> Tuple[np.ndarray, int]:
    X_df, n_nan_rows, _, _ = impute_from_training(df, feature_columns, training_medians)
    return X_df.to_numpy(dtype=np.float64), n_nan_rows


def find_label(df: pd.DataFrame):
    for col in LABEL_COLUMNS:
        if col in df.columns:
            y = pd.to_numeric(df[col], errors="coerce")
            if y.notna().all():
                vals = sorted(y.unique().tolist())
                if set(vals).issubset({0, 1}):
                    return col, y.astype(int).to_numpy()
    return None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True, help="Training output directory, e.g. romp_binary_dft_gpc_results_optimized")
    parser.add_argument("--input", required=True, help="New molecules with DFT descriptors, .xlsx/.xls/.csv")
    parser.add_argument("--output", required=True, help="Output .xlsx or .csv")
    parser.add_argument("--sheet_name", default=0, help="Excel sheet name or index; default first sheet")
    parser.add_argument("--seed", default=None, help="Optional: predict with only one seed, e.g. 40")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability cutoff for active label")
    args = parser.parse_args()

    sheet_name = args.sheet_name
    if isinstance(sheet_name, str) and sheet_name.isdigit():
        sheet_name = int(sheet_name)

    df = read_table(args.input, sheet_name=sheet_name).copy()
    model_paths = find_model_paths(args.model_dir, seed=args.seed)

    out = df.copy()
    seed_probs = []
    seed_labels = []
    nan_counts = {}
    nan_rows_any = np.zeros(len(df), dtype=bool)

    for model_path in model_paths:
        seed_tag = seed_name_from_path(model_path)
        package = joblib.load(model_path)
        model = package["model"]
        feature_columns = package["feature_columns"]

        X, n_nan = build_dft_matrix(df, feature_columns, package.get("training_medians"))
        prob = model.predict_proba(X)[:, 1]
        label = (prob >= args.threshold).astype(int)

        out[f"{seed_tag}_prob_active_1"] = prob
        out[f"{seed_tag}_pred_label"] = label
        seed_probs.append(prob)
        seed_labels.append(label)
        nan_counts[seed_tag] = n_nan
        numeric = df[feature_columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        nan_rows_any |= numeric.isna().any(axis=1).to_numpy()

    prob_mat = np.vstack(seed_probs).T
    label_mat = np.vstack(seed_labels).T

    out["mean_prob_active_1"] = prob_mat.mean(axis=1)
    out["std_prob_active_1"] = prob_mat.std(axis=1, ddof=0)
    out["n_models_pred_active"] = label_mat.sum(axis=1)
    out["n_models_total"] = label_mat.shape[1]
    out["consensus_fraction_active"] = out["n_models_pred_active"] / out["n_models_total"]
    out["consensus_label"] = (out["consensus_fraction_active"] >= 0.5).astype(int)
    out["nan_descriptor_row_in_any_seed"] = nan_rows_any

    label_col, y_true = find_label(out)
    if y_true is not None:
        y_pred = out["consensus_label"].astype(int).to_numpy()
        metrics = {
            "label_column": label_col,
            "n": int(len(y_true)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "confusion_matrix_labels_0_1": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
            "classification_report": classification_report(y_true, y_pred, labels=[0, 1], output_dict=True, zero_division=0),
        }
        metrics_path = os.path.splitext(args.output)[0] + "_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"External labels detected in column: {label_col}")
        print(f"Saved external metrics to: {metrics_path}")

    ext = os.path.splitext(args.output)[1].lower()
    if ext == ".xlsx":
        out.to_excel(args.output, index=False)
    elif ext == ".csv":
        out.to_csv(args.output, index=False, encoding="utf-8-sig")
    else:
        raise ValueError("Output must be .xlsx or .csv")

    id_col = "ID" if "ID" in out.columns else out.columns[0]
    print(f"Loaded {len(model_paths)} model(s): {[seed_name_from_path(p) for p in model_paths]}")
    print(f"Input rows: {len(out)}")
    print(f"Rows with NaN descriptors by model: {nan_counts}")
    print(f"Saved predictions to: {args.output}")
    print(out[[id_col, "mean_prob_active_1", "std_prob_active_1", "n_models_pred_active", "n_models_total", "consensus_label"]].to_string(index=False))


if __name__ == "__main__":
    main()
