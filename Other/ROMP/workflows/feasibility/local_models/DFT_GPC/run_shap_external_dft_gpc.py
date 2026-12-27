#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import warnings
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import shap
except ImportError as exc:
    raise ImportError(
        "SHAP is not installed. Install it in your environment, e.g. `pip install shap`, "
        "then rerun this script."
    ) from exc



def read_table(path: str, sheet_name=0) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path, sheet_name=sheet_name)
    if ext == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input extension: {ext}. Use .csv, .xlsx, or .xls")


def load_model_package(model_dir: str) -> Tuple[object, List[str], Dict]:
    model_path = os.path.join(model_dir, "model_dft_gpc.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Cannot find model file: {model_path}")

    pkg = joblib.load(model_path)
    if not isinstance(pkg, dict) or "model" not in pkg:
        raise ValueError("model_dft_gpc.joblib does not look like the expected package with key 'model'.")

    model = pkg["model"]

    feature_columns = pkg.get("feature_columns")
    if feature_columns is None:
        feature_json = os.path.join(model_dir, "dft_feature_columns.json")
        if not os.path.exists(feature_json):
            raise FileNotFoundError(
                "Cannot find feature_columns in model package or dft_feature_columns.json in model_dir."
            )
        with open(feature_json, "r", encoding="utf-8") as f:
            feature_columns = json.load(f)

    feature_columns = list(feature_columns)
    return model, feature_columns, pkg


def build_external_matrix(df: pd.DataFrame, feature_columns: List[str], training_medians=None) -> Tuple[pd.DataFrame, Dict]:
    from predict_romp_feasibility_dft_gpc_binary import impute_from_training
    X_df, n_nan_rows, nan_counts, used = impute_from_training(df, feature_columns, training_medians)
    diagnostics = {
        "n_rows": int(df.shape[0]),
        "n_features": int(len(feature_columns)),
        "n_nan_descriptor_rows_before_imputation": n_nan_rows,
        "nan_counts_by_feature": nan_counts,
        "imputation_source": "training_set_medians",
        "training_medians_used": used,
    }
    return X_df, diagnostics


def make_background(X_all: pd.DataFrame, background_size: int, random_state: int):
    n = len(X_all)
    if n == 0:
        raise ValueError("Cannot build SHAP background from an empty dataset.")

    background_size = min(background_size, n)

    try:
        return shap.kmeans(X_all.to_numpy(dtype=float), background_size)
    except Exception as exc:
        warnings.warn(f"shap.kmeans failed ({exc}). Falling back to random background rows.")
        rng = np.random.default_rng(random_state)
        idx = rng.choice(n, size=background_size, replace=False)
        return X_all.iloc[idx].to_numpy(dtype=float)


def predict_active_probability(model, X):
    X_arr = np.asarray(X, dtype=float)
    return model.predict_proba(X_arr)[:, 1]


def normalize_shap_values(raw_values) -> np.ndarray:
    if isinstance(raw_values, list):
        if len(raw_values) == 1:
            raw_values = raw_values[0]
        elif len(raw_values) == 2:
            raw_values = raw_values[1]
        else:
            raise ValueError(f"Unexpected SHAP list length: {len(raw_values)}")

    arr = np.asarray(raw_values)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    if arr.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")
    return arr


def write_top_features_per_monomer(
    shap_values: np.ndarray,
    X_subset: pd.DataFrame,
    subset_df: pd.DataFrame,
    pred_prob: np.ndarray,
    out_path: str,
    id_col: str,
    top_k: int,
):
    rows = []
    feature_names = list(X_subset.columns)

    for i in range(shap_values.shape[0]):
        sid = subset_df.iloc[i][id_col] if id_col in subset_df.columns else i
        vals = shap_values[i, :]

        top_pos_idx = np.argsort(vals)[::-1][:top_k]
        top_neg_idx = np.argsort(vals)[:top_k]
        top_abs_idx = np.argsort(np.abs(vals))[::-1][:top_k]

        for rank, j in enumerate(top_pos_idx, start=1):
            rows.append({
                id_col: sid,
                "model_prob_active_1": float(pred_prob[i]),
                "direction": "positive_toward_active",
                "rank": rank,
                "feature": feature_names[j],
                "feature_value": float(X_subset.iloc[i, j]),
                "shap_value": float(vals[j]),
                "abs_shap_value": float(abs(vals[j])),
            })

        for rank, j in enumerate(top_neg_idx, start=1):
            rows.append({
                id_col: sid,
                "model_prob_active_1": float(pred_prob[i]),
                "direction": "negative_toward_inactive",
                "rank": rank,
                "feature": feature_names[j],
                "feature_value": float(X_subset.iloc[i, j]),
                "shap_value": float(vals[j]),
                "abs_shap_value": float(abs(vals[j])),
            })

        for rank, j in enumerate(top_abs_idx, start=1):
            rows.append({
                id_col: sid,
                "model_prob_active_1": float(pred_prob[i]),
                "direction": "largest_absolute",
                "rank": rank,
                "feature": feature_names[j],
                "feature_value": float(X_subset.iloc[i, j]),
                "shap_value": float(vals[j]),
                "abs_shap_value": float(abs(vals[j])),
            })

    pd.DataFrame(rows).to_csv(out_path, index=False)


def run_shap_for_subset(
    subset_name: str,
    subset_df: pd.DataFrame,
    X_all: pd.DataFrame,
    model,
    explainer,
    output_dir: str,
    id_col: str,
    nsamples: int,
    top_k: int,
    max_display: int,
):
    subset_dir = os.path.join(output_dir, subset_name)
    os.makedirs(subset_dir, exist_ok=True)

    if subset_df.empty:
        print(f"[WARN] {subset_name}: empty subset. Skipping.")
        return

    X_subset = X_all.loc[subset_df.index].copy()
    X_np = X_subset.to_numpy(dtype=float)

    print(f"[INFO] Running SHAP for {subset_name}: n={len(X_subset)}, p={X_subset.shape[1]}")
    raw_shap = explainer.shap_values(X_np, nsamples=nsamples)
    shap_values = normalize_shap_values(raw_shap)

    pred_prob = predict_active_probability(model, X_np)
    pred_label = (pred_prob >= 0.5).astype(int)

    pred_df = subset_df.copy()
    pred_df["model_prob_active_1"] = pred_prob
    pred_df["model_pred_label"] = pred_label
    pred_df.to_csv(os.path.join(subset_dir, "predictions_with_input_rows.csv"), index=False)

    id_series = subset_df[id_col].reset_index(drop=True) if id_col in subset_df.columns else pd.Series(range(len(subset_df)), name=id_col)
    shap_df = pd.DataFrame(shap_values, columns=X_subset.columns)
    shap_df.insert(0, id_col, id_series)
    shap_df.insert(1, "model_prob_active_1", pred_prob)
    shap_df.insert(2, "model_pred_label", pred_label)
    shap_df.to_csv(os.path.join(subset_dir, "shap_values.csv"), index=False)

    X_value_df = X_subset.reset_index(drop=True).copy()
    X_value_df.insert(0, id_col, id_series)
    X_value_df.to_csv(os.path.join(subset_dir, "feature_values_used_for_shap.csv"), index=False)

    imp = pd.DataFrame({
        "feature": X_subset.columns,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(os.path.join(subset_dir, "shap_mean_abs_importance.csv"), index=False)

    write_top_features_per_monomer(
        shap_values=shap_values,
        X_subset=X_subset.reset_index(drop=True),
        subset_df=subset_df.reset_index(drop=True),
        pred_prob=pred_prob,
        out_path=os.path.join(subset_dir, "shap_top_features_per_monomer.csv"),
        id_col=id_col,
        top_k=top_k,
    )

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_subset,
        feature_names=list(X_subset.columns),
        plot_type="bar",
        max_display=max_display,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(subset_dir, "shap_summary_bar.png"), dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_subset,
        feature_names=list(X_subset.columns),
        max_display=max_display,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(subset_dir, "shap_beeswarm.png"), dpi=300, bbox_inches="tight")
    plt.close()

    summary = {
        "subset_name": subset_name,
        "n_rows": int(len(subset_df)),
        "n_features": int(X_subset.shape[1]),
        "mean_model_prob_active_1": float(np.mean(pred_prob)),
        "n_pred_active_prob_ge_0p5": int(np.sum(pred_label == 1)),
        "n_pred_inactive_prob_lt_0p5": int(np.sum(pred_label == 0)),
        "top_15_mean_abs_shap_features": imp.head(15).to_dict(orient="records"),
    }
    with open(os.path.join(subset_dir, "subset_shap_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[DONE] {subset_name}: outputs saved to {subset_dir}")


def check_subset_ids(df: pd.DataFrame, ids: List[str], id_col: str, subset_name: str) -> pd.DataFrame:
    if id_col not in df.columns:
        raise ValueError(f"Cannot find id_col='{id_col}' in input table.")

    present = set(df[id_col].astype(str))
    missing = [x for x in ids if x not in present]
    if missing:
        print(f"[WARN] {subset_name}: {len(missing)} requested IDs not found:")
        print("       " + ", ".join(missing))

    subset = df[df[id_col].astype(str).isin(ids)].copy()
    order = {x: i for i, x in enumerate(ids)}
    subset["__subset_order__"] = subset[id_col].astype(str).map(order)
    subset = subset.sort_values("__subset_order__").drop(columns="__subset_order__")
    return subset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True, help="Directory containing model_dft_gpc.joblib")
    parser.add_argument("--input", required=True, help="External validation table, .csv/.xlsx/.xls")
    parser.add_argument("--output_dir", required=True, help="Output directory for SHAP results")
    parser.add_argument("--sheet_name", default=0, help="Excel sheet name or index; default first sheet")
    parser.add_argument("--subsets", default=None, help="JSON mapping subset names to user-selected IDs")
    parser.add_argument("--id_col", default="ID", help="ID column name; default ID")
    parser.add_argument("--background_size", type=int, default=30, help="Number of kmeans background samples for KernelExplainer")
    parser.add_argument("--nsamples", type=int, default=300, help="SHAP KernelExplainer nsamples. Increase for more stable values.")
    parser.add_argument("--top_k", type=int, default=5, help="Top positive/negative/absolute contributors per monomer")
    parser.add_argument("--max_display", type=int, default=20, help="Max features shown in SHAP summary plots")
    parser.add_argument("--random_state", type=int, default=40)
    args = parser.parse_args()

    sheet_name = args.sheet_name
    if isinstance(sheet_name, str) and sheet_name.isdigit():
        sheet_name = int(sheet_name)

    os.makedirs(args.output_dir, exist_ok=True)

    print("[INFO] Loading model package...")
    model, feature_columns, pkg = load_model_package(args.model_dir)
    print(f"[INFO] Loaded model with {len(feature_columns)} features.")
    print(f"[INFO] has dihedral = {'dihedral' in feature_columns}")

    print("[INFO] Reading external validation table...")
    df = read_table(args.input, sheet_name=sheet_name)
    if args.id_col not in df.columns:
        raise ValueError(f"Input table does not contain id_col='{args.id_col}'. Columns: {list(df.columns)}")
    df[args.id_col] = df[args.id_col].astype(str)
    print(f"[INFO] External table shape: {df.shape}")

    X_all, diagnostics = build_external_matrix(df, feature_columns, pkg.get("training_medians"))
    print(f"[INFO] Rows with NaN descriptors before imputation: {diagnostics['n_nan_descriptor_rows_before_imputation']}")

    run_summary = {
        "model_dir": args.model_dir,
        "input": args.input,
        "input_shape": [int(df.shape[0]), int(df.shape[1])],
        "id_col": args.id_col,
        "feature_count": int(len(feature_columns)),
        "feature_columns": feature_columns,
        "has_dihedral": "dihedral" in feature_columns,
        "background_size": int(min(args.background_size, len(X_all))),
        "nsamples": int(args.nsamples),
        "matrix_diagnostics": diagnostics,
    }
    with open(os.path.join(args.output_dir, "run_shap_summary.json"), "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)

    print("[INFO] Building SHAP background...")
    background = make_background(X_all, args.background_size, args.random_state)

    print("[INFO] Initializing KernelExplainer for predict_proba[:, 1]...")
    explainer = shap.KernelExplainer(lambda X: predict_active_probability(model, X), background)

    subsets = {"all_external": df.copy()}
    if args.subsets:
        with open(args.subsets, encoding="utf-8") as f:
            membership = json.load(f)
        for name, ids in membership.items():
            if not name.isidentifier() or name in subsets:
                raise ValueError(f"Invalid or duplicate subset name: {name}")
            subsets[name] = check_subset_ids(df, ids, args.id_col, name)

    for subset_name, subset_df in subsets.items():
        run_shap_for_subset(
            subset_name=subset_name,
            subset_df=subset_df,
            X_all=X_all,
            model=model,
            explainer=explainer,
            output_dir=args.output_dir,
            id_col=args.id_col,
            nsamples=args.nsamples,
            top_k=args.top_k,
            max_display=args.max_display,
        )

    print("\n=== SHAP analysis complete ===")
    print(f"Output directory: {args.output_dir}")
    print("Key files inside each subset folder:")
    print("  shap_values.csv")
    print("  shap_mean_abs_importance.csv")
    print("  shap_top_features_per_monomer.csv")
    print("  shap_summary_bar.png")
    print("  shap_beeswarm.png")


if __name__ == "__main__":
    main()
