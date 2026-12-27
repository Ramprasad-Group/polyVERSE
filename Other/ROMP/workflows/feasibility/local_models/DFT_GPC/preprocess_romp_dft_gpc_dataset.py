#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CURATED_DFT_FEATURES = [
    "Delta_Enthalpy", "Delta_Gibbs", "Bond_length", "angle1", "angle2", "dihedral",
    "vbur_min", "vbur_max",
    "charge_ave", "charge_min", "charge_max",
    "HOMO", "LUMO", "HOMO_LUMO_Gap",
    "ODI_HOMO_1", "ODI_HOMO", "ODI_LUMO", "ODI_LUMO_Add1", "ODI_Mean", "ODI_Std",
    "Farthest_Distance", "Mol_Radius", "Mol_Size_Short", "Mol_Size_2", "Mol_Size_L",
    "Length_Ratio", "Len_Div_Diameter",
    "MPP", "SDP", "Dipole_Moment", "Quadrupole_Moment", "Octopole_Moment",
    "Volume", "Density",
    "ESPmin", "ESPmax", "Overall_Surface_Area", "Pos_Surface_Area", "Neg_Surface_Area",
    "Overall_Average", "Pos_Average", "Neg_Average", "Overall_Variance",
    "Nu", "Pi", "MPI", "Nonpolar_Area", "Polar_Area",
    "ALIEmin", "ALIEmax", "ALIE_Ave", "ALIE_Var",
    "LEAmin", "LEAmax", "LEA_Ave", "LEA_Var",
]

ID_CANDIDATES = ["ID", "id", "Name", "name", "SampleName"]
SMILES_CANDIDATES = ["SMILES", "smiles", "monomer_smiles", "Monomer_smiles", "smiles1"]


def read_table(path: str, sheet_name=0) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path, sheet_name=sheet_name)
    if ext == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input extension: {ext}. Use .xlsx, .xls, or .csv")


def pick_first_existing(columns: List[str], candidates: List[str], required: bool = False, label: str = "column"):
    for c in candidates:
        if c in columns:
            return c
    if required:
        raise ValueError(f"Cannot find required {label}. Tried: {candidates}")
    return None


def parse_seeds(seed_text: str) -> List[int]:
    seeds = []
    for x in seed_text.split(','):
        x = x.strip()
        if x:
            seeds.append(int(x))
    if not seeds:
        raise ValueError("At least one seed is required")
    return seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Merged ROMP DFT table, .xlsx/.xls/.csv")
    parser.add_argument("--sheet_name", default=0, help="Excel sheet name or index; default: first sheet")
    parser.add_argument("--clean_csv", default="ROMP_DFT_GPC_clean.csv", help="Output cleaned CSV")
    parser.add_argument("--split_dir", default="dft_gpc_90_10_splits", help="Output directory for split_seedXX_train/test.csv")
    parser.add_argument("--label_col", default="target_property", help="Binary label column")
    parser.add_argument("--id_col", default=None, help="ID column. Default: auto-detect")
    parser.add_argument("--smiles_col", default=None, help="SMILES column. Default: auto-detect if present")
    parser.add_argument("--test_size", type=float, default=0.10, help="Test fraction for stratified splits")
    parser.add_argument("--seeds", default="40,41,42,43,44", help="Comma-separated split seeds")
    parser.add_argument("--drop_missing_descriptors", action="store_true", help="Drop rows with missing values in selected descriptors")
    parser.add_argument("--min_nonmissing_fraction", type=float, default=0.0,
                        help="Optionally drop selected descriptor columns with nonmissing fraction below this value")
    args = parser.parse_args()

    sheet_name = args.sheet_name
    if isinstance(sheet_name, str) and sheet_name.isdigit():
        sheet_name = int(sheet_name)

    df_raw = read_table(args.input, sheet_name=sheet_name)
    cols = df_raw.columns.tolist()

    id_col = args.id_col or pick_first_existing(cols, ID_CANDIDATES, required=True, label="ID column")
    smiles_col = args.smiles_col or pick_first_existing(cols, SMILES_CANDIDATES, required=False, label="SMILES column")
    label_col = args.label_col
    if label_col not in df_raw.columns:
        raise ValueError(f"Input is missing label column: {label_col}")

    train_script_exclude = {
        "ID", "id", "name", "Name", "target_property", "reactivity", "reactivity.1",
        "monomer_smiles", "smiles", "SMILES", "smiles1", "PSMILES",
    }
    numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    auto_numeric_features = [c for c in numeric_cols if c not in train_script_exclude]
    charge_like_cols = [c for c in auto_numeric_features if re.fullmatch(r"charge\d+", str(c))]
    all_nan_auto_cols = [c for c in auto_numeric_features if df_raw[c].isna().all()]

    selected_features = [c for c in CURATED_DFT_FEATURES if c in df_raw.columns]
    missing_curated_features = [c for c in CURATED_DFT_FEATURES if c not in df_raw.columns]

    if args.min_nonmissing_fraction > 0:
        keep = []
        dropped_low_coverage = []
        for c in selected_features:
            frac = float(df_raw[c].notna().mean())
            if frac >= args.min_nonmissing_fraction:
                keep.append(c)
            else:
                dropped_low_coverage.append(c)
        selected_features = keep
    else:
        dropped_low_coverage = []

    if not selected_features:
        raise RuntimeError("No curated DFT descriptor columns were found in the input table.")

    base_cols = [id_col]
    if smiles_col and smiles_col != id_col:
        base_cols.append(smiles_col)
    base_cols.append(label_col)

    clean = df_raw[base_cols + selected_features].copy()
    rename_map = {id_col: "ID", label_col: "target_property"}
    if smiles_col:
        rename_map[smiles_col] = "SMILES"
    clean = clean.rename(columns=rename_map)

    y = pd.to_numeric(clean["target_property"], errors="coerce")
    missing_label_rows = int(y.isna().sum())
    clean = clean.loc[y.notna()].copy()
    clean["target_property"] = pd.to_numeric(clean["target_property"], errors="coerce").astype(int)
    label_values = sorted(clean["target_property"].unique().tolist())
    if not set(label_values).issubset({0, 1}):
        raise ValueError(f"target_property must be binary 0/1 after dropping missing labels. Found: {label_values}")

    descriptor_nan_before = {}
    for c in selected_features:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
        descriptor_nan_before[c] = int(clean[c].isna().sum())

    duplicate_ids = int(clean["ID"].duplicated().sum())
    if duplicate_ids:
        clean = clean.drop_duplicates(subset=["ID"], keep="last").copy()

    rows_before_drop = len(clean)
    if args.drop_missing_descriptors:
        clean = clean.dropna(subset=selected_features).copy()
    rows_dropped_missing_descriptors = rows_before_drop - len(clean)

    out_dir = os.path.dirname(os.path.abspath(args.clean_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    clean.to_csv(args.clean_csv, index=False, encoding="utf-8-sig")

    feature_txt = os.path.join(os.path.dirname(os.path.abspath(args.clean_csv)), "feature_columns.txt")
    feature_json = os.path.join(os.path.dirname(os.path.abspath(args.clean_csv)), "feature_columns.json")
    with open(feature_txt, "w", encoding="utf-8") as f:
        f.write(",".join(selected_features) + "\n")
    with open(feature_json, "w", encoding="utf-8") as f:
        json.dump(selected_features, f, indent=2, ensure_ascii=False)

    os.makedirs(args.split_dir, exist_ok=True)
    seeds = parse_seeds(args.seeds)
    split_summaries = []
    for seed in seeds:
        train_df, test_df = train_test_split(
            clean,
            test_size=args.test_size,
            random_state=seed,
            stratify=clean["target_property"],
        )
        train_df = train_df.sort_values("ID").reset_index(drop=True)
        test_df = test_df.sort_values("ID").reset_index(drop=True)
        train_path = os.path.join(args.split_dir, f"split_seed{seed}_train.csv")
        test_path = os.path.join(args.split_dir, f"split_seed{seed}_test.csv")
        train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
        test_df.to_csv(test_path, index=False, encoding="utf-8-sig")
        split_summaries.append({
            "seed": seed,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_label_counts": {str(k): int(v) for k, v in train_df["target_property"].value_counts().sort_index().items()},
            "test_label_counts": {str(k): int(v) for k, v in test_df["target_property"].value_counts().sort_index().items()},
            "train_path": train_path,
            "test_path": test_path,
        })

    report = {
        "input": args.input,
        "raw_shape": [int(df_raw.shape[0]), int(df_raw.shape[1])],
        "clean_shape": [int(clean.shape[0]), int(clean.shape[1])],
        "id_col_used": id_col,
        "smiles_col_used": smiles_col,
        "label_col_used": label_col,
        "missing_label_rows_dropped": missing_label_rows,
        "duplicate_ids_removed_keep_last": duplicate_ids,
        "rows_dropped_missing_descriptors": int(rows_dropped_missing_descriptors),
        "label_counts_clean": {str(k): int(v) for k, v in clean["target_property"].value_counts().sort_index().items()},
        "training_script_auto_numeric_feature_count_raw": int(len(auto_numeric_features)),
        "charge_like_auto_feature_count_raw": int(len(charge_like_cols)),
        "all_nan_auto_feature_count_raw": int(len(all_nan_auto_cols)),
        "selected_feature_count": int(len(selected_features)),
        "selected_features": selected_features,
        "missing_curated_features": missing_curated_features,
        "dropped_low_coverage_features": dropped_low_coverage,
        "descriptor_nan_counts_after_numeric_conversion": descriptor_nan_before,
        "clean_csv": args.clean_csv,
        "feature_columns_txt": feature_txt,
        "feature_columns_json": feature_json,
        "split_dir": args.split_dir,
        "splits": split_summaries,
    }

    report_path = os.path.join(os.path.dirname(os.path.abspath(args.clean_csv)), "preprocessing_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== ROMP DFT-GPC preprocessing complete ===")
    print(f"Raw table: {df_raw.shape[0]} rows x {df_raw.shape[1]} columns")
    print(f"Clean table: {clean.shape[0]} rows x {clean.shape[1]} columns")
    print(f"Label counts: {clean['target_property'].value_counts().sort_index().to_dict()}")
    print(f"Training script would auto-select {len(auto_numeric_features)} numeric features from raw table")
    print(f"  charge-like columns among them: {len(charge_like_cols)}")
    print(f"  all-NaN columns among them: {len(all_nan_auto_cols)}")
    print(f"Selected curated DFT features: {len(selected_features)}")
    if missing_curated_features:
        print(f"Missing curated features skipped: {missing_curated_features}")
    print(f"Saved clean CSV: {args.clean_csv}")
    print(f"Saved feature list: {feature_txt}")
    print(f"Saved splits to: {args.split_dir}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
