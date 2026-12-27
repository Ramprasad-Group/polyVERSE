#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
from typing import List, Optional

import pandas as pd
from sklearn.model_selection import train_test_split


def read_table(path: str, sheet_name=0) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path, sheet_name=sheet_name)
    if ext == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input extension: {ext}. Use .csv, .xlsx, or .xls")


def parse_int_list(text: str) -> List[int]:
    out = []
    for item in str(text).split(","):
        item = item.strip()
        if item:
            out.append(int(item))
    if not out:
        raise ValueError("At least one seed is required")
    return out


def parse_str_list(text: Optional[str]) -> List[str]:
    if text is None or str(text).strip() == "":
        return []
    return [x.strip() for x in str(text).split(",") if x.strip()]


def maybe_make_id(df: pd.DataFrame, id_col: str, make_id: bool) -> pd.DataFrame:
    if id_col in df.columns:
        return df
    if not make_id:
        return df
    df = df.copy()
    df.insert(0, id_col, [f"ROW_{i+1}" for i in range(len(df))])
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input table, .csv/.xlsx/.xls")
    parser.add_argument("--sheet_name", default=0, help="Excel sheet name or index; default first sheet")
    parser.add_argument("--split_dir", default="romp_90_10_splits", help="Output directory for split files")
    parser.add_argument("--clean_csv", default=None, help="Optional cleaned full dataset CSV path")
    parser.add_argument("--label_col", default="target_property", help="Binary label column")
    parser.add_argument("--id_col", default="ID", help="ID column name used for optional sorting/reporting")
    parser.add_argument("--make_id_if_missing", action="store_true", help="Create ID column if missing")
    parser.add_argument("--required_cols", default=None,
                        help="Comma-separated columns that must be present and non-missing, e.g. smiles1,target_property")
    parser.add_argument("--keep_cols", default=None,
                        help="Optional comma-separated columns to keep. Default keeps all columns")
    parser.add_argument("--drop_duplicate_col", default=None,
                        help="Optional column for duplicate removal, e.g. smiles1 or PSMILES")
    parser.add_argument("--duplicate_keep", default="first", choices=["first", "last"],
                        help="Which duplicate to keep if --drop_duplicate_col is used")
    parser.add_argument("--test_size", type=float, default=0.10, help="Test fraction")
    parser.add_argument("--seeds", default="40,41,42,43,44", help="Comma-separated random seeds")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle rows before saving each split instead of sorting by ID/index")
    args = parser.parse_args()

    sheet_name = args.sheet_name
    if isinstance(sheet_name, str) and sheet_name.isdigit():
        sheet_name = int(sheet_name)

    df_raw = read_table(args.input, sheet_name=sheet_name)
    raw_shape = [int(df_raw.shape[0]), int(df_raw.shape[1])]

    df = df_raw.dropna(how="all").copy()
    rows_all_blank_dropped = int(df_raw.shape[0] - df.shape[0])

    if args.label_col not in df.columns:
        raise ValueError(f"Input is missing label column: {args.label_col}. Available columns: {list(df.columns)}")

    keep_cols = parse_str_list(args.keep_cols)
    if keep_cols:
        missing_keep = [c for c in keep_cols if c not in df.columns]
        if missing_keep:
            raise ValueError(f"--keep_cols contains missing columns: {missing_keep}. Available: {list(df.columns)}")
        df = df[keep_cols].copy()

    required_cols = parse_str_list(args.required_cols)
    if not required_cols:
        required_cols = [args.label_col]
    missing_required = [c for c in required_cols if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}. Available: {list(df.columns)}")

    rows_before_required_drop = len(df)
    df = df.dropna(subset=required_cols).copy()
    rows_missing_required_dropped = int(rows_before_required_drop - len(df))

    y = pd.to_numeric(df[args.label_col], errors="coerce")
    rows_before_label_drop = len(df)
    df = df.loc[y.notna()].copy()
    y = pd.to_numeric(df[args.label_col], errors="coerce")
    rows_bad_label_dropped = int(rows_before_label_drop - len(df))
    df[args.label_col] = y.astype(int)

    label_values = sorted(df[args.label_col].unique().tolist())
    if not set(label_values).issubset({0, 1}):
        raise ValueError(f"{args.label_col} must be binary 0/1. Found values: {label_values}")
    if len(label_values) != 2:
        raise ValueError(f"Need both classes 0 and 1 for stratified split. Found values: {label_values}")

    duplicate_removed = 0
    if args.drop_duplicate_col:
        if args.drop_duplicate_col not in df.columns:
            raise ValueError(f"--drop_duplicate_col not found: {args.drop_duplicate_col}")
        duplicate_removed = int(df.duplicated(subset=[args.drop_duplicate_col]).sum())
        df = df.drop_duplicates(subset=[args.drop_duplicate_col], keep=args.duplicate_keep).copy()

    df = maybe_make_id(df, args.id_col, args.make_id_if_missing)

    clean_csv = args.clean_csv
    os.makedirs(args.split_dir, exist_ok=True)
    if clean_csv is None:
        clean_csv = os.path.join(args.split_dir, "cleaned_input_dataset.csv")
    clean_parent = os.path.dirname(os.path.abspath(clean_csv))
    if clean_parent:
        os.makedirs(clean_parent, exist_ok=True)
    df.to_csv(clean_csv, index=False, encoding="utf-8-sig")

    seeds = parse_int_list(args.seeds)
    split_summaries = []
    for seed in seeds:
        train_df, test_df = train_test_split(
            df,
            test_size=args.test_size,
            random_state=seed,
            stratify=df[args.label_col],
        )

        if args.shuffle:
            train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
            test_df = test_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        elif args.id_col in df.columns:
            train_df = train_df.sort_values(args.id_col).reset_index(drop=True)
            test_df = test_df.sort_values(args.id_col).reset_index(drop=True)
        else:
            train_df = train_df.sort_index().reset_index(drop=True)
            test_df = test_df.sort_index().reset_index(drop=True)

        train_path = os.path.join(args.split_dir, f"split_seed{seed}_train.csv")
        test_path = os.path.join(args.split_dir, f"split_seed{seed}_test.csv")
        train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
        test_df.to_csv(test_path, index=False, encoding="utf-8-sig")

        split_summaries.append({
            "seed": int(seed),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_label_counts": {str(k): int(v) for k, v in train_df[args.label_col].value_counts().sort_index().items()},
            "test_label_counts": {str(k): int(v) for k, v in test_df[args.label_col].value_counts().sort_index().items()},
            "train_path": train_path,
            "test_path": test_path,
        })

    report = {
        "input": args.input,
        "raw_shape": raw_shape,
        "clean_shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": list(df.columns),
        "label_col": args.label_col,
        "label_counts_clean": {str(k): int(v) for k, v in df[args.label_col].value_counts().sort_index().items()},
        "rows_all_blank_dropped": rows_all_blank_dropped,
        "rows_missing_required_dropped": rows_missing_required_dropped,
        "rows_bad_label_dropped": rows_bad_label_dropped,
        "drop_duplicate_col": args.drop_duplicate_col,
        "duplicate_removed": duplicate_removed,
        "test_size": float(args.test_size),
        "seeds": seeds,
        "clean_csv": clean_csv,
        "split_dir": args.split_dir,
        "splits": split_summaries,
    }

    report_path = os.path.join(args.split_dir, "split_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== ROMP generic 90/10 split complete ===")
    print(f"Raw table: {raw_shape[0]} rows x {raw_shape[1]} columns")
    print(f"Clean table: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Label counts: {df[args.label_col].value_counts().sort_index().to_dict()}")
    print(f"Saved clean CSV: {clean_csv}")
    print(f"Saved splits to: {args.split_dir}")
    print(f"Saved report: {report_path}")
    for s in split_summaries:
        print(f"seed{s['seed']}: train={s['train_rows']} {s['train_label_counts']} | test={s['test_rows']} {s['test_label_counts']}")


if __name__ == "__main__":
    main()
