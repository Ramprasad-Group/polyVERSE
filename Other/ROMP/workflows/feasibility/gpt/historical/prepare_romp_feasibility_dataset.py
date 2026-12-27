#!/usr/bin/env python3

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SYSTEM_PROMPT = (
    "You are a ROMP feasibility classifier. Given a monomer SMILES, predict whether "
    "the monomer is feasible for ring-opening metathesis polymerization (ROMP). "
    "Output only one character: 1 for ROMP-active/feasible, or 0 for ROMP-inactive/not feasible."
)


def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(p)
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(p)
    raise ValueError(f"Unsupported input format: {suffix}. Use CSV, XLSX, or XLS.")


def normalize_label(x) -> str:
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s == "":
        return None

    try:
        f = float(s)
        if f == 0:
            return "0"
        if f == 1:
            return "1"
    except ValueError:
        pass

    sl = s.lower()
    active_values = {"active", "romp-active", "romp active", "feasible", "yes", "true"}
    inactive_values = {"inactive", "romp-inactive", "romp inactive", "not feasible", "no", "false"}
    if sl in active_values:
        return "1"
    if sl in inactive_values:
        return "0"

    raise ValueError(f"Cannot normalize label value {x!r}. Expected 0/1 or active/inactive-like labels.")


def clean_smiles(x) -> str:
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return None
    return s


def make_chat_record(smiles: str, label: str, smiles_kind: str = "monomer"):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Predict ROMP feasibility for this {smiles_kind} SMILES: {smiles}",
            },
            {"role": "assistant", "content": label},
        ]
    }


def save_jsonl(records, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Training table: CSV/XLSX/XLS")
    parser.add_argument("--output_dir", default="gpt_feasibility_data")
    parser.add_argument("--smiles_col", default="Monomer_smiles")
    parser.add_argument("--label_col", default="target_property")
    parser.add_argument("--train_frac", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drop_duplicates", action="store_true")
    parser.add_argument(
        "--smiles_kind",
        default="monomer",
        help="Text inserted into the prompt, e.g. monomer or polymer. Default: monomer",
    )
    parser.add_argument(
        "--no_stratify",
        action="store_true",
        help="Disable stratified train/validation split. Default is stratified by label.",
    )
    parser.add_argument("--external_input", default=None, help="Optional external prediction table, e.g. M1-M10 XLSX")
    parser.add_argument("--external_smiles_col", default=None, help="SMILES column in external table")
    parser.add_argument("--external_id_col", default=None, help="ID column in external table")
    args = parser.parse_args()

    if not (0 < args.train_frac < 1):
        raise ValueError("--train_frac must be between 0 and 1.")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = read_table(args.input)
    missing = [c for c in [args.smiles_col, args.label_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Available columns: {list(df.columns)}")

    work = df[[args.smiles_col, args.label_col]].copy()
    work.columns = ["smiles", "label"]
    work["smiles"] = work["smiles"].apply(clean_smiles)
    work["label"] = work["label"].apply(normalize_label)
    work = work.dropna(subset=["smiles", "label"]).reset_index(drop=True)

    if args.drop_duplicates:
        before = len(work)
        work = work.drop_duplicates(subset=["smiles", "label"]).reset_index(drop=True)
        print(f"Dropped duplicate smiles-label rows: {before - len(work)}")

    if work.empty:
        raise ValueError("No valid rows remain after cleaning smiles and labels.")

    label_counts = work["label"].value_counts().sort_index()
    print("Cleaned label counts:")
    for label, count in label_counts.items():
        print(f"  {label}: {count}")

    stratify = None if args.no_stratify else work["label"]
    if stratify is not None and label_counts.min() < 2:
        print("Warning: at least one class has <2 rows; disabling stratified split.")
        stratify = None

    train_df, val_df = train_test_split(
        work,
        train_size=args.train_frac,
        random_state=args.seed,
        shuffle=True,
        stratify=stratify,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    train_csv = outdir / "train.csv"
    val_csv = outdir / "validation.csv"
    all_csv = outdir / "all_cleaned.csv"
    work.to_csv(all_csv, index=False)
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)

    train_records = [make_chat_record(r["smiles"], r["label"], args.smiles_kind) for _, r in train_df.iterrows()]
    val_records = [make_chat_record(r["smiles"], r["label"], args.smiles_kind) for _, r in val_df.iterrows()]
    save_jsonl(train_records, outdir / "train.jsonl")
    save_jsonl(val_records, outdir / "validation.jsonl")

    print("Done preparing GPT feasibility fine-tuning data.")
    print(f"All cleaned rows: {len(work)}")
    print(f"Train rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Wrote: {outdir / 'train.jsonl'}")
    print(f"Wrote: {outdir / 'validation.jsonl'}")

    if args.external_input:
        ext = read_table(args.external_input)
        ext_smiles_col = args.external_smiles_col or args.smiles_col
        if ext_smiles_col not in ext.columns:
            raise ValueError(
                f"Missing external SMILES column {ext_smiles_col!r}. Available columns: {list(ext.columns)}"
            )
        if args.external_id_col and args.external_id_col not in ext.columns:
            raise ValueError(
                f"Missing external ID column {args.external_id_col!r}. Available columns: {list(ext.columns)}"
            )

        ids = ext[args.external_id_col].astype(str).str.strip() if args.external_id_col else pd.Series(range(1, len(ext) + 1)).astype(str)
        pred_inputs = pd.DataFrame({
            "id": ids,
            "smiles": ext[ext_smiles_col].apply(clean_smiles),
        })
        pred_inputs = pred_inputs.dropna(subset=["smiles"]).reset_index(drop=True)
        external_csv = outdir / "external_prediction_inputs.csv"
        pred_inputs.to_csv(external_csv, index=False)
        print(f"External prediction rows: {len(pred_inputs)}")
        print(f"Wrote: {external_csv}")


if __name__ == "__main__":
    main()
