#!/usr/bin/env python3

import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
from sklearn.utils import shuffle

SYSTEM_PROMPT = (
    "You are a synthesis chemist expert in determining the synthesis procedure "
    "of a ring-opening metathesis polymer. The procedure differs in terms of "
    "catalysts, solvents, and atmosphere."
)


def clean_steps(text):
    if pd.isna(text):
        return None
    text = str(text)
    text = re.sub(r'"+', '"', text)
    text = text.strip().strip('"')
    return text


def make_chat_record(polymer_smiles: str, steps: str):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"What is the synthesis procedure of the polymer with SMILES {polymer_smiles}?",
            },
            {"role": "assistant", "content": steps},
        ]
    }


def save_jsonl(records, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def coverage_split(df: pd.DataFrame, train_frac: float, seed: int):
    df = shuffle(df, random_state=seed).reset_index(drop=True)

    target_train_size = int(round(len(df) * train_frac))
    train_smiles = set()
    train_steps = set()
    train_rows = []
    test_rows = []

    for _, row in df.iterrows():
        smi = row["Polymer_smiles"]
        steps = row["Steps"]
        if smi not in train_smiles or steps not in train_steps:
            train_rows.append(row)
            train_smiles.add(smi)
            train_steps.add(steps)
        else:
            test_rows.append(row)

    if len(train_rows) > target_train_size:
        excess = train_rows[target_train_size:]
        train_rows = train_rows[:target_train_size]
        test_rows.extend(excess)

    while len(train_rows) < target_train_size and test_rows:
        train_rows.append(test_rows.pop(0))

    train_df = pd.DataFrame(train_rows).reset_index(drop=True)
    test_df = pd.DataFrame(test_rows).reset_index(drop=True)
    return train_df, test_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input CSV or Excel file")
    parser.add_argument("--output_dir", default="recipe_ft_data", help="Output directory")
    parser.add_argument("--polymer_col", default="Polymer_smiles")
    parser.add_argument("--steps_col", default="Steps")
    parser.add_argument("--train_frac", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drop_duplicates", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input) if Path(args.input).suffix.lower() == ".csv" else pd.read_excel(args.input)
    missing = [c for c in [args.polymer_col, args.steps_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Available columns: {list(df.columns)}")

    df = df[[args.polymer_col, args.steps_col]].copy()
    df.columns = ["Polymer_smiles", "Steps"]
    df["Polymer_smiles"] = df["Polymer_smiles"].astype(str).str.strip()
    df["Steps"] = df["Steps"].apply(clean_steps)
    df = df.dropna(subset=["Polymer_smiles", "Steps"])
    df = df[(df["Polymer_smiles"] != "") & (df["Steps"] != "")]

    if args.drop_duplicates:
        df = df.drop_duplicates(subset=["Polymer_smiles", "Steps"]).reset_index(drop=True)

    polymer_steps_csv = outdir / "polymer_steps.csv"
    df.to_csv(polymer_steps_csv, index=False)

    train_df, test_df = coverage_split(df, args.train_frac, args.seed)
    train_csv = outdir / "polymer_steps_train.csv"
    test_csv = outdir / "polymer_steps_test.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    train_records = [make_chat_record(r["Polymer_smiles"], r["Steps"]) for _, r in train_df.iterrows()]
    test_records = [make_chat_record(r["Polymer_smiles"], r["Steps"]) for _, r in test_df.iterrows()]
    save_jsonl(train_records, outdir / "train.jsonl")
    save_jsonl(test_records, outdir / "test.jsonl")

    print("Done.")
    print(f"All cleaned rows: {len(df)}")
    print(f"Train rows: {len(train_df)}")
    print(f"Test rows: {len(test_df)}")
    print(f"Unique Polymer_smiles: {df['Polymer_smiles'].nunique()}")
    print(f"Unique Steps: {df['Steps'].nunique()}")
    print(f"Wrote: {outdir / 'train.jsonl'}")
    print(f"Wrote: {outdir / 'test.jsonl'}")


if __name__ == "__main__":
    main()
