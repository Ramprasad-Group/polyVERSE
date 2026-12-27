#!/usr/bin/env python3

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.utils import shuffle

SYSTEM_PROMPT = (
    "You are a synthesis chemist expert in determining the synthesis procedure "
    "of a ring-opening metathesis polymer. The procedure differs in terms of "
    "catalysts, solvents, and atmosphere. Return a JSON object with keys: "
    "Catalyst, Solvent, Atmosphere, Temperature, Quenching_agent, "
    "Precipitating_agent, Steps."
)

OUTPUT_COLUMNS = [
    "Catalyst",
    "Solvent",
    "Atmosphere",
    "Temperature",
    "Quenching_agent",
    "Precipitating_agent",
    "Steps",
]


def clean_steps(text):
    if pd.isna(text):
        return None
    text = str(text)
    text = re.sub(r'"+', '"', text)
    text = text.strip().strip('"')
    return text


def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'"+', '"', text)
    text = text.strip().strip('"')
    return text


def make_chat_record(monomer_smiles: str, polymer_smiles: str, row: pd.Series):
    output = {col: clean_text(row.get(col, "")) for col in OUTPUT_COLUMNS}
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "What is the synthesis procedure of the polymer with "
                    f"monomer SMILES {monomer_smiles} and polymer SMILES {polymer_smiles}?"
                ),
            },
            {"role": "assistant", "content": json.dumps(output, ensure_ascii=False)},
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
    parser.add_argument("--monomer_col", default="Monomer_smiles")
    parser.add_argument("--polymer_col", default="Polymer_smiles")
    parser.add_argument("--steps_col", default="Steps")
    parser.add_argument("--catalyst_col", default="Catalyst")
    parser.add_argument("--solvent_col", default="Solvent")
    parser.add_argument("--atmosphere_col", default="Atmosphere")
    parser.add_argument("--temperature_col", default="Temperature")
    parser.add_argument("--quenching_col", default="Quenching_agent")
    parser.add_argument("--precipitating_col", default="Precipitating_agent")
    parser.add_argument("--train_frac", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drop_duplicates", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input) if Path(args.input).suffix.lower() == ".csv" else pd.read_excel(args.input)
    required_source_cols = [
        args.monomer_col,
        args.polymer_col,
        args.steps_col,
        args.catalyst_col,
        args.solvent_col,
        args.atmosphere_col,
        args.quenching_col,
        args.precipitating_col,
    ]
    missing = [c for c in required_source_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Available columns: {list(df.columns)}")

    source_cols = required_source_cols.copy()
    has_temperature = args.temperature_col in df.columns
    if has_temperature:
        source_cols.append(args.temperature_col)
    else:
        print(f"Warning: temperature column '{args.temperature_col}' not found. Filling Temperature with empty strings.")

    df = df[source_cols].copy()
    rename_map = {
        args.monomer_col: "Monomer_smiles",
        args.polymer_col: "Polymer_smiles",
        args.steps_col: "Steps",
        args.catalyst_col: "Catalyst",
        args.solvent_col: "Solvent",
        args.atmosphere_col: "Atmosphere",
        args.quenching_col: "Quenching_agent",
        args.precipitating_col: "Precipitating_agent",
    }
    if has_temperature:
        rename_map[args.temperature_col] = "Temperature"
    df = df.rename(columns=rename_map)
    if not has_temperature:
        df["Temperature"] = ""

    df["Monomer_smiles"] = df["Monomer_smiles"].astype(str).str.strip()
    df["Polymer_smiles"] = df["Polymer_smiles"].astype(str).str.strip()
    df["Steps"] = df["Steps"].apply(clean_steps)
    for col in [c for c in OUTPUT_COLUMNS if c != "Steps"]:
        df[col] = df[col].apply(clean_text)
    df = df.dropna(subset=["Monomer_smiles", "Polymer_smiles", "Steps"])
    df = df[(df["Monomer_smiles"] != "") & (df["Polymer_smiles"] != "") & (df["Steps"] != "")]

    if args.drop_duplicates:
        df = df.drop_duplicates(subset=["Monomer_smiles", "Polymer_smiles", "Steps"]).reset_index(drop=True)

    polymer_steps_csv = outdir / "polymer_steps.csv"
    df[["Monomer_smiles", "Polymer_smiles"] + OUTPUT_COLUMNS].to_csv(polymer_steps_csv, index=False)

    train_df, test_df = coverage_split(df, args.train_frac, args.seed)
    train_csv = outdir / "polymer_steps_train.csv"
    test_csv = outdir / "polymer_steps_test.csv"
    train_df[["Monomer_smiles", "Polymer_smiles"] + OUTPUT_COLUMNS].to_csv(train_csv, index=False)
    test_df[["Monomer_smiles", "Polymer_smiles"] + OUTPUT_COLUMNS].to_csv(test_csv, index=False)

    train_records = [make_chat_record(r["Monomer_smiles"], r["Polymer_smiles"], r) for _, r in train_df.iterrows()]
    test_records = [make_chat_record(r["Monomer_smiles"], r["Polymer_smiles"], r) for _, r in test_df.iterrows()]
    save_jsonl(train_records, outdir / "train.jsonl")
    save_jsonl(test_records, outdir / "test.jsonl")

    print("Done.")
    print(f"All cleaned rows: {len(df)}")
    print(f"Train rows: {len(train_df)}")
    print(f"Test rows: {len(test_df)}")
    print(f"Unique Monomer_smiles: {df['Monomer_smiles'].nunique()}")
    print(f"Unique Polymer_smiles: {df['Polymer_smiles'].nunique()}")
    print(f"Unique Steps: {df['Steps'].nunique()}")
    print(f"Wrote: {outdir / 'train.jsonl'}")
    print(f"Wrote: {outdir / 'test.jsonl'}")


if __name__ == "__main__":
    main()
