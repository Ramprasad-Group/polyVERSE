#!/usr/bin/env python3

import argparse
import re
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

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


def write_table(df: pd.DataFrame, path: str):
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        df.to_csv(p, index=False)
    elif suffix in [".xlsx", ".xls"]:
        df.to_excel(p, index=False)
    else:
        raise ValueError("Output must end with .csv, .xlsx, or .xls")


def load_model_id(model_id=None, model_id_file=None):
    if model_id:
        return model_id.strip()
    if model_id_file:
        return Path(model_id_file).read_text().strip()
    raise ValueError("Provide either --model_id or --model_id_file")


def clean_smiles(x) -> str:
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return None
    return s


def parse_label(text: str):
    if text is None:
        return None, "empty"
    s = str(text).strip()
    if s in {"0", "1"}:
        return s, "exact"

    m = re.match(r"^\s*([01])\b", s)
    if m:
        return m.group(1), "leading_digit"

    sl = s.lower()
    if "inactive" in sl or "not feasible" in sl or "not active" in sl:
        return "0", "verbal_inactive"
    if "active" in sl or "feasible" in sl:
        return "1", "verbal_active"

    return None, "unparsed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input CSV/XLSX/XLS")
    parser.add_argument("--output", default="romp_feasibility_predictions.xlsx")
    parser.add_argument("--model_id", default=None)
    parser.add_argument("--model_id_file", default=None)
    parser.add_argument("--id_col", default="id")
    parser.add_argument("--smiles_col", default="smiles")
    parser.add_argument("--smiles_kind", default="monomer")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=2.0, help="Seconds between retries")
    args = parser.parse_args()

    fine_tuned_model = load_model_id(args.model_id, args.model_id_file)
    client = OpenAI()

    df = read_table(args.input)
    missing = [c for c in [args.id_col, args.smiles_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing column(s): {missing}. Available columns: {list(df.columns)}")

    results = []
    rows = df[[args.id_col, args.smiles_col]].copy()
    rows.columns = ["id", "smiles"]
    rows["smiles"] = rows["smiles"].apply(clean_smiles)
    rows = rows.dropna(subset=["smiles"]).reset_index(drop=True)

    for i, row in rows.iterrows():
        sample_id = row["id"]
        smiles = row["smiles"]
        print(f"Predicting {i + 1}/{len(rows)}: {sample_id}")

        last_error = None
        raw = None
        for attempt in range(1, args.max_retries + 1):
            try:
                completion = client.chat.completions.create(
                    model=fine_tuned_model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Predict ROMP feasibility for this {args.smiles_kind} SMILES: {smiles}",
                        },
                    ],
                    temperature=args.temperature,
                )
                raw = completion.choices[0].message.content
                last_error = None
                break
            except Exception as exc:
                last_error = repr(exc)
                if attempt < args.max_retries:
                    time.sleep(args.sleep)

        if last_error:
            label, status = None, "api_error"
            raw = last_error
        else:
            label, status = parse_label(raw)

        results.append({
            "id": sample_id,
            "smiles": smiles,
            "predicted_label": label,
            "raw_prediction": raw,
            "parse_status": status,
        })

    out = pd.DataFrame(results)
    write_table(out, args.output)
    print(f"Saved predictions to: {args.output}")
    print("Prediction label counts:")
    print(out["predicted_label"].value_counts(dropna=False).to_string())
    print("Parse status counts:")
    print(out["parse_status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
