#!/usr/bin/env python3

import argparse
import pandas as pd
from openai import OpenAI

SYSTEM_PROMPT = (
    "You are a synthesis chemist expert in determining the synthesis procedure "
    "of a ring-opening metathesis polymer. The procedure differs in terms of "
    "catalysts, solvents, and atmosphere."
)


def load_model_id(model_id=None, model_id_file=None):
    if model_id:
        return model_id.strip()
    if model_id_file:
        with open(model_id_file, "r") as f:
            return f.read().strip()
    raise ValueError("Provide either --model_id or --model_id_file")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", default="romp_recipe_predictions.csv")
    parser.add_argument("--model_id", default=None)
    parser.add_argument("--model_id_file", default=None)
    parser.add_argument("--id_col", default="id")
    parser.add_argument("--smiles_col", default="polymer_smiles")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    fine_tuned_model = load_model_id(args.model_id, args.model_id_file)
    client = OpenAI()

    df = pd.read_csv(args.input_csv)
    missing = [c for c in [args.id_col, args.smiles_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing column(s): {missing}. Available columns: {list(df.columns)}")

    results = []
    for i, row in df.iterrows():
        sample_id = row[args.id_col]
        polymer_smiles = row[args.smiles_col]
        print(f"Predicting {i + 1}/{len(df)}: {sample_id}")

        completion = client.chat.completions.create(
            model=fine_tuned_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"What is the synthesis procedure of the polymer with SMILES {polymer_smiles}?",
                },
            ],
            temperature=args.temperature,
        )
        pred = completion.choices[0].message.content
        results.append(
            {
                args.id_col: sample_id,
                args.smiles_col: polymer_smiles,
                "predicted_recipe": pred,
            }
        )

    out = pd.DataFrame(results)
    out.to_csv(args.output_csv, index=False)
    print(f"Saved predictions to: {args.output_csv}")


if __name__ == "__main__":
    main()
