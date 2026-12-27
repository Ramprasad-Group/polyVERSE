#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

from openai import OpenAI


def to_jsonable(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_jsonl", required=True)
    parser.add_argument("--model", default="gpt-4o-mini-2024-07-18")
    parser.add_argument("--suffix", default="romp_recipe")
    parser.add_argument("--n_epochs", type=int, default=5)
    parser.add_argument("--output_dir", default="recipe_ft_job")
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    client = OpenAI()

    with open(args.train_jsonl, "rb") as f:
        uploaded = client.files.create(file=f, purpose="fine-tune")

    job = client.fine_tuning.jobs.create(
        training_file=uploaded.id,
        model=args.model,
        suffix=args.suffix,
        hyperparameters={"n_epochs": args.n_epochs},
    )

    with open(outdir / "uploaded_file.json", "w") as f:
        json.dump(to_jsonable(uploaded), f, indent=2)

    with open(outdir / "fine_tuning_job.json", "w") as f:
        json.dump(to_jsonable(job), f, indent=2)

    with open(outdir / "job_id.txt", "w") as f:
        f.write(job.id + "\n")

    print("Submitted fine-tuning job.")
    print(f"Uploaded file ID: {uploaded.id}")
    print(f"Job ID: {job.id}")
    print(f"Check later with: python check_openai_finetune.py --job_id {job.id}")


if __name__ == "__main__":
    main()
