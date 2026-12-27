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
    parser.add_argument("--validation_jsonl", default=None, help="Optional validation JSONL")
    parser.add_argument("--model", default="gpt-4o-mini-2024-07-18")
    parser.add_argument("--suffix", default="romp_recipe")
    parser.add_argument("--n_epochs", type=int, default=5)
    parser.add_argument("--output_dir", default="recipe_ft_job")
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    client = OpenAI()

    with open(args.train_jsonl, "rb") as f:
        train_file = client.files.create(file=f, purpose="fine-tune")

    create_kwargs = {
        "training_file": train_file.id,
        "model": args.model,
        "suffix": args.suffix,
        "hyperparameters": {"n_epochs": args.n_epochs},
    }

    validation_file = None
    if args.validation_jsonl:
        valid_path = Path(args.validation_jsonl)
        if valid_path.exists() and valid_path.stat().st_size > 0:
            with open(valid_path, "rb") as f:
                validation_file = client.files.create(file=f, purpose="fine-tune")
            create_kwargs["validation_file"] = validation_file.id

    job = client.fine_tuning.jobs.create(**create_kwargs)

    with open(outdir / "uploaded_train_file.json", "w") as f:
        json.dump(to_jsonable(train_file), f, indent=2)
    if validation_file is not None:
        with open(outdir / "uploaded_validation_file.json", "w") as f:
            json.dump(to_jsonable(validation_file), f, indent=2)
    with open(outdir / "fine_tuning_job.json", "w") as f:
        json.dump(to_jsonable(job), f, indent=2)
    with open(outdir / "job_id.txt", "w") as f:
        f.write(job.id + "\n")

    print("Submitted fine-tuning job.")
    print(f"Training file ID: {train_file.id}")
    if validation_file is not None:
        print(f"Validation file ID: {validation_file.id}")
    print(f"Job ID: {job.id}")
    print(f"Check later with: python check_openai_finetune_modified.py --job_id {job.id} --output_dir {outdir}")


if __name__ == "__main__":
    main()
