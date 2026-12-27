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
    parser.add_argument("--job_id", required=True)
    parser.add_argument("--output_dir", default="recipe_ft_job")
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    client = OpenAI()
    job = client.fine_tuning.jobs.retrieve(args.job_id)

    print(f"Job ID: {job.id}")
    print(f"Status: {job.status}")
    print(f"Base model: {job.model}")
    print(f"Fine-tuned model: {job.fine_tuned_model}")

    with open(outdir / "fine_tuning_job_status.json", "w") as f:
        json.dump(to_jsonable(job), f, indent=2)

    if job.fine_tuned_model:
        path = outdir / "fine_tuned_model.txt"
        path.write_text(job.fine_tuned_model + "\n")
        print(f"Saved model ID to: {path}")


if __name__ == "__main__":
    main()
