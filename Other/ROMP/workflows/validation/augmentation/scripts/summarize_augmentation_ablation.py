#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

metrics = pd.concat(
    [pd.read_csv(RES / f"seed{s}" / "metrics.csv") for s in range(40,45)],
    ignore_index=True
)
preds = pd.concat(
    [pd.read_csv(RES / f"seed{s}" / "predictions.csv") for s in range(40,45)],
    ignore_index=True
)
params = pd.concat(
    [pd.read_csv(RES / f"seed{s}" / "best_params.csv") for s in range(40,45)],
    ignore_index=True
)
audits = pd.concat(
    [pd.read_csv(RES / f"seed{s}" / "split_audit.csv") for s in range(40,45)],
    ignore_index=True
)

metrics.to_csv(RES / "all_condition_metrics.csv", index=False)
preds.to_csv(RES / "all_condition_predictions.csv", index=False)
params.to_csv(RES / "all_best_params.csv", index=False)
audits.to_csv(RES / "all_split_audits.csv", index=False)

metric_cols = [
    "accuracy", "balanced_accuracy", "precision_pos", "recall_pos",
    "f1_pos", "macro_f1", "roc_auc", "pr_auc"
]

rows = []
for (model, condition), g in metrics.groupby(["model", "condition"]):
    row = {"model": model, "condition": condition}
    for c in metric_cols:
        row[c+"_mean"] = g[c].mean()
        row[c+"_sd"] = g[c].std(ddof=1)
    rows.append(row)
cond_summary = pd.DataFrame(rows)
cond_summary.to_csv(RES / "condition_summary_mean_sd.csv", index=False)

wide = metrics.pivot(index=["model","seed"], columns="condition", values=metric_cols)
paired_rows = []
for (model, seed), r in wide.iterrows():
    row = {"model": model, "seed": seed}
    for c in metric_cols:
        orig = r[(c, "original_only")]
        aug = r[(c, "with_augmentation")]
        row[c+"_original_only"] = orig
        row[c+"_with_augmentation"] = aug
        row["delta_"+c+"_aug_minus_original"] = aug - orig
    paired_rows.append(row)
paired = pd.DataFrame(paired_rows)
paired.to_csv(RES / "paired_augmentation_effect_by_seed.csv", index=False)

effect_rows = []
for model, g in paired.groupby("model"):
    row = {"model": model}
    for c in metric_cols:
        d = g["delta_"+c+"_aug_minus_original"]
        row["delta_"+c+"_mean"] = d.mean()
        row["delta_"+c+"_sd"] = d.std(ddof=1)
    effect_rows.append(row)
effect = pd.DataFrame(effect_rows).sort_values("delta_balanced_accuracy_mean", ascending=False)
effect.to_csv(RES / "augmentation_effect_summary.csv", index=False)

corr = preds.copy()
corr["key"] = corr["ID"].astype(str)
pair = corr.pivot(index=["model","seed","ID","true_label"], columns="condition", values="correct").reset_index()
pair["change"] = np.select(
    [
        (~pair["original_only"].astype(bool)) & pair["with_augmentation"].astype(bool),
        pair["original_only"].astype(bool) & (~pair["with_augmentation"].astype(bool)),
        pair["original_only"].astype(bool) & pair["with_augmentation"].astype(bool),
    ],
    ["corrected_by_augmentation", "broken_by_augmentation", "correct_both"],
    default="wrong_both"
)
change_counts = pair.groupby(["model","seed","change"]).size().unstack(fill_value=0).reset_index()
change_counts.to_csv(RES / "corrected_vs_broken_counts_by_seed.csv", index=False)

print("\n===== CONDITION SUMMARY =====")
print(cond_summary.sort_values(["model","condition"]).to_string(index=False))
print("\n===== AUGMENTATION EFFECT (AUG - ORIGINAL) =====")
print(effect.to_string(index=False))
print("\n===== SPLIT AUDIT =====")
print(audits.to_string(index=False))
