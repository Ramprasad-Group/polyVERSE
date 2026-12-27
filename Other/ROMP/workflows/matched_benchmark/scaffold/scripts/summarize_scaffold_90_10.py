#!/usr/bin/env python3
from pathlib import Path
import pandas as pd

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

metrics.to_csv(RES / "all_scaffold_90_10_metrics.csv", index=False)
preds.to_csv(RES / "all_scaffold_90_10_predictions.csv", index=False)
params.to_csv(RES / "all_scaffold_90_10_best_params.csv", index=False)

metric_cols = [
    "accuracy", "balanced_accuracy", "precision_pos", "recall_pos",
    "f1_pos", "macro_f1", "roc_auc", "pr_auc"
]

rows = []
for model, g in metrics.groupby("model"):
    row = {"model": model}
    for c in metric_cols:
        row[c+"_mean"] = g[c].mean()
        row[c+"_sd"] = g[c].std(ddof=1)
    rows.append(row)

summary = pd.DataFrame(rows).sort_values("balanced_accuracy_mean", ascending=False)
summary.to_csv(RES / "scaffold_90_10_summary_mean_sd.csv", index=False)

random_ref = ROOT / "data" / "random_90_10_reference.csv"
if random_ref.exists():
    rnd = pd.read_csv(random_ref)
    merged = summary.merge(rnd, on="model", how="left", suffixes=("_scaffold90", "_random90"))

    for metric in ["accuracy", "balanced_accuracy", "f1_pos", "macro_f1", "roc_auc", "pr_auc"]:
        sc = metric + "_mean_scaffold90"
        rr = metric + "_mean_random90"
        if sc in merged.columns and rr in merged.columns:
            merged["delta_"+metric+"_scaffold_minus_random"] = merged[sc] - merged[rr]

    merged.to_csv(RES / "scaffold_90_10_vs_random_90_10.csv", index=False)

print("\n===== CORRECTED SCAFFOLD-DISJOINT 90/10 SUMMARY =====")
print(summary.to_string(index=False))
if random_ref.exists():
    print("\n===== SCAFFOLD 90/10 VS RANDOM 90/10 =====")
    print(pd.read_csv(RES / "scaffold_90_10_vs_random_90_10.csv").to_string(index=False))
