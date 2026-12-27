from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import shap

from scipy.stats import spearmanr

import argparse
parser = argparse.ArgumentParser(description="Run family-resolved SHAP on user-provided data and model.")
parser.add_argument("--model", required=True, type=Path, help="Trusted local joblib package")
parser.add_argument("--data", required=True, type=Path)
parser.add_argument("--families", required=True, type=Path, help="JSON mapping family keys to label, descriptor, and ids")
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
MODEL_FILE, DATA_FILE, OUTDIR = args.model, args.data, args.out
OUTDIR.mkdir(parents=True, exist_ok=True)

BACKGROUND_SIZE = 30
BACKGROUND_SEED = 40

NSAMPLES = 1000

FAMILIES = json.loads(args.families.read_text(encoding="utf-8"))

def detect_id_col(df):
    for c in [
        "ID", "id", "num_ID", "Monomer_ID",
        "monomer_ID", "monomer_id"
    ]:
        if c in df.columns:
            return c
    raise RuntimeError(
        "Cannot identify ID column. Columns:\n"
        + "\n".join(map(str, df.columns))
    )



pkg = joblib.load(MODEL_FILE)

if not isinstance(pkg, dict):
    raise RuntimeError(
        f"Unexpected model package type: {type(pkg)}"
    )

if "model" not in pkg:
    raise RuntimeError(
        f"'model' missing. Package keys = {list(pkg.keys())}"
    )

model = pkg["model"]

if "feature_columns" not in pkg:
    raise RuntimeError(
        "'feature_columns' missing from production package."
    )

feature_cols = list(pkg["feature_columns"])

print("=" * 90)
print("PRODUCTION MODEL")
print("=" * 90)
print("Model file:", MODEL_FILE)
print("Model type:", type(model))
print("Number of features:", len(feature_cols))
print("Pipeline/model:", model)

if len(feature_cols) != 55:
    print(
        "WARNING: expected 55 production features, got",
        len(feature_cols)
    )



df = pd.read_csv(DATA_FILE)
id_col = detect_id_col(df)

df[id_col] = df[id_col].astype(str)

missing_features = [
    c for c in feature_cols if c not in df.columns
]

if missing_features:
    raise RuntimeError(
        "Missing production features:\n"
        + "\n".join(missing_features)
    )

X_all = df[feature_cols].apply(
    pd.to_numeric,
    errors="coerce"
)

if X_all.isna().any().any():
    bad = X_all.columns[X_all.isna().any()].tolist()
    raise RuntimeError(
        "NaN found in production feature matrix. "
        f"Affected columns: {bad}"
    )

print("\nProduction dataset:", DATA_FILE)
print("Rows:", len(df))
print("ID column:", id_col)



audit_rows = []

for key, info in FAMILIES.items():

    requested = info["ids"]

    found = df[df[id_col].isin(requested)][id_col].tolist()

    missing = sorted(
        set(requested) - set(found)
    )

    duplicates = (
        df[df[id_col].isin(requested)]
        [id_col]
        .value_counts()
    )
    duplicates = duplicates[duplicates > 1]

    print("\n" + "=" * 90)
    print(info["label"])
    print("=" * 90)
    print("Requested N:", len(requested))
    print("Found N:", len(found))
    print("Missing:", missing)
    print(
        "Duplicate IDs:",
        duplicates.to_dict()
        if len(duplicates)
        else {}
    )

    for x in requested:
        audit_rows.append({
            "family": info["label"],
            "ID": x,
            "found_in_production_table":
                int(x in set(found)),
        })

audit = pd.DataFrame(audit_rows)

audit.to_csv(
    OUTDIR / "production_family_ID_audit.csv",
    index=False
)

if audit["found_in_production_table"].min() != 1:
    raise RuntimeError(
        "At least one requested family member is "
        "missing. See production_family_ID_audit.csv"
    )



try:
    background = shap.kmeans(
        X_all.to_numpy(dtype=float),
        min(BACKGROUND_SIZE, len(X_all))
    )
    background_for_save = np.asarray(
        background.data,
        dtype=float
    )
except Exception as exc:
    print("WARNING: shap.kmeans failed:", exc)
    rng = np.random.default_rng(BACKGROUND_SEED)
    bg_idx = rng.choice(
        len(X_all),
        size=min(BACKGROUND_SIZE, len(X_all)),
        replace=False
    )
    background = X_all.iloc[bg_idx].to_numpy(dtype=float)
    background_for_save = background

pd.DataFrame(
    background_for_save,
    columns=feature_cols
).to_csv(
    OUTDIR / "production_SHAP_background_30.csv",
    index=False
)

np.random.seed(BACKGROUND_SEED)

print("\nSHAP background N =", len(background_for_save))



def predict_active(x):
    x = np.asarray(x, dtype=float)
    return model.predict_proba(x)[:, 1]


explainer = shap.KernelExplainer(
    predict_active,
    background
)



all_point_rows = []
all_shap_wide = []
summary_rows = []

for key, info in FAMILIES.items():

    label = info["label"]
    desc = info["descriptor"]
    ids = info["ids"]

    fam = (
        df[df[id_col].isin(ids)]
        .copy()
        .set_index(id_col)
        .loc[ids]
        .reset_index()
    )

    Xfam_df = fam[feature_cols].apply(
        pd.to_numeric,
        errors="raise"
    )

    Xfam = Xfam_df.to_numpy(dtype=float)

    print("\n" + "=" * 90)
    print("Calculating SHAP:", label)
    print("N =", len(fam))
    print("Highlighted descriptor =", desc)
    print("=" * 90)

    sv = explainer.shap_values(
        Xfam,
        nsamples=NSAMPLES,
        l1_reg="num_features(55)",
        silent=True
    )

    if isinstance(sv, list):
        if len(sv) != 1:
            raise RuntimeError(
                f"Unexpected SHAP list length: {len(sv)}"
            )
        sv = sv[0]

    sv = np.asarray(sv)

    if sv.ndim == 3 and sv.shape[-1] == 1:
        sv = sv[:, :, 0]

    if sv.shape != Xfam.shape:
        raise RuntimeError(
            f"Unexpected SHAP shape {sv.shape}; "
            f"expected {Xfam.shape}"
        )

    pred_prob = predict_active(Xfam)

    desc_i = feature_cols.index(desc)

    descriptor_values = Xfam[:, desc_i]
    highlighted_shap = sv[:, desc_i]

    rho, p = spearmanr(
        descriptor_values,
        highlighted_shap
    )

    for i in range(len(fam)):
        all_point_rows.append({
            "family": label,
            "ID": fam.iloc[i][id_col],
            "descriptor": desc,
            "descriptor_value":
                descriptor_values[i],
            "active_probability":
                pred_prob[i],
            "active_class_SHAP":
                highlighted_shap[i],
        })

    for i in range(len(fam)):
        row = {
            "family": label,
            "ID": fam.iloc[i][id_col],
            "active_probability":
                pred_prob[i],
        }

        for j, f in enumerate(feature_cols):
            row[f"value__{f}"] = Xfam[i, j]
            row[f"SHAP__{f}"] = sv[i, j]

        all_shap_wide.append(row)

    summary_rows.append({
        "family": label,
        "highlighted_descriptor": desc,
        "N": len(fam),
        "Spearman_rho": rho,
        "p": p,
        "Mean_active_SHAP":
            float(np.mean(highlighted_shap)),
        "Median_active_SHAP":
            float(np.median(highlighted_shap)),
        "SHAP_min":
            float(np.min(highlighted_shap)),
        "SHAP_max":
            float(np.max(highlighted_shap)),
        "descriptor_min":
            float(np.min(descriptor_values)),
        "descriptor_median":
            float(np.median(descriptor_values)),
        "descriptor_max":
            float(np.max(descriptor_values)),
        "Mean_active_probability":
            float(np.mean(pred_prob)),
    })



points = pd.DataFrame(all_point_rows)
wide = pd.DataFrame(all_shap_wide)
summary = pd.DataFrame(summary_rows)

points.to_csv(
    OUTDIR /
    "production_family_highlighted_descriptor_SHAP_points.csv",
    index=False
)

wide.to_csv(
    OUTDIR /
    "production_family_all55_SHAP_values.csv",
    index=False
)

summary.to_csv(
    OUTDIR /
    "production_family_SHAP_statistics.csv",
    index=False
)

with open(
    OUTDIR / "production_SHAP_run_metadata.json",
    "w"
) as f:
    json.dump({
        "model_file": str(MODEL_FILE),
        "data_file": str(DATA_FILE),
        "background_size": BACKGROUND_SIZE,
        "background_seed": BACKGROUND_SEED,
        "nsamples": NSAMPLES,
        "n_features": len(feature_cols),
        "families": {
            k: {
                "label": v["label"],
                "descriptor": v["descriptor"],
                "ids": v["ids"]
            }
            for k, v in FAMILIES.items()
        }
    }, f, indent=2)


print("\n\n" + "=" * 90)
print("FINAL PRODUCTION-MODEL FAMILY SHAP SUMMARY")
print("=" * 90)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nSaved to:")
print(OUTDIR)
