#!/usr/bin/env python3
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.feature_selection import VarianceThreshold
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

def metrics(y, pred, prob):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_pos": float(precision_score(y, pred, zero_division=0)),
        "recall_pos": float(recall_score(y, pred, zero_division=0)),
        "f1_pos": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
        "tn": int(cm[0,0]), "fp": int(cm[0,1]),
        "fn": int(cm[1,0]), "tp": int(cm[1,1]),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, required=True, choices=range(40,45))
    args = ap.parse_args()

    root = Path(args.root).resolve()
    seed = args.seed
    split_dir = root / "data" / "scaffold_90_10_splits"
    out = root / "results" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)

    features = json.load(open(root / "data" / "dft_feature_columns.json"))
    tr = pd.read_csv(split_dir / f"split_seed{seed}_train.csv")
    te = pd.read_csv(split_dir / f"split_seed{seed}_test.csv")

    tr_scaf = set(tr["Murcko_scaffold"].astype(str))
    te_scaf = set(te["Murcko_scaffold"].astype(str))
    overlap = tr_scaf & te_scaf
    if overlap:
        raise RuntimeError(f"Outer scaffold leakage: {len(overlap)} overlapping scaffolds")
    if len(tr) != 630 or len(te) != 71:
        raise RuntimeError(f"Unexpected split sizes: train={len(tr)}, test={len(te)}")
    if int((te["target_property"]==1).sum()) != 25 or int((te["target_property"]==0).sum()) != 46:
        raise RuntimeError("Test class counts do not match manuscript 90/10 protocol.")

    Xtr, ytr = tr[features], tr["target_property"].astype(int).to_numpy()
    Xte, yte = te[features], te["target_property"].astype(int).to_numpy()

    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) *
        RBF(1.0, (1e-2, 1e2)) +
        WhiteKernel(1e-5, (1e-8, 1e-1))
    )
    gpc = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("variance_filter", VarianceThreshold(0.0)),
        ("scaler", StandardScaler()),
        ("clf", GaussianProcessClassifier(
            kernel=kernel,
            optimizer="fmin_l_bfgs_b",
            n_restarts_optimizer=5,
            max_iter_predict=100,
            warm_start=False,
            copy_X_train=True,
            random_state=seed,
            multi_class="one_vs_rest",
            n_jobs=1,
        )),
    ])

    svm = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("variance_filter", VarianceThreshold(0.0)),
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", probability=True, random_state=seed)),
    ])
    svm_grid = {
        "clf__C": [0.1, 1, 10, 100],
        "clf__gamma": ["scale", 0.001, 0.01, 0.1],
    }

    rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("variance_filter", VarianceThreshold(0.0)),
        ("clf", RandomForestClassifier(
            n_estimators=500, random_state=seed, n_jobs=1
        )),
    ])
    rf_grid = {
        "clf__max_depth": [None, 8, 16],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", 0.5],
    }

    xgb = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("variance_filter", VarianceThreshold(0.0)),
        ("clf", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
            verbosity=0,
        )),
    ])
    xgb_grid = {
        "clf__n_estimators": [200, 500],
        "clf__max_depth": [3, 5],
        "clf__learning_rate": [0.03, 0.1],
        "clf__subsample": [0.8, 1.0],
    }

    specs = [
        ("DFTactual_GPC", gpc, None),
        ("SVM_RBF", svm, svm_grid),
        ("RandomForest", rf, rf_grid),
        ("XGBoost", xgb, xgb_grid),
    ]

    metric_rows, pred_rows, param_rows = [], [], []

    for name, estimator, grid in specs:
        t0 = time.time()
        if grid is None:
            model = estimator.fit(Xtr, ytr)
            best_params = {}
            inner_score = np.nan
        else:
            search = GridSearchCV(
                estimator, grid,
                scoring="balanced_accuracy",
                cv=inner,
                n_jobs=1,
                refit=True,
                return_train_score=False,
            )
            search.fit(Xtr, ytr)
            model = search.best_estimator_
            best_params = search.best_params_
            inner_score = float(search.best_score_)

        pred = model.predict(Xte).astype(int)
        prob = model.predict_proba(Xte)[:, 1]

        row = {
            "model": name,
            "seed": seed,
            "n_train": len(tr),
            "n_test": len(te),
            "n_train_scaffolds": len(tr_scaf),
            "n_test_scaffolds": len(te_scaf),
            "scaffold_overlap": len(overlap),
            "fit_sec": time.time()-t0,
            "inner_cv_best_balanced_accuracy": inner_score,
            **metrics(yte, pred, prob),
        }
        if name == "DFTactual_GPC":
            row["kernel_after_fit"] = str(model.named_steps["clf"].kernel_)

        metric_rows.append(row)
        param_rows.append({
            "model": name,
            "seed": seed,
            "best_params_json": json.dumps(best_params, sort_keys=True),
            "inner_cv_best_balanced_accuracy": inner_score,
        })

        for i, r in te.reset_index(drop=True).iterrows():
            pred_rows.append({
                "model": name,
                "seed": seed,
                "ID": r["ID"],
                "SMILES": r["SMILES"],
                "Murcko_scaffold": r["Murcko_scaffold"],
                "true_label": int(yte[i]),
                "pred_label": int(pred[i]),
                "prob_active": float(prob[i]),
                "correct": bool(pred[i] == yte[i]),
            })

        print(name, row, flush=True)
        pd.DataFrame(metric_rows).to_csv(out / "metrics.csv", index=False)
        pd.DataFrame(pred_rows).to_csv(out / "predictions.csv", index=False)
        pd.DataFrame(param_rows).to_csv(out / "best_params.csv", index=False)

if __name__ == "__main__":
    main()
