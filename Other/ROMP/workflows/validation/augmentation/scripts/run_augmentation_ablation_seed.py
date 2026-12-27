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
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedGroupKFold, GridSearchCV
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

def make_gpc(seed):
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) *
        RBF(1.0, (1e-2, 1e2)) +
        WhiteKernel(1e-5, (1e-8, 1e-1))
    )
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("variance_filter", VarianceThreshold(0.0)),
        ("scaler", StandardScaler()),
        ("clf", GaussianProcessClassifier(
            kernel=kernel,
            optimizer="fmin_l_bfgs_b",
            n_restarts_optimizer=5,
            max_iter_predict=100,
            random_state=seed,
            multi_class="one_vs_rest",
            n_jobs=1,
        )),
    ])

def model_specs(seed):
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

    return [
        ("DFTactual_GPC", make_gpc(seed), None),
        ("SVM_RBF", svm, svm_grid),
        ("RandomForest", rf, rf_grid),
        ("XGBoost", xgb, xgb_grid),
    ]

def fit_one(name, estimator, grid, Xtr, ytr, groups, inner, Xte, yte):
    t0 = time.time()
    if grid is None:
        model = estimator.fit(Xtr, ytr)
        best_params = {}
        inner_score = np.nan
    else:
        search = GridSearchCV(
            estimator,
            grid,
            scoring="balanced_accuracy",
            cv=inner,
            n_jobs=1,
            refit=True,
            return_train_score=False,
        )
        search.fit(Xtr, ytr, groups=groups)
        model = search.best_estimator_
        best_params = search.best_params_
        inner_score = float(search.best_score_)

    pred = model.predict(Xte).astype(int)
    prob = model.predict_proba(Xte)[:, 1]
    kernel = ""
    if name == "DFTactual_GPC":
        kernel = str(model.named_steps["clf"].kernel_)

    return model, pred, prob, best_params, inner_score, time.time()-t0, kernel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, required=True, choices=range(40,45))
    args = ap.parse_args()

    root = Path(args.root).resolve()
    seed = args.seed
    out = root / "results" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)

    features = json.load(open(root / "data" / "dft_feature_columns.json"))
    df = pd.read_csv(root / "data" / "DFT_701_augmentation_roles.csv")

    original = df[df["ablation_role"] == "EXPERIMENTAL_ORIGINAL"].copy()
    augmented = df[df["ablation_role"] == "VIRTUAL_AUGMENTED"].copy()

    y_orig = original["target_property"].astype(int).to_numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=seed)
    train_idx, test_idx = next(sss.split(np.zeros((len(original),1)), y_orig))
    orig_train = original.iloc[train_idx].copy()
    orig_test = original.iloc[test_idx].copy()

    train_root_ids = set(orig_train["ID"].astype(str))
    test_root_ids = set(orig_test["ID"].astype(str))

    aug_train = augmented[augmented["group_root"].astype(str).isin(train_root_ids)].copy()
    aug_excluded_for_test_roots = augmented[augmented["group_root"].astype(str).isin(test_root_ids)].copy()

    conditions = {
        "original_only": orig_train.copy(),
        "with_augmentation": pd.concat([orig_train, aug_train], ignore_index=True),
    }

    audit = pd.DataFrame([{
        "seed": seed,
        "n_original_total": len(original),
        "n_original_train": len(orig_train),
        "n_original_test": len(orig_test),
        "train_active_original": int((orig_train["target_property"]==1).sum()),
        "train_inactive_original": int((orig_train["target_property"]==0).sum()),
        "test_active_original": int((orig_test["target_property"]==1).sum()),
        "test_inactive_original": int((orig_test["target_property"]==0).sum()),
        "n_augmented_added_to_train": len(aug_train),
        "n_augmented_excluded_because_root_in_test": len(aug_excluded_for_test_roots),
        "train_test_root_overlap": len(train_root_ids.intersection(test_root_ids)),
        "augmented_train_root_leakage_to_test": int(
            aug_train["group_root"].astype(str).isin(test_root_ids).sum()
        ),
    }])
    audit.to_csv(out / "split_audit.csv", index=False)

    Xte = orig_test[features]
    yte = orig_test["target_property"].astype(int).to_numpy()

    metrics_rows, pred_rows, param_rows = [], [], []

    for condition, tr in conditions.items():
        Xtr = tr[features]
        ytr = tr["target_property"].astype(int).to_numpy()
        groups = tr["group_root"].astype(str).to_numpy()

        inner = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=1000 + seed
        )

        for name, estimator, grid in model_specs(seed):
            model, pred, prob, best_params, inner_score, fit_sec, kernel = fit_one(
                name, estimator, grid, Xtr, ytr, groups, inner, Xte, yte
            )

            row = {
                "model": name,
                "condition": condition,
                "seed": seed,
                "n_train": len(tr),
                "n_train_groups": len(set(groups)),
                "n_test": len(orig_test),
                "fit_sec": fit_sec,
                "inner_cv_best_balanced_accuracy": inner_score,
                **metrics(yte, pred, prob),
            }
            if kernel:
                row["kernel_after_fit"] = kernel
            metrics_rows.append(row)

            param_rows.append({
                "model": name,
                "condition": condition,
                "seed": seed,
                "best_params_json": json.dumps(best_params, sort_keys=True),
                "inner_cv_best_balanced_accuracy": inner_score,
            })

            for i, (_, r) in enumerate(orig_test.reset_index(drop=True).iterrows()):
                pred_rows.append({
                    "model": name,
                    "condition": condition,
                    "seed": seed,
                    "ID": r["ID"],
                    "SMILES": r["SMILES"],
                    "true_label": int(yte[i]),
                    "pred_label": int(pred[i]),
                    "prob_active": float(prob[i]),
                    "correct": bool(pred[i] == yte[i]),
                })

            print(condition, name, row, flush=True)

            pd.DataFrame(metrics_rows).to_csv(out / "metrics.csv", index=False)
            pd.DataFrame(pred_rows).to_csv(out / "predictions.csv", index=False)
            pd.DataFrame(param_rows).to_csv(out / "best_params.csv", index=False)

if __name__ == "__main__":
    main()
