# ROMP code package

Code for ring-opening metathesis polymerization (ROMP) feasibility prediction, chemical interpretation, recipe generation and precedent retrieval.

## Contents

| Directory | Contents |
|---|---|
| `gpc_training/` | DFT-GPC training |
| `dft_calculations/` | ORCA input preparation and descriptor extraction helpers |
| `heuristic_explainer/` | Structure-based interpretation |
| `ring_aware_retriever/` | Ring-aware reaction-condition retrieval |
| `workflows/feasibility/` | GPC, GPT and LLaMA workflows |
| `workflows/recipe_generation/` | Recipe preparation, training and inference |
| `workflows/interpretation/` | SHAP analysis |
| `workflows/matched_benchmark/` | Random and scaffold-disjoint benchmarks |
| `workflows/validation/augmentation/` | Augmentation ablation |
| `example_data/` | 10 monomers (5 active, 5 inactive), 55 DFT descriptors, LLM formats and 5 recipes |

## Installation

Python 3.10 or compatible:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For Windows, activate with `.venv\Scripts\activate`. Optional dependencies are listed in `requirements-llm.txt` and `requirements-benchmark.txt`; these are not historical environment lockfiles. The five-split GPT evaluator and Multiwfn workflow require a POSIX environment.

## Examples

Run from the package root.

### DFT-GPC

```bash
python gpc_training/DFT_GPC_MODEL.py --input example_data/descriptors.csv --output_dir local_runs/gpc --label_col target_property --n_jobs 1
python workflows/feasibility/local_models/DFT_GPC/predict_romp_feasibility_dft_gpc_binary.py --model_dir local_runs/gpc --input example_data/descriptors.csv --output local_runs/gpc_predictions.csv
```

Prediction and external SHAP use the saved training medians for missing descriptors. Older models without these medians require complete inputs. Load only trusted model artifacts. The example predictions are in-sample.

### Heuristic explanation

```bash
python heuristic_explainer/romp_heuristic_explainer.py --smiles "C1=CCCCC1"
```

The heuristic output is qualitative.

### Ring-aware retrieval

```bash
python ring_aware_retriever/ring_aware_reaction_condition_retriever.py --input example_data/recipes.csv --query-smiles "O=C1OCC=CCO1" --topk 3 --mechanism ROMP --min-similarity 0.6 --require-ring-alkene --json-output local_runs/retrieval.json
```

The query is present in the five-record example library; this is not a prospective retrieval evaluation. `Quencher` and `text_summary` are aliases of `Quenching_agent` and `Steps`.

### GPT and recipe data preparation

```bash
python workflows/feasibility/gpt/historical/prepare_romp_feasibility_dataset.py --input example_data/monomers.csv --output_dir local_runs/gpt_data --train_frac 0.8
python workflows/recipe_generation/expanded_372_structured_v3/prepare_romp_recipe_dataset_structured_monomer_polymer.py --input example_data/recipes.csv --output_dir local_runs/recipe_data
```

The 80/20 split is for the ten-record example only. These commands do not call an API.

### DFT calculations

ORCA and Multiwfn must be installed separately. Generate neutral-monomer starting structures and optimization inputs (ETKDGv3/UFF, B3LYP/def2-SVP, TightSCF, maxiter 500):

```bash
python dft_calculations/prepare_orca.py --input example_data/monomers.csv --out local_runs/orca_opt
```

`--open-ring` requires zero-based indices of the reactive C=C bond in the parsed input SMILES; the helper uses terminal-methylene capping. These starting structures do not reconstruct the historical conformers.

After ORCA optimization, generate frequency inputs (B3LYP/def2-SVP, maxiter 500) in a separate directory. Run the frequency calculations, check convergence and imaginary modes, then extract enthalpy and Gibbs energy in hartree:

```bash
python dft_calculations/orca_thermochemistry.py freq --input local_runs/orca_opt --out local_runs/orca_freq
python dft_calculations/orca_thermochemistry.py extract --input local_runs/orca_freq --out local_runs/thermo.csv
```

The `delta` subcommand uses the NORBOR validation convention `(opened - closed - baseline) * 627.509` in kcal/mol. Supply matched thermochemistry tables and the `ROMP_ene_open` ethylene reference in the opened table. Check atom balance, reference and calculation settings.

Export ORCA wavefunctions to `.molden` files; use compatible Multiwfn settings (`isilent=1`):

```bash
python dft_calculations/MultiwfnML_ORCA.py --input-dir path/to/molden --out local_runs/multiwfn.csv
```

Use `--parse-only` for existing `.txt` logs. `local_alkene_descriptors.py` extracts bond lengths and selected charges from matching optimized Molfile and charge files; `--vbur` requires `morfeus-ml` and uses a 3 Å radius from the later conformer validation.

The Multiwfn output schema overlaps 45 of the 55 model features. Historical units, settings, angle extraction, buried-volume parameters and final feature-table assembly have not been fully recovered or validated. The DFT helpers are not a verified end-to-end generator of the original 55 descriptors.

### Offline test

```bash
python smoke_test.py
```

Tests example workflows and synthetic parser fixtures without external APIs, GPU training, ORCA or Multiwfn execution.

## Additional workflows

Use script arguments (`--help` where supported) and input schemas with user-provided data. GPT workflows require API access and may incur charges; the five-split evaluator requires a JSON manifest of train/test JSONL paths and performs preflight checks unless `--run` is supplied. LLaMA workflows require authorized base-model access, GPU software and compatible adapters. Historical and corrected LLM protocols are distinct. The polymer-only and monomer/polymer recipe branches use different input formats.

Benchmark and ablation scripts require full datasets and split assignments. The scaffold benchmark enforces the study-specific 630/71 split and 25/46 test-class counts. SHAP scripts require fitted models and user-supplied group assignments.

## Data and code availability

The ten monomers and five associated literature recipes illustrate the input formats. Inactive PSMILES are formal ring-opened representations, not isolated products. Example labels, recipes and descriptors are drawn from the study archive and have not been independently revalidated. Full datasets, train/test memberships, fitted study models, raw predictions, proprietary platform implementations, conformer-sensitivity and prompting analyses are not included. The examples cannot reproduce the reported model performance or establish identical historical dataset membership and checkpoint lineage. Aggregate results are in the manuscript and Supporting Information. Any journal-required Source Data are separate from this package. Data access and code reuse licensing are subject to author and journal approval; no reuse license is granted by this package.
