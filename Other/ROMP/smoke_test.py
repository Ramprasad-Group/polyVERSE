#!/usr/bin/env python3
import ast
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
from rdkit import Chem

ROOT=Path(__file__).resolve().parent
EX=ROOT/'example_data'; W=ROOT/'workflows'; DFT=ROOT/'dft_calculations'

def require(condition, message):
    if not condition: raise RuntimeError(message)

def run(name, script, *args):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=subprocess.run([sys.executable,str(script),*map(str,args)],cwd=ROOT,env=env,capture_output=True,text=True,timeout=180)
    if p.returncode: raise RuntimeError(f'{name}:\n{p.stdout}\n{p.stderr}')
    print('PASS',name,flush=True)

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def main():
    for p in ROOT.rglob('*.py'):
        if not any(part in {'.venv','venv','local_runs'} for part in p.relative_to(ROOT).parts): ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
    print('PASS Python syntax',flush=True)
    mon=pd.read_csv(EX/'monomers.csv');desc=pd.read_csv(EX/'descriptors.csv');recipes=pd.read_csv(EX/'recipes.csv')
    require(len(mon)==10 and mon.ID.nunique()==10 and mon.target_property.value_counts().to_dict()=={0:5,1:5},'Example monomer count/labels')
    require(len(desc)==10 and set(desc.ID)==set(mon.ID),'Descriptor IDs')
    features=json.loads((ROOT/'gpc_training/dft_feature_columns.json').read_text())
    require(len(features)==55 and desc[features].notna().all().all(),'Feature schema')
    require(len(recipes)==5,'Recipe count')
    print('PASS example counts and schema',flush=True)
    with tempfile.TemporaryDirectory(prefix='romp-smoke-') as td:
        t=Path(td);gpc=t/'gpc';pred=W/'feasibility/local_models/DFT_GPC/predict_romp_feasibility_dft_gpc_binary.py'
        run('GPC train',ROOT/'gpc_training/DFT_GPC_MODEL.py','--input',EX/'descriptors.csv','--output_dir',gpc,'--label_col','target_property','--n_jobs','1')
        run('GPC complete-input inference',pred,'--model_dir',gpc,'--input',EX/'descriptors.csv','--output',t/'pred.csv')
        original=pd.read_csv(t/'pred.csv'); require(len(original)==10,'Missing predictions')
        example=desc.iloc[[0]].copy(); example.loc[:, 'Delta_Gibbs']=np.nan
        probs=[]
        for name,rows in [('single',example),('batch_a',pd.concat([example,desc.iloc[[1]]])),('batch_b',pd.concat([example,desc.iloc[[-1]]]))]:
            src=t/(name+'.csv');out=t/(name+'_pred.csv');rows.to_csv(src,index=False)
            run('GPC missing-value '+name,pred,'--model_dir',gpc,'--input',src,'--output',out)
            res=pd.read_csv(out);probs.append(res.mean_prob_active_1.iloc[0]);require(bool(res.nan_descriptor_row_in_any_seed.iloc[0]),'Missing-row flag')
            if len(res)>1: require(not bool(res.nan_descriptor_row_in_any_seed.iloc[1]),'Complete-row flag')
        require(np.allclose(probs,probs[0],rtol=0,atol=1e-12),f'Batch-dependent probabilities: {probs}')
        print('PASS missing-value batch invariance',probs,flush=True)
        predictor=load('predictor',pred)
        try: predictor.build_dft_matrix(example,features)
        except ValueError: pass
        else: raise RuntimeError('Legacy model with missing descriptors should fail without training medians')
        predictor.build_dft_matrix(desc,features)
        print('PASS legacy complete-input compatibility and missing-median rejection',flush=True)
        run('Heuristic',ROOT/'heuristic_explainer/romp_heuristic_explainer.py','--smiles','C1=CCCCC1')
        run('Retrieval',ROOT/'ring_aware_retriever/ring_aware_reaction_condition_retriever.py','--input',EX/'recipes.csv','--query-smiles','O=C1OCC=CCO1','--topk','3','--mechanism','ROMP','--min-similarity','0.6','--require-ring-alkene','--json-output',t/'retrieval.json')
        run('GPT data preparation',W/'feasibility/gpt/historical/prepare_romp_feasibility_dataset.py','--input',EX/'monomers.csv','--output_dir',t/'gpt','--train_frac','0.8')
        require(sum(1 for _ in (t/'gpt/train.jsonl').open())==8 and sum(1 for _ in (t/'gpt/validation.jsonl').open())==2,'GPT split counts')
        run('Recipe preparation',W/'recipe_generation/expanded_372_structured_v3/prepare_romp_recipe_dataset_structured_monomer_polymer.py','--input',EX/'recipes.csv','--output_dir',t/'recipes')
        run('Historical recipe preparation',W/'recipe_generation/historical_293/prepare_romp_recipe_dataset.py','--input',EX/'recipes.csv','--output_dir',t/'recipes_old')
        run('ORCA optimization input preparation',DFT/'prepare_orca.py','--input',EX/'monomers.csv','--out',t/'opt')
        require(len(list((t/'opt').glob('*.inp')))==10,'DFT input count')
        opt=t/'fake_opt';opt.mkdir();(opt/'fixture.out').write_text('THE OPTIMIZATION HAS CONVERGED\nCARTESIAN COORDINATES (ANGSTROEM)\n-----\nC 0.0 0.0 0.0\nH 1.0 0.0 0.0\n\nORCA TERMINATED NORMALLY\n')
        run('Frequency input parser (synthetic)',DFT/'orca_thermochemistry.py','freq','--input',opt,'--out',t/'freq_inputs')
        freq=t/'fake_freq';freq.mkdir();(freq/'fixture.out').write_text('Total Enthalpy ... -10.100000 Eh\nFinal Gibbs free energy ... -10.200000 Eh\nORCA TERMINATED NORMALLY\n')
        run('Thermochemistry parser (synthetic)',DFT/'orca_thermochemistry.py','extract','--input',freq,'--out',t/'thermo.csv')
        require(float(pd.read_csv(t/'thermo.csv')['Enthalpy (Eh)'].iloc[0])==-10.1,'H parser')
        thermo=load('thermo',DFT/'orca_thermochemistry.py')
        require(np.allclose(thermo.delta((-15.01,-15.02),(-10.,-10.),(-5.,-5.)),(-6.27509,-12.55018)),'Delta arithmetic')
        print('PASS thermochemistry delta arithmetic (synthetic)',flush=True)
        molpath=t/'opt/EX06.mol';mol=Chem.MolFromMolFile(str(molpath),removeHs=False)
        bond=next(b for b in mol.GetBonds() if b.IsInRing() and b.GetBondType()==Chem.BondType.DOUBLE)
        chg=t/'fixture.chg';xyz=mol.GetConformer().GetPositions()
        chg.write_text(''.join(f'{a.GetSymbol()} {xyz[i,0]} {xyz[i,1]} {xyz[i,2]} {i*0.01}\n' for i,a in enumerate(mol.GetAtoms())))
        run('Local atom mapping and charge extraction (synthetic charges)',DFT/'local_alkene_descriptors.py','--mol',molpath,'--chg',chg,'--atom-i',bond.GetBeginAtomIdx(),'--atom-j',bond.GetEndAtomIdx(),'--out',t/'local.csv')
        p=load('prepare',DFT/'prepare_orca.py');opened=p.ring_opened('C1=CCCCC1',0,1)
        require(Chem.MolFromSmiles(opened).GetNumAtoms()==8,'Ring opening atom balance')
        print('PASS explicit ring-opening helper',flush=True)
    print('SMOKE_TEST_PASS (examples and synthetic parser fixtures only).')

if __name__=='__main__': main()
