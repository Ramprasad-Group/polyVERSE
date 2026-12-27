#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True); args=ap.parse_args()
root=Path(args.root).resolve(); out=root/'results'; out.mkdir(exist_ok=True)
metrics=[]; preds=[]; pars=[]
for seed in range(40,45):
    sd=out/f'seed{seed}'
    metrics.append(pd.read_csv(sd/'metrics.csv'))
    preds.append(pd.read_csv(sd/'predictions.csv'))
    pars.append(pd.read_csv(sd/'best_params.csv'))
M=pd.concat(metrics,ignore_index=True); P=pd.concat(preds,ignore_index=True); B=pd.concat(pars,ignore_index=True)
M.to_csv(out/'all_split_metrics.csv',index=False); P.to_csv(out/'all_predictions.csv',index=False); B.to_csv(out/'all_best_params.csv',index=False)
cols=['accuracy','balanced_accuracy','precision_pos','recall_pos','f1_pos','macro_f1','roc_auc','pr_auc']
rows=[]
for model,g in M.groupby('model'):
    r={'model':model}
    for c in cols:
        r[f'{c}_mean']=g[c].mean(); r[f'{c}_sd']=g[c].std(ddof=1)
    rows.append(r)
S=pd.DataFrame(rows).sort_values('balanced_accuracy_mean',ascending=False); S.to_csv(out/'model_summary_mean_sd.csv',index=False)

features=json.load(open(root/'data/dft_feature_columns.json'))
split=root/'data/dft_gpc_90_10_splits_0620'
df=pd.concat([pd.read_csv(split/'split_seed40_train.csv'),pd.read_csv(split/'split_seed40_test.csv')],ignore_index=True)
X=df[features].astype(float).to_numpy(); y=df.target_property.astype(int).to_numpy(); Xs=StandardScaler().fit_transform(X)
pca=PCA().fit(Xs); Z=pca.transform(Xs)
coords=df[['ID','SMILES','target_property']].copy(); coords['PC1']=Z[:,0]; coords['PC2']=Z[:,1]; coords.to_csv(out/'PCA_coordinates.csv',index=False)
load=pd.DataFrame({'feature':features,'PC1_loading':pca.components_[0],'PC2_loading':pca.components_[1]}); load.to_csv(out/'PCA_loadings.csv',index=False)
summary={
  'n':int(len(df)), 'inactive':int((y==0).sum()), 'active':int((y==1).sum()),
  'PC1_explained_variance_ratio':float(pca.explained_variance_ratio_[0]),
  'PC2_explained_variance_ratio':float(pca.explained_variance_ratio_[1]),
  'PC1_PC2_cumulative':float(pca.explained_variance_ratio_[:2].sum()),
  'first_5_PC_cumulative':float(pca.explained_variance_ratio_[:5].sum()),
  'first_10_PC_cumulative':float(pca.explained_variance_ratio_[:10].sum()),
  'silhouette_full_standardized_space':float(silhouette_score(Xs,y)),
  'silhouette_PC1_PC2':float(silhouette_score(Z[:,:2],y)),
}
json.dump(summary,open(out/'PCA_summary.json','w'),indent=2)

import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(6.4,5.2))
for label,name,marker in [(0,f'Inactive (n={(y==0).sum()})','o'),(1,f'Active (n={(y==1).sum()})','^')]:
    d=coords[coords.target_property==label]
    ax.scatter(d.PC1,d.PC2,s=22,alpha=.58,label=name,marker=marker,linewidths=0)
ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}% variance)")
ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}% variance)")
ax.legend(frameon=False); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); fig.tight_layout()
fig.savefig(out/'PCA_full_descriptor_space.png',dpi=400,bbox_inches='tight'); fig.savefig(out/'PCA_full_descriptor_space.pdf',bbox_inches='tight'); plt.close(fig)
print(S.to_string(index=False))
print('\nPCA:',summary)
