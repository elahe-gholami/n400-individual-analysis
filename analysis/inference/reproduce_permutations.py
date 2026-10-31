from pathlib import Path
import os

import sys,json,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/inference'
OUT.mkdir(parents=True,exist_ok=True)
os.chdir(OUT)
base=ROOT/'provenance/reference';sys.path.insert(0,str(base/'n400_stage5a/n400_unified_stage5a'))
import stage5a_io as io,stage5a_core as core
lock=io.verify_lock(base/'n400_stage5a/n400_unified_stage5a/model_lock_stage5a.json')
units=io.validate_inputs(Path(ROOT/'data/features/m2_feature_cache'),Path(ROOT/'data/features/m2_stage4c_benchmark_cache'),base/'trial_item_crosswalk_final_v1_2/trial_item_crosswalk.csv',(ROOT/'data/item_folds.csv'),lock,True)
old=pd.read_csv(base/'stage5a_unified_locked_real/stage5a_unit_model_results.csv')
names=['M0','M1','M01','M2-P100'];B=4999

def welch_from_moments(s1,ss1,n1,s0,ss0,n0):
 var1=np.maximum(0,(ss1-s1*s1/n1)/(n1-1));var0=np.maximum(0,(ss0-s0*s0/n0)/(n0-1));se=np.sqrt(var1/n1+var0/n0)
 return np.divide(s1/n1-s0/n0,se,out=np.zeros_like(s1),where=se>0)
def zscore(values,labels):
 n1=labels.sum(1);n0=labels.shape[1]-n1
 return welch_from_moments((values*labels).sum(1),(values**2*labels).sum(1),n1,(values*(1-labels)).sum(1),(values**2*(1-labels)).sum(1),n0)
def adaptive_z(labels,matrices,folds):
 held=np.empty_like(labels,dtype=float)
 for fold in np.unique(folds):
  d=matrices[int(fold)] if isinstance(matrices,dict) else matrices;tr=folds!=fold;te=~tr;lab=labels[:,tr];v=d[tr]
  n1=lab.sum(1)[:,None];n0=tr.sum()-n1;s1=lab@v;ss1=lab@(v*v);s0=v.sum(0)-s1;ss0=(v*v).sum(0)-ss1
  zs=welch_from_moments(s1,ss1,n1,s0,ss0,n0);best=zs.argmax(1)
  held[:,te]=d[te][:,best].T
 return zscore(held,labels)
def stats(labels,fixed,adaptive,matched,folds):
 z0=zscore(np.broadcast_to(fixed,labels.shape),labels);z1=adaptive_z(labels,adaptive,folds);zf=adaptive_z(labels,matched,folds)
 return np.column_stack([z0,z1,np.maximum(z0,z1),zf])
rows=[];start=time.time();refcheck=[]
for ui,u in enumerate(units):
 a=u['arrays'];folds=a['folds'];y=a['y'];feat=a['m2_features'];matched={}
 for f in np.unique(folds):
  w,desc=core._candidate_weights(feat[folds!=f],y[folds!=f],a['inv_covs'][int(f)],a['priors'],[1.])
  matched[int(f)]=np.column_stack([feat[:,ti,:]@w[j] for j,(ti,pi,lam) in enumerate(desc)])
 fixed=-a['fixed'];adaptive=-a['candidates'];obs=stats(y[None,:].astype(float),fixed,adaptive,matched,folds)[0]
 rng=np.random.default_rng(np.random.SeedSequence([20260801,ui]));counts=np.zeros(4,int);counts99=None
 for startp in range(0,B,250):
  labels=np.stack([core.permute_within_folds(y,folds,rng) for _ in range(min(250,B-startp))]).astype(float)
  zs=stats(labels,fixed,adaptive,matched,folds);counts+=(zs>=obs).sum(0)
  if startp==0:counts99=(zs[:99]>=obs).sum(0)
 if ui in [0,1]:
  ref=core.joint_permutation_test(a['fixed'],a['candidates'],feat,y,folds,a['m1_centers'],lock['component'],a['inv_covs'],a['priors'],{'M2-P100':[1.]},a['temporal_meta'],a['spatial_meta'],99,np.random.default_rng(np.random.SeedSequence([20260801,ui])))
  assert np.allclose([v['p'] for v in ref],(1+counts99)/100,rtol=0,atol=1e-12)
  refcheck.append({'subject':u['subject'],'task':u['task'],'original_engine_99_permutations_match':True})
 for j,name in enumerate(names):
  p=(1+counts[j])/5000;o=old[(old.subject==u['subject'])&(old.task==u['task'])&(old.model==name)].iloc[0]
  rows.append(dict(subject=u['subject'],task=u['task'],model=name,z=obs[j],z_error=obs[j]-o.z_observed,permutation_p=p,archived_p=o.permutation_p,p_error=p-o.permutation_p,exceedances=int(counts[j])))
 print(f'{ui+1}/42 complete, {time.time()-start:.1f}s',flush=True)
d=pd.DataFrame(rows);d['model']=d['model'].map(dict(zip(names,['Fixed window','Latency adaptive','Combined omnibus','Spatiotemporal matched filter'])));d.rename(columns={'model':'method'},inplace=True);d.to_csv('full_permutation_reproduction.csv',index=False)
s={'n_individual_tests':len(d),'permutations_per_test':B,'max_absolute_z_difference':float(d.z_error.abs().max()),'max_absolute_p_difference':float(d.p_error.abs().max()),'exact_p_matches':int((d.p_error.abs()<1e-12).sum()),'reference_checks':refcheck,'elapsed_seconds':time.time()-start,'note':'Equivalent vectorized evaluation of predefined-spatial-template procedure; same per-unit seeds and permutation label sequences as archived execution.'}
Path('full_permutation_reproduction_summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
