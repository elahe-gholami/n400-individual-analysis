"""Retrospective complete-item-pair sensitivity with matched-filter selection.

All temporal and spatial template selection is repeated for each pair sign flip.
Spatial covariance is frozen from the original label-blind training baseline.
Only complete item pairs enter the effects, training objective, and test statistic.
"""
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
B=4999
cfg=json.loads((base/'final_extensions_code_v1/config_final_extensions.json').read_text())
seed=cfg['global_seed']+404
lock=io.verify_lock(base/'n400_stage5a/n400_unified_stage5a/model_lock_stage5a.json')
units=io.validate_inputs(Path(ROOT/'data/features/m2_feature_cache'),Path(ROOT/'data/features/m2_stage4c_benchmark_cache'),base/'trial_item_crosswalk_final_v1_2/trial_item_crosswalk.csv',(ROOT/'data/item_folds.csv'),lock,True)
cw=pd.read_csv(base/'trial_item_crosswalk_final_v1_2/trial_item_crosswalk.csv')

def stat(sums,sumsq,n):
 var=np.maximum(0,(sumsq-sums*sums/n)/(n-1))
 se=np.sqrt(var/n)
 return np.divide(sums/n,se,out=np.zeros_like(sums,dtype=float),where=se>0)

def paired_data(unit):
 a=unit['arrays'];sub=cw[(cw.subject==unit['subject'])&(cw.task==unit['task'])&cw.eligible_primary_item_grouped_cv].sort_values('npz_trial_index_0based').reset_index(drop=True)
 sub['row']=np.arange(len(sub));sub=sub[sub[cfg['component']['paired_eligibility_column']]]
 i0=[];i1=[]
 for item,g in sub.groupby('item_group'):
  if len(g)==2 and set(g.npz_y)=={0,1}:
   i0.append(int(g[g.npz_y==0].row.iloc[0]));i1.append(int(g[g.npz_y==1].row.iloc[0]))
 i0=np.array(i0);i1=np.array(i1);f=a['folds'][i0]
 assert np.array_equal(f,a['folds'][i1])
 fixed=-(a['fixed'][i1]-a['fixed'][i0]);adaptive=-(a['candidates'][i1]-a['candidates'][i0])
 features=a['m2_features'].astype(float);filter_scores={}
 for fold in np.unique(f):
  # Exactly the original predefined spatial templates and normalization.
  weights,desc=core._candidate_weights(features[a['folds']!=fold],a['y'][a['folds']!=fold],a['inv_covs'][int(fold)],a['priors'],[1.])
  filter_scores[int(fold)]=np.column_stack([(features[i1,ti]-features[i0,ti])@weights[j] for j,(ti,pi,lam) in enumerate(desc)])
 return fixed,adaptive,filter_scores,f

def adaptive_stat(signs,scores,folds):
 n=signs.shape[1];total=np.zeros(len(signs));total2=np.zeros(len(signs))
 for fold in np.unique(folds):
  d=scores[int(fold)] if isinstance(scores,dict) else scores
  train=folds!=fold;test=~train;nt=int(train.sum())
  s=signs[:,train]@d[train]
  zs=stat(s,np.sum(d[train]**2,axis=0)[None,:],nt)
  best=zs.argmax(axis=1)
  chosen=d[test][:,best].T*signs[:,test]
  total+=chosen.sum(axis=1);total2+=(chosen**2).sum(axis=1)
 return stat(total,total2,n)

def all_stats(signs,fd,ad,fs,f):
 z0=stat(signs@fd,np.full(len(signs),np.sum(fd**2)),len(fd))
 z1=adaptive_stat(signs,ad,f);zf=adaptive_stat(signs,fs,f)
 return np.column_stack([z0,z1,np.maximum(z0,z1),zf])

def brute(signs,fd,ad,fs,f):
 def z(v):return v.mean()/(v.std(ddof=1)/np.sqrt(len(v)))
 out=[]
 for sign in signs:
  zs=[z(sign*fd)]
  for source in [ad,fs]:
   held=np.empty(len(fd))
   for fold in np.unique(f):
    d=source[int(fold)] if isinstance(source,dict) else source
    train=f!=fold;test=~train;trainv=d[train]*sign[train,None]
    scores=trainv.mean(0)/(trainv.std(axis=0,ddof=1)/np.sqrt(train.sum()))
    best=scores.argmax();held[test]=d[test,best]*sign[test]
   zs.append(z(held))
  out.append([zs[0],zs[1],max(zs[:2]),zs[2]])
 return np.array(out)

rows=[];start=time.time();names=['Fixed window','Latency adaptive','Combined omnibus','Spatiotemporal matched filter']
validation=[]
for ui,u in enumerate(units):
 fd,ad,fs,f=paired_data(u);rng=np.random.default_rng(np.random.SeedSequence([seed,ui]))
 obs=all_stats(np.ones((1,len(fd))),fd,ad,fs,f)[0]
 exceed=np.zeros(4,dtype=int)
 for offset in range(0,B,250):
  signs=rng.choice([-1.,1.],size=(min(250,B-offset),len(fd)))
  zs=all_stats(signs,fd,ad,fs,f)
  if ui in [0,1,41] and offset==0:
   reference=brute(signs[:20],fd,ad,fs,f)
   err=float(np.max(abs(reference-zs[:20])));assert np.allclose(reference,zs[:20],atol=1e-10,rtol=1e-10)
   validation.append({'subject':u['subject'],'task':u['task'],'max_stat_error':err})
  exceed+=(zs>=obs).sum(axis=0)
 for j,name in enumerate(names):
  p=(1+exceed[j])/(1+B)
  rows.append(dict(subject=u['subject'],task=u['task'],method=name,n_pairs=len(fd),z=obs[j],exceedances=int(exceed[j]),permutations=B,permutation_p=p,detected=p<=.05))
 pd.DataFrame(rows).to_csv('paired_filter_results.csv',index=False)
 print(f'{ui+1}/42 {u["subject"]} {u["task"]}: {len(fd)} pairs, p={(1+exceed)/(1+B)}, elapsed {time.time()-start:.1f}s',flush=True)
d=pd.DataFrame(rows);d['bh_q']=np.nan
for _,ix in d.groupby(['task','method']).groups.items():d.loc[ix,'bh_q']=io.bh_adjust(d.loc[ix,'permutation_p'])
d.to_csv('paired_filter_results.csv',index=False)
old=pd.read_csv(base/'final_extensions_v1/04_paired_item_permutation/paired_item_subject_results.csv');old['method']=old.model.map({'M0':names[0],'M1':names[1],'M01':names[2]})
m=d.merge(old,on=['subject','task','method'],suffixes=('_new','_archived'))
summary={'units':42,'permutations':B,'seed':seed,'reference_checks':validation,'archived_pair_z_max_difference':float(abs(m.z_new-m.z_archived).max()),'archived_pair_p_max_difference':float(abs(m.permutation_p_new-m.permutation_p_archived).max()),'archived_pairs_agree':bool((m.n_pairs==m.n_item_pairs).all()),'seconds':time.time()-start,'covariance':'Frozen original fold-specific label-blind training-baseline covariance; incomplete pairs may contribute to this nuisance estimate, not supervised selection or the paired statistic.'}
Path('paired_filter_audit_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
print(d.assign(corrected=d.bh_q<=.05).groupby(['task','method']).agg(detected=('detected','sum'),corrected=('corrected','sum')).to_string())
