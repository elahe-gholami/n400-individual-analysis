"""Reproduce manuscript tables and figures from archived derived observations.

This script does not preprocess EEG or repeat individual permutation tests.
Simulation intervals resample participants, retaining their repeated simulations.
They describe uncertainty across the sampled participant backgrounds; they are
not validation in a new sample or simultaneous confidence bands.
"""
from pathlib import Path
import argparse
from itertools import combinations
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PUBLIC_ROOT = Path(__file__).resolve().parents[1]
ROOT = PUBLIC_ROOT
OUTPUT_ROOT = PUBLIC_ROOT
METHODS = ['Fixed window', 'Latency adaptive', 'Combined omnibus',
           'Spatiotemporal matched filter']
TASKS = ['Active judgment', 'Ignore speech']
COLORS = ['#205780', '#BC651F']
BOOTSTRAPS = 10000
SEED = 20261024

def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid probabilities')
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return out

def boot_mean_interval(x, rng):
    x = np.asarray(x, dtype=float)
    samples = rng.choice(x, size=(BOOTSTRAPS, len(x)), replace=True).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975])

def paired_decisions(first, second):
    first, second = np.asarray(first, bool), np.asarray(second, bool)
    first_only = int(np.sum(first & ~second))
    second_only = int(np.sum(~first & second))
    discordant = first_only + second_only
    p = binomtest(first_only, discordant, .5).pvalue if discordant else 1.
    return first_only, second_only, p

def save_table(frame, name):
    frame.to_csv(OUTPUT_ROOT / 'results' / name, index=False, float_format='%.9g')

def finish_figure(fig, name):
    fig.savefig(OUTPUT_ROOT / 'figures' / (name + '.png'), dpi=220, bbox_inches='tight')
    fig.savefig(OUTPUT_ROOT / 'figures' / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)

def main():
    global ROOT, OUTPUT_ROOT
    parser = argparse.ArgumentParser(description='Summarize archived derivatives into aggregate tables and figures.')
    parser.add_argument('--input-dir', required=True, type=Path, help='External validation-bundle root containing data/ and docs/source_provenance.json.')
    parser.add_argument('--output-dir', required=True, type=Path, help='Private output directory; some intermediate inputs/outputs are participant-level.')
    args = parser.parse_args()
    ROOT = args.input_dir.resolve()
    OUTPUT_ROOT = args.output_dir.resolve()
    required = [ROOT/'data/empirical_detection.csv', ROOT/'data/simulation_repetitions.csv.gz', ROOT/'data/measurement_precision.csv', ROOT/'data/paired_item_results.csv', ROOT/'data/window_sensitivity.csv', ROOT/'data/roi_average_waveforms.npz', ROOT/'docs/source_provenance.json']
    missing = [str(x) for x in required if not x.is_file()]
    if missing:
        raise FileNotFoundError('Missing required external validation inputs:\n' + '\n'.join(missing))
    for folder in ['results', 'figures']:
        (OUTPUT_ROOT / folder).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'pdf.fonttype':42})
    provenance = json.loads((ROOT/'docs/source_provenance.json').read_text())
    for row in provenance:
        p = ROOT / row['release_path']
        if hashlib.sha256(p.read_bytes()).hexdigest() != row['release_sha256']:
            raise ValueError(f'Input integrity mismatch: {row["release_path"]}')
    empirical = pd.read_csv(ROOT/'data/empirical_detection.csv')
    assert len(empirical)==168 and not empirical.duplicated(['subject','task','method']).any()
    assert np.array_equal(empirical.detected_alpha_0_05, empirical.permutation_p <= .05)
    assert (empirical.n_permutations == 4999).all()
    detection=[]
    for (task,method), g in empirical.groupby(['task','method']):
        q=bh_adjust(g.permutation_p.to_numpy())
        assert np.allclose(q,g.bh_q_within_model_task.to_numpy())
        count=int((g.permutation_p <= .05).sum()); n=len(g)
        ci=binomtest(count,n).proportion_ci(method='exact')
        detection.append(dict(task=task,method=method,n=n,detected=count,
            proportion=count/n,ci_low=ci.low,ci_high=ci.high,
            detected_after_bh=int((q<=.05).sum())))
    detection=pd.DataFrame(detection)
    save_table(detection,'individual_detection.csv')

    paired=[]
    for method in METHODS:
        p=empirical[empirical.method==method].pivot(index='subject',columns='task',values='detected_alpha_0_05').dropna().astype(bool)
        a,b=p[TASKS[0]].to_numpy(),p[TASKS[1]].to_numpy()
        x,y,pv=paired_decisions(a,b)
        delta=b.astype(float)-a.astype(float); ci=boot_mean_interval(delta,rng)
        paired.append(dict(method=method,n=len(p),active_detected=int(a.sum()),ignore_detected=int(b.sum()),
                           active_only=x,ignore_only=y,ignore_minus_active=delta.mean(),
                           ci_low=ci[0],ci_high=ci[1],exact_mcnemar_p=pv))
    paired=pd.DataFrame(paired);paired['bh_q']=bh_adjust(paired.exact_mcnemar_p)
    save_table(paired,'paired_task_comparison.csv')

    comparisons=[]
    for task in TASKS:
        p=empirical[empirical.task==task].pivot(index='subject',columns='method',values='detected_alpha_0_05').astype(bool)
        task_rows=[]
        for a,b in combinations(METHODS,2):
            x,y,pv=paired_decisions(p[a],p[b]); delta=p[b].astype(float)-p[a].astype(float)
            ci=boot_mean_interval(delta,rng)
            task_rows.append(dict(task=task,first_method=a,second_method=b,
                second_minus_first=delta.mean(),ci_low=ci[0],ci_high=ci[1],
                first_only=x,second_only=y,exact_mcnemar_p=pv))
        q=bh_adjust([row['exact_mcnemar_p'] for row in task_rows])
        for row,value in zip(task_rows,q):row['bh_q']=value
        comparisons.extend(task_rows)
    save_table(pd.DataFrame(comparisons),'paired_method_comparison.csv')

    sim=pd.read_csv(ROOT/'data/simulation_repetitions.csv.gz')
    assert len(sim)==94080 and not sim.duplicated(['scenario_id','outer_repetition','subject','task','method']).any()
    assert (sim.inner_permutations==99).all()
    assert np.array_equal(sim.detected_alpha_0_05,sim.permutation_p<=.05)
    counts=sim.groupby(['scenario_id','subject','task','method']).size()
    assert (counts==20).all()
    power=[]
    # All variants retained for transparency, including those not selected.
    for (scenario,task,method),g in sim.groupby(['scenario_id','task','method']):
        rates=g.groupby('subject').detected_alpha_0_05.mean()
        ci=boot_mean_interval(rates.to_numpy(),rng)
        power.append(dict(scenario=scenario,task=task,method=method,n_participants=len(rates),
                          repetitions_per_participant=20,amplitude_peak_uv=g.amplitude_peak_uv.iloc[0],
                          detection_probability=rates.mean(),ci_low=ci[0],ci_high=ci[1]))
    power=pd.DataFrame(power);save_table(power,'simulation_participant_bootstrap.csv')
    save_table(power[power.scenario=='null_a0p00'],'null_calibration.csv')

    precision=pd.read_csv(ROOT/'data/measurement_precision.csv')
    summary=precision.groupby(['task','method']).agg(n=('subject','size'),
        median_signed_effect_uv=('observed_effect_uv','median'),
        median_bootstrap_sme_uv=('bootstrap_sme_effect_uv','median'),
        median_negative_sign_proportion=('bootstrap_negative_effect_probability','median')).reset_index()
    save_table(summary,'measurement_precision.csv')
    sensitivity=pd.read_csv(ROOT/'data/paired_item_results.csv')
    paired_items=[]
    for (task,method),g in sensitivity.groupby(['task','method']):
        q=bh_adjust(g.permutation_p)
        assert np.allclose(q,g.q_bh_within_model_task)
        paired_items.append(dict(task=task,method=method,n=len(g),detected=int((g.permutation_p<=.05).sum()),
                                 detected_after_bh=int((q<=.05).sum()),median_pairs=g.n_item_pairs.median()))
    save_table(pd.DataFrame(paired_items),'paired_item_sensitivity.csv')
    windows=pd.read_csv(ROOT/'data/window_sensitivity.csv')
    window_summary=[]
    for (task,variant),g in windows.groupby(['task','variant']):
        q=bh_adjust(g.permutation_p)
        assert np.allclose(q,g.q_bh_within_variant_task)
        window_summary.append(dict(task=task,window_definition=variant,n=len(g),
            detected=int((g.permutation_p<=.05).sum()),detected_after_bh=int((q<=.05).sum()),
            median_signed_effect_uv=g.effect_uv.median()))
    save_table(pd.DataFrame(window_summary),'window_sensitivity.csv')

    fig,ax=plt.subplots(figsize=(8,4.5))
    for j,task in enumerate(TASKS):
        g=detection[detection.task==task].set_index('method').loc[METHODS]
        x=np.arange(4)+(j-.5)*.25
        ax.errorbar(x,g.proportion,yerr=[g.proportion-g.ci_low,g.ci_high-g.proportion],
                    fmt='o',capsize=4,color=COLORS[j],label=task)
        for xx,(_,row) in zip(x,g.iterrows()):
            ax.annotate(f'{int(row.detected)}/{int(row.n)}',(xx,row.proportion),
                        xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
    ax.set_xticks(range(4),['Fixed\nwindow','Latency\nadaptive','Combined\nomnibus','Spatiotemporal\nmatched filter'])
    ax.set_ylim(-.03,1.04);ax.set_ylabel('Proportion with individual detection');ax.legend(frameon=False)
    fig.tight_layout();finish_figure(fig,'individual_detection')

    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    colors=['#205780','#579A72','#98609F','#B65343']
    for ax,task in zip(axes,TASKS):
        for method,color in zip(METHODS,colors):
            g=power[(power.task==task)&(power.method==method)&power.scenario.str.startswith('matched_')].sort_values('amplitude_peak_uv')
            ax.plot(g.amplitude_peak_uv,g.detection_probability,'o-',color=color,label=method,markersize=4)
            ax.fill_between(g.amplitude_peak_uv,g.ci_low,g.ci_high,color=color,alpha=.10)
        ax.set_title(task);ax.set_xlabel('Injected peak amplitude (µV)');ax.set_ylim(0,1.03)
    axes[0].set_ylabel('Detection probability')
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.15,1,1));finish_figure(fig,'matched_injection_power')

    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,method in zip(axes,['Fixed window','Latency adaptive']):
        for j,task in enumerate(TASKS):
            g=precision[(precision.method==method)&(precision.task==task)]
            ax.scatter(g.observed_effect_uv,g.bootstrap_sme_effect_uv,color=COLORS[j],alpha=.8,label=task,s=26)
        ax.axvline(0,color='.65',lw=.8);ax.set_title(method);ax.set_xlabel('Incongruent − congruent (µV)')
    axes[0].set_ylabel('Bootstrap standardized measurement error (µV)')
    axes[1].legend(frameon=False,fontsize=8);fig.tight_layout();finish_figure(fig,'measurement_precision')

    with np.load(ROOT/'data/roi_average_waveforms.npz',allow_pickle=False) as z:
        subjects=z['subjects'];tasks=z['tasks'];times=z['times_ms']
        common=sorted(set(subjects[tasks==TASKS[0]]) & set(subjects[tasks==TASKS[1]]))
        assert len(common)==20
        sampled=rng.integers(0,len(common),size=(BOOTSTRAPS,len(common)))
        # Convert bootstrap index draws to participant multiplicities. This is
        # algebraically equivalent to indexing the waveform array for every draw
        # but avoids materializing a large bootstrap × participant × time tensor.
        counts=np.zeros((BOOTSTRAPS,len(common)),dtype=np.int16)
        rr=np.repeat(np.arange(BOOTSTRAPS),len(common))
        np.add.at(counts,(rr,sampled.ravel()),1)
        fig,ax=plt.subplots(figsize=(8,4.5))
        for j,task in enumerate(TASKS):
            ix=[int(np.flatnonzero((subjects==s)&(tasks==task))[0]) for s in common]
            waves=z['incongruent'][ix].astype(float)-z['congruent'][ix].astype(float)
            means=(counts @ waves)/len(common)
            low,high=np.quantile(means,[.025,.975],axis=0)
            ax.plot(times,waves.mean(axis=0),label=task,color=COLORS[j])
            ax.fill_between(times,low,high,color=COLORS[j],alpha=.16)
        ax.axvspan(300,500,color='.92',zorder=0);ax.axhline(0,color='.6',lw=.7);ax.axvline(0,color='.6',lw=.7)
        ax.invert_yaxis();ax.set(xlabel='Time from final-word onset (ms)',ylabel='Incongruent − congruent (µV)',xlim=(-200,800))
        ax.legend(frameon=False);fig.tight_layout();finish_figure(fig,'paired_difference_waveforms')

    report={'status':'passed','input_hashes_verified':len(provenance),
        'empirical_rows':len(empirical),'simulation_rows':len(sim),
        'simulation_repetitions_per_participant':20,'paired_participants':20,
        'bootstrap_repetitions':BOOTSTRAPS,'bootstrap_seed':SEED,
        'scope':'Summary stage: archived derivatives summarized here; feature-level inference is recorded separately in results/run_status.json.',
        'interval_note':'Participant bootstrap intervals are unadjusted and conditional on archived simulation repetition estimates.'}
    (OUTPUT_ROOT/'results/verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))



if __name__ == '__main__':
    main()
