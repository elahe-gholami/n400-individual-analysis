"""Render publication and supplementary figures using one unified visual system.

The numerical analyses and plot types are unchanged.  This module applies a
single color-blind-friendly palette, common line/marker weights, consistent
uncertainty opacity, equal-sized paired panels, and spacing chosen to prevent
text/number overlap. Some figures require participant-level inputs from the
external validation bundle; those inputs are never written to the public repo.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

PUBLIC_ROOT = Path(__file__).resolve().parents[1]
ROOT = PUBLIC_ROOT
FIG = PUBLIC_ROOT / 'figures'
FIG.mkdir(exist_ok=True)

TASKS = ['Active judgment', 'Ignore speech']
METHODS = ['Fixed window', 'Latency adaptive', 'Combined omnibus',
           'Spatiotemporal matched filter']
DISPLAY_TASK = {'Active judgment':'Active semantic judgment', 'Ignore speech':'Ignored speech'}
DISPLAY_METHOD = {
    'Fixed window':'Fixed-window amplitude test',
    'Latency adaptive':'Latency-adaptive amplitude test',
    'Combined omnibus':'Combined permutation test',
    'Spatiotemporal matched filter':'Spatiotemporal matched filter',
}

# Unified publication palette (Paul-Tol-style, color-vision-friendly).
BLUE = '#4477AA'
CYAN = '#66CCEE'
PURPLE = '#AA3377'
ORANGE = '#EE7733'
TEXT = '#2F2F2F'
NEUTRAL = '#666666'
LIGHT_NEUTRAL = '#D9D9D9'
GRID = '#E8E8E8'
TASK_COLORS = {'Active judgment': BLUE, 'Ignore speech': ORANGE}
METHOD_COLORS = {
    'Fixed window': BLUE,
    'Latency adaptive': CYAN,
    'Combined omnibus': PURPLE,
    'Spatiotemporal matched filter': ORANGE,
}
CI_ALPHA = 0.14
LINEWIDTH = 1.9
MARKER_SIZE = 5.5
BOOTSTRAPS = 10000
SEED = 20261024

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    'n400_probability', ['#F7FBFF', '#D7EAF3', '#9CCEE2', BLUE, '#7A5AA0', PURPLE], N=256
)

plt.rcParams.update({
    'font.family':'DejaVu Sans',
    'font.size':10.5,
    'axes.titlesize':12,
    'axes.labelsize':11,
    'axes.titleweight':'semibold',
    'axes.labelcolor':TEXT,
    'axes.edgecolor':TEXT,
    'axes.linewidth':0.9,
    'xtick.color':TEXT,
    'ytick.color':TEXT,
    'text.color':TEXT,
    'legend.fontsize':9,
    'axes.spines.top':False,
    'axes.spines.right':False,
    'pdf.fonttype':42,
    'ps.fonttype':42,
    'savefig.facecolor':'white',
    'figure.facecolor':'white',
})


def _style_axis(ax, grid_axis=None):
    ax.tick_params(direction='out', length=4, width=.8, pad=4)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=.65, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG/(name+'.png'), dpi=300, bbox_inches='tight', pad_inches=.05)
    fig.savefig(FIG/(name+'.pdf'), bbox_inches='tight', pad_inches=.05)
    plt.close(fig)


def figure1_waveforms():
    """Figure 1: preserve the original direct two-task comparison in one axis."""
    rng=np.random.default_rng(SEED)
    with np.load(ROOT/'data/roi_average_waveforms.npz', allow_pickle=False) as z:
        subjects=z['subjects']; tasks=z['tasks']; times=z['times_ms']
        common=sorted(set(subjects[tasks==TASKS[0]]) & set(subjects[tasks==TASKS[1]]))
        sampled=rng.integers(0,len(common),size=(BOOTSTRAPS,len(common)))
        fig,ax=plt.subplots(figsize=(9.0,4.8))
        for task in TASKS:
            ix=[int(np.flatnonzero((subjects==s)&(tasks==task))[0]) for s in common]
            waves=z['incongruent'][ix].astype(float)-z['congruent'][ix].astype(float)
            means=np.concatenate([waves[batch].mean(axis=1) for batch in np.array_split(sampled,100)])
            low,high=np.quantile(means,[.025,.975],axis=0)
            c=TASK_COLORS[task]
            ax.fill_between(times,low,high,color=c,alpha=CI_ALPHA,lw=0,zorder=1)
            ax.plot(times,waves.mean(axis=0),label=DISPLAY_TASK[task],color=c,lw=LINEWIDTH,zorder=3)
        ax.axvspan(300,500,color=LIGHT_NEUTRAL,alpha=.55,zorder=0)
        ax.axhline(0,color=NEUTRAL,lw=.75,zorder=2)
        ax.axvline(0,color=NEUTRAL,lw=.75,zorder=2)
        ax.invert_yaxis()
        ax.set(xlabel='Time from final-word onset (ms)',
               ylabel='Incongruent − congruent (µV)', xlim=(-200,800))
        ax.legend(frameon=False,loc='upper left',ncol=1,handlelength=2.8)
        _style_axis(ax)
        fig.tight_layout()
        save(fig,'paired_difference_waveforms')


def figure2_detection():
    d=pd.read_csv(ROOT/'results/individual_detection.csv')
    labels=[DISPLAY_METHOD[m] for m in METHODS]
    y=np.arange(4)[::-1]; off=.15
    fig,ax=plt.subplots(figsize=(9.3,4.8))
    for j,task in enumerate(TASKS):
        g=d[d.task==task].set_index('method').loc[METHODS]
        yy=y+(off if j==0 else -off)
        x=g.proportion.to_numpy(float)
        lo=g.ci_low.to_numpy(float); hi=g.ci_high.to_numpy(float)
        err=np.vstack([x-lo,hi-x])
        c=TASK_COLORS[task]
        ax.errorbar(x,yy,xerr=err,fmt='o',capsize=4,lw=1.5,ms=6.2,
                    color=c,ecolor=c,label=DISPLAY_TASK[task],zorder=3)
        for xx,h,yyy,(_,r) in zip(x,hi,yy,g.iterrows()):
            tx=min(h+.025,.965)
            ha='left' if tx<.94 else 'right'
            ax.text(tx,yyy,f'{int(r.detected)}/{int(r.n)}',color=c,fontsize=9,
                    ha=ha,va='center',clip_on=False)
    ax.set_yticks(y,labels)
    ax.set_xlim(0,1.0)
    ax.set_ylim(-.55,3.55)
    ax.set_xlabel('Proportion of recordings with individual detection')
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,handletextpad=.6,columnspacing=2.0)
    _style_axis(ax,'x')
    fig.subplots_adjust(left=.31,right=.97,bottom=.16,top=.88)
    save(fig,'individual_detection')


def figure3_injection():
    power=pd.read_csv(ROOT/'results/simulation_participant_bootstrap.csv')
    styles={
        'Fixed window':dict(marker='o',ls='-'),
        'Latency adaptive':dict(marker='s',ls='--'),
        'Combined omnibus':dict(marker='^',ls='-.'),
        'Spatiotemporal matched filter':dict(marker='D',ls='-'),
    }
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.7),sharex=True,sharey=True,
                          gridspec_kw={'width_ratios':[1,1]})
    for ax,task in zip(axes,TASKS):
        for method in METHODS:
            g=power[(power.task==task)&(power.method==method)&power.scenario.str.startswith('matched_')].sort_values('amplitude_peak_uv')
            c=METHOD_COLORS[method]; st=styles[method]
            ax.fill_between(g.amplitude_peak_uv,g.ci_low,g.ci_high,color=c,alpha=CI_ALPHA,lw=0,zorder=1)
            ax.plot(g.amplitude_peak_uv,g.detection_probability,color=c,lw=LINEWIDTH,
                    markersize=MARKER_SIZE,marker=st['marker'],ls=st['ls'],
                    label=DISPLAY_METHOD[method],zorder=3)
        ax.axvline(.5,color=NEUTRAL,ls='--',lw=.85,zorder=2)
        ax.text(.5,1.006,'0.5 µV',transform=ax.get_xaxis_transform(),ha='center',va='bottom',
                fontsize=8.5,color=NEUTRAL,clip_on=False)
        ax.set_title(DISPLAY_TASK[task])
        ax.set_xlabel('Injected peak amplitude (µV)')
        ax.set_xlim(.2,2.03); ax.set_ylim(0,1.035)
        _style_axis(ax,'y')
    axes[0].set_ylabel('Detection probability')
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,
               frameon=False,columnspacing=2.4,handlelength=2.6)
    fig.subplots_adjust(left=.09,right=.985,bottom=.24,top=.90,wspace=.12)
    save(fig,'matched_injection_power')


def figure4_precision():
    precision=pd.read_csv(ROOT/'data/measurement_precision.csv')
    markers={'Active judgment':'o','Ignore speech':'s'}
    methods=['Fixed window','Latency adaptive']
    subsets=[precision[precision.method==m] for m in methods]
    xmin=min(g.observed_effect_uv.min() for g in subsets); xmax=max(g.observed_effect_uv.max() for g in subsets)
    ymin=min(g.bootstrap_sme_effect_uv.min() for g in subsets); ymax=max(g.bootstrap_sme_effect_uv.max() for g in subsets)
    xpad=.07*(xmax-xmin); ypad=.08*(ymax-ymin)
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.55),sharex=True,sharey=True,
                          gridspec_kw={'width_ratios':[1,1]})
    for ax,method in zip(axes,methods):
        for task in TASKS:
            g=precision[(precision.method==method)&(precision.task==task)]
            ax.scatter(g.observed_effect_uv,g.bootstrap_sme_effect_uv,
                       color=TASK_COLORS[task],marker=markers[task],alpha=.82,
                       label=DISPLAY_TASK[task],s=34,edgecolors='white',linewidths=.45,zorder=3)
        ax.axvline(0,color=NEUTRAL,lw=.8,zorder=2)
        ax.set_title(DISPLAY_METHOD[method].replace(' amplitude test',''))
        ax.set_xlabel('Incongruent − congruent (µV)')
        ax.set_xlim(xmin-xpad,xmax+xpad); ax.set_ylim(max(0,ymin-ypad),ymax+ypad)
        _style_axis(ax)
    axes[0].set_ylabel('Bootstrap standardized measurement error (µV)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,
               frameon=False,columnspacing=2.5)
    fig.subplots_adjust(left=.10,right=.985,bottom=.20,top=.90,wspace=.12)
    save(fig,'measurement_precision')


def figure5_transfer():
    d=pd.read_csv(ROOT/'results/individual_detection.csv')
    p=pd.read_csv(ROOT/'results/simulation_participant_bootstrap.csv')
    sim=p[(p.scenario=='matched_a0p50') & (p.method.isin(METHODS))]
    labels=[DISPLAY_METHOD[m] for m in METHODS]
    y=np.arange(4)[::-1]
    empirical_color=BLUE; simulation_color=ORANGE
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.75),sharex=True,sharey=True,
                          gridspec_kw={'width_ratios':[1,1]})
    for ax,task in zip(axes,TASKS):
        e=d[d.task==task].set_index('method').loc[METHODS]
        s=sim[sim.task==task].set_index('method').loc[METHODS]
        for yy,m in zip(y,METHODS):
            xe=float(e.loc[m,'proportion']); xs=float(s.loc[m,'detection_probability'])
            ax.plot([xe,xs],[yy,yy],color='#BDBDBD',lw=1.8,zorder=1)
            ax.scatter(xe,yy,color=empirical_color,s=48,zorder=3)
            ax.scatter(xs,yy,color=simulation_color,marker='D',s=54,zorder=3)
        ax.set_title(DISPLAY_TASK[task])
        ax.set_xlim(0,1.0); ax.set_ylim(-.55,3.55)
        ax.set_xlabel('Detection proportion / probability')
        _style_axis(ax,'x')
    axes[0].set_yticks(y,labels)
    handles=[
        Line2D([0],[0],marker='o',color='none',markerfacecolor=empirical_color,
               markeredgecolor=empirical_color,markersize=7,label='Empirical detection'),
        Line2D([0],[0],marker='D',color='none',markerfacecolor=simulation_color,
               markeredgecolor=simulation_color,markersize=7,label='Matched injection (0.5 µV)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,
               frameon=False,columnspacing=2.8)
    fig.subplots_adjust(left=.30,right=.985,bottom=.20,top=.90,wspace=.12)
    save(fig,'simulation_empirical_transfer')


def supplementary_heatmap():
    p=pd.read_csv(ROOT/'results/simulation_participant_bootstrap.csv')
    scenario_order=['null_a0p00','matched_a0p25','matched_a0p50','matched_a0p75','matched_a1p00','matched_a2p00',
                    'jitter40_a0p50','jitter40_a1p00','jitter40_a2p00','jitter80_a1p00','jitter80_a2p00',
                    'lateral_a0p50','lateral_a1p00','lateral_a2p00','diffuse_a1p00','diffuse_a2p00']
    scenario_labels=['Null, 0.00','Matched, 0.25','Matched, 0.50','Matched, 0.75','Matched, 1.00','Matched, 2.00',
                     'Jitter 40 ms, 0.50','Jitter 40 ms, 1.00','Jitter 40 ms, 2.00','Jitter 80 ms, 1.00','Jitter 80 ms, 2.00',
                     'Lateral CP2, 0.50','Lateral CP2, 1.00','Lateral CP2, 2.00','Diffuse, 1.00','Diffuse, 2.00']
    methods=['Fixed window','Latency adaptive','Combined omnibus','Spatiotemporal matched filter',
             'Mixed spatial template 75 percent','Mixed spatial template 50 percent','Adaptive spatial template']
    method_labels=['Fixed-window','Latency-adaptive','Combined','Matched filter','Mixed spatial 75%','Mixed spatial 50%','Adaptive spatial']
    fig,axes=plt.subplots(1,2,figsize=(12.2,7.6),sharey=True,
                          gridspec_kw={'width_ratios':[1,1]})
    im=None
    for ax,task in zip(axes,TASKS):
        pivot=(p[p.task==task].pivot(index='scenario',columns='method',values='detection_probability')
               .reindex(index=scenario_order,columns=methods))
        vals=pivot.to_numpy(float)
        im=ax.imshow(vals,aspect='auto',vmin=0,vmax=1,cmap=HEATMAP_CMAP,interpolation='nearest')
        for rr in range(vals.shape[0]):
            for cc in range(vals.shape[1]):
                v=vals[rr,cc]
                rgba=HEATMAP_CMAP(v); lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                ax.text(cc,rr,f'{v:.2f}',ha='center',va='center',fontsize=6.7,
                        color='black' if lum>.58 else 'white')
        ax.set_title(DISPLAY_TASK[task])
        ax.set_xticks(np.arange(len(methods)),method_labels,rotation=38,ha='right',fontsize=8)
        ax.set_xlabel('Analysis procedure')
        ax.tick_params(axis='y',labelsize=8)
    axes[0].set_yticks(np.arange(len(scenario_order)),scenario_labels,fontsize=8)
    axes[0].set_ylabel('Injection scenario and peak amplitude (µV)')
    cbar=fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.027,pad=.025)
    cbar.set_label('Detection probability')
    fig.subplots_adjust(left=.18,right=.90,bottom=.22,top=.91,wspace=.10)
    save(fig,'supplementary_simulation_heatmap')


def supplementary_pair_counts():
    d=pd.read_csv(ROOT/'data/paired_item_results.csv')
    g=d[['subject','task','n_item_pairs']].drop_duplicates()
    fig,ax=plt.subplots(figsize=(9.2,4.2))
    marker={'Active judgment':'o','Ignore speech':'s'}
    for task in TASKS:
        vals=np.sort(g[g.task==task].n_item_pairs.to_numpy())
        x=np.arange(1,len(vals)+1)
        ax.scatter(x,vals,s=34,marker=marker[task],color=TASK_COLORS[task],
                   edgecolors='white',linewidths=.4,label=DISPLAY_TASK[task],zorder=3)
    median=float(g.n_item_pairs.median())
    ax.axhline(median,color=NEUTRAL,ls='--',lw=.9,label=f'Median = {median:.0f}')
    ax.set_xlabel('Recording rank within task'); ax.set_ylabel('Complete congruent–incongruent item pairs')
    ax.legend(frameon=False,ncol=3,fontsize=8.5,loc='upper center',bbox_to_anchor=(.5,1.13))
    _style_axis(ax,'y')
    fig.subplots_adjust(left=.11,right=.985,bottom=.16,top=.83)
    save(fig,'supplementary_pair_counts')


def supplementary_alpha_thresholds():
    d=pd.read_csv(ROOT/'results/alpha_threshold_sensitivity.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.35),sharex=True,sharey=True,
                          gridspec_kw={'width_ratios':[1,1]})
    for ax,task in zip(axes,TASKS):
        g=d[d.task==task].sort_values('alpha')
        ax.plot(g.alpha,g.combined_detected,marker='o',lw=LINEWIDTH,ms=MARKER_SIZE,
                color=METHOD_COLORS['Combined omnibus'],label='Combined permutation test')
        ax.plot(g.alpha,g.filter_detected,marker='D',lw=LINEWIDTH,ms=MARKER_SIZE,
                color=METHOD_COLORS['Spatiotemporal matched filter'],label='Spatiotemporal matched filter')
        ax.axvline(.05,color=NEUTRAL,ls='--',lw=.85)
        ax.set_title(DISPLAY_TASK[task]); ax.set_xlabel('Individual p-value threshold')
        ax.set_xlim(.005,.105); ax.set_xticks([.01,.025,.05,.075,.10])
        _style_axis(ax,'y')
    axes[0].set_ylabel('Number of recordings meeting threshold')
    axes[0].set_ylim(-.5,21.5)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,frameon=False)
    fig.subplots_adjust(left=.09,right=.985,bottom=.21,top=.90,wspace=.12)
    save(fig,'supplementary_alpha_threshold_sensitivity')


def _temporal_bank_for_plot(times):
    mask=(times>=250)&(times<=600); t=times[mask]
    centered=[]; raw=[]; meta=[]
    for center in [320.,360.,400.,440.,480.]:
        for sigma in [45.,70.,100.]:
            g=-np.exp(-.5*((t-center)/sigma)**2)
            raw.append(g/max(np.linalg.norm(g),1e-12))
            gc=g-g.mean(); centered.append(gc/max(np.linalg.norm(gc),1e-12))
            meta.append((center,sigma))
    return mask,np.asarray(centered),np.asarray(raw),meta


def supplementary_template_match():
    with np.load(ROOT/'data/roi_average_waveforms.npz',allow_pickle=False) as z:
        times=z['times_ms'].astype(float); tasks=z['tasks'].astype(str)
        waves=z['incongruent'].astype(float)-z['congruent'].astype(float)
    mask,centered,raw,meta=_temporal_bank_for_plot(times); t=times[mask]
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.35),sharex=True,sharey=True,
                          gridspec_kw={'width_ratios':[1,1]})
    for ax,task in zip(axes,TASKS):
        w=waves[tasks==task][:,mask].mean(axis=0)
        wn=w/max(np.linalg.norm(w),1e-12)
        cc=centered@w/max(np.linalg.norm(w),1e-12); rr=raw@w/max(np.linalg.norm(w),1e-12)
        ci=int(np.argmax(cc)); ri=int(np.argmax(rr))
        cplot=centered[ci]/max(np.max(np.abs(centered[ci])),1e-12)
        rplot=raw[ri]/max(np.max(np.abs(raw[ri])),1e-12)
        wplot=wn/max(np.max(np.abs(wn)),1e-12)
        ax.plot(t,wplot,lw=2.0,color=TEXT,label='Observed regional difference')
        ax.plot(t,cplot,lw=1.8,ls='--',color=ORANGE,label='Mean-centered template')
        ax.plot(t,rplot,lw=1.6,ls=':',color=NEUTRAL,label='Uncentered Gaussian')
        ax.axhline(0,color=NEUTRAL,lw=.7)
        ax.set_title(DISPLAY_TASK[task]); ax.set_xlabel('Time (ms)'); ax.set_xlim(250,600)
        ax.text(.98,.96,f'Centered cosine = {cc[ci]:.2f}\nUncentered cosine = {rr[ri]:.2f}',
                transform=ax.transAxes,ha='right',va='top',fontsize=8.2,color=TEXT,
                bbox=dict(boxstyle='round,pad=.25',facecolor='white',edgecolor='none',alpha=.88))
        _style_axis(ax,'x')
    axes[0].set_ylabel('Shape-normalized amplitude')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,
               frameon=False,columnspacing=2.0)
    fig.subplots_adjust(left=.09,right=.985,bottom=.21,top=.90,wspace=.12)
    save(fig,'supplementary_template_match')


def main():
    figure1_waveforms(); figure2_detection(); figure3_injection(); figure4_precision()
    figure5_transfer(); supplementary_heatmap(); supplementary_pair_counts()
    supplementary_alpha_thresholds(); supplementary_template_match()
    print('Rendered 5 manuscript figures and 4 supplementary figures with the unified visual theme.')


def _external_input_guard():
    parser=argparse.ArgumentParser(add_help=True)
    parser.add_argument('--input-dir', type=str, default=None,
                        help='Path to the external validation bundle containing participant-level data/.')
    args,_=parser.parse_known_args()
    if args.input_dir is None:
        raise SystemExit('This script requires participant-level inputs from the external validation bundle. Re-run with --input-dir PATH, or use rebuild_public_outputs.py for outputs supported by the public release alone.')
    src=Path(args.input_dir).resolve()
    if not (src/'data').is_dir():
        raise SystemExit(f'Invalid --input-dir: expected a data/ directory under {src}')
    global ROOT
    ROOT=src
    return src

if __name__=='__main__':
    _external_input_guard()
    main()
