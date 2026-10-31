"""Rebuild public-supported figures with the manuscript's unified visual theme.

This public release contains aggregate outputs only. Figures requiring
participant-level derived inputs remain as verified publication assets, while
Figures 2, 3, 5, S1 and S3 can be regenerated from included tables.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

ROOT=Path(__file__).resolve().parent
FIG=ROOT/'public_rebuild'/'figures'; FIG.mkdir(parents=True,exist_ok=True)
TASKS=['Active semantic judgment','Ignored speech']
METHODS=['Fixed-window amplitude test','Latency-adaptive amplitude test','Combined permutation test','Spatiotemporal matched filter']
BLUE='#4477AA'; CYAN='#66CCEE'; PURPLE='#AA3377'; ORANGE='#EE7733'
TEXT='#2F2F2F'; NEUTRAL='#666666'; GRID='#E8E8E8'; CI_ALPHA=.14
COL={'Active semantic judgment':BLUE,'Ignored speech':ORANGE}
MC={'Fixed-window amplitude test':BLUE,'Latency-adaptive amplitude test':CYAN,'Combined permutation test':PURPLE,'Spatiotemporal matched filter':ORANGE}
HEATMAP_CMAP=LinearSegmentedColormap.from_list('n400_probability',['#F7FBFF','#D7EAF3','#9CCEE2',BLUE,'#7A5AA0',PURPLE],N=256)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.titlesize':12,'axes.labelsize':11,
                     'axes.titleweight':'semibold','axes.labelcolor':TEXT,'axes.edgecolor':TEXT,'axes.linewidth':.9,
                     'xtick.color':TEXT,'ytick.color':TEXT,'text.color':TEXT,'legend.fontsize':9,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,
                     'savefig.facecolor':'white','figure.facecolor':'white'})

def style(ax,grid_axis=None):
    ax.tick_params(direction='out',length=4,width=.8,pad=4)
    if grid_axis: ax.grid(axis=grid_axis,color=GRID,lw=.65,zorder=0)
    ax.set_axisbelow(True)

def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.05)
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    plt.close(fig)

def main():
    det=pd.read_csv(ROOT/'results/individual_detection.csv')
    pwr=pd.read_csv(ROOT/'results/simulation_participant_bootstrap.csv')
    y=np.arange(4)[::-1]

    # Figure 2: same horizontal interval plot, standardized spacing/theme.
    fig,ax=plt.subplots(figsize=(9.3,4.8)); off=.15
    for j,task in enumerate(TASKS):
        g=det[det.task==task].set_index('method').loc[METHODS]
        yy=y+(off if j==0 else -off); x=g.proportion.to_numpy(float)
        lo=g.ci_low.to_numpy(float); hi=g.ci_high.to_numpy(float)
        ax.errorbar(x,yy,xerr=np.vstack([x-lo,hi-x]),fmt='o',capsize=4,lw=1.5,ms=6.2,color=COL[task],label=task,zorder=3)
        for xx,h,yyy,(_,r) in zip(x,hi,yy,g.iterrows()):
            tx=min(h+.025,.965); ax.text(tx,yyy,f'{int(r.detected)}/{int(r.n)}',color=COL[task],fontsize=9,
                                         ha='left' if tx<.94 else 'right',va='center',clip_on=False)
    ax.set_yticks(y,METHODS); ax.set_xlim(0,1.0); ax.set_ylim(-.55,3.55)
    ax.set_xlabel('Proportion of recordings with individual detection'); ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,columnspacing=2.0); style(ax,'x')
    fig.subplots_adjust(left=.31,right=.97,bottom=.16,top=.88); save(fig,'individual_detection')

    # Figure 3: equal task panels with fixed method colors and CI opacity.
    styles={METHODS[0]:('o','-'),METHODS[1]:('s','--'),METHODS[2]:('^','-.'),METHODS[3]:('D','-')}
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.7),sharex=True,sharey=True,gridspec_kw={'width_ratios':[1,1]})
    for ax,task in zip(axes,TASKS):
        for m in METHODS:
            g=pwr[(pwr.task==task)&(pwr.method==m)&pwr.scenario.str.startswith('matched_')].sort_values('amplitude_peak_uv')
            marker,ls=styles[m]; ax.fill_between(g.amplitude_peak_uv,g.ci_low,g.ci_high,color=MC[m],alpha=CI_ALPHA,lw=0)
            ax.plot(g.amplitude_peak_uv,g.detection_probability,color=MC[m],marker=marker,ls=ls,lw=1.9,ms=5.5,label=m)
        ax.axvline(.5,color=NEUTRAL,ls='--',lw=.85); ax.text(.5,1.006,'0.5 µV',transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=8.5,color=NEUTRAL,clip_on=False)
        ax.set_title(task); ax.set_xlabel('Injected peak amplitude (µV)'); ax.set_xlim(.2,2.03); ax.set_ylim(0,1.035); style(ax,'y')
    axes[0].set_ylabel('Detection probability'); h,l=axes[1].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,frameon=False,columnspacing=2.4,handlelength=2.6)
    fig.subplots_adjust(left=.09,right=.985,bottom=.24,top=.90,wspace=.12); save(fig,'matched_injection_power')

    # Figure 5: equal task panels; empirical vs matched injection encoding is fixed.
    sim=pwr[(pwr.scenario=='matched_a0p50') & pwr.method.isin(METHODS)]
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.75),sharex=True,sharey=True,gridspec_kw={'width_ratios':[1,1]})
    for ax,task in zip(axes,TASKS):
        e=det[det.task==task].set_index('method').loc[METHODS]; s=sim[sim.task==task].set_index('method').loc[METHODS]
        for yy,m in zip(y,METHODS):
            xe=float(e.loc[m,'proportion']); xs=float(s.loc[m,'detection_probability'])
            ax.plot([xe,xs],[yy,yy],color='#BDBDBD',lw=1.8,zorder=1); ax.scatter(xe,yy,color=BLUE,s=48,zorder=3); ax.scatter(xs,yy,color=ORANGE,marker='D',s=54,zorder=3)
        ax.set_title(task); ax.set_xlim(0,1.0); ax.set_ylim(-.55,3.55); ax.set_xlabel('Detection proportion / probability'); style(ax,'x')
    axes[0].set_yticks(y,METHODS)
    handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor=BLUE,markeredgecolor=BLUE,markersize=7,label='Empirical detection'),Line2D([0],[0],marker='D',color='none',markerfacecolor=ORANGE,markeredgecolor=ORANGE,markersize=7,label='Matched injection (0.5 µV)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,frameon=False,columnspacing=2.8)
    fig.subplots_adjust(left=.30,right=.985,bottom=.20,top=.90,wspace=.12); save(fig,'simulation_empirical_transfer')

    # S1: same heatmap structure, sequential map derived from the article palette.
    scenario_order=['null_a0p00','matched_a0p25','matched_a0p50','matched_a0p75','matched_a1p00','matched_a2p00','jitter40_a0p50','jitter40_a1p00','jitter40_a2p00','jitter80_a1p00','jitter80_a2p00','lateral_a0p50','lateral_a1p00','lateral_a2p00','diffuse_a1p00','diffuse_a2p00']
    scenario_labels=['Null, 0.00','Matched, 0.25','Matched, 0.50','Matched, 0.75','Matched, 1.00','Matched, 2.00','Jitter 40 ms, 0.50','Jitter 40 ms, 1.00','Jitter 40 ms, 2.00','Jitter 80 ms, 1.00','Jitter 80 ms, 2.00','Lateral CP2, 0.50','Lateral CP2, 1.00','Lateral CP2, 2.00','Diffuse, 1.00','Diffuse, 2.00']
    methods=METHODS+['Mixed spatial template 75 percent','Mixed spatial template 50 percent','Adaptive spatial template']
    labels=METHODS+['Mixed spatial 75%','Mixed spatial 50%','Adaptive spatial']
    fig,axes=plt.subplots(1,2,figsize=(12.2,7.6),sharey=True,gridspec_kw={'width_ratios':[1,1]})
    for ax,task in zip(axes,TASKS):
        v=pwr[pwr.task==task].pivot(index='scenario',columns='method',values='detection_probability').reindex(index=scenario_order,columns=methods).to_numpy(float)
        im=ax.imshow(v,aspect='auto',vmin=0,vmax=1,cmap=HEATMAP_CMAP,interpolation='nearest')
        for rr in range(v.shape[0]):
            for cc in range(v.shape[1]):
                val=v[rr,cc]; rgba=HEATMAP_CMAP(val); lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                ax.text(cc,rr,f'{val:.2f}',ha='center',va='center',fontsize=6.7,color='black' if lum>.58 else 'white')
        ax.set_title(task); ax.set_xticks(range(len(methods)),labels,rotation=38,ha='right',fontsize=8); ax.set_xlabel('Analysis procedure')
    axes[0].set_yticks(range(len(scenario_order)),scenario_labels,fontsize=8); axes[0].set_ylabel('Injection scenario and peak amplitude (µV)')
    cbar=fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.027,pad=.025); cbar.set_label('Detection probability')
    fig.subplots_adjust(left=.18,right=.90,bottom=.22,top=.91,wspace=.10); save(fig,'supplementary_simulation_heatmap')

    # S3: same two-panel sensitivity plot with fixed method colors.
    th=pd.read_csv(ROOT/'results/alpha_threshold_sensitivity.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.35),sharex=True,sharey=True,gridspec_kw={'width_ratios':[1,1]})
    for ax,task in zip(axes,TASKS):
        g=th[th.task==task].sort_values('alpha'); ax.plot(g.alpha,g.combined_detected,marker='o',lw=1.9,ms=5.5,color=PURPLE,label='Combined permutation test'); ax.plot(g.alpha,g.filter_detected,marker='D',lw=1.9,ms=5.5,color=ORANGE,label='Spatiotemporal matched filter'); ax.axvline(.05,color=NEUTRAL,ls='--',lw=.85); ax.set_title(task); ax.set_xlabel('Individual p-value threshold'); ax.set_xlim(.005,.105); ax.set_xticks([.01,.025,.05,.075,.10]); style(ax,'y')
    axes[0].set_ylabel('Number of recordings meeting threshold'); axes[0].set_ylim(-.5,21.5); h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,frameon=False); fig.subplots_adjust(left=.09,right=.985,bottom=.21,top=.90,wspace=.12); save(fig,'supplementary_alpha_threshold_sensitivity')
    print('Rebuilt public-supported figures with the unified visual theme: 2, 3, 5, S1, S3.')

if __name__=='__main__': main()
