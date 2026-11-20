"""Two-panel presentation of approved optical results and normalized RGB/photodiode curves.

Presentation only: no centroid or time-offset refit, no per-frame normalization.
H-alpha in the legend is the requested label for the historical visible_emission
channel; it does not establish the presence of a documented spectral filter.
"""

import argparse
import hashlib
import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .preprocessing import ROI, temporal_background, subtract_background
from .synchronization import (FRAME_INTERVAL_MS, load_cached_optical, load_halpha,
                              normalize_curve, plot_synchronized)
from .video import read_frames


def integrated_rgb(frames, roi, background_indices):
    """Channel-specific background medians and clipped sums using existing helpers.

    The approved mean-RGB L remains untouched. Reducing RGB, taking a median and
    truncating do not commute, so the mean of these channel sums need not equal L.
    """
    frames=np.asarray(frames)
    if frames.ndim!=4 or frames.shape[-1]!=3 or not len(frames):
        raise ValueError('Expected a nonempty N x H x W x RGB stack')
    cropped=np.stack([roi.crop(frame) for frame in frames])
    indices=tuple(background_indices)
    values={'frame_index':np.arange(len(frames))}
    for c,name in enumerate('RGB'):
        channel=cropped[...,c].astype(np.float32)
        background=temporal_background(channel,indices)
        corrected=subtract_background(channel,background)
        values[f'L_{name}']=corrected.sum(axis=(1,2),dtype=np.float64)
    return pd.DataFrame(values)


def plot_position_rgb(result, df, reference, metrics, rgb):
    """Reuse the validated optical panel, restyle and combine six normalized curves.

    Each plotted series independently uses (v-min(v))/(max(v)-min(v)) over
    its complete displayed interval. Raw photodiode and averaged photodiode
    are separately normalized; amplitude ratios must not be inferred.
    """
    if not np.array_equal(df.frame_index.to_numpy(),rgb.frame_index.to_numpy()):
        raise ValueError('RGB and approved optical frame indices must match')
    t=df.t_exp_ms.to_numpy()
    low=metrics['t0_ms']-FRAME_INTERVAL_MS/2
    high=metrics['t0_ms']+(len(df)-.5)*FRAME_INTERVAL_MS
    mask=(reference.time_ms>=low)&(reference.time_ms<=high)
    raw_time=reference.time_ms[mask]
    raw=reference.signal_v[mask]
    mean_name='halpha_mean_0p1ms_V' if 'halpha_mean_0p1ms_V' in df else 'visible_emission_mean_0p1ms_V'
    curves=pd.DataFrame({'frame_index':df.frame_index.to_numpy(),
                         't_exp_ms':t,'L_normalized':normalize_curve(df.L)})
    for channel in 'RGB':
        curves[f'L_{channel}_normalized']=normalize_curve(rgb[f'L_{channel}'])
    curves['photodiode_mean_normalized']=normalize_curve(df[mean_name])
    raw_normalized=normalize_curve(raw)

    # Reuse the existing optical mesh, coordinate convention and centroid masks.
    legacy_df=df.rename(columns={'visible_emission_mean_0p1ms_V':'halpha_mean_0p1ms_V'})
    fig=plot_synchronized(result,legacy_df,reference,metrics)
    top,bottom,old_reference=fig.axes
    old_reference.remove()
    fig.suptitle('')
    fig.set_size_inches(11,7.8)
    top.set_position([.10,.49,.73,.44])
    bottom.set_position([.10,.10,.73,.27])
    top.set(title='Centro óptico sobre el fondo de emisión',ylabel='z_opt (px)')
    top.child_axes[0].set_ylabel('P (intensidad digital sumada por fila)')
    bottom.clear()
    bottom.plot(raw_time,raw_normalized,color='#a69c91',lw=.45,alpha=.65,
                label=r'$H_\alpha$')
    bottom.plot(t,curves.L_normalized,color='#222222',lw=1.8,
                label='Intensidad integrada (media RGB)')
    for channel,color in zip('RGB',('#d62728','#25913d','#2461cf')):
        bottom.plot(t,curves[f'L_{channel}_normalized'],color=color,lw=1.25,
                    label=f'Intensidad integrada ({channel})')
    bottom.plot(t,curves.photodiode_mean_normalized,'o-',color='#b65a0b',ms=3,lw=1.4,
                label=r'$H_\alpha$: media centrada (0,1 ms)')
    for k in result.metadata['windows']['terminal']:
        bottom.axvspan(metrics['t0_ms']+(k-.5)*FRAME_INTERVAL_MS,
                       metrics['t0_ms']+(k+.5)*FRAME_INTERVAL_MS,color='cyan',alpha=.06)
    # Order legend entries by optical curves, followed by the two references.
    handles,labels=bottom.get_legend_handles_labels()
    order=[1,2,3,4,0,5]
    bottom.legend([handles[k] for k in order],[labels[k] for k in order],
                  loc='lower left',bbox_to_anchor=(0,1.02),ncol=3,fontsize=7.5,
                  borderaxespad=0,frameon=False)
    bottom.set(xlabel='t (ms)',ylabel='Intensidad normalizada (adimensional)',
               xlim=(low,high),ylim=(-.025,1.06),title='')
    bottom.tick_params(axis='x',labelbottom=True)
    top.tick_params(axis='x',labelbottom=False)
    bottom.grid(alpha=.15)
    return fig,curves,pd.DataFrame({'t_exp_ms':raw_time,
        'visible_emission_V':raw,'visible_emission_normalized':raw_normalized})


def generate_figure(root,shot=4241,output=None):
    """Read approved exports and raw RGB; write presentation files separately."""
    root=Path(root)
    output=Path(output) if output is not None else root/'resultados/vde/presentation'/str(shot)
    optical=root/'resultados/vde/multishot'/str(shot)/'main'
    synced=root/'resultados/vde/synchronization'/str(shot)
    result=load_cached_optical(optical)
    df=pd.read_csv(synced/'observables_synchronized.csv')
    metadata=json.loads((synced/'synchronization_metadata.json').read_text(encoding='utf-8'))
    metrics=metadata['synchronization']
    video=root/'datos/videos'/f'{shot}.webm'
    digest=hashlib.sha256(video.read_bytes()).hexdigest()
    if digest!=result.metadata['video_sha256']:
        raise ValueError('Video differs from approved optical source')
    reference=load_halpha(shot,root/'datos/shots')
    if reference.metadata['source_sha256']!=metadata['reference']['source_sha256']:
        raise ValueError('Photodiode differs from approved synchronization source')
    frames=read_frames(video)
    if len(frames)!=len(df):raise ValueError('Video and approved results have different lengths')
    rgb=integrated_rgb(frames,ROI(**result.metadata['configuration']['roi']),
                       result.metadata['windows']['final'])
    fig,curves,raw=plot_position_rgb(result,df,reference,metrics,rgb)
    output.mkdir(parents=True,exist_ok=True)
    base=output/f'{shot}_centro_optico_rgb_halpha_normalizado'
    fig.savefig(base.with_suffix('.png'),dpi=180)
    fig.savefig(base.with_suffix('.svg'))
    plt.close(fig)
    df.merge(rgb,on='frame_index',validate='one_to_one').merge(
        curves,on=['frame_index','t_exp_ms'],validate='one_to_one').to_csv(
            output/'plot_observables.csv',index=False,float_format='%.12g',na_rep='NaN')
    raw.to_csv(output/'plot_photodiode.csv',index=False,float_format='%.12g')
    metadata=dict(shot=shot,t0_ms=metrics['t0_ms'],frame_interval_ms=FRAME_INTERVAL_MS,
        approved_optical_source=str(optical),approved_synchronization_source=str(synced),
        video_sha256=digest,
        normalization='Each curve separately: global min/max across its entire displayed interval; visualization only. Raw and averaged photodiode separately scaled. No amplitude ratios.',
        rgb='Original ROI and final background indices; temporal median per RGB channel, clipped background subtraction, float64 integrated sum. Approved mean-RGB L untouched.',
        spectral_label='H-alpha is the requested legend label; source is visible_emission, spectral filter remains unconfirmed.',
        synchronization_refitted=False)
    (output/'plot_metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    return base.with_suffix('.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=_REPO_ROOT)
    parser.add_argument('--shot',type=int,default=4241)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    print(generate_figure(args.root,args.shot,args.output))
