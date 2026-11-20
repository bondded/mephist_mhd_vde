"""Original three-panel figure with revised titles and parenthesized units.

Read approved results without recomputing observables or synchronization.
H-alpha is a presentation label requested by the user, not filter confirmation.
"""

import argparse
import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

import matplotlib.pyplot as plt
import pandas as pd

from .synchronization import load_cached_optical,load_halpha,plot_synchronized


def generate_figure(root,shot=4241,output=None):
    root=Path(root)
    optical=root/'resultados/vde/multishot'/str(shot)/'main'
    synced=root/'resultados/vde/synchronization'/str(shot)
    result=load_cached_optical(optical)
    df=pd.read_csv(synced/'observables_synchronized.csv')
    metadata=json.loads((synced/'synchronization_metadata.json').read_text(encoding='utf-8'))
    reference=load_halpha(shot,root/'datos/shots')
    if reference.metadata['source_sha256']!=metadata['reference']['source_sha256']:
        raise ValueError('Reference signal differs from the approved source')
    fig=plot_synchronized(result,df,reference,metadata['synchronization'],shot=shot)
    fig.suptitle('')
    fig.subplots_adjust(top=.95)
    top,light,photodiode=fig.axes
    top.set_title('Centro óptico sobre el fondo de emisión')
    photodiode.set_title('H-alpha')
    photodiode.set_xlabel('t (ms)')
    for ax in [*fig.axes,*top.child_axes]:
        ax.set_ylabel(ax.get_ylabel().replace('[','(').replace(']',')'))
    output=Path(output) if output is not None else root/'resultados/vde/presentation'/str(shot)
    output.mkdir(parents=True,exist_ok=True)
    base=output/f'{shot}_tres_paneles_titulos_corregidos'
    fig.savefig(base.with_suffix('.png'),dpi=180)
    fig.savefig(base.with_suffix('.svg'))
    plt.close(fig)
    return base.with_suffix('.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=_REPO_ROOT)
    parser.add_argument('--shot',type=int,default=4241)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    print(generate_figure(args.root,args.shot,args.output))
