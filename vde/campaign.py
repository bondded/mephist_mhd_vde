"""Campaign orchestration, inventory and quality accounting; validated algorithms unchanged.

Two steps: prepare creates per-video review sheets, run consumes hash-bound
review records. Unknown annotations/backgrounds are never automatically approved.
No terminal phase is inferred. Failures are recorded per shot and do not stop
the remainder of the campaign. Public outputs call the photodiode visible emission.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
import re
import traceback

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .centroid import DetectionCriterion
from .multishot import (CONFIGURATIONS,Windows,analyze_frames,export_result,
                        load_sensitivity_inputs,summarize_sensitivity)
from .synchronization import (FRAME_INTERVAL_MS,annotation_contact_sheet,load_halpha,
    synchronize_optical,plot_synchronized,plot_normalized_comparison)
from .video import read_frames,frame_grid


CORE_MODULES = ('video.py','preprocessing.py','centroid.py','multishot.py',
                'position_intensity.py','synchronization.py')
LEGACY_SHOTS = (4241,4242,4249,4251)
VISIBLE_COLUMNS = {'halpha_at_center_V':'visible_emission_at_center_V',
    'halpha_mean_0p1ms_V':'visible_emission_mean_0p1ms_V',
    'halpha_curve_normalized':'visible_emission_curve_normalized'}
DIAGNOSTICS = (
    ('visible_emission','spectroscopy/visible_emission'), ('mirnov','magnetic_probes'),
    ('rogowski','rogowski_coils'), ('voltage_loops','voltage_loops'),
    ('axuv','AXUV'), ('diamagnetic_loops','diamagnetic_loops'),
    ('langmuir','Langmuir_probes'), ('microwave','microwave'),
    ('oceanfx','spectroscopy/Oceanfx'), ('sxr1','spectroscopy/sxr1'),
    ('sxr3','spectroscopy/sxr3'), ('power_sync','PowSync'),
    ('vacuum','Vacuum'), ('service_sync','service'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')


def default_policy():
    """Fixed before inspection/processing; thresholds flag quality, never reject fits."""
    return dict(version=1,configurations={k:asdict(v) for k,v in CONFIGURATIONS.items()},
        detection=asdict(DetectionCriterion()),frame_interval_ms=FRAME_INTERVAL_MS,
        offset_grid_step_ms=.001,reference_average_width_ms=.1,
        background_policy=dict(initial_candidate=[0,1,2],minimum_final_frames=3,
            final_selection='maximal unambiguously dark suffix reviewed before analysis; ambiguous transition frames excluded',
            fallback='none: record not evaluable if reviewed dark references unavailable'),
        terminal_policy='Only pre-approved original shot windows. No inference for other shots.',
        original_shots=list(LEGACY_SHOTS),
        annotation_policy='visual review of every original lower annotation; hash-bound record required; no inference from playback fps',
        sensitivity='S1/S2/S3 change one optical parameter each; all share main t0; no sensitivity offset refit',
        quality_flags_only=dict(minimum_global_r=.9,minimum_detectable_r=.8,
            maximum_normalized_rmse=.2,maximum_absolute_peak_gap_ms=.2,
            saturation_fraction=.01,minimum_detectable_frames=5,minimum_dark_frames_for_stability_flag=5),
        diagnostic_name='emisión visible',spectral_filter_confirmed=False,
        exclusions='missing/ambiguous diagnostics; unreadable video/NXS; unverified timing/background; incompatible ROI; algorithm errors',
        mirnov='inventory only; clock alignment and magnetic analysis not performed')


def freeze_policy(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    policy=default_policy();path=output/'campaign_policy.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != policy:
        raise ValueError('Existing policy differs: use a new explicitly versioned run, never silently retune')
    if not path.exists():write_json(path,policy)
    return policy


def inventory(data_directory):
    """Union of numeric WebM/NXS shot ids; inspect diagnostic structure, not signals."""
    data_directory=Path(data_directory)
    records={}
    for path in sorted(data_directory.rglob('*')):
        if not path.is_file():continue
        match=re.fullmatch(r'(\d+)(?:MD\.nxs|\.webm)',path.name,re.IGNORECASE)
        if not match:continue
        shot=int(match[1]);record=records.setdefault(shot,dict(shot=shot,videos=[],nxs=[]))
        record['videos' if path.suffix.lower()=='.webm' else 'nxs'].append(str(path.resolve()))
    rows=[];diagnostics=[]
    for shot,record in sorted(records.items()):
        diagnostic_start=len(diagnostics)
        row=dict(shot=shot,video_count=len(record['videos']),nxs_count=len(record['nxs']),
                 video_paths=json.dumps(record['videos']),nxs_paths=json.dumps(record['nxs']),
                 video_available=len(record['videos'])==1,nxs_available=len(record['nxs'])==1,
                 visible_emission_available=False,mirnov_available=False,nxs_readable=False,
                 mirnov_channel_count=0,mirnov_channels='[]',nxs_error='')
        if len(record['nxs'])==1:
            try:
                with h5py.File(record['nxs'][0],'r') as file:
                    row['nxs_readable']=True
                    for name,path in DIAGNOSTICS:
                        exists=path in file
                        channels=[]
                        if exists and name=='visible_emission':
                            g=file[path];exists=all(k in g for k in ('time','data'))
                            exists=exists and g['time'].size>0 and g['time'].shape==g['data'].shape
                            row['visible_emission_available']=bool(exists)
                        elif exists and name=='mirnov':
                            channels=[k for k,g in file[path].items()
                                if isinstance(g,h5py.Group) and all(x in g for x in ('time','data'))
                                and g['time'].size>0 and g['time'].shape==g['data'].shape]
                            row.update(mirnov_available=bool(channels),mirnov_channel_count=len(channels),
                                       mirnov_channels=json.dumps(channels))
                            exists=bool(channels)
                        elif exists:
                            def inspect_channel(key,group):
                                if (isinstance(group,h5py.Group)
                                        and all(x in group for x in ('time','data'))
                                        and group['time'].size>0
                                        and group['time'].shape==group['data'].shape):
                                    channels.append(key or '.')
                            inspect_channel('',file[path])
                            file[path].visititems(inspect_channel)
                            exists=bool(channels)
                        diagnostics.append(dict(shot=shot,diagnostic=name,dataset_path=path,
                                                available=bool(exists),channels=json.dumps(channels),
                                                present=path in file,
                                                structural_status='usable_time_data' if exists else ('present_other_or_empty_format' if path in file else 'absent'),
                                                availability_definition='nonempty shape-matched time/data; not a calibration or signal-quality assessment'))
            except Exception as exc:row['nxs_error']=f'{type(exc).__name__}: {exc}'
        if len(diagnostics)==diagnostic_start:
            for name,path in DIAGNOSTICS:
                diagnostics.append(dict(shot=shot,diagnostic=name,dataset_path=path,available=False,
                                        present=False,structural_status='unknown_nxs_unavailable',
                                        channels='[]',unavailable_reason=row['nxs_error'] or 'missing_or_ambiguous_nxs'))
        rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(diagnostics)


def prepare_campaign(data_directory,output):
    """Freeze policy, inventory, and create annotation/background review material."""
    output=Path(output);freeze_policy(output)
    inv,diagnostics=inventory(data_directory)
    review=[]
    for record in inv.to_dict('records'):
        shot=record['shot'];entry=dict(shot=shot,status='no_unique_video')
        if record['video_available']:
            try:
                video=Path(json.loads(record['video_paths'])[0]);frames=read_frames(video)
                folder=output/'review'/str(shot);folder.mkdir(parents=True,exist_ok=True)
                annotation_contact_sheet(frames,shot).save(folder/'annotations.png')
                indices=list(range(len(frames)))
                fig=frame_grid(frames[indices],title=f'{shot} | dark-reference review (original RGB)',columns=8)
                for ax,k in zip(fig.axes,indices):ax.set_title(f'Index {k}',fontsize=8)
                fig.savefig(folder/'backgrounds.png',dpi=95);plt.close(fig)
                entry.update(status='needs_review',video_sha256=sha256(video),
                    n_frames=len(frames),height=frames.shape[1],width=frames.shape[2],
                    annotation_evidence=str((folder/'annotations.png').resolve()),
                    annotation_evidence_sha256=sha256(folder/'annotations.png'),
                    background_evidence=str((folder/'backgrounds.png').resolve()),
                    background_evidence_sha256=sha256(folder/'backgrounds.png'))
            except Exception as exc:entry.update(status='video_error',reason=f'{type(exc).__name__}: {exc}')
        review.append(entry)
    inv.to_csv(output/'campaign_inventory.csv',index=False)
    diagnostics.to_csv(output/'diagnostic_availability.csv',index=False)
    write_json(output/'review_candidates.json',review)
    return inv,review


@dataclass(frozen=True)
class UnphasedWindows:
    """Input adapter allowing unknown terminal phase; no optical algorithm changes."""
    initial:tuple
    final:tuple
    terminal:tuple=()
    note:str='Terminal phase not defined'

    def validate(self,count):
        if self.terminal:raise ValueError('Use approved Windows when a terminal phase exists')
        for indices in (self.initial,self.final):
            if (not indices or len(set(indices))!=len(indices)
                    or any(not isinstance(k,int) or not 0<=k<count for k in indices)):
                raise ValueError('Dark references must contain unique in-range indices')
        if set(self.initial)&set(self.final):raise ValueError('Dark references must not overlap')


def validate_review(record,video,frames,policy):
    if record.get('video_sha256')!=sha256(video) or record.get('n_frames')!=len(frames):
        raise ValueError('review_video_hash_or_frame_count_mismatch')
    for name in ('annotation','background'):
        evidence=Path(record[f'{name}_evidence'])
        # Relocate historical review records without changing their hashes.
        parts=evidence.parts
        for index in range(len(parts)-1):
            if parts[index:index+2] == ('results','vde'):
                evidence=_REPO_ROOT/'resultados/vde'/Path(*parts[index+2:])
                break
        if not evidence.is_absolute():
            evidence=_REPO_ROOT/evidence
        if not evidence.is_file() or sha256(evidence)!=record[f'{name}_evidence_sha256']:
            raise ValueError(f'{name}_review_evidence_missing_or_changed')
    if not record.get('annotations_confirmed'):
        raise ValueError('temporal_annotations_not_confirmed')
    if record.get('frame_interval_ms')!=policy['frame_interval_ms']:
        raise ValueError('annotation_interval_not_supported')
    if not record.get('background_confirmed'):
        raise ValueError(record.get('exclusion_reason','dark_background_not_confirmed'))
    initial,final=tuple(record['initial']),tuple(record['final'])
    if len(final)<policy['background_policy']['minimum_final_frames']:
        raise ValueError('insufficient_final_dark_frames')
    terminal=tuple(record.get('terminal',[]))
    if terminal and record['shot'] not in LEGACY_SHOTS:
        raise ValueError('terminal_assignment_requires_preexisting_approved_definition')
    return Windows(initial,final,terminal,record.get('note','')) if terminal else UnphasedWindows(initial,final)


def quality_flags(metrics,result,policy):
    q=policy['quality_flags_only'];flags=[]
    if metrics['pearson_r']<q['minimum_global_r']:flags.append('low_global_correlation')
    r=metrics.get('pearson_r_detectable_only')
    if r is None or r<q['minimum_detectable_r']:flags.append('low_or_undefined_detectable_correlation')
    if metrics['normalized_rmse']>q['maximum_normalized_rmse']:flags.append('normalized_shape_mismatch')
    if abs(metrics['peak_time_difference_ms'])>q['maximum_absolute_peak_gap_ms']+1e-9:flags.append('different_intensity_peak_times')
    if metrics['best_is_search_boundary']:flags.append('offset_at_search_boundary')
    if metrics['n_detectable_frames']<q['minimum_detectable_frames']:flags.append('few_detectable_frames')
    for channel in 'RGB':
        if result.observables[f'saturated_fraction_{channel}_roi'].max()>=q['saturation_fraction']:
            flags.append(f'digital_clipping_{channel}')
    if len(result.metadata['windows']['final'])<q['minimum_dark_frames_for_stability_flag']:
        flags.append('few_final_background_frames')
    return flags


def visible_export(df,terminal_defined):
    exported=df.rename(columns=VISIBLE_COLUMNS).copy()
    exported['terminal_defined']=terminal_defined
    if not terminal_defined:exported['terminal_window']=pd.Series(pd.NA,index=exported.index,dtype='boolean')
    return exported


def save_sensitivity_figure(methods,differences,times,shot,path):
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(11,7),layout='constrained')
    main=methods['main'].observables
    reference_mask=np.zeros(len(main),dtype=bool)
    for name,diff in differences.items():
        mask=diff.common_detectable.to_numpy();reference_mask|=mask
        alt=methods[name].observables
        line,=axes[0].plot(times,alt.z_opt_px.where(mask),'o-',ms=2,label=name)
        axes[1].plot(times,diff.delta_z_opt_px.where(mask),'o-',ms=2,color=line.get_color(),label=name)
    axes[0].plot(times,main.z_opt_px.where(reference_mask),'k.-',lw=1,label='Principal')
    axes[0].set(ylabel='z_opt [px]',title=f'{shot} | sensibilidad metodológica; solo detección común')
    axes[1].axhline(0,color='gray',lw=.7)
    axes[1].set(xlabel='Tiempo del fotodiodo [ms], t0 principal compartido',ylabel='Alternativa − principal [px]')
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(path,dpi=120);plt.close(fig)


def run_campaign(data_directory,output,reviews_path,*,legacy_cache=None,shots=None):
    """Run all inventoried shots independently, checkpointing status after each shot."""
    output=Path(output);policy=freeze_policy(output)
    policy_hash=sha256(output/'campaign_policy.json')
    modules={str(Path(__file__).parent/name):sha256(Path(__file__).parent/name) for name in CORE_MODULES}
    review_hash=sha256(reviews_path)
    reviews=json.loads(Path(reviews_path).read_text(encoding='utf-8'))
    by_shot={r['shot']:r for r in reviews}
    if len(by_shot)!=len(reviews):raise ValueError('Duplicate shot reviews')
    write_json(output/'run_manifest.json',dict(policy_sha256=policy_hash,review_sha256=review_hash,
        core_module_sha256=modules,diagnostic_name='emisión visible',filter_confirmed=False))
    inv,diagnostics=inventory(data_directory)
    if shots is not None:
        selected={int(shot) for shot in shots}
        if not selected:
            raise ValueError('Select at least one shot')
        unknown=selected-set(inv.shot.astype(int))
        if unknown:
            raise ValueError(f'Shots not found in inventory: {sorted(unknown)}')
        inv=inv.loc[inv.shot.isin(selected)].reset_index(drop=True)
        if 'shot' in diagnostics:
            diagnostics=diagnostics.loc[diagnostics.shot.isin(selected)].reset_index(drop=True)
        manifest=json.loads((output/'run_manifest.json').read_text(encoding='utf-8'))
        manifest['selected_shots']=sorted(selected)
        write_json(output/'run_manifest.json',manifest)
    inv.to_csv(output/'campaign_inventory.csv',index=False);diagnostics.to_csv(output/'diagnostic_availability.csv',index=False)
    summaries=[];all_main=[];all_methods=[];all_sensitivity=[]
    for entry in inv.to_dict('records'):
        shot=entry['shot'];folder=output/'shots'/str(shot);folder.mkdir(parents=True,exist_ok=True)
        status=dict(shot=shot,status='not_evaluable',reason='',stage='inventory',terminal_defined=False,
                    mirnov_available=entry['mirnov_available'],quality_flags='[]',spectral_filter_confirmed=False)
        try:
            if entry['video_count']!=1:raise ValueError('missing_video' if entry['video_count']==0 else 'ambiguous_video_files')
            if entry['nxs_count']!=1:raise ValueError('missing_nxs' if entry['nxs_count']==0 else 'ambiguous_nxs_files')
            if not entry['nxs_readable']:raise ValueError('unreadable_nxs: '+entry['nxs_error'])
            if not entry['visible_emission_available']:raise ValueError('missing_visible_emission_diagnostic')
            status['stage']='review'
            if shot not in by_shot:raise ValueError('missing_temporal_background_review')
            record=by_shot[shot];video=Path(json.loads(entry['video_paths'])[0])
            frames=read_frames(video)
            windows=validate_review(record,video,frames,policy)
            terminal_defined=bool(windows.terminal)
            status.update(n_frames=len(frames),terminal_defined=terminal_defined,
                          terminal_reason='preapproved_original_window' if terminal_defined else 'no_preestablished_terminal_criterion')
            status['stage']='optical'
            if legacy_cache is not None and shot in LEGACY_SHOTS:
                methods=load_sensitivity_inputs(legacy_cache,shot)
                for name,result in methods.items():
                    if result.metadata['video_sha256']!=record['video_sha256']:
                        raise ValueError('original_cached_video_hash_mismatch')
                    if result.metadata['windows']['initial']!=list(windows.initial) or result.metadata['windows']['final']!=list(windows.final) or result.metadata['windows']['terminal']!=list(windows.terminal):
                        raise ValueError('original_review_windows_changed')
                # Scalar cache is exact; load main profiles for optical background.
                from .synchronization import load_cached_optical
                methods['main']=load_cached_optical(Path(legacy_cache)/str(shot)/'main')
                status['optical_source']='approved_cache'
            else:
                methods={}
                for name,config in CONFIGURATIONS.items():
                    result=analyze_frames(frames,windows,config)
                    result.metadata.update(shot=shot,method=name,video_sha256=record['video_sha256'])
                    export_result(result,folder/'optical'/name)
                    methods[name]=result
                status['optical_source']='validated_pipeline'
            status['stage']='visible_emission'
            reference=load_halpha(shot,Path(json.loads(entry['nxs_paths'])[0]).parent)
            reference.metadata['spectral_identification']='Emisión visible; filtro espectral no confirmado'
            main=methods['main']
            status['stage']='synchronization'
            df,metrics,scan,metadata=synchronize_optical(main,reference,offset_step_ms=policy['offset_grid_step_ms'])
            metrics['normalization']=f'separate global min/max over {len(df)} matched samples; comparison only'
            metadata['annotation_evidence']=record
            metadata['diagnostic_name']='emisión visible'
            metadata['campaign_policy_sha256']=policy_hash
            flags=quality_flags(metrics,main,policy)
            status.update(metrics)
            status.update(status='processed',reason='',stage='complete',quality_flags=json.dumps(flags),
                          has_quality_flags=bool(flags))
            exported=visible_export(df,terminal_defined).assign(shot=shot)
            exported.to_csv(folder/'observables.csv',index=False,na_rep='NaN',float_format='%.12g')
            scan.to_csv(folder/'offset_scan.csv',index=False,na_rep='NaN',float_format='%.12g')
            write_json(folder/'metadata.json',metadata)
            fig=plot_synchronized(main,df,reference,metrics,shot=shot)
            fig.axes[2].set(title='Emisión visible del fotodiodo',ylabel='Emisión visible [V]')
            fig.savefig(folder/'centroid_light_visible_emission.png',dpi=125);plt.close(fig)
            fig=plot_normalized_comparison(df,metrics,shot=shot)
            fig.savefig(folder/'normalized_visible_comparison.png',dpi=120);plt.close(fig)
            all_main.append(exported)
            status['stage']='sensitivity'
            try:
                differences,sensitivity_table=summarize_sensitivity(methods)
                sensitivity_table['shot']=shot
                sensitivity_table['terminal_defined']=terminal_defined
                sensitivity_table['interval_evaluation_status']=np.where(
                    (sensitivity_table.scope=='terminal') & (not terminal_defined),
                    'not_evaluable_no_terminal_definition',
                    np.where(sensitivity_table.n<2,'not_evaluable_insufficient_common_detection','evaluated'))
                sensitivity_table.to_csv(folder/'sensitivity.csv',index=False,na_rep='NaN',float_format='%.12g')
                all_sensitivity.append(sensitivity_table)
                for name,result in methods.items():
                    config_df=result.observables.copy()
                    config_df['t0_ms']=metrics['t0_ms']
                    config_df['t_exp_ms']=metrics['t0_ms']+config_df.frame_index*FRAME_INTERVAL_MS
                    config_df=visible_export(config_df,terminal_defined).assign(shot=shot,configuration=name)
                    config_df.to_csv(folder/f'observables_{name}.csv',index=False,na_rep='NaN',float_format='%.12g')
                    all_methods.append(config_df)
                save_sensitivity_figure(methods,differences,df.t_exp_ms,shot,folder/'sensitivity.png')
                status['sensitivity_status']='complete'
            except Exception as exc:
                status.update(sensitivity_status='error',sensitivity_error=f'{type(exc).__name__}: {exc}')
                write_json(folder/'sensitivity_error.json',dict(traceback=traceback.format_exc()))
            status['stage']='complete'
        except Exception as exc:
            status.update(status='not_evaluable',reason=f'{type(exc).__name__}: {exc}')
            write_json(folder/'error.json',dict(stage=status['stage'],reason=status['reason'],traceback=traceback.format_exc()))
        finally:
            plt.close('all')
            summaries.append(status)
            pd.DataFrame(summaries).to_csv(output/'campaign_summary.csv',index=False,na_rep='NaN',float_format='%.12g')
            print(f"{shot}: {status['status']} {status['reason']}",flush=True)
    for name,tables in [('observables_consolidated',all_main),('observables_all_configurations',all_methods),('sensitivity_summary',all_sensitivity)]:
        if tables:pd.concat(tables,ignore_index=True).to_csv(output/f'{name}.csv',index=False,na_rep='NaN',float_format='%.12g')
    summary=pd.DataFrame(summaries)
    summary[summary.status!='processed'].to_csv(output/'not_evaluable.csv',index=False)
    for filename,digest in modules.items():
        if sha256(filename)!=digest:raise RuntimeError('A validated module changed during execution')
    if sha256(output/'campaign_policy.json')!=policy_hash:raise RuntimeError('Policy changed during execution')
    if sha256(reviews_path)!=review_hash:raise RuntimeError('Reviews changed during execution')
    from .campaign_report import build_campaign_report
    summary=build_campaign_report(output,reviews_path)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','run'))
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reviews',type=Path)
    parser.add_argument('--legacy-cache',type=Path)
    parser.add_argument('--shots',nargs='+',type=int,help='Process only these inventoried shots')
    args=parser.parse_args()
    if args.mode=='prepare':prepare_campaign(args.data,args.output)
    else:
        if args.reviews is None:parser.error('--reviews is required for run')
        run_campaign(args.data,args.output,args.reviews,legacy_cache=args.legacy_cache,shots=args.shots)


if __name__=='__main__':main()
