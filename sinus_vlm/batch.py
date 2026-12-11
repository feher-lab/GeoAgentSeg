"""Repeat commercial-API runs and measure consistency, never accuracy.

python -m sinus_vlm.batch --ct CT.nii --out results/batch --allow-upload
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

from . import pipeline
from .config import load_api_config
from .audit import sanitize


def _hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def _json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def _read(path,default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):
        return default


def _dice(a,b):
    total=int(np.count_nonzero(a))+int(np.count_nonzero(b))
    return None if not total else float(2*np.count_nonzero(a & b)/total)


def _terminal_http(error):
    from .api_clients import provider_refused
    if provider_refused(error):      # a content filter refused one input; the next case may be fine
        return None
    code=getattr(error,'status_code',None) or getattr(error,'code',None)
    if code in (400,401,403,404,429):
        return int(code)
    found=re.search(r'\bHTTP\s*[:=]?\s*(400|401|403|404|429)\b',str(error),re.I)
    return int(found.group(1)) if found else None


def _csv(path,rows,fields):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({key:json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value
                             for key,value in row.items()})


def compare_masks(first,second):
    """Use native grids; never silently resample a mismatch."""
    a=nib.load(str(first));b=nib.load(str(second))
    if a.shape!=b.shape or not np.allclose(a.affine,b.affine,rtol=0,atol=1e-5):
        return dict(comparable=False,reason='mask_grid_mismatch',left_dice=None,right_dice=None,union_dice=None)
    aa=np.asarray(a.dataobj);bb=np.asarray(b.dataobj)
    if not np.isin(aa,[0,1,2]).all() or not np.isin(bb,[0,1,2]).all():
        return dict(comparable=False,reason='invalid_mask_labels',left_dice=None,right_dice=None,union_dice=None)
    return dict(comparable=True,reason=None,left_dice=_dice(aa==1,bb==1),
                right_dice=_dice(aa==2,bb==2),union_dice=_dice(aa>0,bb>0))


def _metrics(attempts,output):
    pairs=[]
    valid=[a for a in attempts if a['status'] in ('success','partial')]
    for a,b in itertools.combinations(valid,2):
        maps=[a['selection_by_side'],b['selection_by_side']]
        match={side:(None if maps[0].get(side) is None and maps[1].get(side) is None
                     else maps[0].get(side)==maps[1].get(side)) for side in ('left','right')}
        pair=dict(run_a=a['run'],run_b=b['run'],candidate_map_equal=maps[0]==maps[1],
                  left_candidate_agreement=match['left'],right_candidate_agreement=match['right'])
        try:
            pair.update(compare_masks(output/a['directory']/'maxillary_mask.nii.gz',
                                      output/b['directory']/'maxillary_mask.nii.gz'))
        except (OSError,ValueError) as error:
            pair.update(comparable=False,reason=type(error).__name__,left_dice=None,right_dice=None,union_dice=None)
        pairs.append(pair)
    aggregate={}
    for side in ('left','right'):
        votes=[p[f'{side}_candidate_agreement'] for p in pairs if p[f'{side}_candidate_agreement'] is not None]
        values=[a['volumes_ml'].get(side,0) for a in valid if side in a['selection_by_side']]
        aggregate[side]=dict(candidate_agreement_rate=(sum(votes)/len(votes) if votes else None),
            candidate_comparable_pairs=len(votes),present_runs=len(values),
            missing_runs=sum(side not in a['selection_by_side'] for a in valid),
            volume_ml_min=min(values) if values else None,volume_ml_max=max(values) if values else None,
            volume_ml_mean=float(np.mean(values)) if values else None,
            volume_ml_std=float(np.std(values)) if values else None)
    return pairs,aggregate


def _save(summary,output,secrets=()):
    summary=sanitize(summary,secrets)
    _json(output/'comparison.json',summary)
    _csv(output/'runs.csv',summary['attempts'],['run','status','qc_status','elapsed_seconds','directory','output_dir','selection_by_side',
        'volumes_ml','returned_model','response_id','usage','request_sha256','http_status','error','skip_reason'])
    _csv(output/'comparison.csv',summary['pairs'],['run_a','run_b','candidate_map_equal',
        'left_candidate_agreement','right_candidate_agreement','comparable','reason','left_dice','right_dice','union_dice'])
    counts=summary['counts']
    lines=['# 商业 VLM 重复运行一致性检查','',
        '**这些指标衡量重复性，不是分割准确率；没有人工真值，不报告医学正确性。**','',
        f"计划 {summary['requested_repeats']} 次；生成 mask {counts['success']} 次（其中缺侧 {counts['partial']} 次），"
        f"拒绝选择 {counts['abstained']} 次，失败 {counts['failed']} 次，跳过 {counts['skipped']} 次。",'',
        f"模型：`{summary['api']['model']}`；输入 SHA256：`{summary['input_sha256']}`。",'',
        '| 次数 | 状态 | 左候选 | 右候选 | 耗时（秒） |','|---|---|---|---|---|']
    for a in summary['attempts']:
        sides=a.get('selection_by_side',{})
        lines.append(f"| {a['run']} | {a['status']} | {sides.get('left','—')} | {sides.get('right','—')} | {a.get('elapsed_seconds',0):.3f} |")
    lines+=['','| 比较 | 候选映射相同 | 左 Dice | 右 Dice | 合并 Dice |','|---|---|---|---|---|']
    fmt=lambda value:'—' if value is None else f'{value:.6f}'
    for pair in summary['pairs']:
        lines.append(f"| {pair['run_a']}–{pair['run_b']} | {pair['candidate_map_equal']} | {fmt(pair['left_dice'])} | {fmt(pair['right_dice'])} | {fmt(pair['union_dice'])} |")
    lines+=['','双方同侧均缺失时 Dice 为 null（表中 —），不计为完美重叠。失败/拒绝/跳过均计入计划次数，不能只挑成功结果。',
        '','mask 生成算法在候选选择和参数相同的情况下具有确定性；Dice=1 只表示重复结果相同。',
        '','所有尝试顺序执行且无自动重试。HTTP 400/401/403/404/429 后停止后续调用；CT 或配置改变时也停止。',
        '','详细耗时、API 响应 ID、用量、失败原因、参数、体积及比较结果见 comparison.json、runs.csv、comparison.csv。']
    if summary.get('stop_reason'):
        lines+=['',f"停止原因：{summary['stop_reason']}"]
    (output/'comparison_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for source,target in (('comparison.json','batch_summary.json'),('runs.csv','batch_attempts.csv'),
                          ('comparison.csv','batch_pairs.csv'),('comparison_zh.md','batch_summary.md')):
        (output/target).write_bytes((output/source).read_bytes())


def run_batch(ct,output,config_file=None,repeats=3,intensity_offset=0,threshold=-300,
              opening_mm=3,allow_upload=False,progress_callback=None,workflow_file=None,role_models=None,
              candidate_method='watershed',doctor_id=None,user_instruction=''):
    if not allow_upload:
        raise ValueError('Batch sends CT candidate images to the commercial API; pass --allow-upload explicitly.')
    if type(repeats) is not int or not 1<=repeats<=10:
        raise ValueError('repeats must be an integer in [1,10].')
    if not math.isfinite(intensity_offset) or not -1000<threshold<0 or not 0<=opening_mm<=3:
        raise ValueError('Invalid CT processing parameters.')
    frozen=load_api_config(config_file)
    from .workflow import load_workflow
    from .model_plan import resolve_models
    workflow=load_workflow(workflow_file)
    models=resolve_models(workflow,default_config=frozen,overrides=role_models)
    role_configs=dict(models.configs)
    secrets=list(models.secrets)
    user_instruction=sanitize(user_instruction,secrets)
    ct=Path(ct).resolve();output=Path(output).resolve()
    input_hash=_hash(ct)
    from .physician_memory import fingerprint
    memory_hash=fingerprint(doctor_id)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Batch output directory is not empty; choose a new directory.')
    output.mkdir(parents=True,exist_ok=True)
    summary=dict(kind='repeatability_not_accuracy',started_utc=datetime.now(timezone.utc).isoformat(),
        requested_repeats=repeats,input_path=str(ct),input_sha256=input_hash,
        api=dict(provider=getattr(frozen,'provider','custom'),api_format=getattr(frozen,'api_format','chat-completions'),
                 model=frozen.model,base_url=frozen.base_url,json_mode=frozen.json_mode,timeout=frozen.timeout),
        models=models.summary(),
        parameters=dict(threshold=threshold,opening_mm=opening_mm,intensity_offset=intensity_offset,
                        candidate_method=candidate_method,doctor_id=doctor_id,physician_memory_sha256=memory_hash,
                        user_instruction=user_instruction),
        workflow=sanitize(workflow.as_dict(),secrets),
        no_automatic_retries=True,attempts=[],pairs=[],side_summary={},counts={},stop_reason=None)
    _json(output/'batch_manifest.json',{k:v for k,v in summary.items() if k not in ('attempts','pairs','side_summary','counts')})
    for number in range(1,repeats+1):
        directory=f'run_{number:02d}'
        attempt=dict(run=number,directory=directory,output_dir=directory,status='skipped',qc_status=None,elapsed_seconds=0.0,
            selection_by_side={},volumes_ml={},response_id=None,usage=None,request_sha256=None)
        if summary['stop_reason']:
            attempt['skip_reason']=summary['stop_reason'];summary['attempts'].append(attempt)
            if progress_callback: progress_callback(number,repeats,attempt)
            continue
        start=time.perf_counter()
        try:
            if _hash(ct)!=input_hash:
                raise RuntimeError('Frozen CT changed before this attempt.')
            if fingerprint(doctor_id)!=memory_hash:
                raise RuntimeError('Physician memory changed during this batch; start a new batch.')
            if load_api_config(config_file)!=frozen:
                raise RuntimeError('Frozen API configuration changed before this attempt.')
            current=load_workflow(workflow_file)
            if current.as_dict()!=workflow.as_dict() or dict(resolve_models(
                    current,default_config=frozen,overrides=role_models).configs)!=role_configs:
                raise RuntimeError('Frozen workflow or role configuration changed before this attempt.')
            report=pipeline.run(ct,output/directory,mode='vlm',threshold=threshold,opening_mm=opening_mm,
                allow_upload=True,intensity_offset=intensity_offset,config_file=config_file,
                workflow_file=workflow_file,role_models=role_models,candidate_method=candidate_method,doctor_id=doctor_id,
                user_instruction=user_instruction)
            if report.get('input_sha256',input_hash)!=input_hash:
                raise RuntimeError('Frozen CT changed during this attempt.')
            attempt['status']='success'
            attempt['qc_status']='partial_missing_side' if report.get('missing_sides') else 'complete_unreviewed'
            attempt['selection_by_side']={s['side']:s['candidate_id'] for s in report['selections']}
            mask=nib.load(str(output/directory/'maxillary_mask.nii.gz'))
            data=np.asarray(mask.dataobj)
            if data.ndim!=3 or not np.isin(data,[0,1,2]).all():
                raise ValueError('Run produced invalid mask labels or dimensions.')
            voxel_ml=abs(np.linalg.det(mask.affine[:3,:3]))/1000
            attempt['volumes_ml']={side:float(np.count_nonzero(data==label)*voxel_ml)
                                   for label,side in ((1,'left'),(2,'right'))}
        except Exception as error:
            status=_read(output/directory/'status.json',{})
            attempt['status']='abstained' if status.get('status')=='abstained' else 'failed'
            # Exception text may originate in user-controlled services. Redact the key.
            attempt['error']=sanitize(type(error).__name__+': '+str(error),secrets)[:1000]
            code=_terminal_http(error)
            if code:
                attempt['http_status']=code
                summary['stop_reason']=f'HTTP {code}: remaining API calls stopped.'
            elif str(error).startswith('Frozen '):
                summary['stop_reason']='Frozen CT or API configuration changed; remaining calls stopped.'
        finally:
            attempt['elapsed_seconds']=round(time.perf_counter()-start,3)
            selection=_read(output/directory/'selection.json',{})
            provenance=selection.get('provenance',{})
            attempt['response_id']=provenance.get('response_id');attempt['usage']=provenance.get('usage')
            attempt['returned_model']=provenance.get('returned_model')
            request_path=output/directory/'vlm_request.json'
            if request_path.exists(): attempt['request_sha256']=_hash(request_path)
        summary['attempts'].append(attempt)
        summary['counts']={status:sum(a['status']==status for a in summary['attempts'])
                           for status in ('success','abstained','failed','skipped')}
        summary['counts']['partial']=sum(a.get('qc_status')=='partial_missing_side' and a['status']=='success'
                                         for a in summary['attempts'])
        summary['pairs'],summary['side_summary']=_metrics(summary['attempts'],output)
        _save(summary,output,secrets)
        if progress_callback: progress_callback(number,repeats,attempt)
    summary['counts']={status:sum(a['status']==status for a in summary['attempts'])
                       for status in ('success','abstained','failed','skipped')}
    summary['counts']['partial']=sum(a.get('qc_status')=='partial_missing_side' and a['status']=='success'
                                     for a in summary['attempts'])
    summary['pairs'],summary['side_summary']=_metrics(summary['attempts'],output)
    summary['candidate_map_agreement_rate']=(sum(p['candidate_map_equal'] for p in summary['pairs'])/len(summary['pairs'])
                                              if summary['pairs'] else None)
    summary['request_hashes_identical']=(len({a['request_sha256'] for a in summary['attempts'] if a['request_sha256']})==1
                                       if any(a['request_sha256'] for a in summary['attempts']) else None)
    summary['completed_utc']=datetime.now(timezone.utc).isoformat()
    _save(summary,output,secrets)
    return sanitize(summary,secrets)


def main():
    parser=argparse.ArgumentParser(description='Commercial VLM repeated-run consistency test (not accuracy)')
    parser.add_argument('--ct',required=True);parser.add_argument('--out',required=True)
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--config');source.add_argument('--profile',help='Saved GUI profile name or ID')
    parser.add_argument('--role-model',action='append',default=[],metavar='ROLE=PROFILE')
    parser.add_argument('--workflow')
    parser.add_argument('--doctor-id',help='Local pseudonymous physician preference memory ID')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--intensity-offset',type=float,default=0)
    parser.add_argument('--threshold',type=float,default=-300)
    parser.add_argument('--opening-mm',type=float,default=3)
    parser.add_argument('--allow-upload',action='store_true')
    args=parser.parse_args()
    try:
        from .cli import _profile_reference,parse_role_models
        config_file=_profile_reference(args.profile) if args.profile else args.config
        summary=run_batch(args.ct,args.out,config_file,args.repeats,args.intensity_offset,
                          args.threshold,args.opening_mm,args.allow_upload,workflow_file=args.workflow,
                          role_models=parse_role_models(args.role_model,args.workflow) or None,doctor_id=args.doctor_id)
        print(json.dumps(dict(counts=summary['counts'],stop_reason=summary['stop_reason'],
                              output=str(Path(args.out).resolve())),ensure_ascii=False,indent=2))
    except Exception as error:
        parser.exit(1,f'{type(error).__name__}: {error}\n')


if __name__=='__main__':
    main()
