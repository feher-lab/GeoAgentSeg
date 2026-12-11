"""Persistent local job submission. Secrets stay in the selected profile file."""
from dataclasses import dataclass,asdict,replace
from datetime import datetime,timezone
from pathlib import Path
from uuid import uuid4
import json
import os
import subprocess
import sys
import tempfile
import time
import math
import hashlib

PROJECT_ROOT=Path(__file__).resolve().parents[1]
RESULTS_ROOT=PROJECT_ROOT/'results'
TERMINAL={'completed','completed_with_warnings','failed','abstained'}


def now(): return datetime.now(timezone.utc).isoformat()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
            prefix='.state-',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        os.replace(temporary,path)
    finally:
        if temporary and temporary.exists(): temporary.unlink()


@dataclass(frozen=True)
class JobRequest:
    ct: str
    mode: str='vlm'
    config_file: str|None=None
    selection_file: str|None=None
    intensity_offset: float=0
    threshold: float=-300
    opening_mm: float=3
    repeats: int=1
    allow_upload: bool=False
    workflow_file: str|None=None
    # Optional per-agent overrides {role_id: local API JSON path}; never keys.
    role_models: dict|None=None
    # Optional ground-truth label file for accuracy (Dice/HD95) after the run.
    ground_truth_file: str|None=None
    ground_truth_labels: str='1,2'
    candidate_method: str='watershed'
    doctor_id: str|None=None
    user_instruction: str=''

    def load_ground_truth(self):
        from .evaluation import load_ground_truth
        return load_ground_truth(self.ground_truth_file,self.ct,labels=self.ground_truth_labels,
                                 threshold=self.threshold,intensity_offset=self.intensity_offset)

    def resolve_models(self):
        """Freeze every role's model via the single model_plan resolver."""
        from .workflow import load_workflow
        from .model_plan import resolve_models
        return resolve_models(load_workflow(self.workflow_file),config_file=self.config_file,
                              overrides=self.role_models)

    def validate(self):
        if not isinstance(self.user_instruction,str) or len(self.user_instruction)>4000:
            raise ValueError('文字指令最多 4000 字。')
        if self.doctor_id is not None:
            from .physician_memory import validate_doctor_id
            validate_doctor_id(self.doctor_id)
        if self.mode not in ('vlm','manual','prepare'): raise ValueError('无效的分割方式。')
        if not Path(self.ct).is_file(): raise ValueError('CT 文件不存在，请检查路径。')
        from .readiness import inspect_ct_header
        inspect_ct_header(self.ct)
        if type(self.repeats) is not int or not 1<=self.repeats<=10: raise ValueError('重复次数应为 1–10。')
        if self.mode!='vlm' and self.repeats!=1: raise ValueError('候选准备和人工复核仅支持单次运行。')
        if not all(math.isfinite(x) for x in (self.intensity_offset,self.threshold,self.opening_mm)):
            raise ValueError('分割参数必须是有限数值。')
        if not -1000<self.threshold<0 or not 0<=self.opening_mm<=3: raise ValueError('分割参数超出范围。')
        if self.candidate_method not in ('watershed','opening'): raise ValueError('无效的候选生成方法。')
        if self.workflow_file:
            from .workflow import load_workflow
            load_workflow(self.workflow_file)
        if self.ground_truth_file:
            if self.mode=='prepare': raise ValueError('仅生成候选时没有 mask，无法计算精度；请清空真值标签。')
            self.load_ground_truth()
        if self.mode=='vlm':
            if not self.allow_upload: raise ValueError('请勾选允许向所选服务商发送候选切片。')
            return self.resolve_models().metadata()
        if self.role_models:
            raise ValueError('仅商业 API 分割可以为 agent 单独指定模型。')
        if self.mode=='manual' and (not self.selection_file or not Path(self.selection_file).is_file()):
            raise ValueError('请选择有效的人工候选选择 JSON。')
        return None


def configuration_fingerprint(request):
    """Detect changes after submission without storing a credential copy."""
    from .workflow import load_workflow
    workflow=load_workflow(request.workflow_file)
    value=dict(workflow=workflow.as_dict())
    if request.doctor_id:
        from .physician_memory import fingerprint
        value['physician_memory'] = dict(doctor_id=request.doctor_id, sha256=fingerprint(request.doctor_id))
    if request.mode=='vlm':
        value.update(request.resolve_models().fingerprint_material())
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()


def _pid_running(pid):
    if type(pid) is not int or pid<=0: return False
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle: return False
        try:
            code=wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle,ctypes.byref(code))) and code.value==259
        finally: kernel.CloseHandle(handle)
    try: os.kill(pid,0);return True
    except (OSError,ProcessLookupError): return False


def read_job(directory,reconcile=True):
    directory=Path(directory)
    if not (directory/'job.json').exists() and (directory/'logs'/'run.json').exists():
        journal=json.loads((directory/'logs'/'run.json').read_text(encoding='utf-8'))
        meta=journal['metadata'];parameters=meta['parameters']
        progress_path=directory/'status.json'
        progress=json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.exists() else {}
        status=journal['status'];pid=meta.get('process_id')
        if reconcile and status=='running' and pid and not _pid_running(pid):
            status='failed'
        api=meta.get('api')
        stale=status=='failed' and journal['status']=='running'
        return dict(id=directory.name,status=status,phase='failed' if stale else progress.get('phase',status),
            progress=progress.get('progress',0),message='CMD 处理进程已退出，保留的日志可用于检查。' if stale else progress.get('message','CMD 运行记录'),
            created_utc=journal['started_utc'],updated_utc=journal.get('completed_utc',journal['started_utc']),
            pid=pid,api=api,request=parameters,result_dir=str(directory),batch_dir=None,source='cmd')
    state=json.loads((directory/'job.json').read_text(encoding='utf-8'))
    if reconcile and state['status'] not in TERMINAL:
        pid=state.get('pid')
        if not pid and (directory/'launch.json').exists():
            pid=json.loads((directory/'launch.json').read_text(encoding='utf-8')).get('pid')
        age=time.time()-(directory/'job.json').stat().st_mtime
        if age>15 and pid and not _pid_running(pid):
            state.update(status='failed',phase='failed',message='后台分割进程已退出，请查看任务记录后重新启动。',updated_utc=now())
            write_json(directory/'job.json',state)
        elif age>60 and not pid:
            state.update(status='failed',phase='failed',message='任务未能启动，请重新提交。',updated_utc=now())
            write_json(directory/'job.json',state)
    return state


def list_jobs(root=None):
    folder=Path(root) if root else RESULTS_ROOT
    if not folder.exists(): return []
    rows=[]
    paths=list(folder.glob('*/job.json'))
    paths.extend(path for path in folder.glob('*/logs/run.json') if not (path.parent.parent/'job.json').exists())
    for path in sorted(paths,key=lambda p:p.stat().st_mtime,reverse=True):
        try:
            directory=path.parent if path.name=='job.json' else path.parent.parent
            row=read_job(directory);row['job_dir']=str(directory);rows.append(row)
        except (OSError,ValueError,KeyError): continue
    return rows


def launch_job(request,results_root=None):
    metadata=request.validate()
    if request.mode=='vlm' and request.user_instruction:
        from .audit import sanitize
        request=replace(request,user_instruction=sanitize(request.user_instruction,request.resolve_models().secrets))
    fingerprint=configuration_fingerprint(request)
    root=Path(results_root) if results_root else RESULTS_ROOT
    root.mkdir(parents=True,exist_ok=True)
    lock=root/'.launch.lock'
    try:
        handle=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        if time.time()-lock.stat().st_mtime>30:
            lock.unlink()
            return launch_job(request,root)
        raise ValueError('另一个分割任务正在提交，请稍后重试。') from None
    os.close(handle)
    try:
        if any(j['status'] not in TERMINAL for j in list_jobs(root)):
            raise ValueError('已有分割任务运行中，请先等待当前任务完成。')
        ident=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]
        directory=root/ident;directory.mkdir()
        payload=asdict(request)
        payload['ct']=str(Path(request.ct).resolve())
        if request.config_file: payload['config_file']=str(Path(request.config_file).resolve())
        if request.selection_file: payload['selection_file']=str(Path(request.selection_file).resolve())
        if request.workflow_file: payload['workflow_file']=str(Path(request.workflow_file).resolve())
        if request.ground_truth_file: payload['ground_truth_file']=str(Path(request.ground_truth_file).resolve())
        from .model_plan import normalize_overrides
        payload['role_models']=normalize_overrides(request.role_models) or None
        write_json(directory/'request.json',payload)
        write_json(directory/'job.json',dict(id=ident,status='queued',phase='queued',progress=0,
            message='分割任务已提交，正在启动后台进程。',created_utc=now(),updated_utc=now(),
            pid=None,api=metadata,request=payload,result_dir=None,batch_dir=None))
        state=read_job(directory,reconcile=False)
        state['configuration_sha256']=fingerprint
        write_json(directory/'job.json',state)
        try:
            with (directory/'worker.log').open('ab') as log:
                process=subprocess.Popen([sys.executable,'-m','sinus_vlm.worker','--job',str(directory)],
                    cwd=str(PROJECT_ROOT),stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0) if os.name=='nt' else 0)
            write_json(directory/'launch.json',dict(pid=process.pid,launched_utc=now()))
        except Exception:
            state=read_job(directory,reconcile=False)
            state.update(status='failed',phase='failed',message='无法启动后台进程，请检查 Python 环境。',updated_utc=now())
            write_json(directory/'job.json',state)
            raise RuntimeError('无法启动后台分割进程。') from None
        return directory
    finally:
        if lock.exists(): lock.unlink()
