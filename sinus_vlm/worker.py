"""Background job entry point; no Streamlit dependency and no credentials in args."""
import argparse
import json
import os
from pathlib import Path
from .jobs import JobRequest,read_job,write_json,now,configuration_fingerprint
from .audit import sanitize


def execute_job(directory):
    directory=Path(directory).resolve()
    state=read_job(directory,reconcile=False)
    request=JobRequest(**json.loads((directory/'request.json').read_text(encoding='utf-8')))
    secret=''
    secrets=[]
    def update(**fields):
        state.update(fields);state['updated_utc']=now()
        safe=sanitize(state,secrets)
        state.clear();state.update(safe)
        write_json(directory/'job.json',state)
        if fields.get('status') in ('completed','completed_with_warnings','failed','abstained'):
            from . import oplog
            report={}
            try: report=json.loads((directory/'result'/'report.json').read_text(encoding='utf-8'))
            except (OSError,ValueError): pass
            oplog.log('segmentation_finished',user=request.doctor_id,job=directory.name,status=fields['status'],
                      ct=Path(str(request.ct)).name,volumes_ml=report.get('volumes_ml'),missing_sides=report.get('missing_sides'),
                      warnings=len(report.get('warnings') or []),message=str(state.get('message') or '')[:300],
                      failed_stage=fields.get('failed_phase'))
    from . import oplog
    oplog.set_user(request.doctor_id)
    try:
        request.validate()
        if state.get('configuration_sha256') and configuration_fingerprint(request)!=state['configuration_sha256']:
            raise ValueError('提交后的模型、key 或工作流配置已改变，请保存并重新提交任务。')
        if request.mode=='vlm':
            models=request.resolve_models()
            secrets.extend(models.secrets)
            secret=models.default.api_key
            if state.get('api') and models.metadata()!=state['api']:
                raise ValueError('提交后模型配置已改变，请重新提交分割任务。')
        update(status='running',phase='loading',pid=os.getpid(),progress=0.01,message='正在读取 CT。')
        if request.repeats>1:
            from .batch import run_batch
            target=directory/'batch'
            def progress(done,total,attempt):
                update(status='running',phase='batch',progress=done/total,
                       message=f"已完成 {done}/{total} 次；本次状态：{attempt['status']}")
            result=run_batch(request.ct,target,config_file=request.config_file,repeats=request.repeats,
                intensity_offset=request.intensity_offset,threshold=request.threshold,opening_mm=request.opening_mm,
                allow_upload=request.allow_upload,progress_callback=progress,workflow_file=request.workflow_file,
                role_models=request.role_models,candidate_method=request.candidate_method,doctor_id=request.doctor_id,
                user_instruction=request.user_instruction)
            good=[a for a in result['attempts'] if a['status']=='success']
            if not good:
                update(status='failed',phase='failed',progress=1,batch_dir=str(target),
                       message=result.get('stop_reason') or '本组测试没有生成有效 mask，请查看报告。')
                return state
            counts=result['counts']
            warnings=counts['success']<request.repeats or counts['partial']>0
            update(status='completed_with_warnings' if warnings else 'completed',phase='completed',progress=1,
                   result_dir=str(target/good[-1]['output_dir']),batch_dir=str(target),message='重复测试已完成，报告和模型已保存。')
        else:
            from .pipeline import run
            target=directory/'result'
            def progress(event):
                update(status='running',phase=event['phase'],progress=event['progress'],message=event['message'])
            report=run(request.ct,target,mode=request.mode,threshold=request.threshold,opening_mm=request.opening_mm,
                selection_file=request.selection_file,allow_upload=request.allow_upload,
                intensity_offset=request.intensity_offset,config_file=request.config_file,progress_callback=progress,
                workflow_file=request.workflow_file,role_models=request.role_models,candidate_method=request.candidate_method,
                doctor_id=request.doctor_id,user_instruction=request.user_instruction)
            warnings=bool(report.get('missing_sides'))
            update(status='completed_with_warnings' if warnings else 'completed',phase='completed',progress=1,
                   result_dir=str(target),message='分割已完成，mask 和三维模型已保存。' if request.mode!='prepare' else '候选已生成，可检查并选择。')
        evaluate_against_ground_truth(request,state,update)
    except Exception as error:
        status_path=directory/'result'/'status.json'
        try: detail=json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
        except (ValueError,OSError): detail={}
        message=sanitize(f'{type(error).__name__}: {error}',secrets or ([secret] if secret else []))
        update(status='abstained' if detail.get('status')=='abstained' else 'failed',phase='failed',
               message=message[:1500],error_type=type(error).__name__,
               http_status=getattr(error,'status_code',None),failed_phase=detail.get('phase'))
        if (directory/'result').is_dir():
            evaluate_against_ground_truth(request,dict(state,result_dir=str(directory/'result')),update)
    # One LLM-readable report with every metric (also for failed/abstained runs).
    from .llm_report import refresh_quietly
    if refresh_quietly(directory,request.doctor_id) is not None:
        update(llm_report='report_for_llm.md')
    return state


def evaluate_against_ground_truth(request,state,update):
    """Optional accuracy vs a GT label file; never changes the run's outcome."""
    if not request.ground_truth_file or not state.get('result_dir'):
        return
    directory=Path(state['result_dir'])
    job_dir=directory.parent if directory.name=='result' else Path(state.get('batch_dir') or directory).parent
    try:
        from .evaluate import score_run_dir
        stages=score_run_dir(directory,request.load_ground_truth())
        write_json(job_dir/'evaluation.json',dict(ground_truth_file=request.ground_truth_file,
            labels=request.ground_truth_labels,result_dir=str(directory),stages=stages))
        update(evaluation='evaluation.json')
    except Exception as error:  # accuracy is an add-on; report, do not fail the run
        update(evaluation_error=f'{type(error).__name__}: {error}'[:500])


def main():
    parser=argparse.ArgumentParser(description='Local segmentation background worker')
    parser.add_argument('--job',required=True)
    args=parser.parse_args()
    state=execute_job(args.job)
    return 0 if state['status'] in ('completed','completed_with_warnings') else 1


if __name__=='__main__':
    raise SystemExit(main())
