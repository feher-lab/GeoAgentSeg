"""Fast, local-only checks for the UI and job boundary; never calls a model."""
from pathlib import Path

import nibabel as nib
import numpy as np


def inspect_ct_header(path):
    from .ct_io import is_supported,load_image
    path=Path(path)
    if not path.is_file():
        raise ValueError('CT 文件不存在，请选择本地 .nii、.nii.gz 或 .nrrd 文件。')
    if not is_supported(path):
        raise ValueError('CT 格式须为 NIfTI（.nii / .nii.gz）或 NRRD（.nrrd）。')
    try:
        image=load_image(path)
    except ValueError as error:
        raise ValueError(f'CT 文件无法读取：{error}') from None
    except (OSError,EOFError,nib.filebasedimages.ImageFileError):
        raise ValueError('CT 文件无法读取，请确认文件完整且为 NIfTI 或 NRRD 格式。') from None
    if len(image.shape)!=3 and not (len(image.shape)==4 and image.shape[3]==1):
        raise ValueError('CT 必须是三维影像，或第 4 维为 1 的单帧影像。')
    if any(size<1 for size in image.shape[:3]):
        raise ValueError('CT 空间尺寸无效。')
    if (not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3,:3]))<1e-9):
        raise ValueError('CT 空间矩阵无效，请检查原始影像。')
    if image.header.get_xyzt_units()[0]!='mm':
        raise ValueError('CT 必须明确记录毫米（mm）空间单位。')
    return dict(shape=list(image.shape[:3]),spacing_mm=nib.affines.voxel_sizes(image.affine).tolist(),
                bytes=path.stat().st_size)


def assess_readiness(request,*,configuration_ready=True,busy=False,configuration_message=None):
    """Return human-readable checks with no credentials or full CT allocation."""
    from .workflow import load_workflow
    from .model_plan import describe_plan
    checks=[]
    def check(name,label,operation):
        try:
            detail=operation()
            checks.append(dict(id=name,label=label,ok=True,detail=detail or '已就绪'))
        except (OSError,ValueError,TypeError) as error:
            checks.append(dict(id=name,label=label,ok=False,detail=str(error)))
    def ct():
        info=inspect_ct_header(request.ct)
        return ' × '.join(str(size) for size in info['shape'])+'，空间单位 mm'
    check('ct','CT 文件',ct)
    workflow=None
    try:
        workflow=load_workflow(request.workflow_file)
        checks.append(dict(id='workflow',label='Agent 工作流',ok=True,
            detail=f'{workflow.expected_api_calls} 次模型调用 / 完整分割' if request.mode=='vlm' else '仅准备候选，不调用模型'))
    except (OSError,ValueError) as error:
        checks.append(dict(id='workflow',label='Agent 工作流',ok=False,detail=str(error)))
    if request.mode=='vlm':
        if not configuration_ready:
            checks.append(dict(id='api',label='公司、模型与 key',ok=False,
                detail=configuration_message or '先保存当前公司的模型和 key 配置。'))
        else:
            def api():
                models=request.resolve_models()
                return describe_plan(models.summary())+'；本地配置有效，网络/额度由实际请求确认'
            check('api','公司、模型与 key',api)
        checks.append(dict(id='consent',label='允许发送切片',ok=request.allow_upload,
            detail='已允许发送到所选服务商' if request.allow_upload else '请在分割设置中勾选允许向所选公司发送 CT 切片。'))
    if getattr(request,'ground_truth_file',None):
        def ground_truth():
            gt=request.load_ground_truth()
            sides=gt.label_values
            align='与 CT 网格一致' if gt.checks['label_geometry_matches_ct'] else '头信息与 CT 不一致，按体素索引对齐'
            return (f"患者左 = 标签 {sides['left']}，患者右 = 标签 {sides['right']}；{align}；"
                    f"真值含气比例 {gt.checks['gt_air_fraction']:.2f}" if gt.checks['gt_air_fraction'] is not None
                    else f"患者左 = 标签 {sides['left']}，患者右 = 标签 {sides['right']}；{align}")
        check('ground_truth','真值标签（精度评估）',ground_truth)
    checks.append(dict(id='idle',label='任务状态',ok=not busy,
        detail='当前没有运行中的任务' if not busy else '已有任务运行，完成后可以再次启动。'))
    return dict(ready=all(item['ok'] for item in checks),checks=checks)
