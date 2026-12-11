"""Stable CLI/batch-facing facade for the reusable segmentation service."""
from .domain import RunOptions
from .engine import SegmentationService, write_json


def run(ct, output, mode='vlm', threshold=-300, opening_mm=3.0, selection_file=None,
        allow_upload=False, intensity_offset=0, config_file=None, *, progress_callback=None,
        api_config=None, workflow_file=None, role_models=None, candidate_method='watershed', doctor_id=None,
        user_instruction=''):
    """Run segmentation with the original API plus an optional progress observer.

    ``progress_callback(snapshot)`` receives the same safe dictionary persisted in
    status.json: status/phase, progress in [0, 1], message and updated_utc. Its
    failures do not interrupt the run. The returned report retains its existing
    ``status='unreviewed'`` quality label; execution completion is in status.json.

    ``role_models`` optionally maps agent role IDs (``identifier``, workflow agent
    IDs, ``anatomy_review``) to local API JSON files; see :mod:`model_plan`.
    """
    options = RunOptions(ct=ct, output=output, mode=mode, threshold=threshold,
                         opening_mm=opening_mm, selection_file=selection_file,
                         allow_upload=allow_upload, intensity_offset=intensity_offset,
                         config_file=config_file, workflow_file=workflow_file,
                         role_models=role_models or (), candidate_method=candidate_method, doctor_id=doctor_id,
                         user_instruction=user_instruction)
    return SegmentationService().run(options, progress_callback, api_config=api_config)
