"""The maxillary-sinus pipeline (``sinus_vlm``) as the first instance of the framework.

This is an adapter, not a re-implementation: it calls ``sinus_vlm.pipeline.run`` with
the caller's arguments and returns its report. No stage, prompt, threshold or default
of the validated pipeline is touched, so results stay the ones reported for it.
"""
from dataclasses import replace

from ..pipeline import Task
from ..tasks.maxillary_sinus import SPEC

STAGES = (
    ('enumerate', 'sinus_vlm.core.propose', 'air basins (watershed) + rescue of basins joined to outside air'),
    ('select', 'sinus_vlm.sinus_agents / vlm', 'identifier role: one basin per side, coronal first'),
    ('default / check', 'sinus_vlm.completion', 'position prior: fills a missing side, cross-checks the model'),
    ('bounded edit', 'sinus_vlm.lobes / lobe_review', 'lobe pruning (only removes)'),
    ('bounded edit', 'sinus_vlm.ostium_gate / ostium_agents', 'nested closures A-E at each opening, default C'),
    ('bounded edit', 'sinus_vlm.refinement_agents', 'boundary edits inside a 1 mm shell, 12 % budget'),
    ('review', 'sinus_vlm.sinus_agents', 'independent reviewer: flags, never deletes a side by itself'),
)


class MaxillarySinusInstance(Task):
    legacy = True

    def __init__(self):
        super().__init__(replace(
            SPEC, name='maxillary_sinus', title='CT maxillary sinus air space (complete sinus_vlm pipeline)',
            notes='The validated pipeline, called unchanged. Needs a model (mode vlm); for dataset runs keep '
                  'using python -m sinus_vlm.evaluate and python -m sinus_vlm.benchmark.'))

    def run(self, ct, output, *, mode='vlm', model_config=None, allow_upload=False, intensity_offset=0.0):
        if mode != 'vlm':
            raise ValueError(
                'The complete sinus pipeline runs with a model (mode "vlm"). Its no-model variant is the "no_vlm" '
                'arm of python -m sinus_vlm.ablation; for a quick no-model selection use the task "maxillary_sinus_generic".')
        from sinus_vlm import pipeline
        return pipeline.run(ct, output, mode='vlm', allow_upload=allow_upload, config_file=model_config,
                            intensity_offset=intensity_offset)


INSTANCE = MaxillarySinusInstance()
