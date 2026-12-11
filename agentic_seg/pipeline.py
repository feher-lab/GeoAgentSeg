"""Run one task on one scan: enumerate options, decide, materialise, bound, record.

The same code path serves every structure. A task that needs tools beyond "choose
among basins, then trim" subclasses :class:`Task` and builds its own steps from
``operators`` and ``ctx.decide`` (see ``tasks/nasal_airway.py``); it inherits the
three modes, the records and the scoring.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import operators, render, scoring
from .decision import MODEL_MODES, MODES, ORACLE_RULE, ApiModel, BlindModel, LevelDecision, SelectionDecision, decide
from .priors import body_frame
from .scan import load_scan
from .spec import PLANES, TaskSpec

LETTERS = 'ABCDEFGH'


class Context:
    """Everything one run shares between its steps."""

    def __init__(self, spec, scan, output, mode='default', model=None, reference=None, save_views=False, rng=None):
        self.spec, self.scan, self.output = spec, scan, Path(output)
        self.mode, self.model = mode, model
        self.rng = rng
        self.reference = reference or {}
        self.frame = body_frame(scan)
        self.render = bool(save_views or mode == 'vlm')
        self.records, self.warnings, self.selected = [], [], {}
        self.source = None                # where reference masks come from (for sub-tasks)
        self.anchors = {}

    def decide(self, decision):
        choice, record = decide(decision, self.mode, self.model, self.rng)
        self.records.append(record)
        return choice

    def reference_dice(self, name, mask):
        truth = self.reference.get(name)
        return None if truth is None else scoring.dice(mask, truth)

    def subtask(self, name):
        """Run another registered task on the same scan and return its label map (an anchor).

        The sub-task shares the mode, the model and the reference source; its decisions are
        recorded with the task name as a prefix and its files go to ``<output>/<name>/``.
        """
        task = resolve_task(name)
        child = Context(task.spec, self.scan, self.output / task.name, self.mode, self.model,
                        self.source.masks(self.scan, task.spec) if self.source is not None else None, self.render, self.rng)
        child.source = self.source
        labelmap = task.segment(child)
        for record in child.records:
            record.step = f'{task.name}/{record.step}'
        self.records += child.records
        self.warnings += [f'{task.name}: {w}' for w in child.warnings]
        self.anchors[task.name] = dict(child.selected)
        return labelmap


class Task:
    """Base class: the standard flow driven entirely by the spec."""

    def __init__(self, spec: TaskSpec):
        self.spec = spec

    @property
    def name(self):
        return self.spec.name

    def segment(self, ctx) -> np.ndarray:
        spec, scan = self.spec, ctx.scan
        labelmap = np.zeros(scan.shape, dtype=np.uint8)
        components, candidates, grid = operators.enumerate_options(scan, spec)
        write_json(ctx.output / 'candidates.json', dict(
            task=spec.name, operator=spec.proposer.operator, grid_spacing_mm=grid.spacing.round(3).tolist(),
            candidates=candidates))
        if not candidates:
            ctx.warnings.append(f'No {spec.material} option was found in this scan; every target is empty.')
            return labelmap
        choice = ctx.decide(self.selection_decision(ctx, components, candidates, grid))
        for target in spec.targets:
            ids = choice.get(target.name)
            if not ids:
                ctx.warnings.append(f'{target.name}: no option was selected (none passes the position limits).')
                continue
            sl, region = operators.materialise(scan, grid, components, candidates, ids, spec.window,
                                               spec.proposer.edge_trim_hu, largest_only=target.max_parts == 1)
            mask = np.zeros(scan.shape, dtype=bool); mask[sl] = region
            mask &= labelmap == 0                      # a voxel belongs to one target only
            if target.trim is not None:
                mask = apply_trim(ctx, target, mask)
            labelmap[mask] = target.label
            ctx.selected[target.name] = ids
        return labelmap

    def selection_decision(self, ctx, components, candidates, grid, name='select'):
        spec = self.spec
        images, supplementary = [], []
        if ctx.render:
            views = ctx.output / 'candidate_views'
            images = render.candidate_sheets(grid, components, candidates, views, PLANES[spec.primary_plane],
                                             spec.display_window)
            if not render.is_picture(grid.data):         # a 2D picture has no other planes to show
                supplementary = render.candidate_sheets(grid, components, candidates, views / 'supplementary',
                                                        window=spec.display_window, triplanar=True)
        overlap = None
        if ctx.reference:
            small = {n: m[::grid.stride[0], ::grid.stride[1], ::grid.stride[2]] for n, m in ctx.reference.items()}
            overlap = lambda target, ids: (scoring.dice(np.isin(components, operators.expand(candidates, ids)), small[target])
                                           if target in small else 0.0)
        return SelectionDecision(spec, candidates, ctx.frame, images, supplementary, overlap, name=name)


def apply_trim(ctx, target, mask):
    """Offer the nested thin-part trims of one target mask as a decision; returns the chosen mask."""
    spec, scan, trim = ctx.spec, ctx.scan, target.trim
    sl, options = operators.thin_trim_options(mask, scan.spacing, trim)
    if not options:
        return mask
    letters = list(LETTERS[:len(options)])
    default = 'keep' if trim.default_index is None else letters[min(trim.default_index, len(options) - 1)]
    table = [dict(option='keep', removes_fraction=0.0)] + [
        dict(option=letter, opening_radius_mm=o['radius_mm'], removes_fraction=o['removed_fraction'])
        for letter, o in zip(letters, options)]
    results = {'keep': mask}
    for letter, option in zip(letters, options):
        trimmed = np.zeros_like(mask); trimmed[sl] = option['mask']
        results[letter] = trimmed
    scores = {k: ctx.reference_dice(target.name, m) for k, m in results.items()} if target.name in ctx.reference else None
    images = []
    if ctx.render:
        bands = np.zeros(mask[sl].shape, dtype=np.uint8); previous = mask[sl]
        for k, option in enumerate(options, start=1):
            bands[previous & ~option['mask']] = k; previous = option['mask']
        path = render.band_sheet(scan.data[sl], scan.spacing, options[-1]['mask'], bands, letters,
                                 ctx.output / 'option_views' / f'trim_{target.name}.png', PLANES[spec.primary_plane],
                                 spec.display_window, title=f'{target.name}: nested trims of thin extensions')
        images = [path] if path else []
    question = ('The tool can remove thin extensions of the mask: with an option, channels narrower than about twice '
                'its opening radius are cut, together with whatever lies behind them. The main lumen is always kept.')
    subject = f'where the mask of "{target.name}" ({target.description}) should end'
    choice = ctx.decide(LevelDecision(spec, subject, ['keep'] + letters, default, question, table, images, scores,
                                      name=f'trim_{target.name}'))
    return results[choice]


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default), encoding='utf-8')


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def resolve_task(task):
    if isinstance(task, Task):
        return task
    if isinstance(task, TaskSpec):
        return Task(task)
    from .registry import get_task
    return get_task(task)


def run_task(task, ct, output, *, mode='default', model=None, model_config=None, allow_upload=False,
             reference=None, labels=None, intensity_offset=0.0, save_views=False, seed=0):
    """Segment one scan with one task and write mask, records and report into ``output``.

    mode='default'  no model: every decision takes its rule-based default (no cost, no upload).
    mode='vlm'      a model chooses; needs ``model`` (a callable) or ``model_config`` (path of a
                    model JSON as used by the sinus pipeline) and ``allow_upload=True``, because
                    candidate images are sent to the configured server.
    mode='oracle'   the option that best matches ``reference`` is taken at every decision:
                    the ceiling of the option sets, not a method.
    mode='random'   a random option at every decision (``seed``), then the controller checks:
                    the floor of the option sets, the baseline a model has to beat.
    mode='vlm_blind' as 'vlm', but no image is sent (control: does the model use the images?).
    ``reference`` is a label file (``labels`` maps targets to its values: 'left=4,right=3') or a
    ``datasets.Reference`` (what ``evaluate`` passes for every dataset layout).
    Returns the report (also written as report.json).
    """
    task = resolve_task(task)
    spec = task.spec
    if mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}.')
    if getattr(task, 'legacy', False):
        return task.run(ct, output, mode=mode, model_config=model_config, allow_upload=allow_upload,
                        intensity_offset=intensity_offset)
    journal = None
    if mode in MODEL_MODES:
        if not allow_upload:
            raise ValueError(f'mode="{mode}" sends the decision (and in mode vlm candidate images) to the configured model server; '
                             'pass allow_upload=True (--allow-upload) explicitly.')
        if model is None:
            if model_config is None:
                raise ValueError(f'mode="{mode}" needs a model: pass model_config (path of a model JSON).')
            from sinus_vlm.config import load_api_config
            config = load_api_config(model_config)
            model = ApiModel(config)
            from sinus_vlm.audit import RunAudit
            Path(output).mkdir(parents=True, exist_ok=True)
            journal = RunAudit(output, secrets=(config.api_key,), run_metadata=dict(
                operation='agentic_seg', task=spec.name, provider=config.provider, model=config.model))
    if mode == 'vlm_blind':
        model = BlindModel(model)
    if mode == 'oracle' and reference is None:
        raise ValueError('mode="oracle" needs a reference label file.')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    from .imaging import ImageSource
    # a dataset's ImageSource carries its own modality; a plain path takes the task's
    scan = load_scan(ct, spec.window, intensity_offset, modality=None if isinstance(ct, ImageSource) else spec.modality)
    source = None
    if reference is not None:
        from .datasets import Reference, parse_overrides
        source = reference if isinstance(reference, Reference) else \
            Reference(label_file=reference, overrides=parse_overrides(labels))
    truth = source.masks(scan, spec) if source is not None else None
    if mode == 'oracle' and not truth:
        raise ValueError('mode="oracle": the reference has no label for any target of this task.')
    import random
    ctx = Context(spec, scan, output, mode, model, truth, save_views,
                  rng=random.Random(seed) if mode == 'random' else None)
    ctx.source = source
    try:
        if journal is not None:
            with journal.activate():
                labelmap = task.segment(ctx)
            journal.finish('completed')
        else:
            labelmap = task.segment(ctx)
    except BaseException as error:
        if journal is not None:
            journal.finish('failed', error=error)
        raise
    from sinus_vlm.core import save_native_mask
    save_native_mask(scan.volume, labelmap, output / 'mask.nii.gz')
    render.overlay_preview(scan, labelmap, output / 'overlay.png', spec.display_window)
    report = dict(
        framework='agentic_seg', task=spec.name, title=spec.title,
        ct=getattr(ct, 'name', None) or Path(str(ct)).name, modality=scan.modality, mode=mode,
        model=getattr(getattr(model, 'config', None), 'model', None) if mode in MODEL_MODES else None,
        seed=seed if mode == 'random' else None,
        oracle_rule=ORACLE_RULE if mode == 'oracle' else None,
        status='unreviewed', calibration=scan.calibration, frame=ctx.frame.to_dict(),
        targets={t.name: dict(label=t.label, volume_ml=round(float((labelmap == t.label).sum() * scan.voxel_ml), 3),
                              selected_options=ctx.selected.get(t.name, [])) for t in spec.targets},
        decisions=[r.to_dict() for r in ctx.records], warnings=ctx.warnings,
        seconds=round(perf_counter() - started, 2))
    if truth is not None:
        report['metrics'] = scoring.score(labelmap, truth, spec, scan, spec.window)
    write_json(output / 'report.json', report)
    return report
