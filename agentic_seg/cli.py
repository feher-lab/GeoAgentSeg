"""Command line: python -m agentic_seg {list,datasets,download,describe,run,evaluate,demo}"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import os as _os
DATA_ROOT = _os.environ.get('VLMSEG_DATA', 'data')


def _list(args):
    from .registry import list_tasks
    for task in list_tasks():
        spec = task.spec
        print(f'{spec.name}\n    {spec.title}\n    targets: ' + ', '.join(t.name for t in spec.targets)
              + f'\n    options: {spec.proposer.operator} of {spec.material}, window [{spec.window.low:g}, {spec.window.high:g})'
              + (f'\n    note: {spec.notes}' if spec.notes else ''))
    return 0


def _datasets(args):
    from .datasets import DATASETS, check_datasets
    if args.check:
        names = [n.strip() for n in args.only.split(',')] if args.only else None
        report = check_datasets(args.base, names)
        if args.save:
            Path(args.save).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
            print('written to', Path(args.save).resolve())
        return 0 if all('error' not in row for row in report.values()) else 1
    for spec in DATASETS.values():
        print(f'{spec.name}\n    {spec.title}\n    {spec.modality}, layout: {spec.layout}, folder: '
              f'{spec.folder or spec.name}\n    structures: ' + ', '.join(spec.labels)
              + (f'\n    licence: {spec.license}' if spec.license else '') + (f'\n    {spec.url}' if spec.url else '')
              + (f'\n    note: {spec.notes}' if spec.notes else ''))
    print('\nMore public datasets and how well they fit: docs/DATASETS.md')
    return 0


def _describe(args):
    from .registry import get_task
    text = json.dumps(get_task(args.task).spec.to_dict(), ensure_ascii=False, indent=2)
    if args.save:
        path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + '\n', encoding='utf-8')
        print('written to', path.resolve(), '- change "name" before using it as a new task')
    else:
        print(text)
    return 0


def _run(args):
    from .pipeline import run_task
    image = args.ct
    if args.modality or args.pixel_mm:
        from .imaging import ImageSource
        from .registry import get_task
        image = ImageSource(Path(args.ct), args.modality or get_task(args.task).spec.modality, spacing_mm=args.pixel_mm)
    report = run_task(args.task, image, args.out, mode=args.mode, model_config=args.model,
                      allow_upload=args.allow_upload, reference=args.reference, labels=args.labels,
                      intensity_offset=args.intensity_offset, save_views=args.save_views, seed=args.seed)
    if 'targets' in report:
        for name, row in report['targets'].items():
            metric = (report.get('metrics') or {}).get(name)
            print(f"{name}: {row['volume_ml']} mL, options {row['selected_options']}"
                  + (f", Dice {metric['dice']}" if metric else ''))
        for warning in report.get('warnings', []):
            print('warning:', warning)
    print('written to', Path(args.out).resolve())
    return 0


def _evaluate(args):
    from .evaluate import evaluate
    summary = evaluate(args.task, args.dataset, args.out, modes=tuple(args.modes.split(',')), limit=args.limit,
                       cases=args.cases.split(',') if args.cases else None, model_config=args.model,
                       exclude=args.exclude.split(',') if args.exclude else None, random_repeats=args.random_repeats,
                       allow_upload=args.allow_upload, labels=args.labels, kind=args.dataset_kind)
    print((Path(args.out) / 'summary.md').read_text(encoding='utf-8'))
    return 0 if summary else 1


def _suite(args):
    from .suite import compare, run_suite
    if args.compare:
        path = compare([s for s in args.compare.split(',') if s], args.out)
        print(Path(path).read_text(encoding='utf-8'))
        return 0
    modes = tuple(args.modes.split(','))
    if any(m in ('vlm', 'vlm_blind') for m in modes) and not args.dry_run and not args.model:
        print('Modes vlm / vlm_blind need --model.')
        return 2
    result = run_suite(args.base, args.out, n=args.n, modes=modes, only=args.only, skip=args.skip,
                       model_config=args.model, allow_upload=args.allow_upload, random_repeats=args.random_repeats,
                       dry_run=args.dry_run, reuse_from=args.reuse_from)
    if not args.dry_run:
        print((Path(args.out) / 'suite_summary.md').read_text(encoding='utf-8'))
    return 0 if result else 1


def _demo(args):
    """Every built-in task that has a phantom, in default and oracle mode."""
    from .phantoms import PHANTOMS, save_phantom
    from .pipeline import run_task
    out = Path(args.out)
    print('Synthetic phantoms: geometry checks of the machinery, not accuracy on patients.\n')
    print(f"{'task':28}{'target':14}{'default':>9}{'oracle':>9}")
    for task, (name, make, options) in PHANTOMS.items():
        image, label = save_phantom(out / 'phantoms', name, *make(**options))
        scores = {}
        for mode in ('default', 'oracle'):
            report = run_task(task, image, out / task / mode, mode=mode, reference=label, save_views=mode == 'default')
            for target, metric in report['metrics'].items():
                scores.setdefault(target, {})[mode] = metric['dice']
        for target, row in scores.items():
            print(f"{task:28}{target:14}{row['default'] if row['default'] is not None else float('nan'):>9.3f}"
                  f"{row['oracle'] if row['oracle'] is not None else float('nan'):>9.3f}")
    print('\nMasks, candidate sheets and decision records are in', out.resolve())
    return 0


def _download(args):
    from .download import DownloadError, describe_catalog, download
    if args.list:
        describe_catalog()
        return 0
    split = lambda text: [part.strip() for part in text.split(',') if part.strip()] if text else None
    try:
        results = download(args.out, split(args.only), split(args.skip), everything=args.all, all_open=args.all_open,
                           extract=not args.no_extract, remove_archives=args.remove_archives, yes=args.yes,
                           dry_run=args.dry_run)
    except DownloadError as problem:
        print('error:', problem, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('\nInterrupted. Start the same command again: finished files are kept and the current one resumes.')
        return 130
    return 1 if any(str(result).startswith('failed') for result in results.values()) else 0


def build_parser():
    parser = argparse.ArgumentParser(prog='agentic_seg', description='Segmentation by agentic selection: generic layer.')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help='registered tasks').set_defaults(run=_list)
    p = sub.add_parser('datasets', help='dataset descriptions the evaluation understands; --check reads one case of each')
    p.add_argument('--check', action='store_true', help='load the first case of every dataset found under --base')
    p.add_argument('--base', default=DATA_ROOT, help='folder with the downloaded datasets (default: $VLMSEG_DATA, else ./data)')
    p.add_argument('--only', help='comma list of dataset names to check')
    p.add_argument('--save', help='also write the check as JSON to this file')
    p.set_defaults(run=_datasets)
    p = sub.add_parser('describe', help='print a task spec as JSON (a starting point for a new task file)')
    p.add_argument('--task', required=True)
    p.add_argument('--save', help='write the JSON to this file (UTF-8) instead of printing it')
    p.set_defaults(run=_describe)

    def common(p):
        p.add_argument('--task', required=True, help='task name or path of a task JSON')
        p.add_argument('--out', required=True)
        p.add_argument('--model', help='model JSON (as in the models folder); needed for mode vlm')
        p.add_argument('--allow-upload', action='store_true', help='consent to send candidate images to the model server')
        p.add_argument('--labels', help="reference values per target, e.g. 'left=4,right=3' (default: from the task)")

    p = sub.add_parser('run', help='one scan')
    common(p)
    p.add_argument('--ct', required=True, help='image: NIfTI, NRRD, MetaImage, a DICOM folder or a picture')
    p.add_argument('--modality', choices=('CT', 'CBCT', 'MR', 'US', 'XR'),
                   help='modality of the image (default: the task\'s)')
    p.add_argument('--pixel-mm', type=float, help='pixel size of a picture without one (PNG, ...)')
    p.add_argument('--mode', default='default', choices=('default', 'vlm', 'oracle', 'random', 'vlm_blind'))
    p.add_argument('--seed', type=int, default=0, help='random generator seed for mode random')
    p.add_argument('--reference', help='label file for scoring / oracle mode')
    p.add_argument('--intensity-offset', type=float, default=0.0)
    p.add_argument('--save-views', action='store_true', help='also write candidate sheets in default mode')
    p.set_defaults(run=_run)
    p = sub.add_parser('evaluate', help='a dataset folder with images/ and labels/')
    common(p)
    p.add_argument('--dataset', required=True)
    p.add_argument('--dataset-kind', help='registered dataset description (see "datasets"); default: detected')
    p.add_argument('--modes', default='default,oracle', help='comma list of default, oracle, vlm, random, vlm_blind')
    p.add_argument('--random-repeats', type=int, default=5, help='repeats of mode random (different seeds)')
    p.add_argument('--exclude', help='comma list of case names to leave out (e.g. the cases the rules were tuned on)')
    p.add_argument('--limit', type=int, help='first N cases only')
    p.add_argument('--cases', help='comma list of case names')
    p.set_defaults(run=_evaluate)
    p = sub.add_parser('suite', help='every task on its dataset (see agentic_seg/suite.py), one summary table')
    p.add_argument('--base', default=DATA_ROOT, help='folder with the downloaded datasets (default: $VLMSEG_DATA, else ./data)')
    p.add_argument('--out', default=r'benchmarks\suite')
    p.add_argument('--n', type=int, default=20, help='test cases per task, spread evenly over the dataset (default 20)')
    p.add_argument('--modes', default='random,default,oracle,vlm,vlm_blind')
    p.add_argument('--random-repeats', type=int, default=5)
    p.add_argument('--only', help='comma list of tasks, datasets or task@dataset')
    p.add_argument('--skip', help='comma list of tasks, datasets or task@dataset to leave out')
    p.add_argument('--model', help='model JSON; needed for vlm / vlm_blind')
    p.add_argument('--allow-upload', action='store_true', help='consent to send candidate images to the model server')
    p.add_argument('--dry-run', action='store_true', help='list the tasks and the number of test cases, run nothing')
    p.add_argument('--reuse-from', help='suite folder whose random / default / oracle runs are copied, not recomputed')
    p.add_argument('--compare', help='comma list of suite folders (one per model): write one table to --out and stop')
    p.set_defaults(run=_suite)
    p = sub.add_parser('download', help='download the public datasets that need no registration (Zenodo)')
    p.add_argument('--out', default=DATA_ROOT, help='target folder (default: $VLMSEG_DATA, else ./data)')
    p.add_argument('--list', action='store_true', help='show the catalogue and stop')
    p.add_argument('--only', help='comma list of catalogue names')
    p.add_argument('--skip', help='comma list of catalogue names to leave out')
    p.add_argument('--all', action='store_true', help='also the entries that are not in the default set')
    p.add_argument('--all-open', action='store_true',
                   help='every entry that is open access and downloadable by script, without extra conditions')
    p.add_argument('--yes', action='store_true', help='do not ask before starting')
    p.add_argument('--dry-run', action='store_true', help='show the plan and the space check, download nothing')
    p.add_argument('--no-extract', action='store_true', help='keep the zip files as they are')
    p.add_argument('--remove-archives', action='store_true', help='delete each zip after it has been extracted')
    p.set_defaults(run=_download)
    p = sub.add_parser('demo', help='run the built-in tasks on synthetic phantoms')
    p.add_argument('--out', default='results/agentic_seg_demo'); p.set_defaults(run=_demo)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except ValueError as error:
        print('error:', error, file=sys.stderr)
        return 2
    except ModuleNotFoundError as error:
        if error.name != 'sinus_vlm' and not str(error.name or '').startswith('sinus_vlm.'):
            raise
        from ._sinus import HELP
        print('error:', HELP, file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
