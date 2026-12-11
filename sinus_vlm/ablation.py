"""Ablation study of the agent pipeline with one fixed model (default: gpt-6.1-sol).

    python -m sinus_vlm.ablation --list
    python -m sinus_vlm.ablation --variant no_ostium_agents            # all cases
    python -m sinus_vlm.ablation --variant no_vlm --n 5 --out benchmarks/ablation_sol_pilot
    python -m sinus_vlm.ablation --compare                             # paired table, no model call

Every variant switches ONE part of the frozen pipeline off and runs the normal benchmark on it
(same cases, seed, model JSON and scoring as the main run). The pipeline code is not edited: the
switches are applied in this process only, by replacing one function (or the refinement policy)
with its model-free counterpart, so the full system is exactly the code that produced the main
results. ``full_repeat`` runs the unchanged system again, as the paired reference on the same code
and as a measure of run-to-run variation of the model.

``no_vlm`` switches every model role off at once and blocks the network transport, so it cannot
call a model even by accident; it is the model-free floor (tools + anatomical prior + defaults).
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / 'config' / 'examples' / 'openai-gpt-6.1-sol.json'
MAIN_RUN = ROOT / 'benchmarks' / 'full_all_models' / 'openai-gpt-6.1-sol'
SEED = 20261110
NASAL_LABELS = (3, 4)          # NasalSeg: 3 / 4 = right / left nasal cavity
SOURCE_FILES = ('engine.py', 'sinus_agents.py', 'ostium_agents.py', 'ostium_gate.py', 'lobe_review.py', 'lobes.py',
                'refinement_agents.py', 'completion.py', 'core.py', 'calibration.py', 'vlm.py', 'ablation.py')

VARIANTS = {
    'full_repeat': 'Full system, unchanged (second run: paired reference on the same code; run-to-run variation).',
    'no_identifier': 'Identification agent and its second look off: the anatomical prior places both sides '
                     '(the system then escalates every case to the boundary agents, as it does in production).',
    'no_lobe_agent': 'Lobe review agent off: tool rules only (ambiguous lobes are kept).',
    'no_ostium_agents': 'Ostium locator and boundary critic off: every opening is cut at the default level C (2.0 mm).',
    'ostium_no_critic': 'Boundary critic off: the locator\'s proposal is applied directly '
                        '(low confidence still falls back to the default).',
    'no_refinement': 'Boundary and slice-coordination agents never run (refinement policy "never").',
    'no_final_review': 'Final anatomy review off: the mask is passed on unchanged.',
    'no_vlm': 'Every model role off (identifier, second look, lobe review, ostium agents, refinement, review, '
              'calibration advice): tools + anatomical prior + defaults only. Network transport blocked.',
}
ORDER = tuple(VARIANTS)


# ---------------------------------------------------------------------------------------------
# switches (each replaces one function by its model-free counterpart, in this process only)

def _identifier_off():
    from . import engine

    def select(case, api_config=None):
        return engine.CaseSelection([], dict(ablation='identifier off: the anatomical prior places both sides'))
    engine.select_candidates = select
    engine._second_look = lambda case, selection, api_config, journal: selection


def _lobe_agent_off():
    from . import lobe_review
    original = lobe_review.prune_lobes
    lobe_review.prune_lobes = lambda case, selection, mask, config=None: original(case, selection, mask, None)


def _ostium_agents_off():
    from . import ostium_agents
    original = ostium_agents.gate_ostia
    ostium_agents.gate_ostia = lambda case, selection, mask, config=None: original(case, selection, mask, None)


def _ostium_critic_off():
    from . import ostium_agents
    original = ostium_agents.arbitrate
    ostium_agents.BoundaryCriticAgent.run = lambda self, case, plans, pending, options, config, directory: ({}, None, None)

    def locator_only(answer, verdict, options=None):
        if answer is None:                       # locator failed or did not answer: the normal fallback
            return original(answer, None, options)
        return ostium_agents.locator_index(answer), 'ablation_locator_only'
    ostium_agents.arbitrate = locator_only


def _refinement_off():
    from . import engine
    engine.REFINEMENT_POLICY = 'never'


def _review_off():
    from . import engine, sinus_agents

    def review(case, selection, mask, config):
        sides = [s['side'] for s in selection.selections]
        audit = dict(workflow='ablation_no_final_review', skipped=True, api_calls=0, accepted_sides=sides,
                     confirmed_sides=[], flagged_sides=[], rejected_sides=[], decisions=[],
                     limitations=['Ablation: the final anatomy review was switched off; the mask is passed on unchanged.'])
        selected = engine.CaseSelection([dict(s) for s in selection.selections],
                                        dict(selection.provenance, agent_workflow=audit))
        return selected, mask.copy(), audit
    sinus_agents.review_maxillary_mask = review


def _calibration_advice_off():
    from . import engine
    original = engine.prepare_case
    engine.prepare_case = lambda options, progress=None, advisor_config=None: original(options, progress, None)


def _network_blocked():
    from . import api_clients, vlm

    def blocked(*args, **kwargs):
        raise RuntimeError('ablation no_vlm: a model call was attempted - the variant is invalid.')
    vlm.post_json = blocked
    api_clients.post_json = blocked


SWITCHES = {
    'full_repeat': (),
    'no_identifier': (_identifier_off,),
    'no_lobe_agent': (_lobe_agent_off,),
    'no_ostium_agents': (_ostium_agents_off,),
    'ostium_no_critic': (_ostium_critic_off,),
    'no_refinement': (_refinement_off,),
    'no_final_review': (_review_off,),
    'no_vlm': (_identifier_off, _lobe_agent_off, _ostium_agents_off, _refinement_off, _review_off,
               _calibration_advice_off, _network_blocked),
}


def apply(variant):
    if variant not in SWITCHES:
        raise ValueError(f'unknown variant {variant!r}; choose from: ' + ', '.join(ORDER))
    for switch in SWITCHES[variant]:
        switch()
    return [s.__name__.strip('_') for s in SWITCHES[variant]]


def source_hashes():
    folder = Path(__file__).resolve().parent
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()[:16]
            for name in SOURCE_FILES if (folder / name).exists()}


# ---------------------------------------------------------------------------------------------
# running

def run_variant(variant, *, config=DEFAULT_CONFIG, out=None, dataset=None, count=10 ** 9, cases=None, progress=print):
    from . import benchmark
    base = Path(out) if out else ROOT / 'benchmarks' / 'ablation_sol'
    folder = (base / variant).resolve()
    record_file = folder / 'ablation.json'
    if record_file.exists():
        earlier = json.loads(record_file.read_text(encoding='utf-8'))
        if earlier.get('variant') != variant:
            raise ValueError(f'{folder} holds the variant {earlier.get("variant")!r}, not {variant!r}.')
        if earlier.get('source') != source_hashes():
            progress('note: the pipeline source changed since this variant started; both versions are recorded.')
    switches = apply(variant)
    folder.mkdir(parents=True, exist_ok=True)
    config = Path(config)
    model_folder = folder / config.stem
    model_folder.mkdir(parents=True, exist_ok=True)
    (model_folder / 'method.json').write_text(json.dumps(dict(method=f'{variant}', variant=variant), indent=1),
                                               encoding='utf-8')
    history = []
    if record_file.exists():
        history = json.loads(record_file.read_text(encoding='utf-8')).get('history', [])
    history.append(dict(started=datetime.now().isoformat(timespec='seconds'), source=source_hashes()))
    record_file.write_text(json.dumps(dict(variant=variant, description=VARIANTS[variant], switches=switches,
                                           model_config=str(config), seed=SEED, source=source_hashes(),
                                           history=history), indent=1), encoding='utf-8')
    progress(f'ablation variant {variant}: {VARIANTS[variant]}')
    from . import oplog
    oplog.log('ablation_variant', variant=variant, folder=str(folder))
    return benchmark.run(dataset or ROOT / 'NasalSeg', str(config), folder, count=count, seed=SEED, cases=cases,
                         progress=progress)


# ---------------------------------------------------------------------------------------------
# paired comparison (no model call)

def _final_dice(folder):
    """{(case, side): dice} of the final masks; a missed side counts 0, a failed case is absent."""
    from .benchmark import _finished
    done = _finished(folder)
    rows = list(csv.DictReader((Path(folder) / 'per_case.csv').open(encoding='utf-8-sig')))
    out = {}
    for r in rows:
        if r['stage'] != 'final' or r['side'] not in ('left', 'right') or r['case'] not in done:
            continue
        if str(r.get('small_gt')).lower() == 'true':
            continue
        out[(r['case'], r['side'])] = float(r['dice']) if r.get('dice') not in (None, '', 'None') else 0.0
    return out


LEAK_STAGES = {'pruned': 'agent_refinement/ostium_gate/ungated_mask.nii.gz',      # before the ostium gate
               'gated': 'agent_refinement/ostium_gate/gated_mask.nii.gz',         # after the ostium gate
               'final': 'maxillary_mask.nii.gz'}                                  # after refinement + review


def nasal_leakage(folder, labels, cache=None, mask_file='maxillary_mask.nii.gz'):
    """{case: mL of predicted maxillary sinus inside the reference nasal cavity}."""
    import nibabel as nib
    import numpy as np
    from .ct_io import load_image            # NIfTI or NRRD, read exactly as the Dice scoring reads them

    def array(image):
        data = np.rint(np.asanyarray(image.dataobj)).astype(np.int32)
        return data[..., 0] if data.ndim == 4 and data.shape[3] == 1 else data

    out = {}
    for case, label_path in labels.items():
        mask_path = Path(folder) / case / 'run' / mask_file
        if not mask_path.exists():
            continue
        reference = cache.get(case) if cache is not None else None
        if reference is None:
            image = load_image(label_path)
            reference = (np.isin(array(image), NASAL_LABELS), abs(float(np.linalg.det(image.affine[:3, :3]))))
            if cache is not None:
                cache[case] = reference
        nasal, voxel_mm3 = reference
        pred = array(nib.load(str(mask_path)))
        if pred.shape != nasal.shape:        # same voxel grid as the CT, as in the Dice scoring
            continue
        out[case] = float(np.count_nonzero((pred > 0) & nasal) * voxel_mm3 / 1000)
    return out


def bootstrap_ci(differences_by_case, n=10000, seed=SEED):
    """Mean per-side difference with a 95% CI from resampling CASES (both sides of a case together)."""
    cases = sorted(differences_by_case)
    if not cases:
        return None, None, None
    sums = [sum(differences_by_case[c]) for c in cases]
    counts = [len(differences_by_case[c]) for c in cases]
    mean = sum(sums) / sum(counts)
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        pick = [rng.randrange(len(cases)) for _ in cases]
        means.append(sum(sums[i] for i in pick) / sum(counts[i] for i in pick))
    means.sort()
    return mean, means[int(0.025 * n)], means[int(0.975 * n) - 1]


def wilcoxon_p(differences):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    values = [d for d in differences if abs(d) > 1e-9]
    if len(values) < 6:
        return None
    return float(wilcoxon(values).pvalue)


def methods_for_compare(base, include_main=True):
    base = Path(base)
    found = []
    if include_main and (MAIN_RUN / 'per_case.csv').exists():
        found.append(('full (main run)', MAIN_RUN))
    for variant in ORDER:
        model_folders = [p for p in (base / variant).glob('*') if (p / 'per_case.csv').exists()]
        if model_folders:
            found.append((variant, model_folders[0]))
    return found


def compare(base=None, out=None, dataset=None, *, leakage=True, progress=print):
    """Paired ablation table against ``full_repeat`` (or the main run while it is missing)."""
    from .benchmark import merge, usage_of
    from .evaluation import find_cases
    base = Path(base) if base else ROOT / 'benchmarks' / 'ablation_sol'
    out = Path(out) if out else base / 'comparison'
    methods = methods_for_compare(base)
    if len(methods) < 2:
        raise ValueError(f'Nothing to compare yet in {base}.')
    out.mkdir(parents=True, exist_ok=True)
    merge([str(path) for _, path in methods], out, progress=progress, min_cases=1)   # stage table, timing, tokens
    dice = {name: _final_dice(path) for name, path in methods}
    reference = 'full_repeat' if 'full_repeat' in dice and dice['full_repeat'] else methods[0][0]
    labels = {}
    if leakage:
        labels = {c['case']: c['label'] for c in find_cases(dataset or ROOT / 'NasalSeg', dedupe=False)}
    cache = {}
    leak, staged = {}, {}
    for name, path in methods:
        if leakage:
            progress(f'nasal leakage: {name} ...')
            staged[name] = {stage: nasal_leakage(path, labels, cache, file) for stage, file in LEAK_STAGES.items()}
        leak[name] = staged[name]['final'] if leakage else {}
    rows = []
    for name, path in methods:
        common = sorted(set(dice[name]) & set(dice[reference]))
        by_case = {}
        for key in common:
            by_case.setdefault(key[0], []).append(dice[name][key] - dice[reference][key])
        mean, low, high = bootstrap_ci(by_case) if name != reference else (0.0, 0.0, 0.0)
        flat = [d for values in by_case.values() for d in values]
        cases_done = sorted({c for c, _ in dice[name]})
        use = [usage_of(Path(path) / c / 'run') for c in cases_done]
        leak_cases = sorted(set(leak[name]) & {c for c, _ in common})
        rows.append(dict(
            variant=name, description=VARIANTS.get(name, 'main benchmark run (earlier, same model and cases)'),
            sides=len(common), dice_mean=round(sum(dice[name][k] for k in common) / len(common), 4) if common else None,
            dice_min=round(min(dice[name][k] for k in common), 4) if common else None,
            delta_vs_reference=None if mean is None else round(mean, 4),
            ci_low=None if low is None else round(low, 4), ci_high=None if high is None else round(high, 4),
            wilcoxon_p=None if name == reference else wilcoxon_p(flat),
            sides_worse_0_05=sum(d < -0.05 for d in flat), sides_better_0_05=sum(d > 0.05 for d in flat),
            nasal_leak_ml_total=round(sum(leak[name][c] for c in leak_cases), 1) if leak_cases else None,
            cases_leak_over_0_1_ml=sum(leak[name][c] > 0.1 for c in leak_cases) if leak_cases else None,
            api_calls_per_case=round(sum(u['api_calls'] for u in use) / len(use), 2) if use else None,
            input_tokens=sum(u['input'] for u in use), output_tokens=sum(u['output'] for u in use),
            failed_cases=len({c for c, _ in dice[reference]} - set(cases_done))))
    with (out / 'ablation_table.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    fmt = lambda v, d=3: '—' if v is None else (f'{v:.{d}f}' if isinstance(v, float) else str(v))
    lines = [f'# Ablation (model: {Path(DEFAULT_CONFIG).stem}) - {datetime.now().isoformat(timespec="minutes")}', '',
             f'Reference: **{reference}**. Δ = mean per-side Dice difference to the reference on the sides both '
             'finished (missed side = 0); 95% CI from 10,000 bootstrap resamples of cases; p = Wilcoxon signed-rank '
             'over sides (ties dropped). Nasal leak = predicted maxillary sinus inside the reference nasal cavity '
             '(labels 3/4).', '',
             '| Variant | sides | Dice mean | Dice min | Δ vs ref [95% CI] | p | sides worse >0.05 | better >0.05 | '
             'nasal leak mL (total) | cases leak >0.1 mL | calls / case |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        delta = '(reference)' if r['variant'] == reference else \
            f"{fmt(r['delta_vs_reference'], 4)} [{fmt(r['ci_low'], 4)}, {fmt(r['ci_high'], 4)}]"
        lines.append(f"| {r['variant']} | {r['sides']} | {fmt(r['dice_mean'])} | {fmt(r['dice_min'])} | {delta} | "
                     f"{fmt(r['wilcoxon_p'], 4)} | {r['sides_worse_0_05']} | {r['sides_better_0_05']} | "
                     f"{fmt(r['nasal_leak_ml_total'], 1)} | {fmt(r['cases_leak_over_0_1_ml'])} | {fmt(r['api_calls_per_case'], 1)} |")
    if leakage:
        with (out / 'ablation_leakage_per_case.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['variant', 'case'] + [f'leak_ml_{stage}' for stage in LEAK_STAGES])
            for name, _ in methods:
                for case in sorted(set().union(*staged[name].values())):
                    writer.writerow([name, case] + [round(staged[name][s].get(case, float('nan')), 3) for s in LEAK_STAGES])
        paired = sorted(set.intersection(*[set(staged[name][s]) for name, _ in methods for s in LEAK_STAGES]) or set())
        lines += ['', f'## Nasal leakage within each run, by stage ({len(paired)} cases with every stage mask)', '',
                  'Same run, before and after a step: no run-to-run noise in these differences. '
                  '"pruned" = before the ostium gate, "gated" = after it, "final" = after refinement and review.', '',
                  '| Variant | before gate mL | after gate mL | final mL | cases >0.1 mL (before / after / final) |',
                  '|---|---|---|---|---|']
        for name, _ in methods:
            totals = [sum(staged[name][s][c] for c in paired) for s in LEAK_STAGES]
            counts = [sum(staged[name][s][c] > 0.1 for c in paired) for s in LEAK_STAGES]
            lines.append(f"| {name} | {totals[0]:.1f} | {totals[1]:.1f} | {totals[2]:.1f} | "
                         f"{counts[0]} / {counts[1]} / {counts[2]} |")
    lines += ['', '## What each variant switches off', '']
    lines += [f'- **{name}**: {VARIANTS.get(name, "main benchmark run")}' for name, _ in methods]
    lines += ['', 'Stage-by-stage Dice, timing and tokens of every variant: `benchmark_report.md` in this folder.']
    (out / 'ablation_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    progress(f"Ablation table: {out / 'ablation_table.md'}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description='Ablation of the agent pipeline with one fixed model.')
    parser.add_argument('--variant', choices=ORDER)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--compare', action='store_true', help='paired table over the finished variants (no model call)')
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--dataset', default=str(ROOT / 'NasalSeg'))
    parser.add_argument('--out', help='base folder (default benchmarks/ablation_sol)')
    parser.add_argument('--n', type=int, help='random cases (pilot); default: every case')
    parser.add_argument('--no-leakage', action='store_true', help='--compare without the nasal-leakage measurement')
    args = parser.parse_args(argv)
    if args.list:
        for name in ORDER:
            print(f'{name:18s} {VARIANTS[name]}')
        return 0
    try:
        if args.compare:
            compare(args.out, dataset=args.dataset, leakage=not args.no_leakage)
            return 0
        if not args.variant:
            parser.error('give --variant, --compare or --list')
        run_variant(args.variant, config=args.config, out=args.out, dataset=args.dataset,
                    count=args.n if args.n else 10 ** 9)
    except (OSError, ValueError, RuntimeError) as error:
        print('Ablation stopped: ' + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
