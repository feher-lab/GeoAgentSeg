"""Chest CT: left lung, right lung and trachea from one set of air basins."""
from ..spec import Prior, Proposer, Target, TaskSpec, Window


def _lung(name, label, feature):
    return Target(
        name=name, label=label, gt_label=label, structure='lung_' + name.split('_')[0], max_parts=6,
        description=f'the aerated PATIENT {name.split("_")[0].upper()} lung. Vessels and fissures can split one lung '
                    'into several candidates: select every candidate that is part of this lung.',
        prior=Prior(gates={feature: (25.0, None), 'volume_ml': (30.0, None)}, veto={feature: (0.0, None)},
                    score={'log_volume': 1.0}))


SPEC = TaskSpec(
    name='chest_lungs_trachea',
    title='Chest CT lungs and trachea',
    material='air region',
    targets=(
        Target(name='trachea', label=3, gt_label=3, structure='trachea', max_parts=2,
               description='the trachea with the start of the main bronchi: a midline air tube running from the top '
                           'of the scan down to the carina.',
               prior=Prior(gates={'lateral_mm': (None, 25.0), 'volume_ml': (3.0, 150.0), 'elongation_z': (1.2, None)},
                           score={'elongation_z': 1.0, 'lateral_mm': -0.1})),
        _lung('left_lung', 1, 'left_mm'), _lung('right_lung', 2, 'right_mm')),
    window=Window(-1200.0, -400.0),
    proposer=Proposer(operator='basins', grid_mm=2.5, core_mm=6.0, merge_ratio=0.8, min_ml=3.0, max_ml=6000.0,
                      min_extent_mm=8.0, exterior='envelope', envelope_close_mm=6.0, max_candidates=40),
    exclude=('air outside the body', 'air in the stomach or bowel', 'the oesophagus'),
    primary_plane='coronal',
    display_window=(-1100.0, 300.0),
    view_note='Coronal landmarks: the trachea is the midline tube that divides at the carina; each lung fills one '
              'side of the chest above the diaphragm.',
    notes='Checked on a synthetic phantom only (python -m agentic_seg demo). No chest CT with labels is on this '
          'computer; position limits and scale need a check on real scans before any use.')

TASKS = [SPEC]
