"""A dense (bright) target: urinary stones on non-contrast abdominal CT.

Shows that nothing in the engine assumes air: the window is above soft tissue, the
options are connected dense bodies, and a target is a set of them. The skeleton is one
large body and is excluded by size; other calcifications are excluded by position.
"""
from ..spec import Prior, Proposer, Target, TaskSpec, Window


def _side(name, label, feature):
    return Target(
        name=name, label=label, gt_label=label, structure='kidney_stone_' + name.split('_')[0], max_parts=6,
        description=f'stones in the PATIENT {name.split("_")[0].upper()} kidney or ureter: small dense bodies lateral '
                    'to the spine. Select every stone on this side.',
        prior=Prior(gates={feature: (25.0, 110.0), 'ap': (None, 0.6), 'si': (0.2, None), 'volume_ml': (None, 3.0)},
                    veto={feature: (0.0, None)}, score={'mean_hu': 0.001, 'log_volume': 0.1}))


SPEC = TaskSpec(
    name='urinary_stones',
    title='Non-contrast abdominal CT urinary stones',
    material='dense body',
    targets=(_side('left_stones', 1, 'left_mm'), _side('right_stones', 2, 'right_mm')),
    window=Window(250.0, 4000.0),
    proposer=Proposer(operator='components', grid_mm=1.0, min_ml=0.005, max_ml=5.0, min_extent_mm=1.0,
                      exterior='none', max_candidates=40),
    exclude=('vertebrae, ribs and pelvis', 'vascular calcification', 'phleboliths in the pelvis',
             'dense bowel content', 'surgical clips'),
    primary_plane='axial',
    display_window=(-200.0, 600.0),
    view_note='Axial landmarks: the kidneys lie on both sides of the spine in the posterior half of the abdomen; '
              'the ureters run down in front of the psoas muscles.',
    notes='Checked on a synthetic phantom only (python -m agentic_seg demo). Position limits assume a scan that '
          'covers the abdomen from the kidneys to the pelvis; not validated on patient data.')

TASKS = [SPEC]
