"""Nasal cavity: registered as a LIMIT of the current operators, not as a working task.

The nasal passages are thin and have no wall towards the pharynx, the nostrils and the
ostia, so "choose among basins" does not contain them: on 3 NasalSeg scans the best
possible choice among the options (mode='oracle') reaches Dice 0.54-0.71 and the
default 0.29-0.50. It is kept to reproduce that ceiling; the working instance, built
from anchors, a residual region, plane options and blob exclusion, is ``nasal_airway``.
"""
from ..spec import Prior, Proposer, Target, TaskSpec, Window


def _side(name, label, gt_label, feature):
    return Target(
        name=name, label=label, gt_label=gt_label, structure=f'nasal_cavity_{name}', max_parts=12,
        description=f'the air of the PATIENT {name.upper()} nasal cavity (common, inferior, middle and superior '
                    'meatus) between the septum and the lateral nasal wall, from the nostril to the choana.',
        prior=Prior(gates={feature: (0.0, 22.0), 'volume_ml': (0.05, None)}, veto={feature: (0.0, None)},
                    score={'log_volume': 1.0}))


SPEC = TaskSpec(
    name='nasal_cavity',
    title='CT nasal cavity (ceiling measurement only)',
    material='air region',
    targets=(_side('left', 1, 4, 'left_mm'), _side('right', 2, 3, 'right_mm')),
    window=Window(-1200.0, -300.0),
    proposer=Proposer(operator='basins', grid_mm=0.6, core_mm=2.0, merge_ratio=0.8, min_ml=0.05, max_ml=150.0,
                      min_extent_mm=2.0, exterior='envelope', max_candidates=60),
    exclude=('maxillary sinus', 'ethmoid cells', 'sphenoid sinus', 'frontal sinus', 'pharynx', 'oral cavity',
             'air outside the head'),
    primary_plane='coronal',
    view_note='Coronal landmarks: septum in the midline, turbinates on the lateral wall, hard palate below.',
    notes='NOT a working task: it measures why basins are the wrong options for this structure. Option-set ceiling '
          'on 3 NasalSeg scans: Dice 0.54-0.71 (oracle), default 0.29-0.50. The working instance is "nasal_airway".')

TASKS = [SPEC]
