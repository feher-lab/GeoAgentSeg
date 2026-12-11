"""Maxillary sinus air space, written as a declarative spec.

This is the selection stage of the sinus pipeline expressed in the generic layer:
same intensity window, same watershed scale and the same position prior as
``sinus_vlm.core`` / ``sinus_vlm.completion``. It has none of the sinus-specific
later stages (lobe pruning, ostium gate, boundary agents, review) and none of the
rescue logic for defaced scans; the complete, validated pipeline is the task
``maxillary_sinus`` (``agentic_seg.instances.maxillary_sinus``).
"""
from ..spec import Prior, Proposer, Target, TaskSpec, Window


def _side(name, label, gt_label, feature, other):
    return Target(
        name=name, label=label, gt_label=gt_label, structure=f'maxillary_sinus_{name}',
        description=f'the aerated lumen of the PATIENT {name.upper()} maxillary sinus: the large air cavity below the '
                    'orbit floor, lateral to the nasal cavity and above the alveolar process.',
        prior=Prior(gates={feature: (10.0, None), 'volume_ml': (0.5, None)}, veto={feature: (0.0, None)},
                    score={'log_volume': 1.0, 'lateral_mm': 0.06}, mirror_of=other, max_mirror_mm=20.0))


SPEC = TaskSpec(
    name='maxillary_sinus_generic',
    title='CT maxillary sinus air space (selection stage only)',
    material='air cavity',
    targets=(_side('left', 1, 2, 'left_mm', 'right'), _side('right', 2, 1, 'right_mm', 'left')),
    window=Window(-1200.0, -300.0),
    proposer=Proposer(operator='basins', grid_mm=1.0, core_mm=4.0, merge_ratio=0.8, min_ml=0.3, max_ml=60.0,
                      exterior='side_contact', edge_trim_hu=-500.0),
    exclude=('nasal airway', 'ethmoid cells', 'sphenoid sinus', 'frontal sinus', 'mastoid cells', 'orbit',
             'pharynx', 'air outside the head'),
    primary_plane='coronal',
    view_note='Coronal landmarks: orbit floor above, nasal cavity medially, alveolar process / hard palate below, '
              'zygoma laterally.',
    notes='Generic re-statement of the sinus selection stage; reference labels are the NasalSeg values '
          '(2 = patient left, 1 = patient right). Use the task "maxillary_sinus" for the full pipeline.')

TASKS = [SPEC]
