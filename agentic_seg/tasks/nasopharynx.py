"""Upper pharyngeal airway (nasopharynx) on CT and on CBCT: one spec, two calibrations."""
from dataclasses import replace

from ..spec import Prior, Proposer, Target, TaskSpec, Trim, Window

_TARGET = Target(
    name='pharynx', label=1, gt_label=5, structure='pharynx',
    description='the air column of the pharynx behind the nasal cavity and soft palate: one midline cavity in the '
                'posterior part of the scan, in front of the cervical spine.',
    prior=Prior(gates={'lateral_mm': (None, 12.0), 'ap': (None, 0.55), 'volume_ml': (1.5, None)},
                score={'log_volume': 1.0, 'lateral_mm': -0.1, 'ap': -2.0}),
    trim=Trim(radii_mm=(2.0, 3.0, 4.0, 5.0, 6.0), default_index=2, shell_mm=1.0, max_remove_fraction=0.7))

CT = TaskSpec(
    name='nasopharynx',
    title='CT nasopharyngeal airway',
    material='air cavity',
    targets=(_TARGET,),
    window=Window(-1200.0, -300.0),
    proposer=Proposer(operator='basins', grid_mm=1.0, core_mm=4.0, merge_ratio=0.8, min_ml=0.5, max_ml=150.0,
                      exterior='envelope', envelope_close_mm=4.0, edge_trim_hu=-500.0),
    exclude=('nasal cavity and its meatuses', 'maxillary sinus', 'sphenoid sinus', 'ethmoid cells', 'oral cavity',
             'air outside the head'),
    primary_plane='axial',
    view_note='Axial landmarks: the pharynx is the midline air space in front of the vertebral body and the '
              'prevertebral muscles; the paired nasal passages, separated by the septum, lie in front of it.',
    notes='Parameters set on 3 NasalSeg scans (reference label 5); not validated on the full set.')

CBCT = replace(
    CT, name='pharyngeal_airway_cbct', title='CBCT pharyngeal airway',
    window=Window(-1200.0, -300.0, calibrate='air_tissue'),
    targets=(replace(_TARGET, gt_label=7),),
    notes='Same spec as "nasopharynx" with two-point intensity calibration for CBCT. NOT run on real CBCT yet: '
          'ToothFairy3 is still a zip on this computer. On the unzipped dataset the reference label is looked up by '
          'name ("Pharynx") in dataset.json.')

TASKS = [CT, CBCT]
