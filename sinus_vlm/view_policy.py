"""Coronal-first image policy shared by every VLM role.

Each role first receives CORONAL images only (canonical RAS axis 1, posterior to
anterior). Axial and sagittal images are supplementary evidence and are sent in a
second request ONLY when the first answer is uncertain: the model asks for them
(need_other_planes=true), reports low confidence, abstains or answers 'uncertain'.
The escalation decision is deterministic and recorded in every audit.
"""
PRIMARY_PLANE = 'coronal'
CORONAL_AXIS = 1
AXIAL_AXIS = 2
SAGITTAL_AXIS = 0
PLANE_AXES = {'sagittal': 0, 'coronal': 1, 'axial': 2}
AXIS_NAMES = {0: 'Sagittal x', 1: 'Coronal y', 2: 'Axial z'}
CONFIDENCE_FLOOR = 0.6

CORONAL_NOTE = '''VIEW POLICY: images are CORONAL slices (patient L on screen left, superior at top),
ordered posterior to anterior. Judge primarily from coronal anatomy: orbit floor above,
nasal cavity medially, alveolar process/hard palate below, zygoma laterally.
If coronal images are NOT sufficient for a confident answer, set "need_other_planes":
true; axial and sagittal views will then be supplied in a second request.\n'''

ESCALATED_NOTE = '''VIEW POLICY (second look): a coronal-only reading was uncertain. Coronal pages come
first; supplementary pages with axial, coronal and sagittal slices follow. Coronal
anatomy remains primary; use axial/sagittal only to resolve the uncertainty.\n'''


def policy_record(escalated, trigger=None, primary_images=(), supplementary_images=()):
    """Audit block describing which planes the model actually saw."""
    return dict(primary_plane=PRIMARY_PLANE, escalated=bool(escalated), trigger=trigger,
                planes_supplied=['coronal'] + (['axial', 'sagittal'] if escalated else []),
                primary_images=[str(p) for p in primary_images],
                supplementary_images=[str(p) for p in supplementary_images] if escalated else [],
                rule='axial/sagittal only after need_other_planes, confidence < %.1f, abstention or uncertain verdict'
                     % CONFIDENCE_FLOOR)


def selection_trigger(payload, selections):
    """Why an identifier answer needs a second look, or None."""
    if isinstance(payload, dict) and payload.get('need_other_planes') is True:
        return 'model_requested_other_planes'
    if len(selections) < 2:
        return 'side_abstained_on_coronal'
    low = [s['side'] for s in selections if s.get('confidence') is not None and s['confidence'] < CONFIDENCE_FLOOR]
    if low:
        return 'low_confidence:' + ','.join(low)
    return None


def requested_more(payload):
    return isinstance(payload, dict) and payload.get('need_other_planes') is True

