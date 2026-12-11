"""Datasets: where the images are, where the reference is, and what its labels mean.

A task names its targets by a dataset-independent structure name ('pharynx',
'lung_left', 'lv_cavity'); a :class:`DatasetSpec` says how one dataset stores that
structure and which modality its images are. Folder layouts:

``images_labels``  ``images/<case>...`` + ``labels/<case>...``, one multi-label file per case
``nnunet``         ``imagesTr/<case>[_0000].nii.gz`` + ``labelsTr/<case>.nii.gz`` (+ ``imagesVa``
                   / ``labelsVa``) + ``dataset.json`` (label names are read from dataset.json)
``case_folders``   ``<case>/ct.nii.gz`` + ``<case>/segmentations/<structure>.nii.gz``,
                   one binary mask per structure (the TotalSegmentator layout)
``custom``         a finder function for everything else (one mask file per structure,
                   DICOM folders with per-slice label pictures, 2D pictures, ...)

``open_dataset(folder)`` recognises the datasets the download script puts into
``<data root>`` by their folder names; ``check_datasets(base)`` loads the first case of
every dataset it finds and prints what it read (shape, spacing, label volumes and the
mean intensity inside each structure), so a wrong reader shows at once.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import lru_cache
import io
import json
from pathlib import Path
import re
from types import SimpleNamespace
import zipfile

import numpy as np

from .imaging import ImageSource, as_source, canonical_labels, read_dicom_series, read_image, read_png_stack

LAYOUTS = ('images_labels', 'nnunet', 'case_folders', 'custom')


def _norm(name):
    return re.sub(r'[^a-z0-9]+', '_', str(name).lower()).strip('_')


# ------------------------------------------------------------------------------ reference

@dataclass(frozen=True)
class LabelPart:
    """One piece of a structure's reference.

    ``source``: a file, an ImageSource, ``'<zip path>::<member>'``, or a callable
    ``scan -> NIfTI image``. ``select``: None (any non-zero value), an int, a tuple of ints,
    or ``('range', low, high)`` (inclusive; e.g. the grey levels of CHAOS MRI labels).
    ``fill``: the file holds an outline (HC18): fill its inside.
    """

    source: object
    select: object = None
    fill: bool = False


def _select(data, select):
    if select is None:
        return data > 0
    if isinstance(select, (list, tuple)) and select and select[0] == 'range':
        return (data >= int(select[1])) & (data <= int(select[2]))
    values = list(select) if isinstance(select, (list, tuple)) else [select]
    return np.isin(data, [int(v) for v in values])


def _read_label_image(source):
    if callable(source):
        return None
    text = str(source.path if isinstance(source, ImageSource) else source)
    if '::' in text:
        archive, member = text.split('::', 1)
        from PIL import Image
        from .imaging import _nifti, _plane_to_volume, _raster_affine
        with zipfile.ZipFile(archive) as bundle:
            plane = np.asarray(Image.open(io.BytesIO(bundle.read(member))).convert('L'))
        return _nifti(_plane_to_volume(plane), _raster_affine(None))
    return read_image(as_source(source))


class Reference:
    """Reference masks of one case, resolved per target when a scan and a task are known."""

    def __init__(self, label_file=None, mask_dir=None, labels=None, names=None, overrides=None, parts=None):
        self.label_file = label_file if isinstance(label_file, ImageSource) else (Path(label_file) if label_file else None)
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.labels = dict(labels or {})        # structure -> value(s) / label name(s) / file stem(s)
        self.names = dict(names or {})          # normalised label name -> value (from dataset.json)
        self.overrides = dict(overrides or {})  # target name -> label value (command line)
        self.parts = dict(parts or {})          # structure -> [LabelPart]
        self._data = None
        self._cache = {}

    @property
    def structures(self):
        """The structure names this reference can give (for checks and listings)."""
        return sorted(set(self.parts) | set(self.labels))

    def _values(self, target):
        if target.name in self.overrides:
            return [int(self.overrides[target.name])]
        entry = self.labels.get(target.structure) if target.structure else None
        if entry is None and target.structure and _norm(target.structure) in self.names:
            entry = target.structure
        if entry is None:
            # The task's own fallback value applies only to a bare label file; with a dataset
            # description, a structure it does not list has no reference.
            known = self.names or self.labels
            return [int(target.gt_label)] if target.gt_label is not None and not known else None
        values = []
        for item in (entry if isinstance(entry, (list, tuple)) else [entry]):
            if isinstance(item, (int, np.integer)):
                values.append(int(item))
            elif _norm(item) in self.names:
                values.append(int(self.names[_norm(item)]))
            else:
                raise ValueError(f'Label name {item!r} is not in dataset.json. Names found: {sorted(self.names)}')
        return values

    def _canonical(self, source, scan):
        return canonical_labels(_read_label_image(source), scan)

    def _part(self, part, scan):
        key = id(part.source) if callable(part.source) else str(getattr(part.source, 'path', part.source))
        if key not in self._cache:
            while len(self._cache) >= 2:                  # keep at most two label grids in memory
                self._cache.pop(next(iter(self._cache)))
            if callable(part.source):
                self._cache[key] = canonical_labels(part.source(scan), scan)
            else:
                path = Path(str(getattr(part.source, 'path', part.source)).split('::')[0])
                if not path.exists():
                    self._cache[key] = None
                else:
                    self._cache[key] = self._canonical(part.source, scan)
        data = self._cache[key]
        if data is None:
            return None
        mask = _select(data, part.select)
        if part.fill:
            from scipy import ndimage as ndi
            if min(mask.shape) == 1:
                axis = int(np.argmin(mask.shape))
                mask = np.expand_dims(ndi.binary_fill_holes(np.squeeze(mask, axis)), axis)
            else:
                mask = ndi.binary_fill_holes(mask)
        return mask

    def masks(self, scan, spec):
        """{target name: boolean mask}; targets this dataset has no reference for are left out."""
        out = {}
        for target in spec.targets:
            if target.structure and target.structure in self.parts and target.name not in self.overrides:
                pieces = [self._part(p, scan) for p in self.parts[target.structure]]
                if pieces and all(p is not None for p in pieces):
                    out[target.name] = np.any(pieces, axis=0)
        remaining = [t for t in spec.targets if t.name not in out
                     and not (t.structure in self.parts and t.name not in self.overrides)]
        if self.mask_dir is not None:
            for target in remaining:
                stems = self.labels.get(target.structure, target.structure) if target.structure else None
                if stems is None:
                    continue
                files = [self.mask_dir / f'{stem}.nii.gz' for stem in (stems if isinstance(stems, (list, tuple)) else [stems])]
                if not all(f.is_file() for f in files):
                    continue
                out[target.name] = np.any([self._canonical(f, scan) > 0 for f in files], axis=0)
            return out
        if self.label_file is None:
            return out
        if self._data is None:
            self._data = self._canonical(self.label_file, scan)
        for target in remaining:
            values = self._values(target)
            if values:
                out[target.name] = np.isin(self._data, values)
        return out


def parse_overrides(text):
    """'left=4,right=3' -> {'left': 4, 'right': 3}"""
    out = {}
    for part in str(text or '').split(','):
        if part.strip():
            name, _, value = part.partition('=')
            out[name.strip()] = int(value)
    return out


# ------------------------------------------------------------------------------ dataset specs

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    layout: str
    # structure name -> label value(s) (multi-label file), label name(s) as written in
    # dataset.json (nnunet), or mask file stem(s) (case_folders). Several entries are united.
    labels: dict = field(default_factory=dict)
    url: str = ''
    license: str = ''
    notes: str = ''
    match: tuple = ()        # lower-case folder names (or fragments) used for auto-detection
    modality: str = 'CT'
    channel: int | None = None       # 4D images: the channel to read
    subdir: tuple = ()       # inner folder(s) holding the data, tried in order
    folder: str = ''         # folder name under <data root> (defaults to the name)
    finder: object = None    # custom layout: function(root, spec, overrides) -> cases
    case_filter: object = None   # optional function(case name) -> bool
    downloaded_by: str = ''  # catalogue entry of agentic_seg.download

    def __post_init__(self):
        if self.layout not in LAYOUTS:
            raise ValueError(f'layout must be one of {LAYOUTS}.')

    def image(self, path):
        """What run_task gets as the image: a plain path for CT files (the unchanged CT
        loader), otherwise an ImageSource that carries the modality and the channel."""
        if self.modality in ('CT', 'CBCT') and self.channel is None:
            return Path(path)
        return ImageSource(Path(path), self.modality, self.channel)


def _cases_nnunet(root, spec, overrides):
    names = _json_label_names(root)
    cases = []
    for split in ('Tr', 'Va'):
        for label in sorted((root / f'labels{split}').glob('*.nii.gz')):
            if label.name.startswith('._'):
                continue
            case = label.name[:-len('.nii.gz')]
            if spec and spec.case_filter and not spec.case_filter(case):
                continue
            image = next((p for p in (root / f'images{split}' / f'{case}_0000.nii.gz',
                                      root / f'images{split}' / f'{case}.nii.gz') if p.is_file()), None)
            if image is not None:
                cases.append(dict(case=case, image=spec.image(image) if spec else image, reference=Reference(
                    label_file=label, labels=spec.labels if spec else {}, names=names, overrides=overrides)))
    return cases


def _cases_case_folders(root, spec, overrides):
    labels = spec.labels if spec else {}
    return [dict(case=folder.name, image=folder / 'ct.nii.gz',
                 reference=Reference(mask_dir=folder / 'segmentations', labels=labels))
            for folder in sorted(d for d in root.iterdir() if d.is_dir() and (d / 'ct.nii.gz').is_file())]


def _cases_images_labels(root, spec, overrides):
    from sinus_vlm.evaluation import find_cases
    labels = spec.labels if spec else {}
    return [dict(case=row['case'], image=row['image'],
                 reference=Reference(label_file=row['label'], labels=labels, overrides=overrides))
            for row in find_cases(root) if not row['duplicate_of']]


# ---- custom finders ---------------------------------------------------------------------

def _parts_from_files(folder, prefix, mapping, suffix):
    return {structure: [LabelPart(folder / f'{prefix}{stem}{suffix}') for stem in
                        (stems if isinstance(stems, (list, tuple)) else [stems])]
            for structure, stems in mapping.items()}


def _find_han_seg(root, spec, overrides):
    cases = []
    for image in sorted(root.glob('set_*/case_*/case_*_IMG_CT.nrrd')):
        case = image.name[:-len('_IMG_CT.nrrd')]
        parts = _parts_from_files(image.parent, f'{case}_OAR_', spec.labels, '.seg.nrrd')
        cases.append(dict(case=case, image=Path(image), reference=Reference(parts=parts, overrides=overrides)))
    return cases


def _find_aeropath(root, spec, overrides):
    cases = []
    for image in sorted(root.glob('*/*_CT_HR.nii.gz'), key=lambda p: int(re.sub(r'\D', '', p.parent.name) or 0)):
        stem = image.name[:-len('.nii.gz')]
        parts = _parts_from_files(image.parent, f'{stem}_label_', spec.labels, '.nii.gz')
        cases.append(dict(case=f'aeropath_{image.parent.name}', image=Path(image),
                          reference=Reference(parts=parts, overrides=overrides)))
    return cases


COVID_RADIOPAEDIA_WINDOW = (-1250.0, 250.0)


def _find_covid(root, spec, overrides):
    images, masks = root / 'COVID-19-CT-Seg_20cases', root / 'Lung_and_Infection_Mask'
    if not images.is_dir() or not masks.is_dir():
        raise ValueError(f'{root}: expected COVID-19-CT-Seg_20cases\\ and Lung_and_Infection_Mask\\. The first download '
                         'unpacked both archives into one folder and the masks overwrote the CT images; download it '
                         'again with:  python -m agentic_seg download --only covid19_ct')
    def image(path):
        # The ten Radiopaedia cases are 8-bit: the lung window [-1250, 250] HU scaled to 0..255
        # (dataset description, Ma et al. 2021); the coronacases are stored in HU.
        if path.name.startswith('radiopaedia'):
            return ImageSource(path, 'CT', value_window=COVID_RADIOPAEDIA_WINDOW,
                               note='8-bit lung window mapped back to HU')
        return path
    return [dict(case=label.name[:-len('.nii.gz')], image=image(images / label.name),
                 reference=Reference(label_file=label, labels=spec.labels, overrides=overrides))
            for label in sorted(masks.glob('*.nii.gz')) if (images / label.name).is_file()]


@lru_cache(maxsize=2)
def _dicom(folder):
    return read_dicom_series(folder)


def _chaos_reference(series, ground, spec, overrides):
    def stack(scan, series=series, ground=ground):
        like = _dicom(str(series))
        return read_png_stack(sorted(Path(ground).glob('*.png')), like, like.dicom_order)
    parts = {structure: [LabelPart(stack, select)] for structure, select in spec.labels.items()}
    return Reference(parts=parts, overrides=overrides)


def _find_chaos(root, spec, overrides):
    kind = spec.name.split('_', 1)[1]                 # ct, t2, t1_in, t1_out
    cases = []
    base = root / ('CT' if kind == 'ct' else 'MR')
    for case in sorted((d for d in base.iterdir() if d.is_dir()), key=lambda d: int(d.name) if d.name.isdigit() else 0):
        if kind == 'ct':
            series, ground = case / 'DICOM_anon', case / 'Ground'
        elif kind == 't2':
            series, ground = case / 'T2SPIR' / 'DICOM_anon', case / 'T2SPIR' / 'Ground'
        else:
            phase = 'InPhase' if kind == 't1_in' else 'OutPhase'
            series, ground = case / 'T1DUAL' / 'DICOM_anon' / phase, case / 'T1DUAL' / 'Ground'
        if series.is_dir() and ground.is_dir():
            image = ImageSource(series, spec.modality)
            cases.append(dict(case=f'{kind}_{case.name}', image=image,
                              reference=_chaos_reference(series, ground, spec, overrides)))
    return cases


def _find_spider(root, spec, overrides):
    sequence = spec.name.split('_', 1)[1]             # t1, t2
    cases = []
    for image in sorted((root / 'images').glob(f'*_{sequence}.mha'), key=lambda p: int(p.name.split('_')[0])):
        label = root / 'masks' / image.name
        if label.is_file():
            parts = {s: [LabelPart(label, sel)] for s, sel in spec.labels.items()}
            cases.append(dict(case=image.name[:-4], image=ImageSource(image, 'MR'),
                              reference=Reference(parts=parts, overrides=overrides)))
    return cases


def _find_psfhs(root, spec, overrides):
    return [dict(case=image.stem, image=ImageSource(image, 'US', colour_planes=True),
                 reference=Reference(label_file=root / 'label_mha' / image.name, labels=spec.labels, overrides=overrides))
            for image in sorted((root / 'image_mha').glob('*.mha')) if (root / 'label_mha' / image.name).is_file()]


def _hc18_pixel_sizes(root):
    for candidate in (root / 'training_set_pixel_size_and_HC.csv', root.parent / 'training_set_pixel_size_and_HC.csv',
                      root.parent / '_download' / 'training_set_pixel_size_and_HC.csv',
                      root / '_download' / 'training_set_pixel_size_and_HC.csv'):
        if candidate.is_file():
            with open(candidate, newline='', encoding='utf-8-sig') as handle:
                return {row['filename']: float(row['pixel size(mm)']) for row in csv.DictReader(handle)}
    return {}


def _find_hc18(root, spec, overrides):
    sizes = _hc18_pixel_sizes(root)
    folder = root / 'training_set' if (root / 'training_set').is_dir() else root
    cases = []
    for image in sorted(folder.glob('*HC.png')):
        outline = image.with_name(image.stem + '_Annotation.png')
        if outline.is_file():
            source = ImageSource(image, 'US', spacing_mm=sizes.get(image.name))
            parts = {'fetal_head': [LabelPart(outline, None, fill=True)]}
            cases.append(dict(case=image.stem, image=source, reference=Reference(parts=parts, overrides=overrides)))
    return cases


def _find_camus(root, spec, overrides):
    cases = []
    for gt in sorted(root.glob('patient*/patient*_*CH_E[DS]_gt.nii.gz')):
        image = gt.with_name(gt.name.replace('_gt.nii.gz', '.nii.gz'))
        if image.is_file():
            cases.append(dict(case=image.name[:-len('.nii.gz')], image=ImageSource(image, 'US'),
                              reference=Reference(label_file=gt, labels=spec.labels, overrides=overrides)))
    return cases


def _find_acdc(root, spec, overrides):
    cases = []
    for split in ('training', 'testing'):
        for patient in sorted((root / split).glob('patient*')):
            info = patient / 'Info.cfg'
            if not info.is_file():
                continue
            phases = dict(line.split(':', 1) for line in info.read_text(encoding='utf-8').splitlines() if ':' in line)
            for phase in ('ED', 'ES'):
                number = int(phases.get(phase, '0').strip() or 0)
                image = patient / f'{patient.name}_frame{number:02d}.nii.gz'
                gt = patient / f'{patient.name}_frame{number:02d}_gt.nii.gz'
                if image.is_file() and gt.is_file():
                    cases.append(dict(case=f'{patient.name}_{phase}', image=ImageSource(image, 'MR'),
                                      reference=Reference(label_file=gt, labels=spec.labels, overrides=overrides)))
    return cases


MONTGOMERY_PIXEL_MM = 0.0875


def _montgomery_extra(root, kind):
    """Heart / clavicle masks of INESC TEC: an unpacked folder or the zip as downloaded."""
    for folder in (root / 'heart_clavicle' / f'masks_{kind}', root / f'masks_{kind}', root.parent / f'masks_{kind}'):
        if folder.is_dir():
            return lambda name: folder / name
    for archive in (root / 'heart_clavicle' / f'masks{kind}.zip', root.parent / 'masksclavicles' / f'masks{kind}.zip',
                    root / f'masks{kind}.zip'):
        if archive.is_file():
            return lambda name: f'{archive}::masks_{kind}/{name}'
    return None


def _find_montgomery(root, spec, overrides):
    heart, clavicles = _montgomery_extra(root, 'heart'), _montgomery_extra(root, 'clavicles')
    cases = []
    for image in sorted((root / 'CXR_png').glob('*.png')):
        left, right = root / 'ManualMask' / 'leftMask' / image.name, root / 'ManualMask' / 'rightMask' / image.name
        # NLM's "leftMask" is the lung on the image's left, i.e. the patient's RIGHT lung (checked on
        # MCUCXR_0001_0: the R marker and the heart mask lie on the other sides)
        parts = {'lung_right': [LabelPart(left)], 'lung_left': [LabelPart(right)],
                 'lungs': [LabelPart(left), LabelPart(right)]}
        if heart is not None:
            parts['heart'] = [LabelPart(heart(image.name))]
        if clavicles is not None:
            parts['clavicles'] = [LabelPart(clavicles(image.name))]
        cases.append(dict(case=image.stem, image=ImageSource(image, 'XR', spacing_mm=MONTGOMERY_PIXEL_MM),
                          reference=Reference(parts=parts, overrides=overrides)))
    return cases


# ---- the registry -----------------------------------------------------------------------

def _msd(name, task, title, labels, modality, channel=None, folder=None, license_='CC BY-SA 4.0'):
    return DatasetSpec(name=name, title=title, layout='nnunet', labels=labels, modality=modality, channel=channel,
                       subdir=(task,), folder=folder or name, match=(name, task.lower()), license=license_,
                       url='http://medicaldecathlon.com', downloaded_by=folder or name)


HAN_SEG_OARS = {
    'oral_cavity': 'Cavity_Oral', 'glottis': 'Glottis', 'supraglottic_larynx': 'Larynx_SG',
    'larynx': ('Glottis', 'Larynx_SG'), 'arytenoid': 'Arytenoid', 'cricopharyngeus': 'Cricopharyngeus',
    'esophagus_cervical': 'Esophagus_S', 'parotid_left': 'Parotid_L', 'parotid_right': 'Parotid_R',
    'submandibular_left': 'Glnd_Submand_L', 'submandibular_right': 'Glnd_Submand_R', 'thyroid': 'Glnd_Thyroid',
    'lacrimal_left': 'Glnd_Lacrimal_L', 'lacrimal_right': 'Glnd_Lacrimal_R', 'buccal_mucosa': 'BuccalMucosa',
    'lips': 'Lips', 'brainstem': 'Brainstem', 'spinal_cord': 'SpinalCord', 'pituitary': 'Pituitary',
    'optic_chiasm': 'OpticChiasm', 'optic_nerve_left': 'OpticNrv_L', 'optic_nerve_right': 'OpticNrv_R',
    'carotid_left': 'A_Carotid_L', 'carotid_right': 'A_Carotid_R', 'cochlea_left': 'Cochlea_L',
    'cochlea_right': 'Cochlea_R', 'eye_anterior_left': 'Eye_AL', 'eye_anterior_right': 'Eye_AR',
    'eye_posterior_left': 'Eye_PL', 'eye_posterior_right': 'Eye_PR', 'mandible': 'Bone_Mandible'}
AMOS_LABELS = {'spleen': 1, 'kidney_right': 2, 'kidney_left': 3, 'gallbladder': 4, 'esophagus': 5, 'liver': 6,
               'stomach': 7, 'aorta': 8, 'inferior_vena_cava': 9, 'pancreas': 10, 'adrenal_right': 11, 'adrenal_left': 12,
               'duodenum': 13, 'bladder': 14, 'prostate_uterus': 15}
TOTALSEGMENTATOR_LABELS = {
    'lung_left': ('lung_upper_lobe_left', 'lung_lower_lobe_left'),
    'lung_right': ('lung_upper_lobe_right', 'lung_middle_lobe_right', 'lung_lower_lobe_right'),
    'trachea': ('trachea',), 'esophagus': ('esophagus',), 'thyroid': ('thyroid_gland',), 'pancreas': ('pancreas',),
    'duodenum': ('duodenum',), 'stomach': ('stomach',), 'small_bowel': ('small_bowel',), 'colon': ('colon',),
    'bladder': ('urinary_bladder',), 'prostate': ('prostate',), 'gallbladder': ('gallbladder',), 'liver': ('liver',),
    'spleen': ('spleen',), 'kidney_left': ('kidney_left',), 'kidney_right': ('kidney_right',), 'heart': ('heart',),
    'aorta': ('aorta',), 'adrenal_left': ('adrenal_gland_left',), 'adrenal_right': ('adrenal_gland_right',),
    'spinal_cord': ('spinal_cord',), 'brain': ('brain',)}

_SPECS = [
    DatasetSpec(
        name='nasalseg', title='NasalSeg (CT, 130 scans)', layout='images_labels',
        labels={'maxillary_sinus_right': 1, 'maxillary_sinus_left': 2, 'nasal_cavity_right': 3,
                'nasal_cavity_left': 4, 'pharynx': 5},
        url='https://zenodo.org/records/13893419', match=('nasalseg',), license='CC BY 4.0',
        notes='Label values checked on P001, P005 and P008 by centroid position. 19 groups of voxel-identical '
              'duplicate scans; they are run once.'),
    DatasetSpec(
        name='toothfairy', title='ToothFairy2 / ToothFairy3 (CBCT)', layout='nnunet', modality='CBCT',
        labels={'pharynx': 'Pharynx', 'maxillary_sinus_left': 'Left Maxillary Sinus',
                'maxillary_sinus_right': 'Right Maxillary Sinus', 'mandible': 'Lower Jawbone', 'maxilla': 'Upper Jawbone'},
        url='https://ditto.ing.unimore.it/toothfairy3', license='CC BY-SA 4.0 (dataset.json of ToothFairy3)',
        match=('toothfairy',), folder='ToothFairy3_v01',
        notes='527 CBCT in ToothFairy3_v01 (prefixes F, P, S = three sources). Label names are looked up in '
              'dataset.json.'),
    DatasetSpec(
        name='totalsegmentator', title='TotalSegmentator CT dataset (v2 small subset 102, v2 1228, v3 1939)',
        layout='case_folders', labels=TOTALSEGMENTATOR_LABELS, url='https://zenodo.org/records/10047263',
        license='CC BY 4.0', match=('totalsegmentator',), folder='totalsegmentator_small',
        downloaded_by='totalsegmentator_small',
        notes='Mask file names checked on the v2 small subset (s0011). One file per structure; several are united.'),
    DatasetSpec(
        name='han_seg', title='HaN-Seg: head and neck CT, 30 organs at risk (42 cases)', layout='custom',
        labels=HAN_SEG_OARS, finder=_find_han_seg, subdir=('HaN-Seg',), match=('han_seg', 'han-seg'),
        url='https://zenodo.org/records/7442914', license='CC BY-NC-ND 4.0', downloaded_by='han_seg',
        notes='Each organ is a Slicer .seg.nrrd on the CT grid (checked on case_01). The T1 MRI is not used.'),
    DatasetSpec(
        name='amos', title='AMOS 2022 CT part (labelled training + validation)', layout='nnunet', labels=AMOS_LABELS,
        subdir=('amos22',), match=('amos',), url='https://zenodo.org/records/7262581', license='CC BY 4.0',
        case_filter=lambda case: int(case.split('_')[-1]) < 507, downloaded_by='amos',
        notes='Case numbers below 507 are CT, from 507 on MRI (the modality is only in the number).'),
    DatasetSpec(
        name='amos_mr', title='AMOS 2022 MRI part (labelled training + validation)', layout='nnunet', labels=AMOS_LABELS,
        subdir=('amos22',), folder='amos', modality='MR', url='https://zenodo.org/records/7262581', license='CC BY 4.0',
        case_filter=lambda case: int(case.split('_')[-1]) >= 507, downloaded_by='amos'),
    DatasetSpec(
        name='aeropath', title='AeroPath: chest CT with pathology, airway tree and lungs (27)', layout='custom',
        labels={'airways': 'airways', 'lungs': 'lungs'}, finder=_find_aeropath, subdir=('AeroPath',),
        match=('aeropath',), url='https://zenodo.org/records/10069289', license='CC BY 4.0', downloaded_by='aeropath'),
    DatasetSpec(
        name='covid19_ct', title='COVID-19 CT: lungs and infection (20)', layout='custom',
        labels={'lung_left': 1, 'lung_right': 2, 'lung_infection': 3, 'lungs': (1, 2, 3)}, finder=_find_covid,
        match=('covid19_ct', 'covid'), url='https://zenodo.org/records/3757476', license='CC BY-NC-SA (images and labels)',
        downloaded_by='covid19_ct'),
    DatasetSpec(
        name='chaos_ct', title='CHAOS CT: liver (20, DICOM + per-slice masks)', layout='custom',
        labels={'liver': None}, finder=_find_chaos, subdir=('Train_Sets',), folder='chaos', match=('chaos',),
        url='https://zenodo.org/records/3431873', license='CC BY-NC-SA 4.0', downloaded_by='chaos',
        notes='Mask picture k belongs to DICOM file k in name order (CHAOS readme). Needs pydicom.'),
    *[DatasetSpec(
        name=f'chaos_{kind}', title=f'CHAOS MRI {title}: liver, kidneys, spleen (20)', layout='custom', modality='MR',
        labels={'liver': ('range', 55, 70), 'kidney_right': ('range', 110, 135), 'kidney_left': ('range', 175, 200),
                'spleen': ('range', 240, 255)},
        finder=_find_chaos, subdir=('Train_Sets',), folder='chaos', url='https://zenodo.org/records/3431873',
        license='CC BY-NC-SA 4.0', downloaded_by='chaos',
        notes='Grey-level ranges of the masks from NOTES_PLEASE_READ.txt. Needs pydicom.')
      for kind, title in (('t2', 'T2-SPIR'), ('t1_in', 'T1 in-phase'), ('t1_out', 'T1 out-of-phase'))],
    *[DatasetSpec(
        name=f'spider_{seq}', title=f'SPIDER lumbar spine MRI {seq.upper()}: discs, spinal canal', layout='custom',
        modality='MR', labels={'intervertebral_discs': ('range', 201, 299), 'spinal_canal': 100,
                               'vertebrae': ('range', 1, 99)},
        finder=_find_spider, folder='spider', match=('spider',) if seq == 't1' else (),
        url='https://zenodo.org/records/10159290', license='CC BY 4.0', downloaded_by='spider',
        notes='Mask values checked on 1_t1: vertebrae 1-7, spinal canal 100, discs 201-207.')
      for seq in ('t1', 't2')],
    _msd('msd_brain', 'Task01_BrainTumour', 'MSD brain tumour, MRI FLAIR channel',
         {'brain_oedema': 1, 'brain_non_enhancing': 2, 'brain_enhancing': 3, 'brain_tumour_core': (2, 3),
          'brain_whole_tumour': (1, 2, 3)}, 'MR', channel=0),
    _msd('msd_brain_t1gd', 'Task01_BrainTumour', 'MSD brain tumour, MRI T1 with contrast channel',
         {'brain_oedema': 1, 'brain_non_enhancing': 2, 'brain_enhancing': 3, 'brain_tumour_core': (2, 3),
          'brain_whole_tumour': (1, 2, 3)}, 'MR', channel=2, folder='msd_brain'),
    _msd('msd_heart', 'Task02_Heart', 'MSD left atrium, MRI', {'left_atrium': 1}, 'MR'),
    _msd('msd_liver', 'Task03_Liver', 'MSD liver and liver tumours, CT', {'liver': (1, 2), 'liver_tumour': 2}, 'CT'),
    _msd('msd_hippocampus', 'Task04_Hippocampus', 'MSD hippocampus head and body, MRI',
         {'hippocampus_anterior': 1, 'hippocampus_posterior': 2, 'hippocampus': (1, 2)}, 'MR'),
    _msd('msd_prostate', 'Task05_Prostate', 'MSD prostate zones, MRI T2 channel',
         {'prostate_pz': 1, 'prostate_tz': 2, 'prostate': (1, 2)}, 'MR', channel=0),
    _msd('msd_prostate_adc', 'Task05_Prostate', 'MSD prostate zones, MRI ADC channel',
         {'prostate_pz': 1, 'prostate_tz': 2, 'prostate': (1, 2)}, 'MR', channel=1, folder='msd_prostate'),
    _msd('msd_lung', 'Task06_Lung', 'MSD lung tumours, CT', {'lung_tumour': 1}, 'CT'),
    _msd('msd_pancreas', 'Task07_Pancreas', 'MSD pancreas and tumour, CT', {'pancreas': (1, 2), 'pancreas_tumour': 2}, 'CT'),
    _msd('msd_hepaticvessel', 'Task08_HepaticVessel', 'MSD hepatic vessels and tumours, CT',
         {'hepatic_vessels': 1, 'liver_tumour': 2}, 'CT'),
    _msd('msd_spleen', 'Task09_Spleen', 'MSD spleen, CT', {'spleen': 1}, 'CT'),
    _msd('msd_colon', 'Task10_Colon', 'MSD colon cancer, CT', {'colon_tumour': 1}, 'CT'),
    DatasetSpec(
        name='psfhs', title='PSFHS: intrapartum ultrasound, pubic symphysis and fetal head (1358)', layout='custom',
        modality='US', labels={'pubic_symphysis': 1, 'fetal_head': 2}, finder=_find_psfhs, subdir=('PSFHS',),
        match=('psfhs',), url='https://zenodo.org/records/10969427', license='CC BY 4.0', downloaded_by='psfhs',
        notes='Images are 256 x 256 colour planes (averaged to grey); no pixel size is stored, so lengths are in '
              'pixels. Label values checked on 03744.'),
    DatasetSpec(
        name='hc18', title='HC18: fetal head in 2D ultrasound (999 training images)', layout='custom', modality='US',
        labels={'fetal_head': 'outline'}, finder=_find_hc18, match=('hc18',), url='https://zenodo.org/records/1327317',
        license='CC BY 4.0', downloaded_by='hc18',
        notes='The reference is an ellipse outline, filled here. Pixel size per image from the csv.'),
    DatasetSpec(
        name='camus', title='CAMUS: 2D echocardiography, LV cavity, myocardium, left atrium (500 patients)',
        layout='custom', modality='US', labels={'lv_cavity': 1, 'lv_myocardium': 2, 'left_atrium': 3, 'lv_epicardium': (1, 2)},
        finder=_find_camus, subdir=('database_nifti',), match=('camus',),
        url='https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8',
        license='research use; cite Leclerc et al. IEEE TMI 2019', downloaded_by='camus',
        notes='Cases are patient x view (2CH, 4CH) x phase (ED, ES).'),
    DatasetSpec(
        name='acdc', title='ACDC: cine cardiac MRI at ED and ES, RV, myocardium, LV (150 patients)', layout='custom',
        modality='MR', labels={'rv_cavity': 1, 'lv_myocardium': 2, 'lv_cavity': 3, 'lv_epicardium': (2, 3)},
        finder=_find_acdc, subdir=('database',), match=('acdc',),
        url='https://humanheart-project.creatis.insa-lyon.fr/database/#collection/637218c173e9f0047faa00fb',
        license='CC BY-NC-SA 4.0', downloaded_by='acdc',
        notes='The stored affine of ACDC contradicts its voxel sizes; the voxel sizes are used.'),
    DatasetSpec(
        name='montgomery', title='Montgomery chest radiographs (138): lungs; heart and clavicles if present',
        layout='custom', modality='XR', labels={'lung_left': 'leftMask', 'lung_right': 'rightMask', 'lungs': 'both',
                                               'heart': 'INESC TEC', 'clavicles': 'INESC TEC'},
        finder=_find_montgomery, match=('montgomery',),
        url='https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html',
        license='public (NLM); heart / clavicle masks: see rdm.inesctec.pt/dataset/nis-2023-004',
        notes=f'Pixel size {MONTGOMERY_PIXEL_MM} mm (NLM readme). lung_left / lung_right = the patient\'s side; NLM\'s '
              '"leftMask" is the image-left lung = patient right. Heart and '
              'clavicle masks are read from <data root>\\masksclavicles\\*.zip or an unpacked heart_clavicle folder.'),
]
DATASETS = {spec.name: spec for spec in _SPECS}
GENERIC = {'nnunet': _cases_nnunet, 'case_folders': _cases_case_folders, 'images_labels': _cases_images_labels}


def detect_layout(root):
    root = Path(root)
    if (root / 'images').is_dir() and (root / 'labels').is_dir():
        return 'images_labels'
    if (root / 'imagesTr').is_dir() and (root / 'labelsTr').is_dir():
        return 'nnunet'
    if any((d / 'ct.nii.gz').is_file() for d in root.iterdir() if d.is_dir()):
        return 'case_folders'
    raise ValueError(f'{root}: expected images/ + labels/, imagesTr/ + labelsTr/, or case folders with ct.nii.gz.')


def detect_spec(root, layout=None):
    """The registered dataset a folder belongs to, from its name (or its parent's)."""
    root = Path(root).resolve()
    for name in (root.name.lower(), root.parent.name.lower()):
        for spec in DATASETS.values():
            if layout is not None and spec.layout != layout:
                continue
            if name == spec.name or any(fragment and fragment in name for fragment in spec.match):
                return spec
    return None


def _inner_root(root, spec):
    for sub in spec.subdir if spec else ():
        if (root / sub).is_dir():
            return root / sub
    return root


def _json_label_names(root):
    path = Path(root) / 'dataset.json'
    if not path.is_file():
        return {}
    labels = json.loads(path.read_text(encoding='utf-8-sig')).get('labels', {})
    names = {}
    for key, value in labels.items():       # nnU-Net v2: name -> value; v1: value -> name
        if isinstance(value, (int, float)):
            names[_norm(key)] = int(value)
        elif str(key).lstrip('-').isdigit():
            names[_norm(value)] = int(key)
    return names


def open_dataset(root, kind=None, overrides=None):
    """(spec or None, [dict(case, image, reference)]) for a dataset folder.

    ``kind`` names a registered DatasetSpec; without it the dataset is recognised from the
    folder name, else the layout is detected from the folders.
    """
    root = Path(root)
    if kind is not None and kind not in DATASETS:
        raise ValueError(f'Unknown dataset {kind!r}. Known: {", ".join(DATASETS)}.')
    spec = DATASETS[kind] if kind else detect_spec(root)
    if spec is None:
        layout = detect_layout(root)
        spec = detect_spec(root, layout)
    inner = _inner_root(root, spec)
    if spec is not None and spec.layout == 'custom':
        cases = spec.finder(inner, spec, overrides)
    else:
        layout = spec.layout if spec else detect_layout(inner)
        cases = GENERIC[layout](inner, spec, overrides)
    if not cases:
        raise ValueError(f'No case with an image and a reference was found in {inner}.')
    return spec, cases


# ------------------------------------------------------------------------------ checking

def check_case(spec, case, log=print):
    """Load one case and print what was read; returns a dict for tests."""
    from .scan import load_scan
    scan = load_scan(case['image'], modality=spec.modality if spec else None)
    data = scan.data
    sample = data[::max(1, data.shape[0] // 96), ::max(1, data.shape[1] // 96), ::max(1, data.shape[2] // 48)]
    p1, p50, p99 = (float(v) for v in np.percentile(sample, [1, 50, 99]))
    structures = case['reference'].structures if hasattr(case['reference'], 'structures') else []
    if not case['reference'].parts and not case['reference'].labels and case['reference'].names:
        structures = sorted(case['reference'].names)
    result = dict(case=case['case'], shape=list(data.shape), spacing=[round(float(v), 4) for v in scan.spacing],
                  modality=scan.modality, picture=scan.is_2d, p1=round(p1, 1), p50=round(p50, 1), p99=round(p99, 1),
                  structures={})
    log(f"    case {case['case']}: {scan.modality}, shape {tuple(data.shape)}, spacing "
        f"{tuple(round(float(v), 3) for v in scan.spacing)} mm{' (2D picture)' if scan.is_2d else ''}, "
        f"intensity 1/50/99 % = {p1:.0f} / {p50:.0f} / {p99:.0f}")
    for name in structures:                               # one at a time: 30 full-size masks need too much memory
        target = SimpleNamespace(name=name, structure=name, gt_label=None)
        mask = case['reference'].masks(scan, SimpleNamespace(targets=[target])).get(name)
        if mask is None:
            log(f'      {name:24} no reference in this case')
            continue
        voxels = int(mask.sum())
        mean = float(data[mask].mean()) if voxels else float('nan')
        if scan.is_2d:
            inplane = [float(v) for k, v in enumerate(scan.spacing) if k != scan.flat_axis]
            size = f'{voxels * inplane[0] * inplane[1] / 100:9.2f} cm2'
        else:
            size = f'{voxels * scan.voxel_ml:9.2f} ml'
        log(f'      {name:24} {voxels:10d} voxels {size}   mean intensity {mean:8.1f}')
        result['structures'][name] = dict(voxels=voxels, mean=None if np.isnan(mean) else round(mean, 1))
    return result


def check_datasets(base, names=None, log=print):
    """For every registered dataset found under ``base`` (<data root>): count the cases and
    read the first one. Prints problems instead of stopping at the first."""
    base = Path(base)
    report, seen = {}, set()
    for spec in DATASETS.values():
        if names and spec.name not in names:
            continue
        folder = base / (spec.folder or spec.name)
        if not folder.is_dir():
            continue
        log(f'{spec.name}: {spec.title}\n    folder {folder}')
        try:
            _, cases = open_dataset(folder, spec.name)
            log(f'    {len(cases)} cases')
            report[spec.name] = dict(cases=len(cases), first=check_case(spec, cases[0], log))
        except Exception as problem:             # report and go on with the next dataset
            log(f'    PROBLEM: {type(problem).__name__}: {problem}')
            report[spec.name] = dict(error=f'{type(problem).__name__}: {problem}')
        seen.add(folder.name)
    others = sorted(d.name for d in base.iterdir() if d.is_dir() and d.name not in seen and not d.name.startswith(('_', '.')))
    if others and not names:
        log('Folders without a reader: ' + ', '.join(others))
    return report
