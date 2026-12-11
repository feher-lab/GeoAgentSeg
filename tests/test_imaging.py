"""Readers for every image format, 2D pictures, intensity normalisation and the dataset finders.

All inputs are synthetic and tiny; no real dataset is needed.
"""
import json
import zipfile
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from agentic_seg import imaging
from agentic_seg.datasets import LabelPart, Reference, open_dataset
from agentic_seg.imaging import ImageSource, read_image
from agentic_seg.pipeline import Task, run_task
from agentic_seg.scan import load_scan
from agentic_seg.spec import Window, task_from_dict


def write_mha(path, array, spacing, origin=None, direction=None, compressed=True):
    """array in ITK index order (x, y[, z])."""
    n = array.ndim
    raw = np.ascontiguousarray(np.transpose(array, tuple(reversed(range(n))))).astype('<i2').tobytes()
    payload = zlib.compress(raw) if compressed else raw
    head = [f'ObjectType = Image', f'NDims = {n}', 'BinaryData = True', 'BinaryDataByteOrderMSB = False',
            f'CompressedData = {compressed}', 'TransformMatrix = ' + ' '.join(str(v) for v in np.ravel(
                direction if direction is not None else np.eye(n))),
            'Offset = ' + ' '.join(str(v) for v in (origin or [0] * n)),
            'ElementSpacing = ' + ' '.join(str(v) for v in spacing),
            'DimSize = ' + ' '.join(str(v) for v in array.shape), 'ElementType = MET_SHORT', 'ElementDataFile = LOCAL']
    Path(path).write_bytes(('\n'.join(head) + '\n').encode() + payload)


def test_metaimage_3d_is_read_in_ras_with_its_spacing(tmp_path):
    array = np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6)
    write_mha(tmp_path / 'a.mha', array, (2.0, 0.5, 1.5), origin=[10, 20, 30])
    image = read_image(ImageSource(tmp_path / 'a.mha', 'MR'))
    assert np.array_equal(np.asanyarray(image.dataobj), array)
    assert np.allclose(np.diag(image.affine)[:3], [-2.0, -0.5, 1.5])          # LPS -> RAS
    assert np.allclose(image.affine[:3, 3], [-10, -20, 30])
    write_mha(tmp_path / 'b.mha', array[:, :, 0], (0.3, 0.3), compressed=False)
    flat = read_image(ImageSource(tmp_path / 'b.mha', 'US'))
    assert flat.shape == (4, 5, 1)


def test_pictures_become_one_slice_volumes_with_the_given_pixel_size(tmp_path):
    picture = np.zeros((30, 50), np.uint8); picture[5:10, 20:40] = 200          # rows, cols
    Image.fromarray(picture).save(tmp_path / 'p.png')
    image = read_image(ImageSource(tmp_path / 'p.png', 'XR', spacing_mm=0.2))
    data = np.asanyarray(image.dataobj)
    assert data.shape == (50, 30, 1) and data[25, 7, 0] == 200                # (cols, rows, 1)
    scan = load_scan(ImageSource(tmp_path / 'p.png', 'XR', spacing_mm=0.2), Window(0, 1, 'percentile', 'bright'))
    assert scan.is_2d and scan.flat_axis == 2 and np.allclose(scan.spacing[:2], 0.2)
    Image.fromarray(picture > 0).save(tmp_path / 'm.png')                       # mode '1' masks
    assert np.asanyarray(read_image(tmp_path / 'm.png').dataobj).max() == 1


def test_nifti_quirks_2d_4d_and_voxel_sizes_that_contradict_the_matrix(tmp_path):
    two = nib.Nifti1Image(np.ones((6, 4), np.float32), np.diag([0.3, 0.3, 1, 1]))
    nib.save(two, str(tmp_path / 'two.nii.gz'))
    assert read_image(ImageSource(tmp_path / 'two.nii.gz', 'US')).shape == (6, 4, 1)
    four = nib.Nifti1Image(np.stack([np.zeros((3, 3, 2)), np.ones((3, 3, 2))], -1).astype(np.float32), np.eye(4))
    nib.save(four, str(tmp_path / 'four.nii.gz'))
    with pytest.raises(ValueError, match='channel'):
        read_image(ImageSource(tmp_path / 'four.nii.gz', 'MR'))
    assert np.asanyarray(read_image(ImageSource(tmp_path / 'four.nii.gz', 'MR', channel=1)).dataobj).min() == 1
    acdc = nib.Nifti1Image(np.zeros((4, 4, 3), np.int16), np.diag([-1, -1, 1, 1]))
    acdc.header.set_zooms((1.5625, 1.5625, 10.0))                               # matrix still says 1 mm
    acdc.set_sform(np.diag([-1, -1, 1, 1]), 2); acdc.set_qform(None, 0)
    nib.save(acdc, str(tmp_path / 'acdc.nii.gz'))
    fixed = read_image(ImageSource(tmp_path / 'acdc.nii.gz', 'MR'))
    assert np.allclose(np.diag(fixed.affine)[:3], [-1.5625, -1.5625, 10.0])


def test_percentile_scale_ignores_padding_and_ct_files_keep_the_old_loader(tmp_path):
    data = np.zeros((40, 40, 4), np.float32); data[10:30, 10:30] = np.linspace(100, 300, 20)[:, None, None]
    image = nib.Nifti1Image(data, np.eye(4)); image.header.set_xyzt_units('mm')
    nib.save(image, str(tmp_path / 'mr.nii.gz'))
    scan = load_scan(ImageSource(tmp_path / 'mr.nii.gz', 'MR'), Window(0, 1000, 'percentile'))
    assert scan.calibration['method'] == 'percentile' and scan.calibration['background_fraction'] > 0.5
    inside = scan.data[10:30, 10:30]
    assert -50 < inside.min() < 50 and 950 < inside.max() < 1050
    assert imaging.is_legacy_ct(tmp_path / 'mr.nii.gz') and not imaging.is_legacy_ct(ImageSource(tmp_path / 'mr.nii.gz', 'MR'))


def test_dicom_series_is_sorted_along_the_normal_and_label_pictures_follow_the_file_names(tmp_path):
    pydicom = pytest.importorskip('pydicom')
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    folder = tmp_path / 'dcm'; folder.mkdir(); ground = tmp_path / 'gt'; ground.mkdir()
    for k, z in enumerate([20.0, 0.0, 10.0]):                                    # file order != position order
        meta = FileMetaDataset(); meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.2'; meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(folder / f'f{k}.dcm'), {}, file_meta=meta, preamble=b'\0' * 128)
        ds.Modality = 'CT'; ds.Rows, ds.Columns = 4, 6; ds.PixelSpacing = [0.5, 0.7]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]; ds.ImagePositionPatient = [0, 0, z]
        ds.BitsAllocated = 16; ds.BitsStored = 16; ds.HighBit = 15; ds.PixelRepresentation = 1
        ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = 'MONOCHROME2'
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1000
        ds.PixelData = np.full((4, 6), int(z), np.int16).tobytes()
        ds.save_as(str(folder / f'f{k}.dcm'), enforce_file_format=True)
        Image.fromarray(np.full((4, 6), k + 1, np.uint8)).save(ground / f'g{k}.png')
    image = imaging.read_dicom_series(folder)
    data = np.asanyarray(image.dataobj)
    assert data.shape == (6, 4, 3) and list(data[0, 0]) == [-1000, -990, -980]
    assert np.allclose(np.abs(np.diag(image.affine)[:3]), [0.7, 0.5, 10.0])
    labels = np.asanyarray(imaging.read_png_stack(sorted(ground.glob('*.png')), image, image.dicom_order).dataobj)
    assert list(labels[0, 0]) == [2, 3, 1]                                       # picture k belongs to file k


def test_reference_parts_ranges_outlines_and_zip_members(tmp_path):
    picture = np.zeros((20, 20), np.uint8); picture[5:15, 5] = picture[5:15, 14] = 255
    picture[5, 5:15] = picture[14, 5:15] = 255                                    # a square outline
    Image.fromarray(picture).save(tmp_path / 'outline.png')
    grey = np.zeros((20, 20), np.uint8); grey[2:4, 2:4] = 63; grey[16:18, 16:18] = 189
    Image.fromarray(grey).save(tmp_path / 'grey.png')
    with zipfile.ZipFile(tmp_path / 'm.zip', 'w') as bundle:
        bundle.write(tmp_path / 'grey.png', 'masks_heart/x.png')
    Image.fromarray(np.full((20, 20), 50, np.uint8)).save(tmp_path / 'img.png')
    scan = load_scan(ImageSource(tmp_path / 'img.png', 'US'))
    reference = Reference(parts={'filled': [LabelPart(tmp_path / 'outline.png', None, fill=True)],
                                 'liver': [LabelPart(tmp_path / 'grey.png', ('range', 55, 70))],
                                 'zipped': [LabelPart(f'{tmp_path / "m.zip"}::masks_heart/x.png', 189)],
                                 'missing': [LabelPart(tmp_path / 'nope.png')]})
    targets = [type('T', (), dict(name=n, structure=n, gt_label=None)) for n in ('filled', 'liver', 'zipped', 'missing')]
    masks = reference.masks(scan, type('S', (), dict(targets=targets)))
    assert masks['filled'].sum() == 100 and masks['liver'].sum() == 4 and masks['zipped'].sum() == 4
    assert 'missing' not in masks


def _picture_task(**proposer):
    return task_from_dict(dict(
        name='disc_2d', title='dark disc in a picture', material='dark region', modality='US', primary_plane='image',
        window=dict(low=-1000, high=300, calibrate='percentile', tone='dark'), display_window=[0, 1000],
        proposer=dict(dict(operator='components', grid_mm=0.5, min_ml=0.001, max_ml=100, min_extent_mm=1,
                           exterior='field_of_view'), **proposer),
        targets=[dict(name='disc', label=1, description='the larger dark disc', structure='disc',
                      prior=dict(score={'log_volume': 1.0}))]))


def test_a_2d_picture_runs_end_to_end_with_field_of_view_and_picture_sheets(tmp_path):
    yy, xx = np.mgrid[0:120, 0:160]
    picture = np.where(np.hypot(yy - 60, xx - 80) < 70, 180, 0).astype(np.uint8)   # 'sector' on black padding
    picture[np.hypot(yy - 60, xx - 60) < 18] = 40                                   # the target
    picture[np.hypot(yy - 60, xx - 115) < 8] = 40                                   # a smaller decoy
    Image.fromarray(picture).save(tmp_path / 'us.png')
    Image.fromarray((np.hypot(yy - 60, xx - 60) < 18).astype(np.uint8)).save(tmp_path / 'gt.png')
    reference = Reference(parts={'disc': [LabelPart(tmp_path / 'gt.png')]})
    task = Task(_picture_task())
    report = run_task(task, ImageSource(tmp_path / 'us.png', 'US', spacing_mm=0.25), tmp_path / 'out',
                      mode='default', reference=reference, save_views=True)
    assert report['modality'] == 'US' and report['metrics']['disc']['dice'] > 0.9
    assert len(report['decisions'][0]['options']) == 2                            # padding is not a candidate
    assert (tmp_path / 'out' / 'candidate_views' / 'candidates_01.png').is_file()
    assert not (tmp_path / 'out' / 'candidate_views' / 'supplementary').exists()
    from agentic_seg.prompts import selection_prompt
    text = selection_prompt(task.spec, [])
    assert 'numbered 2D' in text and 'ultrasound' in text and 'need_other_views": true' not in text


def test_registered_finders_on_small_synthetic_layouts(tmp_path):
    # HC18: picture + outline + pixel sizes
    hc = tmp_path / 'hc18'; (hc / 'training_set').mkdir(parents=True); (hc / '_download').mkdir()
    Image.fromarray(np.zeros((10, 12), np.uint8)).save(hc / 'training_set' / '000_HC.png')
    Image.fromarray(np.zeros((10, 12), np.uint8)).save(hc / 'training_set' / '000_HC_Annotation.png')
    (hc / '_download' / 'training_set_pixel_size_and_HC.csv').write_text(
        'filename,pixel size(mm),head circumference (mm)\n000_HC.png,0.07,44\n', encoding='utf-8')
    spec, cases = open_dataset(hc)
    assert spec.name == 'hc18' and cases[0]['image'].spacing_mm == 0.07
    # ACDC: ED / ES frames from Info.cfg
    patient = tmp_path / 'acdc' / 'database' / 'training' / 'patient001'; patient.mkdir(parents=True)
    (patient / 'Info.cfg').write_text('ED: 1\nES: 12\n', encoding='utf-8')
    for frame in (1, 12):
        for suffix in ('', '_gt'):
            nib.save(nib.Nifti1Image(np.zeros((3, 3, 2), np.int16), np.eye(4)), str(patient / f'patient001_frame{frame:02d}{suffix}.nii.gz'))
    spec, cases = open_dataset(tmp_path / 'acdc')
    assert spec.name == 'acdc' and [c['case'] for c in cases] == ['patient001_ED', 'patient001_ES']
    # SPIDER: one MetaImage pair, discs by value range
    sp = tmp_path / 'spider'; (sp / 'images').mkdir(parents=True); (sp / 'masks').mkdir()
    mask = np.zeros((4, 4, 3), np.int16); mask[1, 1, 1] = 201; mask[2, 2, 2] = 100
    write_mha(sp / 'images' / '1_t1.mha', np.ones((4, 4, 3), np.int16), (1, 1, 1))
    write_mha(sp / 'masks' / '1_t1.mha', mask, (1, 1, 1))
    spec, cases = open_dataset(sp)
    scan = load_scan(cases[0]['image'])
    targets = [type('T', (), dict(name=n, structure=n, gt_label=None)) for n in ('intervertebral_discs', 'spinal_canal')]
    masks = cases[0]['reference'].masks(scan, type('S', (), dict(targets=targets)))
    assert spec.name == 'spider_t1' and masks['intervertebral_discs'].sum() == 1 and masks['spinal_canal'].sum() == 1
    # Montgomery: the image-left mask is the patient's right lung; heart from the zip as downloaded
    mg = tmp_path / 'montgomery'
    for sub in ('CXR_png', 'ManualMask/leftMask', 'ManualMask/rightMask'):
        (mg / sub).mkdir(parents=True)
        Image.fromarray(np.zeros((8, 8), np.uint8)).save(mg / sub / 'MCUCXR_0001_0.png')
    (tmp_path / 'masksclavicles').mkdir()
    with zipfile.ZipFile(tmp_path / 'masksclavicles' / 'masksheart.zip', 'w') as bundle:
        bundle.write(mg / 'CXR_png' / 'MCUCXR_0001_0.png', 'masks_heart/MCUCXR_0001_0.png')
    spec, cases = open_dataset(mg)
    parts = cases[0]['reference'].parts
    assert spec.name == 'montgomery' and parts['lung_right'][0].source.parent.name == 'leftMask'
    assert '::masks_heart/MCUCXR_0001_0.png' in str(parts['heart'][0].source) and 'clavicles' not in parts
    # COVID-19: the first download put masks over the images; the reader says how to repair it
    cv = tmp_path / 'covid19_ct'; cv.mkdir()
    with pytest.raises(ValueError, match='download --only covid19_ct'):
        open_dataset(cv)


def test_field_of_view_keeps_interior_values_equal_to_the_padding():
    from agentic_seg.operators import field_of_view
    data = np.full((20, 20, 1), 100.0); data[:3] = 0; data[10, 10] = 0
    inside = field_of_view(data)
    assert not inside[0, 5, 0] and inside[10, 10, 0] and not inside[3, 5, 0] and inside[5, 5, 0]


def test_ct_files_without_a_spatial_unit_are_read_as_mm(tmp_path):
    data = np.full((8, 8, 4), -1000, np.int16); data[2:6, 2:6] = 40
    image = nib.Nifti1Image(data, np.diag([0.8, 0.8, 1.5, 1]))
    image.header.set_xyzt_units(0)                                              # TotalSegmentator, COVID-19 CT
    nib.save(image, str(tmp_path / 'ct.nii.gz'))
    scan = load_scan(tmp_path / 'ct.nii.gz')
    assert np.allclose(scan.spacing, [0.8, 0.8, 1.5]) and scan.data.min() == -1000
    labels = imaging.canonical_labels(nib.load(str(tmp_path / 'ct.nii.gz')), scan)
    assert labels.dtype == np.int16
