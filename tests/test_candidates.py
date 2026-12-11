"""Watershed candidate generation: necks split, walls kept, exterior rejected."""
import numpy as np
import nibabel as nib
import pytest

from sinus_vlm.core import load_volume, propose, segment


def volume(tmp_path, data, spacing=(1.0, 1.0, 1.0)):
    img = nib.Nifti1Image(data.astype(np.float32), np.diag([*spacing, 1.0]))
    img.header.set_xyzt_units('mm')
    path = tmp_path / 'ct.nii.gz'; nib.save(img, path)
    return load_volume(path)


def box(data, lo, hi, value=-1000):
    data[tuple(slice(a, b) for a, b in zip(lo, hi))] = value


def test_cavities_joined_by_a_narrow_ostium_are_separate_candidates(tmp_path):
    data = np.full((80, 60, 40), 40.0)
    box(data, (10, 15, 10), (34, 45, 30))      # "sinus"
    box(data, (46, 15, 10), (70, 45, 30))      # "nasal cavity"
    box(data, (34, 28, 18), (46, 31, 21))      # 3 mm ostium joining them
    v = volume(tmp_path, data)
    _, watershed = propose(v, method='watershed')
    _, opening = propose(v, method='opening', opening_mm=1.0)
    sizes = sorted(c['volume_ml'] for c in watershed)
    assert len(watershed) == 2 and sizes[0] > 13 and sizes[1] > 13
    assert len(opening) == 1  # the old method merges them at small opening radii


def test_irregular_sinus_is_one_candidate_and_keeps_its_walls(tmp_path):
    data = np.full((70, 60, 50), 40.0)
    box(data, (10, 10, 5), (40, 40, 22))       # lower lobe
    box(data, (10, 10, 22), (40, 40, 45))      # upper lobe
    data[10:26, 10:40, 21:23] = 40.0           # incomplete septum; 14 mm opening remains
    v = volume(tmp_path, data)
    components, candidates = propose(v, method='watershed')
    assert len(candidates) == 1
    mask = segment(v, components, candidates, [dict(side='left', candidate_id=candidates[0]['id'])])
    air = (v.data < -300)
    assert (mask > 0).sum() / air.sum() > 0.97   # no wall erosion


def test_exterior_air_touching_the_sides_is_not_a_candidate_but_cropped_cavities_are(tmp_path):
    data = np.full((80, 60, 30), 40.0)
    box(data, (0, 0, 0), (80, 12, 30))         # air in front of the face, full side contact
    box(data, (60, 25, 5), (80, 45, 25))       # sinus cut by the crop: 20x20 mm face contact
    v = volume(tmp_path, data)
    _, candidates = propose(v, method='watershed')
    assert len(candidates) == 0                 # 400 mm2 contact exceeds the exterior limit
    data[60:80, 25:45, 5:25] = 40.0
    box(data, (55, 25, 5), (79, 45, 25))       # same sinus one voxel inside the crop
    box(data, (79, 33, 13), (80, 36, 16))      # small 3x3 mm contact with the crop edge
    _, candidates = propose(volume(tmp_path, data), method='watershed')
    assert len(candidates) == 1 and candidates[0]['method'] == 'watershed'


def test_unknown_method_rejected(tmp_path):
    v = volume(tmp_path, np.full((20, 20, 20), 40.0))
    with pytest.raises(ValueError):
        propose(v, method='magic')


def test_sinus_opening_to_exterior_air_is_rescued_as_its_own_candidate(tmp_path):
    """A cavity whose core is continuous with outside air (defaced face, wide path) must still be offered."""
    data = np.full((90, 80, 60), 40, np.int16)
    data[:12] = -1000                                                    # exterior air on one side face
    xx, yy, zz = np.ogrid[:90, :80, :60]
    data[(xx - 50) ** 2 + (yy - 40) ** 2 + (zz - 30) ** 2 <= 13 ** 2] = -1000   # the sinus
    data[12:40][:, ((yy - 40) ** 2 + (zz - 30) ** 2 <= 5 ** 2)[0]] = -1000      # 10 mm wide channel to the outside
    v = volume(tmp_path, data)
    components, candidates = propose(v)
    rescued = [c for c in candidates if c.get('rescued')]
    assert len(rescued) == 1 and abs(rescued[0]['center_voxel'][0] - 50) < 6
    assert 6 <= rescued[0]['volume_ml'] <= 13
    mask = segment(v, components, candidates, [dict(side='left', candidate_id=rescued[0]['id'])])
    assert mask[50, 40, 30] == 1 and mask[5, 40, 30] == 0


def test_ct_stored_with_air_near_zero_is_calibrated_automatically(tmp_path):
    from sinus_vlm.core import detect_shifted_intensity, load_volume
    rng = np.random.default_rng(0)
    hu = np.full((40, 40, 20), 40.0, np.float32); hu[:8] = -1000; hu[14:24, 14:24, 6:14] = -1000
    hu += rng.normal(0, 8, hu.shape).astype(np.float32)
    assert detect_shifted_intensity(hu.copy()) == 0.0                      # real HU: untouched
    assert detect_shifted_intensity(hu + 1000) == -1000.0                  # phantom storage shift
    padded = hu.copy(); padded[:, :4] = -3024
    assert detect_shifted_intensity(padded) == 0.0                         # padding values: untouched
    assert detect_shifted_intensity(np.full((40, 40, 20), 300.0, np.float32)) == 0.0   # no air at all: untouched
    path = tmp_path / 'shifted.nii.gz'
    image = nib.Nifti1Image((hu + 1000).astype(np.float32), np.eye(4)); image.header.set_xyzt_units('mm')
    nib.save(image, path)
    assert load_volume(path).auto_offset == -1000.0 and load_volume(path).data.min() < -900
    assert load_volume(path, -1000).auto_offset == 0.0                     # an explicit offset is respected
