"""Calibration agent: measure, try bounded settings, keep what lets the sinuses be found."""
import json

import nibabel as nib
import numpy as np

from sinus_vlm import calibration
from sinus_vlm.core import load_volume, propose


def head(tmp_path, shift=0.0, noise=6.0, name='ct.nii.gz'):
    rng = np.random.default_rng(1)
    data = np.full((110, 90, 50), -1000.0, np.float32)
    data[12:98, 8:82, :] = 40.0                                           # head
    xx, yy, zz = np.ogrid[:110, :90, :50]
    for cx in (32, 78):                                                   # two maxillary-like cavities
        data[(xx - cx) ** 2 + (yy - 45) ** 2 + (zz - 25) ** 2 <= 11 ** 2] = -1000.0
    data += rng.normal(0, noise, data.shape).astype(np.float32) + shift
    image = nib.Nifti1Image(data, np.eye(4)); image.header.set_xyzt_units('mm')
    path = tmp_path / name; nib.save(image, path)
    return path


def run(volume, threshold=-300.0, **kwargs):
    return calibration.calibrate_and_propose(volume, lambda v, t: propose(v, t, 3.0), threshold, **kwargs)


def test_good_settings_are_accepted_at_once_and_nothing_is_changed(tmp_path):
    volume = load_volume(head(tmp_path))
    _, candidates, audit = run(volume)
    assert len(audit['trials']) == 1 and audit['changed'] is False and audit['offset_delta'] == 0
    assert audit['chosen']['sides_found'] == 2 and len(candidates) >= 2


def test_unusual_intensity_shift_is_measured_and_corrected(tmp_path):
    volume = load_volume(head(tmp_path, shift=2000.0))                     # air at 1000, tissue at 2040
    assert volume.auto_offset == 0                                         # not the classic case
    _, candidates, audit = run(volume)
    assert audit['changed'] and abs(audit['offset_delta'] + 2000) <= 40 and audit['chosen']['sides_found'] == 2
    assert audit['trials'][0]['candidates'] == 0 and 'air peak' in audit['chosen']['reason']
    assert abs(float(np.percentile(volume.data, 1)) + 1000) < 60           # the volume is left calibrated


def test_nothing_found_reports_every_trial_and_restores_the_volume(tmp_path):
    rng = np.random.default_rng(0)
    image = nib.Nifti1Image((rng.normal(40, 5, (60, 60, 30))).astype(np.float32), np.eye(4)); image.header.set_xyzt_units('mm')
    path = tmp_path / 'solid.nii.gz'; nib.save(image, path)
    volume = load_volume(path); before = float(volume.data.mean())
    components, candidates, audit = run(volume)
    assert components is None and candidates == [] and audit['chosen'] is None and len(audit['trials']) >= 2
    assert abs(float(volume.data.mean()) - before) < 1e-3


def test_model_advice_is_asked_only_after_the_trials_fail_and_is_bounded(tmp_path, monkeypatch):
    from sinus_vlm import vlm
    calls = []
    def advise(config, prompt, images, **kwargs):
        calls.append((prompt, list(images)))
        return json.dumps(dict(offset_delta=-99999, threshold=-300, reason='x')), {}
    monkeypatch.setattr(vlm, '_request_model', advise)
    run(load_volume(head(tmp_path)), advisor_config=object())
    assert calls == []                                                      # working settings: no model call
    rng = np.random.default_rng(0)
    image = nib.Nifti1Image((rng.normal(40, 5, (60, 60, 30))).astype(np.float32), np.eye(4)); image.header.set_xyzt_units('mm')
    path = tmp_path / 'solid.nii.gz'; nib.save(image, path)
    _, _, audit = run(load_volume(path), advisor_config=object())
    assert len(calls) == 1 and calls[0][1] == [] and 'Statistics' in calls[0][0]   # text only, numbers only
    assert not any(abs(t['offset_delta']) > calibration.OFFSET_LIMIT for t in audit['trials'])


def test_pipeline_uses_the_calibrated_settings_and_reports_them(tmp_path):
    from sinus_vlm.domain import RunOptions
    from sinus_vlm.engine import prepare_case
    out = tmp_path / 'out'; out.mkdir()
    case = prepare_case(RunOptions(ct=head(tmp_path, shift=2000.0), output=out, mode='prepare'))
    saved = json.loads((out / 'calibration.json').read_text())
    assert abs(case.options.intensity_offset + 2000) <= 40 and saved['changed'] and len(case.candidates) >= 2
