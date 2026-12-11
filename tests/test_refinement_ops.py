"""Physical and structural safety checks for actual local mask edits."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage as ndi

from sinus_vlm import refinement_ops as ops


def _case(spacing=(.4, .4, .4), right=True):
    shape = (32, 25, 21)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[5:12, 8:15, 6:13] = 1
    if right:
        mask[20:27, 8:15, 6:13] = 2
    volume = SimpleNamespace(data=np.full(shape, -800, dtype=np.float32), spacing=np.asarray(spacing))
    return volume, mask


def _edit(side='left', option='tight', z_start=6, z_end=12, **extra):
    return dict(side=side, option=option, z_start=z_start, z_end=z_end, reason='Synthetic boundary check.', **extra)


def test_real_tight_relaxed_and_smooth_changes_preserve_core_and_budget():
    volume, mask = _case()
    volume.data[5, 8:15, 6:13] = -350  # A removable high-HU rim, still in the air range.
    before = mask.copy()
    original_data = volume.data.copy()
    variants = ops.build_variants(volume, mask)
    assert set(variants) == set(ops.OPTIONS)
    assert np.array_equal(variants['keep'], mask)
    for option in ('tight', 'smooth', 'relaxed'):
        assert not np.array_equal(variants[option], mask), option
        ops.validate_refined_mask(volume, mask, variants[option])
    for label in (1, 2):
        binary = mask == label
        inside = ndi.distance_transform_edt(binary, sampling=volume.spacing)
        core = binary & (inside >= 1 - 1e-6)
        for refined in variants.values():
            assert np.all(refined[core] == label)
            changed = np.count_nonzero(binary != (refined == label))
            assert changed <= int(np.floor(.12 * np.count_nonzero(binary)))
    assert np.array_equal(mask, before)
    assert np.array_equal(volume.data, original_data)
    # All results own independent arrays, including keep.
    variants['keep'][0, 0, 0] = 2
    assert mask[0, 0, 0] == variants['tight'][0, 0, 0] == 0


def test_tight_only_removes_high_working_intensity_boundary():
    volume, mask = _case(right=False)
    assert np.array_equal(ops.build_variants(volume, mask)['tight'], mask)
    volume.data[5, 9, 8] = -350
    tight = ops.build_variants(volume, mask)['tight']
    assert tight[5, 9, 8] == 0
    assert np.count_nonzero(tight != mask) == 1
    assert not np.any((tight == 1) & (mask == 0))


def test_anisotropic_spacing_blocks_coarse_z_expansion():
    volume, mask = _case(spacing=(.4, .4, 2.), right=False)
    variants = ops.build_variants(volume, mask)
    for refined in variants.values():
        assert not np.any(refined[:, :, :6])
        assert not np.any(refined[:, :, 13:])
    assert np.any((variants['relaxed'] == 1) & (mask == 0))
    invalid = mask.copy()
    invalid[8, 11, 5] = 1
    with pytest.raises(ValueError, match='1 mm'):
        ops.validate_refined_mask(volume, mask, invalid)


def test_validator_allows_connected_point_eight_mm_but_rejects_one_point_two():
    volume, mask = _case(right=False)
    refined = mask.copy()
    refined[4, 11, 9] = refined[3, 11, 9] = 1
    ops.validate_refined_mask(volume, mask, refined)
    refined[2, 11, 9] = 1
    with pytest.raises(ValueError, match='1 mm'):
        ops.validate_refined_mask(volume, mask, refined)


def test_validator_rejects_disconnected_island_even_inside_shell():
    volume, mask = _case(right=False)
    refined = mask.copy()
    refined[3, 11, 9] = 1  # 0.8 mm away, but the connecting 0.4 mm voxel is absent.
    with pytest.raises(ValueError, match='island'):
        ops.validate_refined_mask(volume, mask, refined)


@pytest.mark.parametrize('value', [-1201, -300, 200, np.nan, np.inf])
def test_added_voxels_must_be_finite_air(value):
    volume, mask = _case(right=False)
    refined = mask.copy()
    refined[4, 11, 9] = 1
    volume.data[4, 11, 9] = value
    with pytest.raises(ValueError, match='working-air'):
        ops.validate_refined_mask(volume, mask, refined)


def test_air_threshold_can_be_configured_without_changing_anchor():
    volume, mask = _case(right=False)
    refined = mask.copy()
    refined[4, 11, 9] = 1
    volume.data[4, 11, 9] = -250
    with pytest.raises(ValueError):
        ops.validate_refined_mask(volume, mask, refined)
    ops.validate_refined_mask(volume, mask, refined, threshold=-200)


def test_no_blind_smoothing_into_tissue_and_core_is_not_eroded():
    volume, mask = _case(right=False)
    volume.data[:] = 600
    volume.data[mask == 1] = -800
    variants = ops.build_variants(volume, mask)
    for refined in variants.values():
        assert not np.any((refined != 0) & (mask == 0))
        assert refined[8, 11, 9] == 1
    assert np.array_equal(variants['relaxed'], mask)


def test_absent_side_is_never_invented_and_has_audit_rejection():
    volume, mask = _case(right=False)
    variants = ops.build_variants(volume, mask)
    assert all(not np.any(refined == 2) for refined in variants.values())
    invented = mask.copy()
    invented[20, 11, 9] = 2
    with pytest.raises(ValueError, match='absent'):
        ops.validate_refined_mask(volume, mask, invented)
    refined, audit = ops.apply_edits(volume, mask, [_edit(side='right', option='relaxed')])
    assert np.array_equal(refined, mask)
    assert audit[0]['status'] == 'rejected' and 'no such side' in audit[0]['rejection_reason']


def test_empty_anchor_has_no_optimization():
    volume, mask = _case()
    mask[:] = 0
    variants = ops.build_variants(volume, mask)
    assert all(np.array_equal(refined, mask) for refined in variants.values())
    refined, audit = ops.apply_edits(volume, mask, [_edit(option='smooth')])
    assert not np.any(refined) and audit[0]['status'] == 'rejected'


def test_no_cross_side_relabel_or_core_removal():
    volume, mask = _case()
    cross = mask.copy()
    cross[5, 11, 9] = 2
    with pytest.raises(ValueError, match='relabel'):
        ops.validate_refined_mask(volume, mask, cross)
    removed = mask.copy()
    removed[8, 11, 9] = 0
    with pytest.raises(ValueError, match='core'):
        ops.validate_refined_mask(volume, mask, removed)


def test_large_proposal_is_trimmed_to_budget_and_remote_changes_rejected():
    volume, mask = _case(right=False)
    relaxed = ops.build_variants(volume, mask)['relaxed']
    assert np.count_nonzero(relaxed != mask) == int(.12 * np.count_nonzero(mask))
    unsafe = mask.copy()
    unsafe[4, 8:15, 6:13] = 1
    with pytest.raises(ValueError, match='12%'):
        ops.validate_refined_mask(volume, mask, unsafe)
    remote = mask.copy()
    remote[30, 23, 18] = 1
    with pytest.raises(ValueError, match='bounding box'):
        ops.validate_refined_mask(volume, mask, remote)


def test_single_voxel_minimum_never_allows_removing_entire_side():
    volume = SimpleNamespace(data=np.full((7, 7, 7), -800., dtype=np.float32), spacing=np.full(3, .4))
    mask = np.zeros((7, 7, 7), dtype=np.uint8)
    mask[3, 3, 3] = 1
    grown = mask.copy()
    grown[2, 3, 3] = 1
    ops.validate_refined_mask(volume, mask, grown)
    grown[1, 3, 3] = 1
    with pytest.raises(ValueError, match='12%'):
        ops.validate_refined_mask(volume, mask, grown)
    with pytest.raises(ValueError, match='entire'):
        ops.validate_refined_mask(volume, mask, np.zeros_like(mask))


def test_apply_uses_inclusive_z_segments_only_and_does_not_mutate_input():
    volume, mask = _case()
    volume.data[5, 8:15, 6:13] = -350
    before = mask.copy()
    refined, audit = ops.apply_edits(volume, mask, [_edit(z_start=8, z_end=8)])
    assert np.any(refined[:, :, 8] != mask[:, :, 8])
    assert np.array_equal(refined[:, :, :8], mask[:, :, :8])
    assert np.array_equal(refined[:, :, 9:], mask[:, :, 9:])
    assert np.array_equal(refined == 2, mask == 2)
    assert audit[0]['status'] == 'applied' and audit[0]['changed_voxels'] > 0
    assert np.array_equal(mask, before)


def test_cumulative_budget_rejects_later_edit_without_mutating_accepted_edit(monkeypatch):
    volume, mask = _case(right=False)
    tight, relaxed = mask.copy(), mask.copy()
    tight[5, 8:15, 6:9] = 0  # 21 removable boundary voxels.
    relaxed[4, 8:15, 9:13] = 1  # 28 connected additions.
    ops.validate_refined_mask(volume, mask, tight)
    ops.validate_refined_mask(volume, mask, relaxed)
    monkeypatch.setattr(ops, 'build_variants', lambda *args, **kwargs: {
        'keep': mask.copy(), 'tight': tight, 'smooth': mask.copy(), 'relaxed': relaxed})
    refined, audit = ops.apply_edits(volume, mask, [
        _edit(z_start=6, z_end=8), _edit(option='relaxed', z_start=9, z_end=12)])
    assert np.array_equal(refined, tight)
    assert [entry['status'] for entry in audit] == ['applied', 'rejected']
    assert '12%' in audit[1]['rejection_reason']


def test_fixed_anchor_prevents_repeated_relaxation_drift():
    volume, anchor = _case(right=False)
    first, _ = ops.apply_edits(volume, anchor, [_edit(option='relaxed')], anchor_mask=anchor)
    for _ in range(3):
        first, _ = ops.apply_edits(volume, first, [_edit(option='relaxed')], anchor_mask=anchor)
        ops.validate_refined_mask(volume, anchor, first)
        assert np.count_nonzero(first != anchor) <= int(.12 * np.count_nonzero(anchor))


def test_remote_edit_range_is_rejected_with_audit():
    volume, mask = _case(right=False)
    refined, audit = ops.apply_edits(volume, mask, [_edit(option='smooth', z_start=20, z_end=20)])
    assert np.array_equal(refined, mask)
    assert audit[0]['status'] == 'rejected' and 'local anchor ROI' in audit[0]['rejection_reason']


@pytest.mark.parametrize('bad', [
    None, {}, [_edit(side='unknown')], [_edit(option='unknown')],
    [_edit(z_start=-1)], [_edit(z_end=21)], [_edit(z_start=9, z_end=8)],
    [_edit(z_start=True)], [_edit(candidate_id=123)],
    [_edit(), _edit()], [_edit(z_start=6, z_end=9), _edit(z_start=9, z_end=12)],
    [dict(side='left', option='keep', z_start=6, z_end=7, reason=None)],
])
def test_invalid_edits_raise_before_applying_anything(bad):
    volume, mask = _case()
    original = mask.copy()
    with pytest.raises(ValueError):
        ops.apply_edits(volume, mask, bad)
    assert np.array_equal(mask, original)


def test_same_z_for_different_sides_is_allowed_and_keep_is_noop():
    volume, mask = _case()
    refined, audit = ops.apply_edits(volume, mask, [_edit(option='keep'), _edit(side='right', option='keep')])
    assert np.array_equal(refined, mask)
    assert [entry['status'] for entry in audit] == ['kept', 'kept']


def test_variant_summary_reports_true_counts_and_option_attributes():
    volume, mask = _case()
    volume.data[5, 9, 8] = -350
    variants = ops.build_variants(volume, mask)
    summary = ops.variant_summary(volume, mask, variants)
    assert summary['keep']['is_identical']
    assert summary['tight']['sides']['left']['removed'] == 1
    assert summary['tight']['sides']['right']['changed'] == 0
    assert summary['relaxed']['changed_voxels'] == np.count_nonzero(variants['relaxed'] != mask)
    assert '0.5 mm' in summary['smooth']['description']


def test_invalid_mask_labels_dtype_and_shapes_are_rejected():
    volume, mask = _case()
    for invalid in (mask.astype(np.float32), mask[:-1], np.full_like(mask, 3)):
        with pytest.raises(ValueError):
            ops.build_variants(volume, invalid)
