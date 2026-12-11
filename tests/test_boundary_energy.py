from types import SimpleNamespace

import numpy as np
import pytest

from sinus_vlm.boundary_energy import EnergyParameters, optimize_boundary, _edges
from sinus_vlm.refinement_ops import build_variants, apply_edits, validate_refined_mask


def test_energy_descends_with_budget_locks_and_anisotropic_edges():
    shape = (15, 15, 11)
    original = np.zeros(shape, bool); original[4:11, 4:11, 3:8] = True
    data = np.full(shape, 300, np.float32); data[original] = -850
    data[4, 4:11, 3:8] = -100  # synthetic included tissue rim
    editable = original.copy(); editable[6:9, 6:9, 4:7] = False
    current = original.copy()
    out, gains, audit = optimize_boundary(data, (.4, .4, 2), original, current, editable, budget=20)
    assert 0 < np.count_nonzero(out != original) <= 20
    assert np.array_equal(out[~editable], original[~editable])
    assert all(b <= a + 1e-5 for a, b in zip(audit['energy_trace'], audit['energy_trace'][1:]))
    assert gains.shape == shape and audit['global_optimum_claimed'] is False
    assert np.array_equal(current, original)
    weights = _edges(np.zeros((3, 3, 3)), np.array([.4, .4, 2]), 150)
    assert np.allclose(weights[2][2], .2) and np.allclose(weights[0][2], 1)


def test_soft_style_changes_ambiguous_proposal_but_not_editability():
    data = np.full((5, 5, 5), -500, np.float32)
    original = np.zeros(data.shape, bool); original[2, 2, 2] = True
    editable = np.zeros(data.shape, bool); editable[2, 2, 1:4] = True
    parameters = EnergyParameters(anchor_weight=0, pairwise_weight=0)
    neutral, _, _ = optimize_boundary(data, (1, 1, 1), original, original, editable,
                                      budget=3, parameters=parameters)
    grow, _, _ = optimize_boundary(data, (1, 1, 1), original, original, editable,
                                   budget=3, style_bias=.2, parameters=parameters)
    assert np.array_equal(neutral, original)  # ties do not manufacture edits
    assert grow.sum() == 3 and not np.any(grow[~editable])
    with pytest.raises(ValueError, match='bias'):
        optimize_boundary(data, (1, 1, 1), original, original, editable, budget=3, style_bias=.26)


def test_connectivity_projection_discards_new_island_without_losing_valid_edit(monkeypatch):
    from sinus_vlm import boundary_energy
    shape = (25, 25, 21)
    mask = np.zeros(shape, np.uint8); mask[5:12, 8:15, 6:13] = 1
    volume = SimpleNamespace(data=np.full(shape, -1150, np.float32), spacing=np.full(3, .4))
    def proposal(data, spacing, original, current, editable, **kwargs):
        desired=current.copy()
        # ROI starts at (1,4,2): one connected addition and one 0.8 mm island.
        desired[3, 6, 7]=True
        desired[2, 7, 7]=True
        before=boundary_energy.energy_value(data,spacing,original,current)
        after=boundary_energy.energy_value(data,spacing,original,desired)
        return desired,np.ones(data.shape),dict(initial_energy=before,final_energy=after,
            changed_voxels=2,energy_trace=[before,after])
    monkeypatch.setattr(boundary_energy,'optimize_boundary',proposal)
    diagnostics={}
    variant=build_variants(volume,mask,diagnostics=diagnostics,requested_options={'edge'})['edge']
    assert variant[4,10,9]==1
    assert variant[3,11,9]==0
    validate_refined_mask(volume,mask,variant)
    assert diagnostics['left']['connectivity_projection']['removed_unanchored_voxels']==1


def test_edge_variant_and_partial_range_preserve_existing_independent_guards():
    shape = (28, 23, 18)
    mask = np.zeros(shape, np.uint8); mask[5:15, 6:16, 4:14] = 1
    data = np.full(shape, 200, np.float32); data[mask == 1] = -850
    data[5, 6:16, 4:14] = -100
    volume = SimpleNamespace(data=data, spacing=np.array([.4, .4, .4]))
    diagnostics = {}
    variants = build_variants(volume, mask, diagnostics=diagnostics)
    assert not np.array_equal(variants['edge'], mask)
    assert diagnostics['validation']['status'] == 'passed'
    validate_refined_mask(volume, mask, variants['edge'])
    edit = [dict(side='left', option='edge', z_start=8, z_end=9, reason='test')]
    result, entries = apply_edits(volume, mask, edit)
    validate_refined_mask(volume, mask, result)
    assert np.array_equal(result[:, :, :8], mask[:, :, :8])
    assert np.array_equal(result[:, :, 10:], mask[:, :, 10:])
    if entries[0]['status'] != 'rejected':
        assert entries[0]['boundary_energy']['after'] <= entries[0]['boundary_energy']['before'] + 1e-5
    assert not np.any((result != 0) & (mask == 0))


@pytest.mark.parametrize('spacing', [(0, 1, 1), (np.nan, 1, 1)])
def test_energy_rejects_invalid_geometry(spacing):
    a = np.zeros((3, 3, 3), bool)
    with pytest.raises(ValueError):
        optimize_boundary(np.zeros(a.shape), spacing, a, a, ~a, budget=1)
