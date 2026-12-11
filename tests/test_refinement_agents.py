"""Commercial role inputs, full slice coverage and actual bounded edits."""
import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from PIL import Image
import pytest

from sinus_vlm import refinement_agents as agents
from sinus_vlm.domain import CaseSelection
from sinus_vlm.refinement_ops import build_variants, validate_refined_mask


def case_and_mask(tmp_path, slices=21):
    shape = (32, 25, slices)
    spacing = np.array([.4, .4, .4])
    data = np.full(shape, -800, np.float32)
    affine = np.diag([*spacing, 1.])
    image = nib.Nifti1Image(data, affine); image.header.set_xyzt_units('mm')
    volume = SimpleNamespace(data=data, spacing=spacing, canonical=image, original=image)
    mask = np.zeros(shape, np.uint8)
    mask[5:12, 8:15, 6:min(13, slices)] = 1
    mask[20:27, 8:15, 6:min(13, slices)] = 2
    data[5, 8:15, 6:min(13, slices)] = -350
    output = tmp_path / 'result'; output.mkdir()
    case = SimpleNamespace(volume=volume, options=SimpleNamespace(output=output, threshold=-300.0))
    return case, mask


def payload(edits=None):
    return dict(edits=edits or [], assessment='Synthetic edge evidence.', limitations='No accuracy claim.')


def edit(**changes):
    value = dict(side='left', z_start=6, z_end=12, option='tight', reason='High-intensity edge.')
    value.update(changes)
    return value


@pytest.mark.parametrize('changes', [dict(z_start=True), dict(z_start=-1), dict(z_end=21),
    dict(z_start=12, z_end=6), dict(side='right'), dict(option='dilate'), dict(reason=''),
    dict(reason=3), dict(unexpected='extra')])
def test_invalid_edit_contract_fails(changes):
    with pytest.raises(ValueError):
        agents.parse_refinement(payload([edit(**changes)]), (32, 25, 21), {'left'})


@pytest.mark.parametrize('value', [{}, [], dict(edits=[]), dict(edits=[], assessment=1, limitations='x'),
    dict(edits=[], assessment='x', limitations='x', extra=1), payload([edit(), edit()]),
    payload([edit() for _ in range(129)])])
def test_invalid_top_level_or_overlapping_ranges_fail(value):
    with pytest.raises(ValueError): agents.parse_refinement(value, (32, 25, 21), {'left', 'right'})


def test_empty_edit_and_separate_sides_ranges_valid():
    assert agents.parse_refinement(json.dumps(payload()), (32, 25, 21), {'left'})['edits'] == []
    value = payload([edit(), edit(side='right')])
    assert agents.parse_refinement(value, (32, 25, 21), {'left', 'right'}) == value


def test_all_262_consecutive_slices_including_empty_ends_are_supplied(tmp_path):
    case, mask = case_and_mask(tmp_path, slices=262)
    pages, coverage = agents.consecutive_slice_pages(case.volume, mask, tmp_path / 'pages', axis=2)
    actual = [z for page in coverage['pages'] for z in page['slice_indices']]
    assert actual == list(range(262))
    assert coverage['no_subsampling'] and coverage['slice_count'] == 262
    assert len(pages) == 11 and all(p.is_file() for p in pages)
    assert not np.any(mask[:, :, 0]) and not np.any(mask[:, :, 261])
    disk = json.loads((tmp_path / 'pages' / 'coverage.json').read_text())
    assert disk['slice_indices'] == actual
    assert [p.name for p in pages] == [entry['image'] for entry in coverage['pages']]
    assert Image.open(pages[0]).size == (1536, 1542)


def test_coronal_consecutive_pages_cover_every_slice_of_the_padded_mask_extent(tmp_path):
    case, mask = case_and_mask(tmp_path)
    pages, coverage = agents.consecutive_slice_pages(case.volume, mask, tmp_path / 'pages')
    ys = [y for page in coverage['pages'] for y in page['slice_indices']]
    pad = int(np.ceil(8 / .4))
    assert coverage['plane'] == 'coronal' and coverage['no_subsampling']
    assert ys == list(range(max(0, 8 - pad), min(25, 15 + pad)))
    assert all(p.is_file() for p in pages)


def test_magnified_views_are_coronal_first_with_supplementary_planes_on_demand(tmp_path):
    case, mask = case_and_mask(tmp_path)
    variants = build_variants(case.volume, mask)
    paths, views = agents.magnified_boundary_pages(case.volume, mask, variants, tmp_path / 'edges')
    assert {v['axis'] for v in views} == {1} and {v['side'] for v in views} == {'left', 'right'}
    for side in ('left', 'right'):
        bounds = {(tuple(v['crop_start']), tuple(v['crop_end_inclusive'])) for v in views if v['side'] == side}
        assert len(bounds) == 1
    assert all(Image.open(path).width == 256 * (len(agents.OPTIONS) + 1) for path in paths)
    extra, extra_views = agents.magnified_boundary_pages(case.volume, mask, variants, tmp_path / 'edges', planes='supplementary')
    assert {v['axis'] for v in extra_views} == {0, 2} and not set(paths) & set(extra)
    full, full_views = agents.magnified_boundary_pages(case.volume, mask, variants, tmp_path / 'tri', planes='triplanar')
    assert {(v['side'], v['axis']) for v in full_views} == {(s, a) for s in ('left', 'right') for a in (0, 1, 2)}


def test_coronal_edit_ranges_parse_and_apply_on_y(tmp_path):
    from sinus_vlm.refinement_ops import apply_edits
    case, mask = case_and_mask(tmp_path)
    value = payload([dict(side='left', plane='coronal', start=8, end=14, option='tight', reason='Bright medial edge.')])
    assert agents.parse_refinement(value, mask.shape, {'left'}) == value
    with pytest.raises(ValueError):
        agents.parse_refinement(payload([dict(side='left', plane='coronal', start=0, end=25, option='tight',
                                              reason='beyond y')]), mask.shape, {'left'})
    refined, audit = apply_edits(case.volume, mask, value['edits'], mask)
    assert audit[0]['plane'] == 'coronal' and audit[0]['status'] == 'applied'
    changed = np.argwhere(refined != mask)
    assert len(changed) and changed[:, 1].min() >= 8 and changed[:, 1].max() <= 14


def test_boundary_agent_asks_for_other_planes_once(tmp_path, monkeypatch):
    from sinus_vlm import vlm
    case, mask = case_and_mask(tmp_path)
    selection = CaseSelection([dict(side='left', candidate_id=1), dict(side='right', candidate_id=2)], dict(response_id='id'))
    calls = []
    def request(config, prompt, images, **kwargs):
        names = [p.name for p in images]
        calls.append(names)
        if prompt.startswith('LOCAL MAXILLARY BOUNDARY AGENT') and len(calls) == 1:
            assert not any('supplementary' in n for n in names)
            return json.dumps(dict(payload(), need_other_planes=True)), dict(response_id='b1')
        if prompt.startswith('LOCAL MAXILLARY BOUNDARY AGENT'):
            assert 'second look' in prompt and any('supplementary' in n for n in names)
            return json.dumps(payload([edit()])), dict(response_id='b2')
        return json.dumps(payload()), dict(response_id='c1')
    monkeypatch.setattr(vlm, '_request_model', request)
    selected, refined, audit = agents.refine_maxillary_mask(case, selection, mask, object())
    assert len(calls) == 3 and audit['boundary']['view_policy']['escalated']
    assert not audit['coordinator']['view_policy']['escalated']
    assert selected.provenance['response_ids'] == ['id', 'b1', 'b2', 'c1']


def test_single_voxel_terminal_contour_survives_contact_sheet_resizing():
    volume=SimpleNamespace(data=np.full((160,160,3),-800,np.float32),spacing=np.ones(3))
    mask=np.zeros(volume.data.shape,np.uint8);mask[61,58,1]=1
    panel=agents._roi_image(volume,mask,2,1,np.zeros(3,int),np.array(mask.shape),(48,48))
    assert np.any(np.all(np.asarray(panel)==agents.COLORS[1],axis=2))


def test_actual_two_role_edit_chain_sends_current_mask_and_preserves_anchor(tmp_path, monkeypatch):
    from sinus_vlm import vlm
    case, mask = case_and_mask(tmp_path)
    original = mask.copy()
    selection = CaseSelection([dict(side='left', candidate_id=1), dict(side='right', candidate_id=2)],
        dict(usage={'total_tokens': 10}, response_id='identifier', raw_response={'reason': 'private identifier rationale'}))
    requests = []; phases = []
    def request(config, prompt, images, **kwargs):
        requests.append((prompt, list(images)))
        assert kwargs['output_schema'] == agents.REFINEMENT_SCHEMA
        if prompt.startswith('LOCAL MAXILLARY BOUNDARY AGENT'):
            decision = payload([edit()])
            response_id = 'boundary'
        else:
            assert prompt.startswith('CONTINUOUS MAXILLARY SLICE COORDINATOR')
            assert 'private identifier rationale' not in prompt
            decision = payload()
            response_id = 'coordinator'
        return json.dumps(decision), dict(response_id=response_id, usage={'total_tokens': 20})
    monkeypatch.setattr(vlm, '_request_model', request)
    selected, refined, audit = agents.refine_maxillary_mask(case, selection, mask, object(), phases.append)
    assert [p['phase'] for p in phases] == ['boundary_refining', 'slice_coordinating']
    assert len(requests) == 2 and selected.selections == selection.selections
    assert np.array_equal(mask, original)
    assert 0 < audit['change_statistics']['total_changed_voxels'] <= int(.12 * (mask == 1).sum())
    assert audit['boundary']['edits'][0]['status'] == 'applied'
    assert audit['coordinator']['change_statistics']['total_changed_voxels'] == 0
    validate_refined_mask(case.volume, original, refined)
    assert selected.provenance['usage']['total_tokens'] == 50
    assert selected.provenance['response_ids'] == ['identifier', 'boundary', 'coordinator']
    coverage = audit['coverage']
    consecutive_inputs = [p.name for p in requests[1][1] if p.name.startswith('consecutive_')]
    assert consecutive_inputs == [p['image'] for p in coverage['pages']]
    for name, expected in (('coarse', original), ('boundary', refined), ('coordinated', refined)):
        saved = nib.load(str(case.options.output / 'agent_refinement' / f'{name}_mask.nii.gz'))
        assert np.array_equal(np.asanyarray(saved.dataobj), expected)
        assert np.allclose(saved.affine, case.volume.original.affine)
    assert not (case.options.output / 'maxillary_mask.nii.gz').exists()


def test_boundary_error_prevents_coordinator_and_any_final_export(tmp_path, monkeypatch):
    from sinus_vlm import vlm
    case, mask = case_and_mask(tmp_path)
    calls = []
    def request(*args, **kwargs):
        calls.append(1)
        return json.dumps(payload([edit(option='arbitrary')])), {}
    monkeypatch.setattr(vlm, '_request_model', request)
    selection = CaseSelection([dict(side='left', candidate_id=1), dict(side='right', candidate_id=2)])
    with pytest.raises(ValueError): agents.refine_maxillary_mask(case, selection, mask, object())
    assert len(calls) == 1
    assert not (case.options.output / 'agent_refinement' / 'coordinated_mask.nii.gz').exists()
    assert not (case.options.output / 'maxillary_mask.nii.gz').exists()
