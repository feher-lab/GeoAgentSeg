import json
from types import SimpleNamespace
import nibabel as nib
import numpy as np
import pytest
import trimesh
from sinus_vlm.core import load_volume,save_native_mask,propose,segment,validate_selection
from sinus_vlm.visuals import export_meshes
from sinus_vlm.pipeline import run


def phantom(tmp_path,affine=None):
    data=np.zeros((64,64,64),dtype=np.float32)
    data[12:26,38:54,8:24]=-950
    data[38:52,38:54,8:24]=-950
    if affine is None: affine=np.diag([1.,1.,1.5,1.])
    img=nib.Nifti1Image(data,affine);img.header.set_xyzt_units('mm')
    path=tmp_path/'ct.nii.gz';nib.save(img,path)
    return path


def test_native_orientation_and_scaling_round_trip(tmp_path):
    aff=np.array([[0,-.6,0,20],[-.7,0,0,30],[0,0,1.2,-10],[0,0,0,1.]])
    p=phantom(tmp_path,aff);v=load_volume(p)
    mask=np.zeros(v.data.shape,np.uint8);mask[2:7,12:19,4:10]=2
    out=tmp_path/'mask.nii.gz';native=save_native_mask(v,mask,out)
    saved=nib.load(out)
    assert saved.shape==v.original.shape
    assert saved.get_data_dtype()==np.uint8
    assert np.allclose(saved.affine,v.original.affine)
    assert np.array_equal(nib.as_closest_canonical(saved).get_fdata(),mask)
    assert np.array_equal(saved.get_fdata(),native)


def test_segmentation_selects_two_separate_air_spaces(tmp_path):
    v=load_volume(phantom(tmp_path));components,candidates=propose(v)
    assert len(candidates)==2
    selections=[dict(side='left' if c['center_voxel'][0]<32 else 'right',candidate_id=c['id']) for c in candidates]
    mask=segment(v,components,candidates,selections)
    assert set(np.unique(mask))=={0,1,2}
    assert np.all(v.data[mask>0]<-300)
    assert not np.any(mask[28:36])


@pytest.mark.parametrize('payload',[
    {'selections':[{'side':'left','candidate_id':99}]},
    {'selections':[{'side':'left','candidate_id':1,'confidence':float('nan')}]},
    {'selections':[{'side':'left','candidate_id':1},{'side':'right','candidate_id':1}]},
    {'selections':[{'side':'left','candidate_id':True}]},
])
def test_invalid_model_output_is_rejected(payload):
    with pytest.raises(ValueError): validate_selection(payload,[{'id':1}])


def test_mesh_uses_world_mm_coordinates(tmp_path):
    aff=np.diag([.5,.75,2.,1.]);aff[:3,3]=[25,-40,100]
    v=load_volume(phantom(tmp_path,aff));mask=np.zeros(v.data.shape,np.uint8)
    mask[10:20,20:30,5:15]=1
    stats=export_meshes(v,mask,tmp_path,smooth_mm=0)
    mesh=trimesh.load(tmp_path/'left_maxillary.ply')
    assert stats['left']['watertight']
    assert np.allclose(mesh.extents,[5,7.5,20],atol=1e-4)
    assert np.allclose(mesh.bounds[0],[29.75,-25.375,109],atol=1e-4)


def test_default_mesh_is_smoothed_but_keeps_position_and_volume(tmp_path):
    aff=np.diag([.5,.5,1.,1.])
    v=load_volume(phantom(tmp_path,aff));mask=np.zeros(v.data.shape,np.uint8)
    x,y,z=np.indices(mask.shape)
    mask[((x-32)*.5)**2+((y-32)*.5)**2+((z-32)*1.)**2<=7**2]=1
    (tmp_path/'raw').mkdir()
    export_meshes(v,mask,tmp_path/'raw',smooth_mm=0)
    smooth=export_meshes(v,mask,tmp_path)
    a=trimesh.load(tmp_path/'raw'/'left_maxillary.ply');b=trimesh.load(tmp_path/'left_maxillary.ply')
    assert smooth['left']['watertight'] and smooth['left']['smoothing']['gaussian_sigma_mm']==1.0
    assert abs(smooth['left']['mesh_volume_difference_pct'])<2
    assert np.allclose(a.centroid,b.centroid,atol=.3)
    # Smoothness: dihedral angles between neighbouring faces shrink a lot.
    angle=lambda m:float(np.mean(m.face_adjacency_angles))
    assert angle(b)<.5*angle(a)


def test_explicit_intensity_offset(tmp_path):
    p=phantom(tmp_path)
    assert np.allclose(load_volume(p,-1000).data,load_volume(p).data-1000)


def test_network_mode_requires_explicit_upload_flag(tmp_path):
    with pytest.raises(ValueError,match='allow-upload'):
        run('does-not-exist.nii',tmp_path/'out',mode='vlm')


