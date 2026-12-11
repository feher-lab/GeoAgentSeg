from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from skimage.measure import marching_cubes
import nibabel as nib
import trimesh
import plotly.graph_objects as go

COLORS={1:(40,210,190),2:(255,148,65)}


def slice_image(data, axis, index, spacing, mask=None, size=(320,280)):
    plane_slice=[slice(None)]*3;plane_slice[axis]=int(index)
    plane=data[tuple(plane_slice)]
    gray=np.uint8(np.clip((plane+1000)/2000,0,1)*255)
    rgb=np.repeat(gray[...,None],3,axis=2)
    if mask is not None:
        labels=mask[tuple(plane_slice)]
        for label,color in COLORS.items():
            where=labels==label
            rgb[where]=(.45*rgb[where]+.55*np.array(color)).astype(np.uint8)
    # Horizontal = first remaining RAS axis, vertical = second (upward).
    im=Image.fromarray(np.flipud(np.transpose(rgb,(1,0,2))))
    remaining=[k for k in range(3) if k!=axis]
    physical=np.array(plane.shape)*np.asarray(spacing)[remaining]
    factor=min(size[0]/physical[0],size[1]/physical[1])
    im=im.resize(tuple(np.maximum(1,np.rint(physical*factor).astype(int))))
    canvas=Image.new('RGB',size,(15,22,32))
    canvas.paste(im,((size[0]-im.width)//2,(size[1]-im.height)//2))
    draw=ImageDraw.Draw(canvas)
    names={2:('L','R','A','P'),1:('L','R','S','I'),0:('P','A','S','I')}
    left,right,top,bottom=names[axis]
    draw.text((5,size[1]//2),left,fill='white');draw.text((size[0]-14,size[1]//2),right,fill='white')
    draw.text((size[0]//2,3),top,fill='white');draw.text((size[0]//2,size[1]-16),bottom,fill='white')
    return canvas


def candidate_pages(v,components,candidates,directory,planes='coronal'):
    """Numbered candidate sheets.

    planes='coronal' (primary): each row shows three CORONAL slices through the
    candidate (posterior, middle, anterior quarter of its extent).
    planes='triplanar' (supplementary, only after uncertainty): axial, coronal
    and sagittal slices through the candidate centre.
    """
    if planes not in ('coronal','triplanar'):
        raise ValueError('Candidate pages are coronal or triplanar.')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    paths=[]
    spacing=v.spacing*v.stride
    prefix='candidates' if planes=='coronal' else 'candidates_triplanar'
    for page in range((len(candidates)+3)//4):
        group=candidates[page*4:(page+1)*4]
        canvas=Image.new('RGB',(960,len(group)*322),(15,22,32));draw=ImageDraw.Draw(canvas)
        for row,c in enumerate(group):
            center=np.rint(np.array(c['center_voxel'])/v.stride).astype(int)
            center=np.clip(center,0,np.array(components.shape)-1)
            highlight=(components==c['id']).astype(np.uint8)
            if planes=='coronal':
                lo,hi=(np.array(c['bbox_voxel'][0])//v.stride,(np.array(c['bbox_voxel'][1])-1)//v.stride) \
                    if 'bbox_voxel' in c else (center,center)
                ys=[int(np.clip(round(lo[1]+f*(hi[1]-lo[1])),0,components.shape[1]-1)) for f in (.25,.5,.75)]
                panels=[(1,y) for y in ys]
                note='CORONAL posterior->anterior y='+','.join(str(int(y*v.stride[1])) for y in ys)
            else:
                panels=[(axis,center[axis]) for axis in (2,1,0)]
                note='axial | coronal | sagittal'
            title=f"Candidate {c['id']} | {c['volume_ml']:.2f} mL | RAS mm {c['center_ras_mm']} | {note}"
            draw.text((12,row*322+8),title,fill='white')
            for col,(axis,index) in enumerate(panels):
                canvas.paste(slice_image(v.small,axis,index,spacing,highlight), (col*320,row*322+34))
        path=directory/f'{prefix}_{page+1:02d}.png';canvas.save(path);paths.append(path)
    return paths


def overlay_preview(v,mask,path):
    loc=np.argwhere(mask>0)
    if not len(loc):
        return
    lo=loc.min(axis=0);hi=loc.max(axis=0)
    canvas=Image.new('RGB',(960,3*310),(15,22,32));draw=ImageDraw.Draw(canvas)
    for row,fraction in enumerate((.2,.5,.8)):
        center=np.rint(lo+(hi-lo)*fraction).astype(int)
        for col,axis in enumerate((2,1,0)):
            canvas.paste(slice_image(v.data,axis,center[axis],v.spacing,mask),(col*320,row*310+24))
            draw.text((col*320+12,row*310+6),f"{('Sagittal','Coronal','Axial')[axis]} voxel {center[axis]}",fill='white')
    canvas.save(path)


MESH_SMOOTH_MM=1.0      # Gaussian sigma (mm) applied to the binary mask before marching cubes
MESH_TAUBIN_ITERATIONS=12


def _surface(binary,spacing,smooth_mm):
    """Marching cubes on a gently blurred mask, then volume-preserving Taubin smoothing.

    The blur (anisotropic, in mm) removes the voxel staircase. The iso-level is chosen
    so the enclosed voxel count equals the mask's (volume-matched, ~0.44-0.5), which
    avoids the shrinkage a fixed 0.5 level causes on curved walls. Taubin (lambda/mu)
    smoothing then relaxes the remaining facets without Laplacian shrinkage. Only the
    mesh is smoothed: the NIfTI mask and every reported volume stay voxel-exact.
    """
    from scipy.ndimage import gaussian_filter
    pad=int(np.ceil(3*smooth_mm/np.min(spacing)))+2 if smooth_mm>0 else 1
    field=np.pad(binary.astype(np.float32),pad)
    level=.5
    if smooth_mm>0:
        field=gaussian_filter(field,sigma=smooth_mm/np.asarray(spacing,float),mode='constant')
        count=int(np.count_nonzero(binary))
        flat=field.ravel()
        level=float(np.clip(np.partition(flat,flat.size-count)[flat.size-count],.3,.6))
    verts,faces,_,_=marching_cubes(field,level=level,allow_degenerate=False)
    return verts-pad,faces


def side_mesh(mask,label,affine,spacing,smooth_mm=MESH_SMOOTH_MM,taubin_iterations=MESH_TAUBIN_ITERATIONS,loc=None):
    """Smoothed, watertight world-mm (RAS) mesh of one label, or None if absent."""
    loc=np.argwhere(mask==label) if loc is None else loc
    if not len(loc):
        return None
    lo=loc.min(axis=0);hi=loc.max(axis=0)+1
    sl=tuple(slice(a,b) for a,b in zip(lo,hi))
    verts,faces=_surface(mask[sl]==label,spacing,smooth_mm)
    verts=nib.affines.apply_affine(affine,verts+lo)
    mesh=trimesh.Trimesh(vertices=verts,faces=faces,process=True)
    if smooth_mm>0 and taubin_iterations:
        trimesh.smoothing.filter_taubin(mesh,lamb=.5,nu=.53,iterations=int(taubin_iterations))
    # The affine may reverse handedness; correct face winding after transform.
    mesh.fix_normals()
    return mesh


def export_meshes(v,mask,directory,smooth_mm=MESH_SMOOTH_MM,taubin_iterations=MESH_TAUBIN_ITERATIONS):
    directory=Path(directory);fig=go.Figure();stats={}
    voxel_ml=abs(np.linalg.det(v.canonical.affine[:3,:3]))/1000
    for label,side in ((1,'left'),(2,'right')):
        loc=np.argwhere(mask==label)
        if not len(loc):
            continue
        lo=loc.min(axis=0);hi=loc.max(axis=0)+1
        mesh=side_mesh(mask,label,v.canonical.affine,v.spacing,smooth_mm,taubin_iterations,loc)
        mesh.export(directory/f'{side}_maxillary.stl')
        mesh.export(directory/f'{side}_maxillary.ply')
        color='rgb'+str(COLORS[label])
        fig.add_trace(go.Mesh3d(x=mesh.vertices[:,0],y=mesh.vertices[:,1],z=mesh.vertices[:,2],
            i=mesh.faces[:,0],j=mesh.faces[:,1],k=mesh.faces[:,2],name=f'{side} (label {label})',
            color=color,opacity=.9,showscale=False,showlegend=True,flatshading=False,
            lighting=dict(ambient=.45,diffuse=.8,specular=.25,roughness=.6,fresnel=.1)))
        mask_ml=float(len(loc)*voxel_ml)
        mesh_ml=float(abs(mesh.volume)/1000) if mesh.is_watertight else None
        stats[side]=dict(vertices=len(mesh.vertices),faces=len(mesh.faces),watertight=bool(mesh.is_watertight),
            touches_volume_boundary=bool(np.any(lo==0) or np.any(hi==mask.shape)),
            smoothing=dict(gaussian_sigma_mm=smooth_mm,iso_level='volume_matched' if smooth_mm>0 else 0.5,taubin_iterations=int(taubin_iterations) if smooth_mm>0 else 0,
                           note='display/printing mesh only; mask and volumes are voxel-exact'),
            mask_volume_ml=round(mask_ml,3),mesh_volume_ml=None if mesh_ml is None else round(mesh_ml,3),
            mesh_volume_difference_pct=None if mesh_ml is None else round(100*(mesh_ml-mask_ml)/mask_ml,2))
    fig.update_layout(title='Maxillary air spaces · RAS coordinates (mm) · unreviewed',
        template='plotly_dark',scene=dict(aspectmode='data',xaxis_title='R + (mm)',
        yaxis_title='A + (mm)',zaxis_title='S + (mm)'),margin=dict(l=0,r=0,t=55,b=0))
    fig.write_html(str(directory/'model_3d.html'),include_plotlyjs=True,full_html=True)
    return stats
