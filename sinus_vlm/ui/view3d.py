"""The only image on the workbench: a rotatable 3D view of the current segmentation.

Shows the smoothed surfaces of the current revision. While a conversation edit is
waiting for confirmation it shows the PROPOSED surfaces with the changed voxels as
points (green = added, red = removed). Display only; no API call, no mask writes.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import streamlit as st

from ..visuals import COLORS, side_mesh

BACKGROUND = '#13222F'
ADDED, REMOVED = '#4ADE80', '#F87171'
SIDE_NAMES = {1: 'Patient left', 2: 'Patient right'}
CAMERAS = {'Front': dict(eye=dict(x=.2, y=1.85, z=.35), up=dict(x=0, y=0, z=1)),
           'Left': dict(eye=dict(x=-1.9, y=.25, z=.3), up=dict(x=0, y=0, z=1)),
           'Right': dict(eye=dict(x=1.9, y=.25, z=.3), up=dict(x=0, y=0, z=1)),
           'Top': dict(eye=dict(x=0, y=.3, z=2.0), up=dict(x=0, y=1, z=0))}


def _signature(path):
    stat = Path(path).stat()
    return f'{stat.st_size}:{stat.st_mtime_ns}'


def _load(path):
    image = nib.as_closest_canonical(nib.load(str(path)))
    data = np.asarray(np.asanyarray(image.dataobj), dtype=np.uint8)
    spacing = np.sqrt((image.affine[:3, :3] ** 2).sum(axis=0))
    return data, image.affine, spacing


@st.cache_data(max_entries=12, show_spinner=False)
def surfaces(mask_path, signature):
    """{label: (vertices_mm, faces)} of the smoothed meshes; cached per file version."""
    data, affine, spacing = _load(mask_path)
    output = {}
    for label in (1, 2):
        mesh = side_mesh(data, label, affine, spacing)
        if mesh is not None:
            output[label] = (np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32))
    return output


@st.cache_data(max_entries=6, show_spinner=False)
def changed_points(before_path, before_sig, after_path, after_sig, limit=6000):
    """World-mm coordinates of added / removed voxels between two masks."""
    before, affine, _ = _load(before_path)
    after, _, _ = _load(after_path)
    rng = np.random.default_rng(0)
    result = []
    for where in ((before == 0) & (after != 0), (before != 0) & (after == 0)):
        voxels = np.argwhere(where)
        if len(voxels) > limit:
            voxels = voxels[rng.choice(len(voxels), limit, replace=False)]
        result.append(nib.affines.apply_affine(affine, voxels).astype(np.float32) if len(voxels) else np.zeros((0, 3)))
    return tuple(result)


def figure(meshes, *, added=None, removed=None, opacity=1.0, height=640, translucent=(), view='Front'):
    import plotly.graph_objects as go
    fig = go.Figure()
    for label, (vertices, faces) in meshes.items():
        fig.add_trace(go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2], name=SIDE_NAMES[label], color='rgb' + str(COLORS[label]),
            opacity=opacity if label in translucent else 1.0, flatshading=False, showlegend=False, hoverinfo='name',
            lighting=dict(ambient=.42, diffuse=.85, specular=.3, roughness=.55, fresnel=.15),
            lightposition=dict(x=0, y=3000, z=2000)))
        top = vertices[np.argmax(vertices[:, 2])]
        fig.add_trace(go.Scatter3d(x=[top[0]], y=[top[1]], z=[top[2] + 6], mode='text', text=[SIDE_NAMES[label]],
                                   textfont=dict(color='#C9D6E0', size=12, family='IBM Plex Sans, Segoe UI, sans-serif'), showlegend=False, hoverinfo='skip'))
    for points, colour, name in ((added, ADDED, 'Added'), (removed, REMOVED, 'Removed')):
        if points is not None and len(points):
            fig.add_trace(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode='markers', name=name,
                                       marker=dict(size=2.6, color=colour, opacity=.95), showlegend=False))
    axis = dict(visible=False, showbackground=False)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=BACKGROUND,
                      legend=dict(font=dict(color='#C9D6E0'), x=.02, y=.98, bgcolor='rgba(0,0,0,0)'),
                      uirevision=view,
                      scene=dict(aspectmode='data', xaxis=axis, yaxis=axis, zaxis=axis, bgcolor=BACKGROUND,
                                 camera=CAMERAS.get(view, CAMERAS['Front']), uirevision=view))
    return fig


def placeholder(title, text, height=640):
    st.html(f'<div class="lightbox-empty" style="height:{height}px"><div><b>{title}</b><span>{text}</span></div></div>')


def render_3d(mask_path=None, *, proposal_mask=None, proposal_side=None, height=640, key='view3d', view='Front'):
    """Draw the current mask (or a pending proposal with its changes) in 3D."""
    if not mask_path or not Path(mask_path).is_file():
        placeholder('No segmentation yet', 'Choose a CT in the sidebar, then type “start” in the conversation.', height)
        return
    if proposal_mask and Path(proposal_mask).is_file():
        added, removed = changed_points(str(mask_path), _signature(mask_path), str(proposal_mask), _signature(proposal_mask))
        # Draw the SMALLER surface opaque so the changed voxels lie outside it and stay visible:
        # trimming -> the proposal; enlarging -> the current mask.
        shown = proposal_mask if len(removed) >= len(added) else mask_path
        fig = figure(surfaces(str(shown), _signature(shown)), added=added, removed=removed, height=height, view=view)
    else:
        fig = figure(surfaces(str(mask_path), _signature(mask_path)), height=height, view=view)
    st.plotly_chart(fig, width='stretch', key=key, config={'displaylogo': False, 'displayModeBar': False})
