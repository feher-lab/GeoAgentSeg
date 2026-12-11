"""Nasal cavity (left, right) and pharynx: an instance that needs its own tools.

The nasal passages are thin and open, without a wall, into the pharynx, the nostrils
and the sinuses, so they are not among the basins (see ``nasal_cavity`` for the measured
ceiling). This instance reaches them the other way round, as what is left over:

1. ANCHORS    the two maxillary sinuses, from the task ``maxillary_sinus_generic``;
2. RESIDUAL   air inside the head that is not sinus;
3. DECISION   which bulbous parts (blobs) of the residual are other cavities - ethmoid
              cells, sphenoid and frontal sinus above, oral cavity below;
4. DECISION   the coronal plane where nasal cavity ends and pharynx begins: five planes
              around the posterior end of the septum;
5. DECISION   how wide the cavity may be above the sinus roofs (thin ethmoid cells);
6. SPLIT      left and right by reachability from each side (follows a deviated septum).

Every step is a generic operator or a generic decision; only the landmarks, the gates
and the wording below are about the nose.
"""
import numpy as np

from .. import landmarks, operators, render, scoring
from ..decision import LevelDecision, SelectionDecision
from ..operators import Grid
from ..pipeline import Task
from ..priors import anchor_frame
from ..spec import PLANES, Prior, Proposer, Target, TaskSpec, Window

BLOB_RADIUS_MM = 2.0            # opening radius that defines a bulbous part
ROOF = 0.75                     # fraction of the sinus height above which cells are not nasal cavity
SEPTUM_MIN_MM = 10.0            # a slice has a septum when the partition is at least this high
PLANE_OFFSETS_MM = (-4.0, -2.0, 0.0, 2.0, 4.0)
UPPER_WIDTHS_MM = (10.0, 8.0, 6.0, 4.0)
SEED_MARGIN_MM = 5.0
MIN_PIECE_ML = 0.03

SPEC = TaskSpec(
    name='nasal_airway',
    title='CT nasal cavity and pharynx',
    material='air region',
    targets=(
        Target('left_cavity', 1, 'the air of the PATIENT LEFT nasal cavity, from the nostril to the choana.',
               structure='nasal_cavity_left', gt_label=4),
        Target('right_cavity', 2, 'the air of the PATIENT RIGHT nasal cavity, from the nostril to the choana.',
               structure='nasal_cavity_right', gt_label=3),
        Target('pharynx', 3, 'the air column of the pharynx behind the choanae.', structure='pharynx', gt_label=5)),
    window=Window(-1200.0, -300.0),
    proposer=Proposer(operator='basins', exterior='envelope', envelope_close_mm=4.0),
    exclude=('maxillary sinus', 'ethmoid cells', 'sphenoid sinus', 'frontal sinus', 'oral cavity',
             'air outside the head'),
    primary_plane='coronal',
    view_note='Coronal landmarks: septum in the midline, turbinates on the lateral wall, hard palate below, '
              'ethmoid cells between the orbits above.',
    notes='Rules set on 3 NasalSeg scans (P001, P005, P008), not validated on the full set. The reference labels '
          'also cover mucosa, which an air mask cannot match.')

# The blob decision is a selection like any other: two "targets" that name what is NOT nasal cavity.
# Positions are measured in the frame of the two sinuses (0 = their floor / back wall, 1 = roof / front wall).
CELLS = TaskSpec(
    name='nasal_airway_other_cavities',
    title='CT nasal airway: neighbouring air cavities',
    material='bulbous air region',
    targets=(
        Target('cells_above', 1, 'air cells that are NOT nasal cavity and lie at or above the roof of the maxillary '
               'sinuses: ethmoid cells, sphenoid sinus, frontal sinus.', max_parts=12,
               prior=Prior(gates={'si': (ROOF, None)}, score={'log_volume': 1.0})),
        Target('cavity_below', 2, 'air that is NOT nasal cavity and lies below the hard palate: the oral cavity.',
               max_parts=4, prior=Prior(gates={'si': (None, -0.1), 'ap': (None, 1.0)}, score={'log_volume': 1.0}))),
    window=SPEC.window, primary_plane='coronal', view_note=SPEC.view_note, complete_missing=False,
    exclude=('nasal meatus', 'choana', 'nasal vestibule', 'pharynx'))


class NasalAirway(Task):
    def segment(self, ctx):
        scan = ctx.scan
        labelmap = np.zeros(scan.shape, dtype=np.uint8)
        sinus = ctx.subtask('maxillary_sinus_generic')
        if not np.any(sinus):
            ctx.warnings.append('No maxillary sinus was found, so there is no anchor for the nasal airway.')
            return labelmap
        if not (np.any(sinus == 1) and np.any(sinus == 2)):
            ctx.warnings.append('Only one maxillary sinus was found: midline and landmarks rest on one anchor.')
        frame = anchor_frame(scan, {'left': sinus == 1, 'right': sinus == 2}, fallback=ctx.frame)
        geometry = _Geometry(scan, frame, sinus > 0)
        region = operators.residual_region(scan, self.spec.window, exclude=[sinus > 0], margin_voxels=2,
                                           close_mm=self.spec.proposer.envelope_close_mm)
        truth = ctx.reference if all(t.name in ctx.reference for t in self.spec.targets) else None

        def score(masks):
            if truth is None:
                return None
            return float(np.mean([scoring.dice(masks[name], truth[name]) or 0.0 for name in truth]))

        # 3. which bulbous parts are other cavities
        components, candidates = operators.blobs(region, scan, BLOB_RADIUS_MM)
        excluded = np.zeros(scan.shape, dtype=bool)
        if candidates:
            images, extra, overlap = [], [], None
            grid = Grid(np.ones(3, dtype=int), scan.spacing, scan.data)
            if ctx.render:
                images = render.candidate_sheets(grid, components, candidates, ctx.output / 'candidate_views' / 'cavities',
                                                 PLANES['coronal'], self.spec.display_window)
                extra = render.candidate_sheets(grid, components, candidates, ctx.output / 'candidate_views' / 'cavities_3',
                                                window=self.spec.display_window, triplanar=True)
            if truth is not None:
                # Oracle value of excluding blobs: voxels outside every reference label that go,
                # minus reference voxels that go with them (0 = exclude nothing).
                wanted = np.any(list(truth.values()), axis=0)
                gain = {c['id']: int(np.count_nonzero((components == c['id']) & ~wanted))
                        - int(np.count_nonzero((components == c['id']) & wanted)) for c in candidates}
                overlap = lambda target, ids: float(sum(gain[i] for i in ids)) if target == 'cells_above' else 0.0
            choice = ctx.decide(SelectionDecision(CELLS, candidates, frame, images, extra, overlap, name='other_cavities'))
            excluded = np.isin(components, [i for ids in choice.values() for i in ids])
        airway = region & ~excluded

        # 4. the plane between nasal cavity and pharynx
        profile = landmarks.partition_height(airway, geometry.mid, scan.spacing,
                                             rows=slice(geometry.z_at(0.0), geometry.z_at(0.8) + 1))
        start = int(geometry.y_at(0.0) + 10.0 / scan.spacing[1])
        landmark = landmarks.run_end(profile, min(start, scan.shape[1] - 1), -1, SEPTUM_MIN_MM)
        if landmark is None:
            landmark = max(0, int(geometry.y_at(0.0) - 7.0 / scan.spacing[1]))
            ctx.warnings.append('No septum was found behind the sinuses: the plane is 7 mm behind their back wall.')
        planes = dict(zip('ABCDE', landmarks.plane_options(landmark, PLANE_OFFSETS_MM, scan.spacing[1], scan.shape[1])))
        results = {k: geometry.assemble(airway, y, None) for k, y in planes.items()}
        images = self._bands(ctx, 'choana_plane', airway, [airway & (geometry.Y < y) for y in planes.values()],
                             list(planes), PLANES['axial'])
        plane = ctx.decide(LevelDecision(
            self.spec, 'the coronal plane where the nasal cavities end and the pharynx begins',
            list(planes), 'C',
            'Behind the plane the air is pharynx, in front of it nasal cavity. The plane belongs at the posterior end '
            'of the nasal septum (the choanae). Option A is the most posterior plane; each later option moves it '
            'forward and gives its colour to the pharynx.',
            [dict(option=k, coronal_voxel=y, mm_from_septum_end=o) for (k, y), o in zip(planes.items(), PLANE_OFFSETS_MM)],
            images, {k: score(v) for k, v in results.items()} if truth is not None else None, name='choana_plane'))

        # 5. width above the sinus roofs
        widths = dict(zip('ABCD', UPPER_WIDTHS_MM))
        results = {'keep': geometry.assemble(airway, planes[plane], None),
                   **{k: geometry.assemble(airway, planes[plane], w) for k, w in widths.items()}}
        images = self._bands(ctx, 'upper_width', airway, [geometry.outside_cleft(airway, w) for w in widths.values()],
                             list(widths), PLANES['coronal'])
        upper = ctx.decide(LevelDecision(
            self.spec, 'how wide the nasal cavity may be above the roof of the maxillary sinuses',
            ['keep'] + list(widths), 'keep',
            'Above the sinus roofs the nasal cavity is a narrow cleft next to the septum; air further out there is '
            'usually ethmoid cells. An option removes the air above the roofs that lies further from the midline '
            'than its width.',
            [dict(option='keep')] + [dict(option=k, keep_within_mm_of_midline=w) for k, w in widths.items()],
            images, {k: score(v) for k, v in results.items()} if truth is not None else None, name='upper_width'))

        for target in self.spec.targets:
            labelmap[results[upper][target.name]] = target.label
        ctx.selected.update(other_cavities=sorted(int(i) for i in np.unique(components[excluded]) if i),
                            choana_plane=planes[plane], upper_width=upper)
        return labelmap

    def _bands(self, ctx, name, base, removed_masks, letters, axis):
        if not ctx.render:
            return []
        bands = np.zeros(base.shape, dtype=np.uint8)
        for k in range(len(removed_masks), 0, -1):         # nested: the first option to change a voxel names it
            bands[removed_masks[k - 1] & base] = k
        path = render.band_sheet(ctx.scan.data, ctx.scan.spacing, base & (bands == 0), bands, letters,
                                 ctx.output / 'option_views' / f'{name}.png', axis, self.spec.display_window,
                                 title=f'{name}: nested options')
        return [path] if path else []


class _Geometry:
    """Index-space helpers in the frame of the anchors (canonical RAS: +x right, +y anterior, +z superior)."""

    def __init__(self, scan, frame, anchors):
        self.scan, self.frame = scan, frame
        inverse = np.linalg.inv(scan.affine)
        centre = np.array(scan.shape) / 2.0

        def index(axis, world):
            point = scan.affine @ np.append(centre, 1.0)
            point[axis] = world
            return float((inverse @ point)[axis])

        self.mid = int(round(index(0, frame.midline_x_mm)))
        self._y = (index(1, frame.y_lo), index(1, frame.y_hi))
        self._z = (index(2, frame.z_lo), index(2, frame.z_hi))
        self.X = np.arange(scan.shape[0])[:, None, None]
        self.Y = np.arange(scan.shape[1])[None, :, None]
        self.Z = np.arange(scan.shape[2])[None, None, :]

    def y_at(self, fraction):
        return int(np.clip(round(self._y[0] + fraction * (self._y[1] - self._y[0])), 0, self.scan.shape[1] - 1))

    def z_at(self, fraction):
        return int(np.clip(round(self._z[0] + fraction * (self._z[1] - self._z[0])), 0, self.scan.shape[2] - 1))

    def outside_cleft(self, airway, width_mm):
        return airway & (self.Z > self.z_at(ROOF)) & (np.abs(self.X - self.mid) * self.scan.spacing[0] > width_mm)

    def assemble(self, airway, plane, width_mm):
        """{target: mask} for one plane position and one upper width (None = no limit)."""
        scan = self.scan
        keep = airway if width_mm is None else airway & ~self.outside_cleft(airway, width_mm)
        pharynx = operators.largest_component(keep & (self.Y < plane))
        nasal = keep & (self.Y >= plane)
        from scipy import ndimage as ndi
        labels, count = ndi.label(nasal)
        if count:
            # Drop specks, and pieces that lie wholly below the sinus floors within the depth of the
            # sinuses: air under the hard palate (oral cavity) that was too thin to be offered as a blob.
            sizes = np.bincount(labels.ravel())
            centres = ndi.center_of_mass(nasal, labels, range(1, count + 1))
            floor, front = self.z_at(0.0), self.y_at(1.0)
            nasal = np.isin(labels, [k for k in range(1, count + 1) if sizes[k] * scan.voxel_ml >= MIN_PIECE_ML
                                     and not (centres[k - 1][2] < floor and centres[k - 1][1] < front)])
        margin = int(round(SEED_MARGIN_MM / scan.spacing[0]))
        seeds = np.zeros(scan.shape, dtype=np.int32)
        seeds[:max(0, self.mid - margin)][nasal[:max(0, self.mid - margin)]] = 1
        seeds[self.mid + margin:][nasal[self.mid + margin:]] = 2
        sides = operators.split_by_seeds(nasal, seeds)
        return dict(left_cavity=sides == 1, right_cavity=sides == 2, pharynx=pharynx)


TASKS = [NasalAirway(SPEC)]
