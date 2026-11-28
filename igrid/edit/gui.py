"""Interactive editor (editor.py): the viser GUI, its panels and top bar and the 2-D selection overlay drawn on the
rendered view."""

import argparse
import html
import os
import signal
import socket
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import viser

from igrid.edit import session
from igrid.edit.session import VoxelLayer, session_root, sessions
from igrid.paths import ROOT

# --- selection overlay ---

EDGES = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def outline(mask, width):
    """Pixels within `width` of the mask boundary, outside the mask (torch bool (H, W))."""
    if width <= 0:
        return torch.zeros_like(mask)
    m = mask.float()[None, None]
    grown = F.max_pool2d(m, 2 * width + 1, 1, width)[0, 0] > 0
    return grown & ~mask


def highlight(image, coverage, colour, alpha=0.45, outline_px=2, outline_colour=None):
    """Tint the covered pixels towards `colour` and outline the selection's silhouette. Coverage (the opacity share of
    the selected voxels per pixel) is smoothed over 5 x 5 pixels and the mask closed by 2 pixels first, so that the
    outline follows the selected part rather than every gap between voxels."""
    out = torch.as_tensor(image).float().clone()
    cov = torch.as_tensor(coverage, device=out.device).float().clamp(0, 1)[None, None]
    smooth = F.avg_pool2d(cov, 5, 1, 2, count_include_pad=False)[0, 0]
    mask = F.max_pool2d((smooth > 0.3).float()[None, None], 5, 1, 2)
    mask = (-F.max_pool2d(-mask, 5, 1, 2))[0, 0] > 0.5  # closing: dilate then erode
    c = torch.tensor(colour, device=out.device).float()
    f = (alpha * torch.maximum(smooth, mask.float() * 0.6).clamp(0, 1))[..., None]
    out = out * (1 - f) + c * f
    edge = outline(mask, int(outline_px))
    out[edge] = torch.tensor(outline_colour or colour, device=out.device).float()
    return out.clamp(0, 1)


def _segment(canvas, p, q, colour, width):
    from PIL import ImageDraw

    ImageDraw.Draw(canvas).line([tuple(p), tuple(q)], fill=tuple(int(255 * v) for v in colour), width=width)


def project_points(cam, points):
    """Pixel coordinates (x right, y down; continuous, pixel centres at +0.5) and depth of world points."""
    c2w = cam.c2w.detach().cpu().numpy().astype(np.float64)
    q = (np.asarray(points, np.float64) - c2w[:3, 3]) @ c2w[:3, :3]
    z = q[:, 2]
    return np.stack([cam.fx_val * q[:, 0] / z + cam.cx_val, cam.fy_val * q[:, 1] / z + cam.cy_val], 1), z


def draw_lines(image, cam, segments, colour, width=2):
    """Draw world-space segments [(p, q)] (skipped when behind the camera) on a float image; returns a new image."""
    from PIL import Image

    array = (np.clip(np.nan_to_num(np.asarray(image)), 0, 1) * 255 + 0.5).astype(np.uint8)
    canvas = Image.fromarray(array)
    for p, q in segments:
        uv, z = project_points(cam, np.stack([p, q]))
        if (z > 0).all() and np.isfinite(uv).all() and np.abs(uv).max() < 1e6:
            _segment(canvas, uv[0], uv[1], colour, width)
    return np.asarray(canvas, np.float32) / 255


def box_segments(corners):
    return [(corners[a], corners[b]) for a, b in EDGES]


def draw_polygon(image, points, colour, width=2, closed=False, marks=None):
    from PIL import Image, ImageDraw

    array = (np.clip(np.asarray(image), 0, 1) * 255 + 0.5).astype(np.uint8)
    canvas = Image.fromarray(array)
    draw = ImageDraw.Draw(canvas)
    fill = tuple(int(255 * v) for v in colour)
    pts = [tuple(map(float, p)) for p in points]
    if len(pts) > 1:
        draw.line(pts + ([pts[0]] if closed else []), fill=fill, width=width)
    for x, y in pts if marks is None else [tuple(map(float, p)) for p in marks]:
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], outline=fill, width=2)
    return np.asarray(canvas, np.float32) / 255


# --- top bar ---

RENDER_DISPLAYS = {
    'RGB': 'RGB',
    'R': 'Reflectance R',
    'S': 'Shading S',
    'Labels': 'Labels',
}  # top bar -> view tab Display
VOXEL_DISPLAYS = {
    'R': 'Reflectance R',
    'S': 'Shading S',
    'R×S': 'R × S',
    'Labels': 'Labels',
}  # top bar -> view tab voxel Color
UNIT_KEYS = (
    ('voxel', 'Voxel', '1'),
    ('region', 'Region', '2'),
    ('material', 'Material', '3'),
    ('appearance', 'Appearance', '4'),
)
COMPARE = {'Color only': 'chroma', 'Color + brightness': 'lab'}
ACTIONS = ('↶ Undo', '↷ Redo', 'Undo all', 'Clear selection', 'New material')
DRAW_OPTIONS = {  # top-bar Draw row per drawing state (kind, stage)
    None: ('Polygon', 'Cut'),  # Cut: line or plane, chosen in the cut panel
    ('polygon', 'points'): ('Done', 'Cancel'),
    ('cut', 'points'): ('Done', 'Cancel'),
    ('cut', 'pick'): ('Selected → new material', 'Keep selected only', 'Delete selected', 'Cancel'),
    ('plane', 'points'): ('Done', 'Cancel'),
    ('plane', 'pick'): ('Selected → new material', 'Keep selected only', 'Delete selected', 'Cancel'),
}
PLANE_COLOUR = (90, 200, 255)  # the current cutting plane (translucent)
PLANE_OTHER_COLOUR = (150, 160, 180)  # the other cutting planes (fainter)
MAX_PLANES = 8
CUT_CHOICES = ('Selected → new material', 'Keep selected only', 'Delete selected')
NO_LABELS = 'No-label mode (these weights have no usable labels): select by voxel, polygon or cut only'


CURRENT_STYLE = (
    '{ border-color: var(--ig-accent) !important; box-shadow: inset 0 0 0 1px var(--ig-accent) !important; '
    'color: var(--ig-accent) !important; background: var(--ig-accent-soft) !important; }'
)


def current_css(groups):
    """Style sheet that outlines the current option of button groups :
    groups are (handle, options, current) triples. The group is found by its label (<label for=uuid>), the button by
    its position."""
    rules = [
        f'.mantine-Flex-root:has(> * > * > label[for="{handle._impl.uuid}"]) '
        f'.mantine-Button-root:nth-child({options.index(current) + 1})'
        for handle, options, current in groups
        if current in options
    ]
    return f'<style>{", ".join(rules)} {CURRENT_STYLE}</style>' if rules else ''


def set_css(html_handle, css):
    if html_handle.content != css:  # unchanged: no message to the browser
        html_handle.content = css


class TopBar:
    """Floating bar at the top of the view: what is shown (rendered image or voxel grid, each with its contents), the
    selection unit (keys 1 / 2 / 3), undo / redo (Ctrl+Z / Ctrl+Y) / undo all / clear, new material, drawing (polygon /
    cut; the cut isolates the selection) and the status line."""

    def __init__(self, panels):
        self.p = panels
        gui = panels.server.gui
        self.panel = gui.add_panel()
        with self.panel.add_tab('Tools', viser.Icon.TOOLS):
            self.render = gui.add_button_group(
                'Render', tuple(RENDER_DISPLAYS), hint='Volume-rendered image: RGB, reflectance, shading or labels'
            )
            self.voxel = gui.add_button_group(
                'Voxels',
                tuple(VOXEL_DISPLAYS),
                hint=('Voxel grid: reflectance, shading, R×S (diffuse color) or labels of each voxel'),
            )
            self.unit = gui.add_button_group(
                'Select',
                tuple(name for _, name, _ in UNIT_KEYS),
                hint=(
                    'What a click selects (keys 1 / 2 / 3 / 4); Appearance: voxels of similar color (as '
                    'currently displayed)'
                ),
            )
            self.tolerance = gui.add_slider(
                'Tolerance',
                1,
                100,
                1,
                30,
                visible=False,
                hint=(
                    'Appearance: how close counts as the same color (%); dragging redoes the last appearance selection'
                ),
            )
            self.compare = gui.add_dropdown(
                'Compare',
                list(COMPARE),
                initial_value='Color only',
                visible=False,
                hint=(
                    'Color only: chromaticity, unaffected by shading and shadows, but cannot tell white / '
                    'gray / black apart; Color + brightness: Lab color difference'
                ),
            )
            self.actions = gui.add_button_group(
                'Operation',
                ACTIONS,
                hint='↶ Undo (Ctrl+Z) / ↷ Redo (Ctrl+Y): inside an operation in progress (drawing, cutting, '
                'plane adjustments), only its own steps (one drag = one step); otherwise finished '
                'operations in time order (edits, selection changes, whole cuts). Undo all: undo every edit, back to the original model. New material: '
                'the selection becomes a new material and region at every level',
            )
            self.draw = gui.add_button_group(
                'Draw',
                DRAW_OPTIONS[None],
                hint=(
                    'Polygon: click points to enclose and select a surface; Cut: split the selection (line '
                    'or plane, chosen in the cut panel); Esc cancels'
                ),
            )
            self.status = gui.add_html('')
            self.marks = panels.server.gui.add_html('')  # outline of the current options
        self.panel.float(x=16, y=16, width=620)
        units = {name: key for key, name, _ in UNIT_KEYS}
        self.render.on_click(lambda event: self.p.set_display('render', event.target.value))
        self.voxel.on_click(lambda event: self.p.set_display('voxels', event.target.value))
        self.unit.on_click(lambda event: self.p.set_tool('unit', units[event.target.value]))
        self.actions.on_click(lambda event: self.action(event.target.value, event.client))
        self.draw.on_click(lambda event: self.p.draw_action(event.target.value, event.client))
        self.tolerance.on_update(lambda _: self.p.select.reapply_appearance())
        self.compare.on_update(lambda _: self.p.select.reapply_appearance())
        gui.add_command('Cancel drawing', hotkey='escape').on_trigger(
            lambda event: (
                self.p.draw_action('Cancel', event.client)
                if self.p.draw
                else (self.p.edit.stop_pick('S pick canceled') if self.p.edit.picking_s else None)
            )
        )
        for key, name, hotkey in UNIT_KEYS:
            command = gui.add_command(f'Select by {name}', hotkey=hotkey)
            command.on_trigger((lambda k: lambda _: self.p.set_tool('unit', k))(key))
        gui.add_command('Undo', hotkey='Z', modifier='cmd/ctrl').on_trigger(lambda _: self.action('↶ Undo'))
        gui.add_command('Redo', hotkey='Y', modifier='cmd/ctrl').on_trigger(lambda _: self.action('↷ Redo'))
        self.show()

    def action(self, what, client=None):
        if what in ('↶ Undo', '↷ Redo'):
            back = what == '↶ Undo'
            if self.p.draw is not None:  # while drawing: the steps of this drawing only
                self.p.draw_step(back)
            elif back:
                self.p.records.undo()
            else:
                self.p.records.redo()
        elif what == 'Undo all':
            self.p.records.undo_all(client)
        elif what == 'Clear selection':
            self.p.select.clear()
        elif what == 'New material':
            if not self.p.labelled():
                self.p.app.say(NO_LABELS, error=True)
                return
            self.p.select.new_material()

    def show(self):
        """Outline the current display and unit; the drawing row follows the drawing state."""
        tool, v = self.p.tool, self.p.view_tab
        render = next((k for k, m in RENDER_DISPLAYS.items() if m == v.mode_dd.value), None)
        voxel = next((k for k, m in VOXEL_DISPLAYS.items() if m == v.voxel_colour.value), None)
        voxels = tool['view'] == 'voxels'
        set_css(
            self.marks,
            current_css(
                [
                    (self.render, tuple(RENDER_DISPLAYS), None if voxels else render),
                    (self.voxel, tuple(VOXEL_DISPLAYS), voxel if voxels else None),
                    (self.unit, tuple(name for _, name, _ in UNIT_KEYS), UNITS[tool['unit']]),
                ]
            ),
        )
        self.tolerance.visible = self.compare.visible = tool['unit'] == 'appearance'
        d = self.p.draw
        if self.p.plane_panel is not None:
            self.p.plane_panel.show()
        options = DRAW_OPTIONS[None if d is None else (d['kind'], d['stage'])]
        if not self.p.labelled():
            options = tuple(o for o in options if o != 'Selected → new material')
        self.draw.options = options


class Gesture:
    """Groups continuous changes (a slider or handle drag) into one undo step of an operation: the first
    change of a gesture calls `save` with the state before it; the gesture ends after GESTURE_IDLE seconds without a
    change (or at end())."""

    def __init__(self):
        self.active, self.timer = False, None

    def change(self, save):
        if not self.active:
            save()
            self.active = True
        if self.timer is not None:
            self.timer.cancel()
        self.timer = threading.Timer(GESTURE_IDLE, self.end)
        self.timer.daemon = True
        self.timer.start()

    def end(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        self.active = False


class UpFrame:
    """Directions by angles relative to the scene's up direction (cutting plane panel): azimuth of the main
    direction n around up, its elevation above the horizontal and a roll of the second direction u about n."""

    def __init__(self, up):
        up = np.asarray(up, np.float64)
        self.up = up / np.linalg.norm(up)
        axis = np.eye(3)[int(np.argmin(np.abs(self.up)))]  # the world axis least aligned with up: azimuth 0
        self.east = axis - axis @ self.up * self.up
        self.east /= np.linalg.norm(self.east)
        self.north = np.cross(self.up, self.east)

    def rotation(self, azimuth, elevation, roll):
        """Columns u, v, n (u x v = n) from the angles in degrees."""
        phi, theta, psi = np.radians([azimuth, elevation, roll])
        horizontal = np.cos(phi) * self.east + np.sin(phi) * self.north
        n = np.cos(theta) * horizontal + np.sin(theta) * self.up
        u0 = -np.sin(phi) * self.east + np.cos(phi) * self.north  # horizontal, perpendicular to n
        v0 = np.cross(n, u0)
        u = np.cos(psi) * u0 + np.sin(psi) * v0
        return np.stack([u, np.cross(n, u), n], 1)

    def angles(self, rot, azimuth):
        """Inverse of rotation (degrees); `azimuth` is kept when n is vertical (undefined there)."""
        u, n = rot[:, 0], rot[:, 2]
        theta = np.degrees(np.arcsin(np.clip(n @ self.up, -1, 1)))
        phi = azimuth
        if abs(n @ self.up) < 1 - 1e-6:
            phi = float(np.degrees(np.arctan2(n @ self.north, n @ self.east)) % 360)
        r = np.radians(phi)
        u0 = -np.sin(r) * self.east + np.cos(r) * self.north
        v0 = np.cross(n, u0)
        psi = np.degrees(np.arctan2(u @ v0, u @ u0))
        return phi, theta, psi


CUT_METHODS = {'Line': 'cut', 'Plane': 'plane'}  # cut panel mode -> drawing kind


class PlanePanel:
    """Floating cut panel under the top bar while cutting (mode: line or plane). Plane: the plane's orientation relative to the
    scene's up direction (azimuth and elevation of the normal, rotation in the plane), a shift along the normal, the
    centre and the size, of the current plane (several planes: a dropdown, add / delete). Kept in sync with the drag
    controls both ways; dragging a plane makes it the current one."""

    def __init__(self, panels):
        self.p = panels
        gui = panels.server.gui
        self.syncing = False  # values set by the program (viser runs callbacks on assignment too)
        self.anchor = None  # centre the Normal offset slider is measured from (placement, drag or typed centre)
        self.frame = UpFrame(panels.app.up)
        self.panel = gui.add_panel(visible=False)
        with self.panel.add_tab('Cut', viser.Icon.SCISSORS):
            self.method = gui.add_button_group(
                'Mode',
                tuple(CUT_METHODS),
                hint=(
                    'Line: click points along where to split, cut as seen on '
                    'screen; Plane: place adjustable cutting planes'
                ),
            )
            self.marks = panels.server.gui.add_html('')  # outline of the current method
            self.current = gui.add_dropdown(
                'Current plane', ['Plane 1'], hint=('The panel and handles act on the current plane (bright)')
            )
            self.manage = gui.add_button_group(
                'Plane',
                ('Add plane', 'Delete plane'),
                hint='Add: click the object to place another plane (same direction and size as the current '
                f'one), at most {MAX_PLANES}; Done cuts the selection with all planes',
            )
            self.azimuth = gui.add_slider(
                'Normal azimuth', 0.0, 360.0, 0.1, 0.0, hint=('Angle of the normal about the scene up axis (°)')
            )
            self.elevation = gui.add_slider(
                'Normal elevation',
                -90.0,
                90.0,
                0.1,
                0.0,
                hint=('Angle between the normal and the horizontal (°): 0 = vertical plane, ±90 = horizontal plane'),
            )
            self.roll = gui.add_slider(
                'In-plane rotation',
                -180.0,
                180.0,
                0.1,
                0.0,
                hint=('Rotation about the normal (°); only changes the extent of the finite plane'),
            )
            self.shift = gui.add_slider(
                'Normal offset',
                -100.0,
                100.0,
                0.5,
                0.0,
                hint=('Shift along the normal (voxels), from where it was placed, dragged or centered'),
            )
            self.centre = gui.add_vector3(
                'Center', (0.0, 0.0, 0.0), step=0.001, hint='World coordinates of the plane center'
            )
            self.width = gui.add_slider('Width', 2, 400, 1, 40, hint='Width of the cutting plane (voxels)')
            self.height = gui.add_slider('Height', 2, 400, 1, 40, hint='Height of the cutting plane (voxels)')
            self.snap = gui.add_button_group(
                'Quick',
                ('Horizontal', 'Vertical', 'Face view', 'Snap 15°'),
                hint=(
                    'Horizontal: normal up; Vertical: elevation 0; Face view: normal along the view '
                    'direction; Snap: round the three angles to 15°'
                ),
            )
        self.plane_controls = (
            self.current,
            self.manage,
            self.azimuth,
            self.elevation,
            self.roll,
            self.shift,
            self.centre,
            self.width,
            self.height,
            self.snap,
        )
        self.panel.float(x=16, y=330, width=380)
        self.method.on_click(lambda event: self.p.cut_method(CUT_METHODS[event.target.value]))
        for handle in (self.azimuth, self.elevation, self.roll, self.shift):
            handle.on_update(lambda _: self.to_handle())
        self.centre.on_update(lambda _: self.centre_typed())
        self.width.on_update(lambda _: self.size_changed())
        self.height.on_update(lambda _: self.size_changed())
        self.snap.on_click(lambda event: self.snap_to(event.target.value, event.client))
        self.current.on_update(lambda _: self.current_chosen())
        self.manage.on_click(lambda event: self.p.plane_manage(event.target.value))

    def show(self):
        d = self.p.draw
        cutting = d is not None and d['kind'] in ('cut', 'plane') and d['stage'] == 'points'
        self.panel.visible = cutting
        if not cutting:
            return
        current = next(k for k, v in CUT_METHODS.items() if v == d['kind'])
        set_css(self.marks, current_css([(self.method, tuple(CUT_METHODS), current)]))
        planes = d['kind'] == 'plane' and bool(d['planes'])
        for handle in self.plane_controls:
            handle.visible = planes

    def plane(self):
        """The current plane (dict: name, handle, w, h in voxels) or None."""
        d = self.p.draw
        if d is None or d['kind'] != 'plane' or not d['planes']:
            return None
        return d['planes'][d['active']]

    def handle(self):
        plane = self.plane()
        return None if plane is None else plane['handle']

    def size_changed(self):
        plane = self.plane()
        if self.syncing or plane is None:
            return
        self.p.plane_change()
        plane['w'], plane['h'] = self.width.value, self.height.value
        self.p.update_plane(plane)
        self.p.plane_changed()

    def current_chosen(self):
        if self.syncing or self.plane() is None or self.current.value not in self.current.options:
            return
        self.p.set_active(list(self.current.options).index(self.current.value))

    def set_values(self, **values):
        self.syncing = True
        try:
            for name, value in values.items():
                getattr(self, name).value = value
        finally:
            self.syncing = False

    def rotation(self):
        """Columns: width axis u, height axis v, normal n (u x v = n) from the three angles."""
        return self.frame.rotation(self.azimuth.value, self.elevation.value, self.roll.value)

    def angles(self, rot):
        """Inverse of rotation (the azimuth of a horizontal plane is kept)."""
        return self.frame.angles(rot, self.azimuth.value)

    def from_handle(self):
        """The controls were placed or dragged: read their pose into the panel."""
        import viser.transforms as vtf

        handle = self.handle()
        if handle is None:
            return
        rot = vtf.SO3(np.asarray(handle.wxyz, np.float64)).as_matrix()
        phi, theta, psi = self.angles(rot)
        self.anchor = np.array(handle.position, np.float64)  # a copy: viser updates its array in place
        d, plane = self.p.draw, self.plane()
        names = tuple(f'Plane {k + 1}' for k in range(len(d['planes'])))
        self.syncing = True
        try:
            self.current.options = names
        finally:
            self.syncing = False
        self.set_values(
            current=names[d['active']],
            width=plane['w'],
            height=plane['h'],
            azimuth=round(phi, 1),
            elevation=round(theta, 1),
            roll=round(psi, 1),
            shift=0.0,
            centre=tuple(float(x) for x in self.anchor),
        )
        self.show()

    def to_handle(self):
        """A slider moved: pose the controls (and the sheet, their child)."""
        import viser.transforms as vtf

        handle = self.handle()
        if self.syncing or handle is None or self.anchor is None:
            return
        self.p.plane_change()
        rot = self.rotation()
        centre = self.anchor + self.shift.value * self.p.draw['unit'] * rot[:, 2]
        handle.wxyz = vtf.SO3.from_matrix(rot).wxyz
        handle.position = centre
        self.set_values(centre=tuple(float(x) for x in centre))
        self.p.plane_changed()

    def centre_typed(self):
        if self.syncing or self.handle() is None:
            return
        self.anchor = np.array(self.centre.value, np.float64)
        self.set_values(shift=0.0)
        self.to_handle()

    def snap_to(self, what, client):
        import viser.transforms as vtf

        if self.handle() is None:
            return
        if what == 'Horizontal':
            self.set_values(elevation=90.0)
        elif what == 'Vertical':
            self.set_values(elevation=0.0)
        elif what == 'Snap 15°':
            rounded = {k: 15.0 * round(getattr(self, k).value / 15.0) for k in ('azimuth', 'elevation', 'roll')}
            rounded['azimuth'] %= 360
            self.set_values(**rounded)
        elif what == 'Face view' and client is not None:
            rot = vtf.SO3(np.asarray(client.camera.wxyz, np.float64)).as_matrix()  # x right, y down, z forward
            phi, theta, psi = self.angles(rot)
            self.set_values(azimuth=round(phi, 1), elevation=round(theta, 1), roll=round(psi, 1))
        self.to_handle()


# --- panels ---

REFERENCES = ROOT / 'assets/paintings'  # editor images: public-domain paintings (assets/paintings/CREDITS.md)
PRESETS = dict(
    zip(
        (
            'Gold',
            'Cobalt blue',
            'Crimson',
            'Emerald',
            'Violet',
            'Orange',
            'Teal',
            'Rose',
            'Sky blue',
            'Yellow-green',
            'Ultramarine',
            'Coral',
        ),
        (
            (0.92, 0.70, 0.14),
            (0.18, 0.36, 0.80),
            (0.82, 0.16, 0.22),
            (0.14, 0.62, 0.34),
            (0.52, 0.24, 0.76),
            (0.94, 0.46, 0.12),
            (0.08, 0.56, 0.62),
            (0.84, 0.20, 0.58),
            (0.30, 0.62, 0.92),
            (0.66, 0.78, 0.12),
            (0.30, 0.18, 0.70),
            (0.95, 0.40, 0.38),
        ),
    )
)
UNITS = dict(voxel='Voxel', region='Region', material='Material', appearance='Appearance')
COMBINE_NAMES = dict(replace='New', add='Add', subtract='Remove', intersect='Intersect')
MODES = {
    'RGB': 'rgb',
    'Reflectance R': 'reflectance',
    'Shading S': 'shading',
    'Residual': 'residual',
    'Opacity': 'opacity',
    'Labels': 'labels',
}
VOXEL_COLOURS = {'Reflectance R': 'reflectance', 'Shading S': 'shading', 'R × S': 'rs', 'Labels': 'labels'}
VOXEL_SCOPES = ('Visible in renders', 'All surface voxels', 'Selection')
KINDS = {'Material': 'material', 'Region': 'region'}
S_OPS = ['Scale', 'Set']  # S' = factor S, or S' = a value (e.g. picked from other voxels)
HELP = (
    ('Click', 'Select by the selection unit; click empty space to deselect'),
    ('Ctrl/⌘ + click', 'Toggle: adds unselected voxels, removes selected ones (appearance mode: adds only)'),
    ('Alt + click', 'Remove from the selection'),
    ('1 / 2 / 3 / 4', 'Selection unit: voxel / region / material / appearance'),
    (
        'Appearance (4)',
        'Click selects voxels of similar color (as displayed; within the selection, if any); Alt + click '
        'removes, Ctrl + click adds; tolerance in the top bar',
    ),
    (
        'Ctrl/⌘ + Z / Y',
        '↶ Undo / ↷ Redo: inside an operation in progress (drawing, cutting), only its own '
        'steps (one drag = one step; after undoing every piece pick of a cut, the next undo goes back to '
        'before Done); otherwise finished operations in time order (edits, selection changes, whole cuts). '
        'A new operation after an undo clears the redo history; Undo all undoes '
        'edits only',
    ),
    (
        'Draw → Polygon',
        (
            'Clears the selection; click points on the object (the line follows the surface voxels); Done '
            'selects the enclosed surface (then Ctrl / Alt + click to add / remove)'
        ),
    ),
    (
        'Draw → Cut',
        'The selection is isolated; choose the method in the cut panel. Line: click points along where to '
        'split. Plane: click the object to place a plane, adjust it with its handles or the panel; more '
        'planes can be added. After Done, click the pieces to process (Ctrl + click for more, Alt + click '
        'to remove), then New material, Keep or Delete',
    ),
    (
        'Rotate while drawing',
        'Points stay on their voxels and the line follows the object; a cut uses the view at Done',
    ),
    ('Esc', 'Cancel drawing'),
    ('Drag', 'Rotate the view (Orbit: around the scene center; Free: turn in place)'),
    ('Right-drag / wheel', 'Pan / zoom (in Free view the wheel barely moves; use W/S)'),
    ('W / S, A / D', 'Forward / back, left / right (click the view first for keyboard focus)'),
    ('Q / E', 'Down / up'),
    ('Arrow keys', 'Turn the view'),
)
CAMERA_MODES = ('Orbit', 'Free')
FREE_PIVOT = 0.01  # free view: orbit pivot this fraction of the scene distance in front of the camera


# HTML helpers ------------------------------------------------------------------------------------------------------------
def esc(text):
    return html.escape(str(text))


def note(text):
    return f'<div class="ig-note">{text}</div>'


def heading(gui, title, text=None, more=None):
    """Section title; text: a short line under it; more: the full explanation, folded behind a ? next to the title
    (a click on the title shows it)."""
    sub = f'<div class="ig-sub">{text}</div>' if text else ''
    if more:
        return gui.add_html(
            f'<div class="ig-heading"><details><summary><span class="ig-h">{title}</span><span class="ig-q">?</span>'
            f'{sub}</summary><div class="ig-more">{more}</div></details></div>'
        )
    return gui.add_html(f'<div class="ig-heading"><div class="ig-h">{title}</div>{sub}</div>')


def card(rows):
    cells = ''.join(f'<tr><td class="ig-k">{k}</td><td>{v}</td></tr>' for k, v in rows)
    return f'<div class="ig-card"><table>{cells}</table></div>'


def level_label(level):
    """Shown name of a label level (a multiple of the KDE bandwidth H, as in the paper): '1' -> 'H', '2' -> '2H'."""
    return 'H' if level == '1' else f'{level}H'


def level_of(label):
    """The label level of a shown name (level_label inverse)."""
    return label[:-1] or '1'


def rgb255(c):
    return tuple(int(round(v * 255)) for v in np.clip(c, 0, 1))


def images():
    found = (
        sorted(p for p in REFERENCES.glob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        if REFERENCES.is_dir()
        else []
    )
    return {p.stem: p for p in found}


class Panels:
    def __init__(self, app):
        import viser

        self.app, self.e, self.server = app, app.editor, app.server
        self.tool = dict(view='render', unit='voxel', combine='replace')  # added / removed with Ctrl / Alt
        self.draw = None  # drawing: dict(kind='polygon' | 'cut', stage='points' | 'pick', ...)
        self.isolate = None  # while cutting: bool mask of the isolated selection (the rest is a ghost)
        self.isolation_version = 0
        self.rendered = None
        self.topbar = None
        gui = self.server.gui
        m = self.e.meta
        gui.add_html(
            f'<div class="ig-title">{esc(m["scene"])}'
            f'<span class="ig-sub">{esc(m["dataset"])} · {esc(m["seed_folder"])}</span></div>'
        )
        tabs = gui.add_tab_group()
        with tabs.add_tab('Edit', viser.Icon.PALETTE):
            self.edit = EditTab(self, gui)
            self.select = SelectTab(self, gui)
            self.edit.more(gui)
        with tabs.add_tab('Correct', viser.Icon.ADJUSTMENTS):
            self.correct = CorrectionTab(self, gui)
        with tabs.add_tab('More', viser.Icon.DOTS):
            with gui.add_folder('History'):
                self.records = RecordTab(self, gui)
            self.export = ExportTab(self, gui)
            with gui.add_folder('View', expand_by_default=False):
                self.view_tab = ViewTab(self, gui)
        self.plane_panel = None
        self.cut_kind = 'cut'  # method of the next cut: 'cut' (line) or 'plane' (cut panel mode)
        self.topbar = TopBar(self)
        self.plane_panel = PlanePanel(self)
        self.voxels = VoxelLayer(self.server)
        self.ghosts = VoxelLayer(self.server, '/ghosts')  # voxels outside the isolation
        self.voxel_key = self.ghost_key = None
        self.inspect_node = self.draw_node = None
        scene = self.server.scene
        scene.on_click()(lambda ev: self.click(ev, None))
        scene.on_click(modifier='cmd/ctrl')(lambda ev: self.click(ev, 'add'))
        scene.on_click(modifier='alt')(lambda ev: self.click(ev, 'subtract'))
        self.refresh(model=True)

    # Tools -----------------------------------------------------------------------------------------------------------
    def labelled(self):
        return bool(self.e.meta.get('has_labels', True))

    def set_tool(self, key, value):
        if key == 'unit' and value in ('region', 'material') and not self.labelled():
            self.app.say(NO_LABELS, error=True)
            return
        if self.tool[key] == value:
            return
        self.tool[key] = value
        if key == 'view':
            self.view_tab.changed()
        self.select.describe()
        self.topbar.show()
        names = dict(
            render='Render',
            voxels='Voxel grid',
            voxel='Select by voxel',
            region='Select by region',
            material='Select by material',
            appearance=(
                'Select by appearance: click to select voxels of similar color (within the selection, if '
                'any); Alt + click removes, Ctrl + click adds'
            ),
        )
        self.app.say(names[value])

    def set_display(self, view, key):
        """Top-bar display button: a content of the rendered image (view tab Display) or of the voxel grid (voxel Color)."""
        v = self.view_tab
        if key == 'Labels' and not self.labelled():
            self.app.say(NO_LABELS, error=True)
            return
        handle, value = (v.mode_dd, RENDER_DISPLAYS[key]) if view == 'render' else (v.voxel_colour, VOXEL_DISPLAYS[key])
        if handle.value != value:
            handle.value = value  # its update redraws and marks the bar
        if self.tool['view'] != view:
            self.set_tool('view', view)
        self.topbar.show()

    def voxel_view(self):
        return self.tool['view'] == 'voxels'

    # Status ----------------------------------------------------------------------------------------------------------
    def status(self):
        if self.topbar is None:
            return
        e = self.e
        count = int(e.selected.sum())
        saved = '<span class="ig-warn">Unsaved</span>' if e.dirty and e.layers else 'Saved'
        what = esc(self.select.description) if count and self.select.description else ''
        drawing = self.draw_note()
        message = (
            f'<div class="ig-message ig-drawing">{esc(drawing)}</div>'
            if drawing
            else f'<div class="ig-message{" ig-error" if self.app.error else ""}">{esc(self.app.message)}</div>'
        )
        if not self.labelled():
            message += (
                '<div class="ig-message ig-faint">No-label mode: regions, materials and label '
                'displays are unavailable</div>'
            )
        self.topbar.status.content = (
            f'<div class="ig-status"><div class="ig-row"><span>Selection <b>{count:,}</b> voxels{" · " + what if what else ""}'
            f'</span><span class="ig-faint">Edits <b>{len(e.layers)}</b> · {saved}</span></div>{message}</div>'
        )

    def refresh(self, model=False, selection=False):
        self.status()
        self.select.describe()
        self.edit.refresh()
        self.correct.refresh()
        self.update_draw_overlay()
        if model:
            self.records.refresh()
        self.update_voxels()
        self.update_inspect()

    # Voxel grid ------------------------------------------------------------------------------------------------------
    def voxel_rows(self, scope):
        e = self.e
        if scope == 'Selection':
            return e.selection()
        if scope == 'All surface voxels':
            return e.surface_rows[e.fields['density'][e.surface_rows, 0] > 0]
        rows = self.rendered
        return rows[e.fields['density'][rows, 0] > 0]

    def update_voxels(self):
        v, e = self.view_tab, self.e
        overlay_only = not self.voxel_view() and v.overlay.value
        if self.ghost_key is not None and (not self.voxel_view() or self.isolate is None):
            self.ghosts.clear()
            self.ghost_key = None
        if not self.voxel_view() and not overlay_only:
            if self.voxel_key is not None:
                self.voxels.clear()
                self.voxel_key = None
            return
        scope = 'Selection' if overlay_only else v.voxel_scope.value
        if scope == 'Visible in renders' and self.rendered is None:
            self.compute_rendered()
            return
        # real cubes for the selection scope and while cutting (few voxels; point squares let layers show through)
        cubes = v.voxel_shape.value == 'Cubes' or scope == 'Selection' or self.isolate is not None
        key = (
            scope,
            cubes,
            v.voxel_edges.value and cubes,
            int(v.voxel_limit.value),
            e.geometry_version,
            e.selection_version if scope == 'Selection' else None,
            self.isolation_version,
        )
        with self.app.lock:
            rows = self.voxel_rows(scope) if key != self.voxel_key or self.isolate is not None else None
            if self.isolate is not None and rows is not None:
                inside = self.isolate[rows]
                rows, ghost_rows = rows[inside], rows[~inside]
                if self.voxel_view() and self.ghost_key != key:
                    self.ghosts.build(  # translucent cubes (merged into blocks above CUBE_LIMIT)
                        e, ghost_rows, 'cubes', v.voxel_size.value, int(v.voxel_limit.value), opacity=GHOST_OPACITY
                    )
                    self.ghost_key = key
            if key != self.voxel_key:
                info = self.voxels.build(
                    e,
                    rows,
                    'cubes' if cubes else 'points',
                    v.voxel_size.value,
                    int(v.voxel_limit.value),
                    v.voxel_edges.value,
                )
                self.voxel_key = key
                v.voxel_note.content = note(
                    f'{info["shown"]:,} '
                    + (
                        f'merged blocks ({info["block"]}, {info.get("voxels", 0):,} voxels in all)'
                        if info['factor'] > 1
                        else 'voxels'
                    )
                    + ('; too many voxels (over 50,000), edges not drawn' if info.get('edges', 0) is None else '')
                )
            piece = None if self.draw is None else self.draw.get('piece')
            highlight = piece if piece is not None else e.selected  # a cut: only the clicked side
            self.voxels.paint(
                e,
                VOXEL_COLOURS[v.voxel_colour.value],
                v.label_kind(),
                v.label_level(),
                highlight if v.show_highlight.value or piece is not None else None,
                v.highlight_colour(),
                max(HIGHLIGHT_FILL, 0.5),
            )
            if self.ghost_key is not None:
                self.ghosts.paint(e, VOXEL_COLOURS[v.voxel_colour.value], v.label_kind(), v.label_level())

    def compute_rendered(self):
        """Rendered-voxel set (Editor.rendered_voxels; cached in the bundle), computed once in its own thread (started
        when the editor is ready, so it is usually done before the voxel grid is first shown); the voxel grid is drawn
        when it is ready."""
        import threading

        if getattr(self, '_rendering', False):
            return
        self._rendering = True
        self.app.say('Finding the voxels visible in renders…')

        def work():
            try:
                shown = [-1]

                def progress(f):  # every 10 %
                    if int(10 * f) > shown[0]:
                        shown[0] = int(10 * f)
                        self.app.say(f'Finding the voxels visible in renders {100 * f:.0f}%')

                self.rendered = self.e.rendered_voxels(progress, lock=self.app.lock)
                self.app.say(f'Voxels visible in renders: {len(self.rendered):,}')
            except Exception as error:
                self.app.say(f'Could not find the visible voxels: {error}')
            finally:
                self._rendering = False
            self.app.changed()

        threading.Thread(target=work, daemon=True).start()

    def update_inspect(self):
        row = self.app.inspected
        if self.inspect_node is not None:
            self.inspect_node.remove()
            self.inspect_node = None
        if row is None or not self.voxel_view():
            return
        corners = self.e.voxel_corners(row)
        segments = np.array([[corners[a], corners[b]] for a, b in EDGES], np.float32)
        self.inspect_node = self.server.scene.add_line_segments(
            '/inspect', segments, (255, 216, 0), thickness=3.0, thickness_units='screen'
        )

    # Pointer ---------------------------------------------------------------------------------------------------------
    def view(self, client):
        return self.app.views.get(client.client_id)

    def click(self, event, modifier):
        view = self.view(event.client)
        if view is None:
            return
        x, y = event.screen_pos
        voxels = self.voxel_view()
        if self.draw is not None:
            self.draw_click(view, event, modifier)
            return
        if self.edit.picking_s:  # picking S from the view: read the clicked voxel, keep the selection
            if not voxels and view.cam is None:
                return

            def pick_s():
                if voxels:
                    row = self.voxels.pick(event.ray_origin, event.ray_direction)
                else:
                    cam, pick, _ = view.pick()
                    row = session.at_pixel(pick, x * cam.width, y * cam.height, 3)
                return self.edit.picked_shading(row)

            self.app.run('Pick S', pick_s)
            return
        if not voxels and view.cam is None:
            return
        combine = modifier or self.tool['combine']

        def work():
            if voxels:
                row = self.voxels.pick(event.ray_origin, event.ray_direction)
            else:
                cam, pick, _ = view.pick()
                row = session.at_pixel(pick, x * cam.width, y * cam.height, 3)
            if row is None:  # empty space: in "new" mode a plain click clears the selection
                if modifier is None and combine == 'replace':
                    self.app.inspected = None
                    self.select.show_voxel(None)
                    return self.select.commit(
                        torch.zeros(self.e.capacity, dtype=torch.bool, device=self.e.device), 'replace', ''
                    )
                return 'No voxel selected'
            self.app.inspected = row
            self.select.show_voxel(row)
            mode = combine
            if modifier == 'add' and self.tool['unit'] != 'appearance' and bool(self.e.selected[row]):
                mode = 'subtract'  # Ctrl + click toggles: a selected voxel removes its unit from the selection
            return self.select.by_unit([row], mode, click=True)

        self.app.run('Select', work, selection=True)

    # Isolation (while cutting) ---------------------------------------------------------------------------------------
    def set_isolation(self, mask):
        """Isolate `mask` (None: no isolation): the rest becomes a ghost (rendered image: faded behind it; voxel grid:
        translucent cubes) and cannot be clicked."""
        self.isolate = None if mask is None else mask.clone()
        self.isolation_version += 1
        self.update_voxels()
        self.app.redraw()

    # Drawing (top bar Draw) -------------------------------------------------------------------------------------------
    # The points are voxels (a click on the object), so the line stays on the object when the view turns. Polygon: the
    # points are joined by shortest paths along the surface voxels and the enclosed surface is filled; cut: the line
    # through the points, seen from the view at Done, splits the isolated selection into two sides at every depth.
    def draw_note(self):
        """Status text of the drawing mode (None outside it)."""
        d = self.draw
        if d is None:
            return None
        count = len(d['anchors'])
        if d['kind'] == 'plane' and d['stage'] == 'points':
            if not d['planes']:
                return 'Plane cut: click the object to place a plane'
            if d['adding']:
                return f'Click the object to place plane {len(d["planes"]) + 1}'
            return f'{len(d["planes"])} planes: adjust with the handles or the panel, then Done'
        if d['stage'] == 'pick':
            if d.get('piece') is None:
                return 'Click the piece to process (Ctrl + click for more)'
            return (
                f'{len(d["picked"])} pieces selected ({int(d["piece"].sum()):,} voxels): New material, Keep or Delete'
            )
        if d['kind'] == 'polygon':
            return f'Polygon: {count} points; Done selects the enclosed surface'
        return f'Line cut: {count} points; click along where to split, then Done'

    def draw_camera(self, view):
        """The view at the moment of a drawing button: the last full frame (rendered image) or the current view."""
        if self.voxel_view():
            return view.camera(1.0)
        return view.cam if view.cam is not None else view.camera(self.app.display_scale())

    def draw_world(self):
        """World points of the drawn line: the clicked voxels (cut) or the surface paths between them, closed
        (polygon)."""
        d = self.draw
        if d is None or not d['anchors']:
            return None
        e = self.e
        if d['kind'] == 'cut':
            rows = np.asarray(d['anchors'], np.int64)
        else:
            parts = [np.asarray(d['anchors'][:1], np.int64)] + list(d['paths'])
            if len(d['anchors']) > 2:
                key = (d['anchors'][-1], d['anchors'][0])
                if d.get('closing_key') != key:
                    d['closing'], d['closing_key'] = session.surface_path(e, *key, d['surface']), key
                parts.append(d['closing'])
            rows = np.concatenate(parts)
        return e.grid_to_world(e.coords[torch.as_tensor(rows, device=e.device)]).cpu().numpy()

    def start_draw(self, kind):
        if kind in ('cut', 'plane') and not self.e.selected.any():
            self.app.say('A cut works on the selection: first select the region or material to split', error=True)
            return
        if self.edit.picking_s:  # drawing ends a pending S pick
            self.edit.stop_pick()
        self.draw = dict(
            kind=kind,
            stage='points',
            anchors=[],
            paths=[],
            surface=session.surface_mask(self.e),
            planes=[],  # plane: dicts name, handle, w, h (voxels), in placing order
            active=0,
            adding=False,
            serial=0,
            redo=[],  # steps undone in the points stage: ('point', row, path), ('planes', state), ('pick',)
            pick_undo=[],  # earlier picked sets in the pick stage
            pick_redo=[],
            plane_undo=[],  # plane states before each change (move, rotate, resize per gesture; add; delete)
            plane_state=dict(active=0, planes=[]),  # the state after the last change (a drag reports the moved pose)
            gesture=Gesture(),
        )
        if kind in ('cut', 'plane'):
            self.set_isolation(self.e.selected)
        else:  # the polygon is the new selection: the old one goes away at once (the result is one undo step)
            self.e.mark_selection()
            self.select.commit(
                torch.zeros(self.e.capacity, dtype=torch.bool, device=self.e.device), 'replace', '', remember=False
            )
            self.update_voxels()
        self.topbar.show()
        name = dict(polygon='Polygon', cut='Cut', plane='Plane cut')[kind]
        self.app.say(self.draw_note(), toast=f'{name} mode')
        self.update_draw_overlay()
        self.app.redraw()

    def stop_draw(self, message=None):
        self.remove_planes()
        self.draw = None
        if self.isolate is not None:
            self.isolate = None
            self.isolation_version += 1
        self.topbar.show()
        self.update_draw_overlay()
        self.update_voxels()
        if message:
            self.app.say(message)
        self.app.redraw()

    def update_draw_overlay(self):
        """Voxel grid: the drawn line as screen-fixed lines just in front of the current camera (recomputed when the
        view moves; the rendered image draws it into the frame)."""
        if self.draw_node is not None:
            self.draw_node.remove()
            self.draw_node = None
        if self.draw is None or not self.voxel_view():
            return
        world = self.draw_world()
        view = next(iter(self.app.views.values()), None)
        if world is None or view is None:
            return
        cam = view.camera(1.0)
        c2w = cam.c2w.detach().cpu().numpy().astype(np.float64)
        q = (world - c2w[:3, 3]) @ c2w[:3, :3]
        q = q[q[:, 2] > 1e-6]
        if not len(q):
            return
        depth = 0.05 * self.app.focus_distance(c2w)
        pts = c2w[:3, 3] + (q / q[:, 2:3] * depth) @ c2w[:3, :3].T  # on a plane just in front of the camera
        pts = pts.astype(np.float32)
        closed = self.draw['kind'] == 'polygon' and len(self.draw['anchors']) > 2
        pairs = list(zip(pts[:-1], pts[1:])) + ([(pts[-1], pts[0])] if closed else [])
        tick = 0.006 * depth  # a cross at every clicked point
        anchors = pts if self.draw['kind'] == 'cut' else pts[:1]
        for p in anchors:
            pairs += [(p - c2w[:3, 0] * tick, p + c2w[:3, 0] * tick), (p - c2w[:3, 1] * tick, p + c2w[:3, 1] * tick)]
        if not pairs:
            return
        rgb = tuple(int(255 * v) for v in POLYGON_COLOUR)
        self.draw_node = self.server.scene.add_line_segments(
            '/draw', np.asarray(pairs, np.float32), rgb, thickness=3.0, thickness_units='screen'
        )

    def draw_row(self, view, event):
        """The voxel under a click (None on empty space)."""
        if self.voxel_view():
            return self.voxels.pick(event.ray_origin, event.ray_direction)
        x, y = event.screen_pos
        cam, pick, _ = view.pick()
        return session.at_pixel(pick, x * cam.width, y * cam.height, 3)

    def draw_click(self, view, event, modifier=None):
        d = self.draw

        def work():
            row = self.draw_row(view, event)
            if d['kind'] == 'plane' and d['stage'] == 'points':
                if d['planes'] and not d['adding']:  # placed: moved by its controls (a drag may also report a click)
                    return self.draw_note()
                if row is None:
                    raise UserError('Click on the object: the plane goes at the clicked voxel')
                self.plane_change(gesture=False)
                self.place_plane(row, self.draw_camera(view))
                self.plane_changed()
                d['redo'].clear()
                return self.draw_note()
            if d['stage'] == 'pick':
                side = 0 if row is None else int(d['sides'][row])
                if side == 0 and d['kind'] == 'plane':
                    raise UserError('Click a piece of the selection')
                if side == 0:  # not on the selection: the side of the click relative to the line in this view
                    cam = self.draw_camera(view)
                    x, y = event.screen_pos
                    pts = self.project_anchors(cam)
                    side = int(
                        session.polyline_side(pts, torch.tensor([[x * cam.width - 0.5, y * cam.height - 0.5]]))[0]
                    )
                picked = set(d.get('picked', ()))
                d['pick_undo'].append(set(picked))
                d['pick_redo'].clear()
                if modifier == 'add':  # Ctrl: add the piece, or remove it when already picked
                    picked ^= {side}
                elif modifier == 'subtract':  # Alt: remove the piece
                    picked.discard(side)
                else:
                    picked = {side}
                self.set_picked(picked)
                return self.draw_note()
            if row is None:
                raise UserError('Click on the object: points must be on voxels')
            if d['kind'] == 'polygon':
                row = session.snap_to_surface(self.e, row, d['surface'])
                if d['anchors']:
                    d['paths'].append(session.surface_path(self.e, d['anchors'][-1], row, d['surface'])[1:])
            d['anchors'].append(row)
            d['redo'].clear()
            self.update_draw_overlay()
            return self.draw_note()

        self.app.run('Point', work)

    # Cutting plane: a translucent rectangle under viser transform controls (drag to move / rotate)
    def voxel_size(self, row):
        """Mean world edge of the voxel `row` (LLFF voxels are not cubes)."""
        c = self.e.voxel_corners(row)
        return float(np.mean([np.linalg.norm(c[4] - c[0]), np.linalg.norm(c[2] - c[0]), np.linalg.norm(c[1] - c[0])]))

    def place_plane(self, row, cam, pose=None, size=None):
        """A new plane centred at the voxel `row`: oriented as the current plane (the first one: facing the camera
        `cam`, in-plane axes screen right / down), or at `pose` (position, wxyz; a redone plane); it becomes the
        current plane."""
        import viser.transforms as vtf

        e, d = self.e, self.draw
        if pose is None:
            centre = e.grid_to_world(e.coords[int(row)][None]).cpu().numpy()[0]
            current = self.plane_panel.plane()
            if current is not None:
                wxyz = np.array(current['handle'].wxyz, np.float64)
                size = size or (current['w'], current['h'])
            else:
                c2w = cam.c2w.detach().cpu().numpy().astype(np.float64)
                wxyz = vtf.SO3.from_matrix(c2w[:3, :3]).wxyz
            if 'unit' not in d:
                d['unit'] = self.voxel_size(row)
        else:
            centre, wxyz = pose
        w, h = size or (self.plane_panel.width.value, self.plane_panel.height.value)
        name = f'/cut_plane_{d["serial"]}'
        d['serial'] += 1
        handle = self.server.scene.add_transform_controls(
            name, scale=0.6 * max(w, h) * d['unit'], position=centre, wxyz=wxyz, depth_test=False
        )
        plane = dict(name=name, handle=handle, w=w, h=h)
        handle.on_update(lambda _: self.plane_dragged(plane))
        d['planes'].append(plane)
        d['active'], d['adding'] = len(d['planes']) - 1, False
        self.update_plane()
        self.plane_panel.from_handle()
        self.topbar.show()

    def plane_dragged(self, plane):
        d = self.draw
        if d is None or d['kind'] != 'plane' or not any(p is plane for p in d['planes']):
            return
        k = next(i for i, p in enumerate(d['planes']) if p is plane)
        self.plane_change()
        if k != d['active']:
            self.set_active(k)
        else:
            self.plane_panel.from_handle()
        self.plane_changed()

    def set_active(self, k):
        d = self.draw
        if d is None or not 0 <= k < len(d['planes']):
            return
        d['active'] = k
        self.update_plane()
        self.plane_panel.from_handle()

    def update_plane(self, plane=None):
        """Redraw the rectangles (a child of their controls, so they follow them) at their size; the current plane
        bright, the others faint."""
        d = self.draw
        if d is None or d['kind'] != 'plane':
            return
        for k, p in enumerate(d['planes']):
            if plane is not None and p is not plane:
                continue
            active = k == d['active']
            w, h = p['w'] * d['unit'], p['h'] * d['unit']
            self.server.scene.add_box(
                f'{p["name"]}/sheet',
                PLANE_COLOUR if active else PLANE_OTHER_COLOUR,
                (w, h, 0.25 * d['unit']),
                opacity=0.35 if active else 0.15,
                side='double',
                cast_shadow=False,
                receive_shadow=False,
            )
            p['handle'].scale = 0.6 * max(w, h)

    def remove_plane(self, plane):
        d = self.draw
        self.server.scene.remove_by_name(plane['name'])
        d['planes'] = [p for p in d['planes'] if p is not plane]
        d['active'] = min(d['active'], max(len(d['planes']) - 1, 0))
        if d['planes']:
            self.update_plane()
            self.plane_panel.from_handle()
        self.plane_panel.show()
        self.topbar.show()

    def cut_method(self, kind):
        """Cut panel mode: switch between line and plane while placing (the points or planes so far are dropped; the
        isolated selection stays)."""
        d = self.draw
        self.cut_kind = kind
        if d is None or d['kind'] not in ('cut', 'plane') or d['stage'] != 'points' or d['kind'] == kind:
            self.plane_panel.show()
            return
        self.remove_planes()
        d.update(kind=kind, anchors=[], paths=[], active=0, adding=False, redo=[], plane_undo=[])
        d['plane_state'] = dict(active=0, planes=[])
        self.plane_panel.show()
        self.topbar.show()
        self.app.say(self.draw_note())
        self.update_draw_overlay()
        self.app.redraw()

    def remove_planes(self):
        d = self.draw
        if d is not None:
            for p in d['planes']:
                self.server.scene.remove_by_name(p['name'])
            d['planes'] = []
        self.plane_panel.show()

    def plane_manage(self, what):
        d = self.draw
        if d is None or d['kind'] != 'plane' or d['stage'] != 'points':
            return
        if what == 'Add plane':
            if len(d['planes']) >= MAX_PLANES:
                self.app.say(f'At most {MAX_PLANES} planes', error=True)
                return
            d['adding'] = True
        elif what == 'Delete plane' and d['planes']:
            self.plane_change(gesture=False)
            self.remove_plane(d['planes'][d['active']])
            self.plane_changed()
        self.app.say(self.draw_note())

    def plane_frames(self):
        """Centre, rotation (columns: width axis, height axis, normal) and world width, height of every plane."""
        import viser.transforms as vtf

        d = self.draw
        return [
            (
                np.array(p['handle'].position, np.float64),
                vtf.SO3(np.asarray(p['handle'].wxyz, np.float64)).as_matrix(),
                p['w'] * d['unit'],
                p['h'] * d['unit'],
            )
            for p in d['planes']
        ]

    def plane_snapshot(self):
        d = self.draw
        planes = [
            (np.array(p['handle'].position, np.float64), np.array(p['handle'].wxyz, np.float64), p['w'], p['h'])
            for p in d['planes']
        ]
        return dict(active=d['active'], planes=planes)

    def plane_change(self, gesture=True):
        """Before a plane change: the state after the previous change becomes an undo step (one per drag gesture,
        Gesture); a new change drops what could be redone."""
        d = self.draw
        if d is None or d['kind'] != 'plane':
            return

        def save():
            d['plane_undo'].append(d['plane_state'])
            d['redo'] = []

        if gesture:
            d['gesture'].change(save)
        else:
            d['gesture'].end()
            save()

    def plane_changed(self):
        """After a plane change: remember the state (the next change's undo step)."""
        d = self.draw
        if d is not None and d['kind'] == 'plane':
            d['plane_state'] = self.plane_snapshot()

    def restore_planes(self, state):
        d = self.draw
        for p in d['planes']:
            self.server.scene.remove_by_name(p['name'])
        d['planes'] = []
        for position, wxyz, w, h in state['planes']:
            self.place_plane(None, None, pose=(position, wxyz), size=(w, h))
        d['active'] = min(state['active'], max(len(d['planes']) - 1, 0))
        d['plane_state'] = self.plane_snapshot()
        if d['planes']:
            self.update_plane()
            self.plane_panel.from_handle()
        self.plane_panel.show()
        self.topbar.show()

    def draw_step(self, back):
        """Ctrl+Z / Ctrl+Y while drawing: the steps of this drawing. Pick stage: the clicks on pieces, then back to
        before Done (the planes / points stay); points stage: the last point, or the last plane change (a move, turn
        or resize per drag gesture, an added or deleted plane)."""
        d = self.draw
        if d['stage'] == 'pick':
            if back and d['pick_undo']:
                d['pick_redo'].append(set(d['picked']))
                self.set_picked(d['pick_undo'].pop())
            elif back:  # no click left: back to placing (planes / points kept), Done again with Ctrl+Y
                d.update(stage='points', sides=None, piece=None, picked=set(), pick_undo=[], pick_redo=[])
                d['redo'].append(('pick',))
                self.plane_panel.show()
                self.topbar.show()
                self.update_voxels()
            elif d['pick_redo']:
                d['pick_undo'].append(set(d['picked']))
                self.set_picked(d['pick_redo'].pop())
            else:
                self.app.say('Nothing to redo')
                return
        elif back:
            if d['kind'] == 'plane' and d['plane_undo']:
                d['gesture'].end()
                d['redo'].append(('planes', self.plane_snapshot()))
                self.restore_planes(d['plane_undo'].pop())
            elif d['kind'] != 'plane' and d['anchors']:
                row = d['anchors'].pop()
                path = d['paths'].pop() if d['paths'] and len(d['paths']) >= len(d['anchors']) else None
                d['redo'].append(('point', row, path))
            else:
                self.app.say('Nothing to undo in this drawing (Cancel leaves it)')
                return
        else:
            if not d['redo']:
                self.app.say('Nothing to redo')
                return
            step = d['redo'].pop()
            if step[0] == 'pick':
                redo = d['redo']
                self.draw_action('Done', None, view=d.get('view'))
                d['redo'] = redo
                return
            if step[0] == 'planes':
                d['plane_undo'].append(self.plane_snapshot())
                self.restore_planes(step[1])
            else:
                if step[2] is not None:
                    d['paths'].append(step[2])
                d['anchors'].append(step[1])
        self.app.say(self.draw_note())
        self.update_draw_overlay()
        self.app.redraw()

    def set_picked(self, picked):
        d = self.draw
        d['picked'] = picked
        ids = torch.tensor(sorted(picked), dtype=d['sides'].dtype, device=d['sides'].device)
        d['piece'] = torch.isin(d['sides'], ids) if picked else None
        self.update_voxels()

    def project_anchors(self, cam):
        """Pixel points (centres at integers) of the clicked voxels in `cam`."""
        e = self.e
        rows = torch.as_tensor(np.asarray(self.draw['anchors'], np.int64), device=e.device)
        x, y, _ = session.project(e, cam, rows)
        return [(float(a), float(b)) for a, b in zip(x.cpu(), y.cpu())]

    def draw_action(self, what, client, view=None):
        view = view or self.view(client)
        d = self.draw
        if what == 'Polygon':
            return self.start_draw('polygon')
        if what == 'Cut':  # line or plane: the method used last (cut panel mode)
            return self.start_draw(self.cut_kind)
        if d is None or view is None:
            return
        if what == 'Cancel':
            if d['kind'] == 'polygon':  # back to the selection before the polygon
                self.e.restore_mark()
                self.select.describe()
            self.stop_draw('Drawing canceled')
            self.app.changed(selection=True)
            return
        if what == 'Done':
            d['view'] = view  # for Ctrl+Y after going back from the pick stage
            d['redo'] = [s for s in d['redo'] if s[0] != 'pick']
        anchors = list(d['anchors'])
        if d['kind'] == 'polygon' and what == 'Done':
            if len(anchors) < 3:
                self.app.say('A polygon needs at least 3 points', error=True)
                return
            loop = np.concatenate([np.asarray(anchors[:1], np.int64)] + list(d['paths']))
            surface = d['surface']
            self.stop_draw()

            def work():  # the surface bounded by the path along the voxels
                cam = self.draw_camera(view)
                closing = session.surface_path(self.e, anchors[-1], anchors[0], surface)[1:]
                view_dir = cam.c2w[:3, 2].detach().cpu().numpy()
                path = np.concatenate([loop, closing])
                mask, info = session.surface_polygon(self.e, path, anchors, view_dir, surface)
                return self.select.commit(mask, 'replace', f'{info["voxels"]:,} voxels in the polygon')

            self.app.run('Polygon selection', work, selection=True)
        elif d['kind'] == 'cut' and what == 'Done':
            if len(anchors) < 2:
                self.app.say('A cut line needs at least 2 points', error=True)
                return

            def work():
                cam = self.draw_camera(view)
                pts = [(px + 0.5, py + 0.5) for px, py in self.project_anchors(cam)]
                sides = session.split_sides(self.e, cam, self.e.selected, pts)
                counts = int((sides > 0).sum()), int((sides < 0).sum())
                if not min(counts):
                    return 'The line does not split the selection: it must cross the selection'
                d.update(stage='pick', sides=sides, piece=None, picked=set(), pick_undo=[], pick_redo=[])
                self.topbar.show()
                return f'Split into two sides ({counts[0]:,} / {counts[1]:,} voxels).' + self.draw_note()

            self.app.run('Cut', work)
        elif d['kind'] == 'plane' and what == 'Done':
            if not d['planes']:
                self.app.say('First click the object to place a plane', error=True)
                return

            def work():
                labels, info = session.plane_pieces(self.e, self.e.selected, self.plane_frames())
                if not info['knife']:
                    return 'The plane misses the selection: move it to where to cut'
                if not info['split']:
                    return (
                        f'The planes do not split the selection (cut {info["knife"]:,} voxels): enlarge, move or rotate '
                        'the plane, or add planes, then Done'
                    )
                d.update(stage='pick', sides=labels, piece=None, picked=set(), pick_undo=[], pick_redo=[])
                self.plane_panel.show()
                self.topbar.show()
                return f'Split into {info["pieces"]} pieces (cut {info["knife"]:,} voxels).' + self.draw_note()

            self.app.run('Plane cut', work)
        elif d['kind'] in ('cut', 'plane') and what in CUT_CHOICES:
            if d.get('piece') is None:
                self.app.say('First click a side of the line or a piece of the selection', error=True)
                return
            part, selected = d['piece'] & self.e.selected, self.e.selected.clone()
            self.stop_draw()
            if what in ('Delete selected', 'Keep selected only'):
                rows = selected & ~part if what == 'Delete selected' else part
                self.app.run(what, lambda: self.select.keep_cut(rows, what), selection=True)
                return
            self.app.run(what, lambda: self.select.commit(part, 'replace', 'Selection after cut'), selection=True)
            if what == 'Selected → new material':
                self.app.task.join()
                self.select.new_material()


class SelectTab:
    """Selection section of the Edit tab (below the edits): keep connected part, saved selection groups and the label
    level."""

    def __init__(self, panels, gui):
        import viser

        self.p, self.e, self.app = panels, panels.e, panels.app
        self.description = ''
        self.last_appearance = None
        heading(gui, 'Selection')
        connect = gui.add_button(
            'Keep connected part',
            icon=viser.Icon.LINK,
            color='gray',
            hint='Keep the part of the selection 6-connected to the last clicked voxel (connected component)',
        )
        heading(
            gui, 'Selection groups', more='Save the selection as a named group to load later; saved with the session'
        )
        self.group_name = gui.add_text('Name', 'Group 1')
        save_group = gui.add_button('Save selection', icon=viser.Icon.DEVICE_FLOPPY, color='gray')
        self.group = gui.add_dropdown('Saved', ['-'])
        self.group_actions = gui.add_button_group('Group', ['Load', 'Delete'])
        heading(gui, 'Selection settings')
        self.level = gui.add_dropdown(
            'Label level',
            [level_label(k) for k in self.e.levels],
            initial_value=level_label(self.e.meta['align_level']),
            hint='Label level of regions and materials: H is the finest, 2H is used for alignment and calibration',
        )
        if not self.p.labelled():  # no labels: no level to choose
            self.level.visible = False
        self.level.on_update(lambda _: (self.p.view_tab.sync_level(self.level.value), self.describe()))
        connect.on_click(lambda _: self.app.run('Connected part', self.connected, selection=True))
        save_group.on_click(lambda _: self.save_group())
        self.group_actions.on_click(lambda event: self.group_action(event.target.value))

    # selection by the tool bar's unit -----------------------------------------------------------------------------------
    def by_unit(self, rows, combine, click):
        e, unit, level = self.e, self.p.tool['unit'], level_of(self.level.value)
        rows = torch.as_tensor(rows, dtype=torch.long, device=e.device)
        if unit == 'appearance':
            if not click or not len(rows):
                return self.commit(rows, combine, '')
            return self.appearance_select(int(rows[0]), combine)
        if unit == 'voxel':
            return self.commit(rows, combine, f'Voxel {int(rows[0])}' if click else f'{len(rows):,} voxels')
        if not len(rows):
            return self.commit(rows, combine, '')
        position = e.owner[rows]  # unlabelled voxels take the nearest label
        ids = torch.unique(e.labels[unit][level][position[position >= 0]])
        if not len(ids):
            return f'No {UNITS[unit].lower()} labels'
        selected = e.rows_of_labels(unit, level, ids.tolist(), True)
        what = f'{UNITS[unit]} {int(ids[0])}' if len(ids) == 1 else f'{len(ids)} {UNITS[unit].lower()}s'
        return self.commit(selected, combine, f'{what} (level {level_label(level)})')

    def commit(self, rows, mode, what, remember=True):
        self.last_appearance = None  # the tolerance slider no longer re-applies an older appearance selection
        count = self.e.combine(rows, mode, remember)
        self.description = what if count else ''
        self.describe()
        if not count:
            return 'Selection cleared'
        return f'{COMBINE_NAMES.get(mode, mode)}: {what}' if what else f'Selection: {count:,} voxels'

    def clear(self):
        self.app.run(
            'Deselect',
            lambda: self.commit(torch.zeros(self.e.capacity, dtype=torch.bool, device=self.e.device), 'replace', ''),
            selection=True,
        )

    def new_material(self):
        """The selection becomes one new material and region at every level (an edit record; undo restores)."""
        e = self.e
        rows = e.selection()
        if not len(rows):
            self.app.say('Empty selection: first select what becomes the new material', error=True)
            return

        def work():
            changes, info = session.new_material(e, rows)
            level = level_of(self.level.value)
            material = info['material'][level]
            name = f'New material {material}'
            what = self.description
            layer = e.add_layer(f'{name} · {what}' if what else name, 'new_material', info, changes, info)
            if layer is None:
                return 'No voxel changed'
            self.description = f'Material {material} (level {level_label(level)})'
            return (
                f'New material {material} (level {level_label(level)}); clicks by material or region now select it '
                'on its own'
            )

        self.app.run('New material', work, model=True)

    def describe(self):
        self.level.visible = self.p.labelled()  # the only selection setting

    # appearance selection ------------------------------------------------------------------------------------------
    def appearance_source(self):
        """Name and per-row colour function of what is shown: the voxel grid's colour (R, S or R x S), or in the
        rendered image its R / S, or the rendered colour (Editor.appearance, computed once per bundle)."""
        e, v = self.e, self.p.view_tab
        if self.p.voxel_view():
            mode = VOXEL_COLOURS[v.voxel_colour.value]
            name = f'{v.voxel_colour.value} of the voxel grid'
        else:
            mode = {'Reflectance R': 'reflectance', 'Shading S': 'shading', 'Labels': 'labels'}.get(
                v.mode_dd.value, 'render'
            )
            name = f'{v.mode_dd.value} of the render' if mode != 'render' else 'render color'
        if mode == 'labels':
            raise UserError(
                ('Appearance selection does not work on labels: show RGB / R / S, or use the region / material unit')
            )
        if mode == 'render':
            colours = e.appearance(lambda f: self.app.say(f'First use: computing render colors {100 * f:.0f}%'))
            return name, lambda rows: colours[rows]
        return name, lambda rows: session.colours(e, rows, mode)

    def appearance_select(self, row, combine, again=False):
        """Voxels whose shown colour is close to that of `row` (soft weights, SIMILARITY): a plain click keeps them
        within the selection (or selects them in the whole model without one), Ctrl adds them, Alt removes them."""
        e, bar = self.e, self.p.topbar
        if not again:
            base_w = e.selection_weight.clone() if e.selection_weight is not None else e.selected.float()
            self.last_appearance = dict(row=row, combine=combine, base=base_w)
        op = self.last_appearance
        base, combine = op['base'], op['combine']
        name, colours = self.appearance_source()
        mode, tolerance = COMPARE[bar.compare.value], bar.tolerance.value / 100
        whole = combine == 'add' or not bool((base > 0).any())
        candidates = torch.nonzero(e.fields['density'][:, 0] > 0 if whole else base > 0)[:, 0]
        reference = colours(torch.tensor([op['row']], device=e.device))[0]
        sim = torch.zeros(e.capacity, device=e.device)
        sim[candidates] = session.similarity(colours(candidates), reference, mode, tolerance)
        if combine == 'add':
            weight = torch.maximum(base, sim)
        elif combine == 'subtract':
            weight = base * (1 - sim)
        else:
            weight = sim if whole else base * sim
        count = e.set_weighted_selection(weight, remember=not again)
        verb = {'add': 'added', 'subtract': 'removed'}.get(combine, 'kept' if not whole else 'selected')
        self.description = (
            f'Appearance {verb} ({name}, {bar.compare.value}, tolerance {bar.tolerance.value}%)' if count else ''
        )
        return (
            f'{self.description}: {count:,} voxels'
            if count
            else ('Appearance selection is empty: try a larger tolerance')
        )

    def reapply_appearance(self):
        if getattr(self, 'last_appearance', None) and self.p.tool['unit'] == 'appearance':
            self.app.run('Appearance selection', lambda: self.appearance_select(None, None, again=True), selection=True)

    # further tools ---------------------------------------------------------------------------------------------------
    def connected(self):
        e, row = self.e, self.app.inspected
        if row is None:
            return 'Click a voxel first'
        if e.selected.any():
            return self.commit(session.connected(e, e.selected, [row]), 'replace', f'Part connected to voxel {row}')
        rows, value = session.label(e, row, 'material', level_of(self.level.value), True)
        candidates = torch.zeros(e.capacity, dtype=torch.bool, device=e.device)
        candidates[rows] = True
        return self.commit(
            session.connected(e, candidates, [row]), 'replace', f'Part of material {value} connected to voxel {row}'
        )

    def save_group(self):
        name = self.group_name.value.strip()
        if not name or not self.e.selected.any():
            self.app.say('Needs a name and a non-empty selection')
            return
        self.e.groups[name] = self.e.selection()
        self.e.version += 1
        self.update_groups(name)
        self.group_name.value = f'Group {len(self.e.groups) + 1}'
        self.app.say(f'Saved selection group "{name}"')

    def keep_cut(self, mask, what):
        """A cut's result becomes the selection and is saved as the selection group 'Cut <n>' at once."""
        self.commit(
            mask, 'replace', 'Deleted selection after cut' if what == 'Delete selected' else 'Selection after cut'
        )
        if not self.e.selected.any():
            return 'Empty selection after the cut'
        n = 1
        while f'Cut {n}' in self.e.groups:
            n += 1
        name = f'Cut {n}'
        self.e.groups[name] = self.e.selection()
        self.e.version += 1
        self.update_groups(name)
        return (
            f'{what}: {int(self.e.selected.sum()):,} voxels, saved as selection group "{name}" '
            '(Edit → Selection groups)'
        )

    def group_action(self, what):
        name = self.group.value
        if name not in self.e.groups:
            self.app.say('No saved selection groups')
            return
        if what == 'Load':  # New adds the group to the selection; Add / Remove / Intersect as on the tool bar
            combine = 'add' if self.p.tool['combine'] == 'replace' else self.p.tool['combine']
            self.app.run(
                'Load group',
                lambda: self.commit(self.e.groups[name], combine, f'group "{name}"'),
                selection=True,
            )
        else:
            del self.e.groups[name]
            self.e.version += 1
            self.update_groups()
            self.app.say(f'Deleted selection group "{name}"')

    def update_groups(self, value=None):
        options = list(self.e.groups) or ['-']
        self.group.options = options
        self.group.value = value if value in options else options[0]

    def show_voxel(self, row):
        """The last clicked voxel fills Edit → Single voxel (its R, S and sigma)."""
        if row is not None:
            self.p.edit.voxel_values(self.e.describe(row))


class EditTab:
    """Edit tab: recolour, image mapping and shading first; more() adds density and one voxel after the selection
    section."""

    def __init__(self, panels, gui):
        import viser

        self.p, self.e, self.app = panels, panels.e, panels.app
        self.uploads = {}
        self.target_html = gui.add_html('')
        heading(gui, 'Recolor', 'Change the reflectance R of the selection to a target color')
        self.colour = gui.add_rgb('Color', rgb255(PRESETS['Cobalt blue']))
        self.preset = gui.add_dropdown('Preset', ['Custom'] + list(PRESETS), initial_value='Cobalt blue')
        self.sample = gui.add_button('Selection mean', icon=viser.Icon.COLOR_PICKER, color='gray')
        self.r_brightness = gui.add_dropdown(
            'Brightness',
            ['Match selection', 'Use picked color'],
            initial_value='Use picked color',
            hint='Match selection: scale the color to the mean brightness of the selection',
        )
        self.r_detail = gui.add_dropdown(
            'Detail',
            ['Keep texture', 'Flat color'],
            initial_value='Keep texture',
            hint='Keep texture: scale the color per voxel by its reflectance brightness relative to the selection '
            'mean; Flat color: the same color on every selected voxel',
        )
        self.soft = gui.add_checkbox(
            'Soft edges',
            True,
            hint=(
                'After an appearance selection, borderline voxels are only partly recolored '
                '(no effect for other selections)'
            ),
        )
        self.live = gui.add_checkbox(
            'Live recolor',
            False,
            hint='When checked, changing the color (picker, preset, brightness, soft edges) recolors the '
            'selection at once and the Recolor button is disabled; successive changes on the same '
            'selection form one layer (one undo)',
        )
        self.live_state = None  # the layer of the last live recolour, its rows and their R / residual before it
        self.live_wake = threading.Event()
        threading.Thread(target=self.live_loop, daemon=True).start()
        recolour = gui.add_button('Recolor', icon=viser.Icon.PALETTE)
        heading(gui, 'Image mapping', 'Map an image onto the reflectance R of the selection')
        self.image = gui.add_dropdown(
            'Image', list(images()) or ['(upload one)'], hint=('Image for image mapping and shading patterns')
        )
        self.upload = gui.add_upload_button('Upload image', icon=viser.Icon.PHOTO, mime_type='image/*', color='gray')
        self.projection = gui.add_dropdown(
            'Mapping',
            ['View projection', 'Main plane'],
            hint=(
                'View projection: project from the current camera; Main plane: lay it on the PCA plane of the selection'
            ),
        )
        self.fit = gui.add_dropdown(
            'Fit', ['Cover', 'Contain'], hint='Cover / contain (voxels outside the image stay unchanged)'
        )
        self.tex_scale = gui.add_slider('Scale', 0.2, 3.0, 0.05, 1.0)
        self.tex_brightness = gui.add_dropdown(
            'Image brightness',
            ['As is', 'Match selection'],
            hint=('As is: R′ = image color; Match selection: keep the mean brightness of the selection'),
        )
        texture = gui.add_button('Image mapping', icon=viser.Icon.PHOTO)
        heading(gui, 'Shading S', 'Change shading S, not reflectance R')
        self.s_op = gui.add_dropdown(
            'Operation',
            S_OPS,
            initial_value=S_OPS[0],
            hint=(
                'Scale: S′ = factor × S, below 1 darker, above 1 brighter; Set: S′ = S value (picked from '
                'a voxel in the view or the selection mean)'
            ),
        )
        self.s_factor = gui.add_number('Factor', 0.6, min=1e-3, step=0.05, hint='S′ = factor × S')
        self.s_value = gui.add_number('S value', 1.0, min=1e-3, step=0.05, hint='S′ = S value')
        self.s_sample = gui.add_button(
            'Selection mean S',
            icon=viser.Icon.COLOR_PICKER,
            color='gray',
            hint='Select the reference voxels and take their mean S; then select the part to change and apply',
        )
        self.picking_s = False  # the next click in the view reads the S of the clicked voxel
        self.s_pick = gui.add_button(
            'Pick S in view',
            icon=viser.Icon.CLICK,
            color='gray',
            hint=(
                "Like a color picker: press, then click the object in the view to put that voxel's S into "
                'S value (the selection does not change); press again or Esc to cancel'
            ),
        )
        shade = gui.add_button('Apply to shading', icon=viser.Icon.BULB)
        self.buttons = [(recolour, 'Recolor'), (texture, 'Image mapping'), (shade, 'Apply to shading')]
        self.preset.on_update(lambda _: self.preset_changed())
        for h in (self.colour, self.r_brightness, self.r_detail, self.soft):
            h.on_update(lambda _: self.live_wake.set() if self.live.value else None)
        self.live.on_update(lambda _: self.refresh())
        self.s_sample.on_click(lambda _: self.sample_shading())
        self.s_pick.on_click(lambda _: self.start_pick() if not self.picking_s else self.stop_pick('S pick canceled'))
        self.sample.on_click(lambda _: self.sample_colour())
        self.s_op.on_update(lambda _: self.visibility())
        self.upload.on_upload(lambda _: self.uploaded())
        recolour.on_click(lambda event: self.apply('recolour', event.client))
        texture.on_click(lambda event: self.apply('texture', event.client))
        shade.on_click(lambda event: self.apply('shade', event.client))

    def more(self, gui):
        """Density and one voxel."""
        import viser

        heading(gui, 'Density σ', 'Change the geometry')
        self.d_op = gui.add_dropdown('Operation', ['Delete', 'Scale'], hint='Delete: σ = 0; Scale: σ′ = factor × σ')
        self.d_factor = gui.add_number('Factor', 0.5, min=0.0, step=0.1)
        self.d_fragments = gui.add_checkbox(
            'Fragments too',
            True,
            hint=(
                'Also delete small regions attached to the selection (regions of the 2H level with at '
                'least half of their solid voxels touching it)'
            ),
        )
        apply_d = gui.add_button('Apply', icon=viser.Icon.CHECK, color='red')
        heading(gui, 'Single voxel', 'Set the values of the inspected voxel')
        self.v_rgb = gui.add_vector3('R', (0.0, 0.0, 0.0), min=(0.0, 0.0, 0.0), max=(4.0, 4.0, 4.0), step=0.01)
        self.v_s = gui.add_number('S', 1.0, min=1e-3, step=0.05)
        self.v_sigma = gui.add_number('σ', 0.0, step=0.1, hint='Raw density parameter')
        apply_v = gui.add_button('Write', icon=viser.Icon.PENCIL, color='gray')
        self.buttons.append((apply_d, 'Apply'))
        self.d_op.on_update(lambda _: self.visibility())
        apply_d.on_click(lambda event: self.apply('density', event.client))
        apply_v.on_click(lambda _: self.write_voxel())
        self.visibility()

    def visibility(self):
        assign = self.s_op.value == 'Set'
        self.s_factor.visible = not assign
        self.s_value.visible = self.s_sample.visible = self.s_pick.visible = assign
        if not assign and self.picking_s:
            self.stop_pick()
        self.d_factor.visible = self.d_op.value == 'Scale'
        self.d_fragments.visible = self.d_op.value == 'Delete'

    def preset_changed(self):
        if self.preset.value in PRESETS:
            self.colour.value = rgb255(PRESETS[self.preset.value])

    def target(self):
        return [v / 255 for v in self.colour.value]

    def sample_colour(self):
        rows = self.e.selection()
        if not len(rows):
            self.app.say('Empty selection')
            return
        mean = self.e.mean_reflectance(rows).clamp(0, 1).cpu().numpy()
        self.preset.value = 'Custom'
        self.colour.value = rgb255(mean)
        self.app.say(f'Mean reflectance of the selection ({mean[0]:.3f}, {mean[1]:.3f}, {mean[2]:.3f})')

    def sample_shading(self):
        rows = self.e.selection()
        if not len(rows):
            self.app.say('Empty selection')
            return
        self.s_value.value = round(session.mean_shading(self.e, rows), 4)
        self.app.say(f'Mean shading of the selection: S = {self.s_value.value:.4g}')

    def start_pick(self):
        self.picking_s = True
        self.s_pick.label = 'Cancel S pick'
        self.app.say("Click the object in the view to take that voxel's S (press again or Esc to cancel)")

    def stop_pick(self, message=None):
        self.picking_s = False
        self.s_pick.label = 'Pick S in view'
        if message:
            self.app.say(message)

    def picked_shading(self, row):
        """The S of the clicked voxel fills S value (the pick ends; the selection does not change)."""
        if row is None:
            return 'No voxel there: click the object to take its S (press again or Esc to cancel)'
        index = torch.tensor([int(row)], device=self.e.device)
        self.s_value.value = round(float(self.e.shading(index)[0]), 4)
        self.stop_pick()
        return f'Shading of voxel {int(row)}: S = {self.s_value.value:.4g}'

    def uploaded(self):
        upload = self.upload.value
        try:
            self.uploads[upload.name] = session.load_image(upload.content)
        except Exception as error:
            self.app.say(f'Cannot read {upload.name}: {error}')
            return
        options = list(images()) + list(self.uploads)
        self.image.options = options
        self.image.value = upload.name
        self.app.say(f'Loaded {upload.name}')

    def picture(self):
        name = self.image.value
        if name in self.uploads:
            return self.uploads[name], name
        found = images()
        if name not in found:
            raise ValueError('Choose or upload an image first')
        return session.load_image(found[name]), name

    def refresh(self):
        count = int(self.e.selected.sum())
        self.target_html.content = target_card(self.e, self.p.select.description)
        for button, label in self.buttons:
            button.label = f'{label} ({count:,} voxels)' if count else label
            button.disabled = not count or (label == 'Recolor' and self.live.value)

    def voxel_values(self, info):
        self.v_rgb.value = tuple(float(v) for v in info['R'])
        self.v_s.value = float(info['S'])
        self.v_sigma.value = float(info['sigma'])

    def apply(self, what, client):
        e, app = self.e, self.app
        rows = e.selection()
        if not len(rows):
            app.say('Empty selection')
            return
        view = self.p.view(client)
        cam = current_camera(app, view)
        selected = self.p.select.description
        c = self.target()
        hexc = '#%02x%02x%02x' % tuple(self.colour.value)
        rule = 'rule_d' if self.r_brightness.value == 'Match selection' else 'as_picked'
        texture = self.r_detail.value == 'Keep texture'

        def work():
            suffix = ''  # layer name addition (attached fragments of a deletion)
            if what == 'recolour':
                weights = e.selection_weight if self.soft.value else None
                if weights is not None:  # soft edges of an appearance selection
                    soft_rows = torch.nonzero(weights > 0.02)[:, 0]
                    changes, info = session.recolour_soft(e, soft_rows, weights[soft_rows], c, rule, texture)
                    params = dict(colour=c, brightness=rule, texture=texture, soft=True)
                    name = f'Recolor {hexc} (soft)'
                else:
                    changes, info = session.recolour(e, rows, c, rule, texture)
                    params, name = dict(colour=c, brightness=rule, texture=texture), f'Recolor {hexc}'
                op = 'recolor'
            elif what == 'texture':
                image, label = self.picture()
                projection = 'view' if self.projection.value == 'View projection' else 'pca'
                if projection == 'view' and cam is None:
                    raise ValueError('No current view')
                fit = 'contain' if self.fit.value == 'Contain' else 'cover'
                brightness = 'image' if self.tex_brightness.value == 'As is' else 'region'
                changes, info = session.texture(
                    e, rows, image, cam, projection, fit, self.tex_scale.value, 0.0, False, brightness
                )
                params = dict(
                    image=label,
                    projection=projection,
                    fit=fit,
                    scale=self.tex_scale.value,
                    brightness=brightness,
                    camera=None if cam is None else cam.c2w.cpu().numpy().tolist(),
                )
                name, op = f'Image mapping {label}', 'texture'
            elif what == 'shade':
                if self.s_op.value == 'Scale':
                    changes, info = session.shading_scale(e, rows, self.s_factor.value)
                    name = f'S ×{self.s_factor.value:g}'
                else:
                    changes, info = session.shading_set(e, rows, self.s_value.value)
                    name = f'S = {self.s_value.value:g}'
                params, op = info, 'shading'
            else:
                if self.d_op.value == 'Delete':
                    extra, found = session.attached_fragments(e, rows) if self.d_fragments.value else (rows[:0], None)
                    changes, info = session.delete(e, torch.cat([rows, extra]))
                    name, op = 'Delete', 'delete'
                    if found is not None:
                        info['fragments'] = found
                    if len(extra):
                        suffix = f' + fragments of {found["regions"]} regions'
                else:
                    changes, info = session.density_scale(e, rows, self.d_factor.value)
                    name, op = f'σ ×{self.d_factor.value:g}', 'density'
                params = info
            title = f'{name} · {selected}' if selected else name
            layer = e.add_layer(title + suffix, op, params, changes, info)
            if layer is None:
                return 'No voxel changed'
            return f'Applied: {layer["name"]}'

        app.run('Edit', work, model=True)

    def live_loop(self):
        """Live recolour: recolour the selection with the current colour whenever it changes; changes that arrive while
        one is applied are merged (the latest colour wins)."""
        app = self.app
        while not app.stopping.is_set():
            if not self.live_wake.wait(0.2):
                continue
            if not app.ready or (app.task is not None and app.task.is_alive()):  # another edit first
                time.sleep(0.05)
                continue
            self.live_wake.clear()
            if not self.live.value:
                continue
            try:
                with app.lock:
                    text = self.live_recolour()
            except Exception as error:
                traceback.print_exc()
                app.say(f'Recolor failed: {error}', error=True)
                continue
            if text:
                app.say(text)
            app.changed(model=True)

    def live_recolour(self):
        """One live recolour (as the Recolor button). While the last layer is the previous live recolour of the same
        voxels, that layer is taken back first (no rebuild, no undo step): a colour drag is one layer."""
        e = self.e
        rows = e.selection()
        if not len(rows):
            return 'Empty selection'
        c = self.target()
        hexc = '#%02x%02x%02x' % tuple(self.colour.value)
        rule = 'rule_d' if self.r_brightness.value == 'Match selection' else 'as_picked'
        texture = self.r_detail.value == 'Keep texture'
        weights = e.selection_weight if self.soft.value else None
        touched = rows if weights is None else torch.nonzero(weights > 0.02)[:, 0]
        state = self.live_state
        again = (
            state is not None and e.layers and e.layers[-1] is state['layer'] and torch.equal(state['rows'], touched)
        )
        if again:
            e.retract(state['layer'], touched, state['before'])
        else:
            before = dict(albedo=e.fields['albedo'][touched].clone())
            if e.gray is not None and not e.gray.empty:
                before['residual'] = e.gray.data[touched].clone()
            state = dict(rows=touched, before=before)
        if weights is not None:
            changes, info = session.recolour_soft(e, touched, weights[touched], c, rule, texture)
            params, name = dict(colour=c, brightness=rule, texture=texture, soft=True), f'Recolor {hexc} (soft)'
        else:
            changes, info = session.recolour(e, rows, c, rule, texture)
            params, name = dict(colour=c, brightness=rule, texture=texture), f'Recolor {hexc}'
        selected = self.p.select.description
        layer = e.add_layer(f'{name} · {selected}' if selected else name, 'recolor', params, changes, info)
        state['layer'] = layer
        self.live_state = state if layer is not None else None
        return None if again else 'Live recolor: drag the color picker to recolor; successive changes form one layer'

    def write_voxel(self):
        row = self.app.inspected
        if row is None:
            self.app.say('Click a voxel first')
            return
        e = self.e

        def work():
            changes, info = session.voxel_set(e, row, list(self.v_rgb.value), self.v_s.value, self.v_sigma.value)
            e.add_layer(
                f'Voxel {row}',
                'voxel_set',
                dict(R=list(self.v_rgb.value), S=self.v_s.value, sigma=self.v_sigma.value),
                changes,
                info,
            )
            return f'Wrote voxel {row}'

        self.app.run('Write voxel', work, model=True)


def target_card(e, description):
    count = int(e.selected.sum())
    what = f'<b>{count:,}</b> voxels' + (f' · {esc(description)}' if description else '')
    return card(
        [('Applies to', what if count else '<span class="ig-warn">No selection: click in the view to select</span>')]
    )


def current_camera(app, view):
    """The camera of the client's last full frame (None without a view)."""
    if view is None:
        return None
    return view.cam if view.cam is not None else view.camera(app.display_scale())


COMPARE_TILE = 220  # panel width of one tile of the correction comparison
GAP = 0.05  # separator between the tiles


def crop_box(mask, pad=0.04):
    """Rows / columns (y0, y1, x0, x1) of the mask's bounding box, padded by `pad` of the image size."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return 0, h, 0, w
    py, px = int(pad * h), int(pad * w)
    return max(ys.min() - py, 0), min(ys.max() + py + 1, h), max(xs.min() - px, 0), min(xs.max() + px + 1, w)


class CorrectionTab:
    """Correct tab: decomposition correction of a part whose reflectance came out wrong: R' = c (the correct
    colour), S' = S L(R)/L(c), the remaining colour into the residual, so the rendering stays (session.correct); shows R
    and S before / after at the view of the click."""

    def __init__(self, panels, gui):
        import viser

        self.p, self.e, self.app = panels, panels.e, panels.app
        self.layer, self.full = None, None
        self.target_html = gui.add_html('')
        heading(
            gui,
            'Correct reflectance',
            'Set the true reflectance color; the render stays',
            more=(
                'Set the reflectance of a wrongly decomposed part to its true color c; shading S′ = '
                'S·L(R)/L(c) keeps the brightness, the remaining color moves into the residual, the render '
                'does not change'
            ),
        )
        self.colour = gui.add_rgb('True color', (128, 128, 128))
        self.sample = gui.add_button('Selection mean', icon=viser.Icon.COLOR_PICKER, color='gray')
        self.button = gui.add_button('Correct', icon=viser.Icon.ADJUSTMENTS)
        heading(gui, 'Before / after', more='View at the last Fix; left: before, right: after; top: R, bottom: S')
        self.compare = gui.add_image(np.zeros((2, 2, 3), np.uint8), format='jpeg', visible=False)
        self.compare_note = gui.add_html(note('R and S of the view appear here after a correction.'))
        self.enlarge = gui.add_button('Enlarge', icon=viser.Icon.ARROWS_MAXIMIZE, color='gray', visible=False)
        self.sample.on_click(lambda _: self.sample_colour())
        self.button.on_click(lambda event: self.apply(event.client))
        self.enlarge.on_click(lambda event: self.show_full(event.client))

    def sample_colour(self):
        rows = self.e.selection()
        if not len(rows):
            self.app.say('Empty selection', error=True)
            return
        self.colour.value = rgb255(self.e.mean_reflectance(rows).clamp(0, 1).cpu().numpy())

    def refresh(self):
        count = int(self.e.selected.sum())
        self.target_html.content = target_card(self.e, self.p.select.description)
        self.button.label = f'Correct ({count:,} voxels)' if count else 'Correct'
        self.button.disabled = not count
        if self.layer is not None and not any(layer is self.layer for layer in self.e.layers):
            self.clear()  # the correction was undone or deleted

    def clear(self):
        self.layer, self.full = None, None
        self.compare.visible = self.enlarge.visible = False
        self.compare_note.content = note('R and S of the view appear here after a correction.')

    def apply(self, client):
        e, app = self.e, self.app
        rows = e.selection()
        if not len(rows):
            app.say('Empty selection', error=True)
            return
        cam = current_camera(app, self.p.view(client))
        selected = self.p.select.description
        colour = [v / 255 for v in self.colour.value]
        hexc = '#%02x%02x%02x' % tuple(self.colour.value)

        def work():
            before = self.components(cam) if cam is not None else None
            changes, info = session.correct(e, rows, colour)
            name = f'Correct {hexc}'
            layer = e.add_layer(f'{name} · {selected}' if selected else name, 'correct', info, changes, info)
            if layer is None:
                return 'No voxel changed'
            if before is not None:
                self.show(before, self.components(cam), e.coverage(cam, e.selected).cpu().numpy(), info)
            self.layer = layer
            return f'Corrected: {layer["name"]}'

        app.run('Correct', work, model=True)

    def components(self, cam):
        e = self.e
        out = {mode: e.display(cam, mode)[0] for mode in ('reflectance', 'shading')}
        out['rgb'], out['alpha'] = e.display(cam, 'rgb')
        return out

    def show(self, before, after, coverage, info):
        """2 x 2 mosaic (columns before / after, rows R / S) with the selection outlined."""
        from PIL import Image

        y0, y1, x0, x1 = crop_box((before['alpha'] > 0.05) | (coverage > 0))
        tiles = []
        for mode in ('reflectance', 'shading'):
            row = []
            for state in (before, after):
                image = highlight(state[mode], coverage, ACCENT_RGB, alpha=0.0, outline_px=2)
                image = image.cpu().numpy() if torch.is_tensor(image) else image
                row.append(image[y0:y1, x0:x1])
            tiles.append(np.concatenate([row[0], np.full_like(row[0][:, :4], GAP), row[1]], 1))
        gap = np.full_like(tiles[0][:4], GAP)
        full = (np.clip(np.concatenate([tiles[0], gap, tiles[1]], 0), 0, 1) * 255 + 0.5).astype(np.uint8)
        h, w = full.shape[:2]
        width = 2 * COMPARE_TILE
        small = np.asarray(Image.fromarray(full).resize((width, max(1, round(h * width / w))), Image.LANCZOS))
        diff = np.abs(before['rgb'] - after['rgb']).max(-1)
        self.full = full
        self.compare.image = small
        self.compare.visible = self.enlarge.visible = True
        fit = (
            f'; residual fit error {info["residual_fit_rms"]:.4f}'
            if 'residual_fit_rms' in info
            else '; the model has no residual, the color is not kept'
        )
        self.compare_note.content = note(
            f'Render RGB change: mean {diff.mean():.4f}, max {diff.max():.4f} (a correction keeps the render, so '
            f'near 0; the max is at interpolated selection edges){fit}'
        )

    def show_full(self, client):
        if self.full is None:
            return
        with client.gui.add_modal('Before / after correction (left: before, right: after; top: R, bottom: S)') as modal:
            client.gui.add_image(self.full, format='png')
            client.gui.add_button('Close').on_click(lambda _: modal.close())


class RecordTab:
    def __init__(self, panels, gui):
        import viser

        self.p, self.e, self.app = panels, panels.e, panels.app
        self._quiet = False
        self.list_html = gui.add_html('')
        heading(gui, 'Selected entry')
        self.record = gui.add_dropdown('Entry', ['-'])
        self.enabled = gui.add_checkbox('Enabled', True, hint='Disabled entries are kept but have no effect')
        self.name = gui.add_text('Name', '')
        self.actions = gui.add_button_group('Operation', ['Rename', 'Select voxels', 'Delete'])
        heading(gui, 'Session')
        self.session_html = gui.add_html('')
        save = gui.add_button(
            'Save',
            icon=viser.Icon.DEVICE_FLOPPY,
            hint='Save the history to editor/<session>/ in the folder of the edited weights (screenshots '
            'go there too); after loading an earlier session, a dialog asks whether to '
            "write back to it (everything merged) or save as this run's new session",
        )
        self.sessions = gui.add_dropdown('Other sessions', ['-'])
        open_ = gui.add_button(
            'Load',
            color='gray',
            hint='Add the history and selection groups of that session to this one (before the current '
            'entries): its names and new-material numbers stay, clashing names here get (new) and '
            'new-material numbers continue; saving can write back to it. To view that session alone: '
            'Undo all, then load',
        )
        export = gui.add_button(
            'Export weights',
            icon=viser.Icon.DOWNLOAD,
            color='gray',
            hint='Write the edited weights to outputs/editor/<session>/ (opens with editor.py --run)',
        )
        quit_ = gui.add_button('Quit', icon=viser.Icon.LOGOUT, color='red')
        self.record.on_update(lambda _: self.select_record())
        self.enabled.on_update(lambda _: self.toggle())
        self.actions.on_click(lambda event: self.action(event.target.value))
        save.on_click(lambda event: self.save_clicked(event.client))
        open_.on_click(lambda _: self.app.run('Load session', self.open, model=True, selection=True))
        export.on_click(lambda _: self.app.run('Export weights', self.export))
        quit_.on_click(lambda _: self.app.request_stop('Quit button'))
        self.refresh()

    def index(self):
        value = self.record.value
        return int(value.split('.')[0]) - 1 if value != '-' else None

    def undo(self):
        self.app.run('Undo', lambda: self.step(True), model=True, selection=True)

    def redo(self):
        self.app.run('Redo', lambda: self.step(False), model=True, selection=True)

    def undo_all(self, client=None):
        """Undo every edit record (back to the initial model; ↷ restores them one by one), after a confirmation."""
        count = len(self.e.layers)
        if not count:
            self.app.say('No edits to undo')
            return

        def go():
            def work():
                self.e.undo_all()
                return f'Undid all {count} edits, back to the start'

            self.app.run('Undo all', work, model=True)

        if client is None:
            go()
            return
        with client.gui.add_modal('Undo all') as modal:
            client.gui.add_html(note(f'Undo all {count} edits and go back to the start?'))
            buttons = client.gui.add_button_group('', ['Undo all', 'Cancel'])

            def answer(event):
                modal.close()
                if event.target.value == 'Undo all':
                    go()

            buttons.on_click(answer)

    def step(self, back):
        """Undo / redo the latest step of the timeline (Editor.step): an edit or a selection change."""
        what = 'Undo' if back else 'Redo'
        result = self.e.step(back)
        if result is None:
            return f'Nothing to {what}'
        if result[0] == 'edit':
            return f'{what} edit: {result[1]["name"]}'
        self.p.select.last_appearance = None
        self.p.select.description = ''
        return f'{what} selection change: now {result[1]:,} voxels'

    def select_record(self):
        i = self.index()
        if i is None or i >= len(self.e.layers):
            return
        layer = self.e.layers[i]
        self._quiet = True
        self.enabled.value = layer['enabled']
        self.name.value = layer['name']
        self._quiet = False

    def toggle(self):
        i = self.index()
        if self._quiet or i is None or i >= len(self.e.layers) or self.e.layers[i]['enabled'] == self.enabled.value:
            return
        on = self.enabled.value
        self.app.run(
            'Enable / disable',
            lambda: self.e.set_enabled(i, on) or f'Entry {i + 1} {"enabled" if on else "disabled"}',
            model=True,
        )

    def action(self, what):
        i = self.index()
        if i is None or i >= len(self.e.layers):
            self.app.say('No history')
            return
        if what == 'Rename':
            if self.name.value.strip():
                self.e.layers[i]['name'] = self.name.value.strip()
                self.e.version += 1
                self.refresh()
                self.p.status()
        elif what == 'Select voxels':
            self.app.run(
                'Select entry voxels',
                lambda: self.p.select.commit(
                    self.e.changed_rows(self.e.layers[i]), 'replace', f'Voxels of entry {i + 1}'
                ),
                selection=True,
            )
        else:
            self.app.run('Delete entry', lambda: f'Deleted: {self.e.remove(i)["name"]}', model=True)

    def save(self, folder=None):
        return f'Saved to {self.e.save_session(folder or self.app.session)}'

    def save_clicked(self, client):
        """Without a loaded session: save the new session of this start. With loaded sessions: a window asks where
        to save, back into a loaded session (latest first; the merged records and groups) or as the new session."""
        loaded = list(reversed(self.app.loaded))
        if not loaded or client is None:
            self.app.run('Save session', self.save, model=True)
            return
        choices = {f'Write back to {folder.name}': folder for folder in loaded}
        choices[f'Save as new session {self.app.session.name}'] = self.app.session
        with client.gui.add_modal('Save session') as modal:
            client.gui.add_html(
                note(
                    'An earlier session was loaded. Write back to it: saves the merged history and '
                    "selection groups (its names and numbers stay); or save as this run's new session."
                )
            )
            buttons = [client.gui.add_button(label, color='gray' if k else None) for k, label in enumerate(choices)]
            cancel = client.gui.add_button('Cancel', color='gray')

            def chosen(folder):
                modal.close()
                self.app.run('Save session', lambda: self.save(folder), model=True)

            for button, folder in zip(buttons, choices.values()):
                button.on_click(lambda _, folder=folder: chosen(folder))
            cancel.on_click(lambda _: modal.close())

    def open(self):
        name = self.sessions.value
        if name == '-':
            return 'No other sessions'
        folder = session_root(self.e.meta) / name
        if folder in self.app.loaded:
            raise UserError(f'{folder.name} is already loaded')
        layers, groups = len(self.e.layers), len(self.e.groups)
        self.e.load_session(folder, merge=True)
        self.app.loaded.append(folder)
        self.p.select.update_groups()
        return (
            f'Loaded {folder.name}: {len(self.e.layers) - layers} history entries, {len(self.e.groups) - groups} selection groups (saving can write back to it or '
            'save a new session)'
        )

    def export(self):
        out = session.EXPORTS / self.app.session.name
        self.e.export_checkpoint(out, self.app.session)
        return f'Exported the weights to {out} (opens with editor.py --run)'

    def refresh(self):
        e = self.e
        lines = []
        for i, layer in enumerate(e.layers):
            voxels = int(sum(len(r) for _, r, _ in layer['changes']))
            lines.append(
                f'<div class="ig-record{"" if layer["enabled"] else " ig-off"}">'
                f'<span class="ig-faint">{i + 1}</span><span class="ig-name">{esc(layer["name"])}</span>'
                f'<span class="ig-faint">{voxels:,}</span></div>'
            )
        if e.redo_stack:
            lines.append(f'<div class="ig-faint">{len(e.redo_stack)} to redo</div>')
        self.list_html.content = (
            note('No history yet. Each applied edit adds an entry.')
            if not e.layers
            else f'<div class="ig-card ig-records">{"".join(lines)}</div>'
        )
        options = [f'{i + 1}. {layer["name"]}'[:60] for i, layer in enumerate(e.layers)] or ['-']
        keep = self.record.value
        self.record.options = options
        self.record.value = keep if keep in options else options[-1]
        others = sorted((q.name for q in sessions(e.meta) if q != self.app.session), reverse=True)
        self.sessions.options = others or ['-']
        try:
            shown = self.app.session.relative_to(ROOT)
        except ValueError:
            shown = self.app.session
        loaded = ''.join(f'<br>Loaded: <code>{esc(folder.name)}</code>' for folder in self.app.loaded)
        self.session_html.content = note(f'New session: <code>{esc(shown)}</code>{loaded}')


class ExportTab:
    """Screenshots of the current view (re-rendered on the server, or captured from the browser)."""

    def __init__(self, panels, gui):
        self.p, self.e, self.app = panels, panels.e, panels.app
        heading(
            gui,
            'Screenshot',
            more='Re-render: renders the current view again on the server; long side = test-image long side '
            '× scale (not affected by View → Quality), so a larger scale gives more detail; writes the '
            'current display clean and with the selection highlighted, the selection mask, RGB / R / S '
            '(when checked) and shot.json; without polygon lines, cut planes and other '
            'overlays, not available while the voxel grid is shown. Capture screen: saves what the '
            'browser shows (what you see is what you get), size = browser view × scale; the rendered '
            'image in it is the background sent at the Quality setting, which the scale only enlarges, '
            'without more detail.',
        )
        self.shot_scale = gui.add_dropdown(
            'Scale',
            ['×2', '×1', '×3', '×4'],
            initial_value='×2',
            hint='Re-render: relative to the test-image resolution; capture screen: relative to the browser view size',
        )
        self.shot_extra = gui.add_checkbox('Also RGB / R / S', True, hint='Re-render only')
        self.shot_buttons = gui.add_button_group(
            'Screenshot', ['Re-render (full quality, with components)', 'Capture screen (with voxels / planes)']
        )
        self.shot_buttons.on_click(
            lambda event: (
                self.screenshot(event.client)
                if event.target.value == 'Re-render (full quality, with components)'
                else self.browser_shot(event.client)
            )
        )

    # screenshots -------------------------------------------------------------------------------------------------------
    def screenshot(self, client):
        if self.p.voxel_view():  # the voxel grid exists only in the browser
            self.app.say(
                (
                    'The voxel grid can only be captured from the screen: use Capture screen, or '
                    'switch back to the rendered image to re-render'
                ),
                error=True,
            )
            return
        view = self.p.view(client)
        if view is None:
            return
        factor = float(self.shot_scale.value.lstrip('×'))
        e, app, v = self.e, self.app, self.p.view_tab

        def work():
            cam = view.camera(factor)  # the test-image size times the factor, not the quality setting
            out = app.session / 'shots' / time.strftime('%Y%m%d-%H%M%S')
            coverage = e.coverage(cam, e.selected) if e.selected.any() and v.show_highlight.value else None
            lines = (
                [(box_segments(e.voxel_corners(app.inspected)), (1.0, 0.85, 0.0))]
                if app.inspected is not None
                else None
            )
            extras = ('rgb', 'reflectance', 'shading') if self.shot_extra.value else ()
            session.screenshot(
                e,
                cam,
                out,
                v.mode(),
                coverage,
                dict(
                    colour=v.highlight_colour(),
                    alpha=HIGHLIGHT_FILL,
                    outline=int(round(HIGHLIGHT_OUTLINE * factor)),
                    box_width=max(2, int(round(2 * factor))),
                ),
                extras,
                lines,
                dict(selection=self.p.select.description, inspected=app.inspected),
                v.label_level(),
                v.label_kind(),
            )
            return f'Screenshot saved: {out}'

        app.run('Screenshot', work)

    def browser_shot(self, client):
        from PIL import Image

        cam = client.camera
        factor = float(self.shot_scale.value.lstrip('×'))
        out = self.app.session / 'shots'

        def work():
            out.mkdir(parents=True, exist_ok=True)
            image = client.get_render(
                int(cam.image_height * factor), int(cam.image_width * factor), transport_format='png'
            )
            path = out / f'browser-{time.strftime("%Y%m%d-%H%M%S")}.png'
            Image.fromarray(image).save(path)
            return f'Screenshot saved: {path}'

        self.app.run('Browser screenshot', work)


class ViewTab:
    def __init__(self, panels, gui):
        import viser

        self.p, self.e, self.app = panels, panels.e, panels.app
        heading(gui, 'Render')
        self.mode_dd = gui.add_dropdown(
            'Display',
            list(MODES),
            initial_value='RGB',
            hint=('Shading S is shown as S/(1+S); labels are colored by material; switch in the top bar'),
        )
        self.kind = gui.add_dropdown('Label type', list(KINDS), initial_value='Material')
        self.level = gui.add_dropdown(
            'Label level',
            [level_label(k) for k in self.e.levels],
            initial_value=level_label(self.e.meta['align_level']),
        )
        self.overlay = gui.add_checkbox(
            'Overlay', False, hint=('Show the selected voxels on the render, occluded by depth')
        )
        heading(gui, 'Voxel grid')
        self.voxel_colour = gui.add_dropdown('Color', list(VOXEL_COLOURS), initial_value='Reflectance R')
        self.voxel_scope = gui.add_dropdown(
            'Scope',
            list(VOXEL_SCOPES),
            initial_value='Visible in renders',
            hint='Visible in renders: voxels actually seen in the test views and on the orbit path',
        )
        self.voxel_shape = gui.add_dropdown(
            'Shape',
            ['Square points', 'Cubes'],
            hint=('Cubes: at most 200,000; used automatically for the Selection scope and while cutting'),
        )
        self.voxel_edges = gui.add_checkbox(
            'Cube edges', False, hint='Thin dark edges between neighboring voxels; drawn for up to 50,000 cubes'
        )
        self.voxel_size = gui.add_slider('Size', 0.3, 2.0, 0.05, 1.0, hint='Relative to the voxel edge')
        self.voxel_limit = gui.add_number(
            'Display limit', 1_500_000, min=10_000, step=100_000, hint=('Beyond it, voxels merge into larger blocks')
        )
        self.voxel_note = gui.add_html('')
        heading(gui, 'Highlight')
        self.show_highlight = gui.add_checkbox('Show selection', True)
        self.colour = gui.add_rgb('Color', rgb255(SELECTION_COLOUR))
        heading(gui, 'Quality')
        self.slow = gui.add_checkbox(
            'Low bandwidth',
            False,
            hint=('Half resolution, stronger compression; screenshots are unaffected'),
        )
        self.scale = gui.add_dropdown(
            'Resolution', ['1', '0.5', '1.5', '2'], initial_value='1', hint='Relative to the training resolution'
        )
        self.fast_move = gui.add_checkbox('Low res while dragging', True)
        self.lossless = gui.add_checkbox('Lossless when still', False, hint='PNG transfer, more data')
        heading(gui, 'Camera')
        self.camera_mode = gui.add_dropdown(
            'View mode',
            list(CAMERA_MODES),
            initial_value=CAMERA_MODES[0],
            hint='Free: drag to turn in place, W/A/S/D to move, Q/E down / up',
        )
        self.view = gui.add_slider('Test view', 0, len(self.e.bundle.cameras['test_c2w']) - 1, 1, 0)
        go = gui.add_button('Go to test view', icon=viser.Icon.CAMERA, color='gray')
        heading(gui, 'Appearance')
        self.dark = gui.add_checkbox('Dark mode', True)
        help_button = gui.add_button('Help', icon=viser.Icon.HELP, color='gray')
        for h in (
            self.mode_dd,
            self.kind,
            self.level,
            self.show_highlight,
            self.colour,
            self.scale,
            self.slow,
            self.voxel_colour,
            self.voxel_scope,
            self.voxel_shape,
            self.voxel_edges,
            self.voxel_limit,
            self.overlay,
        ):
            h.on_update(lambda _: self.changed())
        self.voxel_size.on_update(lambda _: self.p.voxels.resize(self.e, self.voxel_size.value))
        self.dark.on_update(lambda _: theme(self.app.server, self.dark.value))
        go.on_click(lambda event: self.app.reset_camera(event.client, int(self.view.value)))
        self.camera_mode.on_update(lambda _: self.app.camera_mode_changed())
        help_button.on_click(lambda event: self.help(event.client))
        self.changed(initial=True)

    def mode(self):
        return 'voxels' if self.p.voxel_view() else MODES[self.mode_dd.value]

    def label_kind(self):
        return KINDS[self.kind.value]

    def label_level(self):
        return level_of(self.level.value)

    def highlight_colour(self):
        return tuple(v / 255 for v in self.colour.value)

    def sync_level(self, level):
        self.level.value = level

    def changed(self, initial=False):
        labels = (not self.p.voxel_view() and self.mode_dd.value == 'Labels') or (
            self.p.voxel_view() and self.voxel_colour.value == 'Labels'
        )
        self.kind.visible = self.level.visible = labels
        self.voxel_edges.visible = self.voxel_shape.value == 'Cubes'
        if self.p.topbar is not None:
            self.p.topbar.show()
        if not initial:
            self.p.update_voxels()
            self.p.update_inspect()
            self.app.redraw()

    def help(self, client):
        rows = ''.join(f'<tr><td class="ig-k"><span class="ig-kbd">{a}</span></td><td>{b}</td></tr>' for a, b in HELP)
        with client.gui.add_modal('Help') as modal:
            client.gui.add_html(f'<div class="ig-card ig-help"><table>{rows}</table></div>')
            client.gui.add_button('Close').on_click(lambda _: modal.close())


# --- application ---

THEME = (41, 121, 255)  # electric blue accent
ACCENT_RGB = tuple(v / 255 for v in THEME)
# Flat dark style on top of viser's Mantine theme (Mantine's static class names and colour variables) and the classes
# of the editor's own HTML (ig-*). Light mode keeps Mantine's light palette.
STYLE = '''<style>
html { font-size: 115%; }  /* every viser widget (rem based) 15 % larger */
:root {
  --ig-accent: #2979ff; --ig-accent-soft: rgba(41, 121, 255, 0.14);
  --ig-text: #1d2430; --ig-muted: #5d6779; --ig-faint: #8f98a8; --ig-line: #e3e7ee; --ig-card: #f3f5f8;
  --ig-warn: #c2700a;
}
html[data-mantine-color-scheme="dark"] {
  --ig-text: #e3e9f4; --ig-muted: #98a3b8; --ig-faint: #66718a; --ig-line: #1d2534; --ig-card: #10161f;
  --ig-warn: #f5a524;
  --mantine-color-body: #0a0d13;
  --mantine-color-dark-0: #e3e9f4; --mantine-color-dark-1: #b9c3d6; --mantine-color-dark-2: #8792a8;
  --mantine-color-dark-3: #56617a; --mantine-color-dark-4: #2b3447; --mantine-color-dark-5: #1d2534;
  --mantine-color-dark-6: #141a25; --mantine-color-dark-7: #0d1118; --mantine-color-dark-8: #090c11;
  --mantine-color-dark-9: #05070a;
}
.mantine-Button-root { box-shadow: none !important; font-weight: 500; letter-spacing: 0.01em; transition: none; }
.mantine-Button-root[data-variant="outline"] { border-color: var(--ig-line); color: var(--ig-text); }
.mantine-Button-root[data-variant="outline"]:hover { border-color: var(--ig-accent); color: var(--ig-accent);
  background: var(--ig-accent-soft); }
.mantine-Input-input { box-shadow: none !important; }
html[data-mantine-color-scheme="dark"] .mantine-Input-input {
  background: var(--ig-card); border-color: var(--ig-line); }
.mantine-Tabs-tab { font-weight: 500; letter-spacing: 0.02em; }
.mantine-Tabs-tab[data-active] { color: var(--ig-accent) !important; border-color: var(--ig-accent) !important; }
.mantine-Slider-bar, .mantine-Progress-section { background: var(--ig-accent) !important; }
.mantine-Slider-thumb { border-color: var(--ig-accent) !important; box-shadow: none !important; }
.mantine-Paper-root { box-shadow: none !important; }
.ig-title { font-size: 17.25px; font-weight: 650; color: var(--ig-text); letter-spacing: 0.02em; padding: 2px 0 6px; }
.ig-title .ig-sub { display: inline; margin-left: 8px; font-weight: 400; }
.ig-heading { margin: 14px 0 4px; padding: 10px 0 0 9px; border-top: 1px solid var(--ig-line); position: relative; }
.ig-heading::before { content: ""; position: absolute; left: 0; top: 12px; width: 3px; height: 13px;
  background: var(--ig-accent); border-radius: 1px; }
.ig-h { font-size: 14.37px; font-weight: 600; color: var(--ig-text); letter-spacing: 0.04em; }
.ig-sub { font-size: 13.22px; color: var(--ig-faint); margin-top: 2px; line-height: 1.5; }
.ig-heading details > summary { list-style: none; cursor: pointer; display: flex; flex-wrap: wrap; align-items: center;
  column-gap: 7px; }
.ig-heading details > summary .ig-sub { flex-basis: 100%; }
.ig-heading details > summary::-webkit-details-marker { display: none; }
.ig-q { display: inline-flex; align-items: center; justify-content: center; width: 16px; height: 16px;
  border: 1px solid var(--ig-line); border-radius: 50%; font-size: 10.92px; font-weight: 600; color: var(--ig-faint); }
.ig-heading details[open] .ig-q { color: var(--ig-accent); border-color: var(--ig-accent); }
.ig-more { font-size: 13.22px; color: var(--ig-muted); line-height: 1.55; margin: 4px 0 2px; padding: 6px 8px;
  background: var(--ig-card); border: 1px solid var(--ig-line); border-radius: 5px; }
.ig-note { font-size: 13.8px; line-height: 1.55; color: var(--ig-muted); }
.ig-card { background: var(--ig-card); border: 1px solid var(--ig-line); border-radius: 6px; padding: 7px 10px;
  font-size: 13.8px; color: var(--ig-text); }
.ig-card table { border-collapse: collapse; width: 100%; }
.ig-card td { padding: 2px 0; vertical-align: top; }
.ig-k { color: var(--ig-faint); padding-right: 12px !important; white-space: nowrap; }
.ig-faint { color: var(--ig-faint); font-variant-numeric: tabular-nums; }
.ig-warn { color: var(--ig-warn); }
.ig-status { font-size: 13.8px; color: var(--ig-text); font-variant-numeric: tabular-nums; padding-top: 2px; }
.ig-row { display: flex; justify-content: space-between; gap: 12px; }
.ig-message { color: var(--ig-faint); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ig-drawing { color: var(--ig-accent); font-weight: 600; white-space: normal; }
.ig-error { color: #ff5c5c; white-space: normal; }
.ig-records { max-height: 280px; overflow: auto; }
.ig-record { display: flex; gap: 8px; padding: 3px 0; }
.ig-record .ig-name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ig-off { opacity: 0.45; }
.ig-kbd { display: inline-block; font-size: 13.22px; padding: 1px 6px; border: 1px solid var(--ig-line);
  border-radius: 4px; background: var(--ig-card); color: var(--ig-text); }
.ig-help td { padding: 4px 0; line-height: 1.5; }
.ig-loading-title { font-size: 19.55px; font-weight: 650; color: var(--ig-text); letter-spacing: 0.02em; }
</style>'''
MOVING = 0.25  # seconds after the last camera update during which frames are rendered at half resolution


class UserError(ValueError):
    """An operation the user cannot do now (shown as the message only, without a traceback)."""


SLOW = 0.4  # seconds: tasks running longer show a loading toast
GESTURE_IDLE = 0.4  # seconds without a change that end a drag gesture (one undo step inside an operation)
SELECTION_COLOUR = (1.0, 0.22, 0.6)
HIGHLIGHT_FILL = 0.3  # opacity of the selection tint
HIGHLIGHT_OUTLINE = 2  # selection outline width (pixels)
GHOST_OPACITY = 0.25  # visibility of the rest while a cut isolates the selection
INSPECT_COLOUR = (1.0, 0.85, 0.0)
POLYGON_COLOUR = (0.0, 0.9, 1.0)


def frame_border(image, colour, width):
    """The drawing-mode frame: a border of `width` pixels around the view."""
    out = np.array(image, np.float32, copy=True)
    c = np.asarray(colour, np.float32)
    out[:width], out[-width:], out[:, :width], out[:, -width:] = c, c, c, c
    return out


def log(text):
    print(text, flush=True)


def theme(server, dark):
    """Dark (default) or light theme, control panel docked on the right."""
    server.gui.configure_theme(
        control_width='large', dark_mode=dark, show_logo=False, show_share_button=False, brand_color=THEME
    )
    server.gui.main_panel.dock_right()


def loading_html(text):
    import html

    return (
        '<div style="padding:4px 0"><div class="ig-loading-title">iGrid Editor</div><div class="ig-note" '
        f'style="margin-top:6px">{html.escape(str(text))}</div></div>'
    )


def port_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(('127.0.0.1', port))
            return True
        except OSError:
            return False


def c2w_of(camera):
    import viser.transforms as tf

    c2w = np.eye(4)
    c2w[:3, :3] = tf.SO3(np.asarray(camera.wxyz)).as_matrix()
    c2w[:3, 3] = camera.position
    return c2w


class ClientView:
    """Render loop of one browser tab: half resolution while the camera moves, full resolution when it rests."""

    def __init__(self, app, client):
        self.app, self.client = app, client
        self.wake = threading.Event()
        self.last_move = 0.0
        self.cam = None  # igrid.model camera of the last full-resolution frame
        self.pick_cache = None  # (key, rows, depth)
        self.alive = True
        client.camera.on_update(lambda _: self.moved())
        threading.Thread(target=self.loop, daemon=True).start()

    def moved(self):
        self.last_move = time.time()
        self.wake.set()
        panels = getattr(self.app, 'panels', None)
        if panels is not None and panels.draw is not None and panels.voxel_view():
            panels.update_draw_overlay()  # the drawn line stays fixed on the screen

    def size(self, scale):
        cam = self.client.camera
        base = self.app.base_size * scale
        aspect = cam.aspect
        w, h = (base, base / aspect) if aspect >= 1 else (base * aspect, base)
        return max(int(round(w)), 8), max(int(round(h)), 8)

    def camera(self, scale=1.0):
        cam = self.client.camera
        w, h = self.size(scale)
        return self.app.editor.camera(c2w_of(cam), cam.fov, w, h)

    def pick(self):
        """Pick map of the last full-resolution frame (recomputed when the camera or the geometry changed)."""
        cam = self.cam or self.camera(self.app.display_scale())
        e = self.app.editor
        panels = self.app.panels
        key = (
            tuple(np.round(cam.c2w.cpu().numpy().ravel(), 6)),
            cam.width,
            cam.height,
            e.geometry_version,
            panels.isolation_version,
        )
        if self.pick_cache is None or self.pick_cache[0] != key:
            with self.app.lock, e.isolated(panels.isolate, 0.0):  # ghosts cannot be picked
                rows, depth, _ = e.pick(cam)
            self.pick_cache = (key, rows, depth)
        return cam, self.pick_cache[1], self.pick_cache[2]

    def loop(self):
        while self.alive and not self.app.stopping.is_set():
            if not self.wake.wait(0.2):
                continue
            self.wake.clear()
            if not self.app.ready or self.app.busy_render:
                continue
            try:
                if not self.client.camera.update_timestamp:
                    time.sleep(0.1)
                    self.wake.set()
                    continue
                moving = time.time() - self.last_move < MOVING
                self.frame(moving)
                if moving:  # the resting frame follows
                    threading.Timer(MOVING, self.wake.set).start()
            except Exception as error:
                if self.app.stopping.is_set() or not self.alive:
                    return
                self.app.say(f'Render failed: {error}')
                traceback.print_exc()
                time.sleep(1.0)

    def frame(self, moving):
        app = self.app
        d = app.panels.view_tab
        mode = d.mode()
        if mode == 'voxels':
            self.client.scene.set_background_image(None)
            return
        scale = app.display_scale() * (0.5 if moving and d.fast_move.value else 1.0)
        cam = self.camera(scale)
        e = app.editor
        isolate = app.panels.isolate
        draw = app.panels.draw
        piece = None if draw is None else draw.get('piece')
        with app.lock:
            with e.isolated(isolate, 0.0):  # isolation: the isolated part alone, never hidden by the rest
                image, alpha = e.display(cam, mode, d.label_level(), d.label_kind())
                show = d.show_highlight.value and e.selected.any() and piece is None
                coverage = e.coverage(cam, e.selected) if show else None
            if isolate is not None:  # the rest as a faded ghost behind and around it
                full, _ = e.display(cam, mode, d.label_level(), d.label_kind())
                background = 0.0 if mode in ('residual', 'opacity') else float(e.meta['background_brightness'])
                image = image + (1 - alpha[..., None]) * GHOST_OPACITY * (full - background)
            if coverage is not None:
                image = highlight(
                    image,
                    coverage,
                    d.highlight_colour(),
                    HIGHLIGHT_FILL,
                    int(round(HIGHLIGHT_OUTLINE * scale)),
                    (1.0, 1.0, 1.0) if mode == 'opacity' else None,
                )
                image = image.cpu().numpy()
        if app.inspected is not None:
            image = draw_lines(
                image,
                cam,
                box_segments(e.voxel_corners(app.inspected)),
                INSPECT_COLOUR,
                max(1, int(round(2 * scale))),
            )
        if draw is not None:
            if piece is not None:  # a cut: only the picked pieces in the selection colour
                width = max(1, int(round(HIGHLIGHT_OUTLINE * scale)))
                with app.lock:  # the rest of the selection keeps its own colours (it stays clear, the model a ghost)
                    fill = max(HIGHLIGHT_FILL, 0.55)
                    image = highlight(image, e.coverage(cam, piece), d.highlight_colour(), fill, width)
                    image = image.cpu().numpy()
            world = app.panels.draw_world()
            if world is not None:
                uv, z = project_points(cam, world)
                points = [tuple(p) for p in uv[z > 0]]
                closed = draw['kind'] == 'polygon' and len(draw['anchors']) > 2
                marks = points if draw['kind'] == 'cut' else points[:1]
                image = draw_polygon(image, points, POLYGON_COLOUR, max(2, int(round(2 * scale))), closed, marks)
            image = frame_border(image, ACCENT_RGB, max(3, int(round(4 * scale))))
        depth = None
        if not moving:
            self.cam = cam
            if d.overlay.value:
                _, _, depth = self.pick()
                depth = depth.cpu().numpy()
                depth = np.where(np.isfinite(depth), depth, 1e6).astype(np.float32)
        lossless = not moving and d.lossless.value and not d.slow.value
        quality = 70 if d.slow.value else (75 if moving else 90)
        self.client.scene.set_background_image(
            (np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8),
            format='png' if lossless else 'jpeg',
            jpeg_quality=None if lossless else quality,
            depth=depth,
        )


class App:
    def __init__(self, args):
        import viser

        self.args = args
        self.lock = threading.RLock()
        self.stopping = threading.Event()
        self.reason = None
        self.editor = None
        self.ready = False  # set once the panels exist: views start and the panels are used only from then on
        self.views = {}
        self.views_lock = threading.Lock()
        self.loading_modals = {}  # client id -> (modal, text, progress bar) shown while loading
        self.loading_state = ('Loading, please wait…', 0.0)  # text, percent
        self.inspected = None
        self.busy_render = False
        self.task = None
        self.message = 'Loading…'
        self.error = False
        self.ever_connected, self.started, self.idle_since = False, time.time(), None
        if not port_free(args.port):
            raise SystemExit(
                f'Port {args.port} is in use; the editor does not switch ports. Close the process using it, or pass '
                'another --port.'
            )
        self.server = viser.ViserServer(host=args.host, port=args.port, label='iGrid Editor', verbose=False)
        if self.server.get_port() != args.port:
            self.server.stop()
            raise SystemExit(f'viser could not bind port {args.port}')
        theme(self.server, True)
        self.server.gui.add_html(STYLE)  # the editor's style sheet (kept for the whole session)
        self.loading = self.server.gui.add_html(loading_html('Loading, please wait…'))
        self.progress = self.server.gui.add_progress_bar(0.0, animated=True, color=THEME)
        self.server.on_client_connect(self.connect)
        self.server.on_client_disconnect(self.disconnect)

    # Loading -----------------------------------------------------------------------------------------------------------
    def load(self):
        from igrid.edit import session
        from igrid.edit.session import Editor, new_session

        steps = [time.time()]

        def note(text, percent):
            self.loading.content = loading_html(text)
            self.progress.value = percent
            self.loading_progress(text, percent)
            log('[editor] ' + text)

        note('Checking the editor bundle…', 5)
        checkpoint = getattr(self.args, 'checkpoint', None)
        if checkpoint and not self.args.run:
            raise SystemExit('--checkpoint needs --run')
        path = session.ensure(
            self.args.run,
            self.args.bundle,
            log=lambda text: note(f'Building the editor bundle (first time only): {text}', 15),
            checkpoint=checkpoint,
        )
        note(f'Reading the editor bundle {path}', 40)
        bundle = session.Bundle(path)
        meta = bundle.meta
        if meta.get('checkpoint_tag'):
            log(
                f"[editor] Weights: {meta["source_checkpoint"]}; R and S are displayed with the run's display scale K = {meta["K"]:.4g} (for "
                'final.npz; weights of other stages may be off in overall brightness, which does not affect '
                'editing)'
            )
        if not meta.get('has_labels', True):
            log('[editor] No-label mode: region / material selection, label displays and New material are unavailable')
        elif meta.get('label_coverage', 1.0) < 1.0:
            log(
                f'[editor] Label coverage: {100 * meta["label_coverage"]:.1f}% of the labeled voxels are in these weights'
            )
        note('Initializing the GPU and renderer (the first start compiles the CUDA extension, about 1 minute)…', 60)
        grid = bundle.grid()
        note('Preparing the editor…', 85)
        editor = Editor(bundle, grid)
        self.session = Path(self.args.session) if self.args.session else new_session(bundle.meta)
        self.loaded = []  # session folders merged in with Load, in order; Save offers them as targets
        if self.args.session and (self.session / 'edits.json').is_file():
            editor.load_session(self.session)
        sizes = bundle.cameras['test_size']
        self.base_size = int(sizes[:, :2].max())
        self.up = bundle.cameras['up'].astype(np.float64)
        self.editor = editor
        note('Building the interface…', 95)

        self.panels = Panels(self)
        self.server.scene.set_up_direction(tuple(self.up))
        self.loading.remove()
        self.progress.remove()
        with self.views_lock:
            self.ready = True
            for client_id in list(self.loading_modals):
                self.close_loading(client_id)
        log(
            f'[editor] Ready: {bundle.meta["dataset"]}/{bundle.meta["scene"]}/{bundle.meta["seed_folder"]}, {editor.capacity:,} voxels, {time.time() - steps[0]:.1f} s'
        )
        self.say('Ready')
        for client in self.server.get_clients().values():  # pages that connected while loading
            self.start_view(client)
        if self.panels.rendered is None:  # the voxel grid's default scope: computed in the background from the start
            self.panels.compute_rendered()

    def display_scale(self):
        """Displayed resolution relative to the training resolution (halved in the slow-network mode)."""
        if not self.ready:
            return 1.0
        view = self.panels.view_tab
        return float(view.scale.value) * (0.5 if view.slow.value else 1.0)

    # Clients -----------------------------------------------------------------------------------------------------------
    def connect(self, client):
        self.ever_connected = True
        with self.views_lock:
            if not self.ready:  # still loading: a progress window in the middle of the page until ready
                self.show_loading(client)
                return
        self.start_view(client)

    def show_loading(self, client):
        text, percent = self.loading_state
        modal = client.gui.add_modal('iGrid Editor is loading')
        with modal:
            label = client.gui.add_html(loading_html(text))
            bar = client.gui.add_progress_bar(percent, animated=True, color=THEME)
            client.gui.add_html(note('This window closes by itself when loading is done; no need to reload the page.'))
        self.loading_modals[client.client_id] = (modal, label, bar)

    def loading_progress(self, text, percent):
        percent = float(min(max(percent, 0), 100))
        with self.views_lock:
            self.loading_state = (text, percent)
            for _, label, bar in self.loading_modals.values():
                try:
                    label.content = loading_html(text)
                    bar.value = percent
                except Exception:  # a page that just closed
                    pass

    def close_loading(self, client_id):
        entry = self.loading_modals.pop(client_id, None)
        if entry is not None:
            try:
                entry[0].close()
            except Exception:
                pass

    def start_view(self, client):
        with self.views_lock:
            if not self.ready or client.client_id in self.views:
                return
            self.reset_camera(client, 0)
            self.views[client.client_id] = ClientView(self, client)
            self.views[client.client_id].wake.set()

    def disconnect(self, client):
        with self.views_lock:
            self.close_loading(client.client_id)
        view = self.views.pop(client.client_id, None)
        if view is not None:
            view.alive = False

    def reset_camera(self, client, view):
        c = self.editor.bundle.cameras
        view = int(np.clip(view, 0, len(c['test_c2w']) - 1))
        c2w = c['test_c2w'][view].astype(np.float64)
        h, fy = float(c['test_size'][view][0]), float(c['test_intrinsics'][view][1])
        import viser.transforms as tf

        with client.atomic():
            client.camera.fov = float(2 * np.arctan(0.5 * h / fy))
            client.camera.wxyz = tf.SO3.from_matrix(c2w[:3, :3]).wxyz
            client.camera.position = c2w[:3, 3]
            client.camera.look_at = c2w[:3, 3] + c2w[:3, 2] * self.pivot_distance(c2w)
            client.camera.up_direction = tuple(self.up)

    def focus_distance(self, c2w):
        """Distance to the scene in front of a camera: to the origin (object scenes) or 1.5x the near plane (LLFF)."""
        if self.editor.llff:
            return 3.0
        return float(max(np.linalg.norm(c2w[:3, 3]), 1e-3))

    def free_view(self):
        panels = getattr(self, 'panels', None)
        return panels is not None and panels.view_tab.camera_mode.value == CAMERA_MODES[1]

    def free_distance(self):
        """Pivot distance of the free view: FREE_PIVOT x the scene distance of the first test camera."""
        return FREE_PIVOT * self.focus_distance(self.editor.bundle.cameras['test_c2w'][0].astype(np.float64))

    def pivot_distance(self, c2w):
        return self.free_distance() if self.free_view() else self.focus_distance(c2w)

    def camera_mode_changed(self):
        """Move every client's orbit pivot: just in front of the camera (free view), or the scene centre (orbit; object
        scenes turn the camera to the origin, LLFF keeps the view direction)."""
        for client in self.server.get_clients().values():
            c2w = c2w_of(client.camera)
            if self.free_view() or self.editor.llff:
                target = c2w[:3, 3] + c2w[:3, 2] * self.pivot_distance(c2w)
            else:
                target = np.zeros(3)
            client.camera.look_at = target

    def redraw(self):
        for view in list(self.views.values()):
            view.wake.set()

    # State changes -----------------------------------------------------------------------------------------------------
    def say(self, text, error=False, toast=None):
        """Status-line message; error: shown in red with a red toast; toast: a toast title (body = text)."""
        self.message, self.error = text, error
        log('[editor] ' + text)
        if self.ready:
            self.panels.status()
        if error:
            self.notify('Cannot do that', text, color='red')
        elif toast:
            self.notify(toast, text)

    def notify(self, title, body='', color=None, loading=False, seconds=4.0):
        """Toast on every connected page; returns the handles (updated later for a loading toast)."""
        handles = []
        for client in self.server.get_clients().values():
            try:
                handles.append(
                    client.add_notification(
                        title,
                        body,
                        loading=loading,
                        with_close_button=not loading,
                        auto_close_seconds=None if loading else seconds,
                        color=color if color else THEME,
                    )
                )
            except Exception:  # a page that just closed
                pass
        return handles

    def changed(self, model=False, selection=False):
        """Something changed: refresh the views, the voxel display and the panels."""
        if not self.ready:
            return
        self.panels.refresh(model=model, selection=selection)
        self.redraw()

    def run(self, title, fn, model=False, selection=False):
        """Run fn in the background (one task at a time) and report its result."""
        if self.task is not None and self.task.is_alive():
            self.say(f'"{self.task.name}" is running, please wait')
            return

        done, toasts = threading.Event(), []

        def progress():  # a loading toast for tasks slower than SLOW seconds
            if not done.wait(SLOW):
                toasts.extend(self.notify(f'{title}…', 'Please wait', loading=True))

        def work():
            start = time.time()
            self.say(f'{title}…')
            threading.Thread(target=progress, daemon=True).start()
            failed = False
            try:
                with self.lock:
                    result = fn()
                text = result if isinstance(result, str) else f'{title}: done'
                seconds = time.time() - start
                text = text if seconds < 2 else f'{text} ({seconds:.0f} s)'
            except UserError as error:  # a mistake of the user: the message only
                text, failed = str(error), True
            except Exception as error:
                traceback.print_exc()
                text, failed = f'{title} failed: {error}', True
            done.set()
            for toast in toasts:  # the loading toast becomes the result
                try:
                    toast.title, toast.body = 'Cannot do that' if failed else f'{title}: done', text
                    toast.loading, toast.with_close_button, toast.auto_close_seconds = False, True, 4.0
                    toast.color = 'red' if failed else THEME
                except Exception:
                    pass
            self.message, self.error = text, failed
            log('[editor] ' + text)
            if failed and not toasts:
                self.notify('Cannot do that', text, color='red')
            self.changed(model=model, selection=selection)

        self.task = threading.Thread(target=work, name=title, daemon=True)
        self.task.start()

    # Lifecycle ---------------------------------------------------------------------------------------------------------
    def request_stop(self, reason):
        if not self.stopping.is_set():
            self.reason = reason
            self.stopping.set()

    def watch(self):
        while not self.stopping.wait(1.0):
            if self.server.get_clients():
                self.ever_connected, self.idle_since = True, None
            elif self.ever_connected:
                self.idle_since = self.idle_since or time.time()
                if time.time() - self.idle_since > self.args.idle_exit:
                    self.request_stop(f'All browser pages have been closed for {self.args.idle_exit:g} s')
            elif time.time() - self.started > self.args.connect_timeout:
                self.request_stop(f'Nobody connected within {self.args.connect_timeout:g} s')

    def shutdown(self):
        log(f'[editor] Quitting: {self.reason}')
        if self.editor is not None and self.editor.dirty and self.editor.layers:
            with self.lock:
                out = self.editor.save_session(self.session, dict(autosave_reason=self.reason))
            log(f'[editor] Unsaved history saved to {out}')
        for view in self.views.values():
            view.alive = False
        try:
            self.server.stop()
        except Exception as error:
            log(f'[editor] Could not stop the server: {error}')
        log(f'[editor] Port {self.args.port} closed, exiting')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path, help='finished run folder (the bundle is built on first use)')
    source.add_argument('--bundle', type=Path, help='editor bundle folder (e.g. copied to another machine)')
    parser.add_argument(
        '--checkpoint',
        type=Path,
        help='checkpoint of the run to edit (default <run>/final.npz; relative to the run folder, or any path); the '
        "run's labels follow it by voxel coordinates",
    )
    parser.add_argument(
        '--session', type=Path, help='session folder to open or create (default: a new one in <run>/editor/)'
    )
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument(
        '--host', default='127.0.0.1', help='bind address (127.0.0.1: reachable only via localhost / ssh forward)'
    )
    parser.add_argument(
        '--idle-exit', type=float, default=120.0, help='exit when every tab has been closed this many seconds'
    )
    parser.add_argument(
        '--connect-timeout', type=float, default=1800.0, help='exit when nobody connects in this many seconds'
    )
    args = parser.parse_args()
    app = App(args)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda number, _: app.request_stop(signal.Signals(number).name))
    log(f'[editor] Open http://localhost:{args.port}')

    failed = []

    def load():
        try:
            app.load()
        except Exception as error:
            failed.append(error)
            traceback.print_exc()
            app.loading.content = loading_html(f'Loading failed: {error}')
            app.loading_progress(f'Loading failed: {error} (see the terminal)', 100)
            app.request_stop(f'Loading failed: {error}')

    threading.Thread(target=load, daemon=True).start()
    try:
        app.watch()
    finally:
        app.shutdown()
        os._exit(1 if failed else 0)


if __name__ == '__main__':
    main()
