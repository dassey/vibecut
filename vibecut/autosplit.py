import json
import math
import os
import queue
import threading
import time

import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector


def _sibling(name):
    try:
        return __import__(__package__ + "." + name, fromlist=[name]) if __package__ else None
    except ImportError:
        return None


def _load_sibling(name):
    mod = _sibling(name)
    if mod is not None:
        return mod
    import importlib.util as _ilu
    import sys as _sys
    if name in _sys.modules:
        return _sys.modules[name]
    spec = _ilu.spec_from_file_location(
        name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


partscan = _load_sibling("partscan")
partsplit = _load_sibling("partsplit")
partline = _load_sibling("partline")
partseam = _load_sibling("partseam")
partjoint = _load_sibling("partjoint")
parttidy = _load_sibling("parttidy")

ATTR_CELL = "vc_cell"
ATTR_PART = "vc_part"
COL_ATTR = "VibeCut_Parts"
PROP_TREE = "vc_tree_a"
PROP_FINS = "vc_fins_of"
PROP_SRC = "vc_piece_of"
PROP_HOME = "vc_home"
PROP_DIR = "vc_explode"
PROP_CAPS = "vc_caps"
PROP_LAYOUT = "vc_layout_from"
COLL_PREFIX = "VibeCut Pieces - "
MAX_FACES = 6_000_000


def mm_per_unit(scene):
    us = scene.unit_settings
    if us.system == 'NONE' or abs(us.scale_length - 1.0) < 1e-9:
        return 1.0
    return round(us.scale_length * 1000.0, 6)


def tri_arrays(ob):
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    mw = np.array(ob.matrix_world, dtype=np.float64)
    co = (co.astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]).astype(np.float32)
    me.calc_loop_triangles()
    m = len(me.loop_triangles)
    tri = np.empty(m * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    tp = np.empty(m, dtype=np.int32)
    me.loop_triangles.foreach_get("polygon_index", tp)
    return co, tri.reshape(m, 3), tp


def get_face_attr(me, name):
    a = me.attributes.get(name)
    if a is None or a.domain != 'FACE' or a.data_type != 'INT':
        return None
    n = len(me.polygons)
    if len(a.data) != n:
        if not me.is_editmode:
            return None
        import bmesh
        bm = bmesh.from_edit_mesh(me)
        layer = bm.faces.layers.int.get(name)
        if layer is None:
            return None
        return np.fromiter((f[layer] for f in bm.faces), dtype=np.int32,
                           count=len(bm.faces))
    out = np.empty(n, dtype=np.int32)
    a.data.foreach_get("value", out)
    return out


def set_face_attr(me, name, values):
    a = me.attributes.get(name)
    if a is not None and (a.domain != 'FACE' or a.data_type != 'INT'):
        me.attributes.remove(a)
        a = None
    if a is None:
        a = me.attributes.new(name, 'INT', 'FACE')
    a.data.foreach_set("value", np.ascontiguousarray(values, dtype=np.int32))


_tree_cache = {}


def store_tree(me, res):
    me["vc_tree_a"] = [int(x) for x in res["ma"]] or [0]
    me["vc_tree_b"] = [int(x) for x in res["mb"]] or [0]
    me["vc_tree_cost"] = [float(x) for x in res["cost"]] or [0.0]
    me["vc_tree_adj"] = [int(x) for x in np.asarray(res["adj"]).ravel()] or [0, 0]
    me["vc_tree_n"] = int(len(res["area"]))
    me["vc_tree_suggest"] = int(res["suggest"])
    me["vc_tree_shells"] = int(res.get("shells", 1))
    _tree_cache.pop(me.name, None)


def clear_tree(me):
    for k in ("vc_tree_a", "vc_tree_b", "vc_tree_cost", "vc_tree_adj", "vc_tree_n",
              "vc_tree_suggest", "vc_tree_shells"):
        if k in me:
            del me[k]
    _tree_cache.pop(me.name, None)


def has_tree(me):
    return "vc_tree_n" in me and me.attributes.get(ATTR_CELL) is not None


def load_tree(me):
    if "vc_tree_n" not in me:
        return None
    n = int(me["vc_tree_n"])
    t = _tree_cache.get(me.name)
    if t is not None and t["n"] == n and t["ptr"] == me.as_pointer():
        return t
    m = max(0, n - 1)
    try:
        ma = np.array(list(me["vc_tree_a"]), dtype=np.int64)[:m]
        mb = np.array(list(me["vc_tree_b"]), dtype=np.int64)[:m]
        cost = np.array(list(me["vc_tree_cost"]), dtype=np.float64)[:m]
        adj = np.array(list(me["vc_tree_adj"]), dtype=np.int64).reshape(-1, 2)
    except Exception:
        return None
    if len(ma) != m or len(mb) != m:
        return None
    t = dict(n=n, ma=ma, mb=mb, cost=cost, adj=adj, ptr=me.as_pointer(),
             suggest=int(me.get("vc_tree_suggest", min(n, 8))),
             shells=int(me.get("vc_tree_shells", 1)))
    _tree_cache.clear()
    _tree_cache[me.name] = t
    return t


_BASE_COLORS = [
    (0.36, 0.71, 0.84), (0.42, 0.75, 0.38), (0.93, 0.60, 0.26), (0.66, 0.45, 0.85),
    (0.90, 0.42, 0.47), (0.95, 0.84, 0.38), (0.33, 0.52, 0.86), (0.86, 0.72, 0.56),
    (0.35, 0.76, 0.66), (0.92, 0.52, 0.72), (0.60, 0.66, 0.30), (0.55, 0.60, 0.72),
    (0.78, 0.33, 0.30), (0.30, 0.62, 0.55), (0.98, 0.72, 0.52), (0.50, 0.42, 0.70),
]


def palette(n):
    import colorsys
    out = np.ones((max(n, 1), 4), dtype=np.float32)
    for i in range(n):
        if i < len(_BASE_COLORS):
            out[i, :3] = _BASE_COLORS[i]
        else:
            h = (0.11 + i * 0.61803398875) % 1.0
            out[i, :3] = colorsys.hsv_to_rgb(h, 0.45 + 0.2 * ((i * 7) % 3) / 2,
                                             0.70 + 0.25 * ((i * 5) % 4) / 3)
    return out


def part_colors(me, part=None):
    if part is None:
        part = get_face_attr(me, ATTR_PART)
    n_part = int(part.max()) + 1 if part is not None and len(part) else 1
    pal = palette(n_part)
    tree = load_tree(me)
    cell = get_face_attr(me, ATTR_CELL)
    if tree is None or cell is None or part is None or not len(tree["adj"]):
        return pal
    leaf_part = np.full(tree["n"], -1, dtype=np.int64)
    ok = (cell >= 0) & (cell < tree["n"])
    leaf_part[cell[ok]] = part[ok]
    a, b = leaf_part[tree["adj"][:, 0]], leaf_part[tree["adj"][:, 1]]
    m = (a != b) & (a >= 0) & (b >= 0)
    nb = {}
    for x, y in set(zip(a[m].tolist(), b[m].tolist())):
        nb.setdefault(x, set()).add(y)
        nb.setdefault(y, set()).add(x)
    n_base = len(_BASE_COLORS)
    used_by = {}
    out = pal.copy()
    for p in range(n_part):
        taken = {used_by[q] for q in nb.get(p, ()) if q in used_by}
        ci = next((c for c in ((p + j) % n_base for j in range(n_base)) if c not in taken), None)
        if ci is None:
            continue
        used_by[p] = ci
        out[p, :3] = _BASE_COLORS[ci]
        if p >= n_base:
            f = 0.86 + 0.14 * ((p // n_base) % 2)
            out[p, :3] = np.clip(out[p, :3] * f + (1 - f) * 0.5 * ((p // n_base) % 3 == 2), 0, 1)
    return out


def paint(ob, highlight=()):
    me = ob.data
    part = get_face_attr(me, ATTR_PART)
    if part is None:
        return False
    pal = part_colors(me, part)
    me["vc_shown"] = int(len(np.unique(part)))
    for h in highlight:
        if 0 <= h < len(pal):
            pal[h, :3] = pal[h, :3] * 0.2 + 0.8
    n_poly = len(me.polygons)
    lt = np.empty(n_poly, dtype=np.int32)
    me.polygons.foreach_get("loop_total", lt)
    col = np.repeat(pal[part], lt, axis=0)
    attr = me.color_attributes.get(COL_ATTR)
    if attr is not None and (attr.domain != 'CORNER' or attr.data_type != 'BYTE_COLOR'):
        me.color_attributes.remove(attr)
        attr = None
    if attr is None:
        attr = me.color_attributes.new(COL_ATTR, 'BYTE_COLOR', 'CORNER')
    attr.data.foreach_set("color_srgb", col.ravel())
    try:
        me.color_attributes.active_color = attr
    except Exception:
        pass
    me.update()
    return True


def _viewport_spaces(context):
    spaces = []
    wm = context.window_manager
    wins = [context.window] if context.window else list(wm.windows)
    for win in wins:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                for s in area.spaces:
                    if s.type == 'VIEW_3D':
                        spaces.append(s)
    return spaces


def show_colors(context, mode='VERTEX'):
    for s in _viewport_spaces(context):
        if s.shading.type not in {'SOLID'}:
            s.shading.type = 'SOLID'
        s.shading.color_type = mode


class PartIndex:

    def __init__(self, me):
        n_v, n_f, n_l = len(me.vertices), len(me.polygons), len(me.loops)
        co = np.empty(n_v * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        self.co = co.reshape(n_v, 3)
        me.calc_loop_triangles()
        m = len(me.loop_triangles)
        tri = np.empty(m * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tri)
        self.tri = tri.reshape(m, 3)
        self.tri_face = np.empty(m, dtype=np.int32)
        me.loop_triangles.foreach_get("polygon_index", self.tri_face)
        lv = np.empty(n_l, dtype=np.int32)
        me.loops.foreach_get("vertex_index", lv)
        ls = np.empty(n_f, dtype=np.int32)
        me.polygons.foreach_get("loop_start", ls)
        lt = np.empty(n_f, dtype=np.int32)
        me.polygons.foreach_get("loop_total", lt)
        nxt = np.arange(1, n_l + 1, dtype=np.int64)
        if n_f:
            nxt[ls.astype(np.int64) + lt - 1] = ls
        a = lv.astype(np.int64)
        b = a[nxt] if n_l else a
        self.n_faces = n_f
        self._side_face = np.repeat(np.arange(n_f, dtype=np.int64), lt)
        self._group(a, b, n_v)
        if n_l and float((self._cnt == 1).mean()) > 0.5:
            w = _same_place(self.co)
            self._group(w[a], w[b], n_v)
        first = self._order[self._starts] if n_l else np.zeros(0, dtype=np.int64)
        self._ea, self._eb = a[first], b[first]
        self.part = None
        self.n = 0

    def _group(self, a, b, n_v):
        key = np.minimum(a, b) * np.int64(n_v) + np.maximum(a, b)
        self._order = np.argsort(key, kind="stable")
        ks = key[self._order]
        if len(ks):
            self._starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        else:
            self._starts = np.zeros(0, dtype=np.int64)
        self._cnt = np.diff(np.r_[self._starts, len(ks)])

    def same(self, part):
        return (self.part is not None and len(part) == len(self.part)
                and bool(np.array_equal(part, self.part)))

    def relabel(self, part):
        part = np.asarray(part, dtype=np.int64)
        self.part = part
        self.n = int(part.max()) + 1 if len(part) else 0
        at = np.arange(self.n + 1)
        if len(self._starts):
            lab = part[self._side_face][self._order]
            lo = np.minimum.reduceat(lab, self._starts)
            hi = np.maximum.reduceat(lab, self._starts)
        else:
            lo = hi = np.zeros(0, dtype=np.int64)
        e = np.flatnonzero((lo != hi) | (self._cnt == 1))
        two = lo[e] != hi[e]
        lab = np.concatenate([lo[e], hi[e][two]])
        ed = np.concatenate([e, e[two]])
        o = np.argsort(lab, kind="stable")
        self._b_edge = ed[o]
        self._b_at = np.searchsorted(lab[o], at)
        self._lo, self._hi = lo, hi
        tl = part[self.tri_face] if len(self.tri_face) else np.zeros(0, dtype=np.int64)
        self._t_order = np.argsort(tl, kind="stable")
        self._t_at = np.searchsorted(tl[self._t_order], at)

    def n_tris(self, p):
        if not 0 <= p < self.n:
            return 0
        return int(self._t_at[p + 1] - self._t_at[p])

    def tris(self, p):
        if not 0 <= p < self.n:
            return np.zeros((0, 3, 3), dtype=np.float32)
        t = self._t_order[self._t_at[p]:self._t_at[p + 1]]
        return self.co[self.tri[t]]

    def border_edges(self, p, other=None):
        if not 0 <= p < self.n:
            return np.zeros(0, dtype=np.int64)
        e = self._b_edge[self._b_at[p]:self._b_at[p + 1]]
        if other is not None:
            a, b = min(p, other), max(p, other)
            e = e[(self._lo[e] == a) & (self._hi[e] == b)]
        return e

    def border(self, p, other=None):
        e = self.border_edges(p, other)
        return np.stack([self.co[self._ea[e]], self.co[self._eb[e]]], axis=1)


def _same_place(co):
    if not len(co):
        return np.zeros(0, dtype=np.int64)
    span = float(np.ptp(co, axis=0).max()) or 1.0
    q = np.round(co.astype(np.float64) / (span * 1e-6)).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    return inv.reshape(-1).astype(np.int64)


_HL_HANDLES = "vibecut_as_pick_handles"
HL = {}
_hl_gpu = {"ver": -1, "items": {}}
HL_HOVER = (1.0, 1.0, 1.0)
HL_PICK = (1.0, 0.50, 0.05)
HL_NEW = (1.0, 0.92, 0.30)
HL_NO = (1.0, 0.25, 0.20)
HL_NEARER = 0.004


def hl_reset():
    HL.clear()
    HL.update(ob="", index=None, ver=0, hover=-1, picked=[], marks=[],
              flash=None, tip="", mouse=None, region=0)


hl_reset()


def hl_flash(parts, color, seconds=1.5, seam=None, tip=""):
    HL["flash"] = dict(parts=list(parts), color=color, seam=seam, tip=tip,
                       t0=time.time(), dur=seconds)


def _hl_fade():
    f = HL.get("flash")
    if not f:
        return None
    k = 1.0 - (time.time() - f["t0"]) / f["dur"]
    return k if k > 0.0 else None


def _hl_batch(kind, key):
    g = _hl_gpu
    if g["ver"] != HL["ver"]:
        g["items"] = {}
        g["ver"] = HL["ver"]
    it = g["items"].get((kind, key))
    if it is None:
        import gpu
        from gpu_extras.batch import batch_for_shader
        idx = HL["index"]
        if kind == "fill":
            pts = np.ascontiguousarray(idx.tris(key).reshape(-1, 3))
            sh, typ = gpu.shader.from_builtin('UNIFORM_COLOR'), 'TRIS'
        else:
            pts = idx.border(*key) if isinstance(key, tuple) else idx.border(key)
            pts = np.ascontiguousarray(pts.reshape(-1, 3))
            sh, typ = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR'), 'LINES'
        it = batch_for_shader(sh, typ, {"pos": pts}) if len(pts) else False
        if len(g["items"]) > 48:
            g["items"] = {}
        g["items"][(kind, key)] = it
    return it


def _hl_draw_view():
    idx = HL.get("index")
    ob = bpy.data.objects.get(HL.get("ob") or "")
    if idx is None or ob is None:
        return
    try:
        _hl_draw_view_do(idx, ob)
    except Exception as e:
        print("VibeCut: part highlight stopped:", e)
        HL["index"] = None


def _hl_draw_view_do(idx, ob):
    import gpu
    from mathutils import Matrix
    picked = [p for p in HL["picked"] if 0 <= p < idx.n]
    hover = HL["hover"] if 0 <= HL["hover"] < idx.n else -1
    fade = _hl_fade()
    flash = HL["flash"] if fade is not None else None
    wash, rims = [], []
    for p in picked:
        wash.append((p, (1.0, 1.0, 1.0, 0.42)))
        rims.append((p, HL_PICK, 1.0, 3.5))
    if hover >= 0:
        wash.append((hover, (1.0, 1.0, 1.0, 0.12 if hover in picked else 0.30)))
        rims.append((hover, HL_HOVER, 1.0, 3.0))
    if flash:
        col = flash["color"]
        for p in flash["parts"]:
            if 0 <= p < idx.n:
                wash.append((p, (col[0], col[1], col[2], 0.55 * fade * fade)))
                rims.append((p, col, fade, 3.0))
        if flash["seam"]:
            rims.append((tuple(flash["seam"]), col, min(1.0, 2.0 * fade), 6.0))
    if not wash and not rims:
        return
    rv3d = bpy.context.region_data
    if rv3d is None or rv3d.is_perspective:
        s = 1.0 - HL_NEARER
        near = Matrix.Diagonal((s, s, s, 1.0))
    else:
        near = Matrix.Translation((0.0, 0.0, HL_NEARER * rv3d.view_distance))
    ui = bpy.context.preferences.system.ui_scale
    flat = gpu.shader.from_builtin('UNIFORM_COLOR')
    line = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    gpu.matrix.push()
    gpu.matrix.load_matrix(near @ gpu.matrix.get_model_view_matrix() @ ob.matrix_world)
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_mask_set(False)
    try:
        gpu.state.depth_test_set('LESS_EQUAL')
        flat.bind()
        for p, col in wash:
            b = _hl_batch("fill", p)
            if b:
                flat.uniform_float("color", col)
                b.draw(flat)
        line.bind()
        line.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        for key, rgb, alpha, width in rims:
            b = _hl_batch("line", key)
            if not b:
                continue
            line.uniform_float("lineWidth", (width + 3.0) * ui)
            line.uniform_float("color", (0.0, 0.0, 0.0, 0.55 * alpha))
            b.draw(line)
            line.uniform_float("lineWidth", width * ui)
            line.uniform_float("color", (rgb[0], rgb[1], rgb[2], alpha))
            b.draw(line)
    finally:
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('NONE')
        gpu.matrix.pop()


def _hl_text(x, y, text, fg, bg, size=13.0):
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    ui = bpy.context.preferences.system.ui_scale
    pad = 5.0 * ui
    blf.size(0, size * ui)
    w, h = blf.dimensions(0, text)
    h = max(h, blf.dimensions(0, "Xg")[1])
    sh = gpu.shader.from_builtin('UNIFORM_COLOR')
    box = (x - pad, y - pad, x + w + pad, y + h + pad)
    gpu.state.blend_set('ALPHA')
    sh.bind()
    sh.uniform_float("color", bg)
    batch_for_shader(sh, 'TRIS', {"pos": [
        (box[0], box[1]), (box[2], box[1]), (box[2], box[3]),
        (box[0], box[1]), (box[2], box[3]), (box[0], box[3])]}).draw(sh)
    blf.position(0, x, y, 0)
    blf.color(0, fg[0], fg[1], fg[2], 1.0)
    blf.draw(0, text)
    gpu.state.blend_set('NONE')
    return w, h


def _hl_draw_px():
    idx = HL.get("index")
    ob = bpy.data.objects.get(HL.get("ob") or "")
    region, rv3d = bpy.context.region, bpy.context.region_data
    if idx is None or ob is None or region is None or rv3d is None:
        return
    try:
        import blf
        ui = bpy.context.preferences.system.ui_scale
        M = ob.matrix_world
        for i, (part, loc) in enumerate(HL["marks"]):
            xy = view3d_utils.location_3d_to_region_2d(region, rv3d, M @ Vector(loc))
            if xy is None:
                continue
            text = str(i + 1)
            blf.size(0, 14.0 * ui)
            w, h = blf.dimensions(0, text)
            _hl_text(xy[0] - w * 0.5, xy[1] - h * 0.5, text,
                     (0.05, 0.05, 0.05), HL_PICK + (0.95,), size=14.0)
        fade = _hl_fade()
        tip = HL["flash"]["tip"] if fade is not None and HL["flash"]["tip"] else HL["tip"]
        if tip and HL["mouse"] and HL["region"] == region.as_pointer():
            x, y = HL["mouse"]
            blf.size(0, 13.0 * ui)
            w, h = blf.dimensions(0, tip)
            x = min(max(x + 18.0 * ui, 8.0), max(8.0, region.width - w - 12.0 * ui))
            y = y - 30.0 * ui
            if y < 10.0:
                y = HL["mouse"][1] + 22.0 * ui
            _hl_text(x, y, tip, (1.0, 1.0, 1.0), (0.05, 0.05, 0.05, 0.85))
    except Exception as e:
        print("VibeCut: part highlight stopped:", e)
        HL["index"] = None


def hl_remove_handlers():
    for h in bpy.app.driver_namespace.pop(_HL_HANDLES, ()):
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
        except Exception:
            pass


def hl_ensure_handlers():
    ns = bpy.app.driver_namespace
    if ns.get(_HL_HANDLES) or bpy.app.background:
        return
    ns[_HL_HANDLES] = [
        bpy.types.SpaceView3D.draw_handler_add(_hl_draw_view, (), 'WINDOW', 'POST_VIEW'),
        bpy.types.SpaceView3D.draw_handler_add(_hl_draw_px, (), 'WINDOW', 'POST_PIXEL'),
    ]


def _by_size(part, weights=None):
    cnt = np.bincount(part, weights=weights)
    order = np.argsort(-cnt, kind="stable")
    order = order[cnt[order] > 0]
    remap = np.zeros(len(cnt), dtype=np.int64)
    remap[order] = np.arange(len(order))
    return remap[part]


def apply_count(ob, k):
    me = ob.data
    tree = load_tree(me)
    cell = get_face_attr(me, ATTR_CELL)
    if tree is None or cell is None:
        return 0
    lab = partscan.labels_at(tree["n"], tree["ma"], tree["mb"], k)
    part = _by_size(lab[np.clip(cell, 0, tree["n"] - 1)])
    set_face_attr(me, ATTR_PART, part)
    paint(ob)
    return int(part.max()) + 1


def split_part(ob, label):
    me = ob.data
    tree = load_tree(me)
    cell = get_face_attr(me, ATTR_CELL)
    part = get_face_attr(me, ATTR_PART)
    if tree is None or cell is None or part is None:
        return False
    ma, mb = tree["ma"], tree["mb"]
    s = tree["n"]
    cnt = np.zeros(s + len(ma), dtype=np.int64)
    inside = part == label
    cnt[:s] = np.bincount(cell[inside], minlength=s)[:s]
    for i in range(len(ma)):
        cnt[s + i] = cnt[ma[i]] + cnt[mb[i]]
    both = np.nonzero((cnt[ma] > 0) & (cnt[mb] > 0))[0]
    if not len(both):
        return False
    top = int(both[-1])
    mark = np.zeros(s + len(ma), dtype=np.int8)
    mark[ma[top]] = 1
    mark[mb[top]] = 2
    for i in range(top - 1, -1, -1):
        mk = mark[s + i]
        if mk:
            mark[ma[i]] = mk
            mark[mb[i]] = mk
    side = mark[:s][cell]
    move = inside & (side == 2)
    if not move.any() or move.sum() == inside.sum():
        return False
    part = part.copy()
    part[move] = int(part.max()) + 1
    set_face_attr(me, ATTR_PART, part)
    return True


def merge_parts(ob, labels):
    me = ob.data
    part = get_face_attr(me, ATTR_PART)
    labels = sorted(set(int(x) for x in labels))
    if part is None or len(labels) < 2:
        return False
    part = part.copy()
    part[np.isin(part, labels[1:])] = labels[0]
    _, part = np.unique(part, return_inverse=True)
    set_face_attr(me, ATTR_PART, part.astype(np.int32))
    return True


_surface = {}


def _surface_of(ob):
    me = ob.data
    key = (me.name, len(me.polygons), len(me.vertices),
           tuple(round(x, 4) for x in ob.dimensions))
    if key not in _surface:
        _surface.clear()
        co, tri, tp = tri_arrays(ob)
        _surface[key] = (parttidy.Surface(co, tri), tp)
    return _surface[key]


def tidy_parts(ob, scene):
    least = scene.vibecut_as_least / mm_per_unit(scene)
    me = ob.data
    part, cell = get_face_attr(me, ATTR_PART), get_face_attr(me, ATTR_CELL)
    if least <= 0 or part is None or part.max() < 1:
        return 0
    surf, tp = _surface_of(ob)
    new, joined, _ = parttidy.join_small(surf, part[tp], least, None if cell is None else cell[tp],
                                         1.0 / mm_per_unit(scene))
    if joined:
        out = part.copy()
        out[tp] = new
        set_face_attr(me, ATTR_PART, _by_size(np.unique(out, return_inverse=True)[1]).astype(np.int32))
        paint(ob)
    return joined


def small_parts(ob, scene):
    least = scene.vibecut_as_least / mm_per_unit(scene)
    part, cell = get_face_attr(ob.data, ATTR_PART), get_face_attr(ob.data, ATTR_CELL)
    if least <= 0 or part is None:
        return 0
    surf, tp = _surface_of(ob)
    P = parttidy.Patches(surf, part[tp], None if cell is None else cell[tp])
    return sum(parttidy.too_small(*P.measure(i), least, 1.0 / mm_per_unit(scene)) and bool(P.near[i])
               for i in range(P.n))


def show_parts(ob, scene, k):
    n = apply_count(ob, k)
    joined = tidy_parts(ob, scene) if n else 0
    return (n_parts(ob) if joined else n), joined


def parts_text(scene, n, joined):
    text = "%d parts." % n
    if joined:
        text += (" %d tiny spot%s under %g mm went to the part next to %s, so you get no crumbs."
                 % (joined, "" if joined == 1 else "s", scene.vibecut_as_least, "it" if joined == 1 else "them"))
    return text


def n_parts(ob):
    part = get_face_attr(ob.data, ATTR_PART)
    if part is None or not len(part):
        return 0
    return int(len(np.unique(part)))


def adopt_scan(ob, res, tp):
    me = ob.data
    cell = np.zeros(len(me.polygons), dtype=np.int32)
    cell[tp] = res["cell"]
    set_face_attr(me, ATTR_CELL, cell)
    store_tree(me, res)
    return int(res["suggest"])


def scan_blocking(ob, on_progress=None):
    co, tri, tp = tri_arrays(ob)
    res = partscan.scan(co, tri, on_progress)
    return adopt_scan(ob, res, tp)


class ScanJob:

    def __init__(self, co, tri):
        self.progress = 0.0
        self.text = "Starting"
        self.result = None
        self.error = None
        self.stop = False
        self._t = threading.Thread(target=self._run, args=(co, tri), daemon=True)
        self._t.start()

    def _say(self, f, text):
        self.progress, self.text = float(f), text
        return not self.stop

    def _run(self, co, tri):
        try:
            self.result = partscan.scan(co, tri, self._say)
        except partscan.Cancelled:
            self.error = "Stopped."
        except MemoryError:
            self.error = "Not enough memory for a model this big."
        except Exception as e:
            self.error = "The scan failed: %s" % e

    def done(self):
        return not self._t.is_alive()


def _mesh_from_arrays(name, verts, tris):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.loops.add(len(tris) * 3)
    me.polygons.add(len(tris))
    me.vertices.foreach_set("co", np.ascontiguousarray(verts, dtype=np.float32).ravel())
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(tris, dtype=np.int32).ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, len(tris) * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(tris), 3, dtype=np.int32))
    me.update(calc_edges=True)
    return me


def _shade_like(me, ob):
    a = ob.data.attributes.get("sharp_face")
    if a is None or len(a.data) == 0:
        return
    flat = np.empty(len(a.data), dtype=bool)
    a.data.foreach_get("value", flat)
    if flat.mean() > 0.5:
        n = me.attributes.new("sharp_face", 'BOOLEAN', 'FACE')
        n.data.foreach_set("value", np.ones(len(me.polygons), dtype=bool))


def _piece_material(name, rgba):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.diffuse_color = rgba
    try:
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = rgba
    except Exception:
        pass
    return mat


def pieces_collection(model_name, create=False):
    name = COLL_PREFIX + model_name
    coll = bpy.data.collections.get(name)
    if coll is None and create:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
    return coll


def fins_of(ob):
    return [c for c in ob.children if c.get(PROP_FINS) is not None]


def drop_fins(objects):
    for f in [f for o in objects for f in fins_of(o)]:
        me = f.data
        bpy.data.objects.remove(f)
        if me.users == 0:
            bpy.data.meshes.remove(me)
    coll = bpy.data.collections.get("VibeCut Fins")
    if coll is not None and not coll.objects:
        bpy.data.collections.remove(coll)


def remove_pieces(model_name):
    coll = pieces_collection(model_name)
    if coll is None:
        return 0
    n = 0
    drop_fins(coll.objects)
    for o in list(coll.objects):
        me = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
        n += 1
    bpy.data.collections.remove(coll)
    return n


def source_of(ob):
    if ob is None:
        return None
    if ob.get(PROP_FINS) is not None and ob.parent is not None:
        ob = ob.parent
    src = ob.get(PROP_SRC)
    if src:
        return bpy.data.objects.get(src)
    return ob if ob.type == 'MESH' else None


def cut_options(scene):
    u = 1.0 / mm_per_unit(scene)
    kind = scene.vibecut_as_connector
    if cut_method(scene) != 'SOLID' and kind not in SKIN_KINDS:
        kind = 'PEG'
    segs = {'ROUND': 32, 'SQUARE': 4, 'HEX': 6}[scene.vibecut_as_peg_shape]
    peg_len = scene.vibecut_as_peg_len
    if kind == 'STUD' and cut_method(scene) != 'SOLID':
        kind, peg_len = 'PEG', min(peg_len, 0.5)
    return dict(
        flat=bool(scene.vibecut_as_flat),
        max_dev=0.3,
        plate=1.2 * u,
        connector=kind,
        peg_fill=scene.vibecut_as_peg_fill,
        peg_min_r=0.75 * u,
        peg_max_r=0.5 * scene.vibecut_as_peg_max * u,
        peg_len=peg_len,
        clearance=scene.vibecut_as_clearance * u,
        wall=1.2 * u,
        segs=segs,
        magnet_r=0.5 * scene.vibecut_as_magnet_d * u,
        magnet_h=scene.vibecut_as_magnet_h * u,
        ball_snap=scene.vibecut_as_ball_snap,
        peg_on="big" if scene.vibecut_as_peg_side == 'BIG' else "small",
        ball_min_r=1.25 * u,
        fit_gap=scene.vibecut_as_fit_gap * u,
        least=scene.vibecut_as_least * u,
        relief=scene.vibecut_as_relief * u,
        mm=u,
        feet=bool(scene.vibecut_as_feet),
        hinge_axis=scene.vibecut_as_hinge_axis,
        hinge_bend=scene.vibecut_as_hinge_bend,
        hinge_way=scene.vibecut_as_hinge_way,
    )


SKIN_KINDS = ('PEG', 'STUD', 'DOWEL', 'BALL', 'MAGNET', 'NONE')


def cut_method(scene):
    if scene.vibecut_as_method == 'SOLID' and partseam.available():
        return 'SOLID'
    return 'SKIN'


LAST = {}


def cut_inputs(context, ob):
    scene = context.scene
    part = get_face_attr(ob.data, ATTR_PART)
    if part is None:
        return None, "No parts yet: click Find Parts first."
    co, tri, tp = tri_arrays(ob)
    L = part[tp]
    if len(np.unique(L)) < 2:
        return None, "The model is one part: nothing to cut."
    return dict(co=co, tri=tri, L=L, method=cut_method(scene), opts=cut_options(scene),
                pal=part_colors(ob.data, part)), ""


def cut_run(job, on_progress=None):
    cut = partseam.split_seams if job["method"] == 'SOLID' else partsplit.split_mesh
    res = cut(job["co"], job["tri"], job["L"], job["opts"], on_progress)
    res["method"], res["tri_label"], res["model"] = job["method"], job["L"], (job["co"], job["tri"])
    return res


def cut_finish(context, ob, job, res):
    LAST["res"] = res
    if not res["parts"]:
        return [], " ".join(res.get("warnings") or []) or (
            "The cut made no pieces. Is the model closed? Try Prep New Model first (Clean tab).")
    made, loose = build_pieces(ob, res, job["pal"])
    LAST["model"], LAST["pal"] = ob.name, job["pal"]
    ob.hide_set(True)
    ob.hide_render = True
    return made, cut_text(context.scene, res, loose)


def cut_model(context, ob, on_progress=None):
    job, why = cut_inputs(context, ob)
    if job is None:
        return [], why
    return cut_finish(context, ob, job, cut_run(job, on_progress))


class CutJob:

    def __init__(self, job):
        self.job, self.progress, self.text = job, 0.0, "Starting"
        self.result = self.error = self.ident = None
        self.stop = False
        self._todo = queue.Queue()
        self._t = threading.Thread(target=self._run, daemon=True)
        partseam.RELAY = self
        self._t.start()

    def ask(self, fn):
        box, ready = {}, threading.Event()
        self._todo.put((fn, box, ready))
        ready.wait()
        if "error" in box:
            raise box["error"]
        return box["value"]

    def serve(self, seconds=0.1):
        t0 = time.time()
        while time.time() - t0 < seconds:
            try:
                fn, box, ready = self._todo.get(timeout=0.01)
            except queue.Empty:
                return
            try:
                box["value"] = fn()
            except Exception as e:
                box["error"] = e
            ready.set()

    def _say(self, f, text):
        self.progress, self.text = float(f), text
        if self.stop:
            raise partseam.Stopped()

    def _run(self):
        self.ident = threading.get_ident()
        try:
            self.result = cut_run(self.job, self._say)
        except partseam.Stopped:
            self.error = "Stopped. Nothing was cut."
        except MemoryError:
            self.error = "Not enough memory for a model this big."
        except Exception as e:
            self.error = "Cutting failed: %s" % e

    def done(self):
        return not self._t.is_alive()

    def finish(self):
        while not self.done():
            self.serve()
        partseam.RELAY = None


def piece_labels(res, p):
    if "tri_label" not in res:
        return [p["label"]], np.where(p["orig"] >= 0, p["label"], -1)
    lab = np.where(p["orig"] >= 0, res["tri_label"][np.maximum(p["orig"], 0)], -1)
    m = lab >= 0
    if not m.any():
        return [p["label"]], lab
    v, t = p["verts"], p["tris"]
    area = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    cnt = np.bincount(lab[m], weights=area[m])
    if "label_area" not in res:
        co, tri = res["model"]
        a3 = np.linalg.norm(np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]]), axis=1)
        res["label_area"] = np.bincount(res["tri_label"], weights=a3)
    big = [int(k) for k in np.argsort(-cnt, kind="stable")
           if cnt[k] > 0.02 * cnt.sum() and cnt[k] > 0.3 * res["label_area"][k]] or [int(np.argmax(cnt))]
    return big, lab


def model_size(ob, scene):
    c = np.array([ob.matrix_world @ Vector(q) for q in ob.bound_box])
    return (c.max(0) - c.min(0)) * mm_per_unit(scene)


def size_problem(size):
    big = float(max(size))
    if big > 400.0:
        return "%.0f cm is far bigger than a printer. Set the size first." % (big / 10.0)
    if big < 20.0:
        return "Only %.1f mm. AI models often come in at the wrong size: set it first." % big
    return ""


def set_size(ob, scene, mm):
    bpy.context.view_layer.update()
    f = mm / max(float(max(model_size(ob, scene))), 1e-9)
    if ob.data.users > 1:
        ob.data = ob.data.copy()

    def foot():
        c = np.array([ob.matrix_world @ Vector(q) for q in ob.bound_box])
        return Vector([*((c.max(0) + c.min(0)) * 0.5)[:2], c.min(0)[2]])
    was = foot()
    ob.data.transform(Matrix.Scale(f, 4))
    ob.data.update()
    bpy.context.view_layer.update()
    ob.matrix_world.translation = ob.matrix_world.translation + was - foot()
    bpy.context.view_layer.update()
    return f


PEEK = "VibeCut Peek"
_peek = {}


def drop_peek(scene):
    o = bpy.data.objects.get(PEEK)
    _peek.clear()
    if o is not None:
        src = bpy.data.objects.get(o.get(PROP_SRC, ""))
        me = o.data
        bpy.data.objects.remove(o)
        bpy.data.meshes.remove(me)
        if src is not None:
            src.hide_set(False)
    if scene.vibecut_as_peek > 0:
        _Guard.on = True
        try:
            scene.vibecut_as_peek = 0.0
        finally:
            _Guard.on = False


def set_peek(scene, ob, f):
    if f <= 0:
        drop_peek(scene)
        return
    o = bpy.data.objects.get(PEEK)
    if o is None or _peek.get("ob") != ob.name:
        if o is not None:
            me = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(me)
        part = get_face_attr(ob.data, ATTR_PART)
        co, tri, tp = tri_arrays(ob)
        L = part[tp].astype(np.int64)
        key, inv = np.unique((L[:, None] * len(co) + tri).ravel(), return_inverse=True)
        lab, base = key // len(co), co[key % len(co)].astype(np.float64)
        n = int(lab.max()) + 1
        lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
        np.minimum.at(lo, lab, base)
        np.maximum.at(hi, lab, base)
        mid = (base.min(0) + base.max(0)) * 0.5
        way = np.where(np.isfinite(lo), (lo + hi) * 0.5 - mid, 0.0)
        me = _mesh_from_arrays(PEEK, base, inv.reshape(-1, 3))
        _shade_like(me, ob)
        a = me.color_attributes.new(COL_ATTR, 'BYTE_COLOR', 'POINT')
        a.data.foreach_set("color_srgb", part_colors(ob.data, part)[lab].astype(np.float32).ravel())
        me.color_attributes.active_color = a
        o = bpy.data.objects.new(PEEK, me)
        o[PROP_SRC] = ob.name
        o.hide_render = True
        o.hide_select = True
        scene.collection.objects.link(o)
        ob.hide_set(True)
        _peek.update(ob=ob.name, base=base, way=way[lab])
    o.data.vertices.foreach_set("co", (_peek["base"] + _peek["way"] * f).astype(np.float32).ravel())
    o.data.update()


def _add_piece(coll, model, name, verts, tris, mat, rgba, mid, caps):
    c = (verts.min(0) + verts.max(0)) * 0.5
    me = _mesh_from_arrays(name, verts - c, tris)
    if bpy.data.objects.get(model) is not None:
        _shade_like(me, bpy.data.objects[model])
    o = bpy.data.objects.new(name, me)
    o.location = c
    coll.objects.link(o)
    me.materials.append(_piece_material(mat, rgba))
    o.color = rgba
    o[PROP_SRC] = model
    o[PROP_HOME] = [float(x) for x in c]
    o[PROP_DIR] = [float(x) for x in (c - mid)]
    o[PROP_CAPS] = json.dumps(caps)
    return o


def build_pieces(ob, res, pal):
    method = res["method"]
    remove_pieces(ob.name)
    coll = pieces_collection(ob.name, create=True)
    allv = np.concatenate([p["verts"] for p in res["parts"]])
    mid = (allv.min(0) + allv.max(0)) * 0.5
    spare = palette(max(p["label"] for p in res["parts"]) + 1)
    made, loose = [], []
    order = sorted(range(len(res["parts"])), key=lambda i: -abs(res["parts"][i]["volume"]))
    if res.get("order") is None or len(res["order"]) != len(order):
        res["order"] = order
    for i, k in enumerate(res["order"]):
        p = res["parts"][k]
        lab = p["label"]
        rgba = tuple(float(x) for x in (pal[lab] if lab < len(pal) else spare[lab]))
        o = _add_piece(coll, ob.name, "%s_%02d" % (ob.name, i + 1), p["verts"], p["tris"],
                       "VC_%s_%02d" % (ob.name, i + 1), rgba, mid,
                       [dict(n=[float(x) for x in cp["normal"]], a=float(cp["area"]),
                             flat=bool(cp["flat"]), peg=bool(cp["peg"])) for cp in p["caps"]])
        o["vc_open_edges"] = int(p["open_edges"])
        o["vc_part_no"] = int(k)
        if method == 'SOLID':
            have, tl = piece_labels(res, p)
            o["vc_colours"] = len(have)
            if len(have) > 1:
                slot = np.zeros(len(tl), dtype=np.int32)
                for c in have:
                    if c == lab:
                        continue
                    col = tuple(float(x) for x in (pal[c] if c < len(pal) else spare[c % len(spare)]))
                    o.data.materials.append(_piece_material("VC_%s_part%02d" % (ob.name, c + 1), col))
                    slot[tl == c] = len(o.data.materials) - 1
                o.data.polygons.foreach_set("material_index", slot)
                o.data.update()
        bits = 1 if method == 'SOLID' else int(partsplit.components(
            len(p["tris"]), partsplit.adjacency(p["tris"], len(p["verts"]))[0]).max()) + 1
        if bits > 1:
            loose.append((i + 1, bits))
        made.append(o)
    pins = []
    for pin in res["pins"]:
        v, t = partsplit.make_pin(pin)
        pins.append((v, t, np.asarray(pin["axis"], dtype=float)))
    pins += [(q["verts"], q["tris"], q["axis"]) for q in res.get("loose", ())]
    for j, (v, t, axis) in enumerate(pins):
        o = _add_piece(coll, ob.name, "%s_pin%02d" % (ob.name, j + 1), v, t, "VC_pin",
                       (0.85, 0.85, 0.85, 1.0), mid,
                       [dict(n=[float(x) for x in -axis], a=1.0, flat=True, peg=False)])
        o["vc_pin"] = True
        made.append(o)
    return made, loose


def _count(n, kind):
    return "%d %s" % (n, partjoint.NAMES[kind][0 if n == 1 else 1])


def joint_text(scene, res):
    seams, o = res["seams"], res.get("joint_opts")
    if o is None:
        return "", []
    unit = 1.0 / o["mm"]
    n = {}
    for s in seams:
        n[s["connector"]] = n.get(s["connector"], 0) + 1
    feet = sum(1 for s in seams if "foot" in s)
    head = [_count(n[k], k) for k in partjoint.KINDS if n.get(k)]
    if feet:
        head.insert(0, "%d flat base%s" % (feet, "" if feet == 1 else "s"))
    lines = []
    if feet:
        lines.append("Flat Base: the seam you see stays in the crease. Behind it the smaller piece "
                     "has a flat block that sits in a pocket in the bigger one, so it stands flat on "
                     "the print bed. A deep one also does the job of a peg.")
    if n.get("DOWEL") or n.get("HINGE"):
        lines.append("Print the loose pins too (%d)." % len(res.get("loose", ())))
    if n.get("MAGNET"):
        lines.append("You need %d magnets (%g x %g mm)." % (
            2 * n["MAGNET"], scene.vibecut_as_magnet_d, scene.vibecut_as_magnet_h))
    if n.get("BALL"):
        lines.append("Push each ball into its socket: it snaps in. Too tight after printing: "
                     "raise Gap or lower Snap.")
    if n.get("HINGE"):
        lines.append("Hinge: put the two halves together, then push the pin in from the side.")
    stuck = sum(1 for s in seams if s.get("stuck"))
    if stuck:
        lines.append("%d of them sit on a wavy seam: they hold the pieces together, but the piece "
                     "cannot turn there. To turn, a joint needs a flat or evenly round cut." % stuck)
    asked = o["connector"]
    swap = {}
    for s in seams:
        if s.get("instead"):
            k = (s["asked"], s["connector"], s["instead"])
            swap[k] = swap.get(k, 0) + 1
    for (want, got, why), m in sorted(swap.items(), key=lambda kv: -kv[1]):
        lines.append("%d cut%s got a %s, not a %s: %s." % (
            m, "" if m == 1 else "s", "flat base only" if got == "FOOT" else partjoint.NAMES[got][0],
            partjoint.NAMES[want][0], why))
    why = {}
    for s in seams:
        if s["connector"] == "NONE" and s.get("skipped") and s.get("asked", "NONE") != "NONE":
            why[s["skipped"]] = why.get(s["skipped"], 0) + 1
    if why:
        lines.append("Cuts without a joint: " + ", ".join(
            "%d %s" % (m, k) for k, m in sorted(why.items(), key=lambda kv: -kv[1])) + ".")
    if asked != "NONE" and ("too small" in why or any(k[2] == "too small" for k in swap)):
        lines.append("(A %s needs a cut face about %.0f mm wide. Glue those parts, combine them with "
                     "a neighbour, or print the model bigger.)"
                     % (partjoint.NAMES[asked][0], math.ceil(partjoint.smallest_face(asked, o) * unit)))
    if "not needed" in why:
        lines.append("(Not needed: those two pieces are already joined through other pieces; "
                     "one more joint there would stop them going together.)")
    return ", ".join(head), lines


def short_text(scene, res):
    unit = mm_per_unit(scene)
    P = res["parts"]
    size = [sorted((np.ptp(p["verts"], axis=0) * unit).tolist(), reverse=True) for p in P]
    leak = sum(1 for p in P if p["open_edges"])
    lines = ["%d pieces, %s." % (len(P), "all closed (watertight)" if not leak else
                                 "%d of them not closed: run Prep New Model and cut again" % leak)]
    big, small = max(size), min(size)
    lines.append("Biggest %.0f x %.0f x %.0f mm, smallest %.0f x %.0f x %.0f mm." % (*big, *small))
    if big[0] > 256.0:
        lines.append("The biggest does not fit a 256 mm bed.")
    if res["method"] == 'SOLID':
        many = sum(1 for p in P if len(piece_labels(res, p)[0]) > 1)
        if many:
            lines.append("%d piece%s more than one colour: those parts are too small, or grow into each "
                         "other, so they stayed together. Paint them, or combine them." % (many, " has" if many == 1 else "s have"))
        held = {i for s in res["seams"] if s["connector"] != "NONE" or "foot" in s
                or "inlay" in (s.get("skipped") or "") for i in (s["a"], s["b"])}
        bare = len(P) - len(held)
        if bare > 0 and scene.vibecut_as_connector != 'NONE':
            lines.append("%d piece%s too small for a peg: glue %s." % (
                bare, " is" if bare == 1 else "s are", "it" if bare == 1 else "them"))
    return "\n".join(lines)


def cut_text(scene, res, loose=()):
    method = res["method"]
    n_peg = sum(1 for s in res["seams"] if s["connector"] != "NONE")
    n_leak = sum(1 for p in res["parts"] if p["open_edges"])
    lines = ["%d pieces, %d connector%s." % (len(res["parts"]), n_peg,
                                             "" if n_peg == 1 else "s")]
    more = []
    if method == 'SOLID':
        head, more = joint_text(scene, res)
        lines[0] = "%d pieces%s." % (len(res["parts"]), ", " + head if head else "")
    if res["pins"]:
        lines[0] += " %d loose pins." % len(res["pins"])
    if method == 'SKIN' and scene.vibecut_as_connector == 'BALL' and n_peg:
        lines[0] = "%d pieces, %d ball joint%s." % (len(res["parts"]), n_peg,
                                                    "" if n_peg == 1 else "s")
        lines.append("Push each ball into its socket: it snaps in and the piece can "
                     "turn. Too tight after printing: raise Gap or lower Snap.")
    if method == 'SKIN' and scene.vibecut_as_connector == 'MAGNET' and n_peg:
        lines[0] += " You need %d magnets (%g x %g mm)." % (
            2 * n_peg, scene.vibecut_as_magnet_d, scene.vibecut_as_magnet_h)
    if res["parts"]:
        unit = mm_per_unit(scene)
        dims = max((sorted(((p["verts"].max(0) - p["verts"].min(0)) * unit).tolist(),
                           reverse=True) for p in res["parts"]), key=lambda d: d[0])
        lines.append("Biggest piece: %.0f x %.0f x %.0f mm." % tuple(dims))
        if dims[0] > 400.0:
            lines.append("That is bigger than a printer's bed. If the model is not yet the size "
                         "you will print, scale it first (Print tab > Size & Shape > Scale "
                         "to Size) and cut again: pegs and gaps are made in mm.")
    if n_leak == 0:
        lines.append("Every piece is closed (watertight).")
    if method == 'SOLID':
        lines.append("Clean Cut: smooth cut lines in the creases, one shared cut face per "
                     "seam, the model's own surface is kept.")
    why = {}
    for s in res["seams"]:
        if s["connector"] == "NONE" and s.get("skipped"):
            why[s["skipped"]] = why.get(s["skipped"], 0) + 1
    if method == 'SOLID':
        lines += more
        why = {}
    if why and cut_options(scene)["connector"] != "NONE":
        lines.append("Cuts without a connector: " + ", ".join(
            "%d %s" % (n, k) for k, n in sorted(why.items(), key=lambda kv: -kv[1])) + ".")
        if "too small" in why or "too thin" in why:
            o = cut_options(scene)
            unit = mm_per_unit(scene)
            need = {"MAGNET": o["magnet_r"],
                    "BALL": max(o["peg_min_r"], o["ball_min_r"])}.get(
                        o["connector"], o["peg_min_r"])
            lines.append("(A %s needs a cut face at least %.1f mm wide. Glue those "
                         "parts, combine them with a neighbour, or print the model bigger.)"
                         % ({"MAGNET": "magnet", "BALL": "ball joint"}.get(
                             o["connector"], "peg"),
                            2 * (need + 2 * o["clearance"] + o["wall"]) * unit))
    if "not needed" in why:
        lines.append("(Not needed: those two pieces are already joined through other pieces; "
                     "one more connector there would stop them going together.)")
    fit = res.get("fit") or {}
    if fit.get("faces"):
        unit = mm_per_unit(scene)
        txt = "For printing:"
        if fit.get("gap"):
            txt += " %.2f mm gap between the cut faces" % (fit["gap"] * unit)
        if fit.get("trimmed"):
            txt += "%s the edges of flat cut faces trimmed by %.2f mm" % (
                "," if fit.get("gap") else "", fit["relief"] * unit)
        lines.append(txt + ".")
    lines += res["warnings"]
    for num, bits in loose[:3]:
        lines.append("Piece %02d is made of %d separate bits. If the model was not "
                     "built that way, go back and Divide / Combine there." % (num, bits))
    return "\n".join(lines)


def change_joints(scene, pairs, kind=None, feet=None, flip=False):
    res = LAST["res"]
    ob = bpy.data.objects.get(LAST["model"])
    was = {}
    for s in res["seams"]:
        q = (s["a"], s["b"])
        if q not in was or s["connector"] != "NONE":
            was[q] = s
    want = res.setdefault("want", {})
    for q in pairs:
        s = was.get(q)
        now = dict(want.get(q) or dict(kind=s["asked"] if s else "NONE", flip=False,
                                       feet=s["feet"] if s else False))
        if kind is not None:
            now["kind"] = kind
        if feet is not None:
            now["feet"] = bool(feet)
        if flip:
            now["flip"] = not now["flip"]
        want[q] = now
    before = {o["vc_part_no"]: o.select_get() for o in pieces_collection(ob.name).objects if "vc_part_no" in o}
    partseam.join_up(res, dict(cut_options(scene), connector=res["joint_opts"]["connector"],
                               feet=res["joint_opts"]["feet"]), want)
    made, _ = build_pieces(ob, res, LAST["pal"])
    set_explode(scene, scene.vibecut_as_explode)
    for o in made:
        o.select_set(before.get(o.get("vc_part_no"), False))
    out = []
    for s in res["seams"]:
        if (s["a"], s["b"]) in pairs and not s.get("skipped", "").startswith("second"):
            nm = "/".join("%02d" % (res["order"].index(k) + 1) for k in (s["a"], s["b"]))
            if s["connector"] == "NONE":
                out.append("%s: no joint%s" % (nm, " (%s)" % s["skipped"] if s["skipped"] else ""))
            else:
                txt = "flat base" if s["connector"] == "FOOT" else partjoint.NAMES[s["connector"]][0]
                if "foot" in s and s["connector"] != "FOOT":
                    txt += " on a flat base"
                if s.get("instead"):
                    txt += " (not a %s: %s)" % (partjoint.NAMES[s["asked"]][0], s["instead"])
                if s.get("stuck"):
                    txt += " (wavy seam: it holds but cannot turn)"
                out.append("%s: %s" % (nm, txt))
    return made, "\n".join(out)


def can_change(ctx):
    o = ctx.active_object
    return bool(ctx.mode == 'OBJECT' and o is not None and "vc_part_no" in o and LAST.get("res")
                and LAST["res"].get("contacts") is not None and o.get(PROP_SRC) == LAST.get("model")
                and bpy.data.objects.get(LAST["model"]) is not None)


STRIP_COLL = "VibeCut Test Strip"


def make_strip(context):
    scene = context.scene
    o = dict(partjoint.DEFAULTS)
    o.update(cut_options(scene))
    kind, u = scene.vibecut_as_connector, o["mm"]
    if kind == 'NONE':
        return [], "Pick a joint first (Join with)."
    if kind == 'MAGNET':
        size = 2 * o["magnet_r"]
    else:
        size = scene.vibecut_as_strip_size * u
    gaps = [g * u for g in (0.10, 0.15, 0.20, 0.25, 0.30)]
    parts = partjoint.test_strip(kind, o, size, gaps)
    if not parts:
        return [], "This joint cannot be made that small: raise Size on Test Strip."
    coll = bpy.data.collections.get(STRIP_COLL)
    if coll is None:
        coll = bpy.data.collections.new(STRIP_COLL)
        scene.collection.children.link(coll)
    for ob in list(coll.objects):
        me = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    x0 = 0.0
    for ob in context.visible_objects:
        if ob.type == 'MESH':
            x0 = max(x0, max((ob.matrix_world @ Vector(c)).x for c in ob.bound_box) + 20 * u)
    made = []
    bench = partseam.Bench()
    try:
        done = [(name, bench.make(solid)) for name, solid in parts]
    finally:
        bench.close()
    lo = min(float(V[:, 0].min()) for _, (V, _) in done)
    for name, (V, T) in done:
        nm = "Test_%s_%s" % (kind.title(), name)
        me = _mesh_from_arrays(nm, V - [lo, 0, 0], T)
        ob = bpy.data.objects.new(nm, me)
        ob.location = (x0, 0.0, 0.0)
        coll.objects.link(ob)
        made.append(ob)
    text = ("Test strip for the %s. Print it once with your normal settings. The numbers are the gap in "
            "hundredths of a mm (15 = 0.15 mm). " % partjoint.NAMES[kind][0])
    text += {"HINGE": "Join each pair with its pin and keep the one that turns freely without wobble.",
             "MAGNET": "Try your magnet in each hole and keep the one it just pushes into.",
             }.get(kind, "Try the loose part in each hole and keep the one that feels right.")
    return made, text + " Then type that number into Gap above. Export it with Print tab > Export Each Piece as STL."


def set_explode(scene, factor):
    for coll in bpy.data.collections:
        if not coll.name.startswith(COLL_PREFIX):
            continue
        for o in coll.objects:
            home = o.get(PROP_HOME)
            d = o.get(PROP_DIR)
            if home is None or d is None or o.get(PROP_LAYOUT) is not None:
                continue
            o.location = Vector(home) + Vector(d) * factor


def _rotation_to_down(n):
    n = np.asarray(n, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    t = np.array([0.0, 0.0, -1.0])
    v = np.cross(n, t)
    s = float(np.linalg.norm(v))
    c = float(n @ t)
    if s < 1e-6:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def write_stl(path, verts, tris):
    v = verts[tris].astype(np.float32)
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    ln = np.linalg.norm(n, axis=1)
    n /= np.maximum(ln, 1e-20)[:, None]
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = n
    rec["v"] = v
    with open(path, "wb") as f:
        f.write(b"VibeCut Auto Split".ljust(80, b" "))
        f.write(np.uint32(len(tris)).tobytes())
        f.write(rec.tobytes())


def _own_arrays(o):
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    return co.reshape(n, 3).astype(np.float64), tri.reshape(-1, 3)


def piece_arrays(o, scene, lay_flat):
    co, tri = _own_arrays(o)
    for f in fins_of(o):
        c2, t2 = _own_arrays(f)
        tri = np.concatenate([tri, t2 + len(co)])
        co = np.concatenate([co, c2])
        lay_flat = False
    mw = np.array(o.matrix_world, dtype=np.float64)
    R = mw[:3, :3]
    home = np.array(o.get(PROP_HOME, list(o.location)), dtype=np.float64)
    co = co @ R.T + home
    turned = False
    if o.get(PROP_LAYOUT) is not None:
        lay_flat = False
        if np.linalg.det(R) < 0:
            tri = tri[:, ::-1]
    if lay_flat:
        try:
            caps = json.loads(o.get(PROP_CAPS, "[]"))
        except Exception:
            caps = []
        good = [c for c in caps if c.get("flat") and not c.get("peg")]
        if good:
            best = max(good, key=lambda c: c["a"])
            Rd = _rotation_to_down(best["n"])
            co = co @ Rd.T
            turned = True
    co *= mm_per_unit(scene)
    co[:, 2] -= co[:, 2].min()
    co[:, 0] -= (co[:, 0].min() + co[:, 0].max()) * 0.5
    co[:, 1] -= (co[:, 1].min() + co[:, 1].max()) * 0.5
    return co, tri, turned


def export_pieces(scene, model_name, folder, lay_flat=True):
    coll = pieces_collection(model_name)
    if coll is None:
        return []
    os.makedirs(folder, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in model_name).strip()
    out = []
    objs = sorted(coll.objects, key=lambda o: o.name)
    n_parts_ = sum(1 for o in objs if not o.get("vc_pin"))
    for o in objs:
        co, tri, turned = piece_arrays(o, scene, lay_flat)
        if o.get("vc_pin"):
            fname = "%s_pin_%s.stl" % (safe, o.name.rsplit("pin", 1)[-1])
        else:
            fname = "%s_part_%s_of_%02d.stl" % (safe, o.name.rsplit("_", 1)[-1], n_parts_)
        path = os.path.join(folder, fname)
        write_stl(path, co, tri)
        size = co.max(0) - co.min(0)
        out.append(dict(file=path, size=[float(x) for x in size], turned=turned,
                        tris=int(len(tri))))
    return out


def _target(ctx):
    ob = source_of(ctx.active_object)
    if ob is None:
        peek = bpy.data.objects.get(PEEK)
        ob = source_of(peek) if peek is not None else None
    return ob


def _status(scene, text, details=""):
    scene.vibecut_as_status = text
    scene.vibecut_as_details = details


def _redraw_all(ctx):
    for win in ctx.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()


class _Guard:
    on = False


def _set_count(scene, k):
    _Guard.on = True
    try:
        scene.vibecut_as_count = int(max(2, min(500, k)))
    finally:
        _Guard.on = False


class VIBECUT_OT_as_scan(bpy.types.Operator):
    """Read the model's shape and find the parts it comes apart into. A few
    seconds for most models, up to a minute for several million faces. Esc
    stops it"""
    bl_idname = "vibecut.as_scan"
    bl_label = "Find Parts"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, ctx):
        ob = _target(ctx)
        return ob is not None and ob.type == 'MESH'

    def invoke(self, ctx, event):
        return self.execute(ctx)

    def execute(self, ctx):
        wm = ctx.window_manager
        if wm.vibecut_as_busy:
            self.report({'WARNING'}, "Still busy: wait for it to finish (Esc stops it).")
            return {'CANCELLED'}
        ob = _target(ctx)
        if ctx.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        if len(ob.data.polygons) == 0:
            self.report({'ERROR'}, "The model has no faces.")
            return {'CANCELLED'}
        co, tri, tp = tri_arrays(ob)
        if len(tri) > MAX_FACES:
            self.report({'ERROR'}, "Too many faces (%s). Reduce the model below %s first "
                        "(Clean tab > Reduce Faces)." % (format(len(tri), ","), format(MAX_FACES, ",")))
            return {'CANCELLED'}
        self._ob_name = ob.name
        self._n_poly = len(ob.data.polygons)
        self._tp = tp
        self._t0 = time.time()
        _status(ctx.scene, "")
        drop_peek(ctx.scene)
        if bpy.app.background:
            res = partscan.scan(co, tri)
            self._finish(ctx, res)
            return {'FINISHED'}
        self._job = ScanJob(co, tri)
        wm.vibecut_as_busy = True
        wm.vibecut_as_progress = 0.0
        wm.vibecut_as_msg = "Starting"
        self._timer = wm.event_timer_add(0.15, window=ctx.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, ctx, event):
        wm = ctx.window_manager
        job = self._job
        if event.type == 'ESC' and event.value == 'PRESS':
            job.stop = True
            return {'RUNNING_MODAL'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        wm.vibecut_as_progress = max(0.0, min(1.0, job.progress))
        wm.vibecut_as_msg = "Stopping" if job.stop else job.text
        _redraw_all(ctx)
        if not job.done():
            return {'PASS_THROUGH'}
        self._stop_timer(ctx)
        wm.vibecut_as_busy = False
        if job.error or job.result is None:
            text = job.error or "The scan failed."
            _status(ctx.scene, text)
            self.report({'WARNING'} if text == "Stopped." else {'ERROR'}, text)
            _redraw_all(ctx)
            return {'CANCELLED'}
        try:
            self._finish(ctx, job.result)
        except Exception as e:
            _status(ctx.scene, "Finished, but could not use the result: %s" % e)
            self.report({'ERROR'}, "Finished, but could not use the result: %s" % e)
            _redraw_all(ctx)
            return {'CANCELLED'}
        bpy.ops.ed.undo_push(message="Find Parts")
        _redraw_all(ctx)
        return {'FINISHED'}

    def cancel(self, ctx):
        job = getattr(self, "_job", None)
        if job is not None:
            job.stop = True
        self._stop_timer(ctx)
        ctx.window_manager.vibecut_as_busy = False

    def _stop_timer(self, ctx):
        t = getattr(self, "_timer", None)
        if t is not None:
            try:
                ctx.window_manager.event_timer_remove(t)
            except Exception:
                pass
            self._timer = None

    def _finish(self, ctx, res):
        ob = bpy.data.objects.get(self._ob_name)
        if ob is None:
            raise RuntimeError("the model is gone")
        if len(ob.data.polygons) != self._n_poly:
            raise RuntimeError("the model changed while it was being scanned")
        scene = ctx.scene
        suggest = adopt_scan(ob, res, self._tp)
        _set_count(scene, suggest)
        n, joined = show_parts(ob, scene, scene.vibecut_as_count)
        show_colors(ctx, 'VERTEX')
        leaves = len(res["area"])
        text = ("Found %s\nEach colour becomes one piece. %s"
                % (parts_text(scene, n, joined), "That is a lot to print and put together: move the Detail "
                   "slider to the left for fewer." if n > 40 else "Move the Detail slider for more or fewer."))
        if leaves <= 1:
            text = "This model is one smooth shape: no parts found."
        elif res.get("shells", 1) > 40:
            text += ("\nThe model is made of %d separate bodies, most of them tiny: run "
                     "Prep New Model first (it removes floating bits), then find the "
                     "parts again." % res["shells"])
        elif res.get("shells", 1) > 1:
            text += "\nThe model is made of %d separate bodies." % res["shells"]
        if leaves > 1 and res.get("hidden", 0.0) >= 0.01:
            text += ("\n%.0f %% of the surface is hidden inside the model: it gets no "
                     "part of its own." % (100.0 * res["hidden"]))
        _status(scene, text)
        self.report({'INFO'}, "Found the parts: showing %d." % n)


def _on_count(self, ctx):
    if _Guard.on:
        return
    ob = _target(ctx)
    if ob is None or ob.type != 'MESH' or not has_tree(ob.data):
        return
    if ob.mode != 'OBJECT':
        return
    drop_peek(self)
    n, joined = show_parts(ob, self, self.vibecut_as_count)
    if n:
        _status(self, parts_text(self, n, joined))


def _on_peek(self, ctx):
    ob = _target(ctx)
    if _Guard.on or ob is None or ob.mode != 'OBJECT' or get_face_attr(ob.data, ATTR_PART) is None:
        return
    set_peek(self, ob, self.vibecut_as_peek)


def _on_explode(self, ctx):
    set_explode(self, self.vibecut_as_explode)


class VIBECUT_OT_as_natural(bpy.types.Operator):
    """Set the part count to where the model comes apart most clearly"""
    bl_idname = "vibecut.as_natural"
    bl_label = "Best Guess"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, ctx):
        ob = _target(ctx)
        return ob is not None and ob.type == 'MESH' and has_tree(ob.data)

    def execute(self, ctx):
        ob = _target(ctx)
        tree = load_tree(ob.data)
        if tree is None:
            self.report({'ERROR'}, "Click Find Parts first.")
            return {'CANCELLED'}
        _set_count(ctx.scene, tree["suggest"])
        drop_peek(ctx.scene)
        n, joined = show_parts(ob, ctx.scene, ctx.scene.vibecut_as_count)
        _status(ctx.scene, parts_text(ctx.scene, n, joined))
        return {'FINISHED'}


class VIBECUT_OT_as_colors(bpy.types.Operator):
    """Show the model in its part colours (again)"""
    bl_idname = "vibecut.as_colors"
    bl_label = "Show Part Colours"

    @classmethod
    def poll(cls, ctx):
        ob = _target(ctx)
        return ob is not None and ob.type == 'MESH'

    def execute(self, ctx):
        ob = _target(ctx)
        drop_peek(ctx.scene)
        if not paint(ob):
            self.report({'WARNING'}, "No parts yet.")
            return {'CANCELLED'}
        show_colors(ctx, 'VERTEX')
        return {'FINISHED'}


class VIBECUT_OT_as_pick(bpy.types.Operator):
    """Click parts on the model. Divide: each click divides the part under
    the mouse in two. Combine: click the parts that belong together, then
    press Enter. Right-click or Esc to stop"""
    bl_idname = "vibecut.as_pick"
    bl_label = "Pick Parts"
    bl_options = {'REGISTER'}

    mode: bpy.props.EnumProperty(items=[('SPLIT', "Divide", ""), ('MERGE', "Combine", "")])

    @classmethod
    def poll(cls, ctx):
        ob = _target(ctx)
        return (ob is not None and ob.type == 'MESH' and ctx.mode == 'OBJECT'
                and ctx.area is not None and ctx.area.type == 'VIEW_3D')

    def invoke(self, ctx, event):
        wm = ctx.window_manager
        if wm.vibecut_as_pick:
            same = wm.vibecut_as_pick == self.mode
            wm.vibecut_as_stop = True
            if same:
                return {'CANCELLED'}
        ob = _target(ctx)
        if get_face_attr(ob.data, ATTR_PART) is None:
            self.report({'ERROR'}, "No parts yet: click Find Parts first.")
            return {'CANCELLED'}
        drop_peek(ctx.scene)
        self._ob_name = ob.name
        self._picked = []
        self._swallow = False
        self._edits = 0
        self._fresh = True
        self._dirty = False
        self._timer = None
        wm.vibecut_as_pick = self.mode
        show_colors(ctx, 'VERTEX')
        hl_reset()
        HL["ob"] = ob.name
        self._sync(ob)
        hl_ensure_handlers()
        self._header(ctx)
        ctx.window.cursor_modal_set('EYEDROPPER')
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _header(self, ctx):
        if self.mode == 'SPLIT':
            t = ("Divide a Part:  click a part to divide it in two   |   "
                 "Right-click / Esc: done   |   Ctrl+Z: undo one")
        else:
            t = ("Combine Parts:  click the parts that belong together (%d picked)   |   "
                 "Enter: combine   |   Right-click / Esc: done" % len(self._picked))
        if ctx.area is not None:
            ctx.area.header_text_set(t)

    def _sync(self, ob, ours=False):
        part = get_face_attr(ob.data, ATTR_PART)
        if part is None:
            return False
        idx = HL.get("index")
        if (idx is None or idx.n_faces != len(part)
                or len(idx.co) != len(ob.data.vertices)):
            idx = PartIndex(ob.data)
            idx.relabel(part)
            HL["index"] = idx
            HL["ver"] += 1
            self._set_picked([], [])
        elif not idx.same(part):
            idx.relabel(part)
            HL["ver"] += 1
            if not ours:
                self._set_picked([], [])
                HL["flash"] = None
        self._dirty = False
        return True

    def _set_picked(self, labels, marks):
        self._picked = list(labels)
        HL["picked"] = self._picked
        HL["marks"] = list(marks)

    def _tip(self, label):
        if label is None or label < 0:
            return ""
        if self.mode == 'SPLIT':
            return "Click to divide this part"
        n = len(self._picked)
        if label in self._picked:
            return "Click to take this part out"
        if n == 0:
            return "Click to pick this part"
        if n == 1:
            return "Click to add this part"
        return "Click to add this part   (Enter combines the %d picked)" % n

    def _hover(self, ctx, ob, region, rv3d, mouse):
        label = None
        if region is not None:
            hit = self._hit_at(ob, region, rv3d, mouse)
            label = hit[0] if hit else None
        new = -1 if label is None else label
        HL["mouse"] = mouse
        HL["region"] = region.as_pointer() if region is not None else 0
        HL["tip"] = self._tip(label)
        changed = new != HL["hover"]
        HL["hover"] = new
        if changed or new >= 0 or HL["flash"]:
            ctx.area.tag_redraw()

    def _flash(self, ctx, parts, color, seconds=1.5, seam=None, tip=""):
        hl_flash(parts, color, seconds, seam, tip)
        if self._timer is None:
            self._timer = ctx.window_manager.event_timer_add(0.04, window=ctx.window)

    def _stop_timer(self, ctx):
        if getattr(self, "_timer", None) is not None:
            try:
                ctx.window_manager.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None

    def modal(self, ctx, event):
        try:
            return self._modal(ctx, event)
        except Exception as e:
            self._finish(ctx)
            self.report({'ERROR'}, "Stopped: %s" % e)
            return {'CANCELLED'}

    _QUIET = {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'TIMER', 'TIMER_REPORT',
              'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN',
              'TRACKPADZOOM', 'MOUSEROTATE', 'WINDOW_DEACTIVATE', 'NONE'}

    def _modal(self, ctx, event):
        wm = ctx.window_manager
        ob = bpy.data.objects.get(self._ob_name)
        if wm.vibecut_as_stop and not self._fresh:
            return self._finish(ctx)
        if self._fresh:
            self._fresh = False
            wm.vibecut_as_stop = False
        if ob is None or ctx.area is None or ctx.mode != 'OBJECT':
            return self._finish(ctx)
        if event.type == 'ESC' and event.value == 'PRESS':
            return self._finish(ctx)
        if event.type == 'TIMER':
            if self._timer is None:
                return {'PASS_THROUGH'}
            if _hl_fade() is None:
                HL["flash"] = None
                self._stop_timer(ctx)
            ctx.area.tag_redraw()
            return {'PASS_THROUGH'}
        region, rv3d, mouse = self._viewport_under(ctx, event)
        if event.type not in self._QUIET or region is None:
            self._dirty = True
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            if region is not None and self._dirty and not self._sync(ob):
                return self._finish(ctx)
            self._hover(ctx, ob, region, rv3d, mouse)
            return {'PASS_THROUGH'}
        if event.type == 'RIGHTMOUSE' and region is not None:
            if event.value == 'PRESS':
                return self._finish(ctx)
            return {'RUNNING_MODAL'}
        if (self.mode == 'MERGE' and event.value == 'PRESS'
                and event.type in {'RET', 'NUMPAD_ENTER'}):
            if not self._sync(ob):
                return self._finish(ctx)
            self._combine(ctx, ob)
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE':
            if event.value in {'PRESS', 'DOUBLE_CLICK'} and region is not None:
                if not self._sync(ob):
                    return self._finish(ctx)
                hit = self._hit_at(ob, region, rv3d, mouse)
                self._swallow = True
                if hit is not None:
                    self._click(ctx, ob, hit[0], hit[1])
                    self._hover(ctx, ob, region, rv3d, mouse)
                return {'RUNNING_MODAL'}
            if self._swallow:
                if event.value == 'RELEASE':
                    self._swallow = False
                return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def _combine(self, ctx, ob):
        picked = list(self._picked)
        if len(picked) >= 2 and merge_parts(ob, picked):
            self._set_picked([], [])
            paint(ob)
            self._sync(ob, ours=True)
            self._edits += 1
            bpy.ops.ed.undo_push(message="Combine Parts")
            _status(ctx.scene, "Combined. Now %d parts." % n_parts(ob))
            self._flash(ctx, [min(picked)], HL_NEW, tip="Combined %d parts" % len(picked))
        self._header(ctx)
        ctx.area.tag_redraw()

    def _click(self, ctx, ob, label, loc=None):
        if self.mode == 'SPLIT':
            new = HL["index"].n if HL.get("index") is not None else -1
            if split_part(ob, label):
                paint(ob)
                self._sync(ob, ours=True)
                self._edits += 1
                bpy.ops.ed.undo_push(message="Divide a Part")
                _status(ctx.scene, "Divided. Now %d parts." % n_parts(ob) + _small_note(ctx.scene, ob))
                self._flash(ctx, [label, new], HL_NEW, seam=(label, new),
                            tip="Divided in two")
            else:
                self._flash(ctx, [label], HL_NO, seconds=1.2,
                            tip="No line to divide this part on")
                self.report({'INFO'}, "That part cannot be divided further here. In Edit "
                                      "Mode, select faces and use Selection -> New Part.")
        else:
            marks = list(HL["marks"])
            if label in self._picked:
                self._picked.remove(label)
                marks = [m for m in marks if m[0] != label]
            else:
                self._picked.append(label)
                marks.append((label, tuple(loc) if loc is not None else (0.0, 0.0, 0.0)))
            self._set_picked(self._picked, marks)
            HL["flash"] = None
            self._header(ctx)
        ctx.area.tag_redraw()

    @staticmethod
    def _viewport_under(ctx, event):
        x, y = event.mouse_x, event.mouse_y
        windows = []
        for r in ctx.area.regions:
            if not (r.x <= x < r.x + r.width and r.y <= y < r.y + r.height):
                continue
            if r.type != 'WINDOW':
                return None, None, None
            windows.append(r)
        if not windows or windows[0].data is None:
            return None, None, None
        r = windows[0]
        return r, r.data, (x - r.x, y - r.y)

    @staticmethod
    def _hit_at(ob, region, rv3d, mouse):
        origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse)
        direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse)
        mi = ob.matrix_world.inverted()
        o = mi @ origin
        d = (mi.to_3x3() @ direction).normalized()
        hit, loc, nrm, face = ob.ray_cast(o, d)
        if not hit or face < 0:
            return None
        idx = HL.get("index")
        if idx is not None and idx.part is not None and face < len(idx.part) \
                and HL.get("ob") == ob.name:
            return int(idx.part[face]), loc
        a = ob.data.attributes.get(ATTR_PART)
        if a is None or face >= len(a.data):
            return None
        return int(a.data[face].value), loc

    @classmethod
    def _part_at(cls, ob, region, rv3d, mouse):
        hit = cls._hit_at(ob, region, rv3d, mouse)
        return hit[0] if hit else None

    def cancel(self, ctx):
        self._finish(ctx)

    def _finish(self, ctx):
        wm = ctx.window_manager
        wm.vibecut_as_pick = ""
        wm.vibecut_as_stop = False
        self._stop_timer(ctx)
        hl_remove_handlers()
        hl_reset()
        ob = bpy.data.objects.get(getattr(self, "_ob_name", ""))
        if ob is not None and len(getattr(self, "_picked", ())) >= 2:
            if merge_parts(ob, self._picked):
                self._edits += 1
                paint(ob)
                bpy.ops.ed.undo_push(message="Combine Parts")
                _status(ctx.scene, "Combined. Now %d parts." % n_parts(ob))
        if ctx.window is not None:
            ctx.window.cursor_modal_restore()
        if ctx.area is not None:
            ctx.area.header_text_set(None)
            ctx.area.tag_redraw()
        return {'FINISHED'} if getattr(self, "_edits", 0) else {'CANCELLED'}


def _small_note(scene, ob):
    n = small_parts(ob, scene)
    return ("" if not n else " %d %s under %g mm and will stay with the part next to %s. To cut %s anyway, "
            "lower Smallest Part first." % (n, "is" if n == 1 else "are", scene.vibecut_as_least,
                                            "it" if n == 1 else "them", "it" if n == 1 else "them"))


class VIBECUT_OT_as_from_selection(bpy.types.Operator):
    """Edit Mode: make the selected faces a part of their own. Use Blender's
    own selection tools (lasso, circle, Ctrl+click path, Ctrl++ to grow) to
    put a border exactly where you want it"""
    bl_idname = "vibecut.as_from_selection"
    bl_label = "Selection -> New Part"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, ctx):
        ob = ctx.active_object
        return ob is not None and ob.type == 'MESH' and ctx.mode == 'EDIT_MESH'

    def execute(self, ctx):
        ob = ctx.active_object
        bpy.ops.object.mode_set(mode='OBJECT')
        me = ob.data
        n = len(me.polygons)
        sel = np.zeros(n, dtype=bool)
        me.polygons.foreach_get("select", sel)
        if not sel.any() or sel.all():
            bpy.ops.object.mode_set(mode='EDIT')
            self.report({'WARNING'}, "Select some of the faces (not none, not all).")
            return {'CANCELLED'}
        part = get_face_attr(me, ATTR_PART)
        if part is None:
            part = np.zeros(n, dtype=np.int32)
        part = part.copy()
        part[sel] = int(part.max()) + 1
        _, part = np.unique(part, return_inverse=True)
        n_now = int(part.max()) + 1
        set_face_attr(me, ATTR_PART, part.astype(np.int32))
        paint(ob)
        note = _small_note(ctx.scene, ob)
        bpy.ops.object.mode_set(mode='EDIT')
        show_colors(ctx, 'VERTEX')
        _status(ctx.scene, "New part from the selection. Now %d parts." % n_now + note)
        return {'FINISHED'}


class VIBECUT_OT_as_from_materials(bpy.types.Operator):
    """Use the model's materials as its parts (no scan needed)"""
    bl_idname = "vibecut.as_from_materials"
    bl_label = "Parts from Materials"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, ctx):
        ob = _target(ctx)
        return (ob is not None and ob.type == 'MESH' and ctx.mode == 'OBJECT'
                and len(ob.material_slots) > 1)

    def execute(self, ctx):
        ob = _target(ctx)
        me = ob.data
        mi = np.zeros(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("material_index", mi)
        _, part = np.unique(mi, return_inverse=True)
        if part.max() < 1:
            self.report({'WARNING'}, "All faces use one material.")
            return {'CANCELLED'}
        set_face_attr(me, ATTR_PART, part.astype(np.int32))
        paint(ob)
        show_colors(ctx, 'VERTEX')
        _status(ctx.scene, "%d parts from the materials." % n_parts(ob))
        return {'FINISHED'}


class VIBECUT_OT_as_size(bpy.types.Operator):
    """Make the model the size you want to print. Do this first: pegs, gaps
    and the smallest part are in millimetres"""
    bl_idname = "vibecut.as_size"
    bl_label = "Set Print Size"
    bl_options = {'REGISTER', 'UNDO'}

    size: bpy.props.FloatProperty(name="Longest Side (mm)", default=150.0, min=5.0, max=2000.0, step=1000,
                                  precision=0, description="How long the model's longest side will be")

    @classmethod
    def poll(cls, ctx):
        ob = _target(ctx)
        return ob is not None and ctx.mode == 'OBJECT' and pieces_collection(ob.name) is None

    def invoke(self, ctx, event):
        now = model_size(_target(ctx), ctx.scene)
        self.size = 150.0 if size_problem(now) else float(max(now))
        return ctx.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, ctx):
        self.layout.prop(self, "size")
        self.layout.label(text="A printer's bed is usually 256 mm.", icon='INFO')

    def execute(self, ctx):
        ob, scene = _target(ctx), ctx.scene
        drop_peek(scene)
        set_size(ob, scene, self.size)
        text = "The model is now %.0f x %.0f x %.0f mm." % tuple(model_size(ob, scene))
        joined = tidy_parts(ob, scene)
        if joined:
            text += " " + parts_text(scene, n_parts(ob), joined)
        _status(scene, text)
        if not bpy.app.background:
            ob.select_set(True)
            _look_at(ctx)
        return {'FINISHED'}


def _look_at(ctx):
    for area in ctx.screen.areas if ctx.screen else ():
        if area.type != 'VIEW_3D':
            continue
        region = next((r for r in area.regions if r.type == 'WINDOW'), None)
        space = area.spaces.active
        size = max((max(o.dimensions) for o in ctx.selected_objects), default=0.0)
        space.clip_end = max(space.clip_end, 20.0 * size)
        with ctx.temp_override(area=area, region=region):
            bpy.ops.view3d.view_selected()


class VIBECUT_OT_as_cut(bpy.types.Operator):
    """Cut the model into separate closed pieces along the part colours.
    Takes a few seconds to a few minutes; you can turn the view meanwhile,
    Esc stops it. The original model is kept (hidden)"""
    bl_idname = "vibecut.as_cut"
    bl_label = "Cut into Pieces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, ctx):
        ob = _target(ctx)
        return (ob is not None and ob.type == 'MESH' and ctx.mode == 'OBJECT'
                and not ctx.window_manager.vibecut_as_busy)

    def execute(self, ctx):
        ob = _target(ctx)
        self._t0 = time.time()
        drop_peek(ctx.scene)
        try:
            made, text = cut_model(ctx, ob)
        except Exception as e:
            return self._fail(ctx, "Cutting failed: %s" % e)
        return self._done(ctx, made, text)

    def invoke(self, ctx, event):
        ob = _target(ctx)
        wm = ctx.window_manager
        if wm.vibecut_as_pick:
            wm.vibecut_as_stop = True
        drop_peek(ctx.scene)
        job, why = cut_inputs(ctx, ob)
        if job is None:
            return self._fail(ctx, why)
        self._t0, self._ob_name, self._n_poly = time.time(), ob.name, len(ob.data.polygons)
        _status(ctx.scene, "")
        self._job = CutJob(job)
        wm.vibecut_as_busy, wm.vibecut_as_progress, wm.vibecut_as_msg = True, 0.0, "Starting"
        self._timer = wm.event_timer_add(0.05, window=ctx.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, ctx, event):
        wm, job = ctx.window_manager, self._job
        if event.type == 'ESC' and event.value == 'PRESS':
            job.stop = True
            return {'RUNNING_MODAL'}
        if event.type != 'TIMER':
            look = event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'MOUSEMOVE', 'TRACKPADPAN',
                                  'TRACKPADZOOM'} or event.type.startswith(('NUMPAD_', 'NDOF_'))
            return {'PASS_THROUGH'} if look else {'RUNNING_MODAL'}
        job.serve()
        wm.vibecut_as_progress = max(0.0, min(1.0, job.progress))
        wm.vibecut_as_msg = "Stopping" if job.stop else job.text
        _redraw_all(ctx)
        if not job.done():
            return {'RUNNING_MODAL'}
        self._end(ctx)
        if job.result is None:
            return self._fail(ctx, job.error or "Cutting failed.", stopped=job.stop)
        ob = bpy.data.objects.get(self._ob_name)
        if ob is None or len(ob.data.polygons) != self._n_poly:
            return self._fail(ctx, "The model changed while it was being cut. Cut again.")
        try:
            made, text = cut_finish(ctx, ob, job.job, job.result)
        except Exception as e:
            return self._fail(ctx, "Cutting failed: %s" % e)
        return self._done(ctx, made, text, explode=0.5)

    def _end(self, ctx):
        self._job.finish()
        if self._timer is not None:
            ctx.window_manager.event_timer_remove(self._timer)
            self._timer = None
        ctx.window_manager.vibecut_as_busy = False

    def cancel(self, ctx):
        self._job.stop = True
        self._end(ctx)

    def _fail(self, ctx, text, stopped=False):
        _status(ctx.scene, text)
        self.report({'WARNING'} if stopped else {'ERROR'}, text)
        _redraw_all(ctx)
        return {'CANCELLED'}

    def _done(self, ctx, made, text, explode=0.0):
        if not made:
            return self._fail(ctx, text)
        scene = ctx.scene
        _Guard.on = True
        try:
            scene.vibecut_as_explode = explode
        finally:
            _Guard.on = False
        set_explode(scene, explode)
        for o in ctx.view_layer.objects:
            o.select_set(False)
        for o in made:
            o.select_set(True)
        ctx.view_layer.objects.active = made[0]
        if explode:
            _look_at(ctx)
        show_colors(ctx, 'MATERIAL')
        _status(scene, short_text(scene, LAST["res"]), text + "\n(%.0f s)" % (time.time() - self._t0))
        self.report({'INFO'}, text.splitlines()[0])
        _redraw_all(ctx)
        return {'FINISHED'}


def _joint_items(self, ctx):
    return JOINT_ITEMS


class VIBECUT_OT_as_joint(bpy.types.Operator):
    """Put another joint between the selected pieces. Two pieces selected:
    the joint between them. One piece: all its joints. No new cut needed"""
    bl_idname = "vibecut.as_joint"
    bl_label = "Change Joint"
    bl_options = {'REGISTER', 'UNDO'}

    kind: bpy.props.EnumProperty(name="Joint", items=_joint_items)
    feet: bpy.props.BoolProperty(
        name="Flat Base", default=True,
        description="Give the smaller piece a flat base behind the seam (not for joints that turn)")
    flip: bpy.props.BoolProperty(
        name="Swap Sides", default=False,
        description="The peg goes on the other piece, the hole in this one")

    @classmethod
    def poll(cls, ctx):
        return can_change(ctx)

    def invoke(self, ctx, event):
        kind = ctx.scene.vibecut_as_connector
        for s in LAST["res"]["seams"]:
            if (s["a"], s["b"]) in self._pairs(ctx) and s["connector"] != "NONE":
                kind = s["asked"]
                self.feet = s["feet"]
        self.kind = kind
        self.flip = False
        return ctx.window_manager.invoke_props_dialog(self)

    @staticmethod
    def _pairs(ctx):
        sel = {o["vc_part_no"] for o in ctx.selected_objects if "vc_part_no" in o}
        seams = LAST["res"]["seams"]
        if len(sel) == 1:
            k = next(iter(sel))
            got = {(s["a"], s["b"]) for s in seams if k in (s["a"], s["b"]) and s["connector"] != "NONE"}
            return got or {(s["a"], s["b"]) for s in seams[:] if k in (s["a"], s["b"])
                           and s is max((q for q in seams if k in (q["a"], q["b"])), key=lambda q: q["area"])}
        return {(s["a"], s["b"]) for s in seams if s["a"] in sel and s["b"] in sel}

    def execute(self, ctx):
        pairs = self._pairs(ctx)
        if not pairs:
            self.report({'WARNING'}, "Those pieces do not touch")
            return {'CANCELLED'}
        made, text = change_joints(ctx.scene, pairs, self.kind, self.feet, self.flip)
        sel = [o for o in made if o.select_get()]
        ctx.view_layer.objects.active = (sel or made)[0]
        _status(ctx.scene, text)
        self.report({'INFO'}, text.splitlines()[0] if text else "Done")
        return {'FINISHED'}


class VIBECUT_OT_as_strip(bpy.types.Operator):
    """Make a small test print for the joint chosen above: the same joint with
    five different gaps, each with its number. Print it once and you know
    which gap fits your printer and plastic"""
    bl_idname = "vibecut.as_strip"
    bl_label = "Make Test Strip"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, ctx):
        return ctx.mode == 'OBJECT' and partseam.available()

    def execute(self, ctx):
        made, text = make_strip(ctx)
        _status(ctx.scene, text)
        if not made:
            self.report({'WARNING'}, text)
            return {'CANCELLED'}
        for o in ctx.view_layer.objects:
            o.select_set(False)
        for o in made:
            o.select_set(True)
        ctx.view_layer.objects.active = made[0]
        self.report({'INFO'}, "Test strip made: %d parts" % len(made))
        return {'FINISHED'}


class VIBECUT_OT_as_reset(bpy.types.Operator):
    """Throw the pieces away and show the original model again, with its
    part colours, so you can change the parts and cut again"""
    bl_idname = "vibecut.as_reset"
    bl_label = "Back to One Piece"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, ctx):
        ob = _target(ctx)
        return ob is not None and pieces_collection(ob.name) is not None

    def execute(self, ctx):
        ob = _target(ctx)
        if ctx.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        n = remove_pieces(ob.name)
        ob.hide_set(False)
        ob.hide_render = False
        for o in ctx.view_layer.objects:
            o.select_set(False)
        ob.select_set(True)
        ctx.view_layer.objects.active = ob
        if paint(ob):
            show_colors(ctx, 'VERTEX')
        _status(ctx.scene, "Removed %d pieces. The model is whole again." % n)
        return {'FINISHED'}


class VIBECUT_OT_as_export(bpy.types.Operator):
    """Save every piece as its own STL file, in millimetres, each one sitting
    on the print bed"""
    bl_idname = "vibecut.as_export"
    bl_label = "Export STLs"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, ctx):
        ob = _target(ctx)
        return ob is not None and pieces_collection(ob.name) is not None

    def execute(self, ctx):
        ob = _target(ctx)
        scene = ctx.scene
        folder = bpy.path.abspath(scene.vibecut_as_export_dir) if scene.vibecut_as_export_dir else ""
        if not folder:
            base = (os.path.dirname(bpy.data.filepath) if bpy.data.filepath
                    else os.path.join(os.path.expanduser("~"), "Desktop"))
            safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in ob.name).strip()
            folder = os.path.join(base, safe + "_pieces")
            scene.vibecut_as_export_dir = folder
        try:
            out = export_pieces(scene, ob.name, folder, scene.vibecut_as_lay_flat)
        except Exception as e:
            self.report({'ERROR'}, "Export failed: %s" % e)
            return {'CANCELLED'}
        big = max((max(o["size"]) for o in out), default=0.0)
        fins = any(fins_of(o) for o in pieces_collection(ob.name).objects)
        _status(scene, "Saved %d STL files to\n%s\nBiggest piece: %.0f mm. Open them all together in your slicer.%s" % (
            len(out), folder, big, "\nThe fins are in the files: turn supports OFF." if fins else ""))
        self.report({'INFO'}, "Saved %d STL files to %s" % (len(out), folder))
        return {'FINISHED'}


def _wrap(layout, text, width=38, icon='NONE'):
    first = True
    for para in text.split("\n"):
        words, line = para.split(), ""
        for w in words:
            if len(line) + len(w) + 1 > width - (6 if first and icon != 'NONE' else 0) and line:
                layout.label(text=line, icon=icon if first else 'NONE')
                first = False
                line = w
            else:
                line = (line + " " + w).strip()
        if line:
            layout.label(text=line, icon=icon if first else 'NONE')
            first = False


class VIBECUT_PT_autosplit(bpy.types.Panel):
    """Find the parts of a model, cut it into pieces with pegs, export"""
    bl_label = "Auto Split"
    bl_idname = "VIBECUT_PT_autosplit"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Cut"
    bl_order = 11

    def draw_header(self, ctx):
        self.layout.label(icon='MOD_EXPLODE')

    def draw_joint(self, col, S, solid):
        kind = S.vibecut_as_connector
        col.prop(S, "vibecut_as_connector", text="Join with")
        if not solid and kind not in SKIN_KINDS:
            _wrap(col, "Keep the Mesh cannot make these: pegs are used.")
            kind = 'PEG'
        if kind == 'NONE':
            return
        if kind == 'MAGNET':
            col.prop(S, "vibecut_as_magnet_d")
            col.prop(S, "vibecut_as_magnet_h")
            col.prop(S, "vibecut_as_clearance", text="Gap (mm)")
            return
        if kind == 'BALL':
            col.prop(S, "vibecut_as_peg_fill", text="Ball Size", slider=True)
            col.prop(S, "vibecut_as_peg_max", text="Biggest Ball (mm)")
            col.prop(S, "vibecut_as_ball_snap", slider=True)
        elif kind in ('PEG', 'STUD', 'DOWEL'):
            col.prop(S, "vibecut_as_peg_shape", text="Shape")
            col.prop(S, "vibecut_as_peg_fill", slider=True)
            col.prop(S, "vibecut_as_peg_max")
            if kind != 'STUD':
                col.prop(S, "vibecut_as_peg_len")
        elif kind == 'HINGE':
            col.prop(S, "vibecut_as_hinge_axis", text="Turns about")
            col.prop(S, "vibecut_as_hinge_bend")
            col.prop(S, "vibecut_as_hinge_way", text="Bends")
        else:
            col.prop(S, "vibecut_as_peg_fill", text="Joint Size", slider=True)
            col.prop(S, "vibecut_as_peg_max", text="Biggest Joint (mm)")
        col.prop(S, "vibecut_as_clearance", text="Gap (mm)")
        if kind not in ('DOWEL', 'HINGE') and not (solid and S.vibecut_as_feet and kind in partjoint.FIXED):
            col.prop(S, "vibecut_as_peg_side", text="Plug on")

    def draw_strip(self, box, S):
        r = box.row()
        r.alignment = 'LEFT'
        r.prop(S, "vibecut_as_strip_open", text="Test Strip: find your gap", emboss=False,
               icon='TRIA_DOWN' if S.vibecut_as_strip_open else 'TRIA_RIGHT')
        if not S.vibecut_as_strip_open:
            return
        col = box.column(align=True)
        _wrap(col, "One small print with the same joint at five gaps (0.10 to 0.30 mm), so you "
                   "know which one fits your printer.")
        col.prop(S, "vibecut_as_connector", text="Joint")
        if S.vibecut_as_connector == 'MAGNET':
            col.prop(S, "vibecut_as_magnet_d")
            col.prop(S, "vibecut_as_magnet_h")
        else:
            col.prop(S, "vibecut_as_strip_size")
        col.operator("vibecut.as_strip", icon='PRESET')

    @staticmethod
    def fold(layout, S, prop, text):
        is_open = getattr(S, prop)
        r = layout.row()
        r.alignment = 'LEFT'
        r.prop(S, prop, text=text, emboss=False, icon='TRIA_DOWN' if is_open else 'TRIA_RIGHT')
        return is_open

    def draw_status(self, S):
        if not S.vibecut_as_status:
            return
        box = self.layout.box()
        _wrap(box.column(align=True), S.vibecut_as_status, icon='INFO')
        if S.vibecut_as_details and self.fold(box, S, "vibecut_as_tell", "All the details"):
            _wrap(box.column(align=True), S.vibecut_as_details)

    def draw(self, ctx):
        L = self.layout
        S = ctx.scene
        wm = ctx.window_manager
        ob = _target(ctx)
        if ob is None:
            L.label(text="Click your model to start.", icon='INFO')
            self.draw_strip(L.box(), S)
            self.draw_status(S)
            return
        has_parts = ob.data.attributes.get(ATTR_PART) is not None
        pieces = pieces_collection(ob.name)
        is_edit = ctx.mode == 'EDIT_MESH'
        L.label(text=ob.name, icon='MESH_DATA')
        if wm.vibecut_as_busy:
            col = L.box().column()
            col.progress(factor=wm.vibecut_as_progress, text=wm.vibecut_as_msg or "Working")
            col.label(text="This can take a few minutes.", icon='TIME')
            col.label(text="You can turn the view. Esc stops it.")
            return
        if pieces is None:
            self.draw_size(ctx, L.box(), ob, is_edit)
            self.draw_parts(ctx, L.box(), ob, has_parts, is_edit)
            box = L.box()
            box.label(text="3  Cut", icon='SCULPTMODE_HLT')
            if has_parts and not is_edit:
                self.draw_cut(ctx, box, ob)
            elif not has_parts:
                box.label(text="First find the parts.")
        else:
            self.draw_print(ctx, L.box(), pieces)
            box = L.box()
            box.label(text="Not happy with it?", icon='LOOP_BACK')
            col = box.column(align=True)
            col.operator("vibecut.as_reset", icon='LOOP_BACK')
            if can_change(ctx):
                col.operator("vibecut.as_joint", icon='CONSTRAINT', text="Change Joint...")
            if self.fold(box, S, "vibecut_as_more", "Cut again with other settings"):
                self.draw_cut_settings(box, S)
                box.operator("vibecut.as_cut", icon='MOD_EXPLODE', text="Cut Again")
        self.draw_status(S)
        self.draw_strip(L.box(), S)

    def draw_size(self, ctx, box, ob, is_edit):
        size = model_size(ob, ctx.scene)
        bad = size_problem(size)
        box.label(text="1  Size", icon='DRIVER_DISTANCE')
        col = box.column(align=True)
        col.label(text="%.0f x %.0f x %.0f mm" % tuple(size))
        if bad:
            c = col.column(align=True)
            c.alert = True
            _wrap(c, bad, icon='ERROR')
        r = col.row()
        r.alert = bool(bad)
        r.enabled = not is_edit
        r.operator("vibecut.as_size", text="Set Print Size...")

    def draw_parts(self, ctx, box, ob, has_parts, is_edit):
        S, wm = ctx.scene, ctx.window_manager
        tree_ok = has_tree(ob.data)
        box.label(text="2  Parts: one colour = one piece", icon='COLOR')
        if is_edit:
            col = box.column(align=True)
            _wrap(col, "Select the faces that should be a piece of their own.")
            col.operator("vibecut.as_from_selection", icon='RESTRICT_SELECT_OFF')
            return
        r = box.row()
        r.scale_y = 1.0 if tree_ok else 1.4
        r.operator("vibecut.as_scan", icon='VIEWZOOM', text="Find Parts" if not tree_ok else "Find Parts Again")
        if tree_ok:
            col = box.column(align=True)
            r = col.row(align=True)
            r.prop(S, "vibecut_as_count", slider=True)
            r.operator("vibecut.as_natural", text="", icon='SOLO_ON')
            col.prop(S, "vibecut_as_least")
            shown = ob.data.get("vc_shown")
            if shown:
                box.label(text="You will get about %d pieces." % shown, icon='CHECKMARK' if shown <= 40 else 'ERROR')
        if has_parts:
            col = box.column(align=True)
            r = col.row(align=True)
            r.operator("vibecut.as_pick", text="Combine Parts", icon='AUTOMERGE_ON',
                       depress=wm.vibecut_as_pick == 'MERGE').mode = 'MERGE'
            r.operator("vibecut.as_pick", text="Divide a Part", icon='MOD_BOOLEAN',
                       depress=wm.vibecut_as_pick == 'SPLIT').mode = 'SPLIT'
            if wm.vibecut_as_pick == 'SPLIT':
                _wrap(col, "Click a part to divide it in two. Right-click when done.")
            elif wm.vibecut_as_pick == 'MERGE':
                _wrap(col, "Click the parts that belong together, then press "
                           "Enter. Right-click when done.")
            box.prop(S, "vibecut_as_peek", slider=True)
        if (has_parts or len(ob.material_slots) > 1) and self.fold(box, S, "vibecut_as_hand", "More ways"):
            col = box.column(align=True)
            if has_parts:
                col.operator("vibecut.as_colors", icon='COLOR')
            if len(ob.material_slots) > 1:
                col.operator("vibecut.as_from_materials", icon='MATERIAL')
            _wrap(col, "By hand: Tab into Edit Mode, select faces, then "
                       "Selection -> New Part.")

    def draw_cut_settings(self, box, S):
        solid = cut_method(S) == 'SOLID'
        col = box.column(align=True)
        col.prop(S, "vibecut_as_method", text="Cut Style")
        if not solid and S.vibecut_as_method == 'SOLID':
            _wrap(col, "This Blender has no OpenVDB for Python: Keep the Mesh is used.")
        col.prop(S, "vibecut_as_fit_gap")
        if solid:
            col.prop(S, "vibecut_as_feet")
        else:
            col.prop(S, "vibecut_as_relief")
            col.prop(S, "vibecut_as_flat")
        col.separator()
        self.draw_joint(col, S, solid)

    def draw_cut(self, ctx, box, ob):
        S = ctx.scene
        if size_problem(model_size(ob, S)):
            c = box.column()
            c.alert = True
            c.label(text="Check the size first (step 1).", icon='ERROR')
        r = box.row()
        r.scale_y = 1.4
        r.operator("vibecut.as_cut", icon='MOD_EXPLODE')
        if self.fold(box, S, "vibecut_as_more", "Pegs, gaps and other settings"):
            self.draw_cut_settings(box, S)
        else:
            _wrap(box.column(align=True), "Joined with: %s. Your model is kept."
                  % next(i[1] for i in JOINT_ITEMS if i[0] == S.vibecut_as_connector))

    def draw_print(self, ctx, box, pieces):
        S = ctx.scene
        laid = any(o.get(PROP_LAYOUT) is not None for o in pieces.objects)
        box.label(text="4  Look, then Print", icon='CHECKMARK')
        if not laid:
            box.prop(S, "vibecut_as_explode", slider=True)
        if hasattr(bpy.types, "VIBECUT_OT_print_layout"):
            r = box.row(align=True)
            r.scale_y = 1.2
            if laid:
                r.operator("vibecut.print_layout_back", text="Put It Together Again", icon='LOOP_BACK')
            else:
                r.operator("vibecut.print_layout", text="Lay Out on the Bed",
                           icon='MOD_ARRAY').collection = pieces.name
        if laid and hasattr(bpy.types, "VIBECUT_OT_fins_add"):
            if not _load_sibling("fins").draw(box, ctx, pieces.name):
                return
        r = box.row()
        r.scale_y = 1.2
        r.operator("vibecut.as_export", icon='EXPORT')
        col = box.column(align=True)
        col.prop(S, "vibecut_as_export_dir", text="")
        if not laid:
            col.prop(S, "vibecut_as_lay_flat")


_classes = (
    VIBECUT_OT_as_scan,
    VIBECUT_OT_as_natural,
    VIBECUT_OT_as_colors,
    VIBECUT_OT_as_pick,
    VIBECUT_OT_as_from_selection,
    VIBECUT_OT_as_from_materials,
    VIBECUT_OT_as_size,
    VIBECUT_OT_as_cut,
    VIBECUT_OT_as_joint,
    VIBECUT_OT_as_strip,
    VIBECUT_OT_as_reset,
    VIBECUT_OT_as_export,
    VIBECUT_PT_autosplit,
)

_SCENE_PROPS = ("count", "connector", "peg_shape", "peg_side", "peg_fill", "peg_max", "peg_len",
                "clearance", "magnet_d", "magnet_h", "ball_snap", "fit_gap", "relief", "flat", "method", "feet",
                "hinge_axis", "hinge_bend", "hinge_way", "strip_open", "strip_size",
                 "detail", "explode", "export_dir", "lay_flat", "status", "details", "least", "peek", "more", "tell", "hand")
_WM_PROPS = ("busy", "progress", "msg", "pick", "stop")


JOINT_ITEMS = [
    ('PEG', "Peg and Socket", "A peg on one piece, the matching hole in the other"),
    ('STUD', "Stud", "A short peg (half as long as it is thick): just enough to locate the piece, "
                     "easy to print"),
    ('DOWEL', "Loose Pins", "Both pieces get a hole and a separate pin joins them. Both cut faces "
                            "stay flat: best for printing with the cut face on the bed"),
    ('BALL', "Ball Joint", "A ball on one piece snaps into a round socket in the other: the piece "
                           "stays on and can turn"),
    ('MAGNET', "Magnets", "Both pieces get a round pocket for one magnet each: the pieces snap "
                          "together and come apart again"),
    ('NONE', "Nothing (glue)", "Cut faces only"),
    ('SNAP', "Snap Pivot", "A split pin that clicks into its hole: the piece stays on and turns freely"),
    ('CLICK', "Click Pivot", "A snap pivot with a ring of teeth: it turns in clicks and holds a pose"),
    ('CLIP', "Snap Clip", "Two spring arms that click into a slot: holds without glue and cannot turn"),
    ('HINGE', "Hinge", "Three round knuckles on a loose pin, for elbows, knees and lids. Needs a cut "
                       "that is nearly flat"),
    ('DOVETAIL', "Dovetail", "A rail that slides in from the side. Needs a cut that is nearly flat"),
]


def register_props():
    S = bpy.types.Scene
    W = bpy.types.WindowManager
    S.vibecut_as_count = bpy.props.IntProperty(
        name="Detail", default=8, min=2, max=500, soft_max=120, update=_on_count,
        description="More or fewer parts. This is how many are looked for; spots too small to print "
                    "then join their neighbour, so you may get fewer. Fewer = neighbours join up, weakest "
                    "border first. Moving this starts over from the scan (parts "
                    "combined or divided by hand are lost)")
    S.vibecut_as_connector = bpy.props.EnumProperty(
        name="Join with", default='PEG',
        description="What holds the pieces together", items=JOINT_ITEMS)
    S.vibecut_as_ball_snap = bpy.props.FloatProperty(
        name="Snap", default=0.05, min=0.0, max=0.15, subtype='FACTOR',
        description="How much narrower the socket's mouth is than the ball. More = "
                    "holds tighter but is harder to push in (stiff plastic can crack "
                    "above 8 %). 0 = the ball just drops in and does not hold")
    S.vibecut_as_magnet_d = bpy.props.FloatProperty(
        name="Magnet Diameter (mm)", default=6.0, min=1.0, max=30.0, step=10, precision=1,
        description="Diameter of the round magnets you have")
    S.vibecut_as_magnet_h = bpy.props.FloatProperty(
        name="Magnet Thickness (mm)", default=2.0, min=0.5, max=15.0, step=10, precision=1,
        description="Thickness of one magnet. Each pocket is this deep")
    S.vibecut_as_peg_shape = bpy.props.EnumProperty(
        name="Peg Shape", default='ROUND',
        items=[('ROUND', "Round", "Prints best"),
               ('HEX', "Hexagon", "Cannot turn"),
               ('SQUARE', "Square", "Cannot turn")])
    S.vibecut_as_peg_side = bpy.props.EnumProperty(
        name="Peg Sits On", default='SMALL',
        description="Which of the two pieces at a cut carries the peg (or ball); the "
                    "other one gets the hole. Where the chosen piece is too thin for it, "
                    "the other piece carries it",
        items=[('SMALL', "Smaller Piece", "The peg is on the small part (an arm, an ear), "
                                          "the hole in the body. Prints best in most cases"),
               ('BIG', "Bigger Piece", "The peg stands on the body, the hole is in the small part")])
    S.vibecut_as_peg_fill = bpy.props.FloatProperty(
        name="Peg Size", default=0.4, min=0.15, max=0.7, subtype='FACTOR',
        description="How much of the cut face the peg takes up")
    S.vibecut_as_peg_max = bpy.props.FloatProperty(
        name="Biggest Peg (mm)", default=10.0, min=1.5, max=60.0,
        description="No peg gets thicker than this")
    S.vibecut_as_peg_len = bpy.props.FloatProperty(
        name="Peg Length", default=1.2, min=0.3, max=3.0,
        description="Peg length as a multiple of its thickness (shorter where "
                    "the piece is thin)")
    S.vibecut_as_clearance = bpy.props.FloatProperty(
        name="Gap around Peg (mm)", default=0.15, min=0.0, max=0.6, step=1, precision=2,
        description="The socket is this much bigger than the peg on every side. "
                    "0.15 is a snug push fit on a well-tuned FDM printer, 0.25 is loose")
    S.vibecut_as_fit_gap = bpy.props.FloatProperty(
        name="Gap between Pieces (mm)", default=0.15, min=0.0, max=0.6, step=1, precision=2,
        description="Room left between two cut faces, so the pieces still go "
                    "together after printing (a printer lays every wall a little "
                    "too thick). Each cut face moves back by half of this; an "
                    "inlay gets it all round and under it. 0 = the pieces touch "
                    "exactly, as cut")
    S.vibecut_as_feet = bpy.props.BoolProperty(
        name="Flat Base for Printing", default=True,
        description="Where a cut face is curved, the smaller piece gets a flat block behind the "
                    "seam that sits in a pocket in the bigger piece. The piece stands flat on "
                    "the print bed and cannot turn or slip when you glue it. The seam you see "
                    "does not change. Off: the bare curved cut faces. (Joints that turn get no "
                    "flat base)")
    S.vibecut_as_hinge_axis = bpy.props.EnumProperty(
        name="Hinge Axis", default='AUTO',
        items=[('AUTO', "Side to Side", "Like a knee: about the line from left to right (X)"),
               ('X', "X", "About the model's X axis"), ('Y', "Y", "About the model's Y axis"),
               ('Z', "Z", "About the model's Z axis")])
    S.vibecut_as_hinge_bend = bpy.props.FloatProperty(
        name="Bend (degrees)", default=60.0, min=10.0, max=120.0, step=500, precision=0,
        description="How far the hinge can bend each way. More = more of the edges is cut back")
    S.vibecut_as_hinge_way = bpy.props.EnumProperty(
        name="Bends", default='BOTH',
        items=[('BOTH', "Both Ways", "Forward and back"), ('ONE', "One Way", "Like a knee"),
               ('OTHER', "The Other Way", "One way, to the other side")])
    S.vibecut_as_strip_open = bpy.props.BoolProperty(
        name="Test Strip", default=False, description="Make a test print that shows which gap fits")
    S.vibecut_as_strip_size = bpy.props.FloatProperty(
        name="Size on Test Strip (mm)", default=6.0, min=2.0, max=20.0, step=50, precision=1,
        description="How thick the peg, ball or hinge on the test strip is")
    S.vibecut_as_relief = bpy.props.FloatProperty(
        name="Trim Cut Edges (mm)", default=0.2, min=0.0, max=1.0, step=1, precision=2,
        description="Cuts a small slope on the edge of every flat cut face. The "
                    "first layer on the printer's bed squashes wider than the "
                    "rest ('elephant foot'); without the slope that rim keeps "
                    "the pieces apart or shows as a ridge on the seam. 0 = off")
    S.vibecut_as_method = bpy.props.EnumProperty(
        name="Cut Style", default='SOLID',
        description="How the pieces are made",
        items=[('SOLID', "Clean Cut",
                "Every cut line is drawn smooth in the bottom of its crease, and the two "
                "pieces at a seam share one smooth cut face. The gap comes evenly off both "
                "sides, so they fit back together. The outside stays as it is. Parts that "
                "cannot be parted cleanly stay together and the text says so. "
                "Takes every joint in the list and flat bases for printing"),
               ('SKIN', "Keep the Mesh",
                "The older cutter: cuts along the edges of the triangles and closes each "
                "piece with a face made from its border. Has pegs, pins, magnets and ball "
                "joints, no flat bases, and the cut lines are rougher, and so are the cut faces where "
                "parts lock into each other (hands holding something)")])
    S.vibecut_as_flat = bpy.props.BoolProperty(
        name="Straighten Wavy Cuts", default=False,
        description="Off: every cut follows the border of the colours exactly. "
                    "On: a border that runs roughly flat around a limb is cut "
                    "exactly flat instead (better to print and for pegs), which "
                    "moves the border a little away from the colours")
    S.vibecut_as_explode = bpy.props.FloatProperty(
        name="Explode", default=0.0, min=0.0, max=2.0, subtype='FACTOR',
        update=_on_explode, description="Move the pieces apart to look at the cuts")
    S.vibecut_as_export_dir = bpy.props.StringProperty(
        name="Folder", default="", subtype='DIR_PATH',
        description="Where the STL files go (empty: a folder next to the .blend "
                    "file, or on the Desktop)")
    S.vibecut_as_lay_flat = bpy.props.BoolProperty(
        name="Lay Flat on the Cut", default=True,
        description="Turn each piece so its biggest flat cut face (one without a "
                    "peg) lies on the print bed")
    S.vibecut_as_status = bpy.props.StringProperty(name="Status", default="")
    S.vibecut_as_details = bpy.props.StringProperty(name="Details", default="")
    S.vibecut_as_least = bpy.props.FloatProperty(
        name="Smallest Part (mm)", default=5.0, min=0.0, max=50.0, step=50, precision=1, update=_on_count,
        description="A spot smaller than this does not become a piece: it goes to the part next to it. "
                    "Pieces under 5 mm get lost, break, or do not stick to the bed. 0 = keep every "
                    "crumb. Changing it starts over from the scan, like the Detail slider")
    S.vibecut_as_peek = bpy.props.FloatProperty(
        name="Peek Apart", default=0.0, min=0.0, max=2.0, subtype='FACTOR', update=_on_peek,
        description="Pull the colours apart to see which pieces you will get, before anything is cut. "
                    "They look hollow here; the cut makes them solid")
    S.vibecut_as_more = bpy.props.BoolProperty(name="Settings", default=False,
                                               description="Pegs, magnets, gaps, cut style")
    S.vibecut_as_hand = bpy.props.BoolProperty(name="More Ways", default=False,
                                               description="Other ways to make parts")
    S.vibecut_as_tell = bpy.props.BoolProperty(name="Details", default=False,
                                               description="Everything the cut has to say")
    W.vibecut_as_busy = bpy.props.BoolProperty(default=False)
    W.vibecut_as_progress = bpy.props.FloatProperty(default=0.0, min=0.0, max=1.0)
    W.vibecut_as_msg = bpy.props.StringProperty(default="")
    W.vibecut_as_pick = bpy.props.StringProperty(default="")
    W.vibecut_as_stop = bpy.props.BoolProperty(default=False)


def unregister_props():
    S = bpy.types.Scene
    W = bpy.types.WindowManager
    for name in _SCENE_PROPS:
        if hasattr(S, "vibecut_as_" + name):
            delattr(S, "vibecut_as_" + name)
    for name in _WM_PROPS:
        if hasattr(W, "vibecut_as_" + name):
            delattr(W, "vibecut_as_" + name)


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
