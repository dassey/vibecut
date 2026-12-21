import json
import os
import threading
import time

import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Vector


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
partsolid = _load_sibling("partsolid")

ATTR_CELL = "vc_cell"
ATTR_PART = "vc_part"
COL_ATTR = "VibeCut_Parts"
PROP_TREE = "vc_tree_a"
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


def remove_pieces(model_name):
    coll = pieces_collection(model_name)
    if coll is None:
        return 0
    n = 0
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
    src = ob.get(PROP_SRC)
    if src:
        return bpy.data.objects.get(src)
    return ob if ob.type == 'MESH' else None


def cut_options(scene):
    u = 1.0 / mm_per_unit(scene)
    kind = scene.vibecut_as_connector
    segs = {'ROUND': 32, 'SQUARE': 4, 'HEX': 6}[scene.vibecut_as_peg_shape]
    peg_len = scene.vibecut_as_peg_len
    if kind == 'STUD':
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
        relief=scene.vibecut_as_relief * u,
        grid={'FAST': 256, 'NORMAL': 384, 'FINE': 512}[scene.vibecut_as_detail],
        max_cells={'FAST': 40e6, 'NORMAL': 90e6, 'FINE': 160e6}[scene.vibecut_as_detail],
        voxel_min=0.08 * u,
        thin=0.45 * u,
    )


def cut_method(scene):
    if scene.vibecut_as_method == 'SOLID' and partsolid.available():
        return 'SOLID'
    return 'SKIN'


LAST = {}


def cut_model(context, ob, on_progress=None):
    scene = context.scene
    me_src = ob.data
    part = get_face_attr(me_src, ATTR_PART)
    if part is None:
        return [], "No parts yet: click Find Parts first."
    co, tri, tp = tri_arrays(ob)
    L = part[tp]
    if len(np.unique(L)) < 2:
        return [], "The model is one part: nothing to cut."
    pal = part_colors(me_src, part)
    method = cut_method(scene)
    opts = cut_options(scene)
    if method == 'SOLID':
        res = partsolid.split_solid(co, tri, L, opts, on_progress)
    else:
        res = partsplit.split_mesh(co, tri, L, opts, on_progress)
    res["method"] = method
    LAST["res"] = res
    if not res["parts"]:
        return [], " ".join(res.get("warnings") or []) or (
            "The cut made no pieces. Is the model closed? Try Tools > Prep New Model first.")
    remove_pieces(ob.name)
    coll = pieces_collection(ob.name, create=True)
    allv = np.concatenate([p["verts"] for p in res["parts"]])
    lo, hi = allv.min(0), allv.max(0)
    mid = (lo + hi) * 0.5
    spare = palette(max(p["label"] for p in res["parts"]) + 1)
    made = []
    loose = []
    parts = sorted(res["parts"], key=lambda p: -abs(p["volume"]))
    for i, p in enumerate(parts):
        c = (p["verts"].min(0) + p["verts"].max(0)) * 0.5
        name = "%s_%02d" % (ob.name, i + 1)
        me = _mesh_from_arrays(name, p["verts"] - c, p["tris"])
        o = bpy.data.objects.new(name, me)
        o.location = c
        coll.objects.link(o)
        lab = p["label"]
        rgba = tuple(float(x) for x in (pal[lab] if lab < len(pal) else spare[lab]))
        me.materials.append(_piece_material("VC_%s_%02d" % (ob.name, i + 1), rgba))
        o.color = rgba
        o[PROP_SRC] = ob.name
        o[PROP_HOME] = [float(x) for x in c]
        o[PROP_DIR] = [float(x) for x in (c - mid)]
        o[PROP_CAPS] = json.dumps([
            dict(n=[float(x) for x in cp["normal"]], a=float(cp["area"]),
                 flat=bool(cp["flat"]), peg=bool(cp["peg"])) for cp in p["caps"]])
        o["vc_open_edges"] = int(p["open_edges"])
        bits = int(partsplit.components(
            len(p["tris"]), partsplit.adjacency(p["tris"], len(p["verts"]))[0]).max()) + 1
        if bits > 1:
            loose.append((i + 1, bits))
        made.append(o)
    for j, pin in enumerate(res["pins"]):
        v, t = partsplit.make_pin(pin)
        c = np.asarray(pin["center"], dtype=np.float64)
        name = "%s_pin%02d" % (ob.name, j + 1)
        me = _mesh_from_arrays(name, v - c, t)
        o = bpy.data.objects.new(name, me)
        o.location = c
        coll.objects.link(o)
        me.materials.append(_piece_material("VC_pin", (0.85, 0.85, 0.85, 1.0)))
        o.color = (0.85, 0.85, 0.85, 1.0)
        o[PROP_SRC] = ob.name
        o[PROP_HOME] = [float(x) for x in c]
        o[PROP_DIR] = [float(x) for x in (c - mid) * 1.0]
        o[PROP_CAPS] = json.dumps([dict(n=[float(x) for x in -np.asarray(pin["axis"])],
                                        a=1.0, flat=True, peg=False)])
        o["vc_pin"] = True
        made.append(o)
    ob.hide_set(True)
    ob.hide_render = True
    n_peg = sum(1 for s in res["seams"] if s["connector"] != "NONE")
    n_leak = sum(1 for p in res["parts"] if p["open_edges"])
    lines = ["%d pieces, %d connector%s." % (len(res["parts"]), n_peg,
                                             "" if n_peg == 1 else "s")]
    if res["pins"]:
        lines[0] += " %d loose pins." % len(res["pins"])
    if scene.vibecut_as_connector == 'BALL' and n_peg:
        lines[0] = "%d pieces, %d ball joint%s." % (len(res["parts"]), n_peg,
                                                    "" if n_peg == 1 else "s")
        lines.append("Push each ball into its socket: it snaps in and the piece can "
                     "turn. Too tight after printing: raise Gap or lower Snap.")
    if scene.vibecut_as_connector == 'MAGNET' and n_peg:
        lines[0] += " You need %d magnets (%g x %g mm)." % (
            2 * n_peg, scene.vibecut_as_magnet_d, scene.vibecut_as_magnet_h)
    if res["parts"]:
        unit = mm_per_unit(scene)
        dims = max((sorted(((p["verts"].max(0) - p["verts"].min(0)) * unit).tolist(),
                           reverse=True) for p in res["parts"]), key=lambda d: d[0])
        lines.append("Biggest piece: %.0f x %.0f x %.0f mm." % tuple(dims))
        if dims[0] > 400.0:
            lines.append("That is bigger than a printer's bed. If the model is not yet the size "
                         "you will print, scale it first (Tools > Print & Articulation > Scale "
                         "to Size) and cut again: pegs and gaps are made in mm.")
    if n_leak == 0:
        lines.append("Every piece is closed (watertight).")
    if method == 'SOLID':
        unit = mm_per_unit(scene)
        lines.append("Clean Cut: every piece was built again from a solid copy of the model "
                     "on a %.2f mm grid; detail finer than that is smoothed."
                     % (res["grid"]["voxel"] * unit))
    why = {}
    for s in res["seams"]:
        if s["connector"] == "NONE" and s.get("skipped"):
            why[s["skipped"]] = why.get(s["skipped"], 0) + 1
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
    if "too fine for the grid" in why:
        lines.append("(Too fine for the grid: set Detail to Fine, or scale the model to the "
                     "size you will print.)")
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
    return made, "\n".join(lines)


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


def piece_arrays(o, scene, lay_flat):
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n, 3).astype(np.float64)
    me.calc_loop_triangles()
    m = len(me.loop_triangles)
    tri = np.empty(m * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(m, 3)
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
    return source_of(ctx.active_object)


def _status(scene, text):
    scene.vibecut_as_status = text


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
                        "(Tools > Reduce Faces)." % (format(len(tri), ","), format(MAX_FACES, ",")))
            return {'CANCELLED'}
        self._ob_name = ob.name
        self._n_poly = len(ob.data.polygons)
        self._tp = tp
        self._t0 = time.time()
        _status(ctx.scene, "")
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
        n = apply_count(ob, scene.vibecut_as_count)
        show_colors(ctx, 'VERTEX')
        leaves = len(res["area"])
        text = ("Found the parts (%.0f s). Showing %d: move the Parts slider for more "
                "or fewer." % (time.time() - self._t0, n))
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
    n = apply_count(ob, self.vibecut_as_count)
    if n:
        _status(self, "Showing %d parts." % n)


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
        n = apply_count(ob, ctx.scene.vibecut_as_count)
        _status(ctx.scene, "Showing %d parts." % n)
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
                _status(ctx.scene, "Divided. Now %d parts." % n_parts(ob))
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
        bpy.ops.object.mode_set(mode='EDIT')
        show_colors(ctx, 'VERTEX')
        _status(ctx.scene, "New part from the selection. Now %d parts." % n_now)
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


class VIBECUT_OT_as_cut(bpy.types.Operator):
    """Cut the model into separate closed pieces along the part colours,
    with a peg and socket on each cut. The original model is kept (hidden)"""
    bl_idname = "vibecut.as_cut"
    bl_label = "Cut into Pieces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, ctx):
        ob = _target(ctx)
        return ob is not None and ob.type == 'MESH' and ctx.mode == 'OBJECT'

    def execute(self, ctx):
        ob = _target(ctx)
        wm = ctx.window_manager
        wm.progress_begin(0, 100)
        t0 = time.time()
        try:
            made, text = cut_model(ctx, ob, lambda f, t: wm.progress_update(int(f * 100)))
        except Exception as e:
            wm.progress_end()
            _status(ctx.scene, "Cutting failed: %s" % e)
            self.report({'ERROR'}, "Cutting failed: %s" % e)
            return {'CANCELLED'}
        wm.progress_end()
        if not made:
            self.report({'ERROR'}, text)
            _status(ctx.scene, text)
            return {'CANCELLED'}
        _Guard.on = True
        try:
            ctx.scene.vibecut_as_explode = 0.0
        finally:
            _Guard.on = False
        for o in ctx.view_layer.objects:
            o.select_set(False)
        for o in made:
            o.select_set(True)
        ctx.view_layer.objects.active = made[0]
        show_colors(ctx, 'MATERIAL')
        _status(ctx.scene, text + "\n(%.0f s)" % (time.time() - t0))
        self.report({'INFO'}, text.splitlines()[0])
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
        _status(scene, "Saved %d STL files to\n%s\nBiggest piece: %.0f mm." % (len(out), folder, big))
        self.report({'INFO'}, "Saved %d STL files to %s" % (len(out), folder))
        return {'FINISHED'}


def _wrap(layout, text, width=38, icon='NONE'):
    first = True
    for para in text.split("\n"):
        words, line = para.split(), ""
        for w in words:
            if len(line) + len(w) + 1 > width and line:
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
    bl_category = "VibeCut"

    def draw_header(self, ctx):
        self.layout.label(icon='MOD_EXPLODE')

    def draw(self, ctx):
        L = self.layout
        S = ctx.scene
        wm = ctx.window_manager
        ob = _target(ctx)
        busy = wm.vibecut_as_busy
        if ob is None:
            L.label(text="Select a model.", icon='INFO')
            return
        me = ob.data
        tree_ok = has_tree(me)
        has_parts = me.attributes.get(ATTR_PART) is not None
        pieces = pieces_collection(ob.name)
        is_edit = ctx.mode == 'EDIT_MESH'

        row = L.row()
        row.label(text=ob.name, icon='MESH_DATA')
        row.label(text="%s faces" % format(len(me.polygons), ","))

        box = L.box()
        box.label(text="1  Find the Parts", icon='VIEWZOOM')
        if busy:
            col = box.column()
            col.progress(factor=wm.vibecut_as_progress, text=wm.vibecut_as_msg or "Working")
            col.label(text="Esc stops it.", icon='INFO')
        else:
            col = box.column(align=True)
            col.enabled = not is_edit and pieces is None
            r = col.row(align=True)
            r.scale_y = 1.3
            r.operator("vibecut.as_scan", icon='VIEWZOOM',
                       text="Find Parts" if not tree_ok else "Find Parts Again")
        if tree_ok and not busy:
            col = box.column(align=True)
            col.enabled = not is_edit and pieces is None
            r = col.row(align=True)
            r.prop(S, "vibecut_as_count", slider=True)
            r.operator("vibecut.as_natural", text="", icon='SOLO_ON')
        if has_parts and not busy:
            col = box.column(align=True)
            col.enabled = not is_edit and pieces is None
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
            col.operator("vibecut.as_colors", icon='COLOR')
        col = box.column(align=True)
        if is_edit:
            col.operator("vibecut.as_from_selection", icon='RESTRICT_SELECT_OFF')
        elif not busy:
            sub = col.column(align=True)
            if len(ob.material_slots) > 1:
                sub.operator("vibecut.as_from_materials", icon='MATERIAL')
            if has_parts and pieces is None:
                _wrap(sub, "By hand: Tab into Edit Mode, select faces, then "
                           "Selection -> New Part.")

        box = L.box()
        box.label(text="2  Cut", icon='SCULPTMODE_HLT')
        col = box.column(align=True)
        col.enabled = has_parts and not is_edit and not busy
        col.prop(S, "vibecut_as_connector", text="Join with")
        if S.vibecut_as_connector == 'BALL':
            col.prop(S, "vibecut_as_peg_fill", text="Ball Size", slider=True)
            col.prop(S, "vibecut_as_peg_max", text="Biggest Ball (mm)")
            col.prop(S, "vibecut_as_clearance", text="Gap around Ball (mm)")
            col.prop(S, "vibecut_as_ball_snap", slider=True)
            col.prop(S, "vibecut_as_peg_side", text="Ball on")
        elif S.vibecut_as_connector == 'MAGNET':
            col.prop(S, "vibecut_as_magnet_d")
            col.prop(S, "vibecut_as_magnet_h")
            col.prop(S, "vibecut_as_clearance")
        elif S.vibecut_as_connector != 'NONE':
            col.prop(S, "vibecut_as_peg_shape", text="Shape")
            col.prop(S, "vibecut_as_peg_fill", slider=True)
            col.prop(S, "vibecut_as_peg_max")
            if S.vibecut_as_connector != 'STUD':
                col.prop(S, "vibecut_as_peg_len")
            col.prop(S, "vibecut_as_clearance")
            if S.vibecut_as_connector != 'DOWEL':
                col.prop(S, "vibecut_as_peg_side", text="Peg on")
        col.separator()
        col.prop(S, "vibecut_as_fit_gap")
        col.prop(S, "vibecut_as_relief")
        col.separator()
        col.prop(S, "vibecut_as_method", text="Cut Style")
        if S.vibecut_as_method == 'SOLID':
            if partsolid.available():
                col.prop(S, "vibecut_as_detail", text="Detail")
            else:
                _wrap(col, "This Blender has no OpenVDB for Python: Keep the Mesh is used.")
        else:
            col.prop(S, "vibecut_as_flat")
        r = col.row()
        r.scale_y = 1.4
        r.operator("vibecut.as_cut", icon='MOD_EXPLODE',
                   text="Cut into Pieces" if pieces is None else "Cut Again")

        if pieces is not None:
            box = L.box()
            box.label(text="3  Look and Export", icon='EXPORT')
            col = box.column(align=True)
            col.prop(S, "vibecut_as_explode", slider=True)
            if hasattr(bpy.types, "VIBECUT_OT_print_layout"):
                col.separator()
                r = col.row(align=True)
                r.operator("vibecut.print_layout", icon='MOD_ARRAY').collection = pieces.name
                r.operator("vibecut.print_layout_back", text="Back", icon='LOOP_BACK')
            col.separator()
            col.prop(S, "vibecut_as_export_dir", text="")
            col.prop(S, "vibecut_as_lay_flat")
            r = col.row()
            r.scale_y = 1.3
            r.operator("vibecut.as_export", icon='EXPORT')
            col.operator("vibecut.as_reset", icon='LOOP_BACK')

        if S.vibecut_as_status:
            box = L.box()
            _wrap(box.column(align=True), S.vibecut_as_status, icon='INFO')


_classes = (
    VIBECUT_OT_as_scan,
    VIBECUT_OT_as_natural,
    VIBECUT_OT_as_colors,
    VIBECUT_OT_as_pick,
    VIBECUT_OT_as_from_selection,
    VIBECUT_OT_as_from_materials,
    VIBECUT_OT_as_cut,
    VIBECUT_OT_as_reset,
    VIBECUT_OT_as_export,
    VIBECUT_PT_autosplit,
)

_SCENE_PROPS = ("count", "connector", "peg_shape", "peg_side", "peg_fill", "peg_max", "peg_len",
                "clearance", "magnet_d", "magnet_h", "ball_snap", "fit_gap", "relief", "flat", "method", "detail", "explode", "export_dir", "lay_flat", "status")
_WM_PROPS = ("busy", "progress", "msg", "pick", "stop")


def register_props():
    S = bpy.types.Scene
    W = bpy.types.WindowManager
    S.vibecut_as_count = bpy.props.IntProperty(
        name="Parts", default=8, min=2, max=500, soft_max=120, update=_on_count,
        description="How many parts to show. Fewer = neighbours join up, weakest "
                    "border first. Moving this starts over from the scan (parts "
                    "combined or divided by hand are lost)")
    S.vibecut_as_connector = bpy.props.EnumProperty(
        name="Join with", default='PEG',
        items=[('PEG', "Peg and Socket", "A peg grows out of the smaller piece, "
                                         "the bigger piece gets the matching hole"),
               ('STUD', "Stud", "A short peg (half as long as it is thick): just "
                                "enough to locate the piece, easy to print"),
               ('DOWEL', "Loose Pins", "Both pieces get a hole and a separate pin "
                                       "joins them. Both cut faces stay flat: best "
                                       "for printing with the cut face on the bed"),
               ('BALL', "Ball Joint", "A ball grows out of the smaller piece and "
                                      "snaps into a round socket in the bigger one: "
                                      "the piece stays on and can turn"),
               ('MAGNET', "Magnets", "Both pieces get a round pocket for one "
                                     "magnet each: the pieces snap together and "
                                     "come apart again"),
               ('NONE', "Nothing (glue)", "Flat cut faces only")])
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
                "The model is turned into a solid, the solid is divided along the part "
                "colours with smooth cuts (like soap films between the parts), and every "
                "piece is built again from it. Pieces are always closed, never overlap, "
                "and the gap between them is the same everywhere. Detail finer than the "
                "grid (about 0.1 - 0.4 mm) is smoothed"),
               ('SKIN', "Keep the Mesh",
                "Every triangle of the model stays as it is; each cut is closed with a "
                "face made from its border. Sharp detail is kept, but where parts lock "
                "into each other (hands holding something) the cut faces are rough")])
    S.vibecut_as_detail = bpy.props.EnumProperty(
        name="Detail", default='NORMAL',
        description="Clean Cut: how fine the grid is that the pieces are built from",
        items=[('FAST', "Fast", "256 steps along the model's longest side"),
               ('NORMAL', "Normal", "384 steps: 0.13 mm on a 50 mm model, 0.4 mm on a 150 mm one"),
               ('FINE', "Fine", "512 steps: sharper, about three times slower, needs "
                                "8 GB of free memory")])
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
