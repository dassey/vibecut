import os
import threading
import time

import bpy
import numpy as np


def _load_sibling(name):
    if __package__:
        return __import__(__package__ + "." + name, fromlist=[name])
    import importlib.util as _ilu
    import sys as _sys
    if name in _sys.modules:
        return _sys.modules[name]
    spec = _ilu.spec_from_file_location(
        name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    mod = _ilu.module_from_spec(spec)
    _sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


finshape = _load_sibling("finshape")
tools = _load_sibling("tools")

COLL = "VibeCut Fins"
MATERIAL = "VibeCut Fins"
COLOUR = (0.95, 0.42, 0.05, 1.0)


class Stopped(Exception):
    pass


def options(scene):
    return dict(layer=scene.vibecut_fin_layer, angle=scene.vibecut_fin_angle,
                nub_step=scene.vibecut_fin_grip, on_model=scene.vibecut_fin_on_model)


def read_piece(ob, scene, dg):
    co, tri = tools.world_triangles(ob, dg)
    if not len(tri):
        return None
    mm = tools.mm_per_unit(scene)
    V = co * mm
    lo, hi = V.min(0), V.max(0)
    at = np.array([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2]])
    if tools._volume(V, tri) < 0:
        tri = tri[:, ::-1].copy()
    holes = _open_length(V, tools._welded(V, tri)[0], tri) > 0.25 * float(np.linalg.norm(hi - lo))
    return dict(name=ob.name, V=V - at, T=tri, at=at, holes=holes)


def _open_length(V, tri, own):
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    f = np.concatenate([own[:, [0, 1]], own[:, [1, 2]], own[:, [2, 0]]])
    e.sort(axis=1)
    _u, first, count = np.unique(e, axis=0, return_index=True, return_counts=True)
    f = f[first[count % 2 == 1]]
    return float(np.linalg.norm(V[f[:, 0]] - V[f[:, 1]], axis=1).sum())


def _collection(scene):
    coll = bpy.data.collections.get(COLL)
    if coll is None:
        coll = bpy.data.collections.new(COLL)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    return coll


def _material():
    mat = bpy.data.materials.get(MATERIAL)
    if mat is None:
        mat = bpy.data.materials.new(MATERIAL)
        mat.diffuse_color = COLOUR
    return mat


def hang(ob, item, res, scene):
    tools.drop_fins([ob])
    if not len(res["T"]):
        return None
    mm = tools.mm_per_unit(scene)
    mw = np.array(ob.matrix_world, dtype=np.float64)
    inv = np.linalg.inv(mw)
    P = (res["V"] + item["at"]) / mm
    P = P @ inv[:3, :3].T + inv[:3, 3]
    T = res["T"]
    if np.linalg.det(mw[:3, :3]) < 0:
        T = T[:, ::-1]
    me = bpy.data.meshes.new(ob.name + " fins")
    me.from_pydata(P.tolist(), [], T.tolist())
    me.materials.append(_material())
    me.update()
    fin = bpy.data.objects.new(ob.name + " fins", me)
    fin[tools.FIN_PROP] = ob.name
    fin[tools.FIN_DOWN] = [float(x) for x in tools.local_down(ob)]
    fin.color = COLOUR
    _collection(scene).objects.link(fin)
    fin.parent = ob
    return fin


class FinJob:

    def __init__(self, items, opts, thread=True):
        self.items, self.opts = items, opts
        self.done, self.taken = [], 0
        self.stop = False
        self.error = None
        self.progress, self.text = 0.0, "Starting"
        self._size = np.array([len(it["T"]) + 20000.0 for it in items])
        self._t = threading.Thread(target=self._run, daemon=True) if thread else None
        if self._t is not None:
            self._t.start()
        else:
            self._run()

    def _run(self):
        try:
            whole = float(self._size.sum())
            for i, it in enumerate(self.items):
                self.text = "Fins: piece %d of %d" % (i + 1, len(self.items))
                self.progress = float(self._size[:i].sum()) / whole
                self.done.append(finshape.build(it["V"], it["T"], self.opts, self._say))
                self._say()
        except Stopped:
            pass
        except Exception as e:
            self.error = "Fins failed on %s: %s" % (it["name"], e)

    def _say(self, *_a):
        if self.stop:
            raise Stopped()

    def running(self):
        return self._t is not None and self._t.is_alive()

    def finish(self):
        if self._t is not None:
            self._t.join()


def targets(ctx, collection=""):
    return tools.layout_candidates(ctx, collection)


def pack_again(objects, scene):
    laid = [o for o in objects if o.get(tools.LAYOUT_PROP) is not None]
    if not laid:
        return None
    laid = [o for o in scene.objects if o.type == 'MESH' and o.get(tools.LAYOUT_PROP) is not None]
    p = scene.vibecut_tools
    return tools.print_layout(sorted(laid, key=lambda o: o.name), scene, (p.bed_x, p.bed_y),
                              p.layout_gap, turn=False)


def stands_on(item, res):
    area = 0.0
    for V, T, up in ((item["V"], item["T"], 0.2), (res["V"], res["T"], 1e-3)):
        if len(T):
            v = V[T]
            n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]) * 0.5
            area += float(-n[(v[:, :, 2].max(1) < up) & (n[:, 2] < 0), 2].sum())
    return area


def report_lines(scene, items, results, rep, collection):
    n_fins = sum(r["fins"] for r in results)
    got = sum(1 for r in results if r["fins"])
    if not n_fins:
        lines = ["No fins needed: nothing hangs in the air."]
    else:
        lines = ["%d fin%s on %d of %d piece%s." % (n_fins, "" if n_fins == 1 else "s", got, len(items),
                                                    "" if len(items) == 1 else "s"),
                 "They are saved with the piece. In your slicer turn supports OFF and print with "
                 "%.2g mm layers. Afterwards wiggle each fin and it snaps off." % scene.vibecut_fin_layer]
    air = [(it["name"], len(r["air"])) for it, r in zip(items, results) if len(r["air"])]
    if air:
        lines.append("Small spots no fin could reach, look at them in the slicer: %s%s" % (
            ", ".join("%s (%d)" % a for a in air[:4]), " ..." if len(air) > 4 else ""))
    roll = [it["name"] for it, r in zip(items, results)
            if stands_on(it, r) < (float(it["V"][:, 2].max()) / 8.0) ** 2]
    if roll:
        lines.append("Little of these touches the bed, so give them a brim in the slicer: %s%s" % (
            ", ".join(roll[:4]), " ..." if len(roll) > 4 else ""))
    holes = [it["name"] for it, r in zip(items, results) if it["holes"]]
    if holes:
        lines.append("Not watertight, so check these fins: %s%s" % (
            ", ".join(holes[:4]), " ..." if len(holes) > 4 else ""))
    if rep and rep["too_big"]:
        lines.append("Too big for the bed with fins: %s" % ", ".join(rep["too_big"][:4]))
    if n_fins:
        lines.append("Bambu Studio may warn about floating regions. That is the small gap that lets "
                     "the fins come off.")
    lines.append("Next: Export STLs." if collection else "Next: Export Each Piece as STL.")
    return lines


def say(ctx, lines, collection):
    if collection and hasattr(ctx.scene, "vibecut_as_status"):
        ctx.scene.vibecut_as_status = "\n".join(lines)
        ctx.scene.vibecut_as_details = ""
    else:
        tools._set_status(ctx, lines)


def add_fins(ctx, objects, collection=""):
    scene = ctx.scene
    ctx.view_layer.update()
    dg = ctx.evaluated_depsgraph_get()
    items = [it for it in (read_piece(o, scene, dg) for o in objects) if it]
    job = FinJob(items, options(scene), thread=False)
    if job.error:
        raise RuntimeError(job.error)
    for it, r in zip(items, job.done):
        hang(bpy.data.objects[it["name"]], it, r, scene)
    ctx.view_layer.update()
    rep = pack_again(objects, scene)
    return items, job.done, report_lines(scene, items, job.done, rep, collection)


def _redraw(ctx):
    for win in ctx.window_manager.windows:
        for area in win.screen.areas:
            area.tag_redraw()


def _solid_colours(ctx):
    for area in (ctx.screen.areas if ctx.screen else ()):
        if area.type == 'VIEW_3D' and area.spaces.active.shading.type == 'SOLID':
            area.spaces.active.shading.color_type = 'MATERIAL'


class VIBECUT_OT_fins_add(bpy.types.Operator):
    """Put thin walls under everything that hangs in the air. They stand a
    hair away from the piece, hold on by tiny dots and snap off after the
    print, so the slicer's own supports can stay off. Works on the pieces as
    they lie now, so lay them out first. Esc stops it"""
    bl_idname = "vibecut.fins_add"
    bl_label = "Add Fin Supports"
    bl_options = {'REGISTER', 'UNDO'}

    collection: bpy.props.StringProperty(default="", options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, ctx):
        return ctx.mode == 'OBJECT' and not ctx.window_manager.vibecut_fin_busy

    def execute(self, ctx):
        obs = targets(ctx, self.collection)
        if not obs:
            self.report({'WARNING'}, "No piece selected or visible")
            return {'CANCELLED'}
        try:
            _items, _res, lines = add_fins(ctx, obs, self.collection)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        say(ctx, lines, self.collection)
        self.report({'INFO'}, lines[0])
        return {'FINISHED'}

    def invoke(self, ctx, event):
        obs = targets(ctx, self.collection)
        if not obs:
            self.report({'WARNING'}, "No piece selected or visible")
            return {'CANCELLED'}
        scene, wm = ctx.scene, ctx.window_manager
        ctx.view_layer.update()
        dg = ctx.evaluated_depsgraph_get()
        self._items = [it for it in (read_piece(o, scene, dg) for o in obs) if it]
        self._names = [o.name for o in obs]
        self._t0 = time.time()
        tools.drop_fins(obs)
        self._job = FinJob(self._items, options(scene))
        wm.vibecut_fin_busy, wm.vibecut_fin_progress, wm.vibecut_fin_msg = True, 0.0, "Starting"
        _solid_colours(ctx)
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
        busy = job.running()
        wm.vibecut_fin_progress = max(0.0, min(1.0, job.progress))
        wm.vibecut_fin_msg = "Stopping" if job.stop else job.text
        t0 = time.time()
        while job.taken < len(job.done) and time.time() - t0 < 0.1 and not job.stop:
            it, r = self._items[job.taken], job.done[job.taken]
            ob = bpy.data.objects.get(it["name"])
            if ob is not None:
                hang(ob, it, r, ctx.scene)
            job.taken += 1
        _redraw(ctx)
        if busy or (job.taken < len(job.done) and not job.stop):
            return {'RUNNING_MODAL'}
        self._end(ctx)
        obs = [o for o in (bpy.data.objects.get(n) for n in self._names) if o is not None]
        if job.stop or job.error:
            tools.drop_fins(obs)
            text = job.error or "Stopped. No fins were added."
            say(ctx, [text], self.collection)
            self.report({'ERROR'} if job.error else {'WARNING'}, text)
            return {'CANCELLED'}
        ctx.view_layer.update()
        rep = pack_again(obs, ctx.scene)
        for o in obs if self.collection else ():
            o.select_set(False)
        tools.frame_objects(ctx, obs)
        lines = report_lines(ctx.scene, self._items, job.done, rep, self.collection)
        say(ctx, lines, self.collection)
        self.report({'INFO'}, "%s (%.0f s)" % (lines[0], time.time() - self._t0))
        return {'FINISHED'}

    def _end(self, ctx):
        self._job.finish()
        if self._timer is not None:
            ctx.window_manager.event_timer_remove(self._timer)
            self._timer = None
        ctx.window_manager.vibecut_fin_busy = False

    def cancel(self, ctx):
        self._job.stop = True
        self._end(ctx)


class VIBECUT_OT_fins_remove(bpy.types.Operator):
    """Take the fins off again. The pieces themselves are not changed"""
    bl_idname = "vibecut.fins_remove"
    bl_label = "Remove Fins"
    bl_options = {'REGISTER', 'UNDO'}

    collection: bpy.props.StringProperty(default="", options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, ctx):
        return ctx.mode == 'OBJECT' and not ctx.window_manager.vibecut_fin_busy

    def execute(self, ctx):
        obs = targets(ctx, self.collection)
        n = tools.drop_fins(obs)
        ctx.view_layer.update()
        pack_again(obs, ctx.scene)
        say(ctx, ["Fins removed from %d piece%s." % (n, "" if n == 1 else "s")], self.collection)
        return {'FINISHED'}


def draw(layout, ctx, collection=""):
    S, wm = ctx.scene, ctx.window_manager
    if wm.vibecut_fin_busy:
        col = layout.column()
        col.progress(factor=wm.vibecut_fin_progress, text=wm.vibecut_fin_msg or "Working")
        col.label(text="Esc stops it.")
        return False
    have = bpy.data.collections.get(COLL) is not None
    col = layout.column(align=True)
    r = col.row(align=True)
    r.scale_y = 1.2
    r.operator("vibecut.fins_add", text="Make the Fins Again" if have else "Add Fin Supports",
               icon='SNAP_PERPENDICULAR').collection = collection
    if have:
        r.operator("vibecut.fins_remove", text="", icon='X').collection = collection
    r = col.row()
    r.alignment = 'LEFT'
    r.prop(S, "vibecut_fin_more", emboss=False, icon='TRIA_DOWN' if S.vibecut_fin_more else 'TRIA_RIGHT')
    if S.vibecut_fin_more:
        col.prop(S, "vibecut_fin_layer")
        col.prop(S, "vibecut_fin_angle")
        col.prop(S, "vibecut_fin_grip")
        col.prop(S, "vibecut_fin_on_model")
    return True


_classes = (VIBECUT_OT_fins_add, VIBECUT_OT_fins_remove)


def register_props():
    S, W = bpy.types.Scene, bpy.types.WindowManager
    S.vibecut_fin_more = bpy.props.BoolProperty(name="Fin settings", default=False)
    S.vibecut_fin_layer = bpy.props.FloatProperty(
        name="Layer Height (mm)", default=0.2, min=0.08, max=0.4, precision=2, step=1,
        description="The layer height you print with. The fins stop one layer below the piece, which is "
                    "what lets them come off")
    S.vibecut_fin_angle = bpy.props.FloatProperty(
        name="Hold Up From (degrees)", default=60.0, min=35.0, max=80.0, precision=0, step=100,
        description="A side that leans out further than this, measured from upright, gets fins. "
                    "Lower = more fins")
    S.vibecut_fin_grip = bpy.props.FloatProperty(
        name="Grip Dots Every (mm)", default=6.0, min=0.0, max=30.0, precision=1, step=50,
        description="Tiny dots tie a fin to the piece so it cannot wobble. Closer = holds better, comes "
                    "off harder. 0 = no dots")
    S.vibecut_fin_on_model = bpy.props.BoolProperty(
        name="Fins May Stand on the Piece", default=True,
        description="Where a fin cannot reach the bed it may stand on the piece itself. This can leave "
                    "small marks")
    W.vibecut_fin_busy = bpy.props.BoolProperty(default=False)
    W.vibecut_fin_progress = bpy.props.FloatProperty(default=0.0, min=0.0, max=1.0)
    W.vibecut_fin_msg = bpy.props.StringProperty(default="")


def unregister_props():
    for n in ("more", "layer", "angle", "grip", "on_model"):
        delattr(bpy.types.Scene, "vibecut_fin_" + n)
    for n in ("busy", "progress", "msg"):
        delattr(bpy.types.WindowManager, "vibecut_fin_" + n)


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
