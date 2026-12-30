import bpy, json, os, sys, time
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "vibecut")
sys.path[:0] = [HERE, PKG if os.path.exists(os.path.join(PKG, "wiggle.py")) else HERE]
import tools as tl
import wiggle as wg

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(args) < 2:
    sys.exit("usage: ... -- model.stl|cow|snake out_folder [joints=3] [bend=15]")
out = os.path.abspath(args[1])
opt = dict(a.split("=", 1) for a in args[2:] if "=" in a)
os.makedirs(out, exist_ok=True)
tl.register_props(); tl.register(); wg.register_props(); wg.register()
S = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
if args[0] in ("cow", "snake"):
    import wiggle_cases
    ob = getattr(wiggle_cases, args[0])()
else:
    bpy.ops.wm.stl_import(filepath=os.path.abspath(args[0]))
    ob = bpy.context.view_layer.objects.active
if float(opt.get("size", 0)):
    ob.scale *= float(opt["size"]) / max(ob.dimensions)
    bpy.context.view_layer.update()
if float(opt.get("flat", 0)):
    tl.flat_bottom(ob, float(opt["flat"]))
S.vibecut_wg_bend = float(opt.get("bend", 15))
S.vibecut_wg_clear = float(opt.get("clear", 0.4))
S.vibecut_wg_widest = float(opt.get("widest", 5))
S.vibecut_wg_shape = 'VEE' if opt.get("slice") == "vee" else 'STRAIGHT'


def picture(name, show, see_through=False):
    S.render.engine = 'BLENDER_WORKBENCH'
    S.render.resolution_x, S.render.resolution_y = 1600, 900
    sh = S.display.shading
    sh.light, sh.color_type, sh.show_cavity = 'STUDIO', 'OBJECT', True
    sh.show_xray, sh.xray_alpha = see_through, 0.35
    for o in S.objects:
        o.hide_render = o not in show
    pts = np.array([o.matrix_world @ Vector(c) for o in show for c in o.bound_box])
    cam = bpy.data.objects.get("cam") or bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    if cam.name not in S.collection.objects:
        S.collection.objects.link(cam)
    S.camera = cam
    view = Vector((0.35, -1.0, 0.9)).normalized()
    cam.rotation_euler = view.to_track_quat('Z', 'Y').to_euler()
    cam.data.type, cam.data.clip_end = 'ORTHO', 1e5
    bpy.context.view_layer.update()
    R = np.array(cam.matrix_world.to_3x3())
    q = pts @ R
    size = (q.max(0) - q.min(0))[:2]
    cam.location = Vector(R @ np.r_[(q.min(0) + q.max(0))[:2] * 0.5, 0.0]) + view * 3000
    cam.data.ortho_scale = 1.08 * max(size[0], size[1] * 16 / 9)
    S.render.filepath = os.path.join(out, name)
    bpy.ops.render.render(write_still=True)


t0 = time.time()
obs, asked = wg.place(ob, S, int(opt.get("joints", 0)))
t1 = time.time()
print("WIGGLE", " | ".join(wg.placed_text(wg._seen["model"], obs, asked, S)))
if not obs:
    sys.exit(1)
picture("joints.png", [ob] + obs, True)
t2 = time.time()
made, rep = wg.cut(ob, S)
t3 = time.time()
for m in (ob, made):
    m.color = (0.8, 0.8, 0.84, 1)
picture("cut.png", [made])
wg.try_it(ob, S, 1.0)
pre = wg.preview_of(ob)
pre.color = made.color
picture("bent.png", [pre])
wg.try_it(ob, S, 0.0)
file = tl.export_stls([made], out, S, True, False)[0]["file"]
json.dump(dict(rep, file=os.path.basename(file), triangles=len(ob.data.polygons), place_seconds=round(t1 - t0, 1),
               cut_seconds=round(t3 - t2, 1), status=wg.cut_text(rep)),
          open(os.path.join(out, "result.json"), "w"), indent=1)
print("WIGGLE placed in %.1f s, cut in %.1f s: %s" % (t1 - t0, t3 - t2, " ".join(wg.cut_text(rep))))
