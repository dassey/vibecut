import bpy, glob, json, os, sys, time
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "vibecut")
sys.path.insert(0, PKG if os.path.exists(os.path.join(PKG, "fins.py")) else HERE)
import tools as tl
import fins as fn

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(args) < 2:
    sys.exit("usage: ... -- model.stl|folder out_folder [layer=0.2] [angle=60]")
src, out = os.path.abspath(args[0]), os.path.abspath(args[1])
opt = dict(a.split("=", 1) for a in args[2:] if "=" in a)
files = sorted(glob.glob(os.path.join(src, "*.stl"))) if os.path.isdir(src) else [src]
os.makedirs(out, exist_ok=True)
tl.register_props(); tl.register(); fn.register_props(); fn.register()
S = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
for f in files:
    bpy.ops.wm.stl_import(filepath=f)
pieces = [o for o in S.objects if o.type == 'MESH']
for o in pieces:
    o.select_set(False)
S.vibecut_fin_layer = float(opt.get("layer", 0.2))
S.vibecut_fin_angle = float(opt.get("angle", 60))
S.vibecut_fin_grip = float(opt.get("grip", 6))
S.vibecut_fin_on_model = opt.get("onpiece", "1") != "0"
p = S.vibecut_tools
p.bed_x, p.bed_y = (float(x) for x in opt.get("bedsize", "256x256").split("x"))
tl.print_layout(pieces, S, (p.bed_x, p.bed_y), p.layout_gap, turn=opt.get("layout", "1") != "0")


def picture(name):
    S.render.engine = 'BLENDER_WORKBENCH'
    S.render.resolution_x, S.render.resolution_y = 1800, 1100
    sh = S.display.shading
    sh.light, sh.color_type, sh.show_cavity = 'STUDIO', 'OBJECT', True
    for o in S.objects:
        if o.type == 'MESH':
            o.color = fn.COLOUR if o.get(tl.FIN_PROP) else (0.72, 0.74, 0.78, 1)
    bpy.context.view_layer.update()
    pts = np.array([o.matrix_world @ Vector(c) for o in S.objects if o.type == 'MESH' and len(o.data.polygons)
                    for c in o.bound_box])
    cam = bpy.data.objects.get("cam") or bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    if cam.name not in S.collection.objects:
        S.collection.objects.link(cam)
    S.camera = cam
    view = Vector((0.35, -1.0, 0.45)).normalized()
    cam.rotation_euler = view.to_track_quat('Z', 'Y').to_euler()
    cam.data.type, cam.data.clip_end = 'ORTHO', 1e5
    bpy.context.view_layer.update()
    R = np.array(cam.matrix_world.to_3x3())
    q = pts @ R
    mid = R @ np.r_[(q.min(0) + q.max(0))[:2] * 0.5, 0.0]
    size = (q.max(0) - q.min(0))[:2]
    cam.location = Vector(mid) + view * 3000
    cam.data.ortho_scale = 1.06 * max(size[0], size[1] * 1800 / 1100)
    S.render.filepath = os.path.join(out, name)
    bpy.ops.render.render(write_still=True)


t0 = time.time()
items, res, lines = fn.add_fins(bpy.context, pieces)
took = time.time() - t0
fins = [f for o in pieces for f in tl.fins_of(o)]
picture("after.png")
for f in fins:
    f.hide_render = True
picture("before.png")
made = tl.export_stls(pieces, out, S)
json.dump(dict(seconds=round(took, 1), status=lines, pieces=[
    dict(name=it["name"], fins=r["fins"], dots=r["nubs"], unreachable=len(r["air"]), on_piece=r["on_model"])
    for it, r in zip(items, res)], files=[os.path.basename(d["file"]) for d in made]),
    open(os.path.join(out, "result.json"), "w"), indent=1)
print("FINS", "%.1f s" % took, " | ".join(lines))
