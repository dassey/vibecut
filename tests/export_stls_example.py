import bpy, json, os, sys, time, importlib.util
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(HERE, "..", "vibecut", "tools.py")
if not os.path.exists(path):
    path = os.path.join(HERE, "tools.py")
spec = importlib.util.spec_from_file_location("vc_tools", path)
tl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tl)

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(args) < 2:
    sys.exit("usage: ... -- model|- out_folder [layout=1] [onbed=1] [bodies=1]")
model, out = args[0], os.path.abspath(args[1])
opt = dict(a.split("=", 1) for a in args[2:] if "=" in a)
on_bed = opt.get("onbed", "1") != "0"
bodies = opt.get("bodies", "1") != "0"
bed = tuple(float(x) for x in opt.get("bedsize", "256x256").split("x"))
os.makedirs(out, exist_ok=True)
S = bpy.context.scene

if model != "-":
    model = os.path.abspath(model)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    ext = os.path.splitext(model)[1].lower()
    if ext == ".stl":
        bpy.ops.wm.stl_import(filepath=model)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=model)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=model)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=model)
    else:
        sys.exit("cannot load " + model)
for o in bpy.context.view_layer.objects:
    o.select_set(False)


def picture(name, objs, beds=0):
    S.render.engine = 'BLENDER_WORKBENCH'
    S.render.resolution_x, S.render.resolution_y = 1600, 1000
    S.display.shading.light = 'STUDIO'
    S.display.shading.color_type = 'MATERIAL' if any(o.material_slots for o in objs) else 'RANDOM'
    S.display.shading.show_cavity = True
    S.view_settings.view_transform = 'Standard'
    cam = bpy.data.objects.get("vc_cam")
    if cam is None:
        cam = bpy.data.objects.new("vc_cam", bpy.data.cameras.new("vc_cam"))
        S.collection.objects.link(cam)
    cam.data.type = 'ORTHO'
    S.camera = cam
    mm = tl.mm_per_unit(S)
    plates = []
    for k in range(beds):
        me = bpy.data.meshes.new("plate")
        cx, bw, bh = k * (bed[0] + tl.LAYOUT_PLATE_SPACE) / mm, bed[0] / mm, bed[1] / mm
        z = -0.002 * bw
        me.from_pydata([(cx - bw / 2, -bh / 2, z), (cx + bw / 2, -bh / 2, z),
                        (cx + bw / 2, bh / 2, z), (cx - bw / 2, bh / 2, z)], [], [(0, 1, 2, 3)])
        mat = bpy.data.materials.new("plate")
        mat.diffuse_color = (0.25, 0.25, 0.27, 1.0)
        me.materials.append(mat)
        p = bpy.data.objects.new("plate", me)
        S.collection.objects.link(p)
        plates.append(p)
    bpy.context.view_layer.update()
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for o in list(objs):
        for c in o.bound_box:
            q = np.array(o.matrix_world @ Vector(c))
            lo, hi = np.minimum(lo, q), np.maximum(hi, q)
    mid, span = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    d = Vector((0.1, -0.45, 1.0)).normalized()
    cam.data.ortho_scale = span * 1.15
    cam.data.clip_start, cam.data.clip_end = span * 0.01, span * 6
    cam.location = Vector(mid) + d * span * 2
    cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    S.render.filepath = os.path.join(out, name)
    bpy.ops.render.render(write_still=True)
    for p in plates:
        me = p.data
        bpy.data.objects.remove(p)
        bpy.data.meshes.remove(me)


summary = dict(model=os.path.basename(model) if model != "-" else os.path.basename(bpy.data.filepath))
obs = tl.layout_candidates(bpy.context)
if opt.get("pictures", "1") != "0":
    picture("before.png", obs)
if opt.get("layout") == "1":
    t = time.time()
    rep = tl.print_layout(obs, S, bed, float(opt.get("gap", 5.0)), opt.get("turn", "1") != "0")
    summary["layout"] = dict(
        seconds=round(time.time() - t, 1), beds=rep["beds"], bed_mm=list(bed),
        too_big=rep["too_big"],
        turned=sum(1 for d in rep["pieces"] if d["turned"]),
        may_need_supports_or_brim=[d["name"] for d in rep["pieces"] if d["needs_help"]],
        pieces=[dict(name=d["name"], bed=d["bed"] + 1, turned=d["turned"],
                     size_mm=[round(x, 1) for x in d["size"]],
                     on_bed_mm2=round(d["contact"], 1),
                     overhang_share=round(d["overhang_share"], 3)) for d in rep["pieces"]])
    if opt.get("pictures", "1") != "0":
        picture("layout.png", obs, rep["beds"])
t = time.time()
res = tl.export_stls(tl.export_candidates(bpy.context), out, S, on_bed=on_bed, bodies=bodies)
summary.update(objects=len(obs), files=len(res), export_seconds=round(time.time() - t, 1),
               on_bed=on_bed, bodies=bodies,
               pieces=[dict(file=os.path.basename(d["file"]), size_mm=[round(x, 2) for x in d["size"]],
                            triangles=d["tris"], closed=d["open_edges"] == 0, note=d["note"])
                       for d in res])
with open(os.path.join(out, "result.json"), "w") as f:
    json.dump(summary, f, indent=1)
short = dict(summary, pieces=len(summary["pieces"]))
if "layout" in short:
    short["layout"] = dict(short["layout"], pieces=len(short["layout"]["pieces"]))
print("RESULT " + json.dumps(short))
