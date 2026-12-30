import importlib.util
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "vibecut")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


asp = _load("vibecut_autosplit_example", os.path.join(PKG, "autosplit.py"))

VIEWS = [(0.5, -1, 0.3), (-0.6, -1, 0.3), (0.6, 1, 0.35), (-0.5, 1, 0.35)]


def _setup_render(res):
    S = bpy.context.scene
    S.render.engine = 'BLENDER_WORKBENCH'
    S.render.resolution_x = S.render.resolution_y = res
    S.render.film_transparent = False
    S.display.shading.light = 'STUDIO'
    S.display.shading.show_cavity = True
    S.display.shading.cavity_type = 'BOTH'
    S.display.shading.show_shadows = False
    S.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new("w") if S.world is None else S.world
    S.world = w
    cam = bpy.data.objects.get("vc_cam")
    if cam is None:
        cam = bpy.data.objects.new("vc_cam", bpy.data.cameras.new("vc_cam"))
        S.collection.objects.link(cam)
    cam.data.type = 'ORTHO'
    S.camera = cam
    return cam


def _bounds(objs):
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for o in objs:
        for c in o.bound_box:
            p = np.array(o.matrix_world @ Vector(c))
            lo, hi = np.minimum(lo, p), np.maximum(hi, p)
    return lo, hi


def shots(path, objs, color_type, res=900):
    cam = _setup_render(res)
    S = bpy.context.scene
    bpy.context.view_layer.update()
    S.display.shading.color_type = color_type
    lo, hi = _bounds(objs)
    mid, span = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    cam.data.ortho_scale = span * 1.02
    cam.data.clip_start, cam.data.clip_end = span * 0.01, span * 6
    tiles = []
    for i, v in enumerate(VIEWS):
        d = Vector(v).normalized()
        cam.location = Vector(mid) + d * span * 2
        cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
        tile = os.path.abspath(path + "_%d.png" % i)
        S.render.filepath = tile
        bpy.ops.render.render(write_still=True)
        tiles.append(tile)
    imgs = [bpy.data.images.load(t) for t in tiles]
    px = [np.array(im.pixels[:], dtype=np.float32).reshape(res, res, 4) for im in imgs]
    sheet = np.concatenate([np.concatenate(px[2:4], 1), np.concatenate(px[0:2], 1)], 0)
    out = bpy.data.images.new("sheet", res * 2, res * 2)
    out.pixels.foreach_set(sheet.ravel())
    out.filepath_raw = os.path.abspath(path + ".png")
    out.file_format = 'PNG'
    out.save()
    for im in imgs + [out]:
        bpy.data.images.remove(im)
    for t in tiles:
        os.remove(t)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    stl, out = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    os.makedirs(out, exist_ok=True)
    rest = argv[2:]
    count = int(rest[0]) if rest and rest[0].isdigit() else 0
    opt = dict(x.split("=", 1) for x in rest if "=" in x)
    asp.register_props()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.wm.stl_import(filepath=stl)
    ob = bpy.context.selected_objects[0]
    ob.name = os.path.splitext(os.path.basename(stl))[0].replace(" ", "_")
    bpy.context.view_layer.objects.active = ob
    S = bpy.context.scene
    if opt.get("size"):
        k = float(opt["size"]) / max(ob.dimensions)
        ob.data.transform(ob.matrix_world)
        ob.matrix_world.identity()
        ob.data.transform(__import__("mathutils").Matrix.Scale(k, 4))
        ob.data.update()
        bpy.context.view_layer.update()
    result = {"model": ob.name, "faces": len(ob.data.polygons),
              "size_mm": [round(x, 1) for x in ob.dimensions]}

    t0 = time.time()
    suggest = asp.scan_blocking(ob)
    tree = asp.load_tree(ob.data)
    result.update(scan_seconds=round(time.time() - t0, 1), cells=int(tree["n"]),
                  suggest=int(suggest), bodies=int(tree["shells"]))
    print("SCAN %s" % json.dumps(result), flush=True)

    count = count or suggest
    S.vibecut_as_least = float(opt.get("least", S.vibecut_as_least))
    extra = [int(x) for x in opt.get("counts", "").split(",") if x]
    for k in extra + [count]:
        n, joined = asp.show_parts(ob, S, k)
        shots(os.path.join(out, "parts_%03d" % n), [ob], 'VERTEX')
    result.update(parts=n, small_spots_joined=joined)

    if opt.get("cut", "1") != "0" and n > 1:
        S.vibecut_as_connector = opt.get("connector", "PEG")
        S.vibecut_as_method = opt.get("method", S.vibecut_as_method)
        S.vibecut_as_fit_gap = float(opt.get("gap", S.vibecut_as_fit_gap))
        S.vibecut_as_feet = opt.get("feet", "1") != "0"
        S.vibecut_as_relief = float(opt.get("trim", S.vibecut_as_relief))
        result.update(method=asp.cut_method(S))
        t0 = time.time()
        made, text = asp.cut_model(bpy.context, ob)
        pieces = [o for o in made if not o.get("vc_pin")]
        result.update(cut_seconds=round(time.time() - t0, 1), short_text=asp.short_text(S, asp.LAST["res"]), text=text,
                      pieces=len(pieces), pins=len(made) - len(pieces),
                      open_pieces=sum(1 for o in pieces if o.get("vc_open_edges", 0)))
        print("CUT %s" % json.dumps(result), flush=True)
        shots(os.path.join(out, "pieces"), made, 'MATERIAL')
        S.vibecut_as_explode = float(opt.get("explode", 0.6))
        bpy.context.view_layer.update()
        shots(os.path.join(out, "exploded"), made, 'MATERIAL')
        S.vibecut_as_explode = 0.0
        files = asp.export_pieces(S, ob.name, out, True)
        result["stl_files"] = len(files)
        result["biggest_mm"] = round(max(max(f["size"]) for f in files), 1)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    if opt.get("save") == "1":
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, ob.name + "_split.blend"))
    print("RESULT %s" % json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
