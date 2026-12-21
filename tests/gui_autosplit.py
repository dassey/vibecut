import os, sys, time, traceback, bpy, bmesh
from mathutils import Vector, Euler, Matrix
from bpy_extras.view3d_utils import location_3d_to_region_2d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vibecut
vibecut.register()
PF = vibecut.autosplit
bpy.context.preferences.view.show_splash = False
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT_DIR = os.path.join(HERE, "output")
os.makedirs(OUT_DIR, exist_ok=True)
bpy.context.preferences.filepaths.temporary_directory = OUT_DIR
log = open(os.path.join(OUT_DIR, "gui_autosplit.log"), "w", encoding="utf-8")
fails = []


def P(*a):
    print(*a, file=log, flush=True)


def check(cond, msg):
    P(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def env():
    wm = bpy.context.window_manager
    win = wm.windows[0]
    area = max((a for a in win.screen.areas if a.type == 'VIEW_3D'),
               key=lambda a: a.width * a.height)
    region = next(r for r in area.regions if r.type == 'WINDOW')
    return wm, win, area, region


def shot(name):
    wm, win, area, region = env()
    path = os.path.join(OUT_DIR, name)
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.screen.screenshot_area(filepath=path)
    P("picture", path)


def figure():
    bm = bmesh.new()

    def ball(c, r, sz=(1, 1, 1)):
        m = Matrix.Translation(c) @ Matrix.Diagonal((r * sz[0], r * sz[1], r * sz[2], 1))
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=1.0, matrix=m)

    ball((0, 0, 30), 14, (1, 0.8, 1.3))
    ball((0, 0, 58), 11)
    for s in (-1, 1):
        ball((s * 20, 0, 36), 5, (2.6, 1, 1))
        ball((s * 7, 0, 8), 5.5, (1, 1, 2.6))
    me = bpy.data.meshes.new("figure")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("figure", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    ob.data.remesh_voxel_size = 0.3
    bpy.ops.object.voxel_remesh()
    return ob


def open_tab(name="VibeCut"):
    wm, win, area, region = env()
    ui = next(r for r in area.regions if r.type == 'UI')
    x = ui.x + ui.width - 9
    for y in range(ui.y + ui.height - 30, ui.y + 20, -22):
        if ui.active_panel_category == name:
            break
        win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=x, y=y)
        win.event_simulate(type='LEFTMOUSE', value='PRESS', x=x, y=y)
        win.event_simulate(type='LEFTMOUSE', value='RELEASE', x=x, y=y)
        yield 0.15
    P("sidebar tab:", ui.active_panel_category)


def move(win, x, y):
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=x, y=y)


def click(win, x, y, button='LEFTMOUSE'):
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=x, y=y)
    win.event_simulate(type=button, value='PRESS', x=x, y=y)
    win.event_simulate(type=button, value='RELEASE', x=x, y=y)


def steps():
    wm, win, area, region = env()
    scene = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    with bpy.context.temp_override(window=win, area=area, region=region):
        if ARGS:
            bpy.ops.wm.stl_import(filepath=ARGS[0])
            ob = bpy.context.selected_objects[0]
            bpy.context.view_layer.objects.active = ob
        else:
            ob = figure()
    P("model:", ob.name, len(ob.data.polygons), "faces")
    corners = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    centre = sum(corners, Vector()) / 8.0
    size = max((c - centre).length for c in corners)
    space = area.spaces.active
    rv3d = space.region_3d
    space.show_region_ui = True
    space.shading.type = 'SOLID'
    rv3d.view_perspective = 'PERSP'
    rv3d.view_rotation = Euler((1.35, 0.0, 0.35)).to_quaternion()
    rv3d.view_location = centre
    rv3d.view_distance = size * 3.6
    space.clip_start = size / 500.0
    space.clip_end = max(1000.0, size * 40.0)
    yield 0.8
    yield from open_tab()
    yield 0.5
    shot("as_1_start.png")

    wm, win, area, region = env()
    with bpy.context.temp_override(window=win, area=area, region=region):
        r = bpy.ops.vibecut.as_scan('INVOKE_DEFAULT')
    check(r == {'RUNNING_MODAL'} and wm.vibecut_as_busy, "Scan starts as a modal job")
    t0 = time.time()
    seen, took_shot = 0.0, False
    while wm.vibecut_as_busy and time.time() - t0 < 150:
        seen = max(seen, wm.vibecut_as_progress)
        if not took_shot and wm.vibecut_as_progress > 0.05:
            shot("as_2_scanning.png")
            took_shot = True
        yield 0.1
    P("scan took %.1f s, status: %s" % (time.time() - t0, scene.vibecut_as_status))
    check(not wm.vibecut_as_busy, "Scan finishes")
    check(seen > 0.0, "progress bar moved (%.2f)" % seen)
    check(PF.get_face_attr(ob.data, PF.ATTR_CELL) is not None and PF.has_tree(ob.data),
          "scan result is stored on the model")
    n0 = PF.n_parts(ob)
    check(n0 >= 2, "parts are shown (%d)" % n0)
    check(space.shading.color_type == 'VERTEX', "view shows the part colours")

    scene.vibecut_as_count = 6
    yield 0.3
    check(PF.n_parts(ob) == 6, "slider at 6 shows 6 parts (%d)" % PF.n_parts(ob))
    yield 0.5
    shot("as_3_parts.png")

    wm, win, area, region = env()
    rv3d = area.spaces.active.region_3d
    pick = PF.VIBECUT_OT_as_pick
    spots = {}
    for gy in range(2, 19):
        for gx in range(2, 19):
            mx, my = region.width * gx // 20, region.height * gy // 20
            lab = pick._part_at(ob, region, rv3d, (mx, my))
            if lab is not None and lab not in spots:
                spots[lab] = (region.x + mx, region.y + my)
    t0 = time.time()
    for i in range(200):
        pick._part_at(ob, region, rv3d, (region.width // 2 + i % 7, region.height // 2))
    P("finding the part under the mouse: %.2f ms each" % ((time.time() - t0) * 5.0))
    P("parts under the view:", sorted(spots))
    check(len(spots) >= 2, "at least two parts can be clicked")
    labs = sorted(spots)
    with bpy.context.temp_override(window=win, area=area, region=region):
        r = bpy.ops.vibecut.as_pick('INVOKE_DEFAULT', mode='SPLIT')
    check(r == {'RUNNING_MODAL'} and wm.vibecut_as_pick == 'SPLIT', "Divide a Part starts")
    HL = PF.HL
    check(HL["index"] is not None and bool(bpy.app.driver_namespace.get(PF._HL_HANDLES)),
          "the highlight is ready when the tool starts")
    t0 = time.time()
    probe = PF.PartIndex(ob.data)
    probe.relabel(PF.get_face_attr(ob.data, PF.ATTR_PART))
    P("building the highlight index: %.2f s for %d faces" % (time.time() - t0, len(ob.data.polygons)))
    yield 0.3
    for lab in labs[:3]:
        t0 = time.time()
        move(win, *spots[lab])
        yield 0.25
        check(HL["hover"] == lab, "moving over part %d lights it up (lit: %d)" % (lab, HL["hover"]))
    check(HL["tip"] == "Click to divide this part", "the tip says what a click does (%r)" % HL["tip"])
    move(win, *spots[labs[1]])
    yield 0.4
    shot("as_5_hover_divide.png")
    move(win, region.x + 6, region.y + 6)
    yield 0.25
    check(HL["hover"] == -1 and HL["tip"] == "", "over empty space nothing is lit")
    click(win, *spots[labs[0]])
    yield 0.2
    f = HL["flash"]
    check(f is not None and f["parts"] == [labs[0], 6] and tuple(f["seam"]) == (labs[0], 6),
          "the click flashes the two halves and the new line (%s)" % (f and f["parts"],))
    shot("as_6_divided.png")
    yield 0.6
    check(PF.n_parts(ob) == 7, "one click splits a part: 6 -> %d" % PF.n_parts(ob))
    yield 1.6
    check(HL["flash"] is None, "the flash fades out")
    click(win, *spots[labs[0]], button='RIGHTMOUSE')
    yield 0.4
    check(wm.vibecut_as_pick == "", "right-click stops Divide a Part")
    check(HL["index"] is None and not bpy.app.driver_namespace.get(PF._HL_HANDLES),
          "stopping the tool removes the highlight")

    spots = {}
    for gy in range(2, 19):
        for gx in range(2, 19):
            mx, my = region.width * gx // 20, region.height * gy // 20
            lab = pick._part_at(ob, region, rv3d, (mx, my))
            if lab is not None and lab not in spots:
                spots[lab] = (region.x + mx, region.y + my)
    labs = sorted(spots)
    with bpy.context.temp_override(window=win, area=area, region=region):
        r = bpy.ops.vibecut.as_pick('INVOKE_DEFAULT', mode='MERGE')
    check(r == {'RUNNING_MODAL'} and wm.vibecut_as_pick == 'MERGE', "Combine Parts starts")
    yield 0.3
    move(win, *spots[labs[0]])
    yield 0.3
    check(HL["hover"] == labs[0] and HL["tip"] == "Click to pick this part",
          "Combine: the part under the mouse is lit (%d, %r)" % (HL["hover"], HL["tip"]))
    click(win, *spots[labs[0]])
    yield 0.4
    check(HL["picked"] == [labs[0]] and len(HL["marks"]) == 1,
          "a click marks the part as picked (%s)" % HL["picked"])
    check(HL["tip"] == "Click to take this part out", "tip on a picked part (%r)" % HL["tip"])
    move(win, *spots[labs[1]])
    yield 0.4
    check(HL["hover"] == labs[1] and HL["tip"] == "Click to add this part",
          "the next part lights up while the first stays picked (%r)" % HL["tip"])
    shot("as_7_hover_combine.png")
    click(win, *spots[labs[1]])
    yield 0.4
    check(HL["picked"] == [labs[0], labs[1]] and [m[0] for m in HL["marks"]] == HL["picked"],
          "two parts picked, numbered 1 and 2 (%s)" % HL["picked"])
    move(win, *spots[labs[2 % len(labs)]])
    yield 0.4
    shot("as_8_picked.png")
    click(win, *spots[labs[1]])
    yield 0.3
    check(HL["picked"] == [labs[0]], "a second click takes a part out (%s)" % HL["picked"])
    click(win, *spots[labs[1]])
    yield 0.3
    win.event_simulate(type='RET', value='PRESS', x=spots[labs[1]][0], y=spots[labs[1]][1])
    win.event_simulate(type='RET', value='RELEASE', x=spots[labs[1]][0], y=spots[labs[1]][1])
    yield 0.6
    check(PF.n_parts(ob) == 6, "two clicks + Enter merge two parts: 7 -> %d" % PF.n_parts(ob))
    check(HL["picked"] == [] and HL["marks"] == [] and HL["flash"] is not None
          and HL["flash"]["parts"] == [min(labs[0], labs[1])],
          "after Enter nothing is picked and the combined part flashes")
    win.event_simulate(type='Z', value='PRESS', ctrl=True, x=spots[labs[0]][0], y=spots[labs[0]][1])
    win.event_simulate(type='Z', value='RELEASE', ctrl=True, x=spots[labs[0]][0], y=spots[labs[0]][1])
    yield 0.6
    move(win, spots[labs[1]][0] + 1, spots[labs[1]][1])
    yield 0.4
    ob = bpy.data.objects.get(ob.name)
    scene = bpy.context.scene
    check(PF.n_parts(ob) == 7 and HL["hover"] == labs[1] and HL["index"].n == 7,
          "Ctrl+Z: 7 parts again and the highlight follows (%d parts, lit %d)"
          % (PF.n_parts(ob), HL["hover"]))
    click(win, *spots[labs[0]])
    yield 0.3
    click(win, *spots[labs[1]])
    yield 0.3
    win.event_simulate(type='RET', value='PRESS', x=spots[labs[1]][0], y=spots[labs[1]][1])
    win.event_simulate(type='RET', value='RELEASE', x=spots[labs[1]][0], y=spots[labs[1]][1])
    yield 0.6
    check(PF.n_parts(ob) == 6, "combined again after the undo: %d parts" % PF.n_parts(ob))
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.vibecut.as_pick('INVOKE_DEFAULT', mode='MERGE')
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=spots[labs[0]][0] + 3, y=spots[labs[0]][1])
    yield 0.5
    check(wm.vibecut_as_pick == "", "pressing the button again stops Combine Parts")

    with bpy.context.temp_override(window=win, area=area, region=region):
        r = bpy.ops.vibecut.as_cut()
    P(scene.vibecut_as_status)
    coll = PF.pieces_collection(ob.name)
    check(r == {'FINISHED'} and coll is not None, "Cut into Pieces runs")
    pieces = [o for o in coll.objects if not o.get("vc_pin")] if coll else []
    if ARGS:
        check(len(pieces) >= 4, "6 parts give at least 4 pieces (%d)" % len(pieces))
    else:
        check(len(pieces) in (5, 6), "6 parts give 5 or 6 pieces (%d)" % len(pieces))
    check(all(o.get("vc_open_edges", 1) == 0 for o in pieces), "every piece is closed")
    check(ob.hide_get(), "the original is hidden")
    home = [Vector(o.location) for o in pieces]
    scene.vibecut_as_explode = 0.7
    yield 0.6
    moved = sum((Vector(o.location) - h).length for o, h in zip(pieces, home))
    check(moved > 1.0, "Explode moves the pieces apart")
    shot("as_4_exploded.png")
    scene.vibecut_as_export_dir = os.path.join(OUT_DIR, "as_stl")
    with bpy.context.temp_override(window=win, area=area, region=region):
        r = bpy.ops.vibecut.as_export()
    files = [f for f in os.listdir(scene.vibecut_as_export_dir) if f.endswith(".stl")]
    check(r == {'FINISHED'} and len(files) >= len(pieces) > 0, "Export writes the STL files (%d)" % len(files))
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.context.view_layer.objects.active = pieces[0]
        r = bpy.ops.vibecut.as_reset()
    check(r == {'FINISHED'} and PF.pieces_collection(ob.name) is None and not ob.hide_get(),
          "Back to One Piece removes the pieces and shows the model")
    yield 0.3


def run():
    gen = steps()

    def tick():
        try:
            return next(gen)
        except StopIteration:
            P("RESULT", "ALL PASS" if not fails else "FAILS: %s" % fails)
        except Exception:
            P("EXCEPTION", traceback.format_exc())
        log.close()
        bpy.ops.wm.quit_blender()
        return None
    bpy.app.timers.register(tick, first_interval=2.0, persistent=True)


def watchdog():
    if not log.closed:
        P("WATCHDOG timeout")
        log.close()
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(watchdog, first_interval=300.0, persistent=True)
run()
