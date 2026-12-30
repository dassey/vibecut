import os, sys, time, traceback, bpy, bmesh
from mathutils import Vector, Euler, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vibecut
vibecut.register()
PF = vibecut.autosplit
bpy.context.preferences.view.show_splash = False
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT_DIR = os.path.abspath(ARGS[1]) if len(ARGS) > 1 else os.path.join(HERE, "output")
os.makedirs(OUT_DIR, exist_ok=True)
bpy.context.preferences.filepaths.temporary_directory = OUT_DIR
log = open(os.path.join(OUT_DIR, "gui_beginner.log"), "w", encoding="utf-8")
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
    area = max((a for a in win.screen.areas if a.type == 'VIEW_3D'), key=lambda a: a.width * a.height)
    return wm, win, area, next(r for r in area.regions if r.type == 'WINDOW')


def shot(name):
    wm, win, area, region = env()
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.screen.screenshot_area(filepath=os.path.join(OUT_DIR, name))


def do(op, *a, **k):
    wm, win, area, region = env()
    with bpy.context.temp_override(window=win, area=area, region=region):
        return op(*a, **k)


def key(win, name):
    x, y = win.width // 3, win.height // 2
    win.event_simulate(type=name, value='PRESS', x=x, y=y)
    win.event_simulate(type=name, value='RELEASE', x=x, y=y)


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
    ball((0, -11.0, 60), 1.4)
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
        for t, v in (('MOUSEMOVE', 'NOTHING'), ('LEFTMOUSE', 'PRESS'), ('LEFTMOUSE', 'RELEASE')):
            win.event_simulate(type=t, value=v, x=x, y=y)
        yield 0.15


def watch(wm, what, limit):
    t0 = last = time.time()
    worst, texts, took = 0.0, [], False
    while wm.vibecut_as_busy and time.time() - t0 < limit:
        now = time.time()
        worst, last = max(worst, now - last), now
        if not texts or texts[-1] != wm.vibecut_as_msg:
            texts.append(wm.vibecut_as_msg)
        if not took and wm.vibecut_as_progress > 0.3:
            shot("nov_%s_busy.png" % what)
            took = True
            last = time.time()
        yield 0.05
    P("%s took %.1f s, Blender stood still for %.1f s at most, %d messages" % (
        what, time.time() - t0, worst, len(texts)))
    check(not wm.vibecut_as_busy, what + " finishes")
    WATCH[what] = worst


WATCH = {}


def steps():
    wm, win, area, region = env()
    scene = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    if ARGS:
        do(bpy.ops.wm.stl_import, filepath=os.path.abspath(ARGS[0]))
        ob = bpy.context.selected_objects[0]
        bpy.context.view_layer.objects.active = ob
    else:
        ob = do(figure)
        ob.data.transform(Matrix.Scale(12.0, 4))
    name = ob.name
    space = area.spaces.active
    rv3d = space.region_3d
    space.show_region_ui = True
    space.shading.type = 'SOLID'
    rv3d.view_perspective = 'PERSP'
    rv3d.view_rotation = Euler((1.25, 0.0, 0.45)).to_quaternion()
    size = max(ob.dimensions)
    space.clip_start, space.clip_end = size / 500.0, max(1000.0, size * 40.0)
    do(bpy.ops.view3d.view_selected)
    yield 0.8
    yield from open_tab()
    yield 0.5
    shot("nov_1_start.png")
    P("size", [round(float(x), 1) for x in PF.model_size(ob, scene)], "problem:", PF.size_problem(PF.model_size(ob, scene)))

    want = float(ARGS[2]) if len(ARGS) > 2 else (0.0 if ARGS else 80.0)
    if want:
        r = do(bpy.ops.vibecut.as_size, size=want)
        now = PF.model_size(ob, scene)
        check(r == {'FINISHED'} and abs(max(now) - want) < 0.1, "Set Print Size gives %g mm (%.2f)" % (want, max(now)))
        check(PF.size_problem(now) == "", "the size warning is gone")
    yield 0.4

    do(bpy.ops.vibecut.as_scan, 'INVOKE_DEFAULT')
    yield from watch(wm, "Find Parts", 150)
    P("status:", scene.vibecut_as_status)
    yield 0.5
    shot("nov_2_parts.png")
    n = PF.n_parts(ob)
    check(PF.small_parts(ob, scene) == 0, "no part is smaller than %g mm" % scene.vibecut_as_least)
    if not ARGS:
        check("tiny spot" in scene.vibecut_as_status, "the wart is not a part, and the text says so")

    t0 = time.time()
    scene.vibecut_as_peek = 0.6
    P("peek took %.2f s" % (time.time() - t0))
    yield 0.5
    shot("nov_3_peek.png")
    check(bpy.data.objects.get(PF.PEEK) is not None and ob.hide_get(), "Peek Apart shows the colours apart")
    check(PF._target(bpy.context) == ob, "the panel still belongs to the model")
    t0 = time.time()
    scene.vibecut_as_peek = 0.7
    P("moving the slider took %.2f s" % (time.time() - t0))
    scene.vibecut_as_peek = 0.0
    check(bpy.data.objects.get(PF.PEEK) is None and not ob.hide_get(), "Peek Apart at 0 puts the model back")
    scene.vibecut_as_peek = 0.5

    r = do(bpy.ops.vibecut.as_cut, 'INVOKE_DEFAULT')
    check(r == {'RUNNING_MODAL'} and wm.vibecut_as_busy, "Cut into Pieces runs in the background")
    yield 0.6
    key(win, 'ESC')
    yield from watch(wm, "Esc", 60)
    check(PF.pieces_collection(name) is None and "Stopped" in scene.vibecut_as_status,
          "Esc stops the cut (%r)" % scene.vibecut_as_status)
    check(not any(s.name.startswith("vc_cut") for s in bpy.data.scenes), "nothing is left behind")
    do(bpy.ops.vibecut.as_cut, 'INVOKE_DEFAULT')
    yield from watch(wm, "Cut", 420)
    P("status:", scene.vibecut_as_status)
    P("details:", scene.vibecut_as_details)
    yield 0.6
    shot("nov_4_cut.png")
    coll = PF.pieces_collection(name)
    check(coll is not None and len(coll.objects) > 1, "there are pieces (%d from %d parts)" % (
        len(coll.objects) if coll else 0, n))
    check(bpy.data.objects.get(PF.PEEK) is None, "the peek is put away")
    check(all(o.get("vc_open_edges", 1) == 0 for o in coll.objects if not o.get("vc_pin")), "every piece is closed")
    small = [o.name for o in coll.objects if not o.get("vc_pin")
             and sorted(o.dimensions)[1] * sorted(o.dimensions)[2] < (0.7 * scene.vibecut_as_least) ** 2]
    check(not small, "no crumbs among the pieces %s" % small)
    P("pieces with several colours:", [(o.name, o["vc_colours"]) for o in coll.objects if o.get("vc_colours", 1) > 1])

    t0 = time.time()
    do(bpy.ops.vibecut.print_layout, collection=coll.name)
    P("layout took %.1f s" % (time.time() - t0))
    P("status:", scene.vibecut_as_status)
    yield 0.6
    shot("nov_5_layout.png")
    check("Next: " in scene.vibecut_as_status, "the layout says what comes next in this panel")
    t0 = time.time()
    r = do(bpy.ops.vibecut.fins_add, 'INVOKE_DEFAULT', collection=coll.name)
    check(r == {'RUNNING_MODAL'} and wm.vibecut_fin_busy, "the fins are made in the background %s" % r)
    longest, last, shown = 0.0, time.time(), False
    while wm.vibecut_fin_busy and time.time() - t0 < 180:
        yield 0.05
        longest, last = max(longest, time.time() - last), time.time()
        if not shown and wm.vibecut_fin_progress > 0.3:
            shown = True
            shot("nov_5b_fins_busy.png")
    P("fins took %.1f s, longest standstill %.1f s" % (time.time() - t0, longest))
    P("status:", scene.vibecut_as_status)
    check(not wm.vibecut_fin_busy, "the fins got done")
    n_fins = sum(1 for o in bpy.data.objects if o.get("vc_fins_of"))
    check("turn supports OFF" in scene.vibecut_as_status or "No fins needed" in scene.vibecut_as_status,
          "the fins say what to do in the slicer (%d pieces with fins)" % n_fins)
    yield 0.6
    shot("nov_5c_fins.png")
    scene.vibecut_as_export_dir = os.path.join(OUT_DIR, "nov_stl")
    do(bpy.ops.vibecut.as_export)
    P("status:", scene.vibecut_as_status)
    files = [f for f in os.listdir(scene.vibecut_as_export_dir) if f.endswith(".stl")]
    check(len(files) >= len(coll.objects), "one STL per piece (%d)" % len(files))
    do(bpy.ops.vibecut.print_layout_back)
    check(not any(o.get("vc_fins_of") for o in bpy.data.objects), "together again: the fins are gone")
    r = do(bpy.ops.vibecut.as_reset)
    ob = bpy.data.objects.get(name)
    check(r == {'FINISHED'} and PF.pieces_collection(name) is None and not ob.hide_get(), "Back to One Piece")
    yield 0.4
    shot("nov_6_back.png")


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


bpy.app.timers.register(watchdog, first_interval=700.0, persistent=True)
run()
