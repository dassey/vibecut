import math, os, sys, traceback, bpy, bmesh
from mathutils import Vector, Quaternion, Euler
from bpy_extras.view3d_utils import location_3d_to_region_2d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import vibecut
vibecut.register()
ms = vibecut.measure
bpy.context.preferences.view.show_splash = False
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT_DIR = ARGS[2] if len(ARGS) > 2 else os.path.join(HERE, "output")
os.makedirs(OUT_DIR, exist_ok=True)
bpy.context.preferences.filepaths.temporary_directory = OUT_DIR
log = open(os.path.join(OUT_DIR, "gui_measure.log"), "w", encoding="utf-8")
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


def win_xy(region, rv3d, co):
    p = location_3d_to_region_2d(region, rv3d, co)
    return int(round(region.x + p.x)), int(round(region.y + p.y))


def box(name, size, loc=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector(loc), verts=bm.verts)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def window_cube():
    ob = box("part", (25, 25, 25))
    cutters = [box("cx", (40, 14, 14)), box("cy", (14, 40, 14)),
               box("cz", (14, 14, 40))]
    for i, c in enumerate(cutters):
        m = ob.modifiers.new("b%d" % i, 'BOOLEAN')
        m.solver = 'EXACT'
        m.object = c
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    ob.data = me
    for c in cutters:
        bpy.data.objects.remove(c)
    ob.rotation_euler = Euler((0.0, math.radians(45.0), 0.0))
    return ob


def look_at(area, centre, dist, rot=(1.1, 0.0, 0.65)):
    space = area.spaces.active
    rv3d = space.region_3d
    space.show_region_ui = True
    space.shading.type = 'SOLID'
    rv3d.view_perspective = 'PERSP'
    rv3d.view_rotation = Euler(rot).to_quaternion()
    rv3d.view_location = centre
    rv3d.view_distance = dist
    return rv3d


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
    for _ in range(40):
        win.event_simulate(type='WHEELDOWNMOUSE', value='PRESS',
                           x=ui.x + ui.width // 2, y=ui.y + ui.height // 2)
    yield 0.4


def steps():
    wm, win, area, region = env()
    if ARGS:
        bpy.ops.wm.open_mainfile(filepath=ARGS[0], load_ui=False)
        yield 1.0
        wm, win, area, region = env()
        ob = bpy.data.objects[ARGS[1]]
        for o in bpy.context.view_layer.objects:
            o.hide_set(o is not ob)
    else:
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        ob = window_cube()
    bpy.context.scene.unit_settings.system = 'NONE'
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.object.select_all(action='DESELECT')
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='DESELECT')
        bpy.ops.ed.undo_push(message="test setup")
    corners = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    centre = sum(corners, Vector()) / 8.0
    size = max((c - centre).length for c in corners)
    rv3d = look_at(area, centre, size * 4.2)
    yield 0.8
    yield from open_tab()
    shot("measure_before.png")

    wm, win, area, region = env()
    with bpy.context.temp_override(window=win, area=area, region=region):
        r = bpy.ops.vibecut.measure_model()
    check(r == {'FINISHED'}, "Measure Model runs in Edit Mode")
    P("\n".join(ms._store["lines"]))
    check(bool(ms._store["segs"].get("out")), "outside box is drawn")
    check(bool(bpy.app.driver_namespace.get(ms._HANDLES)),
          "draw handlers are installed")
    yield 0.8
    shot("measure_model.png")
    if ARGS:
        return

    lines = ms._store["lines"]
    check("Turned straight: 25.0 × 25.0 × 25.0 mm" in lines,
          "turned-straight size is 25 x 25 x 25")
    check(any(l.startswith("A  6 × square opening 14.0 × 14.0") for l in lines),
          "six 14 x 14 openings listed")
    check(len(ms._store["segs"].get("in", ())) > 6 * 8,
          "openings are drawn")
    check(any(l[1].startswith("A  14.0") for l in ms._store["labels"]),
          "openings are labelled with their size")
    n_before = len(ms._store["segs"]["in"])

    cx, cy = region.x + region.width // 2, region.y + region.height // 2
    d0 = rv3d.view_distance
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=cx, y=cy)
    for _ in range(3):
        win.event_simulate(type='WHEELUPMOUSE', value='PRESS', x=cx, y=cy)
    yield 0.5
    P("NAV warm-up: zoom=%s" % (abs(rv3d.view_distance - d0) > 1e-3))
    rv3d.view_distance = d0
    win.event_simulate(type='MIDDLEMOUSE', value='PRESS', x=cx, y=cy)
    for i in range(1, 6):
        win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=cx + 4 * i, y=cy)
    win.event_simulate(type='MIDDLEMOUSE', value='RELEASE', x=cx + 20, y=cy)
    yield 0.5
    with bpy.context.temp_override(window=win, area=area, region=region):
        r = bpy.ops.vibecut.measure_probe('INVOKE_DEFAULT')
    check(r == {'RUNNING_MODAL'} and wm.vibecut_mp_running, "probe starts")
    rv3d.view_perspective = 'ORTHO'
    rv3d.view_rotation = Euler((math.radians(90), 0, math.radians(180))).to_quaternion()
    yield 0.5
    wm, win, area, region = env()
    rv3d = area.spaces.active.region_3d
    spot = ob.matrix_world @ Vector((10.0, 12.5, 0.0))
    x, y = win_xy(region, rv3d, spot)
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=x - 2, y=y)
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=x, y=y)
    yield 0.4
    h = ms._store["hover"]
    P("hover", h and h["mm"])
    check(h is not None and h["mm"][0] is None
          and h["mm"][1] is not None and abs(h["mm"][1] - 5.5) < 0.05,
          "outer skin: no gap in front, 5.5 of material behind")
    rv3d.view_perspective = 'PERSP'
    rv3d.view_rotation = Euler((1.1, 0.0, 0.65)).to_quaternion()
    yield 0.5
    wm, win, area, region = env()
    rv3d = area.spaces.active.region_3d
    hits = []
    for gx in range(8, 96, 4):
        for gy in range(8, 96, 4):
            px = region.x + region.width * gx // 100
            py = region.y + region.height * gy // 100
            win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=px, y=py)
            yield 0.02
            h = ms._store["hover"]
            if h and h["mm"][0] is not None and abs(h["mm"][0] - 14.0) < 0.02:
                hits.append((px, py, h["mm"]))
    P("spots that read a 14.0 gap:", len(hits))
    check(bool(hits), "hovering a window wall reads the 14.0 opening")
    if hits:
        px, py, mm = hits[len(hits) // 2]
        win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=px, y=py)
        yield 0.3
        shot("measure_probe.png")
        sel0 = sum(v.select for v in bmesh.from_edit_mesh(ob.data).verts)
        win.event_simulate(type='LEFTMOUSE', value='PRESS', x=px, y=py)
        win.event_simulate(type='LEFTMOUSE', value='RELEASE', x=px, y=py)
        yield 0.4
        lines = ms._store["lines"]
        P("\n".join(lines[-2:]))
        check("CLICKED" in lines and lines[-1].startswith("P1  gap 14.0 mm"),
              "click pins the measurement as P1")
        check(bool(ms._store["segs"].get("gap")), "pinned gap line is drawn")
        check(len(ms._store["segs"]["in"]) == n_before,
              "pinning keeps the Measure Model drawing")
        sel1 = sum(v.select for v in bmesh.from_edit_mesh(ob.data).verts)
        check(sel0 == sel1 == 0, "the click did not select anything")
        check(wm.vibecut_mp_running, "probe still running after the click")
        rv3d.view_perspective = 'ORTHO'
        yield 0.3
        d0 = rv3d.view_distance
        q0 = rv3d.view_rotation.copy()
        win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=cx, y=cy)
        for _ in range(3):
            win.event_simulate(type='WHEELUPMOUSE', value='PRESS', x=cx, y=cy)
        yield 0.5
        P("zoom", d0, "->", rv3d.view_distance)
        check(abs(rv3d.view_distance - d0) > 1e-3, "scroll wheel zooms")
        win.event_simulate(type='MIDDLEMOUSE', value='PRESS', x=cx, y=cy)
        for i in range(1, 11):
            win.event_simulate(type='MOUSEMOVE', value='NOTHING',
                               x=cx + 8 * i, y=cy)
        win.event_simulate(type='MIDDLEMOUSE', value='RELEASE', x=cx + 80, y=cy)
        yield 0.6
        check(rv3d.view_rotation.rotation_difference(q0).angle > 1e-3,
              "middle-mouse drag orbits")
        check(wm.vibecut_mp_running, "probe still running after navigating")
        ui = next(r for r in area.regions if r.type == 'UI')
        win.event_simulate(type='MOUSEMOVE', value='NOTHING',
                           x=ui.x + ui.width // 2, y=ui.y + 20)
        yield 0.3
        check(ms._store["hover"] is None, "no preview over the N-panel")
        win.event_simulate(type='RIGHTMOUSE', value='PRESS', x=px, y=py)
        win.event_simulate(type='RIGHTMOUSE', value='RELEASE', x=px, y=py)
        yield 0.4
        check(not wm.vibecut_mp_running and ms._store["hover"] is None,
              "right-click stops the probe")
        check(lines[-1].startswith("P1"), "stopping keeps the pinned line")

    wm, win, area, region = env()
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.vibecut.measure_probe('INVOKE_DEFAULT')
        r2 = bpy.ops.vibecut.measure_probe('INVOKE_DEFAULT')
    check(r2 == {'CANCELLED'}, "second press returns CANCELLED")
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=cx + 3, y=cy)
    yield 0.4
    check(not wm.vibecut_mp_running, "second press stops the probe")

    bm = bmesh.from_edit_mesh(ob.data)
    for f in bm.faces:
        f.select_set(False)
    for f in bm.faces:
        if (abs(f.normal.y) > 0.9
                and abs(abs(f.calc_center_median().y) - 12.5) < 1e-3):
            f.select_set(True)
    bm.select_flush_mode()
    bmesh.update_edit_mesh(ob.data)
    with bpy.context.temp_override(window=win, area=area, region=region):
        r = bpy.ops.vibecut.measure_selection()
    P("\n".join(ms._store["lines"]))
    check(r == {'FINISHED'}
          and "Distance apart: 25.0 mm" in ms._store["lines"],
          "Measure Selection: two outer faces are 25.0 apart")
    yield 0.3
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.vibecut.measure_copy()
        check("Distance apart: 25.0 mm" in wm.clipboard, "Copy fills the clipboard")
        bpy.ops.vibecut.measure_clear()
    check(not ms._store["lines"] and not ms._store["segs"]
          and not bpy.app.driver_namespace.get(ms._HANDLES),
          "Clear empties the list and removes the draw handlers")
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


bpy.app.timers.register(watchdog, first_interval=120.0, persistent=True)
run()
