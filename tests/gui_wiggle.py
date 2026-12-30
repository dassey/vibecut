import os, sys, traceback, bpy
from mathutils import Vector, Euler
from bpy_extras import view3d_utils

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import vibecut
vibecut.register()
wg, tl = vibecut.wiggle, vibecut.tools
sys.modules["tools"], sys.modules["wiggle"], sys.modules["wigglejoint"] = tl, wg, vibecut.wigglejoint
import wiggle_cases as wc
bpy.context.preferences.view.show_splash = False
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
bpy.context.preferences.filepaths.temporary_directory = OUT
log = open(os.path.join(OUT, "gui_wiggle.log"), "w", encoding="utf-8")
fails = []


def P(*a):
    print(*a, file=log, flush=True)


def check(ok, msg):
    P(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


def env():
    win = bpy.context.window_manager.windows[0]
    area = max((a for a in win.screen.areas if a.type == 'VIEW_3D'), key=lambda a: a.width * a.height)
    return win, area, next(r for r in area.regions if r.type == 'WINDOW')


def do(op, *a, **k):
    win, area, region = env()
    with bpy.context.temp_override(window=win, area=area, region=region):
        return op(*a, **k)


def shot(name):
    do(bpy.ops.screen.screenshot_area, filepath=os.path.join(OUT, name))


def click(at, button='LEFTMOUSE'):
    win, area, region = env()
    p = view3d_utils.location_3d_to_region_2d(region, area.spaces.active.region_3d, Vector(at))
    x, y = int(region.x + p.x), int(region.y + p.y)
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=x, y=y)
    win.event_simulate(type=button, value='PRESS', x=x, y=y)
    win.event_simulate(type=button, value='RELEASE', x=x, y=y)


class _Scene:
    __getattr__ = lambda self, k: getattr(bpy.context.scene, k)
    __setattr__ = lambda self, k, v: setattr(bpy.context.scene, k, v)


S = _Scene()


def n():
    return len(wg.joints_of(bpy.data.objects["cow"]))


def start():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    ob = wc.cow()
    ob.select_set(True)
    win, area, region = env()
    sp = area.spaces.active
    sp.show_region_ui = True
    rv = sp.region_3d
    rv.view_rotation, rv.view_location, rv.view_distance = Euler((0.85, 0, 0.5)).to_quaternion(), (0, 0, 8), 230
    rv.view_perspective = 'PERSP'
    bpy.ops.ed.undo_push(message="start")


def tab():
    win, area, region = env()
    ui = next(r for r in area.regions if r.type == 'UI')
    ui.active_panel_category = "VibeCut"
    for c in [c for c in vibecut.autosplit._classes + tl._classes + vibecut.panels.classes
              if issubclass(c, bpy.types.Panel)]:
        if getattr(c, "bl_parent_id", "") == "" and c.is_registered:
            bpy.utils.unregister_class(c)
    bpy.utils.unregister_class(wg.VIBECUT_PT_wiggle)
    wg.VIBECUT_PT_wiggle.bl_options = set()
    bpy.utils.register_class(wg.VIBECUT_PT_wiggle)
    area.tag_redraw()


def placed():
    check(n() == 3, "3 joints placed (%d)" % n())
    shot("wig_1_placed.png")


def slid():
    check(n() == 2, "slider: 2 joints (%d)" % n())


def spot(name="cow", x=0.0):
    ob = bpy.data.objects[name]
    return ob.matrix_world @ ob.ray_cast((x, 0, 100), (0, 0, -1))[1]


STEPS = [
    (start, 0.5), (tab, 0.8), (lambda: shot("wig_0_start.png"), 0.3),
    (lambda: do(bpy.ops.vibecut.wiggle_place), 0.8), (placed, 0.3),
    (lambda: setattr(S, "vibecut_wg_count", 2), 0.6), (slid, 0.2),
    (lambda: do(bpy.ops.vibecut.wiggle_clear), 0.4),
    (lambda: do(bpy.ops.vibecut.wiggle_click, 'INVOKE_DEFAULT'), 0.4),
    (lambda: click(spot(x=-20)), 0.6), (lambda: check(n() == 1, "click adds (%d)" % n()), 0.1),
    (lambda: click(spot(x=12)), 0.6), (lambda: check(n() == 2, "second click adds (%d)" % n()), 0.1),
    (lambda: shot("wig_2_clicked.png"), 0.3),
    (lambda: click(spot(x=12)), 0.6), (lambda: check(n() == 1, "click on a joint takes it away (%d)" % n()), 0.1),
    (lambda: do(bpy.ops.ed.undo), 0.6), (lambda: check(n() == 2, "Ctrl+Z brings it back (%d)" % n()), 0.1),
    (lambda: click(spot(x=12), 'RIGHTMOUSE'), 0.5),
    (lambda: check(not bpy.context.window_manager.vibecut_wg_clicking, "right-click ends it"), 0.1),
    (lambda: do(bpy.ops.vibecut.wiggle_cut), 1.0), (lambda: shot("wig_3_cut.png"), 0.3),
    (lambda: check(wg.result_of(bpy.data.objects["cow"]) is not None, "cut: " + S.vibecut_wg_status), 0.1),
    (lambda: setattr(S, "vibecut_wg_share", 100), 0.8), (lambda: shot("wig_4_bent.png"), 0.3),
    (lambda: check(wg.preview_of(bpy.data.objects["cow"]) is not None, "preview"), 0.1),
    (lambda: do(bpy.ops.ed.undo_push, message="x"), 0.1),
    (lambda: do(bpy.ops.vibecut.wiggle_back), 0.6),
    (lambda: check(bpy.data.objects["cow"].visible_get() and n() == 2, "whole again, joints there"), 0.1),
]


def run():
    if not STEPS:
        P("RESULT " + ("ALL PASS" if not fails else "%d FAILED" % len(fails)))
        log.close()
        os._exit(0)
    fn, wait = STEPS.pop(0)
    try:
        fn()
    except Exception:
        P("ERROR", traceback.format_exc())
        fails.append("error")
    return wait


bpy.app.timers.register(run, first_interval=1.5, persistent=True)
