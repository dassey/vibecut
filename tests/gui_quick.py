import os, sys, traceback, bpy

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
MINE = os.path.join(OUT, "quick_gui.json")
if os.path.isfile(MINE):
    os.remove(MINE)
os.environ["VIBECUT_QUICK_FILE"] = MINE
sys.path.insert(0, os.path.dirname(HERE))
import vibecut
vibecut.register()
Q = vibecut.quickbar
bpy.context.preferences.view.show_splash = False
bpy.context.preferences.filepaths.temporary_directory = OUT
log = open(os.path.join(OUT, "gui_quick.log"), "w", encoding="utf-8")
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
    return win, area, {r.type: r for r in area.regions}


def do(op, *a, **k):
    win, area, reg = env()
    with bpy.context.temp_override(window=win, area=area, region=reg['WINDOW']):
        return op(*a, **k)


def shot(name):
    do(bpy.ops.screen.screenshot, filepath=os.path.join(OUT, name))


def press(x, y, button='LEFTMOUSE'):
    win = env()[0]
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=x, y=y)
    win.event_simulate(type=button, value='PRESS', x=x, y=y)
    win.event_simulate(type=button, value='RELEASE', x=x, y=y)


def tab(name):
    env()[2]['UI'].active_panel_category = name
    env()[1].tag_redraw()


def start():
    env()[1].spaces.active.show_region_ui = True


def right_click_top():
    ui = env()[2]['UI']
    press(ui.x + ui.width // 3, ui.y + ui.height - 60, 'RIGHTMOUSE')


def pick():
    win = env()[0]
    for t in ('UP_ARROW', 'RET'):
        win.event_simulate(type=t, value='PRESS')
        win.event_simulate(type=t, value='RELEASE')


def escape():
    env()[0].event_simulate(type='ESC', value='PRESS')
    env()[0].event_simulate(type='ESC', value='RELEASE')


def ops_done():
    do(bpy.ops.mesh.primitive_cube_add, 'EXEC_DEFAULT', True, size=3)
    do(bpy.ops.transform.translate, 'EXEC_DEFAULT', True, value=(5, 0, 0))


def last():
    got = Q.last_steps(bpy.context, 2)
    P(got)
    check([s[0] for s in got] == ["mesh.primitive_cube_add", "transform.translate"], "last two steps seen")
    n = len(bpy.data.objects)
    do(bpy.ops.vibecut.quick_add_last, 'EXEC_DEFAULT', count=2, label="Cube to the side")
    do(bpy.ops.vibecut.quick_run, 'EXEC_DEFAULT', True, index=len(Q.ENTRIES) - 1)
    check(len(bpy.data.objects) == n + 1 and abs(bpy.context.object.location.x - 5) < 1e-4, "done again by the button")
    check(do(bpy.ops.vibecut.quick_add_last.poll), "Last Thing I Did can be pressed")
    do(bpy.ops.ed.undo)
    P("after Ctrl+Z it can be pressed:", do(bpy.ops.vibecut.quick_add_last.poll))
    check(len(bpy.data.objects) == n, "one Ctrl+Z takes it all back")


def more():
    Q.add(dict(name="Size (mm)", kind="setting", path="vibecut_tools", prop="size_mm"))
    Q.add(dict(name="Some script", kind="script", file=os.path.join(OUT, "none.py")))
    Q.add(dict(name="Old add-on", kind="button", op="nothere.tool", props={}))


STEPS = [
    (start, 0.6),
    (lambda: tab("Cut"), 0.5), (lambda: shot("quick_2_cut.png"), 0.3),
    (lambda: tab("Print"), 0.5), (lambda: shot("quick_3_print.png"), 0.3),
    (lambda: tab("Quick"), 0.5), (lambda: shot("quick_4_quick_empty.png"), 0.3),
    (lambda: tab("Clean"), 0.5), (lambda: shot("quick_1_clean.png"), 0.3),
    (right_click_top, 0.8), (lambda: shot("quick_5_menu.png"), 0.3), (pick, 0.8),
    (lambda: check([e.get("op") for e in Q.ENTRIES] == ["vibecut.prep_new_model"],
                   "right-click put it in the list: %s" % Q.ENTRIES), 0.1),
    (ops_done, 0.4), (last, 0.4), (more, 0.1),
    (lambda: tab("Quick"), 0.6), (lambda: shot("quick_6_mine.png"), 0.3),
    (ops_done, 0.5), (lambda: do(bpy.ops.vibecut.quick_add_last, 'INVOKE_DEFAULT'), 0.6),
    (lambda: shot("quick_8_last.png"), 0.3), (escape, 0.4),
    (lambda: do(bpy.ops.vibecut.quick_edit), 0.5), (lambda: shot("quick_7_edit.png"), 0.3),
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
