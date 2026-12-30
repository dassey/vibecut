import json
import os
import sys
import time
import traceback
from types import SimpleNamespace

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
TABS = {"Clean": ["tools"], "Cut": ["autosplit", "wiggle", "cutter", "joint", "hinge", "auto_detect"],
        "Print": ["tools_print", "tools_export", "align", "supports"],
        "Quick": ["my_buttons", "quick", "tools_click_collapse", "quick_measure"]}


def _panels():
    out = [getattr(bpy.types, n) for n in dir(bpy.types) if n.startswith("VIBECUT_PT_")]
    return [p for p in out if "temp" not in p.__name__]


def case_tabs(V):
    fails = []
    top = sorted((p for p in _panels() if not getattr(p, "bl_parent_id", "")), key=lambda p: p.bl_order)
    got = {}
    for p in top:
        got.setdefault(p.bl_category, []).append(p.bl_idname.replace("VIBECUT_PT_", ""))
    if got != TABS or list(got) != list(TABS):
        fails.append("tabs: %s" % got)
    if len({p.bl_order for p in top}) != len(top):
        fails.append("two panels share a place")
    kids = [p for p in _panels() if getattr(p, "bl_parent_id", "")]
    for p in kids:
        dad = getattr(bpy.types, p.bl_parent_id, None)
        if dad is None or dad.bl_category != p.bl_category:
            fails.append("%s has no parent in its tab" % p.__name__)
    return fails, dict(top=len(top), sections=len(kids))


def _button(idname, **kw):
    a, b = idname.split(".")
    rna = getattr(getattr(bpy.ops, a), b).get_rna_type()
    fake = SimpleNamespace(bl_rna=SimpleNamespace(identifier=rna.identifier, properties=rna.properties),
                           is_property_set=lambda k: k in kw, **kw)
    return SimpleNamespace(button_operator=fake)


def case_buttons(V):
    Q, fails = V.quickbar, []

    def want(ok, text):
        if not ok:
            fails.append(text)
    Q.ENTRIES.clear()
    e = Q.under_mouse(_button("mesh.primitive_cube_add", size=3.0, location=(1.0, 2.0, 3.0)))
    want(e and e["op"] == "mesh.primitive_cube_add" and e["props"] == {"size": 3.0, "location": [1.0, 2.0, 3.0]},
         "button: %s" % e)
    Q.add(e)
    S = bpy.context.scene
    for ptr, prop, where in ((S.vibecut_tools, "size_mm", "vibecut_tools"), (S, "vibecut_wg_count", ""),
                             (S.tool_settings, "use_snap", "tool_settings")):
        s = Q.under_mouse(SimpleNamespace(button_pointer=ptr, button_prop=ptr.bl_rna.properties[prop]))
        want(s and s["path"] == where and s["prop"] == prop, "setting: %s" % s)
        Q.add(s)
    ob = bpy.data.objects.new("x", None)
    want(Q.under_mouse(SimpleNamespace(button_pointer=ob, button_prop=ob.bl_rna.properties["location"])) is None,
         "a setting of one object must not be offered")
    want(Q.under_mouse(_button("vibecut.quick_edit")) is None, "our own buttons must not be offered")
    want(Q.under_mouse(SimpleNamespace()) is None, "nothing under the mouse")

    was = json.loads(json.dumps(Q.ENTRIES))
    Q.ENTRIES.clear()
    Q.load()
    want(Q.ENTRIES == was and len(was) == 4, "saved and read again")

    ch = bpy.ops.vibecut.quick_change
    ch('EXEC_DEFAULT', index=0, what='DOWN')
    want(Q.ENTRIES[1] == was[0], "down")
    ch('EXEC_DEFAULT', index=1, what='UP')
    want(Q.ENTRIES == was, "up")
    ch('EXEC_DEFAULT', index=0, what='UP')
    want(Q.ENTRIES == was, "up at the top does nothing")
    ch('EXEC_DEFAULT', index=0, what='RENAME', label="My cube")
    want(Q.ENTRIES[0]["name"] == "My cube", "rename")
    ch('EXEC_DEFAULT', index=3, what='REMOVE')
    want(len(Q.ENTRIES) == 3, "remove")
    Q.load()
    want(len(Q.ENTRIES) == 3 and Q.ENTRIES[0]["name"] == "My cube", "changes are saved")

    with open(Q.path(), "w") as f:
        json.dump({"buttons": [was[0], {"name": "broken"}]}, f)
    Q.load()
    want(len(Q.ENTRIES) == 1 and Q._problem and os.path.isfile(Q.path() + ".bad"), "damaged entry")
    with open(Q.path(), "w") as f:
        f.write("{ not json")
    Q.load()
    want(not Q.ENTRIES and Q._problem, "damaged file")
    Q.add(was[0])
    Q.load()
    want(Q.ENTRIES == [was[0]] and not Q._problem, "works again after that")
    return fails, dict(entries=len(was))


def case_run(V):
    Q, fails = V.quickbar, []

    def want(ok, text):
        if not ok:
            fails.append(text)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    Q.ENTRIES.clear()
    run = bpy.ops.vibecut.quick_run
    Q.add(dict(name="two cubes", kind="steps", steps=[
        ["mesh.primitive_cube_add", {"size": 4.0, "gone_property": 1}],
        ["object.duplicate_move", {"OBJECT_OT_duplicate": {"linked": False},
                                   "TRANSFORM_OT_translate": {"value": [10.0, 0.0, 0.0]}}]]))
    want(run(index=0) == {'FINISHED'} and len(bpy.data.objects) == 2, "steps ran")
    bpy.context.view_layer.update()
    xs = sorted(round(o.location.x, 3) for o in bpy.data.objects)
    want(xs == [0.0, 10.0], "a macro keeps its numbers: %s" % xs)
    want(abs(bpy.data.objects[0].dimensions.x - 4) < 1e-4, "size kept")
    want(Q._kwargs("mesh.select_mode", {"type": 'FACE'}) == {"type": 'FACE'}, "enum")
    kw = Q._kwargs("mesh.delete_loose", {"use_verts": True, "nope": 3})
    want(kw == {"use_verts": True}, "unknown settings are dropped: %s" % kw)
    Q.add(dict(name="edit only", kind="steps", steps=[["mesh.subdivide", {}]]))
    want(run(index=1) == {'CANCELLED'}, "wrong mode")
    Q.add(dict(name="add-on off", kind="steps", steps=[["nothere.at_all", {}]]))
    want(run(index=2) == {'CANCELLED'}, "missing operator")
    want(Q.operator_type("nothere.at_all") is None, "missing operator type")
    want(run(index=99) == {'CANCELLED'}, "no such button")

    f = os.path.join(OUT, "my_test_tool.py")
    with open(f, "w") as h:
        h.write("import bpy\ndef go():\n    bpy.context.scene['vc_ran'] = __name__\n"
                "if __name__ == '__main__':\n    go()\n")
    bpy.ops.vibecut.quick_add_script('EXEC_DEFAULT', filepath=f)
    i = len(Q.ENTRIES) - 1
    want(Q.ENTRIES[i]["name"] == "My test tool", "script name: %s" % Q.ENTRIES[i]["name"])
    run(index=i)
    want(bpy.context.scene.get("vc_ran") == "__main__", "script ran")
    for text, what in (("1 / 0\n", "error in a script"), ("import sys\nsys.exit()\n", "a script that exits")):
        with open(f, "w") as h:
            h.write(text)
        try:
            run(index=i)
            want(False, what + " must be reported")
        except RuntimeError as err:
            want("my_test_tool.py" in str(err), what + ": %s" % err)
    os.remove(f)
    try:
        run(index=i)
        want(False, "missing script must be reported")
    except RuntimeError as err:
        want("gone" in str(err), "missing script: %s" % err)
    return fails, {}


CASES = [("quick_tabs", case_tabs), ("quick_buttons", case_buttons), ("quick_run", case_run)]


def run(results):
    os.makedirs(OUT, exist_ok=True)
    mine = os.path.join(OUT, "quick_test.json")
    for f in (mine, mine + ".bad"):
        if os.path.isfile(f):
            os.remove(f)
    os.environ["VIBECUT_QUICK_FILE"] = mine
    sys.path.insert(0, os.path.dirname(HERE))
    import vibecut as V
    sys.path.pop(0)
    V.register()
    only = os.environ.get("VC_CASE")
    try:
        for name, case in CASES:
            if only and name not in only.split(","):
                continue
            t0, entry = time.time(), {"case": name}
            try:
                fails, info = case(V)
                entry.update({"ok": not fails, "failures": fails, "info": info})
            except Exception as e:
                entry.update({"ok": False, "failures": ["EXCEPTION: %s" % e],
                              "traceback": traceback.format_exc()[-1800:]})
            entry["seconds"] = round(time.time() - t0, 1)
            results.append(entry)
            print("CASE_RESULT " + json.dumps(entry, default=str))
            sys.stdout.flush()
    finally:
        V.unregister()
        left = [n for n in dir(bpy.types) if n.startswith("VIBECUT_PT_")]
        if left:
            results.append({"case": "quick_unregister", "ok": False, "failures": left})
        for f in (mine, mine + ".bad"):
            if os.path.isfile(f):
                os.remove(f)
