import json
import os
import traceback

import bpy

FILE = "vibecut_quick.json"
ENTRIES = []
_edit = False
_problem = ""


def path():
    return os.environ.get("VIBECUT_QUICK_FILE") or os.path.join(
        bpy.utils.user_resource('CONFIG', create=True), FILE)


def load():
    global _problem
    ENTRIES.clear()
    _problem = ""
    f = path()
    if not os.path.isfile(f):
        return
    try:
        with open(f, encoding="utf-8") as h:
            data = json.load(h)
        ENTRIES.extend(e for e in data["buttons"] if _sound(e))
        if len(ENTRIES) < len(data["buttons"]):
            raise ValueError("some buttons are damaged")
    except (OSError, ValueError, KeyError, TypeError) as err:
        _problem = "Some of your buttons could not be read"
        print("VibeCut My Buttons:", f, err)
        try:
            os.replace(f, f + ".bad")
        except OSError:
            pass


def _sound(e):
    need = {"button": ("op", "props"), "setting": ("path", "prop"), "steps": ("steps",), "script": ("file",)}
    return isinstance(e, dict) and "name" in e and e.get("kind") in need and all(k in e for k in need[e["kind"]])


def save():
    f = path()
    with open(f + ".new", "w", encoding="utf-8") as h:
        json.dump({"version": 1, "buttons": ENTRIES}, h, indent=1)
    os.replace(f + ".new", f)


def add(entry):
    ENTRIES.append(entry)
    save()
    _redraw()


def _redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == 'VIEW_3D':
                a.tag_redraw()


def read_props(props):
    out = {}
    for p in props.bl_rna.properties:
        k = p.identifier
        if k == "rna_type" or p.is_readonly and p.type != 'POINTER' or not props.is_property_set(k):
            continue
        v = getattr(props, k)
        if p.type == 'POINTER':
            if isinstance(v, bpy.types.OperatorProperties):
                out[k] = read_props(v)
        elif p.type == 'ENUM':
            out[k] = sorted(v) if p.is_enum_flag else v
        elif p.type in {'BOOLEAN', 'INT', 'FLOAT'}:
            out[k] = _flat(v) if p.is_array else v
        elif p.type == 'STRING':
            out[k] = v if isinstance(v, str) else None
            if out[k] is None:
                del out[k]
    return out


def _flat(v):
    return [_flat(x) if hasattr(x, "__len__") else x for x in v]


def _kwargs(idname, props):
    return _fit(operator_type(idname), props)


def _fit(rna, props):
    out = {}
    for k, v in props.items():
        p = rna.properties.get(k)
        if p is None:
            continue
        if isinstance(v, dict):
            v = _fit(p.fixed_type, v)
        elif p.type == 'ENUM' and p.is_enum_flag:
            v = set(v)
        out[k] = v
    return out


def _fill(op, kw):
    for k, v in kw.items():
        try:
            if isinstance(v, dict):
                _fill(getattr(op, k), v)
            else:
                setattr(op, k, v)
        except (TypeError, ValueError, AttributeError):
            pass


def dotted(identifier):
    a, sep, b = identifier.partition("_OT_")
    return a.lower() + "." + b if sep else identifier


def operator_type(idname):
    a, _, b = idname.partition(".")
    try:
        return getattr(getattr(bpy.ops, a), b).get_rna_type()
    except (KeyError, AttributeError, RuntimeError):
        return None


def _call(idname, props):
    a, _, b = idname.partition(".")
    f = getattr(getattr(bpy.ops, a), b)
    if not f.poll():
        raise RuntimeError("%s cannot run now. Right mode? Right thing selected?" % operator_type(idname).name)
    return f('EXEC_DEFAULT', **_kwargs(idname, props))


class VIBECUT_OT_quick_run(bpy.types.Operator):
    """Run this button of yours"""
    bl_idname = "vibecut.quick_run"
    bl_label = "Run My Button"
    bl_options = {'REGISTER', 'UNDO', 'INTERNAL'}

    index: bpy.props.IntProperty(options={'HIDDEN'})

    @classmethod
    def description(cls, ctx, p):
        if not 0 <= p.index < len(ENTRIES):
            return ""
        e = ENTRIES[p.index]
        if e["kind"] == "script":
            return "Run the script " + e["file"]
        return "Do again: " + ", then ".join(_step_name(s) for s in e.get("steps", ()))

    def execute(self, ctx):
        if not 0 <= self.index < len(ENTRIES):
            return {'CANCELLED'}
        e = ENTRIES[self.index]
        if e["kind"] == "script":
            return self.script(e)
        for n, (idname, props) in enumerate(e["steps"]):
            try:
                if operator_type(idname) is None:
                    raise RuntimeError("%s is not in this Blender. Is its add-on on?" % idname)
                done = 'FINISHED' in _call(idname, props)
                why = "%s did nothing" % _step_name((idname, props))
            except (RuntimeError, TypeError) as err:
                done, why = False, str(err).strip().split("\n")[0]
            if not done:
                self.report({'WARNING'}, "Stopped at step %d of %d: %s" % (n + 1, len(e["steps"]), why))
                return {'FINISHED'} if n else {'CANCELLED'}
        return {'FINISHED'}

    def script(self, e):
        f = e["file"]
        if not os.path.isfile(f):
            self.report({'ERROR'}, "The script is gone: " + f)
            return {'CANCELLED'}
        try:
            with open(f, "rb") as h:
                code = compile(h.read(), f, "exec")
            exec(code, {"__name__": "__main__", "__file__": f})
        except (Exception, SystemExit) as err:
            traceback.print_exc()
            self.report({'ERROR'}, "%s: %s: %s" % (os.path.basename(f), type(err).__name__, err))
        return {'FINISHED'}


def _step_name(step):
    t = operator_type(step[0])
    return t.name if t is not None else step[0]


class VIBECUT_OT_quick_add_button(bpy.types.Operator):
    """Put this button or setting into the Quick tab of the sidebar"""
    bl_idname = "vibecut.quick_add_button"
    bl_label = "Add to VibeCut Quick Tab"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, ctx):
        return under_mouse(ctx) is not None

    def execute(self, ctx):
        e = under_mouse(ctx)
        if e is None:
            return {'CANCELLED'}
        if e in ENTRIES:
            self.report({'INFO'}, "%s is already there" % e["name"])
            return {'CANCELLED'}
        add(e)
        self.report({'INFO'}, "%s is now in the Quick tab, under My Buttons" % e["name"])
        return {'FINISHED'}


def under_mouse(ctx):
    op = getattr(ctx, "button_operator", None)
    if op is not None:
        idname = dotted(op.bl_rna.identifier)
        if idname.startswith("vibecut.quick_"):
            return None
        t = operator_type(idname)
        return None if t is None else dict(name=t.name or idname, kind="button", op=idname, props=read_props(op))
    ptr, prop = getattr(ctx, "button_pointer", None), getattr(ctx, "button_prop", None)
    if ptr is None or prop is None or not isinstance(ptr.id_data, bpy.types.Scene):
        return None
    try:
        where = "" if ptr == ptr.id_data else ptr.path_from_id()
    except ValueError:
        return None
    return dict(name=prop.name or prop.identifier, kind="setting", path=where, prop=prop.identifier)


def last_steps(ctx, count):
    ops = [o for o in ctx.window_manager.operators
           if not dotted(o.bl_idname).startswith("vibecut.quick_") and operator_type(dotted(o.bl_idname)) is not None]
    return [[dotted(o.bl_idname), read_props(o.properties)] for o in ops[-count:]] if count > 0 else []


class VIBECUT_OT_quick_add_last(bpy.types.Operator):
    """Make a button that does again what you did last, with the same numbers.
    Several steps can go into one button"""
    bl_idname = "vibecut.quick_add_last"
    bl_label = "Last Thing I Did"
    bl_options = {'INTERNAL'}

    count: bpy.props.IntProperty(name="How Many Steps", default=1, min=1, max=20,
                                 description="1 = only the last thing you did")
    label: bpy.props.StringProperty(name="Name", description="Empty: named after the first step")

    @classmethod
    def poll(cls, ctx):
        if last_steps(ctx, 1):
            return True
        cls.poll_message_set("Do something first (move, bevel, any button), then press this")
        return False

    def invoke(self, ctx, event):
        self.count, self.label = 1, ""
        return ctx.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, ctx):
        L = self.layout
        L.prop(self, "count")
        c = L.box().column(align=True)
        c.label(text="The button will do:")
        for i, s in enumerate(last_steps(ctx, self.count)):
            c.label(text="%d. %s" % (i + 1, _step_name(s)))
        L.prop(self, "label")

    def execute(self, ctx):
        steps = last_steps(ctx, self.count)
        if not steps:
            return {'CANCELLED'}
        name = self.label.strip() or _step_name(steps[0]) + (" + %d more" % (len(steps) - 1) if len(steps) > 1 else "")
        add(dict(name=name, kind="steps", steps=steps))
        return {'FINISHED'}


class VIBECUT_OT_quick_add_script(bpy.types.Operator):
    """Make a button that runs a Python script file. The file stays where it
    is: change it and the button does the new thing. Only add scripts you trust"""
    bl_idname = "vibecut.quick_add_script"
    bl_label = "Script File"
    bl_options = {'INTERNAL'}

    filepath: bpy.props.StringProperty(subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default="*.py", options={'HIDDEN'})

    def invoke(self, ctx, event):
        ctx.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, ctx):
        f = os.path.abspath(bpy.path.abspath(self.filepath))
        if not (os.path.isfile(f) and f.lower().endswith(".py")):
            self.report({'ERROR'}, "Choose a .py file")
            return {'CANCELLED'}
        name = os.path.splitext(os.path.basename(f))[0].replace("_", " ").strip().capitalize()
        add(dict(name=name, kind="script", file=f))
        return {'FINISHED'}


class VIBECUT_OT_quick_edit(bpy.types.Operator):
    """Rename, move or remove your buttons"""
    bl_idname = "vibecut.quick_edit"
    bl_label = "Edit My Buttons"
    bl_options = {'INTERNAL'}

    def execute(self, ctx):
        global _edit
        _edit = not _edit
        _redraw()
        return {'FINISHED'}


class VIBECUT_OT_quick_change(bpy.types.Operator):
    """Change this button"""
    bl_idname = "vibecut.quick_change"
    bl_label = "Change My Button"
    bl_options = {'INTERNAL'}

    index: bpy.props.IntProperty()
    what: bpy.props.EnumProperty(items=[('UP', "Move up", ""), ('DOWN', "Move down", ""),
                                        ('REMOVE', "Take it out of the list", ""), ('RENAME', "Give it another name", "")])
    label: bpy.props.StringProperty(name="Name")

    @classmethod
    def description(cls, ctx, p):
        return p.bl_rna.properties["what"].enum_items[p.what].name

    def invoke(self, ctx, event):
        if self.what == 'RENAME' and 0 <= self.index < len(ENTRIES):
            self.label = ENTRIES[self.index]["name"]
            return ctx.window_manager.invoke_props_dialog(self, title="Rename")
        return self.execute(ctx)

    def draw(self, ctx):
        self.layout.prop(self, "label")

    def execute(self, ctx):
        i, n = self.index, len(ENTRIES)
        if not 0 <= i < n:
            return {'CANCELLED'}
        if self.what == 'REMOVE':
            ENTRIES.pop(i)
        elif self.what == 'RENAME':
            if not self.label.strip():
                return {'CANCELLED'}
            ENTRIES[i]["name"] = self.label.strip()
        else:
            k = i + (-1 if self.what == 'UP' else 1)
            if not 0 <= k < n:
                return {'CANCELLED'}
            ENTRIES[i], ENTRIES[k] = ENTRIES[k], ENTRIES[i]
        save()
        _redraw()
        return {'FINISHED'}


def draw_entry(L, ctx, i, e):
    if e["kind"] == "button":
        t = operator_type(e["op"])
        if t is None:
            L.label(text=e["name"] + " (its add-on is off)", icon='ERROR')
            return
        _fill(L.operator(e["op"], text=e["name"]), _fit(t, e["props"]))
    elif e["kind"] == "setting":
        try:
            at = ctx.scene.path_resolve(e["path"]) if e["path"] else ctx.scene
            if e["prop"] not in at.bl_rna.properties:
                raise ValueError
        except (ValueError, AttributeError):
            L.label(text=e["name"] + " (not there now)", icon='ERROR')
            return
        L.prop(at, e["prop"], text=e["name"])
    else:
        L.operator("vibecut.quick_run", text=e["name"],
                   icon='FILE_SCRIPT' if e["kind"] == "script" else 'LOOP_FORWARDS').index = i


class VIBECUT_PT_my_buttons(bpy.types.Panel):
    """Your own buttons"""
    bl_label = "My Buttons"
    bl_idname = "VIBECUT_PT_my_buttons"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Quick"
    bl_order = 31

    def draw_header(self, ctx):
        self.layout.label(icon='SOLO_ON')

    def draw(self, ctx):
        L = self.layout
        if _problem:
            L.label(text=_problem, icon='ERROR')
        if not ENTRIES:
            c = L.column(align=True)
            c.scale_y = 0.8
            c.label(text="Right-click any button in Blender,")
            c.label(text="then Add to VibeCut Quick Tab.")
        c = L.column(align=True)
        for i, e in enumerate(ENTRIES):
            if not _edit:
                draw_entry(c, ctx, i, e)
                continue
            r = c.row(align=True)
            for what, icon, text in (('RENAME', 'GREASEPENCIL', e["name"]), ('UP', 'TRIA_UP', ""),
                                     ('DOWN', 'TRIA_DOWN', ""), ('REMOVE', 'X', "")):
                o = r.operator("vibecut.quick_change", text=text, icon=icon)
                o.index, o.what = i, what
        c = L.column(align=True)
        c.label(text="Add a button:")
        c.operator("vibecut.quick_add_last", icon='LOOP_FORWARDS')
        c.operator("vibecut.quick_add_script", icon='FILE_SCRIPT')
        if ENTRIES:
            L.operator("vibecut.quick_edit", text="Done" if _edit else "Edit My Buttons",
                       icon='CHECKMARK' if _edit else 'PREFERENCES', depress=_edit)


def _menu(self, ctx):
    if under_mouse(ctx) is not None:
        self.layout.separator()
        self.layout.operator("vibecut.quick_add_button", icon='SOLO_ON')


_classes = (VIBECUT_OT_quick_run, VIBECUT_OT_quick_add_button, VIBECUT_OT_quick_add_last, VIBECUT_OT_quick_add_script,
            VIBECUT_OT_quick_edit, VIBECUT_OT_quick_change, VIBECUT_PT_my_buttons)


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.types.UI_MT_button_context_menu.append(_menu)
    load()


def unregister():
    bpy.types.UI_MT_button_context_menu.remove(_menu)
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
