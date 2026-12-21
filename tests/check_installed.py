import os

import bpy
import addon_utils

mod = next((m for m in addon_utils.modules() if m.__name__ == "vibecut"), None)
if mod is None:
    print("INSTALLED no: Blender does not see a vibecut add-on")
else:
    loaded_default, loaded = addon_utils.check("vibecut")
    if not loaded:
        addon_utils.enable("vibecut")
    files = sorted(f for f in os.listdir(os.path.dirname(mod.__file__)) if f.endswith(".py"))
    print("INSTALLED version %s, file %s, enabled before this check: %s, "
          "panels: %s, files: %s" % (
              ".".join(str(x) for x in mod.bl_info["version"]), mod.__file__, loaded,
              sorted(n for n in dir(bpy.types) if n.startswith("VIBECUT_PT_")),
              " ".join(files)))
