# PlatformIO post-script: also produce firmware.uf2, for drag-and-drop onto the HALBERD USB drive
# (double-tap the board's button). Same file DwenguinoBlockly gives you.
from pathlib import Path

Import("env")  # noqa: F821  (provided by PlatformIO/SCons)

fw = Path(env.PioPlatform().get_package_dir("framework-arduinoadafruitnrf52"))  # noqa: F821
uf2conv = fw / "tools" / "uf2conv" / "uf2conv.py"
family = "0xADA52840"

env.AddPostAction(  # noqa: F821
    "$BUILD_DIR/${PROGNAME}.hex",
    env.VerboseAction(  # noqa: F821
        f'"$PYTHONEXE" "{uf2conv}" -f {family} -c -o "$BUILD_DIR/${{PROGNAME}}.uf2" "$BUILD_DIR/${{PROGNAME}}.hex"',
        "Building $BUILD_DIR/${PROGNAME}.uf2",
    ),
)
