#!/usr/bin/env python3
"""Open the built app on a picture and see that the picture and its trace are on the screen.

    python studio/tools/open_app.py <the app's program> [--shot window.png] [--wait 120]

The app is started as a user starts it from a file manager, with the fox logo as its argument.
The fox is orange and nothing in the interface is, so the screen shows two orange shapes side
by side when the window has opened, the webview draws, the picture was read and the engine
has traced it. Needs Pillow and a screen; on Linux, run it under `xvfb-run`.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageGrab

SAMPLE = Path(__file__).resolve().parents[1] / "src-tauri/samples/worn-logo.jpg"
# The share of the screen that each of the two foxes covers at the least.
SMALLEST = 0.004


def foxes(shot: Image.Image) -> list[float]:
    """The share of the screen covered by each orange shape, from left to right."""
    r, g, b = shot.convert("RGB").split()
    near = [
        r.point(lambda v: 255 * (v > 215)),
        g.point(lambda v: 255 * (80 < v < 145)),
        b.point(lambda v: 255 * (v < 95)),
    ]
    orange = Image.merge("RGB", near).convert("L").point(lambda v: 255 * (v == 255))
    w, h = orange.size
    # Shares per column, then runs of columns that hold any: a gap ends a shape.
    columns = [sum(orange.crop((x, 0, x + 1, h)).histogram()[255:]) for x in range(w)]
    found, run = [], 0
    for n in [*columns, 0]:
        if n > h // 200:
            run += n
        elif run:
            found.append(run / (w * h))
            run = 0
    return [share for share in found if share >= SMALLEST]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("app", type=Path)
    ap.add_argument("--shot", type=Path, default=Path("window.png"))
    ap.add_argument("--wait", type=float, default=120, help="seconds to wait for the trace")
    args = ap.parse_args()

    app = subprocess.Popen([str(args.app.resolve()), str(SAMPLE)])
    seen: list[float] = []
    try:
        end = time.monotonic() + args.wait
        while time.monotonic() < end and len(seen) < 2:
            time.sleep(2)
            if app.poll() is not None:
                print(f"the app ended by itself with code {app.returncode}")
                return 1
            shot = ImageGrab.grab()
            shot.save(args.shot)
            seen = foxes(shot)
    finally:
        if app.poll() is None:
            app.terminate()
    print(f"screen {shot.size[0]}x{shot.size[1]}, orange shapes: " + (", ".join(f"{s:.1%}" for s in seen) or "none"))
    if len(seen) < 2:
        print("the picture and its trace are not both on the screen")
        return 1
    print("the app opened, drew its window and traced the picture")
    return 0


if __name__ == "__main__":
    sys.exit(main())
