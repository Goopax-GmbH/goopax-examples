#!/usr/bin/env python3
"""
Gray-Scott reaction-diffusion: Python drives, Goopax computes.

There is no Python frontend for Goopax. This example shows how to combine the two anyway:
the GPU kernel is written in C++ with Goopax (gray_scott.cpp), and everything around it
(parameters, initial conditions, the time loop, colouring and image output) is written in Python.

gray_scott.cpp is compiled into a small shared library with a C interface. Python loads it with
ctypes, which is part of the Python standard library. No other Python packages are needed.

The library is taken from the first of these places:
1. the file given with --library,
2. the normal examples build (build/python/gray-scott/ in the examples directory), if it is
   up to date with the source files,
3. otherwise, this script builds it itself with CMake from this directory, and caches it.

The Gray-Scott model describes two chemicals U and V that diffuse and react (U + 2V -> 3V).
Depending on the feed rate F and the kill rate k, it forms coral-like growth, dividing cells,
labyrinths or patterns of holes. This program simulates four such parameter sets side by side
and shows it live in a window. With --png, it instead simulates all four parameter sets and
writes an overview image to a PNG file.

Requirements: Python 3.8 or newer with tkinter, CMake, a C++ compiler and Goopax. tkinter is
part of Python on Windows and macOS; on some Linux systems it is a separate package, for
example python3-tk. It is not needed with --png.

Usage:
    python3 gray-scott.py                   # live view in a window
    python3 gray-scott.py --size 512 --scale 1 --presets labyrinth
    python3 gray-scott.py --png             # writes gray-scott.png
    python3 gray-scott.py --png big.png --steps 20000 --size 512
    python3 gray-scott.py --list-devices
    python3 gray-scott.py --device 1

Controls in the live view:
    mouse click / drag   add new spots
    1 ... 4              restart with another parameter set (coral, mitosis, labyrinth, holes)
    r                    restart with random spots
    space                pause / continue
    q, Escape            quit

If CMake does not find Goopax, set the environment variable goopax_DIR to the Goopax
directory, as described in the Goopax README. If you have a licence file, put it in
<goopax>/share/goopax/licenses/ or set GOOPAX_LICENSE_PATH, and run once with --rebuild.
Without a licence file, the program stops after 2 minutes, which is enough for the defaults.
"""

import argparse
import array
import ctypes
import hashlib
import os
import platform
import random
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

# ----------------------------------------------------------------------------------------------
# Building and loading the C++ part (gray_scott.cpp)
# ----------------------------------------------------------------------------------------------

SOURCE_DIR = Path(__file__).resolve().parent
SOURCE_FILES = ["gray_scott.cpp", "CMakeLists.txt"]
LIBRARY_NAME = "gray_scott" + (".dll" if sys.platform == "win32" else ".so")


def cache_directory():
    if "GOOPAX_PYTHON_CACHE" in os.environ:
        return Path(os.environ["GOOPAX_PYTHON_CACHE"])
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "goopax-python"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "goopax-python"


def examples_build_library():
    """Returns the library from the normal examples build, if it exists and is up to date."""
    library = SOURCE_DIR.parents[2] / "build" / "python" / "gray-scott" / LIBRARY_NAME
    if not library.exists():
        return None
    newest_source = max((SOURCE_DIR / f).stat().st_mtime for f in SOURCE_FILES)
    if library.stat().st_mtime < newest_source:
        print("Ignoring " + str(library) + ", because it is older than the source files.")
        return None
    return library


def build_library(rebuild=False):
    """Builds the library with CMake, unless an up-to-date build is already in the cache."""
    # The cache key covers everything that affects the result.
    key = hashlib.sha256()
    for f in SOURCE_FILES:
        key.update((SOURCE_DIR / f).read_bytes())
    for value in (platform.platform(), os.environ.get("goopax_DIR", ""), os.environ.get("GOOPAX_LICENSE_PATH", "")):
        key.update(value.encode() + b"\0")
    build_dir = cache_directory() / ("gray-scott-" + key.hexdigest()[:16])
    library = build_dir / LIBRARY_NAME
    if library.exists() and not rebuild:
        return library

    print("Compiling the Goopax kernel library. The result is cached for later runs.")
    commands = [
        ["cmake", "-S", str(SOURCE_DIR), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
        ["cmake", "--build", str(build_dir), "--config", "Release"],
    ]
    for command in commands:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode != 0:
            print(result.stdout)
            sys.exit("Build failed. If Goopax was not found, set goopax_DIR to the Goopax directory.")
    if not library.exists():
        sys.exit("Build succeeded, but " + str(library) + " was not created.")
    return library


def find_library(args):
    if args.library:
        return Path(args.library).resolve()
    if not args.rebuild:
        library = examples_build_library()
        if library:
            return library
    return build_library(args.rebuild)


def load_library(path):
    """Loads the shared library and declares the C function signatures for ctypes."""
    if sys.platform == "win32":
        os.add_dll_directory(str(path.parent))
    lib = ctypes.CDLL(str(path))
    f32 = ctypes.c_float
    f32_ptr = ctypes.POINTER(ctypes.c_float)
    signatures = {
        "gs_last_error": (ctypes.c_char_p, []),
        "gs_device_count": (ctypes.c_int, []),
        "gs_device_name": (ctypes.c_char_p, [ctypes.c_int]),
        "gs_create": (ctypes.c_void_p, [ctypes.c_int, ctypes.c_uint, ctypes.c_uint]),
        "gs_destroy": (None, [ctypes.c_void_p]),
        "gs_get_device_name": (ctypes.c_char_p, [ctypes.c_void_p]),
        "gs_set_state": (ctypes.c_int, [ctypes.c_void_p, f32_ptr, f32_ptr]),
        "gs_get_state": (ctypes.c_int, [ctypes.c_void_p, f32_ptr, f32_ptr]),
        "gs_run": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_uint, f32, f32, f32, f32]),
        "gs_seed": (ctypes.c_int, [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]),
        "gs_get_image": (ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), f32]),
    }
    for name, (restype, argtypes) in signatures.items():
        func = getattr(lib, name)
        func.restype = restype
        func.argtypes = argtypes
    return lib


# ----------------------------------------------------------------------------------------------
# Python part
# ----------------------------------------------------------------------------------------------


class Simulation:
    """Python wrapper around one Gray-Scott simulation on the GPU."""

    def __init__(self, lib, device_index, width, height):
        self.lib = lib
        self.width = width
        self.height = height
        self.handle = lib.gs_create(device_index, width, height)
        if not self.handle:
            self.check(-1)

    def check(self, status):
        if status != 0:
            raise RuntimeError("Goopax: " + self.lib.gs_last_error().decode())

    def device_name(self):
        return self.lib.gs_get_device_name(self.handle).decode()

    @staticmethod
    def pointer(values):
        # Passes the memory of a Python array to C++ without copying.
        return (ctypes.c_float * len(values)).from_buffer(values)

    def set_state(self, u, v):
        self.check(self.lib.gs_set_state(self.handle, self.pointer(u), self.pointer(v)))

    def get_state(self):
        u = array.array("f", bytes(4 * self.width * self.height))
        v = array.array("f", bytes(4 * self.width * self.height))
        self.check(self.lib.gs_get_state(self.handle, self.pointer(u), self.pointer(v)))
        return u, v

    def run(self, steps, diff_u, diff_v, feed, kill):
        self.check(self.lib.gs_run(self.handle, steps, diff_u, diff_v, feed, kill))

    def seed(self, x, y, radius):
        self.check(self.lib.gs_seed(self.handle, x, y, radius))

    def get_image(self, pixels, scale):
        """Fills the bytearray pixels with min(255, V * scale) for every cell."""
        buf = (ctypes.c_uint8 * len(pixels)).from_buffer(pixels)
        self.check(self.lib.gs_get_image(self.handle, buf, scale))

    def close(self):
        if self.handle:
            self.lib.gs_destroy(self.handle)
            self.handle = None


# Parameter sets (feed rate F, kill rate k). Diffusion rates are D_u = 1.0, D_v = 0.5.
PRESETS = {
    "coral": (0.0545, 0.062),
    "mitosis": (0.0367, 0.0649),
    "labyrinth": (0.029, 0.057),
    "holes": (0.039, 0.058),
}


def initial_state(width, height, rng):
    """U = 1 and V = 0 everywhere, with a few random squares where the reaction can start."""
    u = array.array("f", [1.0]) * (width * height)
    v = array.array("f", [0.0]) * (width * height)
    r = max(3, min(width, height) // 40)
    for _ in range(max(1, width * height // 2500)):
        cx = rng.randrange(width)
        cy = rng.randrange(height)
        for y in range(cy - r, cy + r):
            for x in range(cx - r, cx + r):
                i = (y % height) * width + (x % width)
                u[i] = 0.5 + 0.02 * rng.random()
                v[i] = 0.25 + 0.02 * rng.random()
    return u, v


# Colour gradient in Goopax colours, from dark green via light green to light beige.
GRADIENT = [(0.0, (31, 43, 42)), (0.3, (61, 89, 87)), (0.6, (168, 189, 33)), (1.0, (244, 241, 208))]


def make_palette():
    palette = []
    for i in range(256):
        t = i / 255
        for (t0, c0), (t1, c1) in zip(GRADIENT, GRADIENT[1:]):
            if t <= t1:
                a = (t - t0) / (t1 - t0)
                palette.append(bytes(round(c0[j] + a * (c1[j] - c0[j])) for j in range(3)))
                break
    return palette


def colourise(v, palette):
    """Converts concentrations of V (roughly 0 to 0.4) into RGB pixel data."""
    return b"".join(palette[min(255, int(x * 640.0))] for x in v)


def write_png(filename, width, height, rgb):
    """Minimal PNG writer, so that no image library is needed."""

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    stride = 3 * width
    raw = b"".join(b"\0" + rgb[y * stride:(y + 1) * stride] for y in range(height))
    with open(filename, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def tile_images(tiles, size, columns, gap=4):
    """Arranges square RGB tiles in a grid, separated by a light gap."""
    rows = (len(tiles) + columns - 1) // columns
    width = columns * size + (columns - 1) * gap
    height = rows * size + (rows - 1) * gap
    image = bytearray(b"\xff" * (3 * width * height))
    for n, tile in enumerate(tiles):
        x0 = (n % columns) * (size + gap)
        y0 = (n // columns) * (size + gap)
        for y in range(size):
            start = 3 * ((y0 + y) * width + x0)
            image[start:start + 3 * size] = tile[3 * y * size:3 * (y + 1) * size]
    return width, height, bytes(image)

class LiveView:
    """Shows one simulation in a tkinter window and updates it continuously."""

    def __init__(self, root, lib, args, names, palette):
        import tkinter

        self.root = root
        self.names = names
        self.size = args.size
        self.scale = args.scale
        self.frame_steps = args.frame_steps
        self.rng = random.Random(args.seed)
        self.sim = Simulation(lib, args.device, self.size, self.size)
        self.device = self.sim.device_name()
        self.preset = 0
        self.paused = False
        self.step_count = 0
        self.seconds = 0.0  # time spent in the simulation since the last title update
        self.steps = 0  # time steps since the last title update
        self.rate = 0.0  # million cell updates per second
        self.last_title = 0.0

        # One translation table per colour channel: byte value -> red, green or blue.
        self.tables = [bytes(colour[c] for colour in palette) for c in range(3)]
        n = self.size * self.size
        self.pixels = bytearray(n)
        self.rgb = bytearray(3 * n)
        self.ppm_header = b"P6 %d %d 255\n" % (self.size, self.size)

        self.frame_image = tkinter.PhotoImage(width=self.size, height=self.size)
        self.view = tkinter.PhotoImage(width=self.size * self.scale, height=self.size * self.scale)
        label = tkinter.Label(root, image=self.view, borderwidth=0, cursor="crosshair")
        label.pack()
        keys = "  ".join("%d: %s" % (i + 1, name) for i, name in enumerate(names[:9]))
        tkinter.Label(root, text=keys + "    click: add spots   r: restart   space: pause   q: quit").pack()

        label.bind("<Button-1>", self.on_click)
        label.bind("<B1-Motion>", self.on_click)
        root.bind("<Key>", self.on_key)
        root.protocol("WM_DELETE_WINDOW", self.quit)

        self.restart()
        root.after(0, self.frame)

    def restart(self):
        self.sim.set_state(*initial_state(self.size, self.size, self.rng))
        self.step_count = 0

    def on_click(self, event):
        x = min(self.size - 1, max(0, event.x // self.scale))
        y = min(self.size - 1, max(0, event.y // self.scale))
        self.sim.seed(x, y, max(3, self.size // 40))

    def on_key(self, event):
        if event.char in ("q", "\x1b"):
            self.quit()
        elif event.char == " ":
            self.paused = not self.paused
        elif event.char == "r":
            self.restart()
        elif event.char.isdigit() and 1 <= int(event.char) <= len(self.names):
            self.preset = int(event.char) - 1
            self.restart()

    def frame(self):
        frame_start = time.perf_counter()
        if not self.paused:
            feed, kill = PRESETS[self.names[self.preset]]
            start = time.perf_counter()
            self.sim.run(self.frame_steps, 1.0, 0.5, feed, kill)
            self.seconds += time.perf_counter() - start
            self.steps += self.frame_steps
            self.step_count += self.frame_steps

        # Goopax converts V into bytes, Python looks up the colours and builds a PPM image.
        self.sim.get_image(self.pixels, 640.0)
        for c in range(3):
            self.rgb[c::3] = self.pixels.translate(self.tables[c])
        self.frame_image.configure(data=self.ppm_header + bytes(self.rgb), format="PPM")
        self.view.tk.call(self.view, "copy", self.frame_image, "-zoom", self.scale, self.scale)

        now = time.perf_counter()
        if now - self.last_title > 0.5:
            self.last_title = now
            name = self.names[self.preset]
            if self.seconds > 0:
                self.rate = self.size * self.size * self.steps / self.seconds / 1e6
            self.steps = 0
            self.seconds = 0.0
            self.root.title(
                "Gray-Scott: %s (F=%.4f, k=%.4f)  step %d  %.0f million cell updates/s  %s%s"
                % (name, *PRESETS[name], self.step_count, self.rate, self.device, "  [paused]" if self.paused else "")
            )
        # Aim for at most 60 frames per second, so that the speed is similar on all devices.
        elapsed_ms = int((time.perf_counter() - frame_start) * 1000)
        self.root.after(max(1, 16 - elapsed_ms), self.frame)

    def quit(self):
        self.sim.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--png", nargs="?", const="gray-scott.png", metavar="FILE",
                        help="write an overview of all parameter sets to a PNG file instead of the live view "
                             "(default file name gray-scott.png)")
    parser.add_argument("--size", type=int, default=256, help="grid size per simulation (default 256)")
    parser.add_argument("--steps", type=int, default=10000, help="with --png: number of time steps (default 10000)")
    parser.add_argument("--frame-steps", type=int, default=20, help="live view: time steps per frame (default 20)")
    parser.add_argument("--scale", type=int, default=0, help="live view: zoom factor (default 2, or 1 for large grids)")
    parser.add_argument("--presets", default=",".join(PRESETS), help="comma-separated list of: " + ", ".join(PRESETS))
    parser.add_argument("--device", type=int, default=-1, help="device number (default: best device)")
    parser.add_argument("--list-devices", action="store_true", help="list the available devices and exit")
    parser.add_argument("--seed", type=int, default=1, help="random seed for the initial state")
    parser.add_argument("--rebuild", action="store_true", help="compile the C++ part again, e.g. after adding a licence")
    parser.add_argument("--library", help="use this gray_scott library instead of searching or building it")
    args = parser.parse_args()
    if args.scale <= 0:
        args.scale = 2 if args.size <= 384 else 1

    root = None
    if args.png is None and not args.list_devices:
        # Open the window first, so that a missing tkinter or display is reported immediately.
        try:
            import tkinter
        except ImportError:
            sys.exit("tkinter is not available. Install it (e.g. 'sudo apt install python3-tk'), "
                     "or use --png to write an image file instead.")
        try:
            root = tkinter.Tk()
        except tkinter.TclError as e:
            sys.exit("Cannot open a window (" + str(e) + "). Use --png to write an image file instead.")
        root.title("Gray-Scott: compiling...")

    lib = load_library(find_library(args))

    if args.list_devices:
        count = lib.gs_device_count()
        if count < 0:
            sys.exit("Goopax: " + lib.gs_last_error().decode())
        for i in range(count):
            print(i, lib.gs_device_name(i).decode())
        return

    names = [p.strip() for p in args.presets.split(",") if p.strip()]
    for name in names:
        if name not in PRESETS:
            sys.exit("Unknown preset '" + name + "'. Choose from: " + ", ".join(PRESETS))

    palette = make_palette()

    if root is not None:
        LiveView(root, lib, args, names, palette)
        root.mainloop()
        return

    rng = random.Random(args.seed)
    size = args.size
    tiles = []

    for name in names:
        feed, kill = PRESETS[name]
        sim = Simulation(lib, args.device, size, size)
        try:
            sim.set_state(*initial_state(size, size, rng))
            start = time.perf_counter()
            sim.run(args.steps, 1.0, 0.5, feed, kill)
            seconds = time.perf_counter() - start
            u, v = sim.get_state()
            print(
                "%-10s F=%.4f k=%.4f  %d steps in %.2f s (%.0f million cell updates per second) on %s"
                % (name, feed, kill, args.steps, seconds, size * size * args.steps / seconds / 1e6, sim.device_name())
            )
        finally:
            sim.close()
        tiles.append(colourise(v, palette))

    columns = 2 if len(tiles) == 4 else len(tiles)
    width, height, image = tile_images(tiles, size, columns)
    write_png(args.png, width, height, image)
    print("Wrote", args.png)


if __name__ == "__main__":
    main()
