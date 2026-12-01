#!/usr/bin/env python3
"""
Gray-Scott reaction-diffusion with a Goopax kernel in a Python module made with pybind11.

This is a variant of the example python/gray-scott/gray-scott.py. There, the C++ part has a
small C interface, which Python calls with ctypes. Here, the C++ part (gray-scott-pybind11.cpp)
uses pybind11 to become the Python module gray_scott. Its C++ class GrayScott is used from
Python like a normal Python class, with methods and properties, and C++ exceptions become
Python exceptions:

    import gray_scott
    print(gray_scott.devices())
    sim = gray_scott.GrayScott(256, 256)      # optional: device=1
    sim.feed, sim.kill = 0.029, 0.057
    sim.set_state(u, v)                       # sequences of 256 * 256 numbers
    sim.run(1000)
    u, v = sim.get_state()

pybind11 is only needed for building, e.g. 'pip install pybind11'. At run time, only the Python
standard library is needed, and the module must be used with the Python version it was built for.

The Gray-Scott model describes two chemicals U and V that diffuse and react (U + 2V -> 3V).
Depending on the feed rate F and the kill rate k, it forms coral-like growth, dividing cells,
labyrinths or patterns of holes. The program shows the simulation live in a window. With
--png, it instead simulates all four parameter sets and writes an overview to a PNG file.

Requirements: Python 3.8 or newer with tkinter (Tk 8.6). tkinter is part of the Python
installers from python.org. On some Linux systems it is a separate package, for example
python3-tk. With Homebrew on macOS, install python-tk. It is not needed with --png.

Building the examples (./build-all.sh) puts the module (gray_scott.cpython-...so, .pyd on Windows)
and a copy of this script into the build directory, next to the other example programs.

Usage, in the build directory:
    python3 gray-scott-pybind11.py              # live view in a window
    python3 gray-scott-pybind11.py --size 512 --scale 1 --presets labyrinth
    python3 gray-scott-pybind11.py --png        # writes gray-scott-pybind11.png
    python3 gray-scott-pybind11.py --png big.png --steps 20000 --size 512
    python3 gray-scott-pybind11.py --list-devices
    python3 gray-scott-pybind11.py --device 1

Controls in the live view:
    mouse click / drag   add new spots
    1 ... 4              restart with another parameter set (coral, mitosis, labyrinth, holes)
    r                    restart with random spots
    space                pause / continue
    q, Escape            quit
"""

import argparse
import array
import os
import random
import struct
import sys
import time
import zlib


def import_module():
    """Imports the C++ part. Building the examples puts it next to this script."""
    try:
        import gray_scott
    except ImportError as e:
        sys.exit("Cannot import the module gray_scott (" + str(e) + "). Build the examples first (./build-all.sh) "
                 "with pybind11 installed, and run build/gray-scott-pybind11.py with the same Python.")
    return gray_scott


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

    def __init__(self, root, gray_scott, args, names, palette):
        import tkinter

        self.root = root
        self.names = names
        self.size = args.size
        self.scale = args.scale
        self.frame_steps = args.frame_steps
        self.rng = random.Random(args.seed)
        self.sim = gray_scott.GrayScott(self.size, self.size, device=args.device)
        self.device = self.sim.device_name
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
            self.sim.feed, self.sim.kill = PRESETS[self.names[self.preset]]
            start = time.perf_counter()
            self.sim.run(self.frame_steps)
            self.seconds += time.perf_counter() - start
            self.steps += self.frame_steps
            self.step_count += self.frame_steps

        # Goopax converts V into bytes, Python looks up the colours and builds a PPM image.
        pixels = self.sim.image(640.0)
        for c in range(3):
            self.rgb[c::3] = pixels.translate(self.tables[c])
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
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--png", nargs="?", const="gray-scott-pybind11.png", metavar="FILE",
                        help="write an overview of all parameter sets to a PNG file instead of the live view "
                             "(default file name gray-scott-pybind11.png)")
    parser.add_argument("--size", type=int, default=256, help="grid size per simulation (default 256)")
    parser.add_argument("--steps", type=int, default=10000, help="with --png: number of time steps (default 10000)")
    parser.add_argument("--frame-steps", type=int, default=20, help="live view: time steps per frame (default 20)")
    parser.add_argument("--scale", type=int, default=0, help="live view: zoom factor (default 2, or 1 for large grids)")
    parser.add_argument("--presets", default=",".join(PRESETS), help="comma-separated list of: " + ", ".join(PRESETS))
    parser.add_argument("--device", type=int, default=-1, help="device number (default: best device)")
    parser.add_argument("--list-devices", action="store_true", help="list the available devices and exit")
    parser.add_argument("--seed", type=int, default=1, help="random seed for the initial state")
    args = parser.parse_args()
    if args.scale <= 0:
        args.scale = 2 if args.size <= 384 else 1

    root = None
    if args.png is None and not args.list_devices:
        # Open the window first, so that a missing tkinter or display is reported immediately.
        os.environ["TK_SILENCE_DEPRECATION"] = "1"  # we print our own hint below
        try:
            import tkinter
        except ImportError:
            sys.exit("tkinter is not available. Install it (e.g. 'sudo apt install python3-tk'), "
                     "or use --png to write an image file instead.")
        if tkinter.TkVersion < 8.6:
            # The Tk 8.5 that comes with macOS (used by /usr/bin/python3) only shows black windows.
            sys.exit("This Python uses Tk %s, which is too old (on macOS, the system Tk only shows a black "
                     "window). Use Python from python.org or Homebrew (brew install python-tk), "
                     "or use --png to write an image file instead." % tkinter.TkVersion)
        try:
            root = tkinter.Tk()
        except tkinter.TclError as e:
            sys.exit("Cannot open a window (" + str(e) + "). Use --png to write an image file instead.")
        root.title("Gray-Scott")

    gray_scott = import_module()

    if args.list_devices:
        for i, name in enumerate(gray_scott.devices()):
            print(i, name)
        return

    names = [p.strip() for p in args.presets.split(",") if p.strip()]
    for name in names:
        if name not in PRESETS:
            sys.exit("Unknown preset '" + name + "'. Choose from: " + ", ".join(PRESETS))

    palette = make_palette()

    if root is not None:
        LiveView(root, gray_scott, args, names, palette)
        root.mainloop()
        return

    rng = random.Random(args.seed)
    size = args.size
    tiles = []

    for name in names:
        feed, kill = PRESETS[name]
        sim = gray_scott.GrayScott(size, size, device=args.device)
        sim.feed, sim.kill = feed, kill
        sim.set_state(*initial_state(size, size, rng))
        start = time.perf_counter()
        sim.run(args.steps)
        seconds = time.perf_counter() - start
        u, v = sim.get_state()
        print(
            "%-10s F=%.4f k=%.4f  %d steps in %.2f s (%.0f million cell updates per second) on %s"
            % (name, feed, kill, args.steps, seconds, size * size * args.steps / seconds / 1e6, sim.device_name)
        )
        tiles.append(colourise(v, palette))

    columns = 2 if len(tiles) == 4 else len(tiles)
    width, height, image = tile_images(tiles, size, columns)
    write_png(args.png, width, height, image)
    print("Wrote", args.png)


if __name__ == "__main__":
    main()
