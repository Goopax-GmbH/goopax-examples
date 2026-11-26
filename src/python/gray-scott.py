#!/usr/bin/env python3
"""
Gray-Scott reaction-diffusion: Python drives, Goopax computes.

There is no Python frontend for Goopax. This example shows how to combine the two anyway:
the GPU kernel is written in C++ with Goopax, and everything around it (parameters, initial
conditions, the time loop, colouring and image output) is written in Python.

The C++ source is embedded in this file as a string. On the first run it is compiled into a
small shared library with CMake, which finds Goopax in the same way as the other example
programs. The library is cached, so later runs start immediately. Python then loads it with
ctypes, which is part of the Python standard library. No other Python packages are needed.

The Gray-Scott model describes two chemicals U and V that diffuse and react (U + 2V -> 3V).
Depending on the feed rate F and the kill rate k, it forms coral-like growth, dividing cells,
labyrinths or patterns of holes. This program simulates four such parameter sets side by side and
writes the result to a PNG file.

Requirements: Python 3.8 or newer, CMake, a C++ compiler and Goopax.

Usage:
    python3 gray-scott.py                   # writes gray-scott.png
    python3 gray-scott.py --steps 20000 --size 512 --output big.png
    python3 gray-scott.py --list-devices
    python3 gray-scott.py --device 1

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
# C++ part: the Goopax kernel and a small C interface that Python can call through ctypes.
# ----------------------------------------------------------------------------------------------

CPP_SOURCE = r"""
#include <goopax>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

using namespace goopax;

namespace
{
std::string last_error;

std::vector<goopax_device>& all_devices()
{
    static std::vector<goopax_device> list = devices(env_ALL);
    return list;
}

struct gray_scott
{
    goopax_device device;
    unsigned int width;
    unsigned int height;

    // Concentrations of U and V. Two copies each, the kernel reads one and writes the other.
    buffer<float> u, v, u_new, v_new;

    kernel<void(const buffer<float>& u,
                const buffer<float>& v,
                buffer<float>& u_new,
                buffer<float>& v_new,
                float diff_u,
                float diff_v,
                float feed,
                float kill)>
        step;

    gray_scott(goopax_device device_, unsigned int width_, unsigned int height_)
        : device(device_)
        , width(width_)
        , height(height_)
        , u(device, width_ * height_)
        , v(device, width_ * height_)
        , u_new(device, width_ * height_)
        , v_new(device, width_ * height_)
    {
        // The grid size is a compile-time constant of the kernel.
        const unsigned int W = width;
        const unsigned int H = height;

        step.assign(device,
                    [W, H](const resource<float>& u,
                           const resource<float>& v,
                           resource<float>& u_new,
                           resource<float>& v_new,
                           gpu_float diff_u,
                           gpu_float diff_v,
                           gpu_float feed,
                           gpu_float kill) {
                        gpu_for_global(0, W * H, [&](gpu_uint k) // Parallel loop over all grid cells
                                       {
                                           gpu_uint x = k % W;
                                           gpu_uint y = k / W;

                                           // Neighbour coordinates with periodic boundaries.
                                           gpu_uint xm = (x + (W - 1)) % W;
                                           gpu_uint xp = (x + 1) % W;
                                           gpu_uint ym = ((y + (H - 1)) % H) * W;
                                           gpu_uint yp = ((y + 1) % H) * W;
                                           gpu_uint y0 = y * W;

                                           // 9-point Laplace operator: weight 0.2 for direct
                                           // neighbours, 0.05 for diagonal neighbours, -1 for the
                                           // cell itself.
                                           auto laplace = [&](const resource<float>& f) -> gpu_float {
                                               return 0.2f * (f[y0 + xm] + f[y0 + xp] + f[ym + x] + f[yp + x])
                                                      + 0.05f * (f[ym + xm] + f[ym + xp] + f[yp + xm] + f[yp + xp])
                                                      - f[k];
                                           };

                                           gpu_float uu = u[k];
                                           gpu_float vv = v[k];
                                           gpu_float reaction = uu * vv * vv; // U + 2V -> 3V

                                           u_new[k] = uu + diff_u * laplace(u) - reaction + feed * (1.f - uu);
                                           v_new[k] = vv + diff_v * laplace(v) + reaction - (feed + kill) * vv;
                                       });
                    });
    }

    void run(unsigned int steps, float diff_u, float diff_v, float feed, float kill)
    {
        // Kernel calls are asynchronous. They are queued on the device and executed in order.
        for (unsigned int s = 0; s < steps; ++s)
        {
            step(u, v, u_new, v_new, diff_u, diff_v, feed, kill);
            std::swap(u, u_new);
            std::swap(v, v_new);
        }
        device.wait_all();
    }
};

// Calls func and converts C++ exceptions into an error code, as exceptions must not
// propagate into Python.
template<class F>
int guarded(F func)
{
    try
    {
        func();
        return 0;
    }
    catch (const std::exception& e)
    {
        last_error = e.what();
    }
    catch (...)
    {
        last_error = "unknown error";
    }
    return -1;
}
}

EXPORT const char* gs_last_error()
{
    return last_error.c_str();
}

EXPORT int gs_device_count()
{
    int count = -1;
    guarded([&]() { count = static_cast<int>(all_devices().size()); });
    return count;
}

EXPORT const char* gs_device_name(int index)
{
    const char* name = "";
    guarded([&]() { name = all_devices().at(index).name(); });
    return name;
}

// device_index < 0 selects the default device.
EXPORT void* gs_create(int device_index, unsigned int width, unsigned int height)
{
    gray_scott* sim = nullptr;
    guarded([&]() {
        goopax_device device = (device_index < 0) ? default_device(env_ALL) : all_devices().at(device_index);
        sim = new gray_scott(device, width, height);
    });
    return sim;
}

EXPORT void gs_destroy(void* sim)
{
    delete static_cast<gray_scott*>(sim);
}

EXPORT const char* gs_get_device_name(void* sim)
{
    return static_cast<gray_scott*>(sim)->device.name();
}

EXPORT int gs_set_state(void* sim, const float* u, const float* v)
{
    return guarded([&]() {
        auto& s = *static_cast<gray_scott*>(sim);
        s.u.copy_from_host(u);
        s.v.copy_from_host(v);
    });
}

EXPORT int gs_get_state(void* sim, float* u, float* v)
{
    return guarded([&]() {
        auto& s = *static_cast<gray_scott*>(sim);
        s.u.copy_to_host(u);
        s.v.copy_to_host(v);
    });
}

EXPORT int gs_run(void* sim, unsigned int steps, float diff_u, float diff_v, float feed, float kill)
{
    return guarded([&]() { static_cast<gray_scott*>(sim)->run(steps, diff_u, diff_v, feed, kill); });
}
"""

# CMake project used to build the C++ part. It finds Goopax exactly like the other examples.
CMAKE_SOURCE = r"""
cmake_minimum_required(VERSION 3.15...4.1)
project(goopax_python_gray_scott LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
if (MSVC)
  add_compile_options(/bigobj /Zc:__cplusplus)
endif()

find_package(goopax REQUIRED PATHS ${GOOPAX_SEARCH_PATHS})

add_library(gray_scott MODULE gray_scott.cpp)
target_link_libraries(gray_scott goopax::goopax)

# Put the library into a fixed directory, also with multi-config generators like Visual Studio.
set_target_properties(gray_scott PROPERTIES
  PREFIX ""
  LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/lib>"
  RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/lib>")

if (WIN32)
  # On Windows, the Goopax DLL must be next to our DLL.
  add_custom_command(TARGET gray_scott POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${goopax_DIR}/../../../lib/libgoopax64.dll"
    "$<TARGET_FILE_DIR:gray_scott>")
endif()
"""


def library_suffix():
    # CMake names MODULE libraries .so on Linux and macOS, and .dll on Windows.
    return ".dll" if sys.platform == "win32" else ".so"


def cache_directory():
    if "GOOPAX_PYTHON_CACHE" in os.environ:
        return Path(os.environ["GOOPAX_PYTHON_CACHE"])
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "goopax-python"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "goopax-python"


def build_library(rebuild=False):
    """Compiles the C++ part, unless an up-to-date build is already in the cache."""
    search_paths = []
    if "goopax_DIR" in os.environ:
        search_paths.append(os.environ["goopax_DIR"])
    # Location of the Goopax package, if this file is in goopax-x.y.z/examples/src/python
    parents = Path(__file__).resolve().parents
    if len(parents) > 3:
        search_paths.append(str(parents[3]))

    key = hashlib.sha256(
        (CPP_SOURCE + CMAKE_SOURCE + platform.platform() + ";".join(search_paths)
         + os.environ.get("GOOPAX_LICENSE_PATH", "")).encode()
    ).hexdigest()[:16]
    build_dir = cache_directory() / ("gray-scott-" + key)
    library = build_dir / "build" / "lib" / ("gray_scott" + library_suffix())
    if library.exists() and not rebuild:
        return library

    print("Compiling the Goopax kernel library. The result is cached for later runs.")
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "gray_scott.cpp").write_text(CPP_SOURCE)
    (build_dir / "CMakeLists.txt").write_text(CMAKE_SOURCE)
    commands = [
        [
            "cmake",
            "-S", str(build_dir),
            "-B", str(build_dir / "build"),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGOOPAX_SEARCH_PATHS=" + ";".join(p.replace("\\", "/") for p in search_paths),
        ],
        ["cmake", "--build", str(build_dir / "build"), "--config", "Release"],
    ]
    for command in commands:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode != 0:
            print(result.stdout)
            sys.exit("Build failed. If Goopax was not found, set goopax_DIR to the Goopax directory.")
    if not library.exists():
        sys.exit("Build succeeded, but " + str(library) + " was not created.")
    return library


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--size", type=int, default=256, help="grid size per simulation (default 256)")
    parser.add_argument("--steps", type=int, default=10000, help="number of time steps (default 10000)")
    parser.add_argument("--presets", default=",".join(PRESETS), help="comma-separated list of: " + ", ".join(PRESETS))
    parser.add_argument("--device", type=int, default=-1, help="device number (default: best device)")
    parser.add_argument("--list-devices", action="store_true", help="list the available devices and exit")
    parser.add_argument("--seed", type=int, default=1, help="random seed for the initial state")
    parser.add_argument("--output", default="gray-scott.png", help="output file (default gray-scott.png)")
    parser.add_argument("--rebuild", action="store_true", help="compile the C++ part again, e.g. after adding a licence")
    args = parser.parse_args()

    lib = load_library(build_library(args.rebuild))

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
    write_png(args.output, width, height, image)
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
