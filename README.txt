Building Example Programs
=========================

The following tools are required to build the example programs:
- cmake
- git
If they are not yet installed on your system, install them, and make sure the path to the executables is in the PATH variable.

We assume the following C++ compiler is installed, depending on your operating system:
- Linux: gcc or clang
- Windows: visual studio 2022
- MacOS/iOS: Xcode
- Android: android ndk

Run the script

    ./build-all.sh

or, on windows,

    build.bat

to fetch and build all required libraries (SDL3, OpenCV, boost, Eigen, glatter) that are not already installed on the system. Building the libraries may take a while. Then, the example programs are built.

If you prefer not to build external libraries, you can start cmake by hand:

    cmake -B build src
    cmake --build build

In this case, only those examples are build, for which all required libraries are found.

To run the cosmology example program, also read the comments at the top of file "cosmology/cosmology.cpp".


Cross-Compiling for iOS
-----------------------
To build for iOS, you also need to specify your developer team id (see https://developer.apple.com/help/account/manage-your-team/locate-your-team-id), and to pass some additional arguments. The following command will build for minimum iOS version 17.

    ./build-all.sh -G Xcode -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_XCODE_ATTRIBUTE_IPHONEOS_DEPLOYMENT_TARGET=17 -DAPPLE_DEVELOPER_TEAM=<your_developer_team_id>

Then, open build/goopax_examples.xcodeproj and install the programs manually.


Cross-Compiling for iOS Simulator
---------------------------------
To build for the iOS simulator, follow the steps for iOS, but with the additional -DCMAKE_OSX_SYSROOT=iphonesimulator option.


Cross-Compiling for Android
---------------------------
Set the ANDROID_NDK_ROOT environment variable to the location of the Android NDK.

Then run something like this:

    ./build-all.sh -G Ninja -DCMAKE_SYSTEM_NAME=Android -DCMAKE_SYSTEM_VERSION=25 -DCMAKE_ANDROID_ARCH_ABI=arm64-v8a -DCMAKE_POSITION_INDEPENDENT_CODE=1

For the graphical SDL-based example programs, shared libraries are created. They need to be further incorporated into an android app. For a simple test, (https://github.com/specpose/goopax-template-android) may be sufficient.


Python Example
--------------
The directory src/python/gray-scott shows how to use Goopax from Python. The GPU kernel is written in C++ with Goopax (gray-scott.cpp) and compiled into a small shared library when the examples are built. The Python script gray-scott.py loads this library with ctypes and does everything else: parameters, initial conditions, the time loop and the display. Only the Python standard library is needed, including tkinter for the window.

Building the examples puts the library (gray-scott.so, or gray-scott.dll on Windows) and a copy of gray-scott.py into the build directory, next to the other example programs (with Visual Studio or Xcode in build/Release). Run it there:

    cd build
    python3 gray-scott.py

This shows the simulation live in a window. Click into the window to add new spots, press 1 to 4 to choose another pattern, r to restart, space to pause and q to quit. With --png, the script instead writes an overview of all four patterns to gray-scott.png. Run it with --help to see the options.

The window needs tkinter with Tk 8.6 or newer. On some Linux systems, tkinter is a separate package (e.g. python3-tk). On macOS, the system Python (/usr/bin/python3) uses the outdated system Tk 8.5, which only shows a black window. Use Python from python.org, or from Homebrew together with python-tk (brew install python python-tk).

Python Example with pybind11
----------------------------
The directory src/python/gray-scott-pybind11 contains the same simulation, but the C++ part is a real Python module made with pybind11 (https://github.com/pybind/pybind11). Instead of C functions that Python calls with ctypes, gray-scott-pybind11.cpp contains a C++ class GrayScott, which Python uses like a normal Python class, with a constructor, methods and properties. C++ exceptions become Python exceptions, and C++ containers are converted to Python lists automatically:

    import gray_scott
    sim = gray_scott.GrayScott(256, 256)
    sim.feed, sim.kill = 0.029, 0.057
    sim.seed(128, 128, 6)
    sim.run(1000)
    u, v = sim.get_state()

pybind11 is only needed for building. Install it, for example, with "pip install pybind11", "sudo apt install pybind11-dev" or "brew install pybind11". If CMake does not find it, this example is skipped. Building the examples then puts the module (gray_scott.cpython-<version>-<platform>.so, or .pyd on Windows) and a copy of gray-scott-pybind11.py into the build directory:

    cd build
    python3 gray-scott-pybind11.py

The program is used in the same way as gray-scott.py. Unlike the ctypes library, the module only works with the Python version it was built for. CMake uses the first python3 it finds. To use another one, set it with -DPython_EXECUTABLE=/path/to/python3, for example ./build-all.sh -DPython_EXECUTABLE=/usr/local/bin/python3.
