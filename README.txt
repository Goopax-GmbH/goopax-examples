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
The directory src/python/gray-scott shows how to use Goopax from Python. The GPU kernel is written in C++ with Goopax (gray-scott.cpp) and compiled into a small shared library together with the other examples. The Python script gray-scott.py loads this library with ctypes and does everything else: parameters, initial conditions, the time loop and the display. Only the Python standard library is needed, including tkinter for the window.

After building the examples, run

    python3 src/python/gray-scott/gray-scott.py

This shows the simulation live in a window. Click into the window to add new spots, press 1 to 4 to choose another pattern, r to restart, space to pause and q to quit. With --png, the script instead writes an overview of all four patterns to gray-scott.png. Run it with --help to see the options. If the library is somewhere else than in build/python/gray-scott/, give its path with --library.

The window needs tkinter with Tk 8.6 or newer. On some Linux systems, tkinter is a separate package (e.g. python3-tk). On macOS, the system Python (/usr/bin/python3) uses the outdated system Tk 8.5, which only shows a black window. Use Python from python.org, or from Homebrew together with python-tk (brew install python python-tk).
