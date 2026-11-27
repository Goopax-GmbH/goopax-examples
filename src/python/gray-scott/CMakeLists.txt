# Shared library with the Goopax kernel for the Python example gray-scott.py.
#
# This file works in two ways:
# - as part of the normal examples build (src/CMakeLists.txt adds this directory), or
# - stand-alone, when gray-scott.py builds the library itself with CMake.

cmake_minimum_required(VERSION 3.15...4.1)
project(goopax_python_gray_scott LANGUAGES CXX)

if (NOT TARGET goopax::goopax)
  # Stand-alone build: find Goopax in the same way as the other examples.
  set(CMAKE_CXX_STANDARD 20)
  if (MSVC)
    add_compile_options(/bigobj /Zc:__cplusplus)
  endif()
  find_package(goopax REQUIRED PATHS ../../../..)
endif()

add_library(gray_scott MODULE gray_scott.cpp)
target_link_libraries(gray_scott goopax::goopax)

# Name the library gray_scott.so (gray_scott.dll on Windows) and put it directly into the
# build directory, also with multi-config generators like Visual Studio, so that
# gray-scott.py can find it.
set_target_properties(gray_scott PROPERTIES
  PREFIX ""
  CXX_VISIBILITY_PRESET hidden
  LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>"
  RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>")

if (WIN32)
  # On Windows, the Goopax DLL must be next to our DLL.
  add_custom_command(TARGET gray_scott POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${goopax_DIR}/../../../lib/libgoopax64.dll"
    "$<TARGET_FILE_DIR:gray_scott>")
endif()
