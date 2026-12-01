# Python example gray-scott-pybind11.py: the Goopax kernel is in gray-scott-pybind11.cpp and is
# built as the Python module gray_scott with pybind11.
#
# pybind11 is only needed for building. Install it e.g. with 'pip install pybind11',
# 'apt install pybind11-dev' or 'brew install pybind11'. If it is not found, this example is skipped.
# The module only works with the Python version it was built for. To choose another Python,
# set Python_EXECUTABLE, e.g. cmake -DPython_EXECUTABLE=/usr/local/bin/python3 ...

find_package(Python 3.8 COMPONENTS Interpreter Development.Module)
if (Python_FOUND)
  # Also find pybind11 if it was installed with pip.
  execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_pip_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  find_package(pybind11 CONFIG QUIET HINTS "${pybind11_pip_dir}")
endif()
if (NOT pybind11_FOUND)
  message("not building target gray-scott-pybind11 [missing: pybind11]")
  return()
endif()
message("building target gray-scott-pybind11")

# Creates gray_scott.cpython-<version>-<platform>.so (.pyd on Windows).
pybind11_add_module(gray-scott-pybind11 MODULE gray-scott-pybind11.cpp)
target_link_libraries(gray-scott-pybind11 PRIVATE goopax::goopax)
if (TARGET TBB::tbb)
  target_link_libraries(gray-scott-pybind11 PRIVATE TBB::tbb)
endif()

# Put the module directly into the build directory, next to the other example programs.
set_target_properties(gray-scott-pybind11 PROPERTIES
  OUTPUT_NAME gray_scott
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# Copy gray-scott-pybind11.py next to the module (also after editing it).
add_custom_target(gray-scott-pybind11-py ALL
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
  "${CMAKE_CURRENT_SOURCE_DIR}/gray-scott-pybind11.py" "$<TARGET_FILE_DIR:gray-scott-pybind11>"
  DEPENDS gray-scott-pybind11)

if (WIN32)
  # On Windows, the Goopax DLL must be next to the module.
  add_custom_command(TARGET gray-scott-pybind11 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${goopax_DIR}/../../../lib/libgoopax64.dll"
    "$<TARGET_FILE_DIR:gray-scott-pybind11>")
endif()
