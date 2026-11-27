# Shared library with the Goopax kernel for the Python example gray-scott.py.
# It is loaded by gray-scott.py with ctypes.

add_library(gray-scott MODULE gray-scott.cpp)
target_link_libraries(gray-scott goopax::goopax)
if (TARGET TBB::tbb)
  target_link_libraries(gray-scott TBB::tbb)
endif()

# Name the library gray-scott.so (gray-scott.dll on Windows) and put it directly into this build
# directory, also with multi-config generators like Visual Studio, where gray-scott.py looks for it.
set_target_properties(gray-scott PROPERTIES
  PREFIX ""
  CXX_VISIBILITY_PRESET hidden
  LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>"
  RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>")

if (WIN32)
  # On Windows, the Goopax DLL must be next to our DLL.
  add_custom_command(TARGET gray-scott POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${goopax_DIR}/../../../lib/libgoopax64.dll"
    "$<TARGET_FILE_DIR:gray-scott>")
endif()
