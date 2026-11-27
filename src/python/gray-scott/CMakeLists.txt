# Python example gray-scott.py: the Goopax kernel is in gray-scott.cpp and is built as a
# shared library, which gray-scott.py loads with ctypes.
#
# Library and script are both put into the build directory, next to the other example
# programs, so that gray-scott.py finds the library in its own directory.

add_library(gray-scott MODULE gray-scott.cpp)
target_link_libraries(gray-scott goopax::goopax)
if (TARGET TBB::tbb)
  target_link_libraries(gray-scott TBB::tbb)
endif()
set_target_properties(gray-scott PROPERTIES
  PREFIX ""                    # gray-scott.so / gray-scott.dll, not libgray-scott.so
  CXX_VISIBILITY_PRESET hidden
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# Copy gray-scott.py next to the library (also after editing it).
add_custom_target(gray-scott-py ALL
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
  "${CMAKE_CURRENT_SOURCE_DIR}/gray-scott.py" "$<TARGET_FILE_DIR:gray-scott>"
  DEPENDS gray-scott)

if (WIN32)
  # On Windows, the Goopax DLL must be next to our DLL.
  add_custom_command(TARGET gray-scott POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${goopax_DIR}/../../../lib/libgoopax64.dll"
    "$<TARGET_FILE_DIR:gray-scott>")
endif()
