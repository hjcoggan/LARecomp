# Patch only the build copy. Leave the pinned upstream checkout untouched.
set(_src "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/plume/plume_vulkan.cpp")
set(_patch "${CMAKE_CURRENT_SOURCE_DIR}/cmake/plume-compact.patch")
set(_tbdr_patch "${CMAKE_CURRENT_SOURCE_DIR}/cmake/plume-tbdr.patch")
set(_compact_output "${CMAKE_CURRENT_BINARY_DIR}/plume_vulkan_compact_only.cpp")
set(_output "${CMAKE_CURRENT_BINARY_DIR}/plume_vulkan_compact.cpp")
find_program(LARECOMP_PATCH patch REQUIRED)
add_custom_command(OUTPUT "${_output}"
    COMMAND "${LARECOMP_PATCH}" --batch --fuzz=0 -o "${_compact_output}" "${_src}" -i "${_patch}"
    COMMAND "${LARECOMP_PATCH}" --batch --fuzz=0 -o "${_output}" "${_compact_output}" -i "${_tbdr_patch}"
    DEPENDS "${_src}" "${_patch}" "${_tbdr_patch}" "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/plume_tbdr.h" VERBATIM)
get_target_property(_sources plume SOURCES)
list(REMOVE_ITEM _sources plume_vulkan.cpp)
set_property(TARGET plume PROPERTY SOURCES "${_sources}" "${_output}")
target_include_directories(plume PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/gpu")
add_custom_target(larecomp_compact_plume DEPENDS "${_output}")
add_dependencies(plume larecomp_compact_plume)
