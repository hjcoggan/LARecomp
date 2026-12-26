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

option(LARECOMP_BLOOD "Build the native ARM64 Vulkan rules with Blood" OFF)
if(LARECOMP_BLOOD)
    find_program(BLOOD_EXECUTABLE blood HINTS "${PROJECT_SOURCE_DIR}/out/blood-kit" REQUIRED)
    set(_blood_dir "${PROJECT_SOURCE_DIR}/blood")
    set(_archive "${CMAKE_CURRENT_BINARY_DIR}/libla_blood.a")
    set(_header "${CMAKE_CURRENT_BINARY_DIR}/la_blood.h")
    file(GLOB _blood_sources CONFIGURE_DEPENDS "${_blood_dir}/*.blood")
    add_custom_command(OUTPUT "${_archive}" "${_header}"
        COMMAND "${BLOOD_EXECUTABLE}" build la_barrier_table --release --emit staticlib
                --emit-header "${_header}" -o "${_archive}"
        WORKING_DIRECTORY "${_blood_dir}"
        DEPENDS ${_blood_sources} "${BLOOD_EXECUTABLE}" VERBATIM)
    add_custom_target(la_blood_build DEPENDS "${_archive}" "${_header}")
    add_library(la_blood STATIC IMPORTED)
    set_target_properties(la_blood PROPERTIES IMPORTED_LOCATION "${_archive}"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}"
        INTERFACE_COMPILE_DEFINITIONS LARECOMP_BLOOD=1)
    add_dependencies(la_blood la_blood_build)
    target_link_libraries(plume PRIVATE la_blood)
endif()
