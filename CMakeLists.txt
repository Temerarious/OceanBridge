cmake_minimum_required(VERSION 3.20)
project(Gta6OceanBridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(gta6-ocean-bridge MODULE
    src/plugin.cpp
    src/boundary_patch.cpp
    src/path_injector.cpp
    src/bridge_streamer.cpp
    src/loader_bridge.cpp
    src/map_builder.cpp
    src/population_shifter.cpp
    src/property_system.cpp
    src/island_hub.cpp
)
target_include_directories(gta6-ocean-bridge PRIVATE
    src
    third_party/vise/include
)
target_link_libraries(gta6-ocean-bridge PRIVATE user32)
target_compile_definitions(gta6-ocean-bridge PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
)
set_target_properties(gta6-ocean-bridge PROPERTIES
    PREFIX ""
    SUFFIX ".asi"
    MSVC_RUNTIME_LIBRARY "MultiThreaded"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/out"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/out"
)
if(MSVC)
    target_compile_options(gta6-ocean-bridge PRIVATE /W3 /permissive- /utf-8)
endif()

add_executable(bridge_test tests/bridge_test.cpp src/map_builder.cpp src/loader_bridge.cpp)
target_include_directories(bridge_test PRIVATE src third_party/vise/include)
target_link_libraries(bridge_test PRIVATE user32)
target_compile_definitions(bridge_test PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
set_target_properties(bridge_test PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
if(MSVC)
    target_compile_options(bridge_test PRIVATE /W3 /permissive- /utf-8)
endif()
