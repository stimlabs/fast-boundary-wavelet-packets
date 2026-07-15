cmake_minimum_required(VERSION 3.18)
project(fast-boundary-wavelet-packets LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BUILD_PYTHON_BINDINGS "Build Python bindings" OFF)

# ---------- LibTorch ----------
# Torch_DIR must point to the directory containing TorchConfig.cmake.
# For a standard download this is: <libtorch>/share/cmake/Torch
# Set via -DTorch_DIR=... or the TORCH_DIR environment variable.
if(DEFINED ENV{TORCH_DIR} AND NOT DEFINED Torch_DIR)
    set(Torch_DIR $ENV{TORCH_DIR})
endif()

# ---------- Python (early, needed for Torch auto-detection) ----------
if(BUILD_PYTHON_BINDINGS)
    if(DEFINED Python_EXECUTABLE)
        set(Python_EXECUTABLE "${Python_EXECUTABLE}" CACHE FILEPATH "Path to Python interpreter")
    endif()
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

    # Auto-detect Torch_DIR from Python's torch package.
    if(NOT DEFINED Torch_DIR)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c
                "import torch; print(torch.utils.cmake_prefix_path + '/Torch')"
            OUTPUT_VARIABLE Torch_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif()

    # Auto-detect pybind11_DIR from Python's pybind11 package.
    if(NOT DEFINED pybind11_DIR)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE pybind11_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif()
endif()

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# ---------- Stable-ABI target version ----------
# Gates the visible torch surface to the stable ABI subset at compile time.
# Without this the "stable" headers still see the full unstable API, so a
# non-stable symbol would compile clean; defining TORCH_TARGET_VERSION makes the
# stable-only promise enforced by the preprocessor rather than by convention.
#
# Encoding (per pytorch/extension-cpp): [MAJ 1B][MIN 1B][PATCH 1B][ABI TAG 5B].
# Version 2.10.0 = 0x020a000000000000 is the version floor we build against,
# which maximizes the range of runtime libtorch versions).
set(FBWP_TORCH_TARGET_VERSION 0x020a000000000000)

# Mark a target as stable-ABI-only: apply the version floor so the compiler
# enforces the stable subset. This MUST NOT be applied to any target that also
# includes the full ATen API (<torch/torch.h> or aoti_torch/utils.h): those
# headers hard-#error when TORCH_TARGET_VERSION is defined. The reference tests
# are such targets (they load .pt fixtures via torch::pickle_load and bridge
# aten<->stable), so they are deliberately left off this list.
function(fbwp_target_stable_abi target)
    target_compile_definitions(${target} PRIVATE
        TORCH_TARGET_VERSION=${FBWP_TORCH_TARGET_VERSION})
endfunction()

# ---------- Smoke test executable ----------
add_executable(check_build src/check_build.cpp)
target_link_libraries(check_build ${TORCH_LIBRARIES})

# ---------- Stable-ABI helpers self-test ----------
# Exercises include/stable_ops.hpp (the dispatch helpers used by the migration).
# Uses only the stable/headeronly headers plus the dispatcher shim symbols in
# libtorch; not linked against fbwp.
add_executable(test_stable_ops tests/test_stable_ops.cpp)
target_include_directories(test_stable_ops PRIVATE include)
target_link_libraries(test_stable_ops ${TORCH_LIBRARIES})
fbwp_target_stable_abi(test_stable_ops)
add_test(NAME test_stable_ops COMMAND test_stable_ops)

# ---------- Library ----------
add_library(fbwp src/wavelet.cpp src/sparse_math.cpp src/matrix_build.cpp src/orthogonalize.cpp src/transform.cpp)
set_target_properties(fbwp PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(fbwp PUBLIC include)
target_link_libraries(fbwp ${TORCH_LIBRARIES})
# fbwp is stable-ABI: pin the visible torch surface to the 2.10 floor so the
# library cannot silently depend on a newer stable API than it targets. This is
# PRIVATE (not PUBLIC) on purpose: the floor applies to fbwp's own translation
# units, but must not be forced onto consumers that use the full ATen API (the
# reference tests). Stable-only consumers opt in via fbwp_target_stable_abi().
fbwp_target_stable_abi(fbwp)

# ---------- Bindings ----------
if(BUILD_PYTHON_BINDINGS)
    find_package(pybind11 REQUIRED)
    find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH)

    pybind11_add_module(fbwp_python bindings/python_bindings.cpp bindings/torch_library.cpp)
    set_target_properties(fbwp_python PROPERTIES
        OUTPUT_NAME fbwp
        INSTALL_RPATH "$ORIGIN/torch/lib")
    target_include_directories(fbwp_python PUBLIC include bindings)
    target_link_libraries(fbwp_python PRIVATE fbwp ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})

    # torch_library.cpp is pure stable-ABI (STABLE_TORCH_LIBRARY), so it builds
    # under the version floor. python_bindings.cpp uses pybind/full ATen and must
    # NOT get the flag (TORCH_TARGET_VERSION hard-#errors against <torch/torch.h>).
    set_source_files_properties(bindings/torch_library.cpp PROPERTIES
        COMPILE_DEFINITIONS TORCH_TARGET_VERSION=${FBWP_TORCH_TARGET_VERSION})

    install(TARGETS fbwp_python LIBRARY DESTINATION .)
    install(FILES stubs/fbwp.pyi DESTINATION . RENAME fbwp.pyi)
endif()

# ---------- Tests ----------
enable_testing()
add_test(NAME check_build COMMAND check_build)

# Unit tests are stable-ABI-only (they use tests/stable_test_util.hpp, never the
# full ATen API), so they build under the version floor. Reference tests below
# are intentionally NOT marked stable — they need the full ATen API.
add_executable(test_wavelet tests/test_wavelet.cpp)
target_link_libraries(test_wavelet fbwp)
fbwp_target_stable_abi(test_wavelet)
add_test(NAME test_wavelet COMMAND test_wavelet)

add_executable(test_sparse_math tests/test_sparse_math.cpp)
target_link_libraries(test_sparse_math fbwp)
fbwp_target_stable_abi(test_sparse_math)
add_test(NAME test_sparse_math COMMAND test_sparse_math)

add_executable(test_matrix_build tests/test_matrix_build.cpp)
target_link_libraries(test_matrix_build fbwp)
fbwp_target_stable_abi(test_matrix_build)
add_test(NAME test_matrix_build COMMAND test_matrix_build)

add_executable(test_matrix_build_reference tests/test_matrix_build_reference.cpp)
target_link_libraries(test_matrix_build_reference fbwp)
target_include_directories(test_matrix_build_reference PRIVATE tests)
target_compile_definitions(test_matrix_build_reference PRIVATE
    TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
add_test(NAME test_matrix_build_reference COMMAND test_matrix_build_reference)

add_executable(test_orthogonalize tests/test_orthogonalize.cpp)
target_link_libraries(test_orthogonalize fbwp)
fbwp_target_stable_abi(test_orthogonalize)
add_test(NAME test_orthogonalize COMMAND test_orthogonalize)

add_executable(test_boundary_build_reference tests/test_boundary_build_reference.cpp)
target_link_libraries(test_boundary_build_reference fbwp)
target_include_directories(test_boundary_build_reference PRIVATE tests)
target_compile_definitions(test_boundary_build_reference PRIVATE
    TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
add_test(NAME test_boundary_build_reference COMMAND test_boundary_build_reference)

add_executable(test_transform tests/test_transform.cpp)
target_link_libraries(test_transform fbwp)
fbwp_target_stable_abi(test_transform)
add_test(NAME test_transform COMMAND test_transform)

add_executable(test_transform_reference tests/test_transform_reference.cpp)
target_link_libraries(test_transform_reference fbwp)
target_include_directories(test_transform_reference PRIVATE tests)
target_compile_definitions(test_transform_reference PRIVATE
    TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
add_test(NAME test_transform_reference COMMAND test_transform_reference)

add_executable(test_transform_2d_reference tests/test_transform_2d_reference.cpp)
target_link_libraries(test_transform_2d_reference fbwp)
target_include_directories(test_transform_2d_reference PRIVATE tests)
target_compile_definitions(test_transform_2d_reference PRIVATE
    TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
add_test(NAME test_transform_2d_reference COMMAND test_transform_2d_reference)
