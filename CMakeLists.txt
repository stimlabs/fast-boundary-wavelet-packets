cmake_minimum_required(VERSION 3.18)
project(fast-boundary-wavelet-packets LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BUILD_PYTHON_BINDINGS "Build the fbwp Python operator library" OFF)
option(FBWP_BUILD_TESTS "Build the C++ smoke/unit/reference test executables" ON)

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

# ---------- Torch discovery ----------
# The installed artifacts use ONLY the LibTorch stable ABI. They need torch's
# *headers* to compile, but must never link a libtorch variant: linking libtorch
# is exactly what welds a build to CPU/CUDA and produces the runtime
# `libtorch_cuda.so` load failure when the consumer picked a different variant.
# We therefore split header discovery from library linkage:
#
#   * Header include dirs + CXX11-ABI flag: always required (to compile fbwp and
#     the op library).
#   * Full libtorch libraries (${TORCH_LIBRARIES}): needed ONLY by the standalone
#     test executables, which are ordinary programs that must resolve torch
#     symbols at link time. They are never part of the installed wheel.
#
# When building only the Python op library we deliberately avoid
# find_package(Torch): it runs Caffe2's CUDA detection off the installed wheel
# and hard-fails on CPU-only machines. Instead we read the header paths straight
# from the torch Python package (the headers are identical across CPU/CUDA
# variants).
if(FBWP_BUILD_TESTS)
    # Torch_DIR must point to the directory containing TorchConfig.cmake.
    # For a standard download this is: <libtorch>/share/cmake/Torch
    # Set via -DTorch_DIR=... or the TORCH_DIR environment variable.
    if(DEFINED ENV{TORCH_DIR} AND NOT DEFINED Torch_DIR)
        set(Torch_DIR $ENV{TORCH_DIR})
    endif()
    # Fall back to the torch installed in the active Python environment (this is
    # what lets `make build BUILD_PYTHON_BINDINGS=1` work without TORCH_DIR).
    if(NOT DEFINED Torch_DIR)
        find_package(Python QUIET COMPONENTS Interpreter)
        if(Python_Interpreter_FOUND)
            execute_process(
                COMMAND "${Python_EXECUTABLE}" -c
                    "import torch; print(torch.utils.cmake_prefix_path + '/Torch')"
                OUTPUT_VARIABLE Torch_DIR
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
        endif()
    endif()
    find_package(Torch REQUIRED)
    set(FBWP_TORCH_INCLUDE_DIRS ${TORCH_INCLUDE_DIRS})
    string(APPEND CMAKE_CXX_FLAGS " ${TORCH_CXX_FLAGS}")
else()
    if(DEFINED Python_EXECUTABLE)
        set(Python_EXECUTABLE "${Python_EXECUTABLE}" CACHE FILEPATH "Path to Python interpreter")
    endif()
    find_package(Python REQUIRED COMPONENTS Interpreter)

    # torch's header directories (base + the C++ API include root).
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
            "import os,torch;i=os.path.join(os.path.dirname(torch.__file__),'include');print(i+';'+os.path.join(i,'torch','csrc','api','include'))"
        OUTPUT_VARIABLE FBWP_TORCH_INCLUDE_DIRS
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)

    # Match torch's libstdc++ ABI so our (header-only) uses of std types line up
    # with whatever torch is loaded at runtime.
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
            "import torch;print(1 if torch.compiled_with_cxx11_abi() else 0)"
        OUTPUT_VARIABLE FBWP_TORCH_CXX11_ABI
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    string(APPEND CMAKE_CXX_FLAGS " -D_GLIBCXX_USE_CXX11_ABI=${FBWP_TORCH_CXX11_ABI}")
endif()

# ---------- Library ----------
# fbwp is stable-ABI-only. It compiles against torch's headers but links NO
# libtorch: stable-ABI symbols are resolved at load time (op library) or by the
# linking executable (tests). Pinning the visible surface to the 2.10 floor
# (PRIVATE) keeps fbwp's own TUs from depending on a newer stable API than they
# target, without forcing the floor onto consumers that use full ATen (the
# reference tests).
add_library(fbwp src/wavelet.cpp src/sparse_math.cpp src/matrix_build.cpp src/orthogonalize.cpp src/transform.cpp)
set_target_properties(fbwp PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(fbwp PUBLIC include)
target_include_directories(fbwp SYSTEM PUBLIC ${FBWP_TORCH_INCLUDE_DIRS})
fbwp_target_stable_abi(fbwp)

# ---------- Python operator library ----------
if(BUILD_PYTHON_BINDINGS)
    # A plain module library: torch_library.cpp registers the ops with the
    # dispatcher via STABLE_TORCH_LIBRARY. It links fbwp (objects + headers) but
    # NO libtorch, so the resulting .so carries no DT_NEEDED on any torch
    # variant; the stable-ABI symbols resolve at load time against whatever torch
    # the importing process already loaded. This is what makes the artifact
    # portable across CPU/CUDA torch builds.
    add_library(fbwp_ops MODULE bindings/torch_library.cpp)
    target_link_libraries(fbwp_ops PRIVATE fbwp)
    target_include_directories(fbwp_ops PRIVATE include bindings)
    set_target_properties(fbwp_ops PROPERTIES PREFIX "lib" OUTPUT_NAME "fbwp_ops")
    fbwp_target_stable_abi(fbwp_ops)

    # Only the compiled library is installed by CMake; the pure-Python files
    # (__init__.py, __init__.pyi, py.typed) ship via [tool.scikit-build]
    # wheel.packages = ["python/fbwp"].
    install(TARGETS fbwp_ops LIBRARY DESTINATION fbwp)
endif()

# ---------- Tests ----------
if(FBWP_BUILD_TESTS)
    enable_testing()

    # Interface bundling the core library with the full libtorch libraries, for
    # the standalone test executables (which must resolve torch symbols at link
    # time). The installed op library never uses this.
    add_library(fbwp_testing INTERFACE)
    target_link_libraries(fbwp_testing INTERFACE fbwp ${TORCH_LIBRARIES})

    # ---------- Smoke test executable ----------
    add_executable(check_build src/check_build.cpp)
    target_link_libraries(check_build ${TORCH_LIBRARIES})
    add_test(NAME check_build COMMAND check_build)

    # ---------- Stable-ABI helpers self-test ----------
    # Exercises include/stable_ops.hpp (the dispatch helpers used by the
    # migration). Uses only the stable/headeronly headers plus the dispatcher
    # shim symbols in libtorch; not linked against fbwp.
    add_executable(test_stable_ops tests/test_stable_ops.cpp)
    target_include_directories(test_stable_ops PRIVATE include)
    target_link_libraries(test_stable_ops ${TORCH_LIBRARIES})
    fbwp_target_stable_abi(test_stable_ops)
    add_test(NAME test_stable_ops COMMAND test_stable_ops)

    # Unit tests are stable-ABI-only (they use tests/stable_test_util.hpp, never
    # the full ATen API), so they build under the version floor. Reference tests
    # below are intentionally NOT marked stable — they need the full ATen API.
    add_executable(test_wavelet tests/test_wavelet.cpp)
    target_link_libraries(test_wavelet fbwp_testing)
    fbwp_target_stable_abi(test_wavelet)
    add_test(NAME test_wavelet COMMAND test_wavelet)

    add_executable(test_sparse_math tests/test_sparse_math.cpp)
    target_link_libraries(test_sparse_math fbwp_testing)
    fbwp_target_stable_abi(test_sparse_math)
    add_test(NAME test_sparse_math COMMAND test_sparse_math)

    add_executable(test_matrix_build tests/test_matrix_build.cpp)
    target_link_libraries(test_matrix_build fbwp_testing)
    fbwp_target_stable_abi(test_matrix_build)
    add_test(NAME test_matrix_build COMMAND test_matrix_build)

    add_executable(test_matrix_build_reference tests/test_matrix_build_reference.cpp)
    target_link_libraries(test_matrix_build_reference fbwp_testing)
    target_include_directories(test_matrix_build_reference PRIVATE tests)
    target_compile_definitions(test_matrix_build_reference PRIVATE
        TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
    add_test(NAME test_matrix_build_reference COMMAND test_matrix_build_reference)

    add_executable(test_orthogonalize tests/test_orthogonalize.cpp)
    target_link_libraries(test_orthogonalize fbwp_testing)
    fbwp_target_stable_abi(test_orthogonalize)
    add_test(NAME test_orthogonalize COMMAND test_orthogonalize)

    add_executable(test_boundary_build_reference tests/test_boundary_build_reference.cpp)
    target_link_libraries(test_boundary_build_reference fbwp_testing)
    target_include_directories(test_boundary_build_reference PRIVATE tests)
    target_compile_definitions(test_boundary_build_reference PRIVATE
        TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
    add_test(NAME test_boundary_build_reference COMMAND test_boundary_build_reference)

    add_executable(test_transform tests/test_transform.cpp)
    target_link_libraries(test_transform fbwp_testing)
    fbwp_target_stable_abi(test_transform)
    add_test(NAME test_transform COMMAND test_transform)

    add_executable(test_transform_reference tests/test_transform_reference.cpp)
    target_link_libraries(test_transform_reference fbwp_testing)
    target_include_directories(test_transform_reference PRIVATE tests)
    target_compile_definitions(test_transform_reference PRIVATE
        TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
    add_test(NAME test_transform_reference COMMAND test_transform_reference)

    add_executable(test_transform_2d_reference tests/test_transform_2d_reference.cpp)
    target_link_libraries(test_transform_2d_reference fbwp_testing)
    target_include_directories(test_transform_2d_reference PRIVATE tests)
    target_compile_definitions(test_transform_2d_reference PRIVATE
        TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
    add_test(NAME test_transform_2d_reference COMMAND test_transform_2d_reference)
endif()
