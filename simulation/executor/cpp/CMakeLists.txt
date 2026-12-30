# The C++ executor: a static core library and the Python module `executor._executor_cpp`.
#
# Build from the activated `aeroviz` env (it has pybind11 and the Python the module is for):
#
#   conda activate aeroviz
#   cmake -S simulation/executor/cpp -B simulation/executor/cpp/build
#   cmake --build simulation/executor/cpp/build -j
#
# The module is written next to the Python package (`executor/_executor_cpp.<abi>.so`, git-ignored), so
# `from executor import _executor_cpp` finds it without an install step.
# The package's setuptools build does not know this project: build it again after each change here.

# 3.19: execute_process(COMMAND_ERROR_IS_FATAL) below.
cmake_minimum_required(VERSION 3.19)
project(autopilot_executor LANGUAGES CXX)

# ---- compiler settings
# C++17: std::array, std::string_view constexpr, [[noreturn]], inline variables.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Release by default: the point of this project is speed.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Floating point must stay IEEE, because the conformance check compares the tracks with the Python executor at 1e-6 m:
#   -ffp-contract=off  no fused multiply-add. An FMA rounds once where Python rounds twice.
#   no -ffast-math     it reorders sums and treats NaN as impossible; the laws pass NaN through as torch does.
#   no -march=native   it can switch FMA on, and a build must give the same numbers on every machine.
add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)

# ---- the constants header must be the generated text
# The header is generated from the Python constants (`gen_cpp_constants.py`). The build refuses to compile a stale one.
# Fix: ./py -m executor.gen_cpp_constants (the repository's lanes on PYTHONPATH: `import_roots.py`).
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
# MIRROR of `import_roots.LANES` (CMake reads no Python)
set(LANES_PATH "${REPO_ROOT}/simulation/geokit/src:${REPO_ROOT}/simulation:${REPO_ROOT}/data_pipe:${REPO_ROOT}/learning:${REPO_ROOT}/apps")
add_custom_target(check_constants ALL
  COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${REPO_ROOT}:${LANES_PATH}"
          ${Python_EXECUTABLE} -m executor.gen_cpp_constants --check
  WORKING_DIRECTORY ${REPO_ROOT}
  COMMENT "Checking include/autopilot/constants.hpp against the Python constants"
  VERBATIM)

# ---- the core: plain C++, no Python, no torch
add_library(autopilot_core STATIC
  src/frame.cpp
  src/plant.cpp
  src/laws.cpp
  src/inverse.cpp
  src/ends.cpp
  src/flight.cpp
  src/single.cpp
  src/batch.cpp)
# the terrain grid's lookup is the vocabulary's (`terrain/grid.hpp`): one lookup for the masks and the terrain contact
target_include_directories(autopilot_core PUBLIC include "${REPO_ROOT}/simulation/vocabulary/cpp/include")
# The core goes into a shared module, so its code must be position independent.
set_target_properties(autopilot_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
# The batch runs its flights on worker threads (`Batch`, `threads`).
find_package(Threads REQUIRED)
target_link_libraries(autopilot_core PUBLIC Threads::Threads)
add_dependencies(autopilot_core check_constants)

# ---- the Python module
# pybind11 is a pip package of the env; ask it where its CMake files are.
execute_process(
  COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_executor_cpp bindings/module.cpp)
target_link_libraries(_executor_cpp PRIVATE autopilot_core)
# Write the module into the package directory (executor/), for every build type.
set(AUTOPILOT_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set_target_properties(_executor_cpp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${AUTOPILOT_PACKAGE_DIR}"
  LIBRARY_OUTPUT_DIRECTORY_RELEASE "${AUTOPILOT_PACKAGE_DIR}"
  LIBRARY_OUTPUT_DIRECTORY_DEBUG "${AUTOPILOT_PACKAGE_DIR}"
  LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${AUTOPILOT_PACKAGE_DIR}")
