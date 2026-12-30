# The masks in C++: a static core library and the Python module `vocabulary._masks_cpp`.
#
# Build from the activated `aeroviz` env (it has pybind11 and the Python the module is for):
#
#   conda activate aeroviz
#   cmake -S simulation/vocabulary/cpp -B simulation/vocabulary/cpp/build
#   cmake --build simulation/vocabulary/cpp/build -j
#
# The module is written next to the Python package (`vocabulary/_masks_cpp.<abi>.so`, git-ignored), so
# `from vocabulary import _masks_cpp` finds it without an install step.
# The package's setuptools build does not know this project: build it again after each change here.

cmake_minimum_required(VERSION 3.19)
project(instruction_masks LANGUAGES CXX)

# ---- compiler settings
# C++17: std::optional, structured bindings (`const auto [a, b] = ...`), inline variables.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Floating point must stay IEEE, because a mask is a comparison of numbers that numpy computed the same way before:
#   -ffp-contract=off  no fused multiply-add (an FMA rounds once where numpy rounds twice);
#   no -ffast-math     it reorders sums and treats NaN as impossible; the rules read NaN as "no level";
#   no -march=native   it can switch FMA on, and a build must give the same masks on every machine.
add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)

# ---- the core: plain C++, no Python
# Sources by category (README "Categories"): primitives first, then the masks built from them, then their composition.
add_library(masks_core STATIC
  src/primitives/course.cpp
  src/primitives/motion.cpp
  src/grammar/grammar.cpp
  src/procedure/legs.cpp
  src/procedure/procedure.cpp
  src/separation/separation.cpp
  src/compose/compose.cpp
  src/terrain/lookahead.cpp)
target_include_directories(masks_core PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(masks_core PUBLIC Threads::Threads)
# The core goes into a shared module, so its code must be position independent.
set_target_properties(masks_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- the Python module
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_masks_cpp bindings/module.cpp)
target_link_libraries(_masks_cpp PRIVATE masks_core)
# Write the module into the package directory (vocabulary/), for every build type.
set(VOCABULARY_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set_target_properties(_masks_cpp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${VOCABULARY_PACKAGE_DIR}"
  LIBRARY_OUTPUT_DIRECTORY_RELEASE "${VOCABULARY_PACKAGE_DIR}"
  LIBRARY_OUTPUT_DIRECTORY_DEBUG "${VOCABULARY_PACKAGE_DIR}"
  LIBRARY_OUTPUT_DIRECTORY_RELWITHDEBINFO "${VOCABULARY_PACKAGE_DIR}")
