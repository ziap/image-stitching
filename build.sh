#!/bin/sh -xe

# Panorama stitcher, CSC14120 Parallel Programming final project.
# Build script.
#
# Authors: Bui Huy Giap
# Sources and references:
#   - None.

# Any C++20 compiler; c++ is g++ on Ubuntu/Colab.
CXX="${CXX:-c++}"

# -mpopcnt: std::popcount becomes one POPCNT instruction (every x86-64 CPU
# since ~2008) instead of a slow libgcc call under GCC.
CXXFLAGS="-std=c++20 -O3 -mpopcnt -Wall -Wextra -pedantic -Wvla -Wdouble-promotion"
# Vendored headers are included as system headers so their warnings stay quiet.
INCLUDES="-Isrc -Igenerated -isystem vendor"

mkdir -p build generated

# Build and run the BRIEF pattern generator. Its output depends only on
# kBriefSeed, so regenerating on every build is safe.
$CXX $CXXFLAGS -Isrc -o build/gen_brief_pattern tools/gen_brief_pattern.cpp
build/gen_brief_pattern generated/brief_pattern.h

SRCS="$(ls src/*.cpp)"

$CXX $CXXFLAGS $INCLUDES -o build/stitch $SRCS

# README illustrations: build/render_stages <image_a> <image_b> <output_dir>
$CXX $CXXFLAGS $INCLUDES -o build/render_stages tools/render_stages.cpp

# Per-stage V0 timing: build/profile_v0 <image_a> <image_b> [--runs N] [--plan 1,2,3,4,5,6b]
$CXX $CXXFLAGS $INCLUDES -o build/profile_v0 tools/profile_v0.cpp
