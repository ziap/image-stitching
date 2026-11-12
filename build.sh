#!/bin/sh -xe

CXX="${CXX:-clang++}"

CXXFLAGS="-std=c++20 -O3 -Wall -Wextra -pedantic -Wvla -Wdouble-promotion"
# Vendored headers are included as system headers so their warnings stay quiet.
INCLUDES="-Isrc -isystem vendor"

mkdir -p build

SRCS="$(ls src/*.cpp)"

$CXX $CXXFLAGS $INCLUDES -o build/stitch $SRCS
