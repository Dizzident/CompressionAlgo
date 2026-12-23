#!/bin/sh
# Fetches the libraries that the fast engine builds with, at fixed commits, into fast/lib/.
set -eu
cd "$(dirname "$0")"
mkdir -p lib
fetch() {  # name url commit
    if [ ! -d "lib/$1/.git" ]; then
        git init -q "lib/$1"
        git -C "lib/$1" remote add origin "$2"
    fi
    git -C "lib/$1" fetch -q --depth 1 origin "$3"
    git -C "lib/$1" checkout -q FETCH_HEAD
}
# libsais 2.9.1: suffix arrays and the Burrows-Wheeler transform, both ways
fetch libsais https://github.com/IlyaGrebnov/libsais 1aae6344b8a58f00626f001b1fe33bdbecd5e469
