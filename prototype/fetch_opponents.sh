#!/bin/sh
# Downloads the strongest known compressors at pinned commits, and builds them into opponents/.
# opponents.py measures them. They are built for this CPU, so an archive should be decompressed
# on the machine that made it.
set -eu
cd "$(dirname "$0")"
mkdir -p opponents

fetch() {  # name, repository, commit
    if [ ! -d "opponents/$1/.git" ]; then
        mkdir -p "opponents/$1"
        git -C "opponents/$1" init -q
        git -C "opponents/$1" remote add origin "$2"
    fi
    git -C "opponents/$1" fetch -q --depth 1 origin "$3"
    git -C "opponents/$1" checkout -q FETCH_HEAD
}

# paq8px v218 and two later fixes, from 2026-12-16
fetch paq8px https://github.com/hxim/paq8px.git 397df34707fc33a6522038c611ed306484616ea4
# A fix: readlink does not end the path with a zero, so paq8px may read past it into old stack bytes
# and look for its word lists at a garbled path. Then -9LT archives sometimes fail to decompress, with
# an empty output and exit status 0. This changes no predictor, so archives are as before.
sed -i 's|if( readlink("/proc/self/exe", myFileName, PATH_MAX) != -1 ) {|ssize_t pathLength = readlink("/proc/self/exe", myFileName, PATH_MAX); if( pathLength != -1 ) { myFileName[pathLength] = 0;|' \
    opponents/paq8px/src/file/OpenFromMyFolder.cpp
cmake -S opponents/paq8px -B opponents/paq8px/out -DCMAKE_BUILD_TYPE=Release -DNATIVECPU=ON -DENABLE_THP=OFF
cmake --build opponents/paq8px/out -j
# Its flag T pre-trains with these word lists, which it looks for beside the program.
cp opponents/paq8px/build/english.dic opponents/paq8px/build/english.exp opponents/paq8px/build/english.emb \
    opponents/paq8px/out/

# cmix v21 and later fixes, from 2026-12-04
fetch cmix https://github.com/byronknoll/cmix.git e290217bbf893359f1a779aeca6b5548d109f0ed
make -C opponents/cmix -j CXX=clang++ cmix

# bsc 3.4.1, a block-sorting compressor, from 2026-11-18. Not in the table: the fast engine's bwt
# path is measured against its coder (FINDINGS.md, "A fast engine"), with `bsc e IN OUT -b16 -m0e2p`.
fetch libbsc https://github.com/IlyaGrebnov/libbsc.git 6542faafd0c235975e77e219c77f8227f770fe91
cmake -S opponents/libbsc -B opponents/libbsc/out -DCMAKE_BUILD_TYPE=Release -DBSC_ENABLE_NATIVE_COMPILATION=ON
cmake --build opponents/libbsc/out -j
