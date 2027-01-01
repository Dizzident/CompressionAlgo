// The predictor of the last bytes alone, which takes most of the time. fast.c has it too, so nobody needs this file. But of the compilers that were tried, Clang needs 8% less time for it, and
// GCC less for the rest. So each may do its part, and the archives are the same:
//   clang -O3 -march=native -c lastbytes.c -o lastbytes.o
//   cc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -DAPART -Ilib/libsais/include fast.c lastbytes.o lib/libsais/src/libsais.c -o fast -lzstd -lm
#define LAST_BYTES
#pragma GCC optimize ("fp-contract=off")        // as in fast.c
#ifdef __clang__
#pragma clang fp contract(off)
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef FAST_SWITCHES
#define SWITCH(name) getenv(name)
#else
#define SWITCH(name) ((const char *)0)
#endif
#include "mix8.h"
#include "bwtcm.h"
#include "coder.h"
#include "lastcm.h"

static void last_bytes_tables(void) { bwtcm_tables(); pthread_once(&ln_once, ln_tables); op_tables(); }
__attribute__((visibility("hidden"))) void last_bytes_ready(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, last_bytes_tables);
}
