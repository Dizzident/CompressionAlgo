#!/bin/bash
# compare.sh FROM TO CASES [MODE...]: runs the same scripts of coder steps through prototype/fast/coder.h and through the proved coder, for the seeds
# FROM to TO: the streams, the decoded values, and what both make of damaged streams have to be the same. Stops at a difference. C runs with its
# checks for memory and undefined behavior, and with buffers that move whenever they grow.
# Modes: 0 any bits and bytes, 1 and 6 bounds that close in on a multiple of 2^32, 2 even bits and bytes, 3 up to 30,000 of one bit (slow: a hundredth
# of the cases), 4 whole numbers, 5 up to 5 steps, 7 the steps of token.h with the shares that its tk_symbol finds. Set TMPDIR if /tmp is small. FAST
# is the folder of another version of the C code.
set -e
cd "$(dirname "$0")/../.."
FAST=${FAST:-prototype/fast}
from=$1 to=$2 cases=$3; shift 3
[ $# -gt 0 ] || set -- 0 1 2 3 4 5 6 7
nice bazel build --jobs=4 //engine/coder64_trial 2> /dev/null
R=$PWD/bazel-bin/engine/coder64_trial/coder64_trial
D=$(mktemp -d); trap 'rm -r "$D"' EXIT
export ASAN_OPTIONS=detect_leaks=0
cc -O1 -g -fsanitize=address,undefined -march=native -DCODER_SMALL -I"$FAST" -Wno-unknown-pragmas -w engine/coder64_trial/steps.c -o "$D/steps" -lm
call='    below[16] = 65536;'
[ "$(grep -cxF "$call" "$FAST/token.h")" = 1 ] || { echo "token.h has changed, so compare.sh has to: $call"; exit 1; }
sed "s/^    below\[16\] = 65536;\$/& TK_WATCH(below, \&v, c);/" "$FAST/token.h" > "$D/token.h"
cc -O1 -g -fsanitize=address,undefined -march=native -DCODER_SMALL -I"$D" -I"$FAST" -Wno-unknown-pragmas -Wno-psabi -w engine/coder64_trial/tokens.c -o "$D/tokens" -lm -lpthread
total=0
for seed in $(seq "$from" "$to"); do
  for mode in "$@"; do
    n=$cases; [ "$mode" = 3 ] && n=$((cases / 100 + 1))
    if [ "$mode" = 7 ]; then
      "$D/tokens" "$seed" "$n" "$D/ops" "$D/c" "$D/cv" "$D/ops2" "$D/h" "$D/hv" 2> "$D/log" || { echo "seed $seed, mode 7: C fails"; tail -3 "$D/log"; exit 1; }
      for x in e:ops:r:c d:ops:c:cv d:ops2:h:hv; do
        IFS=: read -r way ops one two <<< "$x"
        if [ "$way" = e ]; then "$R" e "$D/$ops" "$D/r"; else "$R" d "$D/$ops" "$D/$one" "$D/r"; fi
        cmp -s "$D/r" "$D/$two" || { echo "seed $seed, mode 7, $n cases: $x DIFFER"; exit 1; }
      done
      total=$((total + $(stat -c %s "$D/c"))); continue
    fi
    differ() { echo "seed $seed, mode $mode, $n cases: $1 DIFFER"; exit 1; }
    "$D/steps" gen "$seed" "$n" "$mode" "$D/ops" 2> /dev/null
    "$D/steps" e "$D/ops" "$D/c" 2> /dev/null; "$R" e "$D/ops" "$D/r"
    cmp -s "$D/c" "$D/r" || differ streams
    total=$((total + $(stat -c %s "$D/c")))
    "$D/steps" d "$D/ops" "$D/c" "$D/cv" 2> "$D/log"; "$R" d "$D/ops" "$D/r" "$D/rv"
    cmp -s "$D/cv" "$D/rv" || differ values
    grep -q " 0 wrong values, 0 times read too far" "$D/log" || differ "values and what was coded"
    "$D/steps" hurt "$seed" "$D/c" "$D/h"
    "$D/steps" d "$D/ops" "$D/h" "$D/cv" 2> /dev/null; "$R" d "$D/ops" "$D/h" "$D/rv"
    cmp -s "$D/cv" "$D/rv" || differ "values of damaged streams"
  done
done
echo "all the same: seeds $from to $to, modes $*, $total bytes of streams"
