# The engine in Rattle

This is the port of `prototype/` to [Rattle](../third_party/rattle), where every claim about a
round trip is a theorem that AnTT checks. Python stays the place to try predictors; a predictor moves here
once it has earned its place.

## How the proof is split

A compressor here is a predictor and a coder. The predictor gives the probability of each bit from the bits
before it, and the coder turns bits and probabilities into bytes. The round trip only needs the
decoder's predictor to give the same probabilities as the encoder's, so the proof splits in two:

1. **The coder, once for every predictor.** `coder/specs/Lib.antt` proves
   `round_trip : (m : List Bool → ℕ) → Predictor12 m → (bs : List Bool) → decode m (length bs) (encode m bs) ≡ bs`
   for the binary arithmetic coder of lpaq: 32-bit ranges, no carries, and a stream that ends with
   one byte. The key fact is that from any range, the window of four bytes that the encoder goes on to
   write lies in that range (`enc-fits`).
2. **Each predictor, as a function of the history.** A predictor's state is written once more in AnTT as a
   function of the bits so far, its *twin*. The predictor's code then proves that it computes its twin,
   and the coder's theorem does the rest. `order1/specs/Lib.antt` is the first: a table of 16-bit
   counters, indexed by the byte before and the bits of this byte so far. It proves
   `round_trip_bytes : (input : List ℕ) → Bytes input → decompress (length input) (compress input) ≡ input`.

The fast engine's coder has the same split, with 64-bit bounds: see [below](#the-fast-engines-coder).

The floating-point least squares of the grid coder ports as it is: `MaybeNan<f64>` has deterministic
arithmetic and no proof obligations, and a twin needs no more than that.

## Status

All crates build with a verdict. For `coder`, `order1`, `coder64`, `numbers`, `predicted` and `blocks` it says that their code meets its contracts, which
name the spec functions that the round trips are about.

| Crate | What `bazel build` proves |
|---|---|
| `coder` | `Encoder::code` and `finish` write what `specs.enc` writes, and `Decoder::code` reads what `specs.dec` reads: the same bit, range and position in the stream. |
| `order1` | `compress(input) ≡ specs.compress input`, `decompress(stream, n) ≡ specs.decompress n stream`, and `round_trip(input) ≡ input` for every slice of bytes. |
| `coder64` | The fast engine's arithmetic coder: each call of `code`, `code_bits`, `code_byte` and `finish` writes, and each of the decoder's reads, what the spec says, for undamaged and damaged streams. Also the steps of `token.h`: `code16`, `code_digit` and `code_share`. |
| `numbers` | Its adaptive bits and whole numbers (`res_code`), the same way. |
| `predicted` | `there_and_back(m, m, values) ≡ Some values`: whatever the predictor `m`, what `coder64` encodes comes back, and isn't called damaged. |
| `blocks` | Restoring files that the fast engine cut into blocks, and archives in parts: `table` and `restore` give what the spec gives, or refuse what it refuses. What unpacks the inside of a block is a parameter. |
| `deflate` | Restoring zip-style streams (deflate and LZW) from their texts and notes has no undefined behavior, for any input. It has no contract yet. |
| `unpack` | The same for restoring what the Python engine packed, with all of its 16 predictors and all three back ends. |
| `pack`, `app` | The same for packing, with 14 of the predictors, and for the application, which does both. |

`deflate` is the decoder's half of `prototype/fast/undeflate.h` and `unlzw.h`. It is in the Rust dialect, where a bad index or an overflow stops the
program instead of going on: that finds faults before anything is proved. `restore` is a driver that puts together what a debug build of the C engine
dumps, so that `prototype/fast/both.py` can compare the two decoders. They agree on all 1,519 streams in the benchmark's 25 datasets and the
101 new files. The port found two faults of the C engine
([what they were](../prototype/FINDINGS.md#what-the-port-to-rattle-found)).

`bench` is a driver around `order1`, and is not proved itself: it reads files, and prints each one's
size, its stream's size, the milliseconds of each way, and whether the bytes came back.
`bazel build //engine/bench && bazel-bin/engine/bench/bench FILE..`. On the first MiB of the corpus it
codes about 45 MB/s each way. An order-1 predictor alone is far from the prototype, as expected: dickens
comes to 465,829 bytes against zip's 388,841, and x-ray to 632,078 against 710,919.

`prototype/native/coder.c` writes the same format as `coder/specs`, including the one-byte end.

## The fast engine's coder

`coder64` and `numbers` write the same bytes as `prototype/fast/coder.h`, and `coder64` also has the three steps that `prototype/fast/token.h` does by itself:
`tk_code` (`code16`), `tk_even` (`code_digit`) and the coding half of `tk_symbol` (`code_share`). What is proved, by the name in `coder64/specs/Lib.antt` if no other is given:

- **What was coded comes back.** `round_trip` says it of the spec, for any mix of bits, bytes and token.h's three steps, and any predictor that depends only on the
  values before, with p < 4096, or p < 65536 for `code16`, and with shares that rise (below). `there_and_back` in `predicted` is a program with that contract. It is generic, and a trait asks three things of a predictor: what it gives
  next, how it learns, and that p stays below 4096.
- **A whole number and its counters come back** (`number_round_trip` in `numbers`), for numbers below 2^63, in each of the 64 contexts. The steps of `predicted` are bits
  and bytes only, so a stream that mixes in whole numbers isn't yet one theorem.
- **Settling always ends,** after at most two rounds (`cut-settles`), and neither half of the range is ever empty for p from 0 to 4095 (`bit-bounds`). For
  p = 4096 that is false: `no-room` shows bounds between which a 0 has no room, and there the decoder always reads a 1. No caller passes 4096.
- **The same holds for token.h's steps:** no part is empty, and the decoder finds the part that was coded (`bit-bounds16`, `digit-undoes`, `share-undoes`). `code_share`
  asks that each of the 16 shares is at least 1 of 65536 and that they begin at 0 (`Shares`). In C they come from floats, so that is tested and not proved: over
  187 million steps the least share was 2, which is what `TK_FLOOR` is there for.
- **The end takes 1 to 4 bytes** (`end-length`), and zeros after them keep the decoder within the bounds (`end-fits`).
- **An undamaged stream is never called damaged** (`never_over`). The decoder gets at most 7 bytes beyond the end, and `coder_over` allows 8.
- **How long a stream can get** (`size`): at most 128/85 = 1.506 bytes for each bit, 2 for each byte and 4 for the end, for p from 1 to 4095. This one doesn't cover
  token.h's steps.
- **Damaged data stops nothing.** The decoder's contracts hold for any input, so it can't divide by zero, overflow or read outside the input.

Not proved: the speed, and the fast engine's predictors, `tk_symbol`'s included: what is proved of it begins once its shares are known.

`coder64_trial/compare.sh 1 5 3000` runs made-up steps through C and through the proved code, and compares the streams, the values, and what both make of
damaged streams. Three of its eight kinds of scripts steer the bounds to a multiple of 2^32, which is where such a coder can go wrong. One of them runs the real
`tk_symbol`, and gives its shares to the proved code.

## Files in blocks, and archives in parts

`blocks` is the restoring half of `prototype/fast/blocks.h`, without its memory limit and its threads. `specs/Format.antt` says what is accepted and what it means, in
the steps of the C code. What is proved, in `specs/Theorems.antt` and `specs/Writing.antt`:

- **The blocks cover the file exactly once,** in order and without a gap (`accepted`, `covered`), for every table that is accepted, damaged or not. Each has at least one
  byte and at most 1 GiB, stands inside the packed file, and begins where the one before has ended or later. After the last come 4 bytes, and then the end.
- **No number in the file leads to an overflow or to reading outside of the data.** The code is total and its contracts ask nothing of the bytes.
- **Joined parts are the packed file** (`slices-joined`, `pieces-hold`, and the contract of `Parts::get`): reading across parts gives what reading the joined file gives, and
  never asks a part for bytes that it doesn't have (`pieces-in`).
- **Every cut is refused** (`cut-refused`), whether in a number, a block or the last checksum, and so is every file with something behind its end (`longer-refused`).
- **What is written comes back** (`round_trip`): for every packer of block insides that can be undone, whatever it is, `restore` gives the file. This holds for 2 blocks or
  more of up to 1 GiB each, written as the spec's `written` does it. The packing half of `blocks.h` isn't ported, so that C writes the same is only tested.
  `stored-back` is an example of such a packer.
- **"It couldn't be read" is only said of a source that can't be read.** Which of the other reasons is given isn't proved, but compared with C.

- **The last checksum covers every number that restoring goes by** (`numbers-held`): if the bytes that it is made of are the same for two tables, so are all blocks'
  checksums and all their numbers of MiB. That is so since this port. Before, nothing covered how much memory a block takes, and with a wrong number there C restored
  too many blocks at once and ran out of memory.

No proof can say that all damage is noticed, since a checksum of 4 bytes may fit by chance. The C code and this one were compared on 100,000 made-up archives, whole, damaged,
cut and swapped: they found the same blocks, or refused for the same reason.

## Checking

From the repository's root, once `third_party/rattle/rattle/build/rattle` exists:

```sh
bazel run //engine/coder:coder.dev     # while working: open goals, and the text to answer them
bazel build //engine/coder //engine/order1   # the verdict
```

`coder/specs` imports nothing from Rattle, so its `antt-project.json` also checks it alone:
`(cd engine/coder && ../../third_party/rattle/rattle/build/cargo/release/antt check --no-cache specs)`.

Each loop's step and exit is a lemma in the crate's spec, stated over plain variables and the
equations that the code's facts give, so that an answer in `proofs/Lib.antt` is one call.

## The port's checklist

The final application does what the Python engine does: `compress`, and `decompress` of what either of the two wrote. So each piece can be tested
against Python, byte for byte, before anything is proved about it. Restoring comes first, since that is where a fault costs data.

| Piece of `prototype/engine` | Restores | Compresses |
|---|---|---|
| Arithmetic coder, 32-bit | proved, `coder` | proved, `coder` |
| Container with its checksum, stored data | runs, `unpack` | runs, `pack` |
| Back end: Deflate | runs, `unpack` | not needed: context mixing is always smaller |
| Back end: context mixing (`native/coder.c`) | runs, `unpack` (order 1 alone: proved, `order1`) | runs, `unpack` (order 1 alone: proved, `order1`) |
| Predictors: identity, alphabet, records, shuffle, delta, xor | runs, `unpack` | runs, `pack` |
| Predictors: dna, bwt | runs, `unpack` | not yet; neither ever won |
| Predictors: lpc, piecewise, waves | runs, `unpack` | runs, `pack` |
| Predictors: image, grid | runs, `unpack` | runs, `pack` |
| Predictors: lfsr, mt19937, lcg | runs, `unpack` | runs, `pack` |
| `analyze` and the search for the best predictor | not needed | runs, `pack`; other rules of thumb, as good |
| From the fast engine: zip-style streams (deflate, LZW) | runs, `deflate` | |

A piece goes through three steps: it runs and agrees with the prototype on every test file, it is proved never to panic, and its round trip is proved. Even at the
first step, the build proves that it can't misuse memory.

`app` is the application: `app c FILE PACKED` and `app d PACKED OUT`. The two engines are compared in both directions, by `prototype/port.py`:

- **What Python packs, `app` restores.** A piece of each of the 34 datasets, packed with each predictor and back end: all 978 files came back.
- **What `app` packs, Python restores.** `trial` packs data in every way that `pack` has, whether it would win or not: the pieces gave 2,526 files, and 1,200 made-up inputs
  72,704 more. All came back. So did the 34 datasets whole and the 101 new files, from both decoders.
- **The sizes match.** Over the 34 datasets `app` comes to 9,305,289 bytes and Python to 9,306,657. Real files are within 0.5% of each other, but for jena.csv, which
  `app` packs 1.6% smaller. Both now add a checksum of 4 bytes, which [`RESULTS.md`](../prototype/results/RESULTS.md) doesn't count yet.

`app` packs about 40 KB/s, since it codes the best candidates in full, and restores 0.4 MB/s, on one thread with other programs running. After packing, `app` restores the
data and compares it. If that ever failed, it would store the data as it is and say so.

## Next

- `deflate`: turn its checks into proofs, function by function, so that it can't panic. Then its round trip.
- The fast engine's other paths and their predictors, which are what makes the results in the main README: first the ones that restore. Its coder and the reading of its blocks
  are done.
- Proofs for `unpack`, one predictor at a time: that it can't panic, then its round trip. Each needs only its twin and the proof that its code computes it.
