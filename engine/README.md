# The engine in Rattle

This is the port of `prototype/` to [Rattle](../third_party/rattle), where every claim about a
round trip is a theorem that AnTT checks. Python stays the place to try models; a model moves here
once it has earned its place.

## How the proof is split

A compressor here is a model and a coder. The model gives the probability of each bit from the bits
before it, and the coder turns bits and probabilities into bytes. The round trip only needs the
decoder's model to give the same probabilities as the encoder's, so the proof splits in two:

1. **The coder, once for every model.** `coder/specs/Lib.antt` proves
   `round_trip : (m : List Bool → ℕ) → Model12 m → (bs : List Bool) → decode m (length bs) (encode m bs) ≡ bs`
   for the binary arithmetic coder of lpaq: 32-bit ranges, no carries, and a stream that ends with
   one byte. The key fact is that from any range, the window of four bytes that the encoder goes on to
   write lies in that range (`enc-fits`).
2. **Each model, as a function of the history.** A model's state is written once more in AnTT as a
   function of the bits so far, its *twin*. The model's code then proves that it computes its twin,
   and the coder's theorem does the rest. `order1/specs/Lib.antt` is the first: a table of 16-bit
   counters, indexed by the byte before and the bits of this byte so far. It proves
   `round_trip_bytes : (input : List ℕ) → Bytes input → decompress (length input) (compress input) ≡ input`.

The floating-point least squares of the grid coder ports as it is: `MaybeNan<f64>` has deterministic
arithmetic and no proof obligations, and a twin needs no more than that.

## Status

All crates build with a verdict. For `coder` and `order1` it says that their code meets its contracts, which name the spec
functions that the round trips are about.

| Crate | What `bazel build` proves |
|---|---|
| `coder` | `Encoder::code` and `finish` write what `specs.enc` writes, and `Decoder::code` reads what `specs.dec` reads: the same bit, range and position in the stream. |
| `order1` | `compress(input) ≡ specs.compress input`, `decompress(stream, n) ≡ specs.decompress n stream`, and `round_trip(input) ≡ input` for every slice of bytes. |
| `deflate` | Restoring zip-style streams (deflate and LZW) from their texts and notes has no undefined behavior, for any input. It has no contract yet. |
| `unpack`, `app` | The same for restoring what the Python engine packed, with 13 of its 16 models and all three back ends. |

`deflate` is the decoder's half of `prototype/fast/undeflate.h` and `unlzw.h`. It is in the Rust dialect, where a bad index or an overflow stops the
program instead of going on: that finds faults before anything is proved. `restore` is a driver that puts together what a debug build of the C engine
dumps, so that `prototype/fast/both.py` can compare the two decoders. They agree on all 1,519 streams in the benchmark's 25 datasets and the
101 new files. The port found two faults of the C engine
([what they were](../prototype/FINDINGS.md#what-the-port-to-rattle-found)).

`bench` is a driver around `order1`, and is not proved itself: it reads files, and prints each one's
size, its stream's size, the milliseconds of each way, and whether the bytes came back.
`bazel build //engine/bench && bazel-bin/engine/bench/bench FILE..`. On the first MiB of the corpus it
codes about 45 MB/s each way. An order-1 model alone is far from the prototype, as expected: dickens
comes to 465,829 bytes against zip's 388,841, and x-ray to 632,078 against 710,919.

`prototype/native/coder.c` writes the same format as `coder/specs`, including the one-byte end.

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
| Container, stored data | runs, `unpack` | |
| Back end: Deflate | runs, `unpack` | |
| Back end: context mixing (`native/coder.c`) | runs, `unpack` (order 1 alone: proved, `order1`) | order 1 alone: proved, `order1` |
| Models: identity, dna, alphabet, bwt | runs, `unpack` | |
| Models: records, shuffle, delta, xor | runs, `unpack` | |
| Models: lpc, image | runs, `unpack` | |
| Models: lfsr, mt19937, lcg | runs, `unpack` | |
| Models: piecewise, waves | needs a fixed `cos`, `sin` and `pow` in Python first | |
| Models: grid | | |
| `analyze` and the search for the best model | not needed | |
| From the fast engine: zip-style streams (deflate, LZW) | runs, `deflate` | |

A piece goes through three steps: it runs and agrees with the prototype on every test file, it is proved never to panic, and its round trip is proved. Even at the
first step, the build proves that it can't misuse memory.

`app` is the application, `app d PACKED OUT` so far. `prototype/port.py` packs a piece of each of the 34 datasets with each ported model and back end in
Python, and `app` restored all 723 of them to the same bytes. `piecewise` and `waves` predict in floating point with numpy's functions, whose last bit
depends on the machine. The Python engine has to define those exactly before anything else can match it.

## Next

- A checksum in the container. The Python engine's format has none: of 4,488 damaged files `app` refused 2,559, but 1,846 gave other bytes without a word.
  None stopped it with a panic or kept it from ending.
- `deflate`: turn its checks into proofs, function by function, so that it can't panic. Then its round trip.
- The prototype's models, one at a time: the CM's contexts and mixers, the records model, and the grid
  coder. Each needs only its twin and the proof that its code computes it.
- A header with the length, so that `decompress` needs no `n` from outside.
