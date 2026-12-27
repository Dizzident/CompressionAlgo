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

All crates build with a verdict. For all but `deflate`, `pack`, `app` and most of `unpack` it says that their code meets its contracts, which name the spec functions that the
round trips are about.

| Crate | What `bazel build` proves |
|---|---|
| `coder` | `Encoder::code` and `finish` write what `specs.enc` writes, and `Decoder::code` reads what `specs.dec` reads: the same bit, range and position in the stream. |
| `order1` | `compress(input) ≡ specs.compress input`, `decompress(stream, n) ≡ specs.decompress n stream`, and `round_trip(input) ≡ input` for every slice of bytes. |
| `coder64` | The fast engine's arithmetic coder: each call of `code`, `code_bits`, `code_byte` and `finish` writes, and each of the decoder's reads, what the spec says, for undamaged and damaged streams. Also the steps of `token.h`: `code16`, `code_digit` and `code_share`. |
| `numbers` | Its adaptive bits and whole numbers (`res_code`), the same way. |
| `predicted` | `there_and_back(m, m, values) ≡ Some values`: whatever the predictor `m`, what `coder64` encodes comes back, and isn't called damaged. |
| `blocks` | Restoring files that the fast engine cut into blocks, and archives in parts: `table` and `restore` give what the spec gives, or refuse what it refuses. What unpacks the inside of a block is a parameter. |
| `inside` | What a block holds: `unpack(packed) ≡ specs.unpack packed`, for the paths of the fast engine that are ported so far. It refuses blocks of any other path. |
| `steps` | `there_and_back`: whatever is made bit by bit, by a predictor that depends only on what is there so far, comes out of the bits that `coder64` wrote for it. |
| `few`, `bitmaps`, `gaps` | Three such predictors: for data of at most four byte values (`few.h`), for rows of bits (`bitcm.h`), and for numbers in increasing order (`fast.c`). |
| `ranks`, `units` | Data from ranks among the values that occur (`rank.h`), and records with columns of floats from whole numbers (`unit.h`). |
| `reading` | Reading a number, some numbers, so many bytes, or bytes behind their number, from a place on, or saying that they aren't there. |
| `choices` | Reading a stream bit by bit along a tree: what the code reads is what the spec's tree gives for the stream. `there-and-back` in its spec says for every tree that what was written comes back. |
| `samples`, `derived`, `tables` | Tables of numbers (`PATH_NUM` of `fast.c`): a segment with its three stages of foretelling, columns that a polynomial of others gives (`derive.h`), and the frame around both. |
| `pixels`, `planes`, `lattice`, `grid` | Pictures (`PATH_GRID` of `fast.c`): a sample from the mixture of four experts (`pixel.h`), a band of rows with the two predictors that know what is nearby (`grid_run`), channels that come from three hidden planes (`lattice.h`), and the frame around them. |
| `waves`, `lapped`, `sounds` | Sound that a lossy codec made of blocks that lap over each other (`lapped.h`, the other form of `PATH_NUM`): adding up the blocks to the last bit as C does, decoding them and what they leave of the samples, and the frame around them. |
| `repeats` | Data with its long repeats taken out (`PATH_BYTES`, `repeats.h`). |
| `circle`, `recent`, `distance`, `sorted` | Sorted data (`PATH_BWT`): undoing the sort and the reading by columns or fields, the two ways to code sorted bytes (`bwtcm.h`, `dc.h`), and the frame around them. |
| `lists`, `matches`, `digits`, `relations`, `past`, `contexts`, `asking`, `spelling`, `last` | The predictor of last bytes (`lastcm.h`, with `match.h`, `arith.h` and `relate.h`), a crate for each of its parts, and `last` for all of it. |
| `parted`, `either` | The parts that it cuts long data into, and the choice of `PATH_BWT` between sorting and this predictor, which may also go from the end to the start. |
| `places`, `jumps`, `links` | Distances that were stored as places (`PATH_REL`, `rel2abs.h`), jumps in the machine code of eleven kinds (`jumps.h`), and chains of records that hold places of each other, with the tables that list them (`links.h`): both directions. |
| `figures` | Whole numbers and decimals as text, and reading them. |
| `lines` | Text whose lines hold numbers (`PATH_TEXT`): the text with a mark for each number, and the numbers from their table: the way back. |
| `columns` | Bytes in records, each foretold by the one above and the one before, where columns of noise are sent as they are (`PATH_CM`, `reccm.h`). |
| `differences`, `words`, `decimals` | Text that is written another way: numbers as what they differ by from the last one like them (`PATH_DIFF`, `numtext.h`), common words as one or two bytes (`PATH_WORDS`, `words.h`), and long decimals as the short ones that they came from (`PATH_DECIMALS`, `decimals.h`): the way back. |
| `wraps` | Text that a program wrapped to a width (`PATH_WRAP`, `wrap.h`), in both directions: `restore` puts the line breaks back, and `joined` takes them out, as the packer does. |
| `headers` | Reading a number between limits, as many of these begin, and words of 4 bytes. |
| `deflate` | Restoring zip-style streams (deflate and LZW) from their texts and notes has no undefined behavior, for any input. It has no contract yet. |
| `unpack` | The same for restoring what the Python engine packed, with all of its 16 predictors and all three back ends. Two things are proved beyond that: a file without the mark of a checksum is refused (`unsealed`), and what comes out has the checksum that ends the file, which is the CRC-32 of zip (`sealed`). |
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

`blocks` is the restoring half of `prototype/fast/blocks.h`, without its threads. How much memory a block may take is read here and enforced in `inside`. `specs/Format.antt` says what is accepted and what it means, in
the steps of the C code. What is proved, in `specs/Theorems.antt` and `specs/Writing.antt`:

- **Each block claims more memory than 32 MiB and 8 bytes for each of its own** (`accepted`), since none takes less. C goes by these claims when it restores many
  blocks at once, so it refuses smaller ones too.
- **The blocks cover the file exactly once,** in order and without a gap (`accepted`, `covered`), for every table that is accepted, damaged or not. Each has at least one
  byte and at most 64 MiB, stands inside the packed file, and begins where the one before has ended or later. After the last come 4 bytes, and then the end.
- **No number in the file leads to an overflow or to reading outside of the data.** The code is total and its contracts ask nothing of the bytes.
- **Joined parts are the packed file** (`slices-joined`, `pieces-hold`, and the contract of `Parts::get`): reading across parts gives what reading the joined file gives, and
  never asks a part for bytes that it doesn't have (`pieces-in`).
- **Every cut is refused** (`cut-refused`), whether in a number, a block or the last checksum, and so is every file with something behind its end (`longer-refused`).
- **What is written comes back** (`round_trip`): for every packer of block insides that can be undone, whatever it is, `restore` gives the file. This holds for 2 blocks or
  more of up to 64 MiB each, written as the spec's `written` does it. The packing half of `blocks.h` isn't ported, so that C writes the same is only tested.
  `stored-back` is an example of such a packer.
- **"It couldn't be read" is only said of a source that can't be read.** Which of the other reasons is given isn't proved, but compared with C.

- **The last checksum covers every number that restoring goes by** (`numbers-held`): if the bytes that it is made of are the same for two tables, so are all blocks'
  checksums and all their numbers of MiB. That is so since this port. Before, nothing covered how much memory a block takes, and with a wrong number there C restored
  too many blocks at once and ran out of memory.

No proof can say that all damage is noticed, since a checksum of 4 bytes may fit by chance.

`python3 engine/blocks_trial/compare.py 1 5 2000` makes up archives, whole, damaged, cut and swapped, and compares the tables, or the reasons for refusing, with
those of `blocks.h`. Then both restore archives whose blocks hold their data as it is or in pieces, whole and damaged: they have to write the same files, and nothing
but the file that was packed.

## What a block holds

`inside` is `unpack` of `prototype/fast/fast.c`: the length of the data, its checksum, and how it was packed, which begins with the number of a path. Paths may hold data
that another path packed. So far there are 20 of the 27 paths. `restore` restores each file whose blocks hold only these:

| Path | What it holds | What comes back |
|---|---|---|
| 0, STORE | data as it is | `whole-back` |
| 1, BYTES | data with its long repeats taken out | `repeated-back`, from `comes-back` in `repeats` |
| 2, NUM | rows of numbers, or of floats that are short decimals; or sound that a lossy codec made | `tabled-back`, from `segment-back` in `samples`, `derive-back` in `derived` and `data-back` in `tables`; for sound `sound-comes-back`, from `any-lengths` in `lapped` and `front-back` in `sounds` |
| 3, GRID | pictures: rows of pixels with up to four samples of one or two bytes | `picture-comes-back`, from `sample-reach` in `pixels`, `band-reach` in `planes` and `rows-back` in `grid`; with hidden planes `hidden-comes-back`, from `picture-reach` in `lattice` and `hidden-rows-back` in `grid` |
| 4, BWT | sorted data, or data foretold by its last bytes | `sorted-back`, from `comes-back` in `sorted`; `foretold-back`, from `comes-back` in `parted` |
| 5, TEXT | text whose numbers stand in a table | `lined-back`, from `comes-back` and `way-back` in `lines` and `raw-back` in `sorted`; `unlined-back` where no byte is left to mark a number |
| 6, CM | bytes in records of up to 2^20 bytes | `recorded-back`, from `comes-back` in `columns` |
| 8, REL | data whose distances were stored as places | `placed-back`, from `there-and-back` and `way-back` in `places` |
| 9, DIFF | text whose numbers were stored as differences | `differing-back`, from `comes-back` in `differences` |
| 11, WORDS | text whose words were stored as numbers | `worded-back`, from `text-back` in `words` |
| 12, FEW | data of at most four byte values, two bits each | `letters-back`, from `few-back` |
| 13, WRAP | text without the line breaks that a program put there | `wrapped-back`, from `comes-back` in `wraps` |
| 14, BITS | rows of bits, such as pages in black and white | `rows-back`, from `bitmaps-back` |
| 15, UNIT | records with columns of floats that are whole numbers times a unit | `united-back`, from `given-back` and `columns-back` |
| 16, TURN | words whose bytes were turned around | `turn-back` |
| 18, RANKS | numbers as ranks among the values that occur | `ranked-back`, from `words-back` and `gaps-back` |
| 19, JUMPS | machine code whose jumps were stored as places | `jumped-back`, from `comes-back` in `jumps` |
| 20, LINKS | records that lead to the next, and tables of them | `linked-back`, from `comes-back` in `links` |
| 21, DECIMALS | text whose long decimals were stored as short ones | `shortened-back`, from `comes-back` in `decimals` |
| 26, CUT | 2 to 1,024 pieces, each packed by itself | `cut-back` |

What is proved:

- **Nothing in a block leads to an overflow, to reading outside of the data or to going on for ever.** The code is total, and `unpack` asks nothing of the bytes. At most
  64 paths may hold each other, and none may give more than 1 GiB. C had neither limit before this port: a made-up file of 3.4 KB, whose paths held each other 780 deep,
  filled its stack, and one of 11 MB went on to fill all of the memory.
- **What the paths hold for each other stays within a limit:** what the block says that it takes, but at most 1,344 MiB and 8 bytes for each of its first 32 Mi bytes. The code
  counts as C's `hold` does, and refuses what goes beyond. Like C, it doesn't count the text with marks and the table of TEXT, which take at most 3 times the text and 512 bytes.
  The limit never changes what comes out, it only refuses (`gives-more`, and `table-more` in `tables`): what a block gives with some memory, it also gives with more. That the memory really taken stays below the limit isn't proved, as neither side counts what a path works with.
- **A path gives as many bytes as it is asked for** (`body-exact`, with `table-length` in `tables`, and `pixels-length` in `grid`), and what `unpack` gives has the length and the checksum that the block names (`came-right`).
- **What is written comes back,** by the theorems in the table. Each is about a writer in the spec. For UNIT it doesn't matter which whole numbers the packer tries: where one
  doesn't give the float, the float is sent as it is. For NUM the packer may choose the lists of values, the columns that others give, the weights and the parts, and with
  floats also the numbers, as those that don't give the float are corrected. `numbered-back` is the simplest such choice, for any data.
  For GRID the packer may choose the ranges of the samples, if all of a picture's have room, the changes of the weights in every row, and into how many bands it cuts. For every
  picture there is such a choice (`picture-can`). Where the channels of a picture come from hidden planes, the packer may choose the map, the planes, the tables and what is
  filled in, as long as the decoder accepts the numbers: every pixel that comes out wrong is mended. `hidden-wholes` and `hidden-halves` give such choices for each of the two kinds.
  For BYTES it may take out any repeats. For BWT it may read the data in any order that the format allows and cut the sorted bytes into any number of segments that it allows, or
  choose the list of contexts, the end to begin at and the places to learn from. One way isn't proved: sorted bytes that are coded with a tree, which has short codes for common ones.
  For sound it may choose the blocks, their curves and their numbers, since what they leave of the samples is coded too. There the theorem asks that the stream is shorter than 2^64 bytes.
  For REL and JUMPS the packer may choose any of the ways that the format can say, for any data. For LINKS it may choose the chains and how each field follows, with three conditions
  that C's packer keeps: a chain's records hold all of its fields, no field follows from itself in its own record, and a table stands apart from the first 16 bytes of each record that it lists.
  Chains may lie across each other, since the last step of packing is the first that is undone.
  For DIFF the packer may choose the three ways to say what the last number in the same place is, from how many digits on numbers count, the bytes behind which they don't, and any mark that is no digit,
  no minus and no point. Then any text comes back, if storing it takes at most a sixteenth more than the text.
  For WORDS and DECIMALS the text is given as pieces: words, each said in one of the ways that the format has, and the bytes between them. For any pieces that say a text, that
  text comes back. That each text has such pieces isn't stated, and for WORDS it isn't so for every choice of codes: a byte that has a code needs the one that says "as it is".
  For WRAP any text comes back, by whatever rules its breaks were taken out: also by rules that don't fit it, that change within a word, or that count bytes on one side and characters on the
  other. It only asks that the mark is a byte below 32 that doesn't end a line and isn't in the text. Without its breaks a text never gets longer (`no-longer`). This one is about the
  packer's own step and not just about a writer in the spec: `joined` is `wr_take` of `wrap.h`, and the comparison below checks that both give the same bytes. How the packer finds the rules
  isn't ported, and doesn't matter for this.
  For TEXT the text is given as pieces too: numbers, each with the form of its column, the bytes between them, and ends of lines. It comes back from any table that has these numbers
  at their places, whatever the table has where a line has fewer numbers than others. That each text has such pieces isn't stated.
  For CM the packer may choose any number of columns from 1 to 2^20 and 1 to 16 parts of at most 2^28 bytes, for any data.
  NUM, GRID, BYTES, TEXT, CM, FEW and BITS may stand at any depth below 5, since around rows only paths 0 and 4 may, REL, DIFF, JUMPS and LINKS at any below 4,
  WORDS below 3, WRAP below 2 and DECIMALS at 0.
  For NUM, GRID, TEXT, UNIT, RANKS, TURN, REL, DIFF, JUMPS, LINKS, WORDS, WRAP, DECIMALS and CUT the theorem asks that what the inner path holds comes back.
  `file-back` puts this together with `blocks`: for every packer whose blocks come back within the memory that they claim, so does the whole file. `stores` and `cuts` are two such packers.

- **The floats of NUM and GRID round as the spec's do, for any input.** `samples`, `derived`, `pixels` and `planes` compute in the same order as C, also with what is no
  number, and the contracts say float by float what comes out.

The port takes nothing that C refuses, as far as the comparisons below can tell. What stands around the rows of NUM and GRID is stored, sorted or foretold by its last bytes. A table
can't name more exceptions than it has numbers, no block may be packed to more than 1 MiB over its length, and sound may stand within sound 16 times. In one point the port refuses more: if damaged
bytes are such that no sort gives them, C restores something and finds the wrong checksum, and `circle` says at once that they aren't sorted data. The comparison builds a C decoder that says so too.

What isn't: that C's packers write what the spec's writers do. That is only tested (`packed.py`, below). Nor does a proof notice a wrong number that code and spec
share: a limit in `units` was 10 times what C has, and all of the proofs passed. The comparison with C showed it on its first block.

`python3 engine/inside_trial/compare.py 1 60 5000` makes up blocks that hold each other in these ways, whole and damaged, and compares with C what comes out, or why it
is refused. Where only the checksum is wrong, both get the right one and unpack the block again, so what comes out of damaged data is compared too.
`python3 engine/inside_trial/packed.py 100 FILE...` lets C pack made-up texts and pieces of files, and restores them with `inside`. Where a path that isn't ported holds a
part of one, that part stands there as it is instead.
`python3 engine/either_trial/compare.py 1 30 40` and `python3 engine/repeats_trial/compare.py 1 100 40` do the same for paths 4 and 1 alone, with data that C's own packers packed, and
`python3 engine/lapped_trial/compare.py 1 100 40` for the blocks of sound. `python3 engine/moves_trial/compare.py 1 100 40` does it for paths 8, 19 and 20, also with chains that lie across each other
and with a wrong number in what says how the data was changed. `python3 engine/texts_trial/compare.py 1 100 40` does it for paths 9, 11, 13 and 21, for 13 in both directions, and
`python3 engine/columns_trial/compare.py 1 60 300` for path 6. Path 5 is compared as part of whole blocks; with `LINES=100` in front all of them are such text. With `BIG=1` the pieces are large enough for several parts. `pieces/` has what these trials share.
`python3 engine/tables_trial/compare.py 1 30 200` and `python3 engine/samples_trial/compare.py 1 40 200` compare whole tables and single segments in the same way, and
`pixels_trial`, `planes_trial` and `lattice_trial` have such a `compare.py` for single planes, for bands of rows and for hidden planes.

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
| Container with its checksum, stored data | runs, `unpack`; the checksum is proved | runs, `pack` |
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

`app` is the application: `app c FILE PACKED` and `app d PACKED OUT`. It refuses a file without the mark of a checksum, since that is a single bit, and if it were damaged, nothing
would be checked. Only `trial d PACKED OUT` restores what has no checksum yet. The two engines are compared in both directions, by `prototype/port.py`:

- **What Python packs, the port restores.** A piece of each of the 34 datasets, packed with each predictor and back end: all 978 files came back.
- **What `app` packs, Python restores.** `trial` packs data in every way that `pack` has, whether it would win or not: the pieces gave 2,526 files, and 1,200 made-up inputs
  72,704 more. All came back. So did the 34 datasets whole and the 101 new files, from both decoders.
- **The sizes match.** Over the 34 datasets `app` comes to 9,305,289 bytes and Python to 9,306,657. Real files are within 0.5% of each other, but for jena.csv, which
  `app` packs 1.6% smaller. Both now add a checksum of 4 bytes, which [`RESULTS.md`](../prototype/results/RESULTS.md) doesn't count yet.

`app` packs about 40 KB/s, since it codes the best candidates in full, and restores 0.4 MB/s, on one thread with other programs running. After packing, `app` restores the
data and compares it. If that ever failed, it would store the data as it is and say so.

## Next

- `deflate`: turn its checks into proofs, function by function, so that it can't panic. Then its round trip.
- The fast engine's other paths and their predictors, which are what makes the results in the main README: first the ones that restore. Its coder, its blocks and the
  frame around the paths are done, and 20 of its 27 paths.
- Proofs for `unpack`, one predictor at a time: that it can't panic, then its round trip. Each needs only its twin and the proof that its code computes it.
