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

All crates build with a verdict. For all but `deflate`, `restore`, `fast`, `pack`, `app` and most of `unpack` it says that their code meets its contracts, which name the spec functions that the
round trips are about.

| Crate | What `bazel build` proves |
|---|---|
| `coder` | `Encoder::code` and `finish` write what `specs.enc` writes, and `Decoder::code` reads what `specs.dec` reads: the same bit, range and position in the stream. |
| `order1` | `compress(input) ≡ specs.compress input`, `decompress(stream, n) ≡ specs.decompress n stream`, and `round_trip(input) ≡ input` for every slice of bytes. |
| `coder64` | The fast engine's arithmetic coder: each call of `code`, `code_bits`, `code_byte` and `finish` writes, and each of the decoder's reads, what the spec says, for undamaged and damaged streams. Also the steps of `token.h`: `code16`, `code_digit` and `code_share`. |
| `numbers` | Its adaptive bits and whole numbers (`res_code`), the same way. |
| `predicted` | `there_and_back(m, m, values) ≡ Some values`: whatever the predictor `m`, what `coder64` encodes comes back, and isn't called damaged. |
| `blocks` | Restoring files that the fast engine cut into blocks, and archives in parts: `table` and `restore` give what the spec gives, or refuse what it refuses. What unpacks the inside of a block is a parameter. |
| `inside` | What a block holds: `unpack(packed) ≡ specs.unpack packed`, for all 28 paths of the fast engine. |
| `whole` | A whole file, from one block or from several, block after block: `restore` writes what the spec gives, or refuses what it refuses, and holds one block at a time. `file-one-back` and `file-many-back`: what the packer wrote comes back. |
| `bundle` | Packing a whole file, block after block: with `Ok`, `restored` in the spec of `whole` gives the file for what `pack` wrote, in the memory that each block states. What packs the inside of a block is a parameter. |
| `fill` | Packing what a block holds, so far by paths 0 to 5, 7 to 9, 11 to 16, 18, 19 and 23: whichever way it takes, the block comes back. `tried` takes what any packer wrote, and gives it back only if the restorer makes the data of it. |
| `steps` | `there_and_back`: whatever is made bit by bit, by a predictor that depends only on what is there so far, comes out of the bits that `coder64` wrote for it. `Writer` writes these bits, for any such predictor. |
| `few`, `bitmaps`, `gaps` | Three such predictors: for data of at most four byte values (`few.h`), for rows of bits (`bitcm.h`), and for numbers in increasing order (`fast.c`). `encode` of the first two writes what `coded` in their specs says, which comes back. |
| `ranks`, `units` | Data from ranks among the values that occur (`rank.h`), and records with columns of floats from whole numbers (`unit.h`). |
| `reading` | Reading a number, some numbers, so many bytes, or bytes behind their number, from a place on, or saying that they aren't there. |
| `choices` | Reading a stream bit by bit along a tree: what the code reads is what the spec's tree gives for the stream. `there-and-back` in its spec says for every tree that what was written comes back. |
| `mirror` | One code for both ways: a predictor that asks a `Side` for its bits reads them from a stream, or writes the ones that are wanted. `comes-back` says that what was written is read again, for any such predictor. |
| `samples`, `derived`, `tables` | Tables of numbers (`PATH_NUM` of `fast.c`): a segment with its three stages of foretelling, columns that a polynomial of others gives (`derive.h`), and the frame around both. `samples::writes` writes a segment. |
| `fitted`, `tabled` | Packing tables of numbers. `tabled` finds out how wide the numbers are, how many columns there are, and where the rows begin. `fitted` finds the weights by least squares, and the columns that follow from others. Both are total, and promise nothing else. |
| `pictured` | Packing pictures: how wide a row of pixels is, how many channels they have, where the rows begin, and the weights. `planes::packed`, which it calls, is proved to write a stream from which the planes that it returns are read back. |
| `rewritten` | Rewriting data so that it packs better, for paths 8, 9, 11, 13, 15, 16, 18 and 19 to undo: distances become places, numbers what they differ by from the last ones, words codes, floats whole numbers of a unit, numbers ranks, and so on. Total, and promises nothing else. |
| `split` | The numbers in the lines of a text as a table, and the text without them, for path 5. Total, and promises nothing else. |
| `pixels`, `planes`, `lattice`, `grid` | Pictures (`PATH_GRID` of `fast.c`): a sample from the mixture of four experts (`pixel.h`), a band of rows with the two predictors that know what is nearby (`grid_run`), channels that come from three hidden planes (`lattice.h`), and the frame around them. |
| `waves`, `lapped`, `sounds` | Sound that a lossy codec made of blocks that lap over each other (`lapped.h`, the other form of `PATH_NUM`): adding up the blocks to the last bit as C does, decoding them and what they leave of the samples, and the frame around them. |
| `repeats` | Data with its long repeats taken out (`PATH_BYTES`, `repeats.h`). `write` finds them and takes them out. Of that it is only proved that it ends and breaks nothing, since `fill` restores what it wrote. |
| `circle`, `recent`, `distance`, `sorted` | Sorted data (`PATH_BWT`): undoing the sort, by 32 walks in turn that begin in different places, and the reading by columns or fields, the two ways to code sorted bytes (`bwtcm.h`, `dc.h`), and the frame around them. `recent` and `distance` have one code for both ways, and `write` in each gives a stream from which the bytes come back. |
| `sorting`, `arranged` | Sorting data, and writing what is sorted: as it is, by columns or by fields, and coded in the shortest of the three ways. `raw` and `pack` give what `sorted` restores to the data, or nothing. Whether the order is right is found out by undoing it, so nothing has to be proved of the sorter. |
| `lanes` | Sums over 16 inputs and their weights, 16 at a time, which predictors of the fast engine make for every bit: they give what the same steps give one after another. |
| `lists`, `matches`, `digits`, `relations`, `past`, `contexts`, `asking`, `spelling`, `last` | The predictor of last bytes (`lastcm.h`, with `match.h`, `arith.h` and `relate.h`), a crate for each of its parts, and `last` for all of it. The same code reads and writes: `write` gives a stream from which `bytes` gives the data, and leaves the predictor with the same knowledge. |
| `parted`, `either` | The parts that it cuts long data into, and the choice of `PATH_BWT` between sorting and this predictor, which may also go from the end to the start. `pack`, `by_last` and `by_sorting` write what `restore` gives the data for, whatever number of threads it is cut for. |
| `settled` | Whether path 4 sorts data or foretells it, and in which way. `pack` gives what `either` restores to the data, whatever way is asked for. |
| `suited` | What suits data that is foretold by its last bytes: which list of contexts, from which end, and what is said in front. Proved is only that it ends and breaks nothing, since data comes back whatever is chosen. |
| `places`, `jumps`, `links` | Distances that were stored as places (`PATH_REL`, `rel2abs.h`), jumps in the machine code of eleven kinds (`jumps.h`), and chains of records that hold places of each other, with the tables that list them (`links.h`): both directions. |
| `figures` | Whole numbers and decimals as text, and reading them. |
| `lines` | Text whose lines hold numbers (`PATH_TEXT`): the text with a mark for each number, and the numbers from their table: the way back. |
| `columns` | Bytes in records, each foretold by the one above and the one before, where columns of noise are sent as they are (`PATH_CM`, `reccm.h`). |
| `differences`, `words`, `decimals` | Text that is written another way: numbers as what they differ by from the last one like them (`PATH_DIFF`, `numtext.h`), common words as one or two bytes (`PATH_WORDS`, `words.h`), and long decimals as the short ones that they came from (`PATH_DECIMALS`, `decimals.h`): the way back. |
| `wraps` | Text that a program wrapped to a width (`PATH_WRAP`, `wrap.h`), in both directions: `restore` puts the line breaks back, and `joined` takes them out, as the packer does. |
| `headers` | Reading a number between limits, as many of these begin, and words of 4 bytes. |
| `prefix`, `chains`, `cheapest` | What a zip-style packer does, step by step: its codes, its search for repeats, and its choice of the cheapest way to say a text. |
| `streams`, `lzw` | Making a deflate stream again from its text and notes (`undeflate.h`), and an LZW stream (`unlzw.h`). `streams` has one code for both ways: whoever writes the notes hands in the stream, and gets the one that a reader of the notes will get. The contracts are about what is read. |
| `wishes` | Bits and numbers that are read, or written as somebody wants them: with these, code like that of `streams` goes both ways. |
| `parsed`, `habit`, `found` | Finding the packed streams in data (`undeflate.h`, `unlzw.h`, `pieces.h`, `filters.h`, `fields.h`): taking a stream apart, finding out which packer made it, and what the data falls into: what stands between the streams, texts, pictures and notes. Of these it is only proved that they end and break nothing, since `fill` restores what comes of it. |
| `rows` | Rows of pixels as differences, as PNG stores them. `stored-back`: storing the values of any differences gives these again. |
| `sums`, `holes` | The checksum of zip (CRC-32), and numbers between the streams of an archive that follow from the streams (`PATH_PIECES`). |
| `opened` | All of an archive: its streams, whole or in pieces, its pictures, and what stands between them. `restore-length`: what comes out has the length that was asked for. |
| `middle` | Data that begins within a deflate stream, behind a made-up block that lets the packer read the stream from there (`PATH_MIDDLE`, `middle.h`): the way back. |
| `spelled` | Bytes that a text spells out in base64 or hexadecimal digits, and text of 16 bits a character (`PATH_SPELLED`, `spelled.h`): the way back. |
| `forecast`, `symbols`, `tokens` | Text as tokens, most of which were there before (`PATH_TOKENS`, `token.h`): what a number may be, from the ones before it, to the last bit of its float (`forecast.h`); half a byte, from what stood in like places; and the decoder of all of it. |
| `scans`, `squares`, `cosines` | Pictures of cosines, as JPEG stores them (`PATH_COSINES`, `cosines.h`, `passes.h`): writing their Huffman codes again from the numbers, in one pass or in several; the numbers, each foretold from the blocks around it; and data with such pictures in it. `restore-length`: what comes out has the length that was asked for. |
| `shapes`, `sides`, `strips`, `films` | Frames of video (`PATH_VIDEO`, `video.h`, `vid.h`): how the errors of samples are distributed (`vkern.h`), a frame's vectors, weights and widths, its samples in strips of 32 lines, and the film: which frames are the same as the one before, which are packed by another path, and the sound and other data between them. |
| `records` | Records that say how long they are, taken apart into columns, words and strings (`PATH_CHAIN`, `chain.h`): the way back. |
| `deflate` | The first version of `streams`, `lzw` and `opened`, without a contract. Nothing uses it any more. |
| `unpack` | The same for restoring what the Python engine packed, with all of its 16 predictors and all three back ends. Two things are proved beyond that: a file without the mark of a checksum is refused (`unsealed`), and what comes out has the checksum that ends the file, which is the CRC-32 of zip (`sealed`). |
| `pack`, `app` | The same for packing, with 14 of the predictors, and for the application, which does both. |

`restore` is a driver around `opened`. It puts together what a debug build of the C engine dumps, so that `prototype/fast/both.py` can compare the two
decoders. C dumps only archives without pictures, pieces and numbers that follow from the streams, so of the 126 files that `both.py real` reads
only 4 count, with 89 streams. `packed.py` (below) covers all archives. The first version of this port found two faults of the C engine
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

## Restoring with the fast engine's program

    bazel build //engine/fast
    bazel-bin/engine/fast/fast d PACKED OUT

restores what `prototype/fast`'s `fast c FILE PACKED` wrote, on one thread: a file of up to 64 MiB, which is one block behind "FST5", and a longer one, which is cut into blocks
("FSTB"), also in parts (PACKED.001 and so on). It holds one block at a time, and OUT gets its name when all of it is right. Then:

- **It writes the file that the spec gives, or nothing that counts** (`restore` in `whole`): with `Ok`, what was written behind the older bytes of the output is what the spec restores.
  If it refuses the packed file, so does the spec. "It couldn't be read" is only said of a source that can't be read.
- **A file comes back** from its one block (`file-one-back`) and from its several blocks (`file-many-back`), for every packer whose blocks come back within the memory that they may take.
  In front of a single block nothing says how much that is, so it may take all that a block of its length can. A file of more than 64 MiB may be cut anywhere, into blocks of up to 64 MiB.

`fast` itself opens, reads, writes and renames files, and none of that is proved. It is compared with `fast d` of the C engine: all 34 datasets and the 101 new files came back, and so did 17 files
of 100 to 201 MB, which are cut into blocks, 3 of them also in parts, within 350 MiB. All 21 films of `prototype/corpus/video` came back too, 1.3 GB in all, and so did 4 more long files that hold frames:
a film of 346 MB, stacks of scans, and documents. Of 7,400 archives, most of them damaged, cut, joined wrongly or with a part missing, both refused the same ones and restored the others to
the same bytes. Output into a pipe, a device or through a link, over an older file and onto a full disk goes as in C, and if the program is stopped, nothing is left behind.

On one thread it takes more cycles than C by these factors, counted on pieces of up to 1 MB of all 34 datasets and on 20 MB of a few: up to 2 for sound and for tables of numbers, 2 for short texts, 3 to 4
for pictures, 3 for files with long repeats, 5 for long texts, and 4 to 6.5 for programs. Half of the pieces take no more than twice as many. C also restores several blocks at once, and this doesn't.

## Packing with it

    bazel-bin/engine/fast/fast c FILE PACKED [THREADS]

packs a file of any length below 2^63 bytes, block after block, and so holds one block of 32 MiB at a time. Each block is stored, or packed by path 12 (at most four byte values), 14 (rows of
bits), 1 (without its long repeats), 4 (sorted, or each byte foretold by the last ones), 2 (a table of numbers), 3 (a picture), 5 (lines of text with their numbers as a table), or 7 and 23 (with its
streams of deflate and LZW unpacked, whose parts are packed by the same paths, and may hold streams again). Before that it may be rewritten by paths 13 and 11 (text without the breaks of its lines,
and with codes for words), 18 or 16 (numbers as ranks, or moved to where the predictors look for them), 15 (floats as whole numbers of a unit), 8 or 19 (distances as places) and 9 (numbers in a text
as what they differ by), one within the other. The smallest is taken. THREADS says for how many threads that restore a block at once path 4 cuts it into parts, 1 if nothing is said. What is proved:

- **The file comes back** (`ok` of `pack` in `bundle`, with `Ways` of `fill`): if `pack` says `Ok`, then what it wrote behind the older bytes of the output is something for which `restored`, the spec
  of `whole`, gives the file. `restore` does what that spec says, and `there-and-back` in `fill` puts the two together: whatever `restore` writes for what `pack` wrote is the file.
- **Within the memory that each block states.** `restored` refuses a block that needs more than it says, so this is part of the claim above.
- **No choice of the packer can lose data.** The contract of each way says that what it gives comes back, and the smallest is taken. Which way that is, and how small, isn't proved.
- **"It couldn't be read" is only said of a file that can't be read,** and "too long" only of one of 2^63 bytes or more.

- **The same code foretells the bytes when it packs and when it restores.** The predictor of path 4 is there once, and `mirror` says where its bits come from or go to. So the two can't learn
  different things, and the round trip needs only that each byte is the one that was wanted.
- **What isn't sure is tried out.** The first part of long data is gathered from all over it. The packer has the restorer's `spread` put it back, and takes the data as it stands if that fails.
  The order of sorted data is undone and compared, and so is all of what the paths other than 0, 4, 12 and 14 wrote. The restorer is proved, so this is enough for the theorem, and nothing has to be proved of what found the order, the repeats,
  the streams, the weights of a table or the unit of a column.
  It costs the time that restoring takes, and it leaves open whether the trial ever fails: then the data would be packed in another way. No comparison has met such a case.

The theorem on several blocks no longer takes the packer as a function in the spec: `hold-back` in `blocks` speaks of any list of blocks that hold the file, so the code may choose freely.

Everything here is compared with the C code of 27 December, 10:10. Since then C tells the parts of long data about each other, with one number more in front of them. So this program can't restore yet what
the present C packs on two threads or more, where path 4 foretells 2 MiB or more by the last bytes. The data may be longer than the file, if it holds packed streams. It says that such a file is damaged.
What C packs on one thread came back.

`python3 engine/pack_trial/compare.py 1 300 FILE...` packs made-up files, archives, tables, pictures and the given files for 1 to 9 threads, with this program and with C's, and restores each with both.
380 made-up files and the pieces of the 34 datasets all came back from both. Where C takes the same path, both write the same bytes by paths 0, 1, 12 and 14, and by path 4 where it foretells by the last bytes.

| | here | with C |
|---|---|---|
| the first MiB, at most, of the 34 datasets, 33.9 MB | 11.84 MB | 11.28 MB |
| 26 downloaded files, 91.2 MB | 42.89 MB | 41.06 MB |

These are for one thread. Most of what C saves here is in sound that went through a lossy codec and in the hidden planes of photos, which this program doesn't look for yet.

| | compares |
|---|---|
| `python3 engine/suited_trial/compare.py 1 100 40` | path 4 by the last bytes, in each of its 10 ways and with up to 10 parts: 7,800 pieces of data were packed to the same bytes, and the same way was found to suit each |
| `python3 engine/arranged_trial/compare.py 1 40 40` | path 4 with sorted data: 5,380 pieces were packed to the same bytes |
| `python3 engine/repeats_trial/writes.py 1 60 40` | path 1: 3,240 pieces were packed to the same bytes |
| `python3 engine/found_trial/compare.py 1 200 FILE...` | which packed streams are found: in 1,200 archives, 101 other files and the datasets all the same but for 6 files, of which 5 differ only in streams of 50 to 72 bytes |
| `python3 engine/samples_trial/compare.py 1 4 200` | a segment of numbers, read and written again with C's weights: the same bytes in all 306 undamaged ones |
| `python3 engine/tabled_trial/compare.py 1 6 60` | tables, about which this program has to find out everything by itself: all come back |
| `python3 engine/pictured_trial/compare.py 1 2 60` | 120 pictures: all come back, and take 1.7% more than with C if it is said how the pixels stand |
| `python3 engine/rewritten_trial/compare.py 1 5 30` | the paths that rewrite data, on 150 files of the kinds that they are for: all come back |

The choices are made by simpler rules than in C. For tables, each width and up to 64 columns are looked at, and the best few are packed for a trial. It tries six
numbers of weights where C tries two, so sound without a lossy past gets smaller here: `two-sines` takes 112 KB instead of 124 KB.

`engine/pack_trial/memory.py` measures the memory that restoring takes and compares it with what each block says. No block took more than it said, on one thread, with 40 to 64 MB of real data or 32 MiB of
made-up data: 123 MiB of 262 by path 26, 107 of 375 by path 24, 139 of 341 by path 4, 227 of 325 by path 5, 168 of 349 by path 9, 255 of 349 by path 13, 183 of 288 by path 2 and 191 of 289 by path 3.
Not measured with long blocks are paths 7, 8, 10, 11, 14 to 23 and 25. An archive of 27.7 MB that holds 194 MB of text took 1,374 MiB. On one thread of a busy machine, path 4
takes about 0.8 s for each MB of binary data by last bytes, both ways, and sorted 0.17 s to pack and 0.06 s to restore.

## Files in blocks, and archives in parts

`blocks` is the restoring half of `prototype/fast/blocks.h`, without its threads. How much memory a block may take is read here and enforced in `inside`. `specs/Format.antt` says what is accepted and what it means, in
the steps of the C code. What is proved, in `specs/Theorems.antt` and `specs/Writing.antt`:

- **Each block claims more memory than 32 MiB and 8 bytes for each of its own** (`accepted`), since none takes less: twice its length for the data and its packed form, and 6 bytes more
  for what each path works with. Blocks of more than 64 MiB hold video, which says itself what it takes, so these claim 32 MiB and 2 bytes for each. C goes by these claims when it restores many
  blocks at once, so it refuses smaller ones too.
- **The blocks cover the file exactly once,** in order and without a gap (`accepted`, `covered`), for every table that is accepted, damaged or not. Each says its own length, of at least one
  byte and at most 512 MiB, stands inside the packed file, and begins where the one before has ended or later. After the last come 4 bytes, and then the end.
- **No number in the file leads to an overflow or to reading outside of the data.** The code is total and its contracts ask nothing of the bytes.
- **Joined parts are the packed file** (`slices-joined`, `pieces-hold`, and the contract of `Parts::get`): reading across parts gives what reading the joined file gives, and
  never asks a part for bytes that it doesn't have (`pieces-in`).
- **Every cut is refused** (`cut-refused`), whether in a number, a block or the last checksum, and so is every file with something behind its end (`longer-refused`).
- **What is written comes back** (`round_trip`): for every packer of block insides that can be undone, whatever it is, `restore` gives the file. This holds wherever the file is cut, into 2 blocks or
  more of any lengths that these packers can do, up to 512 MiB, written as the spec's `written` does it. `bundle` writes just that. That C does too is only tested.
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
that another path packed. All 28 paths are ported:

| Path | What it holds | What comes back |
|---|---|---|
| 0, STORE | data as it is | `whole-back` |
| 1, BYTES | data with its long repeats taken out | `repeated-back`, from `comes-back` in `repeats` |
| 2, NUM | rows of numbers, or of floats that are short decimals; or sound that a lossy codec made | `tabled-back`, from `segment-back` in `samples`, `derive-back` in `derived` and `data-back` in `tables`; for sound `sound-comes-back`, from `any-lengths` in `lapped` and `front-back` in `sounds` |
| 3, GRID | pictures: rows of pixels with up to four samples of one or two bytes | `picture-comes-back`, from `sample-reach` in `pixels`, `band-reach` in `planes` and `rows-back` in `grid`; with hidden planes `hidden-comes-back`, from `picture-reach` in `lattice` and `hidden-rows-back` in `grid` |
| 4, BWT | sorted data, or data foretold by its last bytes | `sorted-back`, from `comes-back` in `sorted`, and for the codes of its tree from `tree-named` in `recent`; `foretold-back`, from `comes-back` in `parted` |
| 5, TEXT | text whose numbers stand in a table | `lined-back`, from `comes-back` and `way-back` in `lines` and `raw-back` in `sorted`; `unlined-back` where no byte is left to mark a number |
| 6, CM | bytes in records of up to 2^20 bytes | `recorded-back`, from `comes-back` in `columns` |
| 7, OPEN | an archive whose deflate or LZW streams were opened | not proved, see below |
| 8, REL | data whose distances were stored as places | `placed-back`, from `there-and-back` and `way-back` in `places` |
| 9, DIFF | text whose numbers were stored as differences | `differing-back`, from `comes-back` in `differences` |
| 10, CHAIN | records that say how long they are, as columns, words and strings, with what isn't built so beside them | `records-back`, from `reach-planes`, `way-back` and `comes-back` in `records` |
| 11, WORDS | text whose words were stored as numbers | `worded-back`, from `text-back` in `words` |
| 12, FEW | data of at most four byte values, two bits each | `letters-back`, from `few-back` |
| 13, WRAP | text without the line breaks that a program put there | `wrapped-back`, from `comes-back` in `wraps` |
| 14, BITS | rows of bits, such as pages in black and white | `rows-back`, from `bitmaps-back` |
| 15, UNIT | records with columns of floats that are whole numbers times a unit | `united-back`, from `given-back` and `columns-back` |
| 16, TURN | words whose bytes were turned around | `turn-back` |
| 17, TOKENS | text as tokens, most of which were there before | not proved, see below |
| 18, RANKS | numbers as ranks among the values that occur | `ranked-back`, from `words-back` and `gaps-back` |
| 19, JUMPS | machine code whose jumps were stored as places | `jumped-back`, from `comes-back` in `jumps` |
| 20, LINKS | records that lead to the next, and tables of them | `linked-back`, from `comes-back` in `links` |
| 21, DECIMALS | text whose long decimals were stored as short ones | `shortened-back`, from `comes-back` in `decimals` |
| 22, SPELLED | text without the runs of digits or base64 that spell out bytes, and those bytes; and text of 16 bits a character, as UTF-8 | `spelled-back`, from `comes-back` in `spelled` |
| 23, PIECES | the same, with streams in pieces, pictures, and numbers that follow from the streams | not proved, see below |
| 24, COSINES | data without the pictures of cosines that were in it, and the numbers of these pictures | not proved, see below |
| 25, MIDDLE | data that begins within a stream, with a block put in front of it | `begun-back`, from `comes-back` in `middle` |
| 26, CUT | 2 to 1,024 pieces, each packed by itself | `cut-back` |
| 27, VIDEO | a film of two frames or more, with what lies between them; or data in pieces, any of which may be such a film | not proved, see below |

What is proved:

- **Nothing in a block leads to an overflow, to reading outside of the data or to going on for ever.** The code is total, and `unpack` asks nothing of the bytes. At most
  64 paths may hold each other, and none may give more than 1 GiB. C had neither limit before this port: a made-up file of 3.4 KB, whose paths held each other 780 deep,
  filled its stack, and one of 11 MB went on to fill all of the memory.
- **What the paths hold for each other stays within a limit:** what the block says that it takes, less 32 MiB for the program and twice the block's length for the data and its packed form, but at most
  1,344 MiB and 8 bytes for each of its first 32 Mi bytes. Every path needs 6 bytes for each byte that it gives, beside what the paths around it hold. Tables of columns, tokens, and the notes of archives
  count too. The code counts as C's `hold` and `works` do, and refuses what goes beyond, before it takes the memory. Like C, it doesn't count the text with marks and the table of TEXT, which take at most 3 times the text and 512 bytes.
  The limit never changes what comes out, it only refuses (`gives-more`, and `table-more` in `tables`): what a block gives with some memory, it also gives with more. That the memory really taken stays below the limit isn't proved, as neither side counts what a path works with.
- **A path gives as many bytes as it is asked for** (`body-exact`, with `table-length` in `tables`, and `pixels-length` in `grid`), and what `unpack` gives has the length and the checksum that the block names (`came-right`).
- **What is written comes back,** by the theorems in the table. Each is about a writer in the spec. For UNIT it doesn't matter which whole numbers the packer tries: where one
  doesn't give the float, the float is sent as it is. For NUM the packer may choose the lists of values, the columns that others give, the weights and the parts, and with
  floats also the numbers, as those that don't give the float are corrected. `numbered-back` is the simplest such choice, for any data.
  For GRID the packer may choose the ranges of the samples, if all of a picture's have room, the changes of the weights in every row, and into how many bands it cuts. For every
  picture there is such a choice (`picture-can`). Where the channels of a picture come from hidden planes, the packer may choose the map, the planes, the tables and what is
  filled in, as long as the decoder accepts the numbers: every pixel that comes out wrong is mended. `hidden-wholes` and `hidden-halves` give such choices for each of the two kinds.
  For BYTES it may take out any repeats. For BWT it may read the data in any order that the format allows and cut the sorted bytes into any number of segments that it allows, or
  choose the list of contexts, the end to begin at and the places to learn from. The sorted bytes come back in all three ways to code them. One of
  these has a tree with short codes for common bytes. There the packer may choose any lengths up to 15 bits that take up exactly all the room, or a single one of one bit
  (the decoder refuses others), and each byte needs a code that is neither of the two before it in its segment (`Codes` in `sorted`). `evenly` says that such codes
  exist for any bytes, and a test of 400,000 counts found that C's packer makes no others.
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
  For MIDDLE it may put in any block of at most 33,792 bytes, at any bit of the data. How the packer finds a place where a block begins isn't ported, and doesn't matter for this.
  For SPELLED the text is given as stretches: bytes, and behind them a run, which is what its bytes spell out, with any first line, any width of the others and anything between two symbols and
  between two lines, or which has characters of 16 bits. Any text of such stretches comes back, from notes whose length has a bound. C's packer spells each run out and compares it before it
  takes it, so what the theorem asks for is what the packer has checked. The proof says on the way that `long`, by which the decoder judges a run, is how long its text gets (`spell-length`),
  and that every 16-bit value comes back from its UTF-8, also halves of pairs (`widens`). Which letters base64 has is a definition here, so that is only compared with C.
  For CHAIN the text is given as records: some that stand as they are, some that are what the columns give for them, and a tail. For any way to take them apart in which the columns do give them, the text
  comes back, whichever of the two ways to code each plane the packer takes, whatever partner it names for it, and whatever key and lag. How the packer finds the records and their fields isn't ported.
  That a column gives what the packer took from a field is said for numbers on a step (`stepped-back`) and for words of a list (`marked-back`, `word-back`); for a whole record the theorem asks for it.
  For TEXT the text is given as pieces too: numbers, each with the form of its column, the bytes between them, and ends of lines. It comes back from any table that has these numbers
  at their places, whatever the table has where a line has fewer numbers than others. That each text has such pieces isn't stated.
  For CM the packer may choose any number of columns from 1 to 2^20 and 1 to 16 parts of at most 2^28 bytes, for any data.
  NUM, GRID, BYTES, TEXT, CM, FEW, BITS and TOKENS may stand at any depth below 5, since around rows only paths 0 and 4 may, REL, DIFF, CHAIN, JUMPS and LINKS at any below 4,
  WORDS below 3, WRAP, COSINES and VIDEO below 2, and DECIMALS, MIDDLE and SPELLED at 0. SPELLED may hold itself, three deep.
  For NUM, GRID, TEXT, UNIT, RANKS, TURN, REL, DIFF, CHAIN, JUMPS, LINKS, WORDS, WRAP, DECIMALS, SPELLED, MIDDLE and CUT the theorem asks that what the inner path holds comes back.
  `file-back` puts this together with `blocks`: for every packer whose blocks come back within the memory that they claim, so does the whole file. `stores` and `cuts` are two such packers.

- **The floats of NUM and GRID round as the spec's do, for any input.** `samples`, `derived`, `pixels` and `planes` compute in the same order as C, also with what is no
  number, and the contracts say float by float what comes out.

The port takes nothing that C refuses, as far as the comparisons below can tell. What stands around the rows of NUM and GRID is stored, sorted or foretold by its last bytes. A table
can't name more exceptions than it has numbers, no block may be packed to more than 1 MiB over its length, and sound may stand within sound 16 times. In two points the port refuses more. If damaged
bytes are such that no sort gives them, C restores something and finds the wrong checksum, and `circle` says at once that they aren't sorted data. And if the notes of a film are such that two samples share a byte,
or that a byte of a frame belongs to none, C gives what the memory had there, and `films` refuses them. The comparisons build a C decoder that says so too.

For OPEN and PIECES it is proved that the code does what the spec says for any data, that what comes out has the length that was asked for (`restore-length`, `opened-exact`),
and that more memory gives the same (`restore-more`, `opened-more`). That a stream comes back from its notes isn't proved. C's packer makes each LZW stream again and compares it before it keeps the notes,
but it doesn't do that for deflate. A fault there would only show as a wrong checksum when the file is restored, so the theorem that is missing here matters.

For TOKENS it is proved that the decoder does what its spec says for any stream, step by step: no overflow, nothing read or written outside of its tables, and an end; that n bytes come out or nothing
(`exact` in `tokens`); and that more memory gives the same (`gives-more`). The words, their hashes, the tokens and the fields count against the memory before any of them gets more room. The spec has the same steps as `token.h`, floats included, so it says what the decoder does, and not that the packer's stream comes back. The packer isn't ported.
The decoder divides a range by shares that come from floats. Where these don't add up to what the coder needs, it takes even shares, and no comparison has met such a case.

For COSINES the same is proved: the decoder does what its spec says for any notes and streams, so that it reads and writes nothing outside of its tables and always ends; the data has the length that was
asked for (`restore-length`, `cosined-exact`); and more memory gives the same (`restore-more`, `cosined-more`). That a picture's bytes come back from its numbers isn't proved. C's packer writes
each picture again and compares it before it takes it, so there a fault costs size and no data, unless packer and decoder differ in what they accept.

For VIDEO the same is proved: for any notes and streams the decoder does what its spec says, so it reads and writes nothing outside of its planes and tables, and always ends; the film has the length that was
asked for (`filmed-exact`); and more memory gives the same (`filmed-more`). The memory of the frames, by the sizes of their planes, and what lies between them count before any of it is taken. A block may only be
longer than 64 MiB, up to 512 MiB, if it is a film, and then the paths within it get less. The spec has the same steps as the code, so it says what the decoder does, and not that a film comes back from what the
packer wrote. The tables of `shapes` and `strips` are definitions, which only the comparison checks: with one number changed in any of them, it failed on the first films. The port decodes a sample at a time
where C takes 32 at once, so it takes many more cycles: 15 times as many for frames of 352 x 288, and 30 times for 1280 x 720 and more.

What isn't: that C's packers write what the spec's writers do. That is only tested (`packed.py`, below). Nor does a proof notice a wrong number that code and spec
share: a limit in `units` was 10 times what C has, and all of the proofs passed. The comparison with C showed it on its first block.

`python3 engine/inside_trial/compare.py 1 60 5000` makes up blocks that hold each other in these ways, whole and damaged, and compares with C what comes out, or why it
is refused. Where only the checksum is wrong, both get the right one and unpack the block again, so what comes out of damaged data is compared too.
`python3 engine/inside_trial/packed.py 100 FILE...` lets C pack made-up texts and pieces of files, and restores them with `inside`. With 0 for the number of pieces it takes each file whole: all 34 datasets and the 101 new files came back so.
With `ARCHIVES=95` in front, 95 of 100 blocks that `compare.py` makes up hold packed streams, with `SPELLED=30` about half of them
hold runs of symbols or text of 16 bits, and `BEGUN=14` and `CHAINED=40` take paths 25 and 10 more often. `WAVED=50` makes half of them data with pictures of cosines, and `FILMED=50` films, which may hold others. `KIND=14` and `KIND=15` in front of `packed.py` make all made-up texts such that
paths 22 and 10 serve them. For path 17 there are `TOKENS=20` and `KIND=16`, and
`python3 engine/tokens_trial/compare.py 1 60 100` compares its streams alone, of made-up texts or of pieces of files. `python3 engine/cosines_trial/compare.py 1 40 60 FILE...` does it for path 24, with made-up pictures and those that
C's packer finds in the files. `python3 engine/films_trial/compare.py 1 10 100` does it for path 27, with small made-up films of 1 to 4 planes and 8 to 14 bits. `python3 engine/deflate_trial/compare.py 1 20 300` compares single streams, with
all levels, strategies and memory levels that zlib has and its full window of 32 KiB, and LZW, rows and checksums.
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
| From the fast engine: zip-style streams (deflate, LZW) | the code does what its spec says, `opened`; the round trip is open | |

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

- Path 27 in vectors: the specs of `strips` are stated for each line, so that a version with 32 lanes can be proved against them.
- The round trip of opened archives: that what the packer's notes say of a stream gives the stream again.
- The rest of the packing half of the fast engine: paths 6, 10, 17, 20 to 22 and 24 to 27, and in the paths that are there the hidden planes of photos and sound that went through a lossy codec.
  Everything that restores is ported.
- Proofs for `unpack`, one predictor at a time: that it can't panic, then its round trip. Each needs only its twin and the proof that its code computes it.
