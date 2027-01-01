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

All crates build with a verdict. For all but `restore`, `fast`, `pack`, `app` and most of `unpack` it says that their code meets its contracts, which name the spec functions that the
round trips are about.

| Crate | What `bazel build` proves |
|---|---|
| `coder` | `Encoder::code` and `finish` write what `specs.enc` writes, and `Decoder::code` reads what `specs.dec` reads: the same bit, range and position in the stream. |
| `order1` | `compress(input) ≡ specs.compress input`, `decompress(stream, n) ≡ specs.decompress n stream`, and `round_trip(input) ≡ input` for every slice of bytes. |
| `coder64` | The fast engine's arithmetic coder: each call of `code`, `code_bits`, `code_byte` and `finish` writes, and each of the decoder's reads, what the spec says, for undamaged and damaged streams. Also the steps of `token.h`: `code16`, `code_digit` and `code_share`. |
| `numbers` | Its adaptive bits and whole numbers (`res_code`), the same way. |
| `predicted` | `there_and_back(m, m, values) ≡ Some values`: whatever the predictor `m`, what `coder64` encodes comes back, and isn't called damaged. |
| `blocks` | What files in blocks are made of: numbers of 7 bits a byte, checksums, and the packed file in parts, read as if it were one. |
| `outline` | Where the blocks of a file are, what each stands for, and whether all of them are there: `table` gives what the spec gives, or refuses what it refuses. |
| `copies` | Stretches of a file that were in an earlier block already (`far.h` of the version of 29 December 2026): `read` and `write` for a block's list of them, `gather::part` for what is left of the file, and `seek` for finding them, of which it is only proved that it ends and breaks nothing. |
| `inside` | What a block holds: `unpack(packed) ≡ specs.unpack packed`, for all 34 paths of the fast engine beside 0, in the form of 1 January 2027. |
| `whole` | A whole file, from one block or from several, block after block, with the copies from earlier ones: `restore` writes what the spec gives, or refuses what it refuses, on several threads if the blocks that are unpacked at once say that there is memory for them (`at_once`). Each of these gets its share of the threads, for parts of path 4 that are told of each other. `cells-back`, `file-one-back` and `file-many-back`: what the packer wrote comes back. |
| `frugal` | The program's own memory: once 4 MiB in large blocks were freed, they go back to the system, so that a block that is restored doesn't hold what an earlier step needed. It is proved to be a right way to give out memory (all that the library asks of one), not how much it saves. |
| `checker`, `fast_check`, `files` | Whether a packed file still gives the file that it was made from, block after block, without writing anything: with `Same`, `restored` in the spec of `whole` gives just that file (`check`). `fast_check` is the program (see "Checking what was packed"), and `files` opens and reads files, for it and for `fast`. These two aren't proved. |
| `bundle` | Packing a whole file, block after block, without what earlier blocks hold: with `Ok`, `restored` in the spec of `whole` gives the file for what `pack` wrote, in the memory that each block states. What packs the inside of a block is a parameter. |
| `fill` | Packing what a block holds, so far by all paths but 27 and 29 to 34: whichever way it takes, the block comes back. `tried` takes what any packer wrote, and gives it back only if the restorer makes the data of it. |
| `steps` | `there_and_back`: whatever is made bit by bit, by a predictor that depends only on what is there so far, comes out of the bits that `coder64` wrote for it. `Writer` writes these bits, for any such predictor. |
| `few`, `bitmaps`, `gaps` | Three such predictors: for data of at most four byte values (`few.h`), for rows of bits (`bitcm.h`; `around` has what the bits around a bit tell of it), and for numbers in increasing order (`fast.c`). `encode` of the first two writes what `coded` in their specs says, which comes back. |
| `ranks`, `units` | Data from ranks among the values that occur (`rank.h`), and records with columns of floats from whole numbers (`unit.h`). |
| `reading` | Reading a number, some numbers, so many bytes, or bytes behind their number, from a place on, or saying that they aren't there. |
| `choices` | Reading a stream bit by bit along a tree: what the code reads is what the spec's tree gives for the stream. `there-and-back` in its spec says for every tree that what was written comes back. |
| `mirror` | One code for both ways: a predictor that asks a `Side` for its bits, digits and shares of 16 reads them from a stream, or writes the ones that are wanted. `comes-back` says that what was written is read again, for any such predictor. |
| `samples`, `derived`, `tables` | Tables of numbers (`PATH_NUM` of `fast.c`): a segment with its three stages of foretelling, columns that a polynomial of others gives (`derive.h`), and the frame around both. `samples::writes` writes a segment. |
| `fitted`, `tabled` | Packing tables of numbers. `tabled` finds out how wide the numbers are, how many columns there are, and where the rows begin. `fitted` finds the weights by least squares, and the columns that follow from others. Both are total, and promise nothing else. |
| `pictured` | Packing pictures: how wide a row of pixels is, how many channels they have, where the rows begin, and the weights. `planes::packed`, which it calls, is proved to write a stream from which the planes that it returns are read back. |
| `rewritten` | Rewriting data so that it packs better, for paths 8, 9, 11, 13, 15, 16 and 18 to 20 to undo: distances become places, numbers what they differ by from the last ones, fields that follow from the last record zeros, words codes, floats whole numbers of a unit, numbers and colors ranks, and so on. Total, and promises nothing else. |
| `hidden` | Three planes that the channels of a photo were computed from, as when brightness and two colors became red, green and blue, for `pictured`. Total, and promises nothing else. |
| `overlapped` | The blocks of numbers that a lossy codec made sound from, for `tabled`. Total, and promises nothing else. |
| `chained` | Records that say how long they are, taken apart into columns, words and strings, for path 10. `records` codes the columns, with the code that reads them. **`chained-returns`: the data comes back from the parts that it returns.** `fill` packs these by other paths, so it restores the block and compares. |
| `split` | The numbers in the lines of a text as a table, and the text without them, for path 5. Total, and promises nothing else. |
| `pixels`, `planes`, `lattice`, `grid` | Pictures (`PATH_GRID` of `fast.c`): a sample from the mixture of four experts (`pixel.h`), a band of rows with the two predictors that know what is nearby (`grid_run`), channels that come from three hidden planes (`lattice.h`), and the frame around them. |
| `waves`, `lapped`, `sounds` | Sound that a lossy codec made of blocks that lap over each other (`lapped.h`, the other form of `PATH_NUM`): adding up the blocks to the last bit as C does, decoding them and what they leave of the samples, and the frame around them. |
| `repeats` | Data with its long repeats taken out (`PATH_BYTES`, `repeats.h`). `write` finds them and takes them out. Of that it is only proved that it ends and breaks nothing, since `fill` restores what it wrote. |
| `circle`, `recent`, `distance`, `sorted` | Sorted data (`PATH_BWT`): undoing the sort, by 32 walks in turn that begin in different places, and the reading by columns or fields, the two ways to code sorted bytes (`bwtcm.h`, `dc.h`), and the frame around them. `recent` and `distance` have one code for both ways, and `write` in each gives a stream from which the bytes come back. |
| `sorting`, `arranged` | Sorting data, and writing what is sorted: as it is, by columns or by fields, and coded in the shortest of the three ways. `raw` and `pack` give what `sorted` restores to the data, or nothing. Whether the order is right is found out by undoing it, so nothing has to be proved of the sorter. |
| `lanes` | Sums over 16 inputs and their weights, 16 at a time, which predictors of the fast engine make for every bit: they give what the same steps give one after another. |
| `logs` | Logarithms to the base 2 without floats, in 65,536ths, by which packers estimate how many bits something takes. |
| `logistic` | Only specs: the values of two curves that `lists`, `few`, `recent`, `samples`, `distance` and `lapped` have as tables, and how one follows from the other. |
| `lists`, `matches`, `digits`, `relations`, `beats`, `past`, `contexts`, `asking`, `spelling`, `leaps`, `last` | The predictor of last bytes (`lastcm.h`, with `match.h`, `arith.h` and `relate.h`), a crate for each of its parts, and `last` for all of it. `leaps` has the blocks: up to 32 bytes inside a long match that are one question. The same code reads and writes: `write` gives a stream from which `bytes` gives the data, and leaves the predictor with the same knowledge. |
| `opinion`, `aside`, `paired` | A second list of contexts for data of 2 KB to 128 KB (`opinion.h`), which has a say wherever `last` codes a bit. `aside` has what this list knows of the past beside the first one, and `paired` what the two say together of a byte's bits. |
| `ruled`, `backward`, `followed`, `kept`, `nearby`, `voices`, `switches` | More ways for it to foretell a byte, which are new in the C code of 29 December 2026: numbers of a table by rules that the packer has found (a total is the sum of two others), words by how far back they last stood, what came after the same values, distances that are right where the longest match fails, and numbers near to those that are expected. `voices` says which of them is asked first, and `switches` reads and writes in front of a text which ones are on. The packer here writes none of those that take a search. |
| `told` | What the parts of long data are told of each other (`told.h`): places in other parts where the next bytes were seen, and how all parts are gone through side by side, in rounds of 4,096 bytes, on several threads when restoring. One code reads and writes. `finder` looks for such places when packing. |
| `parted`, `either` | The parts that it cuts long data into, and the choice of `PATH_BWT` between sorting and this predictor, which may also go from the end to the start. `pack`, `by_last` and `by_sorting` write what `restore` gives the data for, whatever number of threads it is cut for. |
| `settled` | Whether path 4 sorts data or foretells it, and in which way. Text of 8 MiB or more is foretold only if samples of it say that this pays, since it takes longer. `pack` gives what `either` restores to the data, whatever way is asked for. `recurs` says whether text is worth trying as tokens, and `yields` whether data that isn't mostly repeats is worth trying by path 4 at all: 8 parts of 16 KB are packed by paths 1 and 4 for that. `records` finds out how long records are, and whether path 6 is worth trying. Where text was sorted, but 8 windows of it promise an 8th less by last bytes, `pack` tries these, too. |
| `suited` | What suits data that is foretold by its last bytes: which list of contexts, from which end, and what is said in front. Proved is only that it ends and breaks nothing, since data comes back whatever is chosen. |
| `places`, `jumps`, `links` | Distances that were stored as places (`PATH_REL`, `rel2abs.h`), jumps in the machine code of eleven kinds (`jumps.h`), and chains of records that hold places of each other, with the tables that list them (`links.h`): both directions. |
| `figures` | Whole numbers and decimals as text, and reading them. |
| `lines` | Text whose lines hold numbers (`PATH_TEXT`): the text with a mark for each number, and the numbers from their table: the way back. |
| `columns` | Bytes in records, each foretold by the one above and the one before, where columns of noise are sent as they are (`PATH_CM`, `reccm.h`). One code reads and writes. **`pack-returns`: what `pack` writes gives the data back, whatever follows it.** |
| `differences`, `words`, `decimals` | Text that is written another way: numbers as what they differ by from the last one like them (`PATH_DIFF`, `numtext.h`), common words as one or two bytes (`PATH_WORDS`, `words.h`), and long decimals as the short ones that they came from (`PATH_DECIMALS`, `decimals.h`): the way back. `shortened` in `decimals` finds the short ones for packing, and promises nothing else than that it ends and breaks nothing. |
| `wraps` | Text that a program wrapped to a width (`PATH_WRAP`, `wrap.h`), in both directions: `restore` puts the line breaks back, and `joined` takes them out, as the packer does. |
| `headers` | Reading a number between limits, as many of these begin, and words of 4 bytes. |
| `prefix`, `chains`, `cheapest` | What a zip-style packer does, step by step: its codes, its search for repeats, and its choice of the cheapest way to say a text. |
| `streams`, `lzw` | Making a deflate stream again from its text and notes (`undeflate.h`), and an LZW stream (`unlzw.h`), also one whose writer wasn't always greedy or started afresh when it suited it (`noted` in `lzw`): by one of four habits, and by notes that say where the writer did something else. `streams` has one code for both ways: whoever writes the notes hands in the stream, and gets the one that a reader of the notes will get. The contracts are about what is read. |
| `wishes` | Bits and numbers that are read, or written as somebody wants them: with these, code like that of `streams` goes both ways. |
| `parsed`, `habit`, `found` | Finding the packed streams in data (`undeflate.h`, `unlzw.h`, `pieces.h`, `filters.h`, `fields.h`): taking a stream apart, finding out which packer made it, and what the data falls into: what stands between the streams, texts, pictures and notes. Of these it is only proved that they end and break nothing, since `fill` restores what comes of it. `look_at` stops where the texts of all streams together would pass 192 MiB, and `fill` begins another piece there. |
| `cuts` | Where a block of unlike parts, such as a program with its code, tables and names, is better packed as several pieces (`cuts.h`), for path 26: where two counts of bytes say both sides more briefly than one does, by more than what the strings on both sides are worth. Whole numbers only. It is only proved that it ends and breaks nothing. |
| `rows` | Rows of pixels as differences, as PNG stores them. `stored-back`: storing the values of any differences gives these again. |
| `sums`, `holes` | The checksum of zip (CRC-32), and numbers between the streams of an archive that follow from the streams (`PATH_PIECES`). |
| `opened` | All of an archive: its streams, whole or in pieces, its pictures, and what stands between them. `restore-length`: what comes out has the length that was asked for. |
| `middle` | Data that begins within a deflate stream, behind a made-up block that lets the packer read the stream from there (`PATH_MIDDLE`, `middle.h`): the way back. |
| `entry` | The way there: where in a block a stream goes on that began in an earlier one, what the text before that is, and what is put in front of it so that it can be read as a stream. `bundle` keeps the text from one block to the next. It is only proved that this ends and breaks nothing. |
| `spelled` | Bytes that a text spells out in base64 or hexadecimal digits, and text of 16 bits a character (`PATH_SPELLED`, `spelled.h`): the way back. One code reads the notes and writes them. `apart` finds such text and takes it out for packing. Of that it is only proved that it ends and breaks nothing. |
| `forecast`, `strides`, `symbols`, `tokens` | Text as tokens, most of which were there before (`PATH_TOKENS`, `token.h`): what a number may be, from the ones before it, to the last bit of its float (`forecast.h`); by how much numbers at a place differ from the last one there, and how likely that makes each digit; half a byte, from what stood in like places; and the predictor of all of it, which is there once for both ways. `restore` does what its spec says, and `packed` writes a stream that `restore` gives the data for, in the memory that `packed` names or in more. |
| `scans`, `squares`, `drawn`, `seen`, `bands`, `cosines` | Pictures of cosines, as JPEG stores them (`PATH_COSINES`, `cosines.h`, `drawn.h`, `passes.h`): writing their Huffman codes again from the numbers, in one pass or in several; the numbers, each foretold from the blocks around it, in drawings also from the two levels that a block's coarse waves tell of, or from a block before that was the same; and data with such pictures in it. `restore-length`: what comes out has the length that was asked for. Packing: **`packed-returns` in `bands`: from what `packed` writes for the numbers of a band, `band` gives the same numbers,** in each of the four ways, with one code for both directions. **`numbers-back` and `comes-back` in `cosines`: any numbers of a picture come back from their coding, and data with any pictures in it from what is left without them, the notes and these numbers.** What that asks for is said at `cosined-back` below. |
| `mosaics` | Finding such pictures in data, reading their Huffman codes in one pass or in several, and the notes from which the codes are written again. For data without its header, it finds out how wide the picture is. The table of steps is looked for in the 128 KB before the codes, since C 33a82ec, which goes back to the oldest table that it remembers, can take minutes for that. It is only proved that this ends and breaks nothing. |
| `frames` | The first part of packing by path 27 (`frames.h`, `settle.h`, `second.h`): finding frames of video that lie in the data as they are, in which of nine layouts, how large, and where each begins, whatever lies between them. Nothing here looks for a header. It is only proved that this ends and breaks nothing. Nothing uses it yet. |
| `bzip` | Data that held blocks of bzip2 (`PATH_SORTED`, `unbzip.h`): `restore` makes each block again from its text, by the sort, the ranks and the tables of codes that the program itself would have chosen, or by those that were kept, and puts it at the bit where it stood. **`packed-returns`: what `packed` writes gives the data back.** `turns-sorted-returns`: the sorted block is what the definition says, whatever the fast way to sort gives. `restore-length` and `restore-more`: what comes out has the length that was asked for, and is the same with more memory. |
| `unsorted` | Finding such blocks in data, wherever they begin, and opening them. A block counts only if packing it gives the same bits. It is only proved that this ends and breaks nothing. |
| `fax`, `points`, `pages` | Data that pictures of black and white points were taken out of (`PATH_POINTS`, `points.h`, `fax.h`): the codes of fax machines, the rows of a picture, each point foretold from those around it, and the data with its pictures in it again, by notes that say where they stood and how large they are. `restore` does what its spec says for any notes and streams, and what comes out has the length that was asked for. **`comes-back`: data with any pictures in it comes back** from the data without them, notes that name them and the streams of their rows. Nothing here packs by it. |
| `colors` | Pictures of few colors, a byte for each pixel (`PATH_ASKED`, `asked.h`). A pixel is nearly always the color at its left or the one above it, so these two are asked for, and only what is neither gets its color named, bit by bit. In a flat stretch one question settles 16 pixels. One code reads and writes. **`decode` does what its spec says for any stream, and gives as many pixels as were asked for (`all-exact`). `write` never gives up on a picture whose colors have no more bits than it is told, and what it writes gives the same pixels.** Nothing packs by it here. |
| `shapes`, `kinds`, `levels`, `sides`, `strips`, `films` | Frames of video (`PATH_VIDEO`, `video.h`, `vid.h`): how the errors of samples are distributed (`vkern.h`); how samples lie in their bytes, also three of 10 bits in 4 bytes, or 10, 12 or 14 bits without gaps in seven orders; which values occur, where not all do; a frame's vectors, weights and widths, also those that go by places; its samples in strips of 32 lines; and the film: which frames are the same as the one before, which are packed by another path, the bits and samples that are kept elsewhere, and the sound and other data between the frames. The code meets its spec (`restore` in `films`), and what comes out has the length that was asked for. Any samples come back (`frames-back` and `film-back` in `films`), and in `inside` whole films do. Nothing here packs by it. |
| `recolored` | Films of red, green and blue that were made from planes with fewer samples (`hidden.h`), as most programs do when they show or change a film: `inside` restores the smaller film first, and `whole` works out the colors again, in place, from the last frame to the first. `colors`, `tables` and `odds` read the notes on it, and `exact` puts right what comes out otherwise. **What it does is what its spec says (`whole`, `exact`), and in `inside` such films come back (`hidden-film-back`).** Nothing finds or packs them here. |
| `vectors` | Numbers whose squares add up to 1, such as those that say which way a surface faces (`PATH_VECTORS`, `vectors.h`). The last number of each vector was replaced by how far its float is from the one that the others give, and `back` brings it back. **`there-and-back`: whatever numbers they are, and wherever.** `forth` is the way there, for places that are known. Nothing finds them here. |
| `counters` | Numbers in text that go on from line to line (`PATH_COUNTERS`, `counters.h`). Each stands at a place that has a rule, and what is stored is how far it is from the number that the rule foretells. `restore` is the way back, and `forth` the way there, for rules that are known. **`comes-back`, in its specs: any text comes back, with any rules.** Nothing finds the rules here. |
| `corners` | The triangles of a surface, three numbers for each, that say which corners it has (`PATH_CORNERS`, `corners.h`). Most share an edge with one before, so a byte says which of up to 32 guesses is right, or how far off the number is. `restore` puts the triangles between the other data again. **`there-and-back`, in its specs: whatever numbers they are.** Nothing finds or packs them here. |
| `calibrated` | Floats of 4 bytes that were whole numbers once (`PATH_CALIBRATED`, `calib.h`): an instrument's counts, times a step for each column, and with a background that changes slowly. `floats` makes them from the counts, the steps, the background at the knots of a coarse grid, and by how many of its last places each float misses what these give. All of it is whole numbers of 64 bits that wrap around, so nothing can fail, whatever the notes say. **`floats-back`, in its specs: any floats come back, whatever steps, background and counts the packer takes.** Nothing finds them here. |
| `records` | Records that say how long they are, taken apart into columns, words and strings (`PATH_CHAIN`, `chain.h`). One code reads the columns and writes them. **`packed-returns`: what `packed` writes gives the data again**, whatever the packer wished for. |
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

restores what `prototype/fast`'s `fast c FILE PACKED` wrote: a file of up to 64 MiB, which is one block behind "FST5", and a longer one, which is cut into blocks
("FSTB"), also in parts (PACKED.001 and so on). It unpacks as many blocks at once as there are processors, or as OMP_NUM_THREADS says, as long as they say together that they take no more than three quarters of the memory that is left. OUT gets its name when all of it is right.

**Which files of the C program it restores.** It reads the forms of the C code of 1 January 2027, which is in the same commit as this file. What it can't restore it refuses, and it writes nothing then.
158 pieces of real files, of up to 600,000 bytes each, were packed by the present version and by three earlier ones, bca3825, a1b3f43 and 33a82ec:

- **From the present version 158 of the 158 come back.** So do the 158 whole files that they are pieces of, 952 MB in all and up to 67 MB each, and the 25 datasets of the benchmark. 120 made-up files for path 34 came back as well.
- **From bca3825 all 158 come back too,** since only path 34 is new, and that films may stand one level deeper. Packed by that version there were also 1,258 files of at most 128 KB, 1,200 of them from a Linux system, which are those that the second opinion is for, and 405 made-up files with surfaces, for paths 31 and 32. Five real files with surfaces do too, of 0.2 to 36 MB.
  Path 33, for numbers in text, came last. With it all 158 pieces, the 158 whole files and the 1,258 short ones were packed again, and all came back and passed `fast_check`. 16 of the pieces, 16 of the whole files and 15 of the short ones hold path 33.
- **From a1b3f43 23 of the 158 come back,** since path 4 has another form now. All 158 did until it was replaced.
- **Films** (path 27) have another form, too, since 30 December 2026 (see below). A program of a1b3f43 can't restore them, and this one refuses those of a1b3f43. None of the 158 holds frames of video. For those there are the 21 films of `prototype/corpus/video`, 1.3 GB in all, which all come back and pass `fast_check`. Three of them use what is new. No one of them looks around in other planes, so six films were made up as cameras make them: each pixel has one color, and the others are filled in. They come back, too, as do two frames each of two camera masters with 12 bits. The 35 short films that ffmpeg wrote with their samples in other layouts all come back, too, and pass `fast_check`. Three of them have red, green and blue that were made from planes with fewer samples, and the C program packs these planes (see below).
- **From 33a82ec 23 of the 158 come back.** Its paths 4 (the last bytes, which have changed twice since), 14 (rows of bits) and 24 (pictures of cosines) have an older form, which isn't read any more, and most files have path 4 somewhere within. Until these were replaced, 157 came back. Path 18 (ranks) and the table of files in blocks have changed, too (see "The version of 29 December 2026" below).

What this program itself packs it restores (see "Packing with it"). Then:

- **It writes the file that the spec gives, or nothing that counts** (`restore` in `whole`): with `Ok`, what was written behind the older bytes of the output is what the spec restores.
  If it refuses the packed file, so does the spec. "It couldn't be read" is only said of a source that can't be read.
- **A file comes back** from its one block (`file-one-back`) and from its several blocks (`file-many-back`, and with copies from earlier blocks `cells-back`), for every packer whose blocks come back within the memory that they may take.
  In front of a single block nothing says how much that is, so it may take all that a block of its length can. A file of more than 64 MiB may be cut anywhere, into blocks of up to 64 MiB.

`fast` itself opens, reads, writes and renames files, and none of that is proved. As it was in 33a82ec, it was compared with `fast d` of that commit: all 34 datasets and the 101 new files came back, and so did 17 files
of 100 to 201 MB, which are cut into blocks, 3 of them also in parts, within 350 MiB. All 21 films of `prototype/corpus/video` came back too, and so did 4 more long files that hold frames:
a film of 346 MB, stacks of scans, and documents. Of 7,400 archives, most of them damaged, cut, joined wrongly or with a part missing, both refused the same ones and restored the others to
the same bytes. Output into a pipe, a device or through a link, over an older file and onto a full disk goes as in C, and if the program is stopped, nothing is left behind.

On one thread it takes more cycles than C by these factors, counted on pieces of up to 1 MB of all 34 datasets and on 20 MB of a few: up to 2 for sound and for tables of numbers, 2 for short texts, 3 to 4
for pictures, 3 for files with long repeats, 5 for long texts, and 4 to 6.5 for programs. Half of the pieces take no more than twice as many. C also works on all parts of a block at once, and this program on those that are told of each other, when restoring.

## Checking what was packed

    bazel build //engine/fast_check
    bazel-bin/engine/fast_check/fast_check PACKED ORIGINAL

says whether PACKED gives ORIGINAL back, so that ORIGINAL may go. PACKED comes from the C program or from this one, and may be in parts. It restores the file with the code of `whole` and `inside` that is described above, as many blocks at once as `fast d` does, compares each with the file, and forgets it.
It opens both files only to read them, writes none, and has no code in common with the C program. The answer is its exit code, and for all but 0 a line says why:

| Code | |
|---|---|
| 0 | the same bytes come out |
| 1 | a fault: a block gives other bytes than those of which the packer took the checksum, or the outline or a list of copies is damaged, or the end is missing |
| 2 | it was called in another way |
| 3 | it can't check this way yet, or a block is damaged. The two can't be told apart. It names the block and its path |
| 4 | ORIGINAL isn't what was packed: it has changed since, or while it was checked, or it is another file. That is no fault of PACKED: all of its blocks give bytes with the checksums that were taken when it was packed |
| 5 | a file can't be read |

`fast_check --version` prints a number that goes up when the program reads another form, to be kept beside what was checked.

**What a 0 means is proved** (`check` in `checker`): the spec of the format gives, for the bytes of PACKED, just the bytes of ORIGINAL. For that the contract of `restore` is enough, and no checksum plays a part. Two things are not proved: that the files are read rightly, and stay as they are meanwhile (it looks once more
at the length and the time of the last change), and that a file which doesn't pass really differs. For the comparison of a piece that is proved too, but not for all of `check`.

`python3 engine/fast_check/compare.py C_PROGRAM 1 FILE...` packs with C, and changes the originals (a byte, the length, all) and the packed files (a byte, cut, longer, in parts, a part missing). A damaged file may pass just when the C program restores the original from it too, since some bytes at the end say nothing.
With 5 made-up files, one of 80 MiB in several blocks with copies, and 5 real ones, all 288 calls ended as they should, and so did 172 with a film among the files. The 158 pieces of real files from the C code of 29 December 2026 all pass, and so do the 21 films and the 35 in other layouts (see above).

It takes longer than packing with C, since it restores more slowly than C, and works on several blocks at once. Seconds for files of 201 MB, which are cut into six blocks, and (the last two) of 67 MB in two, with other programs running.
They were measured before path 4 got its present form here, which computes with vectors and took 44% and 17% fewer cycles for two samples, and haven't been measured again. Nor did the parts of a block that are told of each other share the threads then, as they do now where there are more threads than blocks (see below the table):

| | C packs, 1 thread | C packs, 6 threads | C restores, 1 thread | `fast_check`, 1 thread | `fast_check`, 6 threads |
|---|---|---|---|---|---|
| programs and libraries of Python | 23 | 6 | 25 | 144 | 27 |
| a large program | 31 | 6 | 29 | 180 | 39 |
| Java modules | 75 | 17 to 32 | 111 | 392 | 75 |
| pictures | 33 | 19 | 18 | 62 | 36 |
| documents, with scans that C packs as frames of video (path 27) | 150 | 66 | 77 | 362 | 119 |
| games of chess | 11 | 2.5 | 9.8 | 39 | 20 |
| an archive of parts for models | 72 | 24 | 64 | 206 | 111 |

Since 30 December 2026 the parts of path 4 that are told of each other share the threads that the blocks leave free. Seconds of `fast_check` for files of one block, packed by the C code of that day, with the machine busy with other programs, so they say little more than that it helps:

| | 1 thread | 3 threads | 6 threads |
|---|---|---|---|
| a map in an archive (3 MB) | 3.8 | | 2.6 |
| a list of earthquakes (8 MB) | 3.3 | | 1.1 |
| a game's levels and pictures (29 MB) | 21.2 | 10.4 | 10.3 |
| a scanned shape (43 MB) | 30.8 | 10.8 | 6.6 |
| a small language predictor's weights (19 MB) | 12.6 | 6.9 | 4.4 |

It took no more memory for that, 0.18 to 0.26 GB, but up to a third more time of the processors, all threads together. Only path 4 gains by it: where another path takes most of the time, more threads don't help. With six threads and the usual seven parts beside the first, two parts share one.

It needs 0.13 to 0.49 GB of memory for these on one thread, and 0.39 to 0.91 GB on six. Films take longest: for the 21 of `prototype/corpus/video` C packed for 40 seconds and restored for 6, and `fast_check` took 136, on one thread each.
How many blocks are unpacked at once is proved never to be more than there are threads, nor to say together that they take more than the memory that is allowed, unless it is only one. That they really take no more isn't proved: the six blocks of the Java modules say 3.9 GB, and took 0.84.

## Packing with it

    bazel-bin/engine/fast/fast c [-v] FILE PACKED [THREADS]

packs a file of any length below 2^63 bytes. It packs so far by paths 0 to 26 and 28. (Paths 27, for video, 29, for pictures of black and white points, 30, for pictures of few colors, 31, for vectors of length 1, 32, for the triangles of surfaces, 33, for numbers that go on from line to line, and 34, for floats that were counts, are only restored.) Up to 64 MiB it is a single block, and a longer one is cut into blocks of 32 MiB, of which it holds one at a time. Each block is stored, or packed by path 12 (at most four byte values), 14 (rows of
bits), 1 (without its long repeats), 4 (sorted, or each byte foretold by the last ones), 2 (a table of numbers of 1 to 4 bytes or of floats, or sound, also when it went through a lossy codec), 3 (a picture, also by the hidden planes of a photo), 17 (text as tokens), 6 (records of up to 64 bytes, each byte foretold from the ones above and before it), 10 (records that say how long they are, as columns), 5 (lines of text with their numbers as a table), or 7 and 23 (with its
streams of deflate and LZW unpacked, whose parts are packed by the same paths, and may hold streams again). Bytes that a text spells out, and text of 16 bits a character, are taken out first (22, up to three deep), and
decimals lose the digits that say nothing (21). Before the others the data may be rewritten by paths 13 and 11 (text without the breaks of its lines,
and with codes for words), 18 or 16 (numbers or colors as ranks, or moved to where the predictors look for them), 15 (floats as whole numbers of a unit), 20 (records that lead to the next, without the fields that follow from the last one), 8 or 19 (distances as places) and 9 (numbers in a text
as what they differ by), one within the other. The smallest is taken. A block whose parts are unlike, or whose streams hold more text than 192 MiB, is cut into pieces first (26), each packed by itself. Pictures of cosines, as in JPEG files, are taken out before everything else (24), then blocks of bzip2 (28), and what is left is packed by the other paths, without cuts. Where a block begins within a stream of deflate, a made-up block or the text from the block before is put in front, so that the stream can be unpacked, too (25). For more threads there are fewer cuts, since pieces are restored one after the other. THREADS says for how many threads that restore a block at once path 4 cuts it into parts, 1 if nothing is said. Three parts or more are told of each other, if the block has the memory. What is proved:

- **The file comes back** (`ok` of `pack` in `bundle`, with `Ways` of `fill`): if `pack` says `Ok`, then what it wrote behind the older bytes of the output is something for which `restored`, the spec
  of `whole`, gives the file. `restore` does what that spec says, and `there-and-back` in `fill` puts the two together: whatever `restore` writes for what `pack` wrote is the file.
- **Within the memory that each block states.** `restored` refuses a block that needs more than it says, so this is part of the claim above.
- **No choice of the packer can lose data.** The contract of each way says that what it gives comes back, and the smallest is taken. Which way that is, and how small, isn't proved.
- **"It couldn't be read" is only said of a file that can't be read,** and "too long" only of one of 2^63 bytes or more.

- **The same code foretells the bytes when it packs and when it restores.** The predictors of paths 4 and 17 are there once each, and `mirror` says where their bits come from or go to. So the two
  can't learn different things, and the round trip needs only that each byte is the one that was wanted. For path 17 not even that is proved: `packed` builds the text from its own decisions, just as
  `restore` does, and gives the stream only if that text is the data.
- **What isn't sure is tried out.** The first part of long data is gathered from all over it. The packer has the restorer's `spread` put it back, and takes the data as it stands if that fails.
  The order of sorted data is undone and compared, and so is all of what the paths other than 0, 4, 6, 12, 14 and 17 wrote. The restorer is proved, so this is enough for the theorem, and nothing has to be proved of what found the order, the repeats,
  the streams, the weights of a table or the unit of a column. So for each of these other paths, 10 among them, it isn't a proof about its packer that keeps the data, but the trial.
  It costs the time that restoring takes. If the trial fails, the data is packed in another way, or stored: nothing is lost, but it takes more room, and `-v` says so, since each such case is a fault
  of the packer. There were four. One was repaired before 33a82ec: it stored `dickens.zip` and four other archives. The second was in 33a82ec: for data in an archive that is itself in an archive, the packer
  took paths that the format allows only further out. The first 6,000,000 bytes of `silesia-mozilla.zip` took 5.99 MB for it, and take 2.83 MB now. The third was in 33a82ec, too: where the text of an archive
  was rewritten by several paths, one within the other, these held more than the restorer may. A made-up archive of 24,347,641 bytes with 214 MB of text took 15.0 MB for it, and takes 0.94 MB now. The trial had not failed for any of the 1,174 files that
  were packed to look for this (1,355 trials), and with the repair it didn't for 380 random pieces of archives, pictures, sounds and programs. The fourth came with path 24 and was never committed: where a long text holds a picture of cosines, the restorer holds
  the text once more without it, and the packer didn't count that. 199 MB of text with a picture of 0.3 MB, packed by `gzip -9`, took 18.86 MB for it, and takes 2.84 MB now. C counts it. That the trial never fails isn't proved.
- **What the parts of long data are told comes back** (`together-gives` in `parted`, from `there-and-back` in `told`): whatever places the packer names, and whether these fit or not. So nothing has to be
  proved of `finder`. A place that is named lies at least 4,160 bytes nearer to the start of its part (`apart`), so a part that is the farthest behind always finds the bytes that it reads there (`goes-on`).
  That is what C's threads, which wait for each other, rely on. Here all parts go on by 4,096 bytes, and only then learn what the others have. So the spec says what a part may read there: what was known when the round began. That is no other format, since nothing nearer may be named. But that both are the same is compared with C, not proved.
  Within a round the parts don't need each other, so they may be computed in any order, or at once: `one-round` in `told` says that what comes out is what the spec says. When restoring, `at_once` shares them among the threads. The packer still takes them in turn.
  How many threads there are, and whether they have about as much to do, is in no contract. Of 42 faults that were planted here, 38 were refused, 5 of them only in a second or third form, and the other 4 only change how the work is shared: that any thread may start others, one part for each thread, no more than two shares, and all threads for each block.

The theorem on several blocks doesn't take the packer as a function in the spec: `cells-back` in `whole` speaks of any list of blocks that hold the file, with or without copies, so the code may choose freely.

**A file that changes while it is packed is outside of all of this.** Tested, not proved: if the file changes while it is packed, the archive still restores, to bytes that were read at some time, or packing says that it failed.
Every contract that speaks of a file takes it as fixed: `have`, `confirm` and `part` in `copies`, `pack` and `alone` in `bundle`, and for the packed file `outline` and `whole`. So this is where the proofs say nothing, and where something is read twice:

- **Earlier bytes that a block copies** are read again, and only used if their pages have the checksums that they had the first time (`have`). No proof needs that check: without it the build passes.
- **The length** is asked for once, when the file is opened. If the file gets shorter, packing fails, and if it grows, the archive holds as much as there was at first.
- **Cuts within a stream, and where a stream goes on in the next block,** are found in blocks that are in memory. They are read once.
- **The packed file** is read again when it is restored: first the table, then each block and its list, which have to have the checksums of the table. So a change there should be noticed. That isn't tested.

A trial has a file of 1.1 MB in blocks of 256 KB, with a copy of 180 KB, changed by a build of the program right before its n-th reading of earlier bytes, for all 51 of them: 3,000 bytes in source and copy alike, only in the source, or only in the copy,
each at the start, in the middle and at the end, or the file gets shorter (twice), empty or longer. In all 714 runs the archive was restored, each byte as it was before or after the change, or packing said that it failed (when the file got shorter). Without the check, 36 archives couldn't be restored, all of them where source and copy had changed alike.
The C program did the same in its 168 runs, with 12 that couldn't be restored without its check. Unlike C with `--check`, this program doesn't compare what it packed with the file at the end.

**Which C code each trial needs.** `FAST=FOLDER` in front of a trial names the folder with the C code. Without it the trials take `prototype/fast` as it is now. `git archive 33a82ec prototype/fast | tar -x -C FOLDER` gets the
code of that commit, which is then in `FOLDER/prototype/fast`. No BUILD file compiles C, so `bazel build //engine/...` doesn't depend on it. On 29 December 2026 each trial ran against 33a82ec and against the version of that day, with few cases and with the C code built without sanitizers (`CFLAGS=-fno-sanitize=all`):

| Passes with | Trials |
|---|---|
| both | `apart`, `arranged`, `coder64`, `columns` (both scripts), `cuts`, `entry`, `lapped`, `lattice`, `moves`, `pictured`, `pixels`, `planes`, `repeats` (both scripts), `texts`, `tokens` |
| 29 December 2026 only | `blocks`, `bzip`, `chained`, `cosines`, `films`, `found`, `mosaics`, `overlapped`, `pack`, `pages`, `samples`, `tabled`, `tables`, `unsorted` (both scripts) |
| 33a82ec only | `frames` |

Ten trials need the C code of 30 December 2026 since then, for the new forms of paths 4, 7, 11, 17, 23 and 27, for paths 30 to 33 and for the memory that each block says: `blocks`, `colors`, `constants`, `deflate`, `either`, `films`, `inside`, `suited`, `texts` and `tokens`. None of the trials makes up blocks with path 34 yet.

`found` agrees with that code for 298 of 300 made-up archives. In the other two it names another habit than C for three streams, since C has looked for habits in another order since a1b3f43. That only changes how many notes a stream needs.

`rewritten` needs no C code, and `constants` no crate that is built: it reads the sources. `frames` is the finder for path 27. It needs 33a82ec, since C has found more layouts since then. `compare.py` of `inside` makes up blocks of all paths but 28 at once.
Other results in this file are with 33a82ec where nothing else is said. Those that name 30 December 2026 are with the C code of that day, which is in the same commit as this file. Where they name the version of 29 December 2026, that is its code as it was on that day or the day before, without its last changes, but for the results of the table above, of `pages_trial` and of paths 4 and 14. The long runs in the table of trials below are older: they were made on 27 December 2026 with the
C code from before 33a82ec.

**The version of 29 December 2026.** Paths 28 and 29 and eleven more things here are as in the C code of 29 December 2026, and a program of 33a82ec refuses files with them:

- **Files in blocks have another table, and a block may copy what is earlier in the file** (`far.h`). It says at its end that it ends, not how many blocks there are, and each block may have a list of copies: how many bytes stand in front of each, how long it is, and how far before it its source lies, at least 4,096 bytes. So each of the port's
  blocks of 32 MiB holds that much that is new, and may stand for far more of the file.
- Paths 21 and 22 may stand one level deeper, so also within a packed stream or what path 24 or 28 leaves. Texts and tables of numbers in archives get smaller by that.
- Path 2 has numbers of 3 bytes, tells the lowest bits of the words once where nearly all words of a column have the same, and lets the filters of the second stage work on numbers of 17 to 24 bits, of whose errors they leave out as many of the lowest bits as a byte for each column says.
- Path 4 has two more lists of contexts, for pixels of one byte and for longer ones, which look at the pixels to the left and in the three rows above. For text, numbers of a table may follow from others by rules, and words by how far back they last stood, by what came after the same values, or by numbers near to those that are expected.
  The packer says in front of the text which of these it takes. All of them are read here. The packer of this port uses neither the lists for pixels nor what takes a search (see `switches`), so for some texts C writes other bytes.
- Path 14 foretells a bit by eight neighborhoods, some wide and some tall, and mixes what they say. The packer here writes that form, too.
- Path 29, POINTS, takes pictures of black and white points out of data, such as the scanned pages in a PDF file, also those that were packed with the codes of fax machines. It is only read here.
- Path 24 also takes pictures with four colors, as for print. A drawing may be said in two more ways, one of them or both: its fine waves are foretold from its coarse ones, by turning these back into points of two levels, and a block that is the same in all 64 numbers as one before is said by which one that was. All of it is read here. The packer here takes pictures with four colors, but neither of the two ways.
- Path 27 says in front of a film how its samples lie in their bytes. Before, each had one or two bytes of its own. Now three may share 4 bytes, or samples of 10, 12 or 14 bits may follow each other without gaps, and of samples with 16 bits the lowest one or two may be kept elsewhere. If only some values occur, as when 8 bits were stretched to 10, a table says which, and samples that it doesn't have are kept elsewhere, too.
  A sample may be foretold from 36 around it instead of 16, from the errors of the frame before, and from the other planes. The packer says for each plane which of these 64 inputs it uses. All of this is only read here.
- Path 12 is also tried for data within a stream.
- Path 18 has words of 1 and 3 bytes, for pixels that name colors, and its list of values may stand in an order of its own (order 3): then it holds each value as it is, and not the gaps between them. It may stand one level deeper, for pictures in packed streams that are in others. In `rewritten`, `colored` finds
  where such pixels begin, and `scaled` puts the colors in an order in which those that lie side by side are close. Whether that order, that of the names, or numbers with a sign suit the data best is found by packing parts of it.
- Path 16 turns words of 3 bytes round, too. `turned` in `rewritten` looks for them where bytes are closest to those 3, 6, 9 or so before.
- What stands between packed streams (paths 7 and 23) may be packed by all paths that data beside them may, also in an archive that is within a stream.

Path 25 may also stand within 26 now, so a stream that holds more text than one piece may unpack is cut and goes on in the next piece. The format allowed that before. A made-up log of 240 MB in one zlib stream of 36,735,424 bytes takes 16,006,028 bytes, 36,730,134 before and 14,125,035 by C, which packs it as one block.

**Path 4, since 30 December 2026.** A program of a1b3f43 refuses files with it, and this one refuses path 4 as a1b3f43 writes it:

- **Blocks.** When a match has carried 32 bytes or more, the next bytes, up to 32 of them, are one question: does it carry them all? A block ends at the latest before the next multiple of 256, where the data end, and where another place to copy from takes over. How likely a yes is, is learned for 20 levels of how often such places have failed, four lengths of the match, whether the match before it says the same, and whether one ended at that place already.
  Only if it is 90% or more the question is asked, and else each byte comes by itself, as before. After a no, up to five more questions find where the match ended, and of the next byte it is known then which one it isn't.
- In texts, the contexts of a field know whether the line has been the same as the one before it so far. One of the relations between numbers is `2 * b - a` now.
- **Numbers have a third key** (`digits`): the last number that stood behind the same byte, how often that byte came since, and the kind of what was before it. By it a number may follow from that last one, too. The second and the third key only speak if they say something else than the last number again. The tables are three times as large as in a1b3f43.
- **Columns** (`cells`). In a text with rows of columns, such as a CSV file, a field is numbered by its column and by how far into it it is, up to 8 numbers for each column. So a row with one word more doesn't shift all fields behind it. What stands between the columns is the commonest sign of a line, and it counts once 8 lines in a row had as many columns as the one before.
- **A second opinion.** For data of 2,048 to 131,072 bytes a second list of contexts, one for texts and one for all else, learns the same data beside the first one. For each bit both say a number, a power of 2 for the odds, and two weights that are learned from the data add these. Then each learns from the bit as if it had been alone, and so do the weights.
  The question whether it is the likeliest byte goes the same way, with two weights of its own. Where the first list alone is 90% sure of that byte, it is asked alone, and after a yes the second one learns nothing. One bit in front of the data says whether there is a second opinion. Pictures of pixels don't have one.
  The packer here switches it on wherever it is allowed, as C does. Its tables take memory that 32 MiB for the program don't cover: a block of 131,072 bytes said 34 MiB, or 35.7 MB, and up to 36.2 MB may be needed. That is why it is 40 MiB now (see below).
- Where the predictor starts there are nine rows of averages instead of seven, all of them new.
- The packer codes data on one thread, all in one go, where fewer than two parts would pay.
- Which list of contexts suits data is found out by a race over a few pieces of it. For data of 256 KB and more, two lists that go from the end to the start stay in it for longer, and nobody drops out for 24 bytes more or less. Both programs do so.

**Path 11, since 30 December 2026.** A text without bytes from 128 on always has the same map of which bytes stand for words: all but the first ten of these. So the number in front says now whether the map follows (0 and 1) or is this one (2 and 3), which saves 16 bytes for each such text. More than 3 is refused. Before, any number was taken, and only counted as odd or even.
A program of a1b3f43 reads a 2 or 3 as if the map followed, so it doesn't restore such a file. Both packers here name the usual map wherever they can, and both programs also read it where it is written out. `worded-back` holds either way.

**Path 17, since 30 December 2026.** Numbers in a table often differ from the one above by one of a few steps. So each place for numbers keeps the last 15 such steps and how often each came, also after which, and where no context knows the next number, its digits are foretold from them, too. How much that counts is learned at each place.
Nothing new stands in the archive for it, but the probabilities are others, so a program of a1b3f43 can't restore such a file: it finds a wrong checksum or an error. `tokened-back` holds as it did, since both sides ask the same predictor. That the port computes the same numbers as C is only shown by the comparison.
In damaged archives a number may have other bytes than digits. This program counts them as C does, by how much the byte is more than that of `0`, so that both say the same of those archives, too.

**Path 27, since 30 December 2026.** A camera has one color in each pixel and fills in the others, and some films were made larger once. So how well a sample can be foretold depends on its place in a pattern that comes again and again. Each plane now says whether it has a period, of up to 8 columns and 4 rows with 2 to 16 places. If it has one:

- The weights of a set for the samples nearby may be others at each place. What is said is by how much, and these changes come to 0.
- Planes after the first may look at 24 samples around the same place in the first one, or at 29 if they have half as many columns. If they have as many, those after the second also look at 24 in the second one. These weights go by places, too. Planes with fewer rows than the first don't do this, and none does with a period of 3, 5, 6 or 7 columns.
- The widths of the distributions move by places, each by up to 111 steps.
- Changes and moves are told by those of the frame before, or by the set before. Weights that no word of 16 bits holds are refused, as C does.

A film says that it takes more memory now, whether it uses this or not: beside the samples 98,304 bytes for each of two frames, 153,600 more for each plane of these, 380,928 more for each that may look around, and 708,608 for the thread. Where that is more than the film may have, both programs refuse it.
`filmed-back` holds as it did: a packer may choose any side of a frame that some answers to the reader's questions lead to, and `side-found` has one for every frame, without a period. That the port computes the same numbers as C is only shown by the comparison.

**Hidden colors, since 30 December 2026.** Many films hold red, green and blue that were computed from brightness and two colors, of which each belongs to two or four pixels. Then path 27 may name the film of these planes instead, and say how the colors follow from it. If the first number behind the path is 5, there follow:

- the shape: whether a color belongs to two columns, to two rows or to four pixels, the size of a frame, where red, green and blue lie in it, and which byte a fourth place always has, if there is one;
- how many values the two colors and the brightness have and how finely the tables count, how many frames there are, and where each begins;
- a part of its own, packed by any path: six tables of what each value of the two colors adds to red, green and blue, one table for the brightness, the bytes that occur if some never do, and all bytes of the frames that come out otherwise;
- the smaller film, in the usual form of path 27, with 1 to 4 planes. It can't have such colors itself.

What lies in front of the frames, between them and behind them stands in the smaller film, too. So both programs restore that film first, at the front of the place for the larger one, and then work out the frames from the last to the first.
If a color has more than 256 values, the ninth bits of both colors are a fourth plane. So a film may have four planes now of which all but the first have half as many columns, if its samples have one byte each. The programs of a1b3f43 refuse that.
The part with the tables and the planes of one frame are held beside the film. Where they don't fit into what is left of the memory, both programs refuse the film.

**Memory, since 30 December 2026.** In a file of several blocks each one says how much memory restoring takes, and 40 MiB of that are for the program itself, 32 before. A block that says less than that and its data need is refused, by both programs. So this one refuses short blocks of a1b3f43 even where it knows the paths in them. The number is `PROGRAM` in `blocks` and `program` in its specs, and the build refuses a change of only one of them.
For a file of 69 MB in blocks both programs took a block of 34,639,520 bytes from 305 MiB on and refused it with 304, and those with 32 from 297 on.

**LZW by notes, and path 30, since 30 December 2026.** A program of a1b3f43 refuses files with either:

- Many writers of LZW don't take the longest string with its oldest code each time and start afresh after a fixed number of codes. Some take the newer of two codes for a string, some write nothing but single symbols or runs of one, some start afresh whenever it suits them, and some end a block of a GIF file only after a whole code. Paths 7 and 23 took no streams of theirs before.
  Now the notes on a stream may name a habit, and then each place where the writer did something else: that it started afresh or didn't, that it took a shorter string, or another code. A note takes 8 bytes of memory, and they count: there may be no more of them than one for 4 symbols and 16, and no more than there is room for.
- Path 23 says how far a stream lies from the one that is expected, by questions that learn, where a number belongs to another. Before, it wrote the stream's number in 32 bits. A distance of 2^32 or more, or one that leads in front of the first stream, is refused. `pieced-back` holds as it did.
- Path 30, COLORS, is new. It is for pictures of few colors with a byte for each pixel, such as those in GIF files, may stand at any depth, and has no parts that other paths pack.
- Packing here uses neither.

**Paths 31 and 32, since 30 December 2026.** They are for surfaces, as in files for games, printing and scans, and a program of a1b3f43 refuses files with either. Both may stand up to two levels deep, and what they leave is packed by the other paths:

- Path 31, VECTORS, for lists of vectors whose numbers are floats of 4 bytes and whose squares add up to 1. All but the last number are kept, and for the last one its sign and how many floats it is away from the root of 1 less the others' squares. Up to 16,384 lists, each of vectors with 2 to 4 numbers and up to 256 bytes from one to the next.
- Path 32, CORNERS, for lists of triangles whose corners are numbers of 2 or 4 bytes. It keeps which edges have a triangle on one side only, and names a corner by which guess is right: the number after the highest one, the corners at the open edges, those of the last two triangles, and those along the border. What isn't guessed is said by how far it is below the highest number, without counting the guesses.
- Packing here uses neither. The search for them isn't ported.

C also finds such vectors where nobody meant any: 54 of them in the pixels of a small PNG picture.

**Path 33, since 30 December 2026.** COUNTERS is for text whose numbers go on from line to line, and a program of a1b3f43 refuses a file with it. It may stand up to two levels deep, and the text that it leaves is packed by the other paths:

- Each number has a place. One of three things tells it, the same for the whole text: how many numbers come before it in the line and the two bytes before it, only these two bytes, or up to 8 bytes since the last number.
- Up to 64 places may have a rule, and at most 512 places are known. A rule foretells the last number at this place, that and its last step, the number before it in the line, or the last one at this place and the step of the number before it in the line. What is stored is how far the number is from that, behind a mark if that is below 0.
- How a number is written is foretold, too: its decimal places, zeros in front, and whether it has zeros at the end. A number stays as it is, behind another mark, if it wouldn't come back byte by byte, has more than 17 digits, is the first at its place or would get longer.
- Packing here doesn't use it. The search for the rules isn't ported.

**Path 34, since 1 January 2027.** CALIBRATED is for floats that were counts, and a program of bca3825 refuses a file with it. It may stand up to two levels deep:

- Each float is the sum of a count and the background at its place, times a step for its column. The background is known at the knots of a grid, every 2^a columns and 2^b rows, and lies on straight lines between them. The product is rounded to as many bits as the floats use.
- For each float there is also by how many of its last places it misses that. One that misses by too much is sent as it is. The bytes before and behind the floats are kept, and the floats may have either end first.
- The steps and knots, the counts, what is missed and the bytes around are four blocks within this one, packed by any path.
- Packing here doesn't use it. The search for steps and background isn't ported.
- Six faults were put into the code on purpose, and the build refused each. What was compared with C are real archives and the 120 made-up ones, none of them damaged.

Porting it showed a fault of the C packer before that was published: for the bytes around the floats it counted less memory than restoring holds.

`bytes` and `write` in `last` have the contracts that they had, word for word. So what is proved is the same: what `write` gives, `bytes` turns back into the data (`foretold-back` for the whole path), and the data have the length that was asked for (`bytes-long`), though a step may give up to 32 bytes now. That any bytes can come after any others (`reach-bytes`) takes up to 19 questions a byte, 13 before, and up to 46 where there is a second opinion.
With the C code of 30 December 2026 this was compared as the table below says. That the numbers in it are C's (90%, 32, 256 and so on) is only tested, like all numbers of the format: the theorems hold with others too, as long as both sides have the same.

What is proved of the forms of 29 December is the same as before: with the new forms of path 2, `tabled-back` says that a table comes back whatever the weights, the lowest bits, the words that differ in them and the bits that are left out, and `shortened-back` and `spelled-back` hold one level deeper.
`turn-back` holds with words of 3 bytes too. That an archive comes back from its notes is proved now for paths 7 (`opened-back`) and 23 (`pieced-back`), and for path 17 the theorem speaks of any writer (`tokened-back`), see below.
`ranked-back` says for path 18 that data comes back from ranks with words of 1, 2, 3, 4 or 8 bytes in each order that they may have. It follows from `words-back`, `gaps-back` for lists of gaps, and `names-back` for lists of values as they are. That the packer finds good orders, or any, isn't proved: it restores what it packed and compares.
Faults were put into the code on purpose, one at a time: 32 into the new code of `samples`, `tables` and `inside` for path 2, 37 into `ranks` and `inside` for path 18, 9 for paths 21 and 22, 38 for path 28, and 7 into `inside` for paths 16, 7 and 23. The build refused each because a proof failed. For 5 of the 32, 1 of the 37 and 8 of the 38 that was so only in a second form: in the first, the proofs just named
something that the fault had taken away, and such a refusal says nothing about the fault, so it isn't counted. One more change was accepted, check superfluous: it let words of 9 bytes through the first check of path 18, and the next one refuses them. For the older form of path 24, 33 of 34 were refused, 6 only in a second form, and one was accepted, check superfluous: `agreement` in `mosaics` asks whether the rows it compares end within the data, but they are chosen so.
For the blocks of path 4 (30 December 2026) 66 of 68 were refused, 11 only in a second or third form. The other two change nothing: one says the same in another way, and one lets a block pass the end of a turn, where every block ends anyway.
For LZW by notes 48 of 50 were refused, 7 only in a second form. One that was accepted mixes up two habits, in the code and in the spec, which only the comparison with C can tell, and it does. The other allows the notes twice the memory. The theorems say nothing of memory, so no proof can tell. `deflate_trial` does, since its C side refuses notes that this program has no room for. The C program itself doesn't count their memory here.
For the third key, the columns, which stream a number of path 23 belongs to, and the number of symbols of a stream of LZW, 65 of 67 were refused, 1 only in a second form. One of the other two changes nothing (a number below 256 instead of 255, where more than 255 becomes 255). The other lets the packer say a wrong stream in path 23. Nothing is proved of what `found` says there: whoever packs restores it at once and compares, so such a fault costs size and no data.
For the second opinion 67 of 68 in the code were refused, 12 only in a second form. The one that was accepted changes nothing: it takes the second place of the table of odds instead of the first, and both hold 1. Nine more were put into the specs, so that both sides had the same fault, such as a no that rules out another byte than the one that was asked for. `reach-bytes` refused all nine, one only in a second form.
For path 33 all 67 in the code were refused, 55 in `counters` and 12 in `inside`, 13 of them only in a second or third form, two of these changed a little. 34 more were put into the specs, and what the proofs repeat of them was changed along, so that only the round trip could refuse them. It refused 24.
Three were refused only because the proofs repeat the text in yet another form: with two of them the decoder also takes what no packer writes, and with the third neither side learns anything. The other seven change both sides alike, such as what tells a place or by how much a number rose, so no bytes are lost by them. The comparison with C noticed six of them with its first texts.
The seventh, that the number before in the line is still known in the next line, it didn't notice at first, since only damaged data show it. Now the trial takes marks out, too, and it does.
For paths 31 and 32 all 87 in the code were refused (25 in `vectors`, 48 in `corners` and 14 in `inside`), 17 of them only in a second form. 42 more were put into the specs. 27 of these were refused at once. The other 15 change a text that the proofs repeat, so the proofs were changed along with them, some twice. Then the round trips refused 14. The last one changes which corners are guessed, on both sides alike, so nothing is lost by it, and only the proof that the code does what the spec says refused it.
For the new form of path 11, 9 of 9 in the code were refused, one only in a second form, and 5 of 5 in the specs, with the proofs changed along where they repeat the text. Two more were put into the code and the specs at once. That the usual map has 15 bytes was accepted at first, since the theorem then said nothing of archives that only name the map. Now `named-fits` says that it can always be named, and the fault is refused. The other, a wrong number in the map, passes all proofs, like any number of the format. The trial of the tables noticed it.
For the new form of path 27 all 50 were refused, 24 in `sides`, 22 in `strips` and 4 in `films`, 15 of them only in a second form.
For the hidden colors all 76 were refused, 65 in `recolored` and 11 in `inside`, 19 of them only in a second or third form. 28 more were put into the code and the specs at once, so that only the round trip could refuse them, and it refused 25. The other three change how a color is computed: which cell a pixel belongs to, where the third plane begins, and what becomes of a sum that is too small. The theorem takes the colors as the spec has them, so it can't tell. `films_trial` can: with each of the three it found a difference to C among the first 201 films.
For sound between a film's frames 18 were put into the code and the specs at once, and all were refused, though some only because the proofs repeat the reader's text. So for 13 of them that text was changed along, and with it where the writer of the theorem says that the sound is. Then 11 were refused because of the change itself. One was accepted: the reader takes all that is behind the last sound's beginning for sound, and so does the writer. Bytes come back wherever both say that the sound is, so only the comparison with C can tell. The last one was refused only because a name was missing, so it is open whether the theorem needs what it changes: that a list is refused which announces one more piece than it has. In the code alone, 6 of 7 were refused, and the seventh again only for a name.
For the steps of path 17 all 54 were refused, 31 in `strides`, 8 in `symbols` and 15 in `tokens`, 8 of them only in a second form, since the first refusal named only something that was missing. For `any-text-back` all 35 were refused, 29 in `tokens` and `symbols` and 6 in what the theorem itself says; 24 of them were tried in a second form, too, in which the proof names the changed line. In `frugal` 8 were refused because of its contract. One more was refused only because the proof follows other code, so it doesn't count, and one that was accepted is no fault.
(A first run of the faults for path 4 said nothing and doesn't count: a name in the list of faults had overwritten a variable of the program that plants them. So it built nothing, and took each of the faults for refused. Since then it has to accept the crates without a fault first.)
Of the forms of 29 December 2026, 17 of 17 were refused for path 14, 59 of 59 for path 29, 93 of 94 for path 4 and 78 of 82 for path 24, 13 of all these only in a second or third form. For path 27 it was 113 of 113, 11 only in a second form. For the lanes in `beats`, `past` and `spelling` it was 76 of 76, 11 of them only in a second form. Four of these, each a number in a table of `strips`, were accepted at first, and refused once its specs had the values. In `checker` it was 19 of 19, 3 of them only in a second form. Of the 5 that were accepted, 2 change only what a packer asks for, which no restorer looks at,
one says the same in another way, and 2 changed a number in a table. The specs took all tables from the code then. For the long ones they still do:

**Tables of numbers.** What a predictor starts with, curves, codes and the like are tables in the code, 119 of them in 33 crates, for the paths of the fast engine. For all but three of them no proof says that their numbers are right: they are right if they are those of the C program, and that is tested.
`python3 engine/constants_trial/compare.py` prints all tables of the C code and compares every number: all 326,461 are the same (two of the tables are lists of words). With one number changed in each table, it noticed all 121.

- 67 tables of up to 1,024 numbers stand in the specs once more, in `specs/Values.antt` of 25 crates. There the build refuses the code if one of its numbers is changed, as it did for each of the 67.
- 10 are the same two curves of 4,096 numbers, SQUASH in six crates and STRETCH in four of them. Their values stand once in the specs of `logistic`, and all ten are refused with a changed number, too. `stretch-follows` proves there that STRETCH is made from SQUASH as in C: for each chance, the first place that reaches it. That SQUASH is the curve 4096 / (1 + e^(-x / 256)) isn't stated.
- For 36 longer ones, 257,125 numbers in all, the spec takes the table from the code. A wrong number in these passes every proof, and only that trial, or a file that doesn't come back, would show it. They are in `last` (20 tables, 16 of them two automata), `past` (8, another automaton), `symbols` (3), `tokens` and `words` (2 each), and `columns` (1). Most were learned from data or are lists of words, so there is no rule to state for them.
- Two more are powers of ten, which the specs of `tables` and `forecast` say in their own way.
- One is the usual map of path 11, 16 numbers, which the specs of `words` say in their own way.
- For the last three the rule is the spec, and a proof says that the table follows it: the 4,096 odds of a counter in `spelling` (`table-is`), how far each of 64 distances in `beats` has to be ahead (`fars`), and the 8,192 chances in `paired` for the odds 2^-16 to 2^16, in steps of a 256th of the exponent (`follows-rule`). The rule for these compares whole numbers and needs no float.

For single blocks of up to 64 MiB, 9 of 9 in `bundle` and `fill` were refused, one only in a second form. For blocks with copies, 65 of 66 in `copies`, `outline`, `whole` and `bundle` were refused, 21 only in a second or third form. The one that was accepted takes away a check that is needed, but only for files that change while they are packed (above).
For unpacking several blocks at once, 30 of 32 in `whole` were refused, 2 only in another form. At first two of these were accepted, more blocks at once than there are threads or memory for, since no contract spoke of that. Now that of `at_once` does. Of the other two, one can't make a difference (a sum of numbers below 2^32 that never gets to 2^64), and the other only took away names that the proofs use, so it isn't counted.
Compared with C: 4,000 segments by `samples` (833 of them refused by both), 3,600 tables by `tables` (1,382 refused by both), 5,000 blocks by `inside` (3,418 refused by both), and with path 18 in most of them 4,000 more (2,119 refused by both), and 4,000 with the forms of paths 16, 7 and 23 (2,431 refused by both), with sanitizers in C. None differed.
With the forms of 29 December 2026 it was 6,000 blocks by `inside` with `FILMED=0` (3,269 refused by both), and 6,000 more with `FILMED=100`, in which films are as frequent as they can be (4,044 refused by both): none differed.

With these forms and the rules below, 140 files (the 34 slices, the 26 downloads and 80 others, 359.2 MB) take 195,542,415 bytes on one thread, and 199,011,906 with the C code of 29 December 2026, without its picture lists in path 4. The packer before these forms took 196,947,392.
Against C, 52 are smaller, 59 the same and 29 larger. Two are more than 1% larger: `gov-2.gz` (16.4%), and `jena_climate.csv.zip` (5.2%), where C finds better columns to compute others from. All 140 come back from both programs, and this port restores what C packed of them.
For `gov-2.gz` it would help to try path 4 with last bytes on all of the data. That makes it 13.7% smaller, but of 351 files it changes no other, so it isn't done.
Of 36 pictures taken out of such files, 12 are smaller with the new form of path 18 and one is larger (3,330 to 3,493 bytes, as many as with C). Together they take 6,019,081 bytes, 6,399,566 before and 6,014,534 by C.
The changes to paths 16, 7 and 23 alter none of these sizes. 23 sounds whose samples have their high byte first take 22,931,324 bytes, 29,490,111 before: the 15 of 24 bits that changed are 8 to 85% smaller, the recordings 8 to 12%. C takes 24,486,524, and on the recordings it is within 0.5% of this port.
16 made-up archives in archives take 1,339,358 bytes, 1,348,194 before and 1,366,437 by C: 7 are smaller than before, and packing some takes up to three times as long.
60 made-up archives with numbers and bytes spelled out within streams take 1,848,814 bytes, 2,193,657 before and 1,920,553 by C, and come back in all directions. The sizes in the table below are from before these changes.

All sizes in this section are from before paths 4, 14 and 24 got their new form here.

`BIG=1` in front of `either_trial` and `suited_trial` makes data that is long enough for several parts. Without it no trial of single pieces shows whether these are written and read as in C: that was missed once, when C began to
tell parts of each other. `pack_trial` shows it with files of 2 MB and more for three threads or more.

`python3 engine/pack_trial/compare.py 1 300 FILE...` packs made-up files, archives, tables, pictures and the given files for 1 to 9 threads, with this program and with C's, and restores each with both.
380 made-up files and the pieces of the 34 datasets all came back from both. Where C takes the same path, both write the same bytes by paths 0, 1, 12 and 14, and by path 4 where it foretells by the last bytes. (For path 4 that was before the version of 29 December 2026, which says more in front of some texts.)

| | here | with C |
|---|---|---|
| the first MiB, at most, of the 34 datasets, 33.9 MB | 10.95 MB | 11.28 MB |
| the same without `lcg32`, 32.8 MB | 10.18 MB | 10.23 MB |
| 26 downloaded files, 91.2 MB | 40.54 MB | 40.63 MB |

These are for one thread, and all files came back from both programs. `lcg32` holds the numbers of a simple random number generator. C stores it, and this program takes 774 KB of 1,049, so that file alone makes the first sum
look better than it is. Against C at four threads, which then cuts long data into more parts, the downloads take 0.6% less here on one or four. No file is over 1% larger than C's on one thread.
Over 1% smaller are, besides `lcg32`, `webster` (9.2%), `two-sines` (5.8%), `nci` (5.7%), `cubic` (3.7%) and `xml` (3.3%), all of them pieces of 1 MiB, and `jena_climate.csv.zip` (2.1%).

| | compares |
|---|---|
| `python3 engine/suited_trial/compare.py 1 100 40` | path 4 by the last bytes, in each of its 10 ways and with up to 10 parts: 1,200 pieces of data (seeds 1 to 12 with 100 in place of 40, the version of 30 December 2026) were packed to the same bytes but for 13 texts, for which C switches on what takes a search. For 3 of these it also found another way to suit them. All came back from both |
| `BIG=1 python3 engine/suited_trial/compare.py 101 104 10` | the same for data of 2 MB and more, in parts that are told of each other: 20 pieces, 62 MB (seeds 101 and 102, the version of 30 December 2026), were packed to the same bytes |
| `BIG=1 python3 engine/either_trial/compare.py 101 104 10` | restoring such parts: 394 pieces, whole and damaged, 319 MB (seeds 101 to 108, the version of 30 December 2026). Both restore the same, or refuse, as they did for 270 |
| `python3 engine/arranged_trial/compare.py 1 40 40` | path 4 with sorted data: 5,380 pieces were packed to the same bytes |
| `python3 engine/columns_trial/writes.py 1 5 200` | path 6: 651 pieces, 12.4 MB, were packed to the same bytes. With `BIG=1` and seeds 1 and 2 also 20 pieces of 103 MB, 8 of them in several parts |
| `python3 engine/repeats_trial/writes.py 1 60 40` | path 1: 3,240 pieces were packed to the same bytes |
| `python3 engine/found_trial/compare.py 1 200 FILE...` | which packed streams are found: in 1,200 archives, 101 other files and the datasets all the same but for 6 files, of which 5 differ only in streams of 50 to 72 bytes |
| `python3 engine/samples_trial/compare.py 1 4 200` | a segment of numbers, read and written again with C's weights: the same bytes in all 306 undamaged ones |
| `python3 engine/tabled_trial/compare.py 1 6 60` | tables, about which this program has to find out everything by itself: all come back |
| `python3 engine/pictured_trial/compare.py 1 2 60` | 120 pictures: all come back, and take 1.7% more than with C if it is said how the pixels stand. With seeds 201 and 202 it was 2.7% |
| `DEEP=60 python3 engine/pictured_trial/compare.py 203 204 15` | the same, where most are photos with hidden planes: 12% less than with C. The planes were found by both 8 times, only here 12 times and only by C 2 times |
| `python3 engine/overlapped_trial/compare.py 201 201 15` | sound that went through a lossy codec, and other sound: 15 sounds came back from both, and take 1% less than with C |
| `python3 engine/tokens_trial/compare.py 41 60 60` | path 17: with other seeds 11,380 texts, 1,240 of them of up to 300 KB, were packed to the same bytes, and both name the same memory for each. With one byte less, packing and restoring refuse alike. Of as many streams, many of them damaged, both restored the same 8,599 and refused the others |
| `python3 engine/chained_trial/compare.py 301 308 40` | path 10, on 320 files of records that are built in many ways: all come back from both. Where both take that path they are 3% smaller here, and none is over 0.05% larger |
| `python3 engine/apart_trial/compare.py 1 40 90 FILE...` | what paths 20, 21 and 22 take a file apart into. In 3,600 made-up files and 3,781 files of a Linux system, both find the same and make the same of it, 1,948 times by path 20, 486 by path 21 and 756 by path 22, and all come back. C's notes for path 22 were 1 to 8 bytes longer 5 times, after a list that it tried and didn't take |
| `python3 engine/cuts_trial/compare.py 1 5 40 FILE...` | where path 26 cuts, for one thread and for four: the same places in 200 made-up files and the datasets, and in 563 programs, libraries and other files over 3 MB, for one and for eight |
| `python3 engine/entry_trial/compare.py 11 14 8` | path 25: 120 blocks of made-up archives of 4 MiB or a little more. Both say the same of each: where a stream goes on, what the text before it is, and what is put there. A stream goes on in 38 with its text known, and in 12 without |
| `python3 engine/mosaics_trial/compare.py 11 18 60 FILE...` | path 24, where C is told to take the plain way for each picture, as this packer does: 763 pictures in pieces of files, some of them cut or damaged, 160 in several passes and 153 with four colors. Both find the same, and write the same notes and numbers, byte for byte: 31.9 MB of pictures become 21.5 MB. For up to 4 of 60 pieces of a seed another width of the picture is exactly as likely, and each may take its own |
| `python3 engine/unsorted_trial/opens.py 401 440 25 FILE...` | path 28, with the C code of 29 December 2026: which blocks of bzip2 are found, and the notes and the three parts. With this and other seeds the same for 2,200 pieces of made-up files and of 200 real ones, 946 of them with blocks. 1,800 of them went through a C program with sanitizers |
| `python3 engine/unsorted_trial/pack.py 201 212 25 FILE...` | the same for whole files, also within archives, packed twice, damaged or cut: 700 made-up files and 40 real ones came back from both. For 2 files the C code of 29 December 2026 took other forms that are new in it, which this program refuses |
| `python3 engine/frames_trial/compare.py 1 34 12` | the finder for path 27: in 408 made-up files of 608 MB, 9 layouts of video with nothing, marks or sound between the frames, some of them damaged, both find the same frames, so the same layout, height and starts, and in 309 there are some. The same holds for 21 clips and 192 other files. In other damaged files two ways can be exactly as good, and then each may take its own |
| `python3 engine/rewritten_trial/compare.py 21 25 40` | the paths that rewrite data, on 200 files of the kinds that they are for: all come back |

The choices are made by simpler rules than in C. For tables, each width and up to 64 columns are looked at, and the best few are packed for a trial. It tries six
numbers of weights where C tries two, so sound without a lossy past gets smaller here: `two-sines` takes 117 KB instead of 124 KB.

28 pieces of sound, of at most 3 MiB each (6 downloads, and 22 pieces of films' sound and what was made from it), take 29,367,205 bytes, 31,138,316 before the new forms, and 29,788,545 with the C code of 29 December 2026. They were also used to choose the rules, so other sounds may gain less.

Whether sound went through a lossy codec is found out by packing the longest piece both ways, and so is whether two channels are packed as one. Until 29 December 2026 the first wasn't asked, nor was it in C, and pure tones took 43,648 bytes instead of 18,342.
45 made-up tones take 1,387,076 bytes, 1,557,201 before and 1,421,433 by C, and 73 made-up sounds 11,739,883, 11,933,594 before: 40 are smaller and 4 larger, one of them by 8.4%.

The weights for the last numbers of a column come from least squares. Where the numbers lie on a line or a curve, or go round at the largest one, the weights that say just that (1; 2, -1; 3, -3, 1; 4, -6, 4, -1) are taken if the errors have 3% fewer bits by them.
These need no rounding. The 28 pieces above change by less than 0.03% by it, but made-up sounds of 24 bits do, sums of 2 to 12 slow sines over noise of 0 to 30 steps: 16 of them, whose seeds weren't looked at before, take 5,891,593 bytes instead of 8,443,084
(C 9,902,152). 4 of the 16 get larger by it, one by 2.9%. How many weights there are is decided by three pieces of 64 KB, and if two numbers of weights are within 2% there, by a quarter of the data in 12 places.

Data that isn't text is also sorted as a whole, by columns of 2 to 16 bytes if two parts of 32 KB get smaller by that, and the shorter of the two is taken. Sorting takes about a tenth of the time that last bytes take. For text that is mostly digits path 17 only has to be as
small as sorting, not 12% smaller, as in C.

C also tries last bytes on data of 64 to 512 KB that is full of digits, where the first samples speak against it. Here that changed none of 150 such files, so it isn't done.

Which list of words path 11 takes is decided by packing two parts of the text with each.

Paths 21 and 22 are tried out, unlike in C: 21 on 128 KB from the middle of the data, and it is taken if these get smaller, 22 on all of a text of up to 256 KB. Sums of decimals as programs print them (`-2.4599999999999995`) are 4.6% smaller without path 21.

Path 6 is only tried for binary data that takes more than 3 bits a byte by path 4, and only if parts of the data get 1% smaller so. That goes for what is left after a path that rewrites the data, too. C takes path 6 for one of 192 files here, a piece of `sao`, and in just that place. With it all of `sao`
(7,251,944 bytes) takes 2,055,261 bytes, and 2,088,491 without (C 2,053,154).

Which texts are pictures is found out as in C, by what a sample takes. C packs it with `zstd`. Here path 1 takes the repeats out, which tell most of a drawing, and then bytes are counted, which tells most of a photo. Repeats count by the length of their codes there. A sample has 64 KB. Pixels of 3 or 4 bytes are taken if others are less than 5% better, as rows of drawings can look like other widths by chance. Until 28 December 2026 bytes were only counted, which took drawings for photos and a photo of 25 MB for text.
32 MiB of joined picture files took 23,750,772 bytes for it, and take 17,318,671 now (C 22,664,310). A drawing of few colors is always taken as a picture from 128 KB on. Smaller ones mostly take less among the other texts.
20 made-up archives with such drawings take 168,006 bytes, 181,328 before, and 169,838 with the C code of 29 December 2026 without its picture lists in path 4. With those lists, which this packer doesn't use, C takes 140,083.

What passes for a stream that was cut off is taken for numbers if its bytes aren't like noise, as in C. That changes none of 711 files, but such a "stream" gains nothing and shifts what is behind it.

Whether a text of more than 256 KB is a table (path 5) is told by 64 KB from its middle. One that begins with a table and goes on with words isn't packed by path 5 then: a made-up archive takes 21% more than with C for it.

Whether path 4 is tried was decided until 28 December 2026 by what path 1 had written, in which nothing is left to foretell. For `gov-3.pdf` (2,651,155 bytes) that took 1,480,078 bytes. It takes 1,277,506 now, and 1,287,351 with C.

Path 17 is for tables of numbers written as text, above all where path 5 has too few rows to learn from. Pieces of 200 KB of a weather station's readings, of made-up sensors and of made-up trades take 10 to 26% less for it.
Code, markup and prose are smaller by path 4. So text of up to 96 KB is packed both ways, and for longer text two parts of 32 KB tell whether path 17 is tried. That took 0.1 to 0.3 s more for each text that was timed, and about a second more for
2 MB of numbers. A piece of 2 MB of the weather readings is still 4.6% larger than with C, which finds better columns to compute others from.
It isn't proved that `packed` of `tokens` always gives something. Before it returns, it compares the text that the decoder's steps gave with the data, and it stops where the memory doesn't suffice. If there is nothing, `fill` goes on with the
other paths, as for a text that path 17 doesn't suit. The user gets no error, and nothing is lost but size.

Where path 26 cuts, both cut at the same places. But C looks for cuts only if path 22 or 21 didn't take the block, and this program always. For `libQt5Core.so` that takes 239 bytes more of 1.28 MB.

`engine/pack_trial/memory.py` measures the memory that restoring takes and compares it with what each block says. Its runs were made with long blocks, when each block still said 8 MiB less. Short ones it didn't see, and there the program of a1b3f43 does take more than they say (see below). None of the long blocks took more than it said, on one thread, with 40 to 64 MB of real data or 32 MiB of
made-up data: 106 by path 26 in 6 pieces (no block of 32 MiB states less than 289), 556 of 1,505 for an archive with 287 MB of text in two pieces, 107 of 375 by path 24, 273 by path 25, 139 of 341 by path 4 in up to two parts, 466 of 579 in 17 parts that are told of each other and 915 of 1,308 in 41, 227 of 325 by path 5, 192 of 313 by path 17, 143 by path 21, 103 by path 22 (no block of 32 MiB states less than 289), 168 of 349 by path 9, 255 of 349 by path 13, 183 of 288 by path 2 and 191 of 289 by path 3.

**Short blocks took more than they said until 30 December 2026.** They were measured only then, and a block of a1b3f43 can take more than it says in both programs: up to 14 MB more in C, by path 17, and in this program up to 8 MB by path 17. In blocks that begin with path 7 it was up to 13 MiB here, with path 28 up to 11, with 24 up to 7, with 29 up to 6 and with 22 up to 5.
In C the place for path 17's numbers grew by doubling, and the memory that this left behind stayed with the program. Here it was the same with every large block that a step had freed, since the library keeps them for the next one. A later version of this program, which is in no commit, was up to 20 MiB over with pictures of 600 KB by path 24.
Now a place is made once at its full size, and `frugal` gives large blocks back. A block says 8 MiB more than in a1b3f43, too. After that no block took more than it said, on one thread, in either program. That was measured with 2,070 blocks of at most 32 MB: real files, many of them short, mixtures of unlike files and made-up data of 30 kinds. All paths up to 32 stood in them, some only two or three times. 43 blocks of films in the new form, of 2.3 to 33 MB, took at least 44 MiB less than they say, in both programs. 10 more with hidden colors, of 5.6 to 32 MB, took at least 63 MiB less, and ten with path 33, of 34 KB to 10.7 MB, at least 10 MiB less in C and 18 here.
The least room was 2.4 MB, by path 17 with a text that was made for it and that takes this path only if it is forced to. This is measured, not proved: no theorem speaks of the memory that is really taken.

An archive of 27.7 MB that holds 194 MB of text took 1,374 MiB. On one thread of a busy machine, path 4
took about 0.8 s for each MB of binary data by last bytes, both ways (before the lanes that the next paragraph tells of), and sorted it takes 0.17 s to pack and 0.06 s to restore.

**Cycles of path 4.** By last bytes, the first 24 MB of a program (`electron`) take 61 billion cycles to restore on one thread, and 32 MB of text (`ldraw.zip`) 384 billion (30 December 2026, the least of three runs, machine busy, so 10% more or less says nothing).
Before `beats` counted for 64 distances at once and `spelling` heard 8 contexts at once, these were 109 and 460 billion. The C program takes 16 and 149 billion with vectors of 512 bits. Its plain form, without lanes written by hand, takes 143 and 635 billion, so the proved program is faster than that one. What it says and what is proved of it is unchanged.
These are with path 4 as in a1b3f43. The blocks of 30 December 2026 don't make this program faster: for these two samples and three of 1 MB it takes 1% to 2% more instructions than before, and C between 2% fewer and 4% more.

## Files in blocks, and archives in parts

`outline` reads the table of the blocks, `copies` the lists of what they copy, and `whole` restores the file from both, as `prototype/fast/blocks.h` and `far.h` do, but on threads only within `whole`: some blocks are unpacked at once, and what they give is written when all of them are done. `blocks` has what all of them use. How much memory a block may take is read in `outline` and enforced in `inside`.
Each crate's `specs/Format.antt` or `specs/Lib.antt` says what is accepted and what it means, in the steps of the C code. What is proved, in `specs/Theorems.antt` of `outline` and in `specs/Writing.antt` of `outline` and `whole`:

- **Each block claims more memory than 40 MiB and 8 bytes for each of its own** (`accepted`), since none takes less: twice its length for the data and its packed form, and 6 bytes more
  for what each path works with. Blocks of more than 64 MiB hold video, which says itself what it takes, so these claim 40 MiB and 2 bytes for each. C goes by these claims when it restores many
  blocks at once, so it refuses smaller ones too.
- **The blocks cover the file exactly once,** in order and without a gap (`accepted`, `covered`), for every table that is accepted, damaged or not. Each stands for at least one
  byte, holds no more than it stands for and at most 512 MiB, stands inside the packed file, and begins where the one before has ended or later. After the last come a 0 and 4 bytes, and then the end.
- **A copy reads only what is there** (`Goes` in `copies`, which each step of the spec gives): its source lies at least 4,096 bytes before it, and not before the file's beginning. A block with its copies never makes more of the file than it stands for, and the bytes that are copied must have the checksum in its list.
- **No number in the file leads to an overflow or to reading outside of the data.** The code is total and its contracts ask nothing of the bytes.
- **Joined parts are the packed file** (`slices-joined`, `pieces-hold`, and the contract of `Parts::get`): reading across parts gives what reading the joined file gives, and
  never asks a part for bytes that it doesn't have (`pieces-in`).
- **Every cut is refused** (`cut-refused`), whether in a number, a block or the last checksum, and so is every file with something behind its end (`longer-refused`).
- **What is written comes back** (`cells-back` in `whole`): for every list of blocks of which each, with its copies from what is there before it, gives its part of the file, `restore` gives the file. This holds wherever the file is cut, for blocks
  of up to 512 MiB, written as the spec's `written` does it. `bundle` writes just that, and gathers the blocks with `part` of `copies`, whose contract says that each gives its part. That C does too is only tested. `file-many-back` says the same for any packer of blocks without copies, and `table-written` in `outline` that the table is read as it was written.
- **"It couldn't be read" is only said of a source that can't be read.** Which of the other reasons is given isn't proved, but compared with C.

- **The last checksum covers every number that restoring goes by** (`numbers-held`): if the bytes that it is made of are the same for two tables, so are all blocks'
  checksums, all their numbers of MiB, and for blocks with copies the lists' checksums and the lowest 32 bits of what the blocks stand for. For the memory that is so since this port. Before, nothing covered how much memory a block takes, and with a wrong number there C restored
  too many blocks at once and ran out of memory.

No proof can say that all damage is noticed, since a checksum of 4 bytes may fit by chance.

`python3 engine/blocks_trial/compare.py 3 8 2000` makes up archives, whole, damaged, cut and swapped, and compares the tables, or the reasons for refusing, with
those of `blocks.h`. Then both restore archives whose blocks hold their data as it is or in pieces, some with copies, whole and damaged: they have to write the same files, and nothing
but the file that was packed. Two reasons differ from C's: a length of 2^63 or more, and a file that ends within the checksum of a list. C calls both damage, and this program says that the end is missing.
With these seeds, on 29 December 2026, both found the same in 11,590 archives: 2,011 tables were accepted and 9,579 refused, 121 of them for these two reasons. Of 11,645 archives with data the 1,847 that were left alone came back from both, and both refused the others. With 40 MiB for the program they agreed on 1,741 tables, 294 of them accepted, and on 1,737 archives with data, of which 278 were left alone and came back (seeds 3 to 5 with 600 in place of 2000).

With the format of the version of 29 December 2026, 1,200 lists of copies in 10 packed files were changed on purpose, mostly with all checksums made right again: other sources, a copy in two, longer or shorter, more or fewer of them, numbers of 62 bits. A script that lays out the files by itself says what should come out. Both programs
restored 502 to just that, and refused the other 698. 40 made-up files with parts from far back, 118 MB in all, packed in blocks of 256 KB by both programs, came back from both.
8 real files of 35 to 68 MB (programs, a mesh, a body's signals, archives) did so with blocks of full length, and so did files of 0 bytes, 1 byte, 32 MiB, one byte more, 64 MiB and one byte more. The 8 take 138,881,755 bytes, and 138,995,802 by C. The one of them that is longer than 64 MiB is 1.5% larger here, the others at most as large.
As single blocks (up to 64 MiB; C cuts from 48 MiB on) the 7 shorter ones take 131,194,862 bytes, and took 131,661,952 in blocks of 32 MiB: `uv` 3.8% less, `gdb` 1.0% more. Restoring them took up to 442 MiB of memory, and packing up to 2,694 MiB, for an archive of 64 MiB that needed 18 minutes.

## What a block holds

`inside` is `unpack` of `prototype/fast/fast.c`: the length of the data, its checksum, and how it was packed, which begins with the number of a path. Paths may hold data
that another path packed. All 35 paths of the version of 1 January 2027 are ported. A program of 33a82ec refuses a file with a path from 28 on, one of a1b3f43 a file with a path from 30 on, and one of bca3825 a file with path 34:

| Path | What it holds | The theorem that what a writer in the spec makes of it comes back |
|---|---|---|
| 0, STORE | data as it is | `whole-back` |
| 1, BYTES | data with its long repeats taken out | `repeated-back`, from `comes-back` in `repeats` |
| 2, NUM | rows of numbers of 1 to 4 bytes, without the lowest bits that nearly all of a column share, or of floats that are short decimals; or sound that a lossy codec made | `tabled-back`, from `segment-back` in `samples`, `derive-back` in `derived` and `data-back` in `tables`; for sound `sound-comes-back`, from `any-lengths` in `lapped` and `front-back` in `sounds` |
| 3, GRID | pictures: rows of pixels with up to four samples of one or two bytes | `picture-comes-back`, from `sample-reach` in `pixels`, `band-reach` in `planes` and `rows-back` in `grid`; with hidden planes `hidden-comes-back`, from `picture-reach` in `lattice` and `hidden-rows-back` in `grid` |
| 4, BWT | sorted data, or data foretold by its last bytes | `sorted-back`, from `comes-back` in `sorted`, and for the codes of its tree from `tree-named` in `recent`; `foretold-back`, from `comes-back` in `parted` |
| 5, TEXT | text whose numbers stand in a table | `lined-back`, from `comes-back` and `way-back` in `lines` and `raw-back` in `sorted`; `unlined-back` where no byte is left to mark a number |
| 6, CM | bytes in records of up to 2^20 bytes | `recorded-back`, from `comes-back` in `columns` |
| 7, OPEN | an archive whose deflate or LZW streams were opened | `opened-back`, from `comes-back` in `opened` and `any-stream` in `streams`; for LZW, those streams that the packer in `lzw` makes again, with notes or without |
| 8, REL | data whose distances were stored as places | `placed-back`, from `there-and-back` and `way-back` in `places` |
| 9, DIFF | text whose numbers were stored as differences | `differing-back`, from `comes-back` in `differences` |
| 10, CHAIN | records that say how long they are, as columns, words and strings, with what isn't built so beside them | `records-back`, from `reach-planes`, `way-back` and `comes-back` in `records`. Of the packer here, `chained-returns` in `chained` |
| 11, WORDS | text whose words were stored as numbers | `worded-back`, from `text-back` in `words` |
| 12, FEW | data of at most four byte values, two bits each | `letters-back`, from `few-back` |
| 13, WRAP | text without the line breaks that a program put there | `wrapped-back`, from `comes-back` in `wraps` |
| 14, BITS | rows of bits, such as pages in black and white | `rows-back`, from `bitmaps-back` |
| 15, UNIT | records with columns of floats that are whole numbers times a unit | `united-back`, from `given-back` and `columns-back` |
| 16, TURN | words whose bytes were turned around | `turn-back` |
| 17, TOKENS | text as tokens, most of which were there before | `tokened-back`, from `comes-back` in `tokens`: for any answers to the decoder's questions that lead to the text; and `any-text-back`, from `text-found`: each text has such answers |
| 18, RANKS | numbers or colors as ranks among the values that occur | `ranked-back`, from `words-back`, `gaps-back` and `names-back` |
| 19, JUMPS | machine code whose jumps were stored as places | `jumped-back`, from `comes-back` in `jumps` |
| 20, LINKS | records that lead to the next, and tables of them | `linked-back`, from `comes-back` in `links` |
| 21, DECIMALS | text whose long decimals were stored as short ones | `shortened-back`, from `comes-back` in `decimals` |
| 22, SPELLED | text without the runs of digits or base64 that spell out bytes, and those bytes; and text of 16 bits a character, as UTF-8 | `spelled-back`, from `comes-back` in `spelled` |
| 23, PIECES | the same, with streams in pieces, pictures, and numbers that follow from the streams | `pieced-back`, from `comes-back` in `opened` (`Woven.antt`), `comes-back` in `holes` and `any-stream` in `streams` |
| 24, COSINES | data without the pictures of cosines that were in it, and the numbers of these pictures | `cosined-back`, from `band-back` in `bands`, and `numbers-back` and `comes-back` in `cosines`. That writing the numbers gives the picture's bytes is what it asks for, see below |
| 25, MIDDLE | data that begins within a stream, with a block put in front of it | `begun-back`, from `comes-back` in `middle` |
| 26, CUT | 2 to 1,024 pieces, each packed by itself | `cut-back` |
| 27, VIDEO | a film of two frames or more, with what lies between them; or data in pieces, any of which may be such a film | `filmed-back`, from `side-found` in `sides`, and `frames-back` and `film-back` in `films`; `only-cut-back` for data in pieces. That the frames and what lies around them give the data is what it asks for, see below. `plain-film-back` has films for which it follows. Colors that come from a smaller film: `hidden-film-back`, from `colors-back`, `tables-back` and `exact-back` in `recolored` |
| 28, SORTED | data whose blocks of bzip2 were opened | `blocked-back`, for the notes of the port's own packer, by the contract of `packed` in `bzip` |
| 29, POINTS | data without the pictures of black and white points that were in it, and the rows of these pictures | `pointed-back`, from `picture-ways` in `points`, and `notes-back` and `comes-back` in `pages` |
| 30, COLORS | pictures of few colors, a byte for each pixel | `colored-back` for any stream that `decode` of `colors` gives the pixels from, and `picture-of-colors-back`: each picture has one, from `picture-back` in `colors` |
| 31, VECTORS | data in which the last number of vectors of length 1 was replaced by how far it is from what the others say | `vectored-back`, from `there-and-back` and `runs-back` in `vectors`; `vectors-come-back`: for any choice of vectors there is such a block |
| 32, CORNERS | data without the triangles of surfaces that were in it, and what says which corners these have | `cornered-back`, from `there-and-back` and `meshes-back` in `corners`; `triangles-come-back`: for any choice of triangles there is such a block |
| 33, COUNTERS | text whose numbers were stored as how far they are from what a rule for their place foretells | `counted-back`, from `comes-back` and `way-back` in `counters`; `counters-come-back`: for any rules that make a text no longer there is such a block |
| 34, CALIBRATED | floats that were counts, times a step for each column, and with a background | `scaled-back`, from `floats-back` in `calibrated`; `scaled-comes-back`: for any steps, background and counts there is such a block |

What is proved:

- **Nothing in a block leads to an overflow, to reading outside of the data or to going on for ever.** The code is total, and `unpack` asks nothing of the bytes. At most
  64 paths may hold each other, and none may give more than 1 GiB. C had neither limit before this port: a made-up file of 3.4 KB, whose paths held each other 780 deep,
  filled its stack, and one of 11 MB went on to fill all of the memory.
- **What the paths hold for each other stays within a limit:** what the block says that it takes, less 40 MiB for the program and twice the block's length for the data and its packed form, but at most
  1,344 MiB and 8 bytes for each of its first 32 Mi bytes. Every path needs 6 bytes for each byte that it gives, beside what the paths around it hold. Tables of columns, tokens, and the notes of archives
  count too. The code counts as C's `hold` and `works` do, and refuses what goes beyond, before it takes the memory. Like C, it doesn't count the text with marks and the table of TEXT, which take at most 3 times the text and 512 bytes.
  The limit never changes what comes out, it only refuses (`gives-more`, and `table-more` in `tables`): what a block gives with some memory, it also gives with more. That the memory really taken stays below the limit isn't proved, as neither side counts what a path works with.
- **A path gives as many bytes as it is asked for** (`body-exact`, with `table-length` in `tables`, and `pixels-length` in `grid`), and what `unpack` gives has the length and the checksum that the block names (`came-right`).
- **What is written comes back,** by the theorems in the table. Each is about a writer in the spec, and not about a packer. Which of this program's packers are proved to write such data is said [above](#packing-with-it): those of paths 0, 4, 12 and 14.
  What the others write rests on the trial. For UNIT it doesn't matter which whole numbers the packer tries: where one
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
  For COUNTERS it may choose any rules for any places, what tells a place, and any two marks that are not in the text and no digits. Then any text comes back that doesn't get longer.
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
  WORDS and VIDEO below 3, WRAP, COSINES, SORTED, POINTS, DECIMALS, SPELLED, VECTORS, CORNERS, COUNTERS and CALIBRATED below 2, and MIDDLE at 0. SPELLED may hold itself, three deep. (In 33a82ec DECIMALS and SPELLED may only stand at 0.)
  For NUM, GRID, TEXT, UNIT, RANKS, TURN, REL, DIFF, CHAIN, JUMPS, LINKS, WORDS, WRAP, DECIMALS, SPELLED, MIDDLE and CUT the theorem asks that what the inner path holds comes back.
  `file-many-back` in `whole` puts this together with the table of the blocks: for every packer whose blocks come back within the memory that they claim, so does the whole file. `stores` and `cuts` are two such packers.

- **The floats of NUM and GRID round as the spec's do, for any input.** `samples`, `derived`, `pixels` and `planes` compute in the same order as C, also with what is no
  number, and the contracts say float by float what comes out.

The port takes nothing that C refuses, as far as the comparisons below can tell. What stands around the rows of NUM and GRID is stored, sorted or foretold by its last bytes. A table
can't name more exceptions than it has numbers, no block may be packed to more than 1 MiB over its length, and sound may stand within sound 16 times. In one point the port refuses more. If damaged
bytes are such that no sort gives them, C restores something and finds the wrong checksum, and `circle` says at once that they aren't sorted data. If the notes of a film are such that two samples share a byte,
or that a byte of a frame belongs to none, both refuse them. (33a82ec doesn't, and gives what the memory had there.)

For OPEN and PIECES it is proved that the code does what the spec says for any data, that what comes out has the length that was asked for (`restore-length`, `opened-exact`),
and that more memory gives the same (`restore-more`, `opened-more`).

For OPEN it is also proved that the data comes back (`opened-back`). The data is given as stretches: some bytes and a stream behind them, and a tail. A stream of deflate has a text of up to 4 GiB, may be sent in any blocks
with any codes that a header can say, may have anything in the bits that its last byte has left, and is named with any of the 13 packers. It has 48 bytes or more. A stream of LZW is one that `packed` in the spec of `lzw` makes
from its symbols, by a fixed rule or by a habit and notes; it has 16 bytes or more, and the byte in front of it says how wide the symbols are, as in GIF. That such notes exist for every stream of LZW isn't proved, so there the theorem says that what passed the comparison comes back:
C's packer makes each one again and compares. Where there are notes, the theorem asks that they fit what a note may say (`ByFits`), and that there is room for them (`Paid`). For path 23 it asks for a little more than is needed: room for those of any stream while the rows and holes are noted. That a habit and the notes mean what C takes them for is only tested, on 12,096 streams and lists of notes. For all such data there are notes from which it comes back, if the three parts do and the notes are shorter than 2^64 bytes. Like the others, the theorem is about a
writer in the spec, and not about C's packer: that C finds the blocks of a stream rightly, and writes these notes, is only tested. For deflate C doesn't make the stream again to compare.
`they-fit` in `Examples.antt` shows two such streams, so the conditions can be met. 21 planted faults were refused, 14 in `opened` and 7 in `inside`, as were 13 for `tokened-back` (one of them only in a second form), and 5 for `any-stream`.

For PIECES the same is proved (`pieced-back`), for data with any number of such stretches, where also:

- a stream of deflate may lie in 2 to 67,108,863 pieces of any lengths, with equally many bytes, 4 to 32, between any two of them, as in PNG;
- its text may be the next rows of one of up to 64 pictures, 8 rows or more, each behind the number of one of the five filters of PNG. Then the bytes that the filters took apart are stored as a picture, and what is left
  behind the last whole row stays among the texts. One picture may come from many streams;
- between the streams, numbers may be left out that follow from them: the checksum and the two lengths of any of the streams, also of one that comes later. Up to 6 rules say behind which mark of four bytes such
  numbers stand, how far, and which. The packer may leave out any of them that are right, if four bytes or more lie between a hole and the next mark's end.

There the theorem names the memory: each part gets what the ones before it have left, and beside all of them there has to be room for the notes, with 16 bytes for each piece, and where numbers are left out 24 more
for each of them, for each stream and for each run of bytes between two pieces. Two conditions come on top of these. No picture may be without a byte, and since the numbers come last, the byte in front of a stream of LZW may
not be one that was left out.
That byte says how wide the symbols are, and it is needed before the numbers are put back. C's packer in 33a82ec doesn't see to that: of 200 made-up archives, the 88 in which the last byte of a checksum or a length
is also the width for a stream behind it are packed and can't be restored. No real file is known that has one. A GIF brings the byte for its width itself, so one that stands straight behind a checksum comes back. The C code
of 29 December 2026 keeps such numbers. This program restores what it packed and compares, so it takes another path there. `drawn-fits` and `hole-fits` in `Examples.antt` show that the conditions can be met: rows of a picture in a stream of two pieces, whose checksum follows from it.
71 of 71 planted faults were refused, 38 in `opened` (one of them only in a second form), 15 in `holes` and 18 in `inside`. This theorem too is about a writer in the spec: that C finds pieces, rows and rules rightly, and writes such notes, is only tested.

For TOKENS it is proved that the decoder does what its spec says for any stream, step by step: no overflow, nothing read or written outside of its tables, and an end; that n bytes come out or nothing
(`exact` in `tokens`); and that more memory gives the same (`gives-more`). The words, their hashes, the tokens and the fields count against the memory before any of them gets more room. The spec has the same steps as `token.h`, floats included.
That a text comes back is proved for every writer that answers the decoder's questions so that they lead to the text, whichever tokens it copies and from where, in every amount of memory that is at least what the writer
counted with (`tokened-back`). The port's packer is one: its contract says that it compares, and that what it writes are such answers (`packed-returns`, `packed-returns-clause-answers`).
**Every text has such answers** (`any-text-back`, from `text-found` in `tokens`), whatever stands in it: the proof spells each byte as a token of its own, however sure the predictor is of something else, and shows that each of these answers has a chance, however the floats are rounded.
It asks for bytes, at most 1 GiB of them, and for 73,728 bytes of memory and 76 more for each byte of the text. That is more than a text takes, since the proof counts each byte as a new word. The stream may have 256 bytes for each byte of the text, so nothing is said of the size, and it isn't proved that a packer finds an answer for each text: the port's may also say that it has none. C's packer writes the same bytes and
names the same memory in all comparisons, but that is only tested. The decoder divides a range by shares that come from floats. Where these don't add up to what the coder needs, it takes even shares, and no comparison has met such a case.

For COSINES the same is proved: the decoder does what its spec says for any notes and streams, so that it reads and writes nothing outside of its tables and always ends; the data has the length that was
asked for (`restore-length`, `cosined-exact`); and more memory gives the same (`restore-more`, `cosined-more`). The tables of codes and
the way in which a JPEG program writes numbers (`write` and `write_pass` in `scans`) are definitions, which only the comparison with C checks.

For COSINES it is also proved that the data comes back (`cosined-back`). The data is given as stretches: some bytes and a picture behind them, and a tail. A picture was written at once; or in up to 24 passes, with the bytes that stand before each pass
but the first; or it is one that stood before, however far back. It is given by its numbers. The first of each 64 may be any number of 16 bits, and the others are below 4,096, which is more than JPEG has.
**Any such numbers come back from their coding** (`band-back`, `numbers-back`): with 1 to 4 colors, in 1 to 16 bands, in each of the four ways, and whatever the tables of steps say. The proof answers the predictor's questions so that they lead to
the numbers. For that each answer has to be possible at each question, and it is, however the predictor's weights are rounded. So nothing here depends on floats. The theorem asks for:

- **that writing the numbers gives the picture's bytes**: `write` or `write_pass`, with the tables of codes that stand in the data before the picture, where the notes say. No theorem says which JPEG files are written so, and some aren't: these stay as they are. C's packer writes each picture again from its numbers and compares
  before it takes it, so what passed the comparison is what the theorem asks for, if `write` does what C does, which is only tested. If a fault were in the writing, it would cost size and no data, unless packer and restorer differ in it;
- that the notes can say it: one of the ten kinds of groups, 2 to 4,096 groups side by side, and only whole rows of them if there are several passes; at most 6,291,456 squares of 64 numbers; and steps, none of them 0, where the notes name some;
- at least one picture, and at most one for every 64 bytes of the data; the memory that the path counts for a picture's numbers; that the path stands where it may; and that something is left and comes back from a stream that isn't empty and doesn't begin with this path.

Like the others, the theorem is about a writer in the spec, and not about C's packer. This one says of each square that it is like none before, which is always allowed. C's packer says of many that they are, so it writes other streams, which are shorter. That the numbers come back from those is only
tested, and C's packer doesn't look: it compares the picture that it wrote from the numbers, and doesn't read its streams again. `fast c --check` and `fast_check` do so with the whole archive. The port's packer reads them again, too, and its contract says so (`packed-returns` in `bands`).
`three-come-back` in `Example.antt` of `cosines` shows that the conditions can be met, with a gray picture of two squares that is written at once, stands there again, and is written once more in two passes.
Of 52 faults planted in these specs, 49 were refused by these proofs, 39 of them only in a second or later form, in which the proofs name the changed line, too. The theorem holds with the other three as well: other counters for a sign, squares that count as drawn from
41 instead of 40 on, and no 0 behind a byte of 255 in `write`. The proof that the code meets its spec refused them. The third shows the limit of the theorem: whether `write` writes as JPEG programs do is only compared.

For VIDEO the same is proved: for any notes and streams the decoder does what its spec says, so it reads and writes nothing outside of its planes and tables, and always ends; the film has the length that was
asked for (`filmed-exact`); and more memory gives the same (`filmed-more`). The memory of the frames, by the sizes of their planes, and what lies between them count before any of it is taken. A block may only be
longer than 64 MiB, up to 512 MiB, if it is a film, and then the paths within it get less. The spec has the same steps as the code. The port decodes a sample at a time
where C takes 32 at once, so it takes many more cycles: 15 times as many for frames of 352 x 288, and 30 times for 1280 x 720 and more.

For VIDEO it is also proved that a film comes back (`filmed-back`). A film is given by its notes, its frames and all that lies around them. A frame is given by its samples, or by its bytes if another path packed it.
**Any samples come back from their coding** (`frames-back`): with 1 to 4 planes, 8 to 14 bits, moved or copied from the frame before or neither, one plane at a time or two, and 32, 8 or 1 states of the coder. The proof has the writer in it: from the last sample to the
first it finds the state and the words from which the decoder gets just this sample, whatever the predictor says of it. So nothing here depends on how good the predictor is. That a frame can be said at all is proved, too (`side-found`). There the theorem uses vectors of 0, which is always allowed and says nothing of the size.
The theorem asks for:

- **that the film gives the data**, by the decoder's own steps: tables for the values of samples, their lowest bits and those that no table has, frames that stand again, the sound and what else lies between the frames, and how samples lie in their bytes. C's packer takes the samples out of the data and doesn't put them back to compare. `fast c --check` and `fast_check` do so with the whole archive;
- that the notes are such as the decoder takes: frames of 16 x 16 to 65,536 x 65,536 that lie one behind the other in the data, tables that give as many values as they say, and a place in the frame for each sample;
- the memory that the path counts; that the path stands where it may; at most 1 GiB; and that each frame that another path packed, and each part of what lies around the frames, comes back by itself.

For films without tables, lowest bits and frames that stand again the first point is a theorem (`plain-film-back`): if each sample has one byte, or two in either order, **any bytes come back**, whether they are a film or not and whether what is said to be sound is sound. So a wrong guess of width, height or sound costs size and no data. In exchange it asks that no sample has more bits than the notes say, which
always holds for one byte and 8 bits. C's packer looks at every sample for that. Each byte of a frame has to be a sample's or one of up to 15 at the end of a row, or nothing would put it back. The theorem doesn't ask for it, since the decoder refuses all other notes, and that its test does so is proved (`every-counted`): it puts the planes in order, marks which bytes of a row are
taken, refuses a byte that is taken twice, and counts. If its count comes out, no byte is left over, wherever the notes say that the planes lie.
What else the theorem asks for, C's packer keeps, too: the sizes, the order of the frames and the places it tests before it packs a film, and the memory for the frames and for each part of what lies around them it counts in the same way. Of the sound it asks that each piece lies within one gap between frames, and that the notes name the pieces in order, as far as they don't follow from the last gap of the same length. From these notes the reader finds pieces that lie within their gaps, too (`within-gap`), and as many bytes of sound and of all else as the packer gathered (`gathered`). C's packer goes through the gaps in order and says for each what the reader wouldn't guess.
For samples of 10 to 14 bits without gaps, or three in 4 bytes, tables, lowest bits and frames that stand again, nothing is proved but what `filmed-back` says.
`two-pictures-back`, `gray-pictures-back`, `plane-pictures-back` and `sounding-pictures-back` in `Plain.antt` of `inside` show that all conditions can be met: by two pictures of 16 x 16 pixels with three colors whose rows end with 2 more bytes, by two gray ones with 10 bits in two bytes, and by two of 32 x 32 whose planes lie one behind the other, two of them with half as many rows and columns (4:2:0). The last has two more such pictures with 72 bytes in front of each, 64 of them sound, and the notes name only the first of the two pieces.

**Films whose colors come from a smaller film come back, too** (`hidden-back` in `Hidden.antt` of `inside`, and `hidden-film-back` where the smaller film is one that `filmed-back` takes). The theorem asks that the smaller film has as many bytes as the notes lead to and comes back by itself, that the part with the tables does, that there is memory for them and for one frame, and that the notes are such as the decoder takes. And it asks that **the notes on bytes that come out otherwise are right**: with them the colors have to give the data. The proof doesn't make such notes for given data, as a packer does, but asks for them.
`colored-pictures-back` shows that the conditions can be met, by two pictures of 32 x 32 pixels in red, green and blue, from any bytes for the smaller film. With no notes on other bytes `colors-back-from` says that whatever colors these bytes give come back.
How the colors are computed is in the spec as in the code, and the proof says that these two are the same. That both are what C computes is only compared. So is all that C's packer does here: that it finds the planes and the tables, compares every byte with the data and notes what is otherwise.

Like the others, the theorem is about a writer in the spec, and not about C's packer: that C's packer finds the frames rightly and writes such notes and frames is only tested. The film may also be only data that is cut into parts, as C does with what lies around the frames (`only-cut-back`).
Of 80 faults planted in these specs, 66 were refused by these proofs, 60 of them only in a second or later form, in which the proofs name the changed line, too. The theorem holds with the other 14 as well: they change the predictor, or what the decoder makes of tables, odd samples, lowest bits, sound and parts, and then both sides of the theorem change.
The proof that the code meets its spec refused all of these. They show the limit of the theorem: whether a table or the sound is read as C writes it is only compared.
Of 47 more faults, 43 in the decoder's test that the planes cover a frame and 4 in what is asked for the memory, 41 were refused by these proofs, 19 of them only in a second or later form. The theorem holds with the other 6: they drop a test that it doesn't need, or a pass over planes that are in order by then. The proof that the code meets its spec refused those.
That a proof is refused doesn't show that data would be lost, so the 43 were also tried in a copy of the test in Python, with 1.8 million small made-up frames. With 21 of them frames passed that have a byte that belongs to nobody. With 16 none was found, but right films were refused, and with the 6 neither. The right test took 503,240 of the frames, and none of these had such a byte.
For the memory it isn't shown that less wouldn't do.

For SORTED it is proved that what the port's packer writes comes back (`packed-returns` in `bzip`, `blocked-back`): from the notes and the three parts the restorer makes the data again, in every amount of memory that is
at least what the packer had. The packer makes sure of it: it restores what it wrote and compares, and the contract is about what it gives then. For any other notes the decoder does what its spec says, and always ends. The spec defines
the sorted block as all turns of the block in order, and the proof covers the check that follows the fast sort. If that check failed, the block would be sorted in a slow way that is proved right. No comparison has needed
that: a copy of the program that gives up instead still agreed with C on all pieces. That what `write` in the spec gives is what the program `bzip2` writes is only compared. In one point the port refuses more than C: where a run of blocks begins within a byte, the notes keep that byte with the bits of the run
cleared, and the port refuses others.

For POINTS the code meets its specification and the length is right: for any notes and streams the decoder does what its spec says (`restore` in `pages`, for its rows `picture` in `points`, and for the codes of fax machines `pack` in `fax`), so it reads and writes nothing outside of
its tables, and always ends; and the data has the length that was asked for. The codes of fax machines and the neighborhoods of a point are definitions, which only the comparison with C checks.

For POINTS it is also proved that the data comes back (`pointed-back`). The data is given as stretches: some bytes and a picture behind them, and a tail. A picture has up to 65,535 points in a row, and its rows have up to 64 MiB together.
In the data it stands as its rows, as its rows with white for black, or as `pack` in the spec of `fax` makes it from them, in one of 8 ways; or it is one that stood before, however far back. Any bytes are a picture of the first two kinds if they are
as many as such rows have (`any-rows`, `any-dark`), so a width that was guessed wrongly costs size and no data. For the third kind the theorem says that what passed the comparison comes back: C's packer writes the rows again and compares.
The theorem holds for any notes that name the pictures and their places, whether they give a place by its distance or by the bytes in front of it, and a size as a number or by where the text before the picture has it. Such notes always exist (`notes-are-there`).
It asks for what C's packer keeps too: at least one picture, and at most one for every 8 bytes of the data and one more; for the rows of all pictures at most 1,024 times as many bytes as the data has and 64 MiB more; that the path stands where it may; and that what is left comes back from
a stream that isn't empty and doesn't begin with this path. Like the others, the theorem is about a writer in the spec, and not about C's packer: that C's packer finds the pictures rightly and writes such notes is only tested.
`twice-comes-back` in `Example.antt` of `pages` shows with a fax picture that is there twice that the conditions can be met.
Of 29 faults planted in these specs, 27 were refused by these proofs, one of them only in a second form. The other two change which row counts as the one above. With them data comes back too, and the proof that the code meets its spec refused them.

For COLORS it is proved that the decoder does what its spec says for any stream (`decode` in `colors`), so it reads and writes nothing outside of its tables and always ends; that a picture has as many pixels as were asked for (`all-exact`); and that the data comes back (`colored-back`), for any stream from which `decode` gives the pixels.
Each picture has such a stream if no color has more bits than the block says (`picture-of-colors-back`), and `write` in `colors` finds one: for these pictures it never gives up, and what it writes gives the picture back. The theorem on streams answers no to each question and names every color, so it says nothing of the size. That C's `ak_code` writes the same bytes as `write` is only compared.
Of 49 planted faults 48 were refused, 15 of them only in a second or third form. The other one changes what a counter says at first, in the code and in the spec. A predictor may foretell as it likes, so only the comparison with C can tell that one.

For VECTORS it is proved that the data comes back, for any lists of vectors that lie within it (`vectored-back`). Nothing is asked of the numbers: they may be anything, also what is no number, so a wrong guess costs size and no data. The lists have to be such as the format allows: 1 to 16,384 of them, in the order in which they begin, together no more vectors than a quarter of the data's bytes, and each vector clear of the next one in its list. Two lists may lie across each other.
What it takes for that is only that both sides compute the same number from the same bytes, and that each last number can be told from how far it is away (`number-back`). The spec writes that number as sums and products of 8-byte floats, a root and a rounding, in the steps of C, and the proof says that the code computes just that. That C's floats give the same is only shown by the comparison. No proof needs to know anything of what the floats are.

For CORNERS it is proved that the data comes back, for any lists of triangles that lie within it (`cornered-back`): 1 to 4,096 lists, one behind the other, with numbers of 2 or 4 bytes that are all below the size that the list names, which is at most three times the number of its triangles. The triangles may be anything. What the proof is about is counting: a number that isn't guessed is said by how far it is away without the guesses that lie between, and `there-and-back` says that this finds the number again, also where the numbers go round at 65,536.
It asks for the memory that the format counts for the lists, the edges and the parts, and that the largest table of edges takes no more than 1 GiB and 32 bytes. Both theorems hold for whatever packs the parts that are left, if these come back, and for each choice there is such an archive if the memory does (`vectors-come-back`, `triangles-come-back`, there for data of up to 512 MiB).
Like the others, they are about writers in the spec, and not about C's packer: that C's packer writes such lists, codes and numbers is only tested, and how it finds them isn't ported.

For COUNTERS it is proved that any text comes back (`counted-back`), whatever its rules say: they may be wrong, contradict each other or be for places that the text doesn't have, which costs size and no data. The theorem asks for 1 to 64 rules of the kinds that the format has, for a stored text that is no longer than the text, and for two marks that differ, are no digits and don't occur in the text. C's packer picks such marks, and it is tested and not proved that it does.
What the proof is about is that the reader finds the numbers where the writer found them, though it sees another text: behind a number there may be the digits of a difference. What both have to see alike is only the bytes up to the first that can't be part of a word or a number (`Alike`), and after each number that much is the same (`writes-follows`).
`Example.antt` has a text of three lines, a rule and what is stored, worked out by the proof checker, so the conditions can be met. The reader also takes what no packer writes: a sign in front of a difference of 0, zeros in front of one, a rule that foretells nothing, and two rules for one place, of which the last counts. C does the same, and none of it does any harm. That the port's numbers are C's is only shown by the comparison. This one is about the packer's own step, too: `forth` does what C's `nf_encode` does with given rules, and the comparison checks that both give the same bytes.

What isn't: that C's packers write what the spec's writers do. That is only tested (`packed.py`, below). Nor does a proof notice a wrong number that code and spec
share: a limit in `units` was 10 times what C has, and all of the proofs passed. The comparison with C showed it on its first block.

`python3 engine/inside_trial/compare.py 1 60 5000` makes up blocks that hold each other in these ways, whole and damaged, and compares with C what comes out, or why it
is refused. Where only the checksum is wrong, both get the right one and unpack the block again, so what comes out of damaged data is compared too.
`python3 engine/inside_trial/packed.py 100 FILE...` lets C pack made-up texts and pieces of files, and restores them with `inside`. With 0 for the number of pieces it takes each file whole: all 34 datasets and the 101 new files came back so.
With `ARCHIVES=95` in front, 95 of 100 blocks that `compare.py` makes up hold packed streams, with `SPELLED=30` about half of them
hold runs of symbols or text of 16 bits, and `BEGUN=14` and `CHAINED=40` take paths 25 and 10 more often. `WAVED=50` makes half of them data with pictures of cosines, `FILMED=50` films, which may hold others, and `ASKED=12` has path 30 more often. `KIND=14` and `KIND=15` in front of `packed.py` make all made-up texts such that
paths 22 and 10 serve them. For path 17 there are `TOKENS=20` and `KIND=16`, and
`python3 engine/tokens_trial/compare.py 1 60 100` compares its streams alone, of made-up texts or of pieces of files, in both directions. `python3 engine/cosines_trial/compare.py 1 40 60 FILE...` does it for path 24, with made-up pictures, some in several passes or with four colors, and those that
C's packer finds in the files: of 1,200 made-up ones both refused 595, most of them damaged, and restored the others to the same bytes. `python3 engine/bzip_trial/compare.py 1001 1060 25 FILE...` does it for path 28, with blocks of made-up and real files that were moved by some bits, cut, given other tables or damaged: both restored the same 736 of 1,500 pieces, and refused 404; the others hold no blocks.
`python3 engine/colors_trial/compare.py 1 40 100` does it for path 30: 4,000 made-up pictures of 104,314,170 pixels in all were packed to the same bytes and came back, and of 4,000 damaged streams both refused the same 685 and made the same of the others.
With `COUNTED=60`, more blocks hold path 33: of 4,200 both refused the same 2,404, and made the same of the other 1,796. Of 4,000 with all paths alike both refused the same 2,186. With sanitizers in C it was 1,000 more, 547 of them refused by both. None differed.
With `ASKED=12`, `inside_trial` compares whole blocks that hold such pictures, also inside other paths: of 4,100 blocks both refused the same 2,123, and made the same of the others.
With `SHAPED=100`, most of them hold vectors or triangles somewhere: of 8,000 such blocks both refused the same 5,581, and made the same of the other 2,419, of which 1,000 had path 31 outermost and 683 path 32. With sanitizers in C it was 1,800 more, 1,096 of them refused by both. Of 2,000 blocks with all paths alike both refused the same 1,108, and with the new form of path 11 it was 452 of 800. None differed.
`python3 engine/pages_trial/compare.py 1 20 100 FILE...` does it for path 29, with made-up pictures and those that C's packer finds in the files, every second one damaged: of 7,400 pictures both refused 2,829, and restored the others to the same bytes.
`python3 engine/films_trial/compare.py 1 10 100` does it for path 27, with small made-up films of 1 to 4 planes and 8 to 14 bits, in all layouts that a sample may have, with and without tables, every second one damaged: of 26,206 such films both refused 10,573, and restored the others to the same bytes. The C code there chooses periods and changes that no search would. In 20,004 of the films, those that look around in other planes were made more frequent: C read 190,116 planes, 142,490 of them with a period, of which 7,327 look into one plane and 5,143 into two. With hidden colors among them it was 36,202 more: both refused 14,835 and restored the others to the same bytes. Of 30,201 of these, 5,806 that came back have hidden colors. Of 1,206 that were counted, 37 come from four planes with half as many columns. With sanitizers in C it was 1,201 more, without an error. `python3 engine/deflate_trial/compare.py 1 20 300` compares single streams, with
all levels, strategies and memory levels that zlib has and its full window of 32 KiB, and LZW, rows and checksums.
`python3 engine/either_trial/compare.py 1 30 40` (with the version of 30 December 2026 both agreed on 21,200 pieces, and refused 4,107 of them, all damaged) and `python3 engine/repeats_trial/compare.py 1 100 40` do the same for paths 4 and 1 alone, with data that C's own packers packed, and
`python3 engine/lapped_trial/compare.py 1 100 40` for the blocks of sound. `python3 engine/moves_trial/compare.py 1 100 40` does it for paths 8, 19 and 20, also with chains that lie across each other
and with a wrong number in what says how the data was changed. `python3 engine/texts_trial/compare.py 1 100 40` does it for paths 9, 11, 13, 21 and 33, for 13 and 33 in both directions (`WAY=4` in front makes all of them texts with path 33, 84,799 pieces with seeds 101 to 130 and 200 in place of 40, of which both refused the same 68,156, all damaged, and `WAY=5` what the packer makes of a text, 28,708 pieces, 11,931 of them refused by both; with sanitizers in C it was 16,945 and 5,684 more, and none differed; with seeds 1 to 60 and the new form of path 11 both agreed on 15,924 pieces, and refused 6,891 of them, all damaged), and
`python3 engine/columns_trial/compare.py 1 60 300` for path 6. Path 5 is compared as part of whole blocks; with `LINES=100` in front all of them are such text. With `BIG=1` the pieces of path 4 are large enough for several parts, which are told of each other. `pieces/` has what these trials share.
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
| From the fast engine: zip-style streams (deflate, LZW) | the code does what its spec says, `opened`; the round trip is proved, for streams of deflate in any blocks and for those of LZW that the packer in `lzw` makes | |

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

## What is only tested

There is a theorem on the round trip for each of the 35 paths, but each is about a writer in the spec that is given the packer's choices, and some ask for more than others (see [What a block holds](#what-a-block-holds)). What no proof says, and only the trials and real files show:

- **That the port computes what C does**, wherever a spec says the numbers in its own way or takes a table from the code: the floats, the colors of path 27 from hidden planes, its samples from places and around, the last numbers of path 31, the places and rules of path 33, the background of path 34, and the numbers of the format itself.
- **That C's packers write what the writers in the specs do, and that what they note is right for the data:** the corrections of colors in path 27, the notes on streams and archives, the triangles and vectors, the marks of paths 9, 13 and 33. With `--check`, C's program compares what it packed by its own restorer. `fast_check` does so by the proved one.
- **Films with lowest bits, tables, samples of 10 to 14 bits without gaps or three in 4 bytes, or frames that stand again:** there the theorem asks that the frames and what lies around them give the data.
- **That a packer finds answers for every text in path 17.** That there are such answers is proved.
- **The memory that is really taken, the speed,** and what `fast` and `fast_check` do with files.

## Next

- Frames that stand again in `plain-film-back`, and then the lowest bits (`Plain.antt` and `Sounding.antt` of `inside` and `films` are where to go on).
- Path 27 in vectors: the specs of `strips` are stated for each line, so that a version with 32 lanes can be proved against them.
- A faster `fast_check` for what isn't path 4 with parts, films above all.
- The rest of the packing half of the fast engine: paths 27 and 29 to 34, LZW by notes, in path 4 the lists for pixels and what takes a search, and in path 24 the two ways for drawings.
- Proofs for `unpack`, one predictor at a time: that it can't panic, then its round trip. Each needs only its twin and the proof that its code computes it.
