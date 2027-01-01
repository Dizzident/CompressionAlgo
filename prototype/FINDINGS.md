# Findings

The goal is one generic engine within 0.5% of the best specialized compressor on every real-world
dataset (see the [README](../README.md#goal)). It is met on all 25. The full tables are in
[results/RESULTS.md](results/RESULTS.md) and [results/SPECIALISTS.md](results/SPECIALISTS.md). This
page says what we learned from them. Every size here is a complete compressed blob that was decoded
back to the input and compared byte for byte.

## Where we stand

All datasets are 1 MiB except three Canterbury files (38 KB to 1 MB) and the temperature series
(841 KB). On the 25 real-world datasets:

| Real-world datasets (25) | Bytes | vs zip |
|---|---:|---:|
| zip | 11,621,973 | |
| bz2 | 9,530,876 | -18.0% |
| xz (level 9, extreme) | 9,532,108 | -18.0% |
| The best of xz, zstd, brotli, PPMd, FLAC and JPEG XL, picked for each dataset | 7,850,819 | -32.4% |
| ours, with zip's own Deflate as the only coder | 8,629,144 | -25.8% |
| ours, with our own coders too | 7,111,328 | **-38.8%** |

Against the best tool for each dataset, we are more than 0.5% smaller on 24. The last is a zip
file, where every tool stores the data; we spend 1 byte on saying so, and brotli 5. In total we are
9.4% smaller than the best tool picked for each dataset, and we are smaller than xz on all 25. The
nine synthetic datasets aren't in these totals, because some of them shrink a thousandfold and would
swamp everything else.

JPEG XL is measured on all four images. On the MRI it gets the pixels from where they start, and xz
codes the header before them, so that the header doesn't count against it.

The gain has two separate sources:

1. **Finding structure.** This means choosing how to read the data: as bytes, as 16-bit samples, as
   14 channels of 32-bit values, as rows of pixels, or as columns of records. Then a predictor predicts
   each value and we code only the error. With zip's own coder this alone beats zip by a quarter.
2. **Better coders.** These are a context-mixing coder for bytes, in the style of lpaq and paq8, and
   a coder for 2-D grids with its own predictors. They win on text and images, where the structure
   is in the context rather than in a formula.

## How we closed the gap to the specialists

At the first count, 17 of the 25 were within 0.5% of the best tool. We lost to JPEG XL on the three
images (+11% to +16%), to xz on the fax, the CSV and the small executable (+9% to +17%), to PPMd on
XML (+2.9%) and to brotli on mozilla (+1.3%). General predictors closed all of it.

**A coder for grids (`grid`).** It predicts each sample from its neighbors in the row and the row
above, then codes the error with contexts made of those neighbors. Against JPEG XL, kodim23 went
from +15.9% to -14.5%, kodim01 from +11.1% to -18.7% and the MRI from +12.7% to -6.1%. These steps
counted, in order:

| Step | kodim23 vs JPEG XL |
|---|---:|
| Blended predictors weighted by their recent errors, as in JPEG XL, with bias correction as in CALIC | +12.7% |
| Activity measured on the range the samples really use, and a reversible color transform (G, R-G, B-G) | +5.6% |
| Least squares on 14 neighbors, with weights fitted by the encoder for each block and sent | +5.4% |
| Contexts of brightness and of the neighbors' signed errors, and a refinement stage (APM) | +2.6% |
| A second mixer, two more contexts, 24 neighbors instead of 14, and a choice of block size | +1.4% |
| Least squares refit at every pixel, with a decaying covariance (as in paq8px) | +1.1% |
| Each predictor's disagreement with the final prediction, as a context for every coded bit | -3.7% |
| Contexts of exact values: the prediction, the neighbors, and the earlier channels of the same pixel | **-14.5%** |

The last two steps mattered most. Blending predictors averages away what each knows, and the
disagreement context lets the coder learn which one to trust where. The exact values let it learn
the exact relations between channels. These Kodak photos were made from Photo CD, which stores color
at a lower resolution than brightness, so the channels of a pixel are tied by arithmetic; where red
saturates at 255, red minus green is exactly 255 minus green. Contexts of coarse levels can't see
that, and exact ones can. We checked that this is not a leak: each blob was decoded in a fresh
process that had only the blob, and the output matched the input's SHA-256.

To check that this was not tuned to two photos, [`heldout.py`](heldout.py) measures three Kodak
images that the benchmark does not contain. They moved the same way. Against JPEG XL, kodim02, 03 and
05 were +1.2%, +3.9% and 0.0% before the last two steps, and are now -27.2%, -19.8% and -12.5%.

**A predictor for records (`records`).** It looks for a byte that ends records and another that splits
them into fields, chosen as the pair for which most records have the same number of fields. It then
codes each column as its own stream. Nothing tells it that the data is CSV. On the weather CSV it
chose lines split at the decimal points, and went from +8.6% to -41.3% against xz. It also wins on
XML, split at `<` and `>`, and on mozilla.

**Leading bytes.** The MRI starts with a 9 KB header that the grid had read as pixels, which cost
about 14 KB and spoiled the least-squares fit of the first rows. `analyze` now looks for where the
data starts to fit each likely shape. It weighs the size of each row's first difference against
about 3 bits a byte for a header, then moves past outlier rows close to that point. The bytes
before it go to their own stream, which the context-mixing coder codes in 2.4 KB. This took the MRI
from 174,648 to 162,107 bytes, and the split is found from the content alone.

**A stronger context-mixing coder.** It was an lpaq-like coder with orders 0 to 6, a match predictor and
one mixer. The new one has:

- contexts of orders 2 to 6, 8, 12 and 20; words; bytes skipped (sparse contexts); the position in a
  4-byte word; and the byte above, for a row length that it finds from repeated distances between
  equal bytes (as in paq8's record predictor);
- one shared table of counters, with 16 counters for each nibble of a context so that four bits
  share a cache line, sized to the input up to 2^26 counters, and a check value in each bucket;
- three mixers, chosen by the partial byte and match length, by the previous byte, and by how many
  of the order contexts were seen before; then two refinement stages (APMs);
- a mixer learning rate that starts high and settles as data comes in.

On 12 of the datasets, coded as raw bytes, this took the total from 3,293,533 to 2,967,730 bytes
(-9.9%). The new contexts gave -5.6%, the larger table -1.8%, the check values -2.0% (collisions
between contexts were costing that much), the third mixer -0.3% and the decaying rate -0.4%. The
fax image gained most (-37%), from the byte above found by the record context. As a check on
overfitting, `heldout.py` also codes the eight Canterbury files that the benchmark does not contain.
All come out smaller than the best specialist, by 0.7% to 12.2%.

## Which idea wins on which data

| Data | Best predictor | vs zip | What it found |
|---|---|---:|---|
| English, dictionary, PDF, code, databases | statistical (context mixing) | -23% to -52% | text and bytes predicted from their contexts |
| XML | records, then context mixing | -39% | columns between `<` and `>` |
| Weather CSV | records, then context mixing | -63% | the records and their fields, with no hint given |
| Executables | statistical; records for mozilla | -5% to -32% | contexts aligned to 4-byte words |
| Excel sheet | statistical | -93% | the coder's record context finds the rows itself |
| 14-channel weather sensors | delta on 14 int32 channels | -59% | the record layout, with no hint given |
| Temperature series | linear prediction, order 8 | -49% | a recurrence refit every 4,096 samples |
| Audio (tonal and noisy) | linear prediction, order 32 | -46% to -50% | the same, at order 32 |
| Photos, MRI, X-ray | grid | -40% to -59% | the row width (768 pixels, 512 for the MRI, 1900 for the X-ray) |
| Fax image, 1 bit a pixel | statistical | -45% | rows of 216 bytes, through the record context |
| Measured floats (pressure) | statistical | -66% | decimal readings repeat as byte strings |
| Star catalog floats | statistical | -25% | little: it is close to random |
| DNA | statistical | -14% | 2 bits a base is the floor, and we reach about 1.93 |

## What this says about the original idea

**Re-encoding data as base pairs makes it larger, never more repetitive.** The `dna` predictor writes
each byte as four letters from A, C, G and T. It was worse than leaving the bytes alone on all 34
datasets: by about 1% on random data, and by 4% to 170% on the rest. This is the counting argument
in practice: a reversible re-encoding can only rename patterns that are already there. The useful
direction is the reverse. When data really is drawn from four symbols, as the genome is, packing it
at 2 bits a symbol (`alphabet`) is about as good as the best predictor.

**A formula that unwinds into the data works, when the data has one.**

| Synthetic data (1 MiB) | zip | ours | The description that we found |
|---|---:|---:|---|
| Two sine waves, int16 | 1,028,640 | 2,018 | 4 sinusoids (104 bytes) and a residual of rounding |
| Cubic polynomial, int32 | 1,037,669 | 501 | the third difference is constant |
| Shift register | 1,048,897 | 403 | a recurrence of length 64, by Berlekamp-Massey |
| Linear congruential generator | 1,048,902 | 405 | a and c, solved from three outputs |
| Mersenne Twister | 1,048,902 | 2,890 | its state, recovered from 624 outputs |
| SHA-256 stream | 1,048,902 | 1,048,589 | nothing |

Every one of these is a short program, but only the ones whose kind of program is in our library
shrink. The SHA-256 stream is a short program too, and it stays incompressible to us. Finding the
generator is the whole problem, and it's undecidable in general (Kolmogorov complexity), so a real
engine carries a library of kinds of generators and tries each one.

**On real signals, a formula refit locally beats one formula for everything.** The `waves` predictor
fits one sum of sinusoids to the whole signal. It wins only on synthetic sines. On real audio it
leaves 665 to 709 KB, against 494 KB for linear prediction refit every 4,096 samples. Linear
prediction is the same mathematics: a sum of k sinusoids obeys a linear recurrence of order 2k
exactly (Prony). Real sounds change their frequencies over time, so the recurrence has to follow
them.

**The pattern that works is to search, predict and correct.** First try many ways of reading the data
and many predictors. Keep the one whose description plus correction is smallest, which is the minimum
description length principle. Then code the correction exactly. Because the correction is always
stored, a wrong guess only costs size. The output is never wrong.

## Where the margins are thin

| Dataset | vs the best tool | Why |
|---|---:|---|
| Zip file | -0.0% (brotli) | already compressed; everyone stores it |
| mozilla | -0.9% (brotli) | two thirds of it is a JAR of compressed files, where every tool stores what it can't read |

On the first MiB of mozilla, 683 KB is a JAR: 575 KB of Deflate data, which inflates to 1.9 MB of
text. On that part we and brotli both spend 604 KB; on the rest we spend 26 KB and brotli 32 KB. The
only large gain left there is to decode the Deflate streams and code what they contain, recording
how to re-encode them exactly. For 501 KB of the 575 KB, zlib at some level re-encodes the stream
bit for bit. That would also shrink the zip file to about a quarter. It is a predictor for one format,
though, which the goal rules out unless we decide otherwise.

Elsewhere, the next gains are likely to come from feeding what one predictor knows into another: the
row width and the predictions of the grid into the byte coder, or a column's numbers into a numeric
predictor.

## Held-out data

The benchmark was used for tuning, so [`heldout.py`](heldout.py) measures 23 inputs that it does
not contain, against the same tools. All 23 are within 0.5% of the best tool or better.

| Held out | Count | vs the best tool |
|---|---:|---|
| Kodak photos 02, 03, 05 | 3 | -12.5% to -27.2% (JPEG XL) |
| Canterbury files outside the benchmark | 8 | -0.7% to -12.2% |
| The second MiB of each Silesia file | 12 | -4.7% to -23.9%, and mozilla +0.2% |

The second MiB of mozilla is almost all another JAR, so it hits the same limit as the first.

### 101 other files: tuned too much on the 25

That was for the Python engine, and the inputs were close relatives of the benchmark. For the fast engine, 101 files of other origin were picked by kind, before any was measured
([wide_list.py](wide_list.py), [results/WIDE.md](results/WIDE.md)). They are only scored. **The lead over paq8px doesn't carry over**:

| Fast engine | The 25 datasets | The 101 new files |
|---|---:|---:|
| against paq8px, total | -15.9% | **+14.7%** (100 files) |
| against paq8px, the middle file | +1.3% | +26.8% |
| smaller than paq8px on | 11 of 25 | 8 of 100 |
| against bsc -e2 -r -s, total | -43.5% | -19.9% |
| against zstd -19, total | -51.4% | -28.6% |

- What carries over is the structure that was found by general means: color photos (-29% to -31% against paq8px), zipped data (-19%), numbers in columns of a binary table (-31%), some sound.
- What doesn't is most of the rest. Tables as text are 50% larger than paq8px's, logs 42%, programs 36%, code 28%, natural text 20%.
- Against the best fast compressor of each file, ours is smaller on 81 of 101. It is worst on a grid of air temperatures, 20% larger than bsc.
- The middle file was already level with paq8px at best on the 25, so the total hid it: one zip file, a star catalog and two sounds made the lead.

The next work on compression belongs to text, tables, logs and programs, on other files than these.

**After the token coder** (below) the total against paq8px is **+13.3%** and the middle file +20.6%. Structured text gained most: logs went from +42% to
+22%, tables as text from +50% to +32%. Three of the 101 files got larger, by 5% to 16%.

### Values, not bytes: the token coder

[token.h](fast/token.h) codes tables, logs, JSON and the like a token at a time: a word, a number, or what stands between. Contexts such as "this column and the
value above" each remember the last two tokens that followed, and vote; one decision says whether the winner is right. On 64 development files that are not
programs (none of the 101) it makes the output 16.5% smaller: tables 22%, scientific text 26%, SQL 13%, JSON 10%, logs 8%.

- **It costs speed on such files**: about 72 MB/s compressing and 92 to 107 decompressing, where the engine before had 89 and 140 to 160 in the same runs. The 25 datasets,
  where only nci takes this path, are as fast as before within the noise.
- **One of 16 symbols at once.** What no context knows is spelled with a softmax over 16 symbols in place of four decisions. It is about as good as bit by bit and much faster.
- **The cache decides at 16 threads.** Tables of 31 MB per thread don't fit. Smaller ones were 45% faster with 16 threads, though only 20% faster with one.
- **What is all but certain is asked first**, for one decision, and the 13 contexts are skipped: 29% to 68% of the tokens.
- **Choosing by sample has a trap.** Tables of numbers learn slowly: on 64 KB jena.csv looks 4% worse as a table than as tokens, and in full it is 45% better. Deciding on
  64 KB alone made other tables 12% larger. Close calls are now compared again on 128 KB.

### What paq8px has over us

Measured on development files with a slow predictor built for that, and with a private copy of paq8px whose parts were muted one at a time:

| Source code, program code (4 streams) | Bytes |
|---|---:|
| the engine | 644,049 |
| lab predictor, 12 contexts with bit histories, one layer of mixing | 702,882 |
| the same, two layers | 683,832 |
| the same, with a final correction and slower counters | 678,064 |
| the same, 32 contexts | 612,584 |
| 36 contexts, without histories | 632,861 |
| the same, each also with the byte that came last there | 603,584 |

- **It isn't the neural net**: at `-8`, without it, paq8px is 0.5% to 2.5% larger on three files. **Nor any one predictor**: on c-js, a file of source code, muting one costs 0% to 2%, since the others stand in.
  There its plain contexts and matches alone take 30,979 bytes, its predictors of words bring that to 26,967, and all the rest to 25,735.
- **More contexts were useless in one layer of mixing** (tried with 16 symbols at once, 16 to 32 contexts) and worth 10% in two (bit by bit, 12 to 32).
- **The byte that came last in a context, with how often it came in a row, is the best second input**: 4.6%, more than bit histories (3.5%), which add 0.3% on top of it. It takes 4 bytes where bit
  statistics take two slots of 32, so contexts can be had cheaply.
- A final correction (SSE) is worth 0.3%, and more than four sets of weights 0.2%.

A first fast version (16 such inputs and a second layer in the predictor for programs, nothing trained yet) is smaller on all 14 streams tried, by 1% to 6%, but runs at 5 to 6 MB/s on a thread where the old one
does 7 to 10. It isn't in the engine.

### A memory of other files hardly helps

Small files lose most against paq8px, so it seemed that they lack general knowledge. A dictionary was trained on 8,311 text-like files of a Linux system and read by the
predictor before each of 70 development files. It counts for nothing in the size:

| Dictionary | all 70 files | the 27 below 256 KB |
|---|---:|---:|
| 64 KB | -0.5% | -1.9% |
| 256 KB | -0.5% | -1.9% |
| 1 MB | -0.5% | -1.8% |

That is with the better of the engine and the primed predictor for each file, so it is the most that this could give. Most of these files repeat their own names, columns and values, which no
other file has. It isn't in the engine.

## A fast engine

The engine above is slow: about 0.7 MB/s each way for its context mixing. The next goal asks for
100 MB/s each way. [fast/fast.c](fast/fast.c) is a separate engine in C built for that speed. It
keeps the idea of finding structure, but uses only coders that are fast enough. Its results are in
[results/FAST.md](results/FAST.md), made by `fast/bench.py`; `tests/test_fast.py` round-trips each
path.

It picks a path for each input by coding small windows of the input with each candidate, never by
its name or format:

- **numbers**: words of 1 to 8 bytes in 1 to 64 channels. Linear prediction is refitted every
  4,096 samples, with the errors of the channels before at the same time among its inputs. For
  words of up to 16 bits, two filters as in Monkey's Audio (256 and 32 taps) follow, used while
  they help. Then a sign-sign LMS stage. A residual's bit length is coded against the length that
  recent residuals suggest, mixing two contexts: their mean size, and that with how far the
  predictions with and without the filters disagree; its sign has a context of its own. Floats
  that are short decimals, such as 996.52, are read as the integers they are times 10^k.
- **text numbers**: numbers written as text, as in CSV. The text around them goes to the bwt path,
  and the numbers, one column for each place in a record, to the numbers path.
- **grid**: rows of pixels. Their length comes from the autocorrelation of the bytes and from how far back
  the values are most alike, rated by a simple predictor on pixels from all of the data. Six predictors, one of
  them least squares over 39 pixels of six rows, fitted for each 64 rows, are weighted by their errors nearby. The
  residual is coded with four contexts mixed: one of them hashes the exact prediction with the
  exact values of the planes before at the same pixel.
- **bwt**: the Burrows-Wheeler transform (libsais), then one of two coders. Distance coding
  ([fast/dc.h](fast/dc.h)) reads the output as runs: the decoder keeps the byte values in the
  order in which they next occur, so it knows each run's byte and the next run's byte, and is told
  only after how many other bytes this one comes back and how long its run is. The other coder
  sends each byte as "is it the last byte?", then "is it the one before?", and otherwise by a
  small context-mixing predictor. Samples of the transform choose between them. The data can first be
  read as columns of fixed-length records, or field by field between separators.
- **records**: bytes in records of a fixed length, by context mixing with two contexts: the byte
  above in the same column, and the byte before. Each column has its own weights, and a column the
  predictor can't beat is sent as it is.
- **repeats**: what is noise but for its repeats, such as packed files, is stored without them. Data
  that has none is stored as it is. This was zstd at level 7 until [2026-12-26](#zstd-has-left-the-format).

Later paths and steps look for the process that made the data, and undo it. None reads a header or
knows a file type; each is found by trial or from statistics:

- **streams unpacked** ([undeflate.h](fast/undeflate.h), [unlzw.h](fast/unlzw.h)): Deflate and LZW
  streams inside the data, found by trying to unpack at every byte. What is inside is coded, with
  notes of where the packer did not do as predicted.
- **hidden spectra** ([lapped.h](fast/lapped.h)): sound that went through a lossy codec before.
  At the right offset its transform falls on multiples of a step, and those whole numbers are coded.
- **hidden coordinates** ([lattice.h](fast/lattice.h)): pictures whose channels were computed from
  others and rounded. The map is found as a crystal's lattice is, by diffraction.
- **derived columns** ([derive.h](fast/derive.h)): channels that a polynomial of up to three others
  gives to within rounding, as when a logger stores what it worked out from what it measured.
- **chained records** ([chain.h](fast/chain.h)): records that say how long they are, split into
  fields.
- **relative fields** ([rel2abs.h](fast/rel2abs.h)): fields that hold a position relative to their
  own place, as calls in machine code do, made absolute.
- **distances inside words** ([jumps.h](fast/jumps.h)): the same for processors that keep the distance in some of the bits of an instruction.
- **linked records** ([links.h](fast/links.h)): records whose fields follow from the last record, such as parts that start where the last one ended, and
  tables that list the same again in order.
- **needless digits** ([decimals.h](fast/decimals.h)): numbers in text that show more digits than their float has, stored with the fewest that lead to it.
- **spelled bytes** ([spelled.h](fast/spelled.h)): base64 and hexadecimal digits in a text, coded as the bytes that they spell, and text of 16 bits a
  character, coded as UTF-8.
- **wrapped text** ([wrap.h](fast/wrap.h)): the line breaks that a program put in where the next word
  did not fit. The width is found for each 64 KiB, and the breaks that it explains are left out.
- **words** ([words.h](fast/words.h)): common English words as codes of one or two bytes, ahead of
  the transform, from two lists of about 11,700.
- **last bytes** ([lastcm.h](fast/lastcm.h), on [match.h](fast/match.h)): for text, code and tables that sorting serves badly. Eight contexts each
  remember the byte that followed last time, and a byte is mostly one question: "is it that one?". It has four lists of contexts: for text, for
  code in units of 2 or 4 bytes, for tables of records, and for other code. It replaced two older predictors, `mixcm.h` and `mixtx.h`, which some
  sections below still describe.
- **numbers foretold** ([arith.h](fast/arith.h)): the next number of a text, worked out from the ones before it, as a hint to that predictor.
- **rows of bits** ([bitcm.h](fast/bitcm.h)): pages in black and white, each bit predicted from the bits around it.
- **few values** ([few.h](fast/few.h)): data of at most four byte values, such as DNA letters.
- **hidden units** ([unit.h](fast/unit.h)): floats that are whole numbers of an unknown unit, read as those numbers.
- **turned words** ([turn.h](fast/turn.h)): numbers with their high byte first, or that start between two words, put in the order
  that the number predictors read. Before, such data took up to 2.4 times the space: a sound clip with its bytes swapped
  took 642,783 bytes and now takes 269,881, about as much as with them in order.

On the 25 real datasets it is 4,980,637 bytes: 56% smaller than zstd at the best level that keeps
100 MB/s, 30% smaller than the Python engine, and 15.9% smaller than paq8px (5,917,203). Read that
last number with care:

| Datasets | Against paq8px |
|---|---:|
| all 25 | -15.9% |
| without dickens.zip | -10.6% |
| without dickens.zip and the two sound clips | -2.6% |
| without those and sao | +4.1% |

It is smaller than paq8px on 11 of the 25: where the process was found, it wins by 1% to 51%
(sound, photos, weather, jena.csv, osdb, pressure, the star catalog, the zip). On plain text it is 9% to 37% larger,
and on program code 30% to 43%, because there paq8px's hundreds of contexts have no short cut. The
worst is kennedy.xls, which is 77% larger, but that is 6 KB.

Against programs of like speed it has the smallest output on every one of the 25 files. Each program ran as 400 processes of one thread
(each dataset 16 times), 16 at once, while other work took about a third of the machine:

| Program | Bytes | Compress MB/s | Decompress MB/s |
|---|---:|---:|---:|
| **ours** | **4,980,637** | 82-88 | 118-120 |
| bsc -e2 -r -s | 8,807,352 | 142 | 192 |
| bsc -e2 | 8,945,396 | 175 | 197 |
| bzip2 -9 | 9,530,876 | 165 | 348 |
| xz -9e | 9,532,108 | 41 | 742 |
| brotli -q 11 | 9,590,220 | 7 | 1,323 |
| zstd -19 | 10,243,311 | 56 | 2,631 |
| zstd -16 | 10,811,842 | 93 | 3,018 |
| brotli -q 9 | 10,837,061 | 148 | 1,396 |

The speeds in this table flattered us. The machine was busy, and that slowed the others more than ours. On a quiet one, on 29 December 2026, bsc -e2 -r -s packs at 218 MB/s and restores at 306, zstd -19 at 88 and 4,829, and ours at 86 and 159 (`wide.py race`).

Against the best of bsc, bzip2, zstd -16 and brotli -q 9 for each file, it is 42% smaller in total, and 36% without the zip, the sound clips
and sao. The least lead is on ecoli (1.2%), and text has 8% to 16%. The files are those that it was tuned on, and kanzi, bzip3, zpaq, mcm and OpenZL were
not tried. It decompresses over 20 times slower than zstd.

Speed, with many 1 MiB inputs at once on all 16 threads of a Ryzen 7 9800X3D: 105 to 111 MB/s
compressing and 140 to 146 MB/s decompressing, in 11 runs of 8 copies of each file while other programs took about 17% of the
machine. When they took 29%, the build before did 93 and 114. On half of the cores, with 95% of them to
itself, it compresses at 61 MB/s, so an idle machine should reach about 120. One input at a time on one
thread is far slower, about 5 to 50 MB/s: the goal is met as throughput over many inputs.

Checkpoint 56, measured beside busy processes started for the purpose, by its share of the 16 threads:

| Share | Compress MB/s | Decompress MB/s |
|---|---|---|
| 91-92% | 135 | 196-198 |
| 71-74% | 106-112 | 153-160 |
| 58-63% | 86-97 | 133-140 |

So it needs about two thirds of this machine to compress at 100 MB/s. These rates and the sizes in FAST.md belong together: in
both, each file has one thread. **One file spread over several threads comes out larger**, as it is coded in parts: with 16 threads 19 KB or 0.4% over
the 25 datasets, all of it in 7 of them (kodim23 +2.9%).

The build of 2026-12-23 did 103 and 156 MB/s in the recorded benchmark, which began at a load of 21, 107 to 108 and 161 to 167 with 74% of the
machine, 118 and 172 at best with 77%, and 94 and 144 with 65%.

The build after checkpoint 56 is 0.8% smaller. Side by side with the one above, it compressed at 105 MB/s
against 108, and decompressed at 149 against 138.

What made it smaller costs no time for each byte:

- **A starting state from experience** ([born.py](fast/born.py)). Each predictor used to start with every
  probability at a half and all weights alike, and learned the same basics again for each stream. Now
  it starts from the averages of where it ended on other data: books, documents, programs and text
  files, none from the benchmark. In the text coder this gives 0.1% to 0.3%. In the code coder it gives
  0.9% on held-out programs, 3.6% on sum and 2.9% on samba. It also wins more often there: on held-out
  technical text it can be 16% smaller than sorting, but the time allows it only where it saves 12%.
- **A learning rate that cools.** The code coder's mixer starts 3.5 times faster than it ends. Held-out
  data: -0.7%. It did not help the other mixers, which wanted to be slow from the start: a tenth of
  the old rate in the grid coder made the pictures 1.3% smaller.
- **Shorter memory in the text coder.** Its counters by byte and by decision averaged over 255 events.
  They now follow the last 22 and 10: text -0.8%, held-out books -0.8%. The transform puts alike
  contexts together, so what is true now stops being true soon.
- **Smaller tables in the code coder**, 13 MB a thread for 27. ooffice is 1.3% larger, but 16 threads
  no longer want five times the cache: decompression of the whole batch is 10% faster.

The build after that is the same size and takes 7% less processor time (78 s against 84 for 16 copies
of the files, both ways). In 8 runs of 16 copies each it compressed at 107 to 116 MB/s and decompressed
at 160 to 175, with 79% to 84% of the machine; run in turns with it, the build above did 102 to 106 and
152 to 164. What made it faster:

- **A decision without tables.** The mixers of text, images and sound looked up a logarithm and a rate
  for each counter. They now read the logarithm from the bits of a float, as the code coder did, and
  divide for the rate: 3% less time for each of these kinds. Each step is rounded by itself, so all
  builds agree.
- **Smaller windows for estimates** of whether words or differences pay, and dropping a way that is
  worse on the first window: 2%, with the same choices.
- **Addresses of the code coder's slots found once**, 13 in a vector, for fetching them and for using
  them: program code takes 5% less time to compress and 8% less to decompress.
- **Counters of records fetched early** when compressing, as the next bytes are known: 3% on sao.

Running 16 at once takes 1.5 times the cycles of running alone. This is about the same for loops that
hardly touch memory as for those that do, so it comes from two threads sharing a core.

**Undoing the line wrap** came next. Books are wrapped to a width by a fixed rule, so nearly all of their
line breaks follow from the words, yet each cost bits, and split phrases that are alike. The rule
explains 80% of the breaks between words in dickens and 64% in webster; most of the rest end a line on
purpose. This made dickens 5.2% smaller, webster 3.9%, dickens.zip 4.8%, and four held-out books 4.5%, in
no more time for the whole batch. Two details mattered. The width is in characters, not bytes: with
curly quotes, one book went from 1,347 spaces against the rule to 23. And dickens.zip holds books of
different widths, so one width for all was 0.4% worse there, and one from a sample 4.5%. A test makes
the same prose with and without wrapping: the breaks cost 18 bytes of 86 KB.

**A coder with 64-bit bounds** then took 5% less CPU time for the same size (76 s against 80 for 16 copies of
all datasets). 32 bits are settled at once, so output is rare enough for a branch, where the 32-bit coder
shifted bytes out after every bit. It is no longer the coder proved in `engine/coder`; a fuzz test of 40,000
streams stands in for the proof. The change also showed a flaw: on ptt5, ranks or distance
coding was chosen from samples of blank paper, 6 bytes against 6, and flipped at a cost of 5.7%. Ranks now have to
win by at least 16 bytes.

**More weights for the code predictor.** Its sixteen predictions were joined by two sets of weights, chosen by the
bits so far and by the last byte. Two more sets, chosen by the byte before that and the one before
that again, and a learning rate of half the size made ooffice 2.5% smaller, samba 0.8% and held-out
programs 2.8%, for 1% more CPU time. All sets are added before the one product with the predictions, so a set costs
a load, an addition and an update.

**Learned automata in the code predictor** ([automaton.c](fast/automaton.c)). A context is usually the last few bytes, but in machine
code what matters is where in an instruction one is, and of which kind. We didn't want to write that down for one
processor, so it is learned. An idea of computational mechanics, the causal states of an "epsilon machine", is to
merge all histories that say the same about the future. Starting from "the state is the last byte", each pair of
state and byte is described by which bytes follow it at each of the next eight places, and k-means puts the 65,536 pairs into 256
groups, which are the next states. After 25 rounds, a few seconds, the state leaves 3.85 bits of doubt about the next byte
of the programs that it learned from, where the last byte, which also has 256 values, leaves 4.91. Looking eight places ahead gave better states than
one, even to predict just the next byte (3.82 against 4.08).

Two such automata took the place of two hashed contexts. A state picks its counters from a small table, so it needs
no hash: held-out programs are 1.6% smaller and ooffice 0.7%, in 1% *less* CPU time. Samba is 0.1% larger.
The tables, with the third one for text below, are 192 KB of prior knowledge, learned from programs, libraries and text files outside the benchmark, and the held-out programs come
from the same system, so other kinds of programs will gain less, as ooffice, a Windows library, does. More
contexts with the state in them, or weights chosen by it, added at most 0.1%.

**One loop for each direction.** The coders asked "compress or decompress?" at every bit, kept the arithmetic coder's
state in memory, and the compiler had left parts of the decoding loops as calls. Each main loop is now
built twice, with the direction as a constant and the coder's state in registers. The bytes are the same, and it
takes 3% less CPU time for the whole batch; decoding with the code predictor takes 30% less (240 to 167 ns a byte on dickens). The code predictor
also asks for a whole byte after a match of 4 bytes, not 8, but only where that is 71% likely. That was tried
before and left out as too slow; here it is 0.1% smaller and 4% to 7% faster. Together: 4% less CPU time.

What the code predictor costs is mostly fixed: 3 contexts took 111 ns a byte on dickens, 7 took 113, and all 11 took 126. That
matters since it beats sorting on more than programs. Forced on all streams it is 16% smaller on technical
text, 4% on webster and 1% on dickens, but larger on reymont and nci, and it takes two to three times as long.

**A slim code predictor for text** (`mixtx.h`). As that cost is mostly fixed, a second predictor halves the fixed part: 8 predictions
for each bit and not 16. They are the byte before, four hashed contexts (the last 2, 3 and 4 bytes, and the last with the third
last; the fourth has since made way for the second match below), an automaton, the match, and a bias. The automaton is a third one, learned from text after its words have become codes;
it saves about 1%. On five streams of text it takes 60 ns a byte to compress and 74 to decompress, where the full
predictor takes 84 and 111, and is 1% larger. Two samples of 16 KB choose: sorting, unless the slim predictor is 10.5% smaller, and then the full
one if that is 3% smaller again. Programs mostly take the full one, technical text and some data the slim one, and novels stay with sorting.
Together with smaller tables for the sorted text (0.02% larger, 0.5% less time), this is 0.4% smaller in total,
almost all of it on mozilla (6.4%) and samba, and 2.5% smaller on the held-out files (technical text 7.4%), for 1.5% more
CPU time than without it. At 7% and not 10% the total would be another 0.4% smaller, but for 16% more CPU time.

**Rows of bits** (`bitcm.h`). A page in black and white was sorted by columns of bytes, though what a bit is depends on the bits
around it. Now seven neighborhoods of 6 to 56 bits, some wide and some tall, predict each bit, and bytes in plain surroundings (82% of ptt5)
are one decision. ptt5 went from 29,274 to 22,057 bytes. The shapes were searched for on three rendered pages and imitated scans of them, not on
ptt5. On four other such pages the result is 14% to 71% smaller than before. It is tried where most bytes are all zeros or all ones and some length
of row makes rows alike. ptt5 takes twice as long to decompress as before, about 36 ns a byte.
Looking for an earlier place with the same surroundings, as for a letter that comes again, gave 0.3%: in a scan no letter is the same twice.

**A key column in chained records** (`chain.h`). kennedy.xls holds a table of 227 columns, and in which of them a cell lies says most
about it. The coder knew only the field to the left and the cell before. Now it estimates, from up to 16,384 records, which field best
explains the others, codes that first, and gives each field it helps the key and the best partner coded before. 17,882 → 13,600 bytes.
A made-up survey, now a test, showed two faults in the choice that kennedy.xls hid: the key was taken for noise, and so was the
answer that it explains. No other real file of this kind was at hand, so how well it carries over isn't known.

**A second match that forgives** (`mixcm.h`, `mixtx.h`). Both code predictors followed one earlier place, and dropped it at the first wrong byte.
But in programs and source code often only a name or a number is another, and then the old place fits again. Aligners of genes
go on past a mismatch, and so does this now: a match of 8 bytes or more that fails is followed until it has failed 8 times without 8 right bytes in a row between, with a prediction of its own beside the new match. To hold on to the old place *instead* of taking the new one
made a program 3.5% smaller but text 1% larger, so both are kept. It took the place of one hashed context in each predictor, so there are fewer
reads of memory. samba is 1.6% smaller, sum 1.2%, ooffice 0.3%.

The choice between the predictors had an edge: a program for which the slim predictor was 9.7% smaller than sorting, and not 10%, never had the full one
tried, which was 21% smaller. Now the full one is tried on a sample there too. That made one of two held-out technical texts choose a code predictor at last.
Held-out files, both changes: 3.0% smaller (technical text 8.7%, programs 0.8%). CPU time: 1% more.

**A better search for sound** (`lapped.h`). The curve of a block is searched for post by post, with lines from the best few levels at each. Which
levels are best was judged by what led to them alone. Now what the next coefficient costs at that level counts too, which is known already. So most of
the 64 levels at the first post fall away before a line is drawn, and 3 starts do at a post and not 5. With one instruction for an addition
that stops at the top, compressing the two clips takes about 17% fewer cycles, and they are 2.2% and 0.7% smaller. Only these two clips were at hand to tune it on.
What did not help: to score curves on a sample of the coefficients (each is needed to tell the steps apart, and the full
search ran 1.6 times as often); to drop curves that a bound shows can't win (it comes too late); to begin where the last block began.

**Noise goes a byte at a time.** A column of records that the predictor can't predict was sent as 8 separate even bits. `code_byte` in
`coder.h` sends the byte in one step, at the same size: sao takes 11% fewer cycles each way.

**Hidden units** ([unit.h](fast/unit.h)). The question was whether functions that interfere could reproduce data, with only their numbers
recorded, for data of any kind. The simplest function of all gave the largest gain so far. Each float in sao is a whole number times a constant:
the angles were read in thousandths of a second or hundredths of an arc second, and stored in radians. Multiplying by such a constant
smears its bits over the whole float, and they look like noise.

The constant is found from the values alone. Gaps between sorted values are whole numbers of it too, so Euclid's algorithm on two gaps, stopped
where only rounding is left, gives what they have in common, and longer spans then sharpen it. It works for each offset in a record, for all divisors of
the data's periods, and nothing in it knows about stars, angles or this file. The column becomes its whole numbers, or their differences, with a
byte for how many last places the float is off, if more than 1% are. Data with no floats fails a check of 24 neighbors, and text is told from floats by
its last bytes, which take a dozen values and not all 256.

| | before | after |
|---|---|---|
| sao | 549,469 | 299,758 |
| three other MiB of the full catalog | 550,709 / 548,707 / 506,851 | 292,858 / 293,538 / 279,726 |

That is 45% to 47%, and sao takes 18% fewer cycles, as fewer bytes are left to predict. paq8px takes 541,232 bytes for it. How often such columns
occur elsewhere isn't known: of the 25 datasets one more has a unit, pressure-f64 (k / 100), which the predictor for decimals handled already, and none of the held-out
files has any. A value is one product or one quotient of two doubles, which IEEE 754 fixes to the bit, so it doesn't depend on the machine.
The last places of the two columns of doubles, 2.4 bits each, stay: twenty ways to convert hours, minutes and seconds to radians gave none exactly.

**Less work in the search, with the same output.** About 23% of the time to compress the 25 files goes to searching, going by how much longer it takes than decompressing. Five
places did more than they had to, and every file comes out the same to the byte:

- `fit_block` summed the products of each pair of past samples. Such a sum is nearly the one for the pair a sample earlier, so only the first
  column is added up now and the rest follows by one product more and one less. It is exact, as it is used only where whole numbers can't
  overflow. weather-14ch takes 10% fewer cycles, with the next one.
- `dv_dot` added into one vector, so that each addition waited for the last. Four side by side don't: jena.csv 6%.
- `lt_learn` went over the image's pixels up to 54 times, and picked out the usable ones each time. They are packed once, and added up in vectors: kodim23 7%.
- `lt_assign` leaves out candidates that are already farther than the best one: 1%.
- The search for deflate streams stops reading a table of code lengths once they ask for more than the whole code space: 0.3% to 0.9% where it helps.

In all that is 1.3% fewer cycles for compressing. Checking the pixels of `lt_assign` in vectors did nothing, as the time goes to the few that fail.

**Why program code is so far behind paq8px.** The slice of ooffice is 32-bit x86 code from end to end. Sizes with paq8px at level 7:

| ooffice | paq8px | this engine |
|---|---|---|
| with its neural net | 259,679 | |
| without | 266,892 | 342,099 |
| without, every byte value renamed | 349,653 | 418,877 |

The net is worth 3%. Renaming hides what either knows about x86: that costs paq8px 31% and this engine 22%, and paq8px still leads by 17%.
So most of the gap is not knowledge of the processor. As a test only, the predictor was given contexts from a perfect decoder, `objdump`: which instruction a byte
is in, what came of it so far, and the ones before. Five of them in place of others gave 2.5% on ooffice, and 1.6% and 3.1% on two other files.
That bounds what larger automata could add. The rest is the number of predictions: hundreds for each bit against 16.

Better teachers for the automata were free, though. They had learned from raw 64-bit Linux programs. Now 28 pieces of 32-bit code are added, from Linux
libraries and Wine's, and all are taken as the predictor sees them, with absolute addresses. ooffice is 0.4% smaller, held-out programs 0.3%, and six
32-bit files that were kept apart 1.1% to 2.2%.

**A context that is a memory** (`tx_past` in `mixtx.h`). Contexts were stretches of the data: the last two, three or four bytes. The slim predictor's
third is now the byte before and *what came after it the last two times*. After a quote mark, say, that tells which name is due. It
took the place of the last four bytes, which the two matches cover well enough, and costs a table of 512 bytes. samba is 1.4% smaller,
mozilla 0.5%, held-out technical text 0.6%, and nine held-out kinds of source, markup and settings 0.4% to 1.7%, in the same time. On prose it is up to 1.7% worse than the four bytes were, but prose goes to
the sorting coder. (Contexts from past outcomes are known from paq8's "indirect" predictors. New here is that one can replace a longer
context, where only three are affordable.) Of 23 forms tried, with pairs, automaton states and longer memories, the simplest was best.

In the full predictor for programs it isn't worth it: 1% on the files that it was chosen on when keyed by the automata, which learned from those same files, but
0.1% to 0.2% on others. Forgetting rates picked for each file could gain 0.2% to 0.6% at the very most, by hundreds of trials on the file itself, so that
was not built.

**How soon each counter forgets.** All counters of the code predictors moved by at least a 16th of the error, however often they were asked. Now each
prediction has its own floor (`MX_MOST`, `TX_MOST`), searched for one at a time on the training files. In the slim predictor only the
counters of the byte before want to learn faster: samba is 0.9% smaller, mozilla 0.6%, prose the same. In the full one 6 of 15 do: held-out programs are 0.5% smaller, but
ooffice is 0.1% larger. It takes no time, as a constant became a table.

Weights chosen by an automaton's state in place of the third byte back gave held-out programs another 0.2%, but made ooffice 0.1% and sum 0.6% larger. The
held-out programs come from the system that the automata learned from and those two don't, so it was left out.

The choice of predictor had a sharp edge again: after one window at 93.1% of the size of sorting, where 93.0% was the limit, a held-out text was given up
and came out 20% larger. One window is too noisy for that, so the limit is now 96% (`TX_FAR`), and the second window decides.

**No slim predictor for program code.** ooffice is 4% of the data and about 13% of the time, as it takes the full predictor with 16 predictions a
bit. The slim one with 8, and three contexts searched for on ten other programs, gives 407,755 bytes for ooffice's stream where the full one gives
383,809 (+6.2%), and is 5.4% larger over ooffice, sum and five held-out programs. Too much to give up for the time.

**No gain from a warm start or finer probabilities.** To begin the code predictors with what they learn from this project's own
source and machine code changed files by -0.2% to +5.7%, nearly all for the worse: they learn within a few KB, and other data is in the way. Probabilities
of 16 bits and not 12 at the coder saved 20 bytes in all. Large pages of memory are in use already, and misses in the tables of addresses are rare.

The 7% of compression cycles before that came from a profile by source line, with the output unchanged to
the byte. The slow lines had flaws in common: small writes read back at once as one wide vector,
which stalls; searches byte by byte, whose end is mispredicted; counts that wait for each other when
a byte repeats; and full sorts where only the middle value was needed ([quick.h](fast/quick.h)).

What to know about the engine's knowledge and limits:

- It carries about 200 KB of English word lists. They come from Project Gutenberg books (none by
  Dickens) and from documents of a Linux system, without the benchmark's projects. An early version of the lists
  gained 8.5% on held-out books but 3% to 4% on technical text.
- undeflate.h and unlzw.h hold the rules of those formats, and lapped.h the constants of a family of
  codecs. They recognize data by trying, but they do know those processes.
- The masks of `mixcm.h` were found by a random search on 25 programs that are not in the benchmark:
  ooffice -2.1%, samba -10.9% (there it also made the choice fall on this coder), little elsewhere.
- Decoding uses floating point. A test codes with the usual build and decodes with one without
  vectors, without fused multiply-add and without AVX-512, but all on one machine with one compiler.
  Encoders built differently can choose differently, so their files may differ by a few bytes.

What moved the numbers in the first version, at 7.32 MB:

| Change | Effect |
|---|---|
| BWT, then a context-mixing coder, in place of zstd on text | dickens 351 KB → 280 KB |
| The two "is it a recent byte" questions before the 8 bits | 2× faster, and dickens 280 → 274 KB |
| Counters that adapt by count rather than at a fixed rate | random data: +8.6% → +1.2%; samba -3.6%, sao -5% |
| Reading records by columns (kennedy.xls: 13 bytes; ptt5: 216) | kennedy.xls 63 KB → 23 KB, ptt5 51 KB → 32 KB |
| Reading CSV field by field | jena.csv 224 KB → 156 KB |
| Choosing the path on two windows, past any header | kodim23 523 KB → 387 KB, mr 225 KB → 197 KB |
| A blend of five predictors in the grid | kodim01 -2%, kodim23 -2.4%, mr -3.7% |
| A Huffman-shaped tree for the bytes the two questions leave, where its codes are short | text -1% to -2%, nci -1.8% |
| Numbers written as text, coded as numbers | jena.csv 153 KB → 117 KB |
| The errors of the channels before, as inputs to each channel's prediction | weather-14ch -11.4%, jena.csv -9.8% |
| Floats that are short decimals, read as integers | pressure-f64 -25% |
| The records path | sao -21%, now 1.1% from paq8px |
| Filters as in Monkey's Audio after the linear prediction | audio -6% to -8% |
| A hashed context of exact values in the grid's residual coder | kodim01 -18%, kodim23 -11% |
| The predictors' disagreement as a context, and a third adaptive bit | mr -3.3%, kodim23 -2.7%, kodim01 -1.4% |
| For the third plane of a pixel, a second hashed context: the prediction with the second plane's exact value | kodim23 -3.7%, kodim01 -2.1% |
| Distance coding of the transform, in segments of at least 256K | text -3.7% to -4.2%, ooffice -3.3%, osdb -1.8%, samba -1.5%; decoding faster |
| In the numbers path, residuals coded by mixing, with the predictions' disagreement as a context and the sign apart | -1.0% to -1.7% on all seven numbers datasets; their decoding 17% slower |

The exact values matter for the same reason as in the Python engine: these Kodak photos were made
from Photo CD, which stores color at a lower resolution than brightness, so the channels of a pixel
are tied by arithmetic. A context of coarse levels can't see that. The gain grows with the table
(2^20 to 2^24 entries: kodim23 339 KB to 320 KB), so the table is shared by the planes and each
sample's slot holds only the decisions it can use.

The records path came from a measurement: on sao, a context-mixing predictor of the raw bytes was 17%
smaller than the bwt path, at about the same speed, because the transform can't find much in
floats. With six contexts it was 2.5 times too slow. Taking contexts away made it both smaller and
faster, down to two: each extra one added noise that the mixer could not quite remove. Giving each
column its own weights took off another 6%, since the mixer could then learn that the low bytes of
a double are noise. It runs at about 10 MB/s, faster than the bwt path on the same data, and it
is tried only where no plan codes the first windows in under 4 bits a byte.

The residual coder of the numbers path had one context, the recent mean size, and coded each
decision with a single adaptive probability. Mixing three contexts down its tree of bit lengths
gained 1% to 1.6%, but halved its decoding speed, since each of the six decisions waited for the
one before. Coding the length against the expected one needs two or three decisions instead,
mostly one, and kept nearly all of the gain with two contexts. The sign had been the lowest bit
of a zigzag code, sent as it was once residuals were large; coded apart, in the context of the
sign of the predictions' disagreement and of the last residual, it saved 0.3%. Analysis keeps the
old coder for its windows: they are only measured, and the new one costs more to set up.

The Monkey's Audio filters predict the error of the linear prediction from its last 256 values,
and move each weight by a fixed step whose size depends on how large that input was. They find
the long periods of tones that 4,096-sample blocks of least squares miss. On temperature and the
X-ray they cost 0.2%, so each sample uses them only while their recent errors are the smaller.

Distance coding came from a comparison with bsc, a block-sorting compressor: its adaptive coder,
QLFC, was 3% to 6% smaller than our rank coder on every text-like dataset, and runs at about
37 MB/s. Ours is our own predictor of the same idea. Its first version was 2% smaller on text but
larger on binary data, at the same speed. What closed most of the gap was the mixer's learning
rate: a quarter of the rank coder's made it 4.5% smaller than the rank coder on dickens. Larger
hashed tables, full context trees for the rank's low bits, a refinement stage after the mixer,
and faster-adapting counters each gained under 0.3% or lost. So did contexts of the previous
run's byte, and coding the rank as one decision per upcoming byte ("does it come back before
that one?"). It is still about 1.5% behind bsc. It loses by far on one kind of data: the plain
transform of kennedy.xls, where the bytes before predict the next byte and the rank coder's
byte predictor sees that (distance coding there is 65% larger, and bsc 34% larger than ours). The
choice samples two 8K pieces of the transform, but trusts the rank coder only if it is 20%
smaller there, since distance coding learns more slowly: on whole files it lost only on sum
(+0.8%), yet on samples it lost on three files that it wins.

Splitting the BWT output into parts, each coded alone, costs the rank coder nothing in size: the
transform puts alike contexts side by side, so a predictor that starts afresh soon catches up.
Distance coding learns more slowly, and 16 parts of 64K cost it 1% against 4 of 256K, so a part
is now at least 256K. Parts are what let one input's coding run on many threads; many inputs at
once don't need them. A context-mixing coder on the raw bytes, split into 16, loses 27% on
dickens; the records path keeps segments of at least 256 KB for that reason.

What did not help: the byte that follows each position, which the decoder can know from the byte
counts (tried twice, as a context of the escapes and of the first question: 0.06% smaller in
total, 3.5% slower); deltas between columns of records (worse on every dataset tried); a second
hashed context in the grid (kodim -3%, but mr +0.8%); a context-mixing predictor of the raw bytes on
anything but sao-like records (worse than the bwt path on ooffice, osdb, x-ray and every other
dataset tried, and 2-4 times slower); a word-replacing transform ahead of the BWT (-0.2% to -0.7%
on English, worse on reymont and nci). Coding the 2nd to 8th most recent bytes as ranks was
30-45% faster to decode, but 1-4% larger.

What did not help the later version:

- Renumbering the byte values so that alike bytes are neighbors, ahead of the transform: up to 76%
  larger.
- Eight predictions and not four for each decision of the text coder, with hints from three bytes in the list, from the run
  before, and from longer histories: 0.01% smaller. After sorting, such hints are used up.
- One decision for the next eight bytes of a long match in the code predictor: 0.01% larger and no faster.
- In the code predictor, weighing each counter by how often it was asked: larger by up to 1% if young counters count less,
  and no better if they count more. The learned weights make up for it already.
- In the code predictor, a prediction for each set of weights, joined by a second mixer: no smaller than adding
  the sets, and 45% slower. A last correction of the prediction gave less than one more set of weights.
- Leaving out any one of its thirteen contexts, as they were then: 0.2% to 1% larger, for at most 3% less time.
- Profile-guided compilation: 1.5% less CPU time at best.
- In the code predictor, asking "is it the byte after the match?" only where that is likely: 0.6% to 0.8% smaller,
  but 5% to 9% more CPU time, as more bytes are then coded bit by bit. With one slot for each context and not
  two it is 0.3% smaller for 3% more. It is used now, from shorter matches and with a lower bar, which is faster (above).
- Leaving out the space between two words that both have codes, where nothing else could stand: text
  is 2% to 3% larger, and no faster. After sorting, a space costs next to nothing and lines up what is around it.
- Line breaks before an indent or a comment sign, by the same rule as above: at most about 1% on xml, by count, so
  it was not built.
- Reading DNA on the opposite strand too, reversed and with the letters swapped in pairs: 0.1% on
  ecoli, as 1 MiB holds few such copies. Contexts of 12 letters give 0.6%, but take 134 MB a thread.
- In the code coder, one question for a byte that a context has seen several times: 1% larger, for 5%
  less time.
- Probabilities of 16 bits for the range coder in place of 12, with a wider range: within 0.02%.
- Starting the search for a sound block's curve from the curve of the block before: 1% less time on
  sound, and worse curves when the bound is tight.
- Dropping a plan after one trial window. One window is often not like the rest: kodim01 grew
  2.9 times.
- Keeping the coder's state in registers, and updating counters with one vector division: fewer
  instructions, but no faster in the batch.
- Profile-guided builds and other compiler flags: no difference beyond noise.
- Judging the code coder's predictions by their confidence, and refining its output: under 0.3%, for
  14% more time.

### Last bytes, and numbers foretold

These were developed on 70 other files ([born.py](fast/born.py) learns the starting weights from more), 37.2 MB of source, logs, tables, JSON, XML, molecules, genomes and programs. The 101 wide-set files were
not looked at for it. Sizes are for all 70 files:

| | bytes |
|---|---:|
| before | 4,665,732 |
| the new predictor of last bytes | 4,571,819 |
| word codes have to win a trial | 4,518,482 |
| close calls are settled on 64 KB, weights learned again | 4,515,141 |
| numbers foretold | 4,507,226 |
| the row's shape as a context, weights learned again | 4,501,279 |

That is 3.5% in total and 6.7% for the mean file, at the speed of the version before.

**A context remembers bytes, not odds** (`lastcm.h`). A counter for each bit has to be read and written eight times a byte. Most of what a long
context knows is simpler: which byte came last time, which one before that, and how often in a row. So eight contexts keep just that, in 32 bits each. The coder
first asks whether the byte is the one that they agree on, and spells it only if not. Spelling goes by half bytes: the odds of all 15
nodes of the half are worked out at once, so that nothing waits for the bit before.

**Numbers foretold by arithmetic** (`arith.h`). Context predictors see digits, and to them 1041 after 1040 is a surprise. For each place in a row, found by the text around it without its digits,
this learns which of eight relations held before: the last number plus its last step, plus 1, the sum or the difference of the two before in the row, one more than the one before, rising together
with the row's first number, or the same as five or six numbers back. If one held, it writes out the number that is due, with its decimals, zeros and sign, and the predictor takes that digit in place of
the hint of one context. Tables of molecules are 6.4% smaller, three logs 7%, SQL 2.6%. Sixteen relations gave no more than eight. A sample decides whether it is on.

**The shape of a row** as a context: the kinds of its characters so far, with repeats left out, and the field's first characters. It took the place of a context of three bytes. 0.3% in the search and 0.1% in the engine.

What did not help: codes for a file's own frequent pairs (3% to 47% larger) or its own words (no better than the fixed lists); four more contexts
(1.1% smaller, about 15% slower); following an earlier row field by field that reads the same without its numbers (0.35% where it took a context's place).

### Rules between columns, and forecasts of numbers

Two ideas from outside compression, both learned while coding, so nothing about the table is sent but which way of splitting it into fields is used. Developed on the 70 files above and 19 more tables of
numbers, none of them in the wide set.

**Rules, as a database designer would state them** ([relate.h](fast/relate.h)). In a table of orders, the customer's number settles the name, street and town. For each column this learns which rule has
held of late: "this field is what column *s* had in the last row with the same value in column *k*", or "what column *s* has in this row, or in the row before". The field that the rule names is
one more vote in the token coder, and one more hint in the predictor of last bytes. It works on JSON on a single line too, where a row ends at `}`.

**Forecasts, as in statistics** ([forecast.h](fast/forecast.h)). Each number of a row gets five: the last value, a line, a parabola, and two by least squares over the numbers before it in the row and its own
last steps, one on the values and one on their logarithms. So sums, products and ratios of columns are learned rather than searched for. The one that erred least lately tells the coder of digits
where the number lies, and the second is a context.

| | before | with both |
|---|---:|---:|
| the 70 files | 4,481,000 | 4,413,568 (-1.5%) |
| 19 tables of numbers | 1,570,242 | 1,524,920 (-2.9%) |
| the largest gains | | chess ratings -27%, shuttle sensors -21%, segments of pictures -15%, CO2 by country -13%, population -13% |

- Least squares looked useless at first: the numbers were counted by field, so a row's columns never saw each other. Counted by row, the gain went from 1.0% to 3.3% on the tables.
- What didn't help: forecasts by drift or mean, a parabola alone, contexts lined up with the fields, and formulas between columns that are sent along, since least squares learn them.

**Choosing among the ways of coding a table** matters as much as the ways. Of 87 made-up tables of numbers, a few came out 40% to 79% larger than by the best way:

- Columns of 0 and 1 are as smooth as a picture, so they were taken for one. Rows of nearly equal length were taken for text wrapped to a width. Now data of which a third is digits is never taken for wrapped text, and for a picture only if the rest is
  more than a few separators. (Digits alone weren't enough: packed samples whose high part stays 3 have a third of them too. A test caught that.)
- The ways learn at different speeds. On 8 KB, tables that the token coder wins took it from 0.45 to 1.34 of what the predictor of last bytes took. So the *step* from 8 to 32 KB counts: tokens are taken if they are near, and one more
  such step would bring them ahead. The path for tables of numbers is compared on 64 KB, and on twice as much as long as another step like the last would put it in front.
- Over 106 tables that brought the distance from the best of three ways from 3.5% to 1.0%. The 19 tables became another 1.7% smaller, one of them by 34%.

It isn't free: compressing the 25 datasets takes 2.4% more instructions, most of them on one table of weather data, where more is tried now.

On the 101 new files the total against paq8px went from +7.97% to +7.88%, and the middle file from +15.4% to +14.9%. Diamonds are 16% smaller, a list of routes 5%, a table of forest cover 5%. One got worse,
`canada.json`, by 12.5%: digits without rows, now coded as tokens, where sorting did better. On 40 made-up files of that kind the same rule made two smaller and none larger, so it stays.

### Ranks: numbers rounded twice

The furthest behind paq8px among the grids was one of air temperatures. The cause has nothing to do with weather: its numbers had been rounded before they were stored in finer steps. Tenths of a degree kept
as hundredths leave nine of ten values unused, and Fahrenheit turned into Celsius, or a coarse sensor behind a fine scale, leaves gaps of uneven width. A linear forecast lands between the values
that occur, and pays for it with every number.

So each number is replaced by its place among the values that do occur ([rank.h](fast/rank.h)), in one byte if there are at most 256 of them and else in two. The list of values is sent once, as gaps. What was smooth
stays smooth, as order is kept, and the whole engine then works on the ranks. It isn't told the type: widths of 2, 4 and 8 bytes in both byte orders are tried, floats by their order as integers.

| | before | with ranks |
|---|---:|---:|
| 48 made-up arrays, and 3 real grids that aren't in the wide set | 7,428,993 | 6,645,519 (-10.5%) |
| the best of the real ones | 287,163 | 205,303 (-28.5%) |
| all other development files | | the same bytes |
| the 101 new files against paq8px | +7.88% | +6.78% |
| the air temperatures | 480,921 | about 302,000 (paq8px: 336,131) |

Detecting it takes 1.35% more instructions over the 25 datasets.

- An estimate chooses, then a trial. In both, windows from the middle misled where only that part had gaps, so two places are coded both ways.
- Two numbers of 16 bits side by side look like one of 32 with very few values. They are told apart by the count: far more values than either half has.
- **A fault that only made-up files showed.** 2 of 600 lost data: with a few negative numbers of 8 bytes, a gap is 2^63 or more, and the coder for gaps writes the length in 6 bits. Now another order is tried, or the
  path refused. The older paths never feed such numbers to that coder.

### Programs and tables: four lists of contexts

The 70 files hold only six programs, so 61 binary files of this system were gathered as a second set (20.8 MB): firmware of 34 makers, libraries,
kernel modules, fonts, compiled Python, WebAssembly. The engine was 27% behind paq8px on their mean, far more than on the kinds it was tuned on.

| | bytes | mean against paq8px |
|---|---:|---:|
| before | 8,059,549 | +27% |
| four lists of contexts | 7,690,050 | +20.8% |
| chosen from 16 pieces, and up against the plans for records and numbers too | 7,543,624 | +18.9% |
| used where it is 6.5% smaller than sorting on a sample, not 10.5% | 7,411,605 | |

**The lists were found together.** A search changed one of three lists at a time and gave each file the list that made it smallest, so the lists
drew apart by themselves. Half of the files were kept out of it. One came to suit code with instructions of 2 or 4 bytes, one tables, one x86 and
bytecode. On the files kept out they are 3.2% smaller than the old predictor for programs with its 16 predictions, so that predictor is gone.

**Every 4 KB has its own record length.** The files furthest behind weren't code but tables, several in one file, each with records of another length: 24, 48, 12 and 72 bytes in one
kernel module. The packer looks for the distance at which most bytes come again, in 8 cycles a byte, and sends it. The list for tables
then knows the column and the bytes above. Kernel modules are 11% to 13% smaller for it, and two tables of data 14%.

**Where to look.** The list was chosen on 8 KB from the middle of the file, and files came out 1.0% larger than with the best list. 16 pieces of 1 KB from all over it leave 0.006%.
The predictor had also never been tried against the plans for records. Three firmware files were 9% to 19% smaller with it.

**Time.** Unpacking the 70 files takes about 5% longer, packing 3%. Hard binaries don't reach 100 MB/s: about 70 MB/s packing and 100 unpacking, estimated for 16 threads. The engine before
was at 80 and 120 there. Two things won time back. Each list and direction is a function of its own, as in one function of 278 KB the compiler gave up on some of its work, and even text took 20% longer. And
the places of earlier matches lie in lines of 12 that are fetched a byte early, with 8 bits of the hash beside each, so that old data is only
read where it most likely matches (2% to 3%).

**Prose goes back to sorting.** All of this was timed on the development files, which hold almost no prose. On the 25 datasets the engine had
become 26% slower at packing and 30% at unpacking, against the version before the predictor of last bytes. Books and XML were the reason: they
took 2 to 5 times as long, for 1% to 4%, and `dickens` even came out 2% larger. Two mistakes were behind it. The windows compared the predictor *with* codes for common words to sorting
*without* them. And sorting gains more from more data than the predictor does: on 16 KB the predictor takes 0.89 to 0.92 of it on novels, but 0.93 to 1.00 on
the whole file. Now both get the codes, the predictor has to be at 0.80 on short windows to be taken at once, and what comes closer is prepared first, without its line breaks and
with its words as codes, and is then the predictor's only below 0.88. A first try, at 0.80 for all, made one JSON file 28% larger: its windows
say 0.82, the file 0.78.

| | before | after |
|---|---:|---:|
| the 25 datasets, bytes | 4,909,353 | 4,900,936 |
| packing and unpacking them, on one thread | 2.51 s, 1.97 s | 2.22 s, 1.64 s |
| 24 texts and novels that nothing was tuned on, bytes | 2,411,650 | 2,391,292 |
| the 70 development files, bytes | 4,475,288 | 4,475,288 |


**What the 101 files showed.** On the wide set this version was 4.7% smaller than the last one scored, and two files were larger: a Chinese novel by 6.1%, and a heart recording by 4.1%.
Neither kind was in the development sets. So three other Chinese books, two other recordings, and texts in Japanese, Russian and Greek were
fetched, and showed the same faults:

- For Chinese, the list for code came out best, so the limit for prose wasn't applied. It now holds for all text.
- The recording's samples, 12 bits each, look like text byte by byte, and the plans for numbers weren't even tried. A first fix counted bytes that
  no text has. Then a made-up case for the tests had none of those, and was still 35% larger than it should be. What does tell them apart is that samples are close in value to a
  neighbor at some short distance: they differ by 0.06 to 0.30 of what two bytes at random do, and text of any script by 0.35 or more.

With both, the 101 files take 17,749,207 bytes, and all other files in all sets kept their size.

**What a millisecond buys.** Then the engine was timed against commit cfc401f, the last one published, and not only against a faster state in between. On the 25 datasets it
was 17% slower at packing and 21% at unpacking. So for each text the bytes saved were divided by the time added, packing and unpacking together:

| | bytes saved for each ms |
|---|---:|
| code, logs, markup, most tables | 200 to 600 |
| `mozilla`, `samba` | 156, 211 |
| `webster`, `xml`, `nci` | 85, 50, 27 |
| novels | -1 to 120, half of them under 50 |

The ratio on the windows can't tell the last two rows from the first. The share of the data itself that is saved can, since the time goes by the bytes: `webster` 4.5%,
`xml` 2.8%, novels mostly 2%, and the JSON file from above 6.0%. So text now goes to the predictor below 0.82, or below 0.88 if it saves 5% of the data. Other savings cost nothing or next to it:
the best list is looked for only once the predictor has a chance, and
a long match is trusted from 12 bytes on instead of 20 (0.05% larger, 2% to 3% fewer cycles).

**Waiting for a bit.** A build with a measured profile was no faster in total, but it unpacked chained records in 26 ms instead of 39, with the same instructions and as many
mispredicted jumps. The first explanation, bounds that went through memory, was wrong: with them in registers nothing changed. The reason was a line that had been
careful to avoid a jump. When a bit is unpacked, one of two new ranges applies, and choosing it by arithmetic makes all that follows wait for the bit. A jump lets the processor go on with
the likely one, and most bits are likely ones. Nothing in the format changes, and unpacking the 25 datasets takes 9% less time: pictures 15% to 20% less, the star catalog 25%, chained records 35%. In packing
the bit is known, so there the arithmetic stays.

**Deciding took a fifth of the time.** Of 2,222 ms of packing, 451 went into trials that choose how to code the data. Times vary by half when other programs run, so from here on
instructions were counted, which hardly vary. Several trials had a known outcome, or none that mattered:

- `jena.csv` was coded as text on four small windows, then on 64 KB, then as a table on 64 and 128 KB with two separators, and then analyzed from the start although the table had won.
  Now two windows and 32 KB do, only the better separator goes on, and the winner is coded at once. The 32 KB choose no worse than 64: over 41 files where it is close, they lose 0.23% against 0.63%.
- `reymont` holds differences of numbers, stored as bytes that no text has, so it wasn't taken for text any more, and all four lists were tried.
- One window settles it for `mozilla` and `ooffice` where the predictor is far ahead, and for `webster` where it is not near.
- Text up to 64 KB was coded in every way in full. Tokens and tables only win there where more than one byte in seven is a digit, and the other ways only where lines are wrapped.
  Without the rest, packing short text is about twice as fast, for 0.2% more bytes.

That is 2.8% of all instructions. Of the 163 files in development three got larger, by 0.3%, 2% and 4%. All others kept their size, and so did all of the 101 new ones.

What failed: dropping a plan that is far behind after the first of three windows. Where a window holds only zeros, 20 bytes against 30 look like a clear lead, and firmware grew by up to 40%. With a limit in bytes
as well it was still up to 7%, and all of it saved only 2% of the instructions. Trusting shorter matches (0.1% to 0.3% faster, up to 0.5% larger) and choosing tables by how fast they still learn (it doesn't foretell the
end) failed too.

| | published (cfc401f) | now |
|---|---:|---:|
| the 101 files, bytes | 18,896,788 | 17,782,990 (-5.9%) |
| against paq8px on 100 of them | +14.7% | +8.0% |
| logs, tables as text, code, programs against paq8px | +42%, +50%, +28%, +36% | +14%, +26%, +16%, +24% |
| files that got larger | | none |
| the 25 datasets, bytes | 4,978,251 | 4,921,223 (-1.1%) |
| instructions to pack the 25 | 28.0 billion | 31.0 billion (+10.6%) |
| packing them on 16 threads, by turns, machine overloaded by other programs | 47.2 MB/s | 44.3 MB/s |
| unpacking them | 47.8 MB/s | 47.6 MB/s |

Packing is still about 6% to 10% slower than before. Most of that is the predictor at work in `mozilla` and `samba`, which it makes 20% and 24% smaller.

**Where contexts change, in sorted data.** Rows are sorted by the text that follows, so from the counts alone the decoder could know which character each row begins with, and in part how many rows
share the next ones too. Neither bsc nor this engine uses that. The most it could give was measured on 8 texts, by telling the coder the truth: the first character saves 0.06%, the distance to the
next change of 2, 3 or 4 characters 0.04%, 0.10% and 0.21%, and the last three with the first character together 0.23%. The recent ranks and runs say nearly all of it already, so it wasn't built.

What did not help: starting weights learned for each list (0.1%); a third dimension for the tables in a color profile, or likeness at more
than 8 KB, two guesses about the file that is furthest behind (+66%) that measuring refuted; asking the first question more or less often.

### Pictures by the value, not by the bit

The old picture coder coded what was left of one prediction, a yes or no at a time. The new one ([fast/pixel.h](fast/pixel.h)) has four experts, each with a prediction and
a measure of how far off it has been nearby: the fitted plane of 39 neighbours, that with what a second predictor learns from pixel to pixel, the median, and the plain gradient. Each gives a bell curve
with heavy tails (a t-distribution with 2 degrees of freedom, whose sum has a closed form), so all four can be asked for any range of values, and a pixel takes a step of 16 ways for each 4 bits.

Eleven pictures from other sources (aerial and satellite photos, textures, written characters, small photos in one file) take 6.1% less, at the same speed. The four among the 25 datasets take 0.7% to 1.6% less.

**A number too small to see cost a third of the time.** The coder needed 710 cycles a pixel where its instructions suggested 480. Three explanations were tested and were wrong (a jump guessed wrong, a load
that waits for a store, a value read back too soon). What found it was leaving out each write in turn: the shares of experts that are never right shrank by a constant factor until they were
denormal, and the processor handles each operation on such a number by restarting its pipeline. Each share now keeps at least 0.002, which costs no bytes.

**Bands go on from a common start.** With several threads a picture is cut into bands. Each used to start with nothing learned, and a small picture grew by up to 13%. Now a
first band of 1/32 of the rows is coded alone, and the others start with a copy of what it learned, though not with its last rows: those are far from theirs, and taking them over made most pictures larger.

**Which picture?** Small windows hold only a few rows of a wide picture. Its first row has nothing above it, so the trials left it out, and never counted it. A wave stored as angles came out at 9,552
bytes instead of 6,540 for that. It counts once now, and data of up to 256 KB whose plans come close is coded in full by each.

### One file on many threads

The rates above are for many inputs at once. **One large file ran mostly on one thread, at 3 to 16 MB/s**, on any number of threads, because the predictors for text, records and last bytes go through the data in order.
That was true of all versions so far, and it had not been written down here. On 13 whole files (Silesia and a weather table, 254 MB) with 12 threads:

| | bytes | pack | unpack |
|---|---:|---:|---:|
| in one part | 36,371,628 | 17 MB/s | 19 MB/s |
| in parts, each with a copy of the predictor after the first | 36,781,504 | 39 MB/s | 57 MB/s |

From 2 MB on, the first sixteenth (256 KB to 2 MB) is coded alone. All other parts start from a copy of the predictor as it is then, as if their bytes came right after. So each has learned the language, the column
widths and the weights, and misses only what is special to the parts in between. That costs 1.1% in total, most for `xml` (9.8%), whose sections repeat each other from far away. On one thread there is one part.
The number of parts is in the stream, so any number of threads can unpack it.

**What the parts are told of each other** ([told.h](fast/told.h)). Measured later on archives, the price was much higher than on these 13 files: with 16 threads they took 2% to 28% more than with one. What comes again in another part had to be learned anew there.
But the packer has all of the data. So it now looks for stretches of 32 bytes or more that another part has too, and says before each 4 KB of a part: "from here on it goes on as from there". The predictor takes that as its match, as if it had found it by itself.

- **Only places that are nearer to the start of their part are named,** by at least 4 KB. So the part that is the farthest behind never has to wait for another one, and any number of threads can restore the file, even one by turns. The packer doesn't wait at all.
- **Eleven blocks of archives with 16 threads: 5.6% smaller.** Packing them takes 3% to 7% less time, and restoring up to 13% less, since bytes with a long match need less work. On one thread nothing changes.
- **A table that all parts fill together was better and slower.** In rounds, each part could see what all others had up to the round before. That made files another 1% smaller, but restoring took 40% to 50% longer, as every thread waits for the slowest in each round.
- **Often is better than cheap.** Told once for each 16 KB, a table of 9 MB that came five times took 1.42 MB instead of 0.60, because its repeats were nearer to each other than that.
- The first part, from which all others start, is 512 KB at most now. All other settings of the search are flat: none moved the sizes by more than 0.3%.

**Long data is chosen by where it is heading.** Sorting gains more with length than the predictor does, and windows don't show it: `nci` was given to the predictor, and took 31% more than by sorting. For data over 8 MB,
both now code a 128th and a 32nd of it, and the step between these is carried on for the doublings that are left. For `nci` this predicts 1.04 for the predictor against sorting, which is what the whole file gives.

What did not help: finding long repeats first and coding them apart (at most 1%, and nothing without parts); tables four times as large for large files (1% to 2% smaller, 5% to 20% slower).
And sorting on 16 threads on a machine that is busy took 4 to 8 times as long as on 8, as all threads wait for the slowest at each step. It uses 8 at most now.

### A fit that a few odd rows can't spoil

The weights that predict a column of numbers from the others come from least squares over 4,096 rows, and one odd row can spoil them: a table with one row cut short came out 22% larger, as that row's numbers
stood in the wrong columns. Squares count the largest misses most. So where the misses have heavy tails (the logarithm of their mean square lies more than 1.4 bits above the mean of their logarithms; it is 0.9
for a bell curve), the fit is done again twice, with each row weighed by 1 / (1 + (miss / typical miss)^2), as robust statistics does. It is kept if the logarithms of the misses add up to less.

| | before | after |
|---|---:|---:|
| weather-14ch | 106,595 | 105,782 |
| jena.csv, without the search for where rows begin, which cost time for nothing in tables from text | 72,280 | 59,220 |
| ecg-200 | 359,538 | 358,577 |

For pictures the same gave 0.05%, so it isn't used there.

**Two ways of coding a table that come close** (within 5% on a part) are now compared on all of it, up to 1 MB. One table of shuttle sensors was 10.7% larger for being judged by its first 128 KB.

Not worth it: choosing among the lists for binary data on smaller samples, or with less in doubt (3% fewer instructions on binary files and 0.005% more bytes, but 21% more on one test's wide table); and searching
for rules between columns in two steps, or their degree on fewer rows (at most 0.5% fewer instructions, and up to 15% more bytes on 6 of 99 made-up tables that follow physical laws).

### Files of any size, in 2 GB of memory

Until now a file was packed and restored as a whole, in memory. So the memory for restoring grew with the file, and **above 2 GiB a file could be packed that nobody could restore**: places in the data have 31 bits, and nothing checked that.
Now whoever has the disk space for a file can restore it, and 2 GB of memory are enough (`blocks.h`, `room.h`).

- **A file is cut into blocks of 32 MiB**, each packed by itself, with its own checksum. A file below 48 MiB stays one piece, as before.
- **Every path has a limit.** Packed streams unpack to many times their size, so no more than 192 MiB of them are opened for a block. Pictures of more than about 250 megapixels are left as they are. Columns of numbers are restored part by part.
  On files of 100 MB made from each of the 25 datasets, and coded in one block, nothing took more than about six times the block.
- **The packer notes for each block how much memory restoring takes**, and as many are restored at once as there is room for. Threads that are left over work within the blocks.
- **It can be packed into parts** (`fast c FILE PACKED 700M` gives `PACKED.001`, `PACKED.002` and so on). They are plain slices, so joined they are the packed file. A missing, damaged or swapped part is reported, and then nothing is written.

A file of 6,088,559,367 bytes, packed into five parts of 200 MiB, came back exactly under a hard limit of 2 GB, with 878 MiB at the most on 16 threads and 577 on two. So did 36 files of 3 to 201 MB; the most was 1.3 GiB.

How large should a block be? Nine files, 1.4 GB, in bytes:

| 8 MiB | 16 MiB | 32 MiB | 64 MiB |
|---:|---:|---:|---:|
| 236,795,661 | 236,994,947 | 237,115,004 | 243,666,184 |

The totals hide that large archives don't care, or do better in small blocks, as each is coded in the way that suits it, while one long table or text wants large ones: `nci` is 27% larger in blocks of 8 MiB, and 7% in blocks of 16.

**A block may begin in the middle of a packed stream.** Of a large `.tar.gz`, all but the first do. Such a stream goes on to copy from the 32 KB of text before it, which the block doesn't have. But the packer has the whole file: it follows the stream from where it starts, which is
much faster than packing, and puts the 32 KB into the block. The rest is then a stream as any other (`middle.h`). If they can't be known, as when somebody packs the second half of an archive alone, a text is made up in which nothing repeats: it is wrong,
but equally wrong on the way back.

| In blocks of 5 MB | Stored as it is | With a text made up | With the true one | In one piece |
|---|---:|---:|---:|---:|
| `web.gz`, a dictionary | 12,047,906 | 7,127,351 | 6,146,983 | 5,923,042 |
| `docs9.gz`, manuals | 12,352,899 | 5,510,756 | 5,454,561 | 5,400,787 |

### Two choices that went wrong on large data

Measuring block sizes showed blocks that took up to 63% more than their two halves. Both reasons had been there before, for every file of 8 MB or more:

- **A step was carried on too far.** For [long data](#one-file-on-many-threads) sorting and the predictor each code a 128th and a 32nd of it, and the step between them was carried on for five doublings. But the two samples lay in different places, so
  what differed was often the data and not the length. For one block it foretold 0.16 where 1.48 was true. Now two windows of a 96th are compared with their own quarters, and 0.4 of the step is taken for each doubling. Over 74 blocks of 16 MB, where both ways were coded in
  full to know, the old rule lost 7.4% to the right choices and this one 0.04%, for the same work. All variants near it do as well.
- **Two samples decided for 27 MB** whether data is made of rows of bits. Now it is one for every 2 MB, up to 16. That block went from 7,128,941 bytes to 3,962,140.

Five large archives (1 GB) are 6.0% smaller by the first alone, and take as long as before. A third was found with these: a whole packed stream could be taken for one [cut into pieces](#pictures-inside-packed-streams), of which only half was then opened.

What is left: some blocks still take 5% to 13% more than their halves, because one way of coding has to serve data of several kinds.

### A choice that is checked afterwards

Trials choose by small windows, and windows can lie where the data isn't typical. A picture of 300 KB with 700 KB of something else behind it was coded as a picture altogether: in 30 of 108 made-up files, which then took 3.1 to 3.8 times as much as they had to. It
also happened to real data. A megabyte of `pictures.tar` took 389,413 bytes, and one block of 8 MB of a Linux kernel 2,459,582. The version before the [rule for long data](#two-choices-that-went-wrong-on-large-data) had packed that block to 1,562,228, so that rule had made it 57% larger.

More or larger windows cost time on all data. But a wrong choice shows once everything is packed: it takes more than the windows had promised. So now the packer compares the two. If the data took at least 0.8 of what one could expect from a bad choice, and isn't close to noise,
eight other windows are coded by last bytes, and only if they do better, all of it is (`last_after_all`). That repairs both cases (54,159 and 1,562,228 bytes) and all 30 of the made-up ones. On 400 random pieces of system files one got smaller and none larger.
Of the 101 new files, which were only scored, one changed: `paper.pdf` went from 282,831 bytes to 235,470 (-17%).

It has a price. On the 25 datasets packing takes 2.5% more instructions, all on five files of pictures and numbers where the check finds nothing (10% to 21% there), and on 90 random pieces 0.45%. Restoring takes the same. A sharper condition wouldn't help: the real cases begin at 0.84 of what was promised,
and the needless ones go up to 1.06.

### Where opening has to stop

No more than 192 MiB of packed streams are [opened for a block](#files-of-any-size-in-2-gb-of-memory). A block that holds more used to be opened up to there, and the rest of it stayed packed. Now the block is cut at the stream that no longer fits, and what follows is packed as a piece of its own,
with room of its own (`pieces.h`). The pieces are restored one after the other, so the limit on memory holds. One block of an archive of manuals went from 16,298,068 bytes to 14,724,308 (-9.7%), in the same time.

### Three ideas for large data that didn't pay

- **Cutting blocks in the middle.** Over 210 blocks that could be halved, neither a change in the pairs of bytes nor different choices for the two halves told where a cut pays. Always halving costs 0.4%. The best cuts, known only after trying all, would save 2.3%, and most of that came from
  the two faults above. Cuts at the right place do pay: see [where a program is cut](#where-a-program-is-cut-and-what-stands-before-an-address).
- **Another rule for sorting or last bytes.** On 154 cases from 13 files the present rule loses 0.02% to always choosing right. Last bytes everywhere would be 0.2% to 0.5% smaller, but take four times as long to restore.
- **A better trial for codes for words.** Coding windows by last bytes made 9 of 371 pieces smaller and 11 larger: 0.06% smaller in total, for 1.07% more work.

### Whole files, not slices

The benchmark holds the first MiB of each file or less, as paq8px takes a minute per MiB. On the whole files the comparison is a different one. paq8px -8 (one thread, 17 to 25 KB/s) against ours on 12 threads:

| File | What it is | MB | Ours | bsc | paq8px -8 | Ours against paq8px |
|---|---|---:|---:|---:|---:|---:|
| sao | a star catalog | 7.3 | 2,067,085 | 4,679,764 | 3,726,975 | -44.5% |
| jena_climate.csv | weather, CSV | 43.2 | 2,589,419 | 8,948,154 | 3,375,034 | -23.3% |
| mr | MRI pictures | 10.0 | 1,507,070 | 2,206,012 | 1,819,380 | -17.2% |
| osdb | a database table | 10.1 | 1,796,898 | 2,224,780 | 2,008,025 | -10.5% |
| x-ray | an X-ray picture | 8.5 | 3,451,553 | 3,756,584 | 3,530,580 | -2.2% |
| dickens | English prose | 10.2 | 2,044,593 | 2,259,134 | 1,889,651 | +8.2% |
| reymont | a Polish book in PDF | 6.6 | 828,879 | 982,364 | 716,142 | +15.7% |
| nci | chemical tables, text | 33.6 | 877,915 | 1,210,336 | 720,985 | +21.8% |
| webster | a dictionary, HTML | 41.5 | 5,997,396 | 6,448,532 | 4,586,384 | +30.8% |
| ooffice | a Windows DLL | 6.2 | 1,694,338 | 2,559,108 | 1,259,389 | +34.5% |
| xml | XML files in a tar | 5.3 | 322,843 | 393,180 | 246,322 | +31.1% |
| samba | source code in a tar | 21.6 | 2,222,943 | 3,909,928 | 1,597,129 | +39.2% |
| mozilla | programs in a tar, for a DEC Alpha | 51.2 | 9,136,150 | 15,907,194 | 6,365,579 | +43.5% |
| **All** | | 255 | **34,537,082** | 55,485,070 | 31,841,575 | **+8.5%** |

With one thread for each file ours take 34,317,693 bytes, +7.8%.

`samba` was 1.8% smaller in commit f19f364 than in the one after it, with 12 threads (it is smaller than either now): the lists of contexts for what isn't text were learned anew since, and suit the coded
parts of its zipped files less. With one thread it is 0.2%. The same lists made `mozilla` 2.1% and `xml` 3.7% smaller.

**The 100 MB/s don't hold for one large file.** They are for many files at once, one on each core. One file of 5 to 51 MB is packed at 19 to 79 MB/s with 16 threads and restored at 30 to 275 (bca3825, on a quiet machine).
The published version codes it at 3 to 16 MB/s, on one thread; now data over 2 MB is coded in parts, each with a predictor of its own, which costs up to 4% in size, and 10% for `xml`.

**Where it loses, it loses more the longer the file is**: against paq8px, samba goes from +25% on its first MiB to +38% on 4 MiB and +59% on all 21.6 MB, and mozilla from +29% to +39% and +60% (+49% since it is coded [backward](#from-the-end-to-the-start)). About 90% of the
output there are bytes that no earlier match foretells, at 3.3 bits each. paq8px mixes hundreds of contexts for them, at 0.02 MB/s. Ours has 12, and 32 would save about 10% at three times the cost.

**Larger tables for long data.** The byte predictor kept at most 2^15 slots of counters for each context and 2^16 last bytes, which suits a file of 1 MB and the cache. Programs of 20 MB fill them many times over.

| Tables | mozilla, first MiB | samba and mozilla, whole | 214 development files, most of 1 MB | Packing | Unpacking, 12 threads |
|---|---:|---:|---:|---:|---:|
| twice as large | -0.8% | -1.3% | -0.2% | as fast | 4% to 12% slower |
| four times | -1.3% | -2.1% | -0.3% | as fast | 13% to 21% slower |

On one thread the slowdown is at most 7% and 13%. Twice as large is used from 2 MB on. Below that nothing changes: small files run by the dozen, share one cache, and gain the least.

**Similar pieces together.** An archive holds files of different kinds, and the predictor has to learn again wherever the kind changes. So the data was cut into pieces of 32 KB, and each piece was put into the group whose statistics of byte pairs
take the fewest bits for it. Nothing of this is in the engine yet. Two groups, at the same number of threads (1, 4 and 12) as the file it is compared with:

| | mozilla | ooffice | samba |
|---|---:|---:|---:|
| The groups one after the other, as one stream | -1.3%, -1.8%, -2.6% | none | -0.7%, -0.5%, -0.5% |
| Each group a stream of its own, on threads of its own | -2.6%, -2.4%, -2.8%, and up to 1.5 times as fast | +0.2%, +0.4%, +0.7% | +2.9%, +3.1%, +3.4% |

More groups did worse. On the development files of 1 MiB at most, choosing the best of four ways for each file with hindsight saves 0.26% in all, nearly all of that in one file. (A first comparison said -4.5% for mozilla: the groups had run on 4 threads and
the file on 12, and more threads cut long data into more parts, which costs up to 3.5%.)

### A table that looked like a picture

One of the 101 new files got a third larger with these changes, from 696,196 to 927,339 bytes: taxi.parquet, whose packed columns are opened and then coded together. In the short windows of the trials a picture
of 17 pixels in a row came out 4% ahead of sorting, and on all of it 45% behind the predictor by last bytes, which knows more the more it has seen. Numbers and records were compared with that predictor once more on two
other windows, and pictures weren't. Now they are if their rows are short enough to be a table's. On 214 development files that changes one, which gets 1.3% smaller, and true pictures stay pictures (the predictor takes
1.8% to 19.5% more there). The file comes to 646,934 bytes. As it led to this rule, it no longer counts as unseen.

### What the smaller files cost in packing time

The changes since the published version (commit cfc401f) made the 214 development files 7.8% smaller, and packing took 26% more processor cycles. Half of that is the byte predictor, which more files get, and which is what makes them
smaller. The other half was trying things out and throwing them away. What was cut, on the development files:

| Cut | Instructions, packing | Size |
|---|---:|---:|
| What a trial coded in full is kept, and not coded once more; ways for text that are far behind after one window aren't tried on others; what isn't text isn't compared with sorting, which never won | about -4% | +0.001% |
| The second round of trials takes at most a sixth of the data | -0.5% | none |
| The first windows for text are 5 KB and not 8, those of the first round 2.5 KB and not 4 | -3.5% | +0.002% |
| Rules between columns that were found on a part of a table are only fitted again on all of it, if the part was at least an eighth | -0.1%; -14% for jena.csv | +0.001%; +0.45% for jena.csv |

Together: 8.1% fewer instructions for 0.004% more bytes. On the 25 datasets it is only 0.5%, since few of them are text. So packing still takes more time than in the published version, as the README's table of speeds shows.

What didn't pay:

- One decision for the next eight bytes of a long match, in the byte predictor. A match that goes on costs 130 to 190 cycles a byte, and is 57% to 70% of nci and of a database dump, so it looked like a third of the time. The dump was unpacked 9%
  faster for 0.3% more bytes, but over 78 texts nothing was faster and files got 0.06% to 0.7% larger. An older predictor had shown the same.
- Smaller windows still: 2 KB in the first round made one raster 5% larger, 24 KB instead of 32 for tokens made tables of numbers up to 51% larger, and 8 KB in the second round one weather record 22%.
- Telling from windows that the byte predictor will hardly gain. On 128 KB of nci it takes a third less than sorting, and on all of it 5% less. Other files with the same windows end up a third or more smaller, so no rule told them apart.
- A narrower search for sound: 2% to 4% faster for 0.1% to 0.9% more bytes.
- Reusing the rules between columns from any part, however small. On the 1 MiB slice of jena.csv that cost 0.45%. On all 43 MB, where 224 KB had been looked at, it cost 5.6%, and only the comparison on whole files showed it.
- Keeping only the two best of the five lists of contexts after the first 4 KB. On 55 files the right one was always among them, and it saved 1.5%. Then a test with made-up tables of 255 and 256 bytes a row came out 21% larger: the right list was third there, 1.35%
  behind. The test's limit had been set for another reason, and 214 development files hadn't shown the fault. Since then, a change to the search is also compared on all 152 test cases, which cover shapes that no file here has.

Both of the last two looked harmless on the 214 development files. So a change to the search now has to pass the test cases and the whole files too.

Two mistakes of measuring are worth keeping in mind. A script that left the output of the version before in place hid that a new version crashed on five files, and counted the crashes as time saved. And several `perf record` at once can record nothing at all
without saying so.

**Where the search time is now.** Of 11,850 million cycles that packing the 25 datasets takes, 4,050 aren't needed for unpacking. The largest items:

| | Million cycles | |
|---|---:|---|
| The frames in two sound clips | 780 | Every step is needed. Two that did more than they had to are gone: 5% less for both files, with the same bytes |
| Sorting | 590 | Half of it is the sort whose result is kept, which takes longer than undoing it |
| `kennedy.xls`, coded a second way that loses | 260 | It could stop early, but files where that way wins look the same halfway through (0.55 of the rival's size against 0.56). A stop that spares them saves a quarter of it |
| The hidden colors of two photos | 160 | Both are packed with them |

About a third of the search is in items of less than 0.1% of the packing time each, and in the parts that every file goes through no line takes more than 0.7%. So there is no large cut left that costs nothing. The kernel takes 4% of the time, as in the version before.

**Counted once more, with what was added since.** Processor cycles for the 25 datasets, one thread, the least of seven rounds with the builds taking turns:

| Build | Packing | Unpacking | Bytes |
|---|---:|---:|---:|
| commit cfc401f | 9,373 M | 7,252 M | 4,978,251 |
| commit f19f364 | 11,345 M (+21%) | 7,479 M (+3%) | 4,904,325 |
| this version | 11,578 M (+24%) | 7,535 M (+4%) | 4,896,157 |

`mozilla` alone has a third of the increase, for 13% fewer bytes. The byte predictor takes 30% of all packing, and 86% of its time is needed for unpacking too: races and
windows take the rest. The tries are thus not what costs, but the predictor itself, wherever it replaces sorting.

**On 29 December 2026, against commit 33a82ec.** Both builds took turns on a quiet machine, over the 25 datasets and the 101 new files together:

| MB/s | 33a82ec | this version |
|---|---:|---:|
| Packing, 16 threads | 59.9 | 51.0 |
| Restoring, 16 threads | 95.5 | 91.7 |
| Packing, one thread | 6.5 | 5.6 |
| Restoring, one thread | 9.7 | 9.2 |

These 126 files got only 0.5% smaller for it. The 158 files of other kinds, for which the new ways were made, got 6.3% smaller on average (their first 600 KB), for 8% more instructions. We had only counted those until the day of
publishing, and expected too little of a loss. So the speeds of all 126 files now belong to the checks of every version, and not only to its README.

A bit more than half of the additional time is the byte predictor with its new contexts for numbers and for what came after the same values, and the lists for pictures. The rest is looking for things. These can be cut:

- Photos take up to 40% more instructions for the same bytes, since a few windows are coded with the lists for drawn pictures, and with a usual list to compare. Where the first is far behind what the photo took already, the second isn't needed.
- `flask.tar` alone, a source tree with zipped pictures in it, has a third of all additional instructions. Its pictures are packed as a film of one frame as well, which loses by 1%.
- Scanned pages are looked for wherever text ends, and films at any place. Both could be asked for less often.

### One better list for text, and what the lead of paq8px is made of

Binary data has four lists of contexts in the byte predictor, and all text shares one. The same kind of search as for the binary lists was run on 59 streams of code, logs, tables, JSON and markup, every other one kept out. Sizes against the list
in use until then, on the streams kept out:

| | mean | bytes |
|---|---:|---:|
| the best single list | -0.8% | -0.8% |
| three lists, the best one for each stream | -1.2% | -1.4% |
| four lists | -1.2% | -1.6% |
| three lists, chosen by a trial of 4 KB for each | -0.4% to -0.6% | |

A short trial shows how a list starts and not how it goes on, so choosing loses half of the gain and takes time. The single list is free, and the engine has it now: 0.46% smaller over 78 development texts at the same speed. New in it are
the whole field above, the last four signs that are neither letters nor digits, and two bytes of the line above. The column no longer selects weights; the field and the place in it do.

Two more changes came with it. For binary data the weights now learn at 0.016 instead of 0.006: 0.25% smaller on 98 binary files, and 0.7% for mozilla, on which nothing was tuned. And a trial whose rival's size is known stops as soon as it
has written more than that, which can't change what is chosen. It saves little, 9% of the packing time for kennedy.xls and 0.5% over the 25 datasets, since the rivals are mostly close.

Long data is coded in parts, one for each thread, and each part more takes some 50 bytes. That showed on a log of 2.2 MB that packs to 2.8 KB: 16 threads made it 14% larger than one. So the first part now tells how many parts the data bears, at least two after the
first. The log is 3% larger than with one thread, and takes 160 ms instead of 120. None of the real files that we have is affected.

**No single idea carries the lead of paq8px.** On three binaries that it packs 28% to 29% smaller (RxJava's classes, a type library, an SQLite database), its predictors were switched off one at a time. None costs it more than 2.6%. By the cost of each byte, its
lead lies everywhere: on numbers, on names, and where a context has just failed. It also grows as a file goes on, from 1.13 to 1.28 times its size over the sixths of a JSON file. That looked like counters that forget too soon, but it isn't
that:

| Tried | Size |
|---|---:|
| Counters rounded by a changing threshold, as pictures are dithered, so that 12 bits can move by less than a step | -0.02% to -0.03% |
| Asking "is it this byte?" from 50% on instead of 70%, which saves the spelling: 12 programs and 8 source files | +0.8% and +1.9% for 4% to 5% fewer cycles; from 80% on -0.3% and -0.6% for 3% more |
| One more input for that question, five ways: which contexts agree and which had the byte before, the last one or two bytes with it, or both | -0.16% to +0.22%, and up to 4% more cycles |
| The same with a slower last rate, 1/40 or 1/60 instead of 1/28 | +0.0% to +0.25% |
| Eight times as much room in the tables, which wouldn't fit the cache | -0.4% to -1.0% |
| New counters that start from the counters of a shorter context | 0.0% to +1.3% |
| Counters of the short contexts that expect the matched byte from the start | -0.1% |
| The next step of a number (twice the last byte less the one before) as a context's second guess, for each context and list | -0.1% to +0.1% |
| A new search for the four binary lists, with more features and what selects the weights | -0.3% to -0.4% on its own files, 0.0% to +0.2% on those kept out |

If every weight began where it ends on the same file, text would be 2.3% to 2.9% smaller, and if all but the hashed tables did, 9% to 11%. Those are bounds that no choice of starting values can reach, since they know the file.

**Order of the pieces, once more.** The two groups of similar pieces from "Whole files, not slices" were tried inside the byte predictor on five archives of this system's files. With 8 threads they are 0.3% smaller on average (from -1.3% to +0.2%), with one thread not at all. So most of what was
seen for mozilla came from other paths taken along the way. A first part made of pieces from all over the data, from which all threads go on, was between 1.2% larger and 0.5% smaller. Neither is in the engine. Threads cost these archives 1% to
7% in size.

### Two faults found by the build with memory checks, before they were published

- The vector code stored 32 bytes to an address that the compiler may align to 16 only. It is aligned now.
- A probability mass could get slightly below zero from rounding, and then wrapped around as a whole number. Each has a floor now.

### Four lists again, with a memory for rows

The lists for binary data were learned anew, four of them, with three new kinds of context:

- **The row length at every byte.** The packer sent the record length for each 4 KB. Now both sides follow it as they go: 64 counters say how often a byte has equalled the one
  1 to 64 places back, each fading, and the best is the length until another is clearly better.
- **Entries kept as differences.** For some contexts the byte that followed last time is kept as a difference to the byte a row above, so a counter that goes up by one is foretold at its next value, which has never been seen.
- **The carry**: whether the lower byte of a number has just wrapped, so the byte that comes should be one more than above.

The 61 binary files take 0.85% less, files of timestamps 10%, a type library 12%. Unpacking takes 5% to 8% more instructions for them.

### From the end to the start

Most formats store numbers with the lowest byte first. That byte is the hardest to foretell, and the ones after it, which are easier, come when they can no longer help with it. The same holds for instructions
of 4 bytes, as ARM has them: what an instruction does is in its last byte. Coded from the end of the file to its start, the telling byte comes first. That needs no change to the predictor, and unpacking only has to turn the
bytes round. With the best list for each direction:

| | 98 development files | 190 other binary files |
|---|---:|---:|
| all of them backward | +2.4% | |
| the better direction for each | -0.49% | -0.58% |
| words of 2 bytes turned, the file forward | -0.25% | -0.54% |
| words of 4 bytes turned | -0.14% | -0.18% |
| both directions, and words of 2 turned | -0.56% | -0.77% |

Text always loses by it, 16% on average. Starting weights that were learned backward are no better than those that were learned forward (0.01%), so there are none.

**The choice had to cost nothing.** Trying the direction after the list took 3% of the packing time. Now all nine ways (five lists, four of them also backward) code the same 4 pieces of 1 KB side by side, and those that come close then all
16 pieces. Whoever is too far behind drops out on the way: after 2 KB by 3%, after 4 KB by 2%, after 8 of the 16 KB by 1%. Backward goes on only with its best list, and only while that leads all forward ones.
The 25 datasets take as long as before, and the 98 binary files, of 420 KB on average, 1% more instructions.

| | Smaller by | |
|---|---:|---|
| 98 development files | 0.40% | the largest loss is 2.3% |
| 190 other binary files | 0.50% | the largest loss is 5.6% |
| The 101 new files | 0.26% | `jq` for ARM 6.7%, `busybox` for ARM 5.0%, `helmet.bin` 3.5%; `paper.pdf` is 1.5% larger |
| The 25 datasets | 0.00% | |
| 13 whole files, 12 threads | 1.75% | `mozilla`, programs for a DEC Alpha, 6.2%; its first MiB showed nothing |

**One pass was cheaper, and wrong.** In a first version nobody started anew for the second stage: all coded the 4 pieces and went on with the other 12. That took 2% fewer instructions, and 288 development files were as small. But the made-up tables
with 255 and 256 bytes a row, which had caught a cheaper search once before, came out 21% larger. The list for tables finds one row length for each 4 KB, so it needs neighboring pieces side by side, and the 4 pieces come from far apart.

What didn't add to it: keeping freed tables for reuse (no faster: the C library does so already), and splitting `mozilla` into groups of similar pieces, each with its own direction (1.6%, but `samba` 1.1% larger) or into text and the rest (at most
0.6%: only 5% to 7% of it is text).

**Two faults came up on the way.** In the first version of the race, data of up to 256 bytes was coded twice into the same output and didn't come back. The new test with all lists, both directions and 15 lengths showed that at once, before any commit.
The other one was older, and is in 4a816ae and before: a trial of numbers takes a quicker coder, but the threads that helped didn't know that it was a trial. So its size depended on which thread got the work, and **a file could be packed in two ways,
by chance**. Both came back right. It showed only when the choice became a close one: `oscillator-f64` took 759,544 or 803,376 bytes. Now all 578 files that serve as a check are packed the same each time on 4 threads.

### Four ideas for programs that didn't pay

Programs are the largest loss against paq8px on the new files (+21%). Six Java archives of this system show the same, 30% to 52% larger than paq8px's. Their headers and the notes that rebuild their compressed parts are small: 84% to 96% of
what they take is the class files, so it is the byte predictor that is behind there and no wrong path. All of this was measured on development files.

| Tried | Result |
|---|---|
| A list of contexts made for each file, from all those in the four binary lists | 1.2% smaller at the most on 24 files, after about 240 trials on all of the data. Chosen on 16, 32 or 64 KB: 0.6%, 0.9%, 1.0%, and still 240 trials. The fixed lists are close to the best |
| Starting from what was learned on other binaries: weights and the tables that aren't hashed | 0.7% on files of the same makers, 0.4% on 98 others. These tables would have to come with the engine. With the hashed tables as well, 0.2% larger in total |
| Another order of the bits in words of 4 bytes, since the fields of an instruction cut through bytes on many processors | See below |
| `mozilla` and `samba` in groups of similar pieces, each with its own direction | See [From the end to the start](#from-the-end-to-the-start) |

**The order of bits is worth something, but can't be found quickly.** 6,000 random moves of runs of bits, each judged by coding a piece of the file, were scored on another piece. Beyond turning the words round, that was 2% to 3% smaller for
Alpha code, 1% to 3% for MIPS and up to 5% for two other files. Instructions of 2 bytes gained nothing in 500 moves. A quick search has to go by statistics (what each byte costs after the best of four others). On 11 files the orders that it found were
worse than turning alone on all but one, and ten times as many moves made it no better.

### Distances inside words, stored as places

A call in a program says how far away the function is, so two calls of one function never look alike. With its own place added, the distance becomes the place that it leads to, which is the same in both. That is an old idea for x86, where the
distance is four whole bytes behind a byte that marks it, and `rel2abs.h` finds such fields by itself. Most other processors keep the distance in some of the bits of a word of 4 bytes, beside what the instruction does. `rel2abs.h` can't see those.

**[jumps.h](fast/jumps.h) finds them without being told of a processor.** It has 11 shapes: which bits of a word may hold a distance, in which order, and in what units. The other bits are the word's class. On 128 KB from eight places it counts, for each shape and class,
how often the distance was seen before, and how often distance + place was. A class counts if at least a third of its words are a gain that way, and a shape is taken if there is such a gain once in 1,000 bytes. Then the next shape is looked for in what came out,
up to four of them. No name, header or machine code is looked at, so the same search serves firmware of unknown make.

It was built on five programs (bash, gawk, nano, vim, lua) from Debian for eight processors, and on 288 binaries that were here already. None of the 101 new files were used.

| Files | Before | After | Change | Smaller | Larger |
|---|---:|---:|---:|---:|---:|
| 5 programs for PowerPC, 64 bits | 1,765,653 | 1,614,474 | -8.6% | 5 | 0 |
| RISC-V | 1,660,630 | 1,520,081 | -8.5% | 5 | 0 |
| ARM, 64 bits | 1,440,622 | 1,356,584 | -5.8% | 5 | 0 |
| ARM, two kinds | 2,668,218 | 2,539,859 | -4.8% | 10 | 0 |
| s390x | 1,467,854 | 1,404,688 | -4.3% | 5 | 0 |
| MIPS, two kinds | 2,642,003 | 2,604,707 | -1.4% | 10 | 0 |
| 288 development binaries | 16,283,115 | 16,173,129 | -0.68% | 51 | 0 |
| 768 development files and test cases, with those | 58,753,602 | 58,594,387 | -0.27% | 60 | 0 |
| 1,107 small files | 4,386,144 | 4,380,453 | -0.13% | 15 | 2 |
| 260 files of 64 to 400 KB from this system | 8,771,275 | 8,771,275 | 0 | 0 | 0 |

Of the 101 new files, which were only scored, three are programs with such words: BusyBox for PowerPC became 6.1% smaller, jq for macOS on ARM 5.6%, and BusyBox for ARM 5.0%.

- **s390x needed no bits at all**, only one more shape in `rel2abs.h`: 4 whole bytes that count in units of 2. Two shapes that no file had ever used made room for it.
- **Where the plan was "mixed contexts", the search was skipped at first**, and that is where much of the firmware is. It runs for bytes, sorting and mixed contexts now, but not for numbers or pictures, where it cost up to 12% more instructions and found nothing.
- **Counting repeats beat estimating bits.** A version that judged each class by the bits that it would save made 42 of the 98 files that it changed larger, one by 72%.
- **It cost 1.9% more instructions on the datasets at first, and 0.2% now**: each shape has its own code, and rarer shapes are tried only if a similar one gave a hint. On 98 binaries it is 1.1%, on small files 0.5%.
- **More shapes would pay on a few files**: jumps of 32-bit Thumb code (0.6% to 1.8% on 8 of them), Xtensa (0.8% to 3.1% on 5) and TriCore (2 files). They aren't in, since every shape costs time on every file.

**The first version lost data.** Words may overlap, and changing one can change what the word before it looks like. The words were changed from the start to the end and back in the same order, so an instruction pair of RISC-V could be taken on the way back that
wasn't on the way there. All 40 programs and 2,135 other files had come back whole. A test that puts every shape through random bytes found it at once. Now the places are added from the end to the start and taken away from the start to the end, so that each step sees
the bytes that it made. `forge.py` got a kind of data for this, `calls`, on which the first version loses 1 in 100 inputs, and the new one none.

### Where a program is cut, and what stands before an address

A program is code, tables, names and constants in one file, and each block got one predictor, one list of contexts and one set of marks for all of it. Two changes to the packer, none to the format, make 102 programs of this system smaller. None of them is among the files that
we score by.

| Programs | Bytes before | After | Change | Work for packing | For restoring | Smaller | Larger |
|---|---:|---:|---:|---:|---:|---:|---:|
| 40 of 0.15 to 1.3 MB | 3,691,234 | 3,632,882 | -1.6% | +1.1% | -0.8% | 37 | 1 |
| 40 of 1 to 3 MB | 12,160,108 | 11,932,995 | -1.9% | +1.7% | -1.0% | 35 | 3 |
| 16 of 3 to 12 MB | 22,600,111 | 21,685,828 | -4.0% | +3.8% | -2.0% | 16 | 0 |
| 6 of 12 to 45 MB | 22,651,852 | 22,092,791 | -2.5% | +4.2% | -1.4% | 6 | 0 |

Work is counted in instructions. On 193 smaller development files the change is -0.01%: eight got smaller, and two larger. One of those, a part of SQLite, takes 3.5% more, since the race between the lists of contexts then picks a worse one. On the 25 datasets the change is 0, and on the 101 new files -0.02%: three got smaller, none larger.

**Cuts** ([cuts.h](fast/cuts.h)). A block that isn't text may be cut once for every 3 MB, into pieces that are each packed like a block. What tells where:

- **How often each byte occurs on both sides.** For up to 256 stretches the bytes are counted once, and from the sums, what each part takes by its own counts is known for every cut. Which list of contexts or which plan is best on each side told nothing.
- **What is lost.** Strings that occur on both sides have to be learned twice. So for each string of 4 bytes, the stretch where it was seen last is kept, and a cut costs 8 bits for each string that it parts.
- **Strings are picked by what they are, not by where.** To look at every 4th place misses most repeats. To look at a quarter of all *strings*, by a hash, sees each repeat of those. Picked by place, one library was cut in the middle of what repeats, and took twice as much.
- **Sound and pictures aren't cut.** There the bytes change from place to place, but one predictor of numbers suits all. They are known by differences of neighbors that take less than the bytes.
- **A cut has to save 64 KB by the counts.** With a share of the block instead, a needed cut in a library of 41 MB was left out, which took 7% more.
- **On many threads there are fewer cuts.** Pieces are packed and restored one after the other, and in each, one thread alone begins. So on 8 threads a program of 6 MB took 40% longer in two pieces, for 1.2% in size. Now all cuts together
  may add a tenth to the time, by a simple estimate. On one thread they add nothing, and neither do they in a large archive, whose blocks have a thread each.

Cutting small programs too would save another 3.3%, but packing takes twice the work, since each piece needs its own search. Coded without a search, pieces of up to 128 KB take 9% more, and nearly nothing is left of the gain.

**Marks** ([rel2abs.h](fast/rel2abs.h)). To store a distance as a place, the packer has to know which bytes stand before distances. It counts how often fields repeat, and how often field + place does.

- **Here, too, the sample was the fault.** It was made of windows, and a function that is called three times from far apart was seen once in them. Now values are picked by a hash, from all of the data, and what is counted is how many *different* ones there are. That number varies less by chance than the number of repeats.
- **Two looks.** The first one goes over a part of the values for all shapes of fields. For the best shape, those bytes that could be marks are counted again, up to all of their fields. The first look alone missed some, which cost one program 1.8%.
- **Fields that lead far out of the data aren't counted.** Many bytes e8 in a program are no calls. What follows them looks random, and hid the calls: three programs took 7% to 8% more.
- **Chance has to be ruled out.** Of 256 bytes and 6 shapes, some always look a little like marks. A recording took 19% more, until the lead had to be four times what chance gives. That file is one of the 101 that are only scored; the rule was set on programs, and by what chance does.

The same change to [distances inside words](#distances-inside-words-stored-as-places) gained nothing: larger samples or more windows changed 40 programs for other processors by 0.01% to 0.03%.

### Records that follow from the last one

Where do the bits of a program go? On 13 programs of 0.2 to 1.6 MB, 78% go to the machine code, 9% to constants and strings, and 7% to two sections that say how to unwind the stack. Of those, three things can be worked out, and took 2.1% of the whole file:

| Field, in 13,808 records | Bits for each | What it follows from |
|---|---:|---|
| How far back the head of the list is | 11.3 | It grows by exactly the length of the last record |
| Where the function starts | 15.4 | Where the last one ended, rounded up to 16: exact for 82% |
| An index of all of them, sorted | 18.3 | The records themselves: exact in all 13 files |

**[links.h](fast/links.h) finds this without knowing the format.** It asks three questions:

1. **Do records lead to each other?** If a word is the length of what follows, the next record's place is known. A chain of 32 such steps doesn't happen by chance. All of them are found in one pass from the end of the data to the start, in either byte order, for about 1 ms
   per MB. From the start, a stray word that pointed into the middle of a chain hid its first half.
2. **How does each field follow from the last record?** A few ways are put to the vote: it grows or shrinks as the place does, it starts where the last one ended, as told by a size or by an end, and rounded up to some power of two. A way needs a third of the votes, and
   more than simple counting explains. Then only the difference is stored, mostly 0.
3. **Is there a table elsewhere that lists the same, sorted?** Two rows are looked for that differ by as much as two neighbours of the sorted list. Each row is then told by the one before it.

Rows of a fixed size work the same way, if each begins where the last one ended. Windows programs have such tables, and so have translations and some firmware.

| Files | Before | After | Change | Smaller | Larger |
|---|---:|---:|---:|---:|---:|
| 20 programs for ARM, PowerPC and RISC-V of 64 bits, and s390x | 5,895,827 | 5,759,147 | -2.32% | 20 | 0 |
| 20 for older ARM and MIPS, which have no such tables | 5,144,566 | 5,144,566 | 0 | 0 | 0 |
| 11 programs of this system (x86-64) | 3,004,166 | 2,947,581 | -1.88% | 11 | 0 |
| 22 Windows libraries | 2,802,620 | 2,775,740 | -0.96% | 18 | 0 |
| 260 files of 64 to 400 KB from this system, drawn at random | 8,771,275 | 8,701,005 | -0.80% | 54 | 3 |
| 1,107 small files | 4,380,453 | 4,377,544 | -0.07% | 11 | 1 |
| 768 development files and test cases | 58,594,387 | 58,583,849 | -0.02% | 26 | 1 |

It costs 0.09% more instructions on the datasets and 0.36% on 98 binaries. What was learned on the way:

- **Leaving out a begin made the end dearer**, since its high bytes had been told by the begin next to it. One library grew by 1.1% until ends were stored as sizes there. In the end it is 5.3% smaller.
- **Rows need a stricter vote than chains**, as nothing else speaks for them. In real tables the rule held for 63% to 100% of the rows, and in chance finds for 34% to 49%. The limit is 55%.
- **A smaller file can come out larger.** A translation (`mo1`) lost its two tables, and then sorting came close enough to the byte predictor for the engine to take the faster way: 2.7% larger. The other four grew by less than 0.5%.
- **On the 101 new files it gained nothing**: only three changed. jq for macOS is 53 bytes smaller, a font 50 bytes larger, and `jq-windows` 1.2% larger. That file wasn't looked into, as these files are only for scoring. Of 130 other Windows programs, 45 were smaller, by up to 3.1%, and four larger, by up to
  0.8%, 0.4% in total. In the two that grew most the records themselves took 11% to 16% less, but the quick race between the lists of contexts then took the second best one. With the best they would be 1% smaller than before.
- **Not covered**: lists at places that aren't a multiple of 4, and files that are nothing but such a table, where the numbers' predictor is chosen before.
- **The records also list every function that is ever called** (all of 52,561 calls in 11 programs), so a call could be coded as a number in that list. But calls take only 1.4% of a program, 6.5 bits each, as most go to
  functions that were called before. The first call of each takes 18 bits instead of the 10 that the list would need: 0.2% at the most, so it wasn't built.
- **What is left in these sections** is 88 bits a record that say which registers a function saves, and when. The code says the same, but only to someone who can read it.

### Two ideas for text that didn't pay

- **Contexts from nesting**: the line that a text is indented under, the name before a bracket and which argument this is, the tag around it, the first word of the line, the key. 18 of them were tried in each of 12 places on 76 texts. The best swap was 0.02% larger. What
  they know, the contexts of the last few words know already.
- **Rates that cool with the use of each set of weights**, not with the position in the file: 0.2% smaller on texts at the best, for 1% to 2% more time.

### Text that says less than it shows

Some text is a longer way to write something shorter. Two steps undo that before anything else is tried, and put it back after decoding. Neither looks at a name, a header or a keyword, so they work the same in JSON, a style sheet or a program.

**[decimals.h](fast/decimals.h): digits that say nothing.** A program that holds 0.1 in 32 bits and prints it with 17 digits writes `0.10000000149011612`. All digits but the first follow from the way it was printed. If most numbers of a text are the shortest or a fixed
form of a float, they are stored with the fewest digits that lead to the same float, and one number says which form it was: 32 or 64 bits, and shortest, 8 to 17 digits, or 1 to 22 places. Sums leave numbers like `0.30000000000000004`, which are one or a few
steps beside a short one. Those get a mark that says how many. All of it is done in whole numbers, so that every machine prints the same digits.

**[spelled.h](fast/spelled.h): bytes spelled out in letters, and letters spelled out in bytes.** A font in a style sheet, a certificate or a firmware image in C code is binary data in base64 or hexadecimal digits. The predictor sees letters, and a repeat inside is only seen
again if it falls on the same letters. The bytes are taken out and coded as what they are, with their own choice of a path. Text of 16 bits a character is the same thing the other way round, and is written in UTF-8.

| Files | Before | After | Change | Smaller | Larger |
|---|---:|---:|---:|---:|---:|
| 326 files of this system in which bytes are spelled out | 22,739,926 | 21,818,167 | -4.1% | 160 | 2 |
| 832 Windows programs and libraries | 31,589,964 | 31,335,368 | -0.81% | 84 | 15 |
| 11 texts in UTF-16, made from development texts | 833,072 | 667,092 | -19.9% | 9 | 0 |
| 3 files with needless digits | 322,275 | 283,635 | -12.0% | 3 | 0 |
| 768 development files and test cases | 58,583,849 | 58,539,096 | -0.08% | 8 | 2 |
| 1,107 small files | 4,377,544 | 4,372,887 | -0.11% | 17 | 0 |
| 260 files of 64 to 400 KB from this system | 8,701,005 | 8,685,972 | -0.17% | 7 | 3 |

Of the 101 new files, which were only scored, six changed. Four are smaller: ripgrep.tar by 17.2%, cacert.pem by 12.7%, airports.csv by 10.7% and quakes.csv by 4.5%. canada.json is 1.5% larger, and paper.pdf 25.9%
([why](#the-price-of-a-fixed-limit)). That one file takes more than the other four gain, so all 101 together are 0.1% larger than before. **The comparison with paq8px doesn't show that**: it is over 100 files, since paq8px never finished paper.pdf, and went from +4.2% to +3.9%.

- **What it looks for is a rule, and the text has to follow it exactly.** A run is spelled again from its bytes, and is only taken if every letter comes out the same, with line breaks of any width and margin. A letter that is wrong ends the run.
- **Many things look like base64 and aren't**: names in C++ libraries, proteins, long rows of digits, pixels of a plain area. A first version made such files up to 122% larger. A run now has to have large and small letters and digits, no order in its letters by thirds (pixels have
  one), and bytes that aren't more random than the letters say. A short run says too little for that, so all short ones of a file are judged together.
- **Notes decide.** Each run needs a note of 2 to 6 bytes: where it starts, how long it is. Lines of text in a PDF, written as numbers of glyphs, are such runs, and so are the strings of a translation. Above 3% of the bytes (1.1% for text) the notes took more than
  the step gained in every case that was measured, so it isn't done there.
- **Messages of a program are one run, not hundreds.** Each has a length, flags and zeros around it. A version that took out the texts one by one made a table of messages 12% larger, as the short ones stayed behind and the same words were learned twice. Now
  a run goes on over short breaks, and that table is 6% smaller.
- **Little text learns more behind the rest than alone.** The names in a .NET program share words with its messages. If the text is less than an eighth, it is put at the end of the other part: up to 3% smaller.
- **A small window can't tell whether a step pays.** Two such checks were built and removed. For numbers one step beside a short one, the window promised 18%, and the whole file became 0.8% larger. For a picture of 4 bits a dot in hexadecimal it said no, and lost 7%.
- **It costs** 0.26% more instructions on the datasets, 0.11% on 98 binaries, and 1.1% on small files, where such data is coded both ways.
- **Not covered**: base64 with `-` and `_`, or with `\/` in it, lists of decimal bytes, ASCII85, and wide text in Chinese or Japanese, which UTF-8 makes longer.

### The price of a fixed limit

One of the 101 new files, `paper.pdf`, became 26% larger with these steps. Scoring it with older builds showed that taking out bytes in letters is the step that did it. The file itself wasn't looked into, so what follows is the likely cause and not a proven one. It showed on a PDF of this system: `libguide.pdf` takes 265,600 bytes, and
with 12 KB of hexadecimal digits put in the middle, all that was there before takes only about 245,300.

It is the choice between sorting and the byte predictor. Text goes to the predictor only if that saves 12% or more, or 18% if the text packs well, since unpacking takes more than twice as long. Two windows of 16 KB decide. When a run is taken out, the windows move, and a file near the limit changes sides.

| Way, on 64 files of over 150 KB where it matters | Pack, ns a byte | Unpack, ns a byte |
|---|---:|---:|
| Sorting | 178 | 80 |
| Byte predictor | 240 | 181 |

- **The windows aren't the fault.** With 4, 6 or 8 of them, what they foretell is hardly better: 0.086 off on average instead of 0.092. Most of the error is what each way learns over the length of the file, which no window sees.
- **Always taking the predictor would make 108 such files 2.0% smaller**, and the best choice for each 2.2%. That is what the speed costs in size, so the limits stay.

### Contexts from rare words

The predictor for text knows the last few words. Four other ideas of what to remember were tried in each of the 12 places for a context, on 88 development texts: only the bytes that weren't foretold, the last rare word, the rarest of the last 2 to 8 words, and the word before the
last. The best swap made the average file 0.12% smaller. Tables in JSON and CSV gained 1% to 2%, one of flights 9% to 12%, and code and markup lost as much. The best context chosen for each file from all of them would be 0.67% smaller, and from one alternative
0.33%. A choice like that failed before (see the lists of contexts above), so it wasn't built.

### Two ideas for order that didn't pay

**How much context two sorted rows share.** Sorting puts like contexts side by side, and a run of one byte tends to end where the shared context is short. The coder isn't told how much is shared. It turns out that the decoder can know some of it for nothing: the context of a row is its first
byte, followed by the context of a row that may already be decoded. From that come two bounds, "at least" and "at most".

| | Size of the sorted text, by a coder written for the test |
|---|---:|
| If all shared lengths were known: three texts of prose | -1.2% to -1.9% |
| The same for code, markup and tables (4 files) | -3.8% to -7.3% |
| With what a decoder can know, 9 files | -1.4% to +0.8%, most within 0.7% |
| The same with the byte values put in the order that makes most known, 9 files | -1.3% to +0.6% |

Each byte of a shared context has to lead to a row further up, which is true for about half. So the exact length is known for 1% to 3% of the rows of a text, and what is worth knowing stays unknown.

**Another order of the alphabet.** Sorting compares bytes by their value, and that decides which contexts become neighbors. The order could be sent for about 60 bytes, and restoring it costs one look-up a byte.
Change in size against the order of the values, for 1 MiB each, with the coder unchanged:

| Order | dickens | webster | reymont (Polish) | xml |
|---|---:|---:|---:|---:|
| random, average of 3 | +0.63% | +0.78% | +1.53% | +1.68% |
| neighbors follow on the most similar bytes, as a shortest route through all | +0.44% | +0.28% | +0.02% | +0.98% |
| classes found by clustering | +0.53% | +0.75% | +0.33% | +0.88% |
| vowels, consonants, capitals, the rest | -0.07% | -0.27% | -0.14% | -0.12% |
| the best of 500 trials for that file | -0.12% | -0.39% | -0.31% | -0.33% |

So the order does matter, but the usual one is good already: digits, capitals and small letters are together in it. No order that was found from the data itself came near it. What a search finds isn't worth its time.

**Tables by column.** 29 tables and logs were given to the engine with their columns one after the other, and then with each column as an input of its own, free to take its own way. All together they became 12.5% and 14.1% larger. Only four got more than 1.5% smaller, by 6.6% at most, and one took 2.2 times as much. What
ties the values of a row together is worth more than what a column has in common.

### Choices that nobody compared

`compress_body` tries special ways first, and most of them end the search if they beat a rough estimate. The byte predictor has grown much better since those rules were written, and in several places it was never asked. To find them, 755 development
files and 1,107 small ones were also packed with each of the predictor's five lists directly: a way that is larger than a single list is a wrong choice. None of the 101 new files were used.

| Where | What happened | What it cost |
|---|---|---|
| Anything but text under 4 KB | Went to zstd without a trial | Up to 85%, on 95 of 371 files. Many pieces of programs and recordings came out larger than with xz |
| Data up to 64 KB for which numbers, tables or mixed contexts were chosen | Judged on windows, with a predictor that had learned little | 6% to 22% on 5 firmware files and 7 made-up test cases |
| Chained records (address, length, data) | Compared with an estimate only | 22% on firmware in that form |
| zstd beats the plan | Ended the search | 21% on one firmware file, 6% on a test case |
| Rows of bits | Compared with numbers, not with bytes | 38% to 44% on two 48 KB pieces of kernel modules |
| Codes for words in data that isn't text | Taken when 2% smaller by the estimate | Up to 15.7% |

Now each of these is compared with the byte predictor (`mix_beats`). It stops as soon as it has written more than the rival. Over 64 KB, 4 KB from the middle are coded first, and if they take more than 1.3 times the rival's rate, that is all.

**The codes for words are the only one that isn't settled by a comparison**, since both ways would have to be coded in full. They now have to save 6% by the estimate if more than one byte in 8 is a control byte that no text has. Up to 64 KB both are
tried. Of 23 files where words matter, nine are smaller for it, by up to 15.7%, and two are 2.7% larger. A first version asked for 6% in everything that didn't pass the engine's strict test for text. That made the whole `xml` 4.2% larger, though its 1 MB slice
didn't change: it is an archive, and its padding fails the test. The whole files are part of the checks for this reason.

| Files | Before | After | Change | Smaller | Larger |
|---|---:|---:|---:|---:|---:|
| 1,107 of up to 64 KB (500 whole files of this system, the rest pieces of development files) | 4,521,615 | 4,386,144 | -3.00% | 146 | 2 |
| 371 of those that are under 4 KB | 329,742 | 296,575 | -10.1% | | |
| 260 whole files of 64 to 400 KB, drawn at random | 8,780,422 | 8,771,275 | -0.10% | 4 | 0 |
| 768 development files and test cases | 58,820,827 | 58,753,602 | -0.11% | 31 | 2 |
| The 25 datasets | 4,904,325 | 4,901,447 | -0.06% | 1 | 0 |
| The 101 new files | 17,215,791 | 17,214,460 | -0.01% | 5 | 0 |
| 13 whole files | 35,301,314 | 35,301,314 | 0 | 0 | 0 |

So this is a gain for small files, and hardly any for the comparison with paq8px, whose files are larger: of the 101 new ones only `simple.las` (36 KB) gains much, 6.0%. On the 260 larger ones, the best of our size, the five lists and xz would be another 0.37% smaller, so there is little left to find in this way.

**What it costs:** 0.6% more instructions over the 25 datasets, most of it on `mozilla` (+4.4%), and 0.6% over 98 binaries. On a quarter of the small files it is 12.4%, as short data is now coded one more time.
Two thirds of that went to files that came out smaller.

**Small files are slow: about 8,000 instructions for each byte, against 1,300 on the datasets.** Everything is tried on nearly all of such a file. A predictor also has 3.6 MB of tables to set up, however short the data is. Filling the rows of the two largest tables
when they are first used, and handing the memory of one predictor to the next, was tried: 1% to 2% faster on small files, nothing on the datasets, and up to 12 MB more memory. It was dropped.

### The shape of a record

paq8px is far ahead on programs, by 18.6% on the 101 new files, so parts of it were switched off to see what its lead is made of. **No single part has it.** Its best context that skips bytes
is worth 3.7% on programs, and all 31 of them together 10%. So the four lists of contexts for data that isn't text were searched anew, with three facts that they lacked:

- of what kind each of the last 8 bytes is (zero, small, a letter, high and so on), which is the shape of a record without its values,
- which of the last 32 bytes were 0,
- whether the byte is the same as four before.

What a search optimizes matters as much as what it may choose. Lists that were best for the streams that they were meant for lost elsewhere, since a short race decides which list a file gets, and it may pick another. So a set
of lists is now scored by what the race would pick, and a loss against the old lists counts more than a gain. Searched streams gave 1.94%, and ones that were kept apart 1.84%.

| Files, none from the wide set | Smaller by |
|---|---|
| 832 programs and libraries for Windows | 1.81% |
| 398 programs for Linux and other processors, tables and small files | 0.98% |
| 294 small files | 2.23% |
| 768 development files and test cases | 0.41% |
| the 25 datasets | 0.05% |

The worst are three firmware files, 3% to 4% larger. Two more changes are part of these figures:

- **Data of 16 KB or less is raced as a whole**, and the pieces for a race are spread by how much changes in the data, not by its length. Else they fall into runs of zeros, where all lists are the same.
- **The part that all threads start from is gathered from all over the data**, as many places as there are threads less one. With 16 threads `xml` is 5.0% smaller and `mozilla` 1.3%, but `samba` 1.0% larger, 0.75% less in all.
  (An earlier try took one piece per 4 KB and gave nothing.) Where the first part packs to under 500 bytes for each place, one place is used: a log that repeats itself had grown by 17%.

What didn't pay: a fifth list for such data (0.1% to 0.2%), a handicap for each list in the race (files that weren't used to set it lost more), and other lengths and margins for the race (0.05% either way).
Nor did steps divided by the energy of the inputs, as filters for sound use them: over 23 settings on 186 development files, at best 0.02% for text and 0.06% for the rest on the half that no setting was chosen on. Small constants, where the division does the most, were up to 0.9% worse.

### Pictures inside packed streams

The engine has opened deflate streams for long. Yet of 64 PNG files of this system, 36 came out within 5% of their size. There were five reasons, and none has to do with how pictures are coded:

| What was in the way | Now |
|---|---|
| PNG cuts its stream into pieces, mostly of 8 KB, with 12 bytes between them. Reading on through those bytes gives an error, or, worse, often none, but a wrong text and long notes | If the four bytes before a stream come again later, the pieces between are put together, and what lies between them is tried with a few lengths. The right one is where everything unpacks |
| Each row is stored as differences from the pixels to the left or above, in one of five ways | The ways are undone, and coded apart. The pixels go to the coder for pictures |
| Packers may ask zlib for a setting made for such data, without short matches, or for runs only | Both are tried. With the right one there is nothing to note, instead of 20% of the file |
| Other packers write the table of a block's code lengths differently, and the whole stream was given up for it | The difference is noted, for a few bytes |
| Drawings unpack to over 16 times their size, and more wasn't allowed | Up to 256 times, but no more than 64 MB if it is over 16 times |

| | Before | Now | |
|---|---|---|---|
| 64 PNG files (52,313,396 bytes) | 49,105,430 | 39,856,720 | -18.8% |
| 70 archives and gzip files | 8,817,079 | 8,218,622 | -6.8% |
| the 25 datasets | 4,899,139 | 4,899,146 | |
| 768 development files and test cases | 58,298,704 | 58,275,465 | -0.04% |

- Of the PNG files, 56 are smaller, by up to 80%. One is 7.9% larger, and two by a byte or two. Most that still gain nothing are wallpapers by packers that search for the best parse. Notes on that cost more than the pixels save.
- **No header is read for any of this.** The length of a row is the first at which every row begins with 0 to 4. Which bytes are of one pixel is found by undoing the ways for 1 to 8 bytes and packing a sample with zstd's fastest level, once
  as it is and once less what the neighbors foretell. Without the second the choice was wrong for grainy pictures, and without the first for drawn ones. The five ways themselves are known from PNG, as deflate is known from zip: an algorithm
  is built in, but not where to expect it.
- **zlib's level is now found exactly for long streams.** The first 3,000 tokens often fit level 6 nearly as well as level 9, and the search stopped there. Info pages packed by gzip, of 56 to 730 KB, are 3% to 5% smaller by it.
- Whether to code the rows as they are instead isn't asked. On 44 pictures, the better of the two with hindsight would be 0.23% smaller than always taking the pixels, and choosing by the estimate made the total 3% larger.
- **It takes time.** The 64 files take 1.8 times as long to pack, and 2.1 times to restore. The pixels are ten times as much data as what was stored, and all of it is coded now. Files without such streams take 0.1% more work.
- Drawn pictures that aren't packed gained too: where a picture gets below 30% of its size, sorting is tried on all of it as well. 53 pictures got 1.5% smaller, and one 31%.

Two faults were found on the way, before any of it was published:

- A flag was overwritten while it was still being read, so one of the first 64 pictures didn't come back.
- Two marks may stand closer together than what lies between pieces. Then the pieces lay across each other, and the file couldn't be unpacked. **All checks had passed with this fault in it**: 908 tests, 4,200 made-up inputs and
  1,500 files. A new kind of made-up input, whole zip files, met it once in 400. The packer now checks itself that the pieces and what lies between them are exactly the input, and a test makes such marks on purpose.

### Numbers that follow from the packed streams

An archive keeps a checksum of each file and both of its lengths, before the packed data, after it, or in a list at the end, and mostly twice. Nothing around them foretells a checksum, so each cost its 4 bytes, though the decoder has all that it
takes to work them out. In jars of many small classes that was up to 4% of what was left.

Again no format is built in, only what most checksums are (CRC-32). The checksums of all opened streams are looked for in the bytes between the streams. Where three or more are found, the four bytes that most of these places have in common at some distance
before them become the mark, and the lengths after a checksum are found in the same way. For zip files this finds its own signatures by itself. The numbers are taken out, and one bit for each mark, nearly free, says whether it is one. The decoder leaves
holes, and fills them in when the streams are written.

| | Before | Now | |
|---|---|---|---|
| 90 jars, wheels, extensions and office documents | 14,928,915 | 14,839,847 | -0.60% |
| the 15 archives among the 70 files above | 5,376,979 | 5,359,047 | -0.33% |

The best is a jar of LibreOffice, 10.1% smaller, and 33 of the 90 gain 1% or more. The most that any file lost is 12 bytes. Packing and restoring them take the same number of instructions as before, within 0.1%. A single stream, as in gzip and PNG files, gains nothing, as three places are needed to learn from.

The notes on streams changed with this (the marker is FST5), so the Rattle port of their decoder, [engine/deflate](../engine/deflate), reads the published format and not yet this one.

### What the opened pictures did for the new files

Of the 101 new files, which were only scored, seven changed. `kodim04.png` went from 581,897 bytes to 217,045 (-63%), `flask.tar` from 427,902 to 303,894 (-29%) and `paper.pdf` from
333,995 to 282,831 (-15%, and still 6.6% above commit f19f364, for [another reason](#the-price-of-a-fixed-limit)). The other four gained up to 1.6%.

That moves the total against paq8px from +3.7% to +0.7%, and the total says little here. `kodim04.png` is one photo, from the same series as two of the 25 datasets, and paq8px left it nearly as long as it was. Without it and
`taxi.parquet` the step is from +7.0% to +6.1%. The file in the middle stays at +12.5%, and 86 of 100 are larger than with paq8px, as before. **So this is a gain for files with pictures in them, and none for the typical file.**

### Pictures from cameras and the web

A JPEG picture is already packed: blocks of 8 by 8 pixels are turned into 64 numbers for cosines, rounded, and written in Huffman codes. No general compressor gets anything out of it. Yet Huffman codes give each
number a whole number of bits, and look at no other block. So the codes are undone, and the numbers coded anew, each foretold from the blocks above and to the left (`cosines.h`). Pictures that load in several passes, first rough and then finer, are put together
from their passes and coded in the same way (`passes.h`). Going back is exact, as the codes leave a packer no choice.

Like deflate, JPEG's way of coding is built in as an algorithm. **Where one is, and how it is laid out, isn't read from a header.** A table of codes is known by its shape. Where the codes start and the order of the colors are found by trial,
as any other gives an impossible code soon; the width by how alike the rows are; the steps of the rounding by how well the blocks then fit together. What was found is only used if writing it again gives the same bytes.

| | paq8px -6 | Ours | |
|---|---:|---:|---:|
| 39 pictures in several passes | 1,725,562 | 1,399,228 | **-18.9%**, and 38 of them are smaller |
| 38 small ordinary pictures of the system's manuals | 877,003 | 951,958 | **+8.5%**, and none is smaller |

- paq8px has a coder for ordinary JPEG pictures, and none for those in passes. That is all there is to the first line. On the second its coder is the better one: by 1% to 4% on photos, and by 10% to 30% on drawings.
- Of 50 larger ordinary pictures ours takes 21% off. Before, it stored them.
- Of the 101 new files this changes one, `photo.jpg`: from 8,874 bytes to 7,753.
- The first start that fits isn't always right. If each color has its own first pass, one that begins a byte early may fit all three, with two blocks too many, and then nothing behind them did. A third of such pictures were missed. Now each start is
  asked how many of the later passes fit, too.

### 32 KB decided for 42 MB

The manual of Ghostscript, a PDF, was 17.8% larger with the new lists of contexts than before them, though its text of 42 MB takes less with any of them. Two windows of 16 KB are packed by sorting and by the predictor, and the predictor has to win by
a margin, since it takes longer. For prose that margin is larger. The new race happened to choose the list for text, so the margin for prose was asked of data that isn't text: the predictor took 0.833 of sorting where 0.820 was the limit. The better
test for long data, on a 32nd of all of it, was never made. It says 1.15 the other way.

Now that test decides for all data of 8 MB or more that isn't text, and the two windows only spare it where the predictor is far off. Of 55 large files of this system this one changes, and it is 13.9% smaller. The others are the same, to the byte.

### Faults that the benchmark could not show

On 2026-12-23 the engine turned out not to be lossless on some inputs outside the benchmark. All of the following are fixed, and
each has a test that fails on the code before.

| Fault | What happened | Since |
|---|---|---|
| Values with gaps, 256 to 1,023 rows | the compressor never ended | commit 026022e or before |
| Values with gaps, more than fit a signed word when counted from 0 (128 in a byte) | wrong bytes, and no error | the same |
| Turned words, when nothing helped and the data was stored | the turned data was stored, so wrong bytes | the same day, never committed |
| A byte coded at once while the coder's bounds lie close on both sides of a multiple of 2^32 | wrong bytes, by estimate once in 64 MB of such output | after 026022e, never committed |

They had stayed hidden because nearly every test was a well-formed file of 1 MiB. What changed:

- [fast/forge.py](fast/forge.py) makes up data of every kind that the engine has a path for, in random shapes, joined and cut at
  random. In its first 1,200 inputs the build that had passed all other checks gave back 4 wrong. The tests run 240 inputs each time.
- The stream has a checksum of 4 bytes, 100 bytes over the 25 datasets. The decoder writes nothing if it doesn't match.
- 150,000 such inputs came back exact from the fixed builds. A build with checks for memory faults and undefined behavior
  first found nine places where whole numbers could overflow. They gave no wrong output, and are defined now.
- The engine still has no proof. Only the coder of the Rattle port has one, and this engine's coder is another.

Later that day, a wider set of 101 files ([wide.py](wide.py)) found another: a PDF crashed the compressor. The code that works out a
packer's choices in deflate streams (ZIP, gzip, PNG, PDF) had two faults and a slow case, all in commit 61cd26c and before:

| Fault | What happened |
|---|---|
| A match that reaches far beyond what was looked at | a write outside of a buffer: the compressor crashed |
| A tie between two ways to pack, where long matches lead beyond the block | a choice by memory that was never written. The decoder could choose otherwise and crash, so **the data was lost although compressing had seemed to work** |
| A stream of many small blocks that no packer's habit fits | it was unpacked anew from each block: 90 s for 718 KB, now 0.1 s |

forge.py had missed them for two reasons. It never made deflate streams, and it restored in the process that had compressed, where leftover
memory is mostly the same. Now it makes them, and it runs the two directions in two processes whose fresh memory is filled with different
values. With that, 70 of 6,000 inputs failed on the old build, and none on the new one.

On 2026-12-24 forge.py found one more, in cfc401f and before. For text with numbers, the engine puts one byte in place of each number and codes the numbers as a table, with a row for each byte that ends rows. It finds that byte by trial, and in one input out of
thousands it chose the digit 7. The compressor then counted a row for every 7 in the text, but the decoder only for those that weren't part of a number. The rest of the table was memory that was never written. If that was zero, the file came back, and else it
didn't. Now a digit is refused, and only the rows that were filled are coded.

It was rare because the search seldom picks a digit, so more made-up inputs would hardly have helped. The new test calls this coder with each of the 256 bytes as the end of rows, and shows the fault for all ten digits. clang's memory sanitizer, which reports every
use of memory that was never written, then found no other in 153 test cases and 214 pieces of real files, both ways.

### Whole paths that were never tried

The last run of forge.py, on a build with memory checks, found another fault, also in commit 61cd26c. Where chained records have no fields, only a head with a length and
padding, the decoder put the end of the record before the length. It then crashed, so **such a file was lost although compressing had seemed to work**. The fault was only in the
decoder, so the stream didn't have to change for it.

This was the second time that a fault hid in a path that forge.py made no data for: it made no chained records either, and only met this fault by chance, once in more than 150,000 inputs. So this
time its coverage was measured (`gcc --coverage`). It never reached four whole paths: sound with hidden spectra, pictures on a hidden lattice, LZW streams, and wrapped text. Two
kinds of input close the gap:

- `chained` makes records of a few kinds, with strings, counters, steps and padding.
- `varied` takes the tests' own cases, which reach every path, and cuts, damages, repeats and joins them. A path that gets a test is fuzzed from then on.

With both, everything is reached but debug output, batch mode, a coder that only experiments use, and some corrections in the lattice. The fixed builds then gave
back all of 40,000 new inputs, 33,000 of them restored by a build for other processors. The memory-checking build found one more place where whole numbers could overflow, in
a score that only the compressor uses. It gave no wrong output, and is defined now.

### Damaged and hostile files

The decoders took their input on trust. Of 1,000 packed files that were damaged on purpose, 374 made a build with memory checks report a fault or ran on without an end.
Now every number that a stream names is checked before it is used, a decoder that reads past the end of its input stops, and anything that no compressor writes is
refused. After that, 12,000 damaged files in a process each and 159,000 more in one process gave no fault, the slowest in 1.2 s. The packed bytes are the same as before on
all datasets, and speed is the same within the noise.

- What isn't covered: a file can still claim any size that the machine is able to allocate, and what was allocated is not given back after a fault. A path's rarer lines may
  never have been reached.
- **Reading each decoder for this found another loss of valid data**, in commit cfc401f and before. Chained records with more than 256 columns, where a column
  beyond the 256th decides a later one: its number was cut to 8 bits, so the file could be packed but not unpacked. The checksum noticed, so nothing wrong was written.
  A test makes such a table now. forge.py makes wide records too (`wide`), but meets this fault only about once in 300, so it is the reading that found it, not chance.

### What the port to Rattle found

The first real piece to move to Rattle was the decoder of those streams ([engine/deflate](../engine/deflate)), because the faults had been there. It found two more on the
same day, that all tests and 92,000 made-up inputs had missed:

| Fault | How it showed | Effect |
|---|---|---|
| The search for the nearest match could find the string that it started from, since zlib's look at the next byte had entered it already. It then said "none". | Rattle's arithmetic is checked, and stopped at a distance below zero on the first real file. C went on. | No wrong output, as both sides did it. Streams of a packer that starts afresh now and then: 57,062 to 43,362 bytes. One PDF: 313,788 to 298,906 |
| The vector code compares eight prices where six exist, and the two that fill up cost less than "impossible". Near a block's end one of them could win. | The port and the C decoder disagreed on 18 of 3,000 made-up inputs. | A stream made with AVX-512 couldn't be restored without it, or the other way around |

The first changes what the notes say, so the stream's marker became FST3, and older streams are refused (it is FST5 now). forge.py takes a second build that restores what
the first one made, for the second kind. No proof was needed for either: checked arithmetic and a second, independent decoder were enough.

**Moving the arithmetic coder** showed a third on 2026-12-25, in the published version and all before it that open pictures. The question that came with the port was how many bytes a coder may write for so many bits, and no caller
had an answer: each left as much room as had always been enough. For the notes on how the rows of a [packed picture](#pictures-inside-packed-streams) are stored, the room went by the length of the packed stream, but there is a note for each row of what it unpacks to, which may be 256
times as long. A stream of 21,123 bytes with 284,000 rows of one pixel each made the packer write past the end, and crash. No packed file came out, so no data was lost, but such a file can be made on purpose. Now the coder has its own buffer, which gets longer
when it has to. A test build gives all of them 8 bytes at first, and has to pack every test case to the same bytes as the normal one: that shows a caller that keeps to the old place. It costs 0.5% more instructions.

**Moving what reads an archive in blocks, and then the blocks,** showed three more on the same night, all in the published version:

- **A number that no checksum covered.** Each block says how much memory restoring it takes, and by that the program decides how many are restored at once. The question for the port was what happens for each value that a field may have, and for this one the answer was: anything. The data
  stays right, but the [2 GB](#files-of-any-size-in-2-gb-of-memory) don't hold. With 12 blocks that take 1.1 GB each and all these numbers set to 1, the program was stopped for using more. Now the last checksum covers them too, at no cost in size.
- **Paths that hold each other for ever.** A path may hold another one, and three of them didn't count how deep that goes. A made-up file of 15 KB with 3,000 of them filled the stack, and restoring crashed. A check that a path doesn't hold itself was there, but it looked at the next byte, and a number can be
  written in more than one way. Now there is one count for all, and the limit is 64. In 175 pieces of real files the deepest was 5.
- **A length that nothing is as long as.** The packer never packs more than 1 GiB at once, but restoring accepted 2^40 bytes. Some coders go on after their data has ended or say thousands of symbols with one byte of zeros, so a made-up file of 1 MB that claimed 16 GB filled the memory until the system stopped
  the program. Now 1 GiB is the limit for each block and for all that it holds, and such a file is refused at once.

The other way round, its proof covers what tests can't: in every table that is accepted, damaged or not, the blocks cover the file exactly once, and no number leads to reading outside of the data. C and Rattle agree on 100,000 made-up tables.

**Moving the tables of numbers and the pictures** showed six more on 2026-12-26. All were in the published version (f9c6af5):

- **A sum that one processor rounds once and another twice.** Many processors have an instruction for `a * b + c` that rounds only at the end, and gcc uses it wherever it finds the pattern. A column that a polynomial of others gives (`derive.h`), or a column of floats in units (`unit.h`), could therefore come out differently
  in a build for other processors, and the file **couldn't be restored there**. The question came up because Rattle's floats round after each step, as the language says. Now the whole engine is built that way. It costs nothing measurable.
- **Limits that were kept one by one, but not in sum.** Each path looked at the size of what it holds. Paths that hold paths each did so again, so a small made-up file could make all of them large at once. Now everything that inner layers hold is counted against one limit per block (`hold`), and the packer keeps to the same limit, so that it never writes what can't be restored.
- **Lists of values weren't counted.** A table may name the values that each of its columns has, up to a million of 8 bytes for each column, and the count above left them out.
- **Rows wider than any picture.** Restoring a picture works with a few rows at a time, and nothing said how wide a row may be. Made-up files of 490 bytes took over 3 GB, and one of 214 KB more than 7. Now a row has at most 32,768 values, each block has to claim at least the memory that data of its size needs, and all of these files are refused with 75 MB at most.
- **Numbers of a hidden lattice** (`lattice.h`) could be so large that a sum with them went out of range. They are at most 2^31 now.
- **A weight that grows for ever.** The coder of ranks (`bwtcm.h`) learns a little from each decision, even from one that was certain, so after 93 million equal ones in a row a weight passes 2^31. The packer cuts long data into pieces that are too short for that, but restoring took it uncut as well. Now it insists on the cuts.

The first loses valid data. The other five need a file that was made on purpose, but the promise of 2 GB is meant for every file.

**Moving sound from lossy codecs, sorting and the last bytes** showed seven more:

- **A file that comes back on 16 threads, but not on 2.** A sorted block told where up to 17 places of the text stand, so that restoring could start at each of them. If one after the first was wrong, libsais noticed with some numbers of threads and not with others. A check right after packing could therefore pass for a file
  that another computer can't restore. No such file is known, since it takes a wrong place, but the older libsais did have a fault with several threads. Now a block tells the one place that is needed. That is 27 to 43 bytes less for each, and restoring only gets slower below 128 KB.
- **Rows around rows.** The bytes in front of a table and behind it could be a table again, 60 levels deep, each with memory of its own. The packer never wrote that. Now these bytes are stored, sorted or foretold by the bytes before them.
- **More exceptions than values.** A table names the values that don't fit its rule, and could name the same one a million times.
- **A file that was read before it was looked at.** One of 2 GB that says it holds 100 bytes was read whole first. What doesn't get smaller is stored, so a packed file is never much longer than its data, and now one that is gets refused after its first bytes.
- **A first part as long as the data.** Long data is restored by many threads, and each begins with a copy of what the first part taught. The packer makes that part 2 MiB at most, but restoring took any length, so a made-up block of 48 MB needed 3,007 MiB with 8 threads, where the program counts on 734. Now 2 MiB is the limit on both sides.
- **Fields that were all remembered.** The predictor that finds relations between columns ([`relate.h`](fast/relate.h)) kept 9 bytes for each field of a table, for good. In a table of mostly empty cells that is 9 times the data, and nothing counted it. No real file did this. Now the last 2^20 fields are kept, in 9 MiB. The 25 datasets, six large
  files and made-up tables of 40 MB take the same number of bytes as before.
- **Data that was lost.** Long data is coded in parts, and each thread goes on from what the first part taught. For a new part the table of long matches is made larger, and each entry is copied to several places. Restoring had entered the last byte of the first part by
  then. The packer works a few bytes ahead and entered it after the copy, in one place only. So the two tables differed in a few places, and now and then only one side found a match. Of 1,000 pieces of 2 to 5 MiB, packed with 3 to 9 threads, 3 couldn't be restored: 1 of 400 from real files, and 2 of 600 made-up ones. The packer
  reported nothing. With the repair all 1,000 come back. This never was in a published version. Our own tests had missed it, as few of them are over 2 MB. Comparing the C code with the port on made-up data found it. Now a test ([`parts.c`](tests/parts.c)) compares all that both sides have learned, table by
  table, which shows such a fault on nearly every piece instead of 3 in 1,000.

**Moving numbers in text, word codes, differences and linked records** showed six more on the same day, all in the published version (157d03b):

- **A table as wide as its widest line.** The numbers in a text make a table, with a column for the first number of each line, one for the second and so on. One line with 64 numbers made it 64 wide for all lines, however short, at 4 bytes for each place. A text of 2 MB with many
  short lines and one such line took 237 MiB to restore instead of the 44 that the program counts on, and 628 to pack. By the code, a block could have taken 16 GiB, so **the 2 GB didn't hold, and for files that our own packer makes.** Now a table has at most one number for every 2 bytes of text, and those further right
  stay in the text. That file now takes 32 MiB, and gets 32% smaller. A full table never comes near the limit: in 1,451 real files the way was taken 3 times, with 0.19 numbers a byte at most.
- **Data that is longer inside than outside.** Word codes and numbers of a hidden unit could be twice as long as the data that they stand for, and text with differences three times. Nothing counted what sorting them then takes. Now the limit is the length of the data, and for differences 1/16 more. No size changed: in 1,175 real files the longest had 0.97 and 1.016 of it.
- **A difference from nothing.** A number may be stored as its difference from the last one at such a place. A made-up file named one where no number had been, and got what the memory held.
- **A text that ends too soon.** If the text without its numbers was too short, the rest of what was given back had never been written.
- **Writes at odd addresses.** The library that sorts writes two bytes at a time. Where a piece of a block begins at an odd address, C doesn't allow that. The processors that we use do, so no data was lost.
- **Weights that grow for ever,** as in the coder of ranks, also in the one for records.

The first needs no made-up file, only an unusual one. Sizes are the same as before on all 1,412 sample files.

**Reading the ways that weren't ported yet** showed twelve more. The first seven were found before any of these ways was moved, and are repaired since d23bd23. The others came up while archives, records, tokens and JPEG pictures were moved:

- **A text that packs and can't be restored.** Text wrapped to a width loses its line breaks, by a rule for each 64 KiB: how wide, and whether characters or bytes are counted. Taking the breaks out measures a word by the rule where it begins. Putting them back went on byte by
  byte and changed to the next rule within a word. If one rule counts characters and the next one bytes, the two then stand at different columns, and a break can come back at another place. It takes accented text, then plain text, and a word with accents that lies across the
  border and begins a line after a short one. **So the packer said that all is well, and the file couldn't be restored.** Only the restoring half was wrong, so the repaired version also brings back what older ones packed. With stretches of 64 bytes instead of 64 KiB,
  914 of 2,000,000 made-up texts were lost before, and none now.
- **An archive that packs and can't be restored.** The packer opens the streams of a file until their texts are 192 MiB long, and may end a piece of the data where the next one doesn't fit. Until then it goes by the length of all the data, but the decoder went by the length of
  the piece, and refused more than 32 times that. It takes streams that hold more than that, such as many versions of one file, and a file over 8 MB. Here too only the restoring half was wrong, so what older versions packed can be restored.
- **A zip-style stream in one single block.** To say which tokens a careful packer takes, both sides look for the cheapest way through the text of a block, at 56 bytes for each byte of it. Usual packers end a block early, but nothing makes them. A gzip file of 294 KB with
  40 MB of zeros in one block took 2,196 MiB to restore. Now both sides look at 256 KiB at a time: 243 MiB, and 1 byte more. For what 7-Zip and libdeflate make of 20 and 33 MB, sizes are the same.
- **Pieces of a stream with a negative gap,** and 67 million of them. Both take a made-up file. The first copied a negative number of bytes, the second filled 1 GB before it was refused.
- **Columns of records without a limit.** 512 columns for 3 million records, in a file of 139 KB, filled 2,000 MiB before it was refused. Now columns can't take more than the records have. The packer checks the same.
- **Camera pictures of nothing.** 7,626 bytes that stand for 6 million empty blocks took 2,371 MiB. What such a picture takes is now counted on both sides, and belongs to what a block says that it takes.
- **Pieces of one byte.** Each piece of a stream takes 16 bytes, and each run between them another 24, and neither was counted. A made-up block said that it takes 289 MiB and took 427, so enough of them at once could have gone beyond 2 GB. Both are counted now, and the
  packer leaves a stream alone whose pieces are shorter than 64 bytes on average. Nothing changes for real files.

- **Empty strings in records.** Each string took 12 bytes for where it lies and how long it is, and an empty one takes a single byte of the data. So a block of 32 MiB, with 94 strings in each record and most of them empty, said 224 MiB and took 283. The packer writes
  such a file by itself. Each column's strings lie one after the other, so one place for each column is enough: 87 MiB, the same packed bytes, and no more work.
- **Scanned pages that pack and can't be restored.** A JPEG picture may store its colors in passes of their own. The packer held the squares of the first color against a limit, and restoring held those of all three
  against it. The limit went by the length of the file: half its bytes, and 524,288. So a page of 22 million pixels or more with little on it was lost, without a word from the packer. Three such pictures of 0.1 to 1 MB
  were made with an ordinary tool, and none came back from any version since a9dfc0b. Now both sides have the same limit, which doesn't go by the bytes, and all three come back at the same size.
- **Words that nobody counted.** The path for tokens keeps every word that it sees. For 25 MB of numbers that are all different it took 251 MiB, and the block said 224. Its table of hashes grew fourfold each time. Now it
  doubles, and the words are counted.
- **A sum that was a maximum.** That led to the rule itself. A block said the larger of two numbers: what its paths hold, and what they work with. But restoring needs both at once. Now it says the sum, and
  restoring checks it at every layer. Sizes and work stay the same on all lists. Where memory is short, fewer blocks are restored at once: 482 MB of different numbers took 1,384 of the 2,048 MiB that are allowed, in
  15 seconds, and now take 655, in 22.

- **Photos that weren't taken for pictures.** One PNG file with a photo took 726,182 bytes, and takes 297,452 once it is seen as a picture. PNG may change each row before it is packed, and says how in a byte
  before it. Where nearly all rows were left as they are, there was nothing to undo, so the packer stopped looking and never saw that it had a picture. Half of the 2,695 PNG files on this system are like that. They are pictures now if foretelling
  each pixel from its neighbors saves a quarter. Most of those files are drawings and don't reach that: taken out as pictures of their own, they made an archive of manuals 5% larger, because drawings take less among each other.

- **A byte that was needed before it was there.** This one came to light through a theorem. In an archive, the checksums and lengths that follow from its streams are left out, and are put back at the very end. An LZW stream, as in GIF pictures, begins with a byte that says how wide its symbols
  are, and the decoder reads that byte before it unpacks. The theorem that such an archive comes back has a condition: that byte isn't one of those left out. Nothing in C checked it. If a checksum ends with the very byte that says how to read LZW data straight behind it, **the file was
  packed without a word and couldn't be restored**, by any version up to 33a82ec. We know of no real file like that, and a GIF behind a checksum isn't one, since it brings its own byte. Of 200 archives made for it, 88 had such a byte, and exactly these were lost. Now the packer leaves those numbers in, which costs up to 12 bytes each, and restoring hasn't changed.
  No test had an LZW stream next to a checksum, and `forge.py` made no LZW streams at all. Now it does (`marked`).

**A check that the packer could make, measured but not taken in.** It can run the decoder's own steps on the streams that it opened, and keep the data as it was if they don't give the same. That would turn any further fault of the first two kinds into a larger file instead of a lost
one. It takes 8% more work to pack PDFs, 14% for jars and 33% for PNGs, on 14 files each, and nothing for data without such streams. None of the first three losses of data
above would have shown there, but the last one would. What is in instead is `fast c --check`: another process, begun before anything is packed, restores the packed file and compares it with the original, and only then it gets its name. It is off unless asked for.

What they have in common: those that lost data are places where **packer and decoder decide the same thing by different means,** and the others are sizes that were bounded one by one, but not together. Tests on real files find neither.

**The last three predictors of the Python engine** (`grid`, `piecewise` and `waves`) showed two more, both in Python's half and before the port had run once:

- The grid coder weighs its twelve predictions by 2^40 / (error^2 + 1), in whole numbers. Next to a few wild numbers in 32-bit data all errors can be over 2^20, so all weights are 0, and
  the division by their sum stopped the program. Only packing could meet it, so no file was lost. The prediction that is least far off is used then.
- `cos`, `sin` and `pow` are rounded as each library likes, so a file could come back changed on another machine. A wave is now turned step by step with sums and products from
  the cosine and sine of one step, twice as far each time, which takes 8 bytes more for each wave.

The port restores all 220 made-up pictures, waves and polynomials that Python packed, and
978 pieces of the 34 datasets, one for each predictor and each back end that takes it, and the 34 datasets whole. The other way round, Python restores everything that the port packs: 2,526 pieces of the datasets in every way that the port has, 72,704 packed files
of 1,200 made-up inputs, the 34 datasets whole (9,305,289 bytes against Python's 9,306,657), and the 101 new files.

### Ten wrong findings, and five faults beside them

Another program reviewed this code on 2026-12-26 and named ten faults. Each was checked against the code and by a test, and none is one. Two of its repairs would have done harm: one breaks every split archive. But looking closely at those places showed five real faults, all in the published version (157d03b):

- **An older file came back.** After packing a file as `P` and later a newer one into parts of `P`, restoring by that name gave the older one, without a word. Now packing into parts is refused while there is a `P`, and restoring says so if both are there.
- **Parts could take the place of other files.** The check for older parts came before packing, so a part that appeared meanwhile was overwritten. In a folder that can be written but not listed, older parts weren't seen at all, and what stayed of them made the new archive useless. Now a part never replaces a file.
- **A file that only looks like a part.** `log.2024` beside `log.001` to `log.003` made restoring say that `log.004` is missing. All parts but the last are equally long, so after a shorter one there are no more. Where that doesn't settle it, the message names both files.
- **A failed write could hang the program.** One place that noted the failure didn't wake the blocks that wait for memory. It never happened in 770 runs, and in 5 of 5 with a delay put in at the right place. No data was lost.
- **One bit that switched off the checksum** of the Python format: the one that says that there is a checksum. A stored file with that bit damaged came back with 4 bytes too many. Now a file without it is refused.

### A crash that came once in 180 runs

One of 578 test files made the packer abort, and a second run on the same file didn't. The file was a plain table, and only one run in 180 failed, never with fewer than 7 threads. Tools that check memory slow a program down so much that it never happened under them. What showed it was an allocator of our own that puts
known bytes behind each buffer and looks at them when the buffer is given back.

The write came from libsais, the library that sorts for the [sorting path](#a-fast-engine): with 7 threads or more, version 2.9.1 wrote up to 503 bytes behind a buffer of its own, for about one text in 2,000. The buffer mostly has unused space behind it, so mostly nothing happens. Version 2.12.3 doesn't do it, in 17,100
made-up texts. It packs every file to the same bytes, and the 25 datasets with 1.6% fewer instructions. (The changes below take most of that back.) No packed file was ever wrong. `tests/sorting.c` fails on the old version.

### Repeats that were hidden by nearer ones

The byte predictor follows a match: the latest place where the last 4 bytes were the same. In long data there nearly always is such a place, and it hides an older one where far more was the same. So there is a second table now, for 16 bytes, which is only asked while the match is shorter than 20.

- One place in 4 is entered, chosen by a hash of its last 4 bytes and not by its position. So both occurrences of a repeat enter the same places, wherever they lie.
- The table has a slot for every 8 bytes of data, 2^22 at most, and is mostly not in the cache. Asked at once, it cost 14% to 29% more time, although the number of instructions was the same. Now a place is computed when it comes up and asked two bytes later, when it has arrived. Four bits of the hash
  are kept in the slot, so that hardly any place is read in vain.

| Three pieces of 32 MiB, one thread | Size | Packing | Restoring |
|---|---:|---:|---:|
| one place in 2 | -2.78% | +4.1% | -0.6% |
| the same, asked three bytes later | -2.64% | +1.8% | +1.3% |
| **one place in 4** | **-2.53%** | **+0.6%** | **-1.7%** |
| one place in 4, 2^20 slots | -2.16% | +0.2% | -2.9% |

Time is in processor cycles, the least of five runs. With 8 threads the gain is 0.75% on seven such pieces, as each thread only sees its own part and the first. Of 400 files of this system, most of about 1 MB, 289 got smaller, by up to 6.6%, and 50 larger, by up to 0.9%. In total they take 0.20% less, the 25 datasets 0.03%
and the 101 new files 0.02%: it is for long data.

One test stopped this version: a made-up log took 3,236 bytes instead of 2,761, and 6% more with many threads. In a log, the line before is the better guide, and an older one that is the same for a few bytes more took its place. Now both are compared by how much is really the same before them, up to 48 bytes, and a
match that has held for 14 bytes stays the first. The longer one becomes the second, which the predictor also sees. On 50 files that weren't chosen for this the mean gain rose from 0.46% to 0.56%, and the log takes 2,943 bytes.

### zstd has left the format

zstd coded what nothing else was good for, and the bytes in front of a table and behind it. For the final application that meant a second whole format to port and to prove. So each of its uses was replaced:

- Where data can be packed at all, the predictor of last bytes beats zstd nearly always, since it knows of repeats itself. So it is asked wherever zstd at its fastest finds something, or four small windows do.
- What is left is noise with repeats: archives and pictures that are packed already. There each repeat is taken out, and the rest stands as it is. One video file with repeated headers got 0.8% smaller by it.
- Short edges of tables are stored, sorted or foretold by last bytes, whichever is least.

The packer still uses zstd to measure, since nothing else says as quickly how much repeats are worth.

Together 400 files take 0.15% less, and the 25 datasets 0.06%. To ask last bytes about every packed file would have cost up to 60 times the work on those, so there are two short looks before: how evenly the bytes are spread, and the windows.

### A trial that got cheaper by 60 bytes

With one place for each sorted block instead of 17, every set got smaller in the first measurements: the 25 datasets, 400 files of this system, 14 large pieces and 13 whole files. Then the [101 new files](results/WIDE.md) came out 0.07% larger, because one of them took 10.5% more.

Those files are only ever scored, so the cause had to be found elsewhere. 1,100 more files of this system were drawn, this time by first drawing an ending and then a file that has it, so that rare kinds come up as often as common ones. Two of them showed the same: a list of games took 13% more, and an archive of a program's scripts 20%.

The packer chooses between sorting and last bytes by small windows, with margins that were found by experiment. The places had been 1% of what sorting takes there. Without them, sorting won some races that it loses on the whole data. Trials count them again now, though they are no longer written, and both files are as small as before.
The sample by endings found in one run what 400 files drawn evenly had missed, so it belongs to the measurements from now on.

### What a helper thread didn't know

With the new table for repeats, `nci` as a whole took 1,067,912 bytes instead of 877,976. But with 8 threads instead of 12 it was the older version that took 1,105,830, and the new one 877,976. So the table wasn't the cause.

Text of more than 8 MB is tried on [two windows of a 96th](#two-choices-that-went-wrong-on-large-data), with its numbers taken out as a table and as it is, and several threads share these trials. What the packer knows of the data at that point, such as that it already is a piece of something larger, is kept for each thread, and the helpers
didn't have it. So a trial gave another size on a helper than on the main thread, and which thread took which trial was chance. For this file the two ways came out equal to three digits. Now each trial begins with what the main thread knows. All runs agree, and the rule picks the smaller way for each of 31 long texts of this
system, which were also packed both ways to know. The test packs a made-up text eight times: it used to come out as 539,692 or as 624,452 bytes.

The comparison of whole files also showed a rival that nobody asked. Where last bytes beat the plan for a picture, that was the end of it, but on long data sorting may beat both, as for one screenshot of 33 MB (5.6%). Now it is asked.

### Pictures wider than the search

A row was looked for up to 4,096 values, which is 1,365 pixels in color. Most photos of today are wider, and were coded by last bytes, as if they were text. Now rows of up to 32,768 values are found: where data has none that is shorter, 128 spots are compared with what
follows them at every distance. That takes 0.03% more instructions on data that has no such rows.

### Choosing better

The trials read small windows, so they can be misled. On the benchmark and held-out files together, wrong choices cost 1.5% against the
best plan for each file. These changes brought that to 0.5% or less, and matter more outside the benchmark than on it:

- Three windows, not at even fractions of the data. Two at the start and the exact middle both fell on the black margins of a pair of
  MRI scans. Held-out scans are 20% to 26% smaller for it.
- A second look: when a plan for tables wins on the windows, the plain transform is tried on all of the data as well. One held-out
  program went from 113,079 to 32,850 bytes.
- The start of a table's rows behind a header, found as the split of the columns whose steps have the least determinant of
  covariance. Weather data behind 56 bytes of text went from 241,371 to 106,647 bytes, against 106,591 without the text.
- A picture's row length is looked for by likeness of values too, as a smooth picture repeats no bytes.
- A look at what comes again. Drawings are full of the same signs, far apart, and windows don't show that. Of 260 choices of a special way on real data, plain bytes did better on 12 by 4% to 47%, and 9 of these
  took less than a tenth of the data. So there, zstd at its fastest looks at everything, and where it comes near, the ways for plain bytes are tried. The same is done where most of the data is found again far away,
  which so far only made-up data needed: DNA with a period took 38 times what it does as plain bytes. For numbers and pictures a quarter of the data is enough, since they are foretold from what is next to them and
  know of nothing that comes again. A piece of a program, 4 MB of tables, took 1,787,493 bytes as a picture and takes 911,750 as bytes. It had been [cut out](#where-a-program-is-cut-and-what-stands-before-an-address) of a block, and made that
  11% larger than without cuts; now it's 1.6% smaller. All of this costs 0.1% to 1% more work for packing.

### Five times slower elsewhere

All speeds here come from one machine, which has AVX-512, while the README asked for AVX2 only. Tests showed that such a build restores everything, but nobody had measured how fast. It took 4.8 times the cycles for packing the 25
datasets and 5.2 times for restoring them: a photo came back at less than 2 MB/s on one thread. Much of the code uses the compiler's own vectors of 64 bytes, and gcc splits additions and products of these into two halves of 32 where the
processor has no more, but not everything. What it takes apart number by number:

| | |
|---|---|
| **Comparing** two such vectors, also as part of a smaller or a larger one | `a < b` |
| **Moving** numbers within one, even where halves would do | `__builtin_shuffle`, `__builtin_shufflevector` |
| **Filling** one with a single number, which every product with a plain number does | `v * 0.5f` is fine, `v * x` isn't |

With these written out in halves, and with a version for AVX2 of what had been written for AVX-512 or for no vectors at all, it's 1.29 and 1.21 times, and 1.17 and 1.11 times on the 101 new files. The version with AVX-512 runs the same
instructions as before. Some that helped most, in cycles for a byte, the least of three runs:

| | Without AVX-512, before | After | With AVX-512 |
|---|---|---|---|
| Restoring a program (ooffice) | 10,330 | 1,260 | 940 |
| Restoring a photo (kodim23) | 2,380 | 460 | 350 |
| Packing noisy sound | 9,630 | 1,380 | 660 |
| Restoring a table (jena) | 1,910 | 590 | 580 |

The sound coder's search looks up a cost for each of 64 lines at every step, in a table of 192. AVX-512 does so at once. For AVX2 it helps that the lines are sorted, all begin at one point and end 2 levels apart: 16 neighbors are never more
than 31 levels from each other, so 32 bytes from the first one's level on hold what all 16 ask for, and two lookups do.

The tests that pack with one build and restore with another now do so with both other builds, this one and the one without any vectors.

### Films: a look at the frame before

Raw video used to be one tall picture to the engine, and it learned nothing from the frame before. Now there is a path for it (27, `video.h`). It finds frames without a look at names or headers: the length of
a row from how alike values are at each distance, the length of a frame from what repeats, the planes from where rows change their length. If that isn't sure, a small part is packed both ways.

**How a sample is predicted.** Each unit of 16 x 16 pixels has a vector in quarter pixels into the frame before, and picks one of up to 40 sets of weights. A set has 16 weights for samples nearby, 9 for moved ones
of the frame before, 1 for the error there, and for color those of the other planes at the same place. The packer solves for the sets by least squares and sends them, so the decoder learns nothing and uses only
whole numbers. That gives up what learning in the decoder would gain (0.2 to 0.46%), and is what makes it fast.

**32 rows at once.** Every sample needs those to the left and above, so rows can't be decoded side by side. But if each row is 4 samples behind the one above it, all that a prediction needs is there already. One step
of vectors then takes a sample from each of 32 rows. A film in 1080p restores with 12 to 17 cycles a byte that way, where the coder before it took 87 to 103.

| changed or tried | size, all clips | taken |
|---|---:|---|
| weights sent for each set, instead of learned by the decoder for each block | -2.7% | yes |
| one distribution sent for each context, instead of a mixture that adapts | -0.58% | yes |
| exact repeats of 8 x 8 cells, repeated frames for almost nothing | -0.32%, a screen -42% | yes |
| the best of 8 weightings of the errors nearby, by plane and frame | -0.81% | yes |
| new sets may join at any frame | films with a dark start -2.9 to -7.6% | yes |
| weights solved from every 2nd line only | +0.51% | no |
| frames in another order (forward and back) | +1.24% | no |
| a second past frame | -0.34% | no, 12 to 20% slower to restore |
| blending the predictions at the edges of units | -0.07%, a screen +16% | no |
| a second stage that learns while decoding | -0.2 to -0.46% | no, too slow |
| sound packed beside the frames | nothing: they say nothing about each other | no |

The scored clips were never looked into. On those of the first table, of 4 to 240 frames, it is 9.9% smaller than the best other format for each clip, and smaller on 12 of 13. On 20 longer ones of 2.5 to 10
seconds, it is smaller on 19, and 10.7% smaller in total. The one that it loses, by 1.1% to VP9, is a camera master in 4K with 12 bits and much noise: its frames weren't found, so it was packed as any numbers are. Short clips hadn't favored anybody: for 12 clips in both lengths the lead is the same within 0.3 points
on nine, and on the others it went from -6.8 to -5.2% (mobcal), from -6.2 to -5.3% (ducks in 4K) and from +3.2 to -0.5% (minecraft).

**A clip that looked like our weakness was a fault in the finder, and the table had hidden how large it was.** On `sintel` ours was 11% larger than VP9. H.264, H.265 and AV1 didn't count there, because its frames
have 545 rows: two of them refuse that, and the third changes the last row of the colors. With one more row all of them are exact, and H.264 is 35% smaller than ours. The cause: with sound between frames of an odd
height, the finder took two frames for one. Given the same frames without the sound, ours is 13% smaller than H.264. So a rival that "can't take" a clip has to be given one that it can take.

### Films, the second time

Everything here was made on clips for tuning only. The scored ones were measured once, at the end: 21 of 21 are smaller than the best other format now, by 14.7% in total (20, and 10.7%, before).

- **The film that was lost.** `sintel`, with sound between frames of an odd height, is found now and 18.5% smaller than H.264, after 35% larger. The camera master that wasn't seen as video, `master-waterfall`, takes 34.8% of its size
  instead of 40.9%. Frames are looked for in a second way, by where a frame repeats, whatever is in it. That also finds films with sound between only some of the frames: 20 such clips are 21% smaller.
- **Samples without bytes of their own.** Capture cards write three samples of 10 bits into a word of 32 (v210, r210, v410), and hardware puts 10 bits at the top of 16 (P010). Some bits of every such word never change, and of all ways to read the word, the
  right one makes neighbors alike. 14 such clips got 35% smaller, and none takes more than 0.13% more than the same picture as plain planes.
- **Values that never come.** A film with stretched levels, or 8 bits made into 10, leaves out most values. A map of those that occur makes two such clips 26% and 27% smaller.
- **The packer chooses the inputs.** 58 samples could help to foretell one: nearby, moved in the frame before, in the other colors. All of them would be too slow, so the packer says for each plane which ones count, by what each saves and what
  it costs in time: -1.1% for 16% more work when restoring. Colors that see eight samples of the brightness around them: RGB films up to -9.7%.
- **A vector that differs from its neighbors has to pay for it**: -1.2%. The field costs less to say, and is nearer to how things move.
- **Sound with 24 bits** was 5 to 13% larger than FLAC, since words of 3 bytes were never tried and the filters took 16 bits at most. Now it's 2 to 5% smaller. The lowest bits, 8 below the mean error, are kept from the filters.

Not taken: a vector for each 8 x 8 (it gains what it costs to say), 60 sets instead of 40, the mean error of a set as context, sums from half of the samples (+0.2 to 0.4%). Two sets mixed for each sample would save 0.3 to 0.75%, for 60% more time
when restoring. As it is, a film in 1080p takes 19 to 20 cycles a byte to restore on one thread, after 12 to 17.

**Speeds had been measured at the wrong time.** The first table gave 18 to 39 frames per second for 4K with 10 bits. It was made while other programs kept the machine busy, which we knew, and wrote next to it, but we still took the conclusion
that restoring is too slow for 4K. On a quiet machine the same build restores one of these clips at 130, where the table said 18. This version does it at 116 to 126, since it foretells from more. Speeds now count only from runs that others hardly
disturbed ([quiet.py](quiet.py)).

### Functions that interfere

The question was whether several functions, added up, can reproduce data, so that only their numbers need storing. It was tried on every
kind of data here, with sums, XORs and products of periodic sequences, waves with a start and an end, Walsh functions, and matrices of low
rank. As stated it beats the engine on no real file:

| Data | Most that it gave |
|---|---|
| Text | under 50 bytes |
| Programs | 0.08% |
| Sound and measurements | 353 bytes, on pressure |
| Tables | nothing, but for hidden units (below) |
| Pictures | nothing by blocks of cosines, low rank or copies of themselves: 9% to 51% more bits than prediction, by estimate |

The reason is general. A sum of K waves obeys a recurrence with 2K terms. A predictor that adapts learns those terms from the data that it has
decoded, and pays nothing for amplitude, phase, start and end. Functions with stored numbers would win for several steady tones
under noise through a whole file (by estimate 66,000 bytes against the engine's 155,000 on made-up data), and no file here is like that.

Two relatives of the idea do pay:

- **One function with a hidden constant**: hidden units, above. sao went from 549,469 to 299,758 bytes. Its last places are an exact function of
  the whole numbers too, which would save another 21,900 bytes. That isn't built in: it only fits angles and times that were
  once packed in base 100, and the constants would have to be written into the engine.
- **The recurrence in place of the waves**: the picture predictor above, with 39 pixels where it had 9. The MRI scan went from
  177,186 to 162,787 bytes, since it was filled in from a smaller one by Fourier waves. Photos gain 0.5% to 0.8%, X-rays 0.1%. The part that
  comes from the rows above is computed for a row at a time, so decoding is no slower.

A matrix of low rank inside the mixing predictor (context by next bit) gave 0.05% to 0.7% in a trial predictor, for 15% to 20% more time there. Pixel weights from
a variogram, which would be cheaper to find than by least squares, took up to 62% more bits on scans.

### Repeats from earlier blocks

A large file is cut into blocks of 32 MiB, and none knew what the others hold. But archives of software hold the same files several times: under two names, for two versions, or in every language. Now a stretch of 512 bytes or more that was in
an earlier block is taken out ([far.h](fast/far.h)), and the block has a list that says from where in the file it is copied.

| Archive of a Linux system's | MB | Before | Now | |
|---|---:|---:|---:|---:|
| translations (/usr/share/locale) | 636 | 82,437,737 | 62,607,758 | -24.1% |
| manuals | 656 | 92,326,267 | 88,992,223 | -3.6% |
| C headers | 554 | 34,882,990 | 33,786,261 | -3.1% |
| Java | 700 | 216,126,137 | 215,003,659 | -0.5% |
| Python | 700 | 69,853,435 | 70,248,030 | +0.6% |

- **The search costs next to nothing.** It takes one thread 2 seconds for a GB, and what it takes out needn't be packed. One window of 64 bytes in 32 is remembered, chosen by its content, as programs for backups do.
- **Where blocks end is luck, and matters more than most ideas.** The Python archive got larger only since its blocks end elsewhere now. With the same ends, 19 of its 21 blocks get smaller, 2.6% in all.
- **No short block at the end.** Since a block is filled with what is left after the copies, nobody knows beforehand where the last one ends. At first each took 32 MiB, and the last what remained. Now each is as long as those that would follow
  if nothing more were copied. On 18 files of 54 to 700 MB that is 2.8% smaller than before on average, where the first way was 2.2% smaller.
- **Choosing the ends didn't help.** Files that are alike stand next to each other, so each block was made to end where the fewest short repeats cross the border, between 24 and 40 MiB: -1.4%, -0.3%, +0.5%, +2.0% and +8.3% on the five.
- **A file may change while it is packed.** The earlier place is read again to compare it, and what stands there may no longer be what was packed. So each page has a checksum from the first reading, and a page that differs isn't used.
  Without that, a test with such a file gives a packed file that can't be restored.
- **Restoring keeps to 2 GB.** All blocks are written to their places first, and the copies are made within the file, in order. A list has at most a million entries, and the block says what it takes. Into a pipe, the file is made in a temporary
  place first. From more than 1 GiB away only stretches of 32 KB are taken, since the disk may have to look for each.

### A stream that was too long to be opened at all

Whoever restores a block has to hold the texts of its streams, so they may take 192 MiB. Where the next stream didn't fit, the block ended a piece in front of it. But a stream whose text is longer than that by itself wasn't opened, and nobody
had noticed: the packed file simply stayed as large as the original. In blocks of 32 MiB that takes a stream that unpacks to more than 6 times its length, such as one large `.tar.gz` of source code.

It showed while blocks of other sizes were tried on an archive of Java: with 40 MiB for a block, one of them wasn't packed at all.

Now such a stream is taken up to the end of one of its own blocks, and the next piece goes on with the block after that, as a block of a large file does that begins [within a stream](fast/middle.h). The packer passes on the bit where that is and the
32 KB of text before it. The format hasn't changed.

| | Original | Before | Now |
|---|---:|---:|---:|
| C headers of a Linux system, 554 MB, as `.tar.gz` | 83,678,424 | 83,314,017 | 34,927,751 |
| 32 MiB from within a Java module | 33,554,432 | 32,794,051 | 13,122,144 |

It has its price: on 8 threads of a busy machine the first takes 23 seconds to pack and 42 to restore, where storing it took 9 and 0.1. That is the usual speed for source code, which is the slowest kind there is, and it is counted for the 554 MB that come out of the stream. The 25 datasets and the 101 new files have no such stream. They are at most 1 MiB long, so a benchmark of small files can't show this.

### Cut behind what was put in front

One of the 18 files, a database of virus signatures of 170 MB that is one zipped stream, came out 5% smaller or not at all, by where its blocks ended. One block in five was stored. A block that begins within a stream gets the 32 KB of text before it
[put in front](fast/middle.h), or the stream couldn't be opened. In this file these are digits, and nothing is less like digits than the packed data behind them. So the packer did there what it does where [a table ends in a program](#where-a-program-is-cut-and-what-stands-before-an-address):
it cut, and the stream had lost its beginning again. Cuts within what was put in front are left out now. The file takes 138,959,614 bytes instead of 146,694,616. The fault was as old as the cuts, and no test had data that is both.

### Columns that were taken for places

`cubic.bin`, a made-up table of 32-bit numbers that grow evenly, had become 45% larger: 726,333 bytes where there had been 501,726. The search for [places that are stored as distances](#where-a-program-is-cut-and-what-stands-before-an-address) had learned to look more closely, and saw that
such numbers repeat more often if their place is added. But the packer had already planned to read this table column by column, and adding the place breaks the columns.

Of 459 pieces of development data 193 get their distances changed, and none of those is read by columns. So data that is to be read by columns is left alone now, and nothing else changes. The size had been in the results for a day before anybody read that line, since
it is among the made-up slices, which no total includes.

## What 158 files of other kinds showed

The older development files hold few of the things that offices, cameras, hospitals and weather services write. [`dev_list.py`](dev_list.py) fetches 158 files of such kinds, 952 MB, which share nothing with the 101 files that only score but runs of numbers that count up. All came back, and
the ones that hardly got smaller told where to look.

### Streams of bzip2

They were stored as they are: a file of weather radar with 79 of them, and every `.tar.bz2`. bzip2 can be undone exactly, since what a block takes follows from its text, but for its tables of codes. The program that wrote nearly all such files finds those in four rounds from a fixed start, and so does
[`unbzip.h`](fast/unbzip.h). Where another packer chose others, as 7-Zip does, they are kept. A block is found by its mark of 48 bits, at any bit, so a file that is cut into blocks of 32 MiB, or that begins in the middle of a stream, loses one block at most. Each is packed again and compared before it counts.

| | bzip2 | Before | Now | |
|---|---:|---:|---:|---:|
| weather radar, 79 streams | 5,934,374 | 5,934,714 | 4,953,417 | -16.5% |
| a month of a mailing list | 185,463 | 185,463 | 101,848 | -45.1% |
| a 3D scan, packed with `-1` | 10,461,001 | 10,461,001 | 4,947,103 | -52.7% |
| 300 MB of C headers, as `.tar.bz2` | 33,494,073 | 33,494,073 | 19,108,671 | -42.9% |

Blocks don't depend on each other, so they are opened and packed again side by side. The search costs other files 0.1 to 0.2% more work.

### What only the file itself was tried for

Three searches ran for a file, and not for what a stream in it held: which way suits its text, whether its numbers have needless digits, and whether it has few symbols. Nobody had decided that; streams came later. So a table was packed worse once it was zipped: 61,353 bytes instead of 41,945. Of 68 zipped texts, tables
and documents, 14 got smaller, by up to 44%, and all together by 0.9%. In the same way, base64 within a stream wasn't seen: a zipped drawing with a picture in it took 862,974 bytes, and takes 432,673.

**Not solved:** a table with fixed columns, `gov-3.txt`, takes 13,508 bytes where the way for data that isn't text takes 11,876. The text's own ways aren't compared with that one if they halve the data.

### A cut in the first block of a stream

The packer [cuts](#where-a-program-is-cut-and-what-stands-before-an-address) where data changes, and sees that a packed stream goes on behind the cut if one of its blocks lies before it. If the cut was in the first block, it saw nothing, and the rest of the stream stayed packed: 44% more. A test had met this only when other tests ran before
it, because they shared a list of words that the first one made. Now each cut is looked at for a stream that crosses it, and moved to before that.

### Colors that are numbered in any order

A map or a drawing has few colors, and its picture was packed as the numbers of those colors. But sorted by their bytes, neighbors in the list have nothing to do with each other: a soft slope of 900 colors became noise. Made-up pictures with a known true order showed how much that costs, 1.4 to 1.8 times as
much, which no real file had shown.

The order is in the picture. Colors that lie next to each other often belong next to each other in the list. So the colors become knots of a net, tied by how often they are neighbors in a row, and the net's **slowest swing** gives each knot a place: what is tied closely swings together. (Mathematicians call it the
Fiedler vector; archaeologists order graves by it.) A short walk then swaps colors that are a few places apart where that brings neighbors closer.

| Made-up picture, against the same with the true order | Sorted by value | Now |
|---|---:|---:|
| 900 colors of 3 bytes | 1.54 | 1.04 |
| 900 colors of 4 bytes | 1.39 | 1.02 |
| 200 colors of 1 byte | 1.38 | 0.99 |

- An earlier attempt moved one color at a time, and got stuck: 2.04 bits between neighbors instead of 1.90.
- Two weights of the ties are tried, the root of the count, and the share of both colors' neighbors to the power of 1.5. Rows that end and begin anew tie colors by chance, 1,000 of 1,920 ties in one picture, and the first weight then folded the order in two.
- A closer order isn't always smaller, so both are packed on parts of the picture, and the smaller stays. The list has to pay for itself too: it can't be sorted any more.
- On 167 PNG files that gives 5.9%, with restoring 8.3% faster. Maps zipped for a globe viewer are 57% and 17% smaller.
- **Not solved:** some small icons get up to 5% larger, since 128 KB of pixels are now split into a picture of their own, and share nothing with the texts around it. The rule stays: without it, all 167 take 5.6% more.

### Which list of contexts fits

The packer tries its lists on 64 pieces of a text. For texts of 16 MB and more, 64 pieces of 4 KB do much better than of 1 KB: a list that needs long memory looks bad on short pieces. The wrong list had cost 1.44% there, and now costs 0.2 to 0.3%. From 2 to 4 MB it went from 1.05% to 0.28%. Between those sizes longer
pieces change nothing.

### Eighty bytes that passed for a picture

Where a recording fades out, its bytes are mostly 0, 1 and 255. Now and then 80 of them passed for a JPEG picture, and even took less that way. But taking them out shifts all that follows, so that the way for sound doesn't fit any more. Of 400 made-up sounds with a fade, 43 had got larger that way, by up to 22%. Now a
picture has to be a thousandth of the data.

A related fault cost time only. The search for a picture's table of steps began at the oldest of the last four tables of codes, which may be a chance find 20 MB back. 32 MB of joined pictures weren't packed after ten minutes. It was found when the port to Rattle was tested at the limits of its memory.

### What is packed within a text

A map for a globe viewer held 5.8 MB of text and a packed picture of 57 KB. Less than one byte in 500 of that looks unlike text, so the ways for text took all of it, and the picture stayed packed: 25% more. Files on their own had the same fault. Now 2 KB that are neither text nor in any language, with half of the bytes above
127 and a tenth below 32, are reason enough to look for packed streams first. And what lies between the streams within a stream keeps its level, since it isn't nested any deeper: one level down, the ways for text aren't tried, which cost up to 12%.

The choice between two ways for tables of numbers was made on 20 KB. From 96 KB on, a longer window decides where it's close. Below that nothing did, and one table took 14% more. Now both are packed in full there. None of 650 files got larger, for 0.1 to 0.3% more work.

Over 211 texts, the best choice of all would take 0.1% less than ours. An estimate for one of the ways that still loses now and then (numbers as differences) doesn't tell where: it said 0.67 for a file that would gain, and 0.29 for one that would take 45% more.

### Drawn pictures: ask the neighbors

GIF and PNG files of windows, maps and diagrams were where paq8px was furthest ahead: seven GIFs took it 59,370 bytes, and us 102,906. Such pictures aren't soft. A pixel is mostly *the same*
as one of its neighbors, or a color that has followed this neighborhood before. The coder for pictures guesses a value in between, which means nothing for numbers of colors, and the predictor
from last bytes knew the bytes to the left, but the row above only as another byte.

So the predictor from last bytes got two more lists of contexts, one for pixels of one byte and one for those of 2 to 4 bytes. Each context is the hash of a set of neighbors, up to 16 of them
in three rows. The sets weren't chosen by hand: starting from sensible ones, a search changed one neighbor at a time and kept what made half of 400 system pictures smaller. The other half gained as much
(7.0% and 7.2% beyond the first sets), so the sets don't fit just those pictures.

Three questions took longer than the contexts:

- **How long is a row?** Periods in the values of bytes are weak where most of a picture is empty. Edges are better: the same eight bytes around an edge come back exactly one row later. 64 edges
  vote for the distances to where they do, rare ones with more weight. Round shapes make a row seem a pixel longer or shorter, so the middle of the peak counts, and of a row and its multiples the shortest.
- **Does it pay?** At first windows of the picture had to come near the size that the usual way took for all of it. That told next to nothing, as a window learns from scratch.
  Now the usual list packs the same windows. Below 0.96 of that, the neighbors won 295 of 304 times.
- **When to ask?** Asked last, everything had been packed before by the usual list, for nothing. Now the question comes where that list is chosen, and where the answer is clear, only the neighbors pack.

| | Smaller by | Packing work | Restoring work |
|---|---:|---:|---:|
| 226 pictures of at most 256 colors, bare | 19.9% | +14% | |
| 171 pictures of more colors, bare | 6.7% | +30% | |
| 167 PNG files | 7.4% | +12% | -2% |
| 158 files of other kinds | 1.0% (GIFs 24% to 36%) | +10% | -3% |
| 193 development files, hardly any pictures | 0 | +2.7% | 0 |

No file got larger by more than 0.1%. Starting weights learned from 300 other pictures brought only 0.2%.

### Text with something else in it

Where the data isn't text but the contexts for text fit best (web pages with packed parts, maps, resource files of browsers), two windows chose between sorting and last bytes, and they
were wrong for 16 of 23. Below 1 MB both ways now pack all of it, and from there on it's last bytes. Resource files got 16% to 19% smaller, and a PDF 20%.

### Words that stand as far back as before

Against paq8px the lag grew with the length of a text: what had been seen wasn't used as well as it could be. In texts that repeat a lot, more than 80% of the bits went where a repeat breaks off, mostly at a
number that is new there. But new numbers are named again, and that follows a pattern. A line of a CAD file gives a new point, and the lines after it name that point after 4 words, 9 words, 4 words.

So each word is also noted as a distance: how many words ago the same one stood, or 0 if it is new. These distances repeat where the words don't. The last six of them, or the last three, foretell
the next, and that names the word. Nothing has to be known about the format.

| | Without | With distances | |
|---|---:|---:|---:|
| Map for a globe viewer (`gov-0.kmz`) | 70,965 | 53,240 | -25.0% |
| Packed text (`gov-1.gz`) | 237,334 | 188,271 | -20.7% |
| CAD model (`chip.step`) | 18,135 | 14,594 | -19.5% |
| Settings in JSON | 5,076 | 4,629 | -8.8% |
| Drawing (`gov-0.eps`) | 15,539 | 14,435 | -7.1% |

Without: the same version with distances switched off. They change 19 of 351 files.

- **As one more input for the mixer it brought a third of that** (CAD model -7.6%). It had to take the place of the longest match: where there is none, or where the match was right less often of late (-18.4%).
- **Some words change their distance each time**, as the time in a log does. What was foretold there was always wrong, and since it had been right elsewhere, it was believed: a very regular log grew from 2,943 bytes
  to 5,350. Now an entry whose distance changed three times in a row keeps silent until it was right once.
- **When?** The packer tries it on 64 KB. What counts is the share of the hard bytes that it foretells, those that the last byte after the same four misses. From 10% on it is used. Bytes won out of all bytes was a worse sign: it chose 57 files, and some of those got larger.
- **What does it cost?** Nothing where it's off, as that is a function of its own. Where it's on, restoring takes 5% to 13% longer, and packing a little more.

### Numbers near to the last ones

To a predictor of bytes, 228155.66 and 228169.61 are two texts that part at the fifth digit. That the second is the first and a step of about 14 can't be seen in bytes. So for each number in a row of text, three
expectations are kept as text: the number above it, that number and its last step, and one by a companion, which is another column that rises and falls with it. Each keeps count of how many digits it got wrong of
late. The one that was best names a digit, and that digit, with how far along the number we are and how good it has been, takes the place of one of the contexts. So nothing is claimed; the predictor learns what such a
digit is worth.

| | Without | With | |
|---|---:|---:|---:|
| Points of a survey (`gov-1.txt`) | 54,684 | 46,236 | -15.4% |
| Colors of skin (a table of 3 numbers and a class) | 67,536 | 60,832 | -9.9% |
| Table of counts (`gov-3.txt`) | 8,893 | 8,132 | -8.6% |
| Pixels of satellites, as a table | 33,812 | 31,468 | -6.9% |
| Drawing (`gov-0.eps`) | 15,446 | 14,435 | -6.5% |

- **Which column is a companion** is found by the packer, for up to 128 columns, and takes a byte or two each. Two of these tables gain by nothing else.
- **When?** Where digits are at least a tenth of the text and at least 3% of their bits are saved on 64 KB. That is so in 47 of 351 files.
- **What does it cost?** Restoring takes 13% to 27% more instructions where it's on (five tables). Some other files used to go to the coder for tables and are now smaller here, but take up to twice as long.
- **What didn't help:** eight other places among the contexts, the whole next digit instead of its context, a slower count of errors, and the best of all three expectations in both contexts.

### Columns that follow from others, exactly

A table of a census has totals: column 47 is column 12 less column 30. The arithmetic of [arith.h](fast/arith.h) only looked at the last few numbers. To test all pairs of 128 columns on all rows is slow, but there is
a cheap way: give each row a random odd number, and fold each column into the sum of its values times those numbers, in 64 bits. Whatever holds for the columns, a = b + c, holds for these sums, and what holds for the
sums by chance is rare. So each pair is one addition and a look into a hash table, and what is found there is checked on the rows themselves. The last row counts as 128 more columns, so a balance is found as well.

| | Without | With | |
|---|---:|---:|---:|
| Table of counts (`gov-3.txt`) | 10,973 | 8,132 | -25.9% |
| Another one (`gov-7.txt`) | 8,060 | 6,679 | -17.1% |
| Earthquakes in JSON (`quakes.geojson`) | 26,760 | 26,488 | -1.0% |

- **It's rare**: 9 of 351 files change. But the search costs little, and where it finds nothing, nothing is written.
- **Right-aligned tables** first showed no gain. The blanks before a total weren't foretold, and their number says how long it is. An error of one in counting them hid all of the gain, until the cost was summed by column.
- **Not in binary data.** None of 246 binary files has a field that is the sum or the difference of two others in 32 KB. The search for that was tried on made-up tables first, since one that finds nothing proves nothing.
  My first attempt had kept 16 bits of the sums and "found" relations everywhere.
- **Sums of more than two columns** (by elimination) would only help `gov-3.txt`, by about 9%.

### Asked too late

A match of 12 bytes or more is asked first, for one decision, and only if it is wrong the contexts come. That is why long repeats are fast. But where a relation between numbers is sure of another digit, the match is
wrong for certain, and each such digit cost up to 11 bits. In one log where every number counts up, 959 of the 1,346 dearest digits were such. Now it is counted how often matches of that length and relations of that kind were right, and
the better one is asked first.

| | Before the distances | With them | Now |
|---|---:|---:|---:|
| 12 regular logs of 2.4 MB, one thread | 32,334 | 28,618 | 17,408 |
| The same on 16 threads | 35,304 | 32,784 | 18,526 |

These logs are made up. On 351 real files it is 0.02% on average, at best 3.3% (`gov-6.txt`), and at worst 0.7% the wrong way.

It was found through a test that failed: long data in parts may only take 4% more than on one thread, and one log took 11% more. The limit was kept. Looking for the cause, four explanations turned out wrong, one
after the other, and one change of a setting made that very test pass, by 20%, but only with a factor of 3: with 2.5 and with 4 it did nothing, and real files got larger. That was luck. The twelve other logs were made to tell the two apart.

### Parts were told what they knew

On several threads, long data is packed in parts, and the packer names stretches that another part has too. On 8 threads a map took 73,721 bytes, and on one 51,187. The parts weren't to blame: its two halves, packed
apart from each other, take 51,843. What cost so much was the naming. A stretch was named if it was longer than the part's own match, even if that covered nearly all of it. In a map whose lines come again and again, that
happened 10,520 times, for 2 to 5 bytes each, and every time a match that worked gave way.

Now a stretch isn't named as long as the part's own match goes on. The map takes 55,108 bytes on 8 threads. Archives, for which naming was made, are as small as before. The format is the same.

### Distances that are right where all else fails

The longest match knows most bytes, but not the ones where it breaks off. In a file of records those come at the same places each time, and there the last record would have known: in a map, `</Folder>` follows
after five times `<Placemark>`, as it did 8,100 bytes earlier. So a few distances are kept, and not for how long they match, but for how often they were right at bytes that nobody else foretold. They have a say
only where a long match is about to be believed and says something else.

- One map (`gov-1.kmz`) got 24% smaller, diagrams in PNG 2% to 7%, and everything else is almost unchanged. It takes 0.1% more work when packing.
- **Pictures:** of the two lists of contexts for pictures, only the one for pixels of one byte uses them. In the other they gained 0.1%, and made films of a page that stands still 0.8% to 1.3% larger. The tests of those films
  showed it, and seven rules that were to keep both gains failed to.

### Drawings that are held like photographs

A scanned plan or a map in a JPEG file is no photograph. A photograph has few of the fine numbers in a block of 8 x 8 points, and those are best foretold from still finer ones. A drawing is made of paper and ink, two levels with
sharp edges between them, and has nearly all 63 numbers. There the coarse ones foretell the fine ones, with size and sign: turned back into points they give a blurred block. Set each point to the level it is nearer to,
turn the outcome into cosines again, and its finer numbers are a good guess at those still to come. The coarser ones are known, so they are put back, and the points are set to two levels once more.

In a drawing, whole blocks also come again, such as a letter or the corner of a frame at the same place of the grid. They are kept in a list, and a block may say "as that one".

| 82 JPEG files | |
|---|---:|
| All together | 5,110,763 to 4,449,401 bytes |
| Average by file | -12.8% |
| Photographs among them | unchanged |
| Packing work | +4% |
| Restoring work | +10%, at worst +65% |

- **Which way a block goes** is told by its last number: from the 40th on it goes from coarse to fine. Limits from 36 to 44 gave the same, and to take all blocks was 1.3% worse.
- **Four colors**, as printers use them, weren't recognized before.

### Where paq8px gets its lead

For long the lag was only known by file. A private copy of paq8px that writes down the cost of each byte put both side by side, and two beliefs fell. The lead isn't won at the start of a file, while we still learn: it is 1% to
19% after 20 KB, and 25% to 75% at the end. And it isn't spread over the text. In a log, 6,360 of the 7,570 bytes of its lead were digits, in a CAD file 3,351 of 4,339, mostly in fields whose values come in the same order again.

So a program tried all combinations of up to three facts about a place, each as one more voice, on the bytes and costs of 50 texts with numbers. The best was: the shape of the line up to here, the last value of this field, and the shape
of an earlier line.

### What came after the same values

That became a predictor. A field often runs through the same values again: a schedule that repeats, a clock that shows .96 after .78 each time. It looks for the last time when the same field, after the same values, stood where we are now.

| | Without | With | |
|---|---:|---:|---:|
| 12 regular logs | 17,397 | 14,914 | -14.3% |
| Logs of a public office (`gov-0.log` to `gov-3.log`) | 128,187 | 123,162 | -3.9% |
| CAD model (`chip.step`) | 14,594 | 14,363 | -1.6% |
| 158 files of other kinds | 25,222,570 | 25,217,342 | 0.1% on average by file |

- **It takes less time than before.** Alone it would cost 5% to 8% more work. But [numbers near to the last ones](#numbers-near-to-the-last-ones) are after the same digits and take twice the work. Where this one is on, that one is off:
  a little less is gained, and the logs take 5% to 7% less work each way.
- **I looked for the work in the wrong place.** A second form, with one lookup for each field and not for each byte, was no faster and packed worse. Only a count of instructions by source line showed where they go.
- **A made-up log found a mistake that the real ones hid.** Three of its fields follow from their last values, and still it got 4% larger. By cost per field, two of them were nearly free, but the one behind a word that changes took 1.9
  bits, not 0.5: the word counted as part of the line's shape, so the last value came from the last line with that word. Now one key goes by the words, and the other reads each as just "a word".
- **When?** At least an eighth of the text has to be digits, a sixteenth of the bytes has to be hard to foretell, and of those it has to win at least 9%, beyond what the last byte after the same eight says. Without these questions, a tenth
  more work went into maps that gained nothing.

### Faults found while this was checked

- **Data was lost.** A long stream is cut, so that its text fits into memory, and a mark says where. If that text held some noise, it was searched for packed data, one level deeper, and as there was none, the mark was taken back.
  The rest of the file was missing, packing said nothing, and restoring refused. Of 300 made-up archives of logs with a little noise, 172 were lost. No published version has this fault. It was found by the port to Rattle, whose
  archives are compared with those of C. Now a call that may not cut keeps the mark to itself.
- **Signals that visit all values were stored.** If each value of a byte is as common as the others and nothing repeats, data passed for noise. But a signal may wander through all values in small steps: 1,000,000 bytes stayed 1,000,012, where the
  information in them is 510,933. Now it is asked first whether bytes tell of each other, by counting pairs of their upper halves at eight distances. They take 525,585. Of 313 real files, 14 get as far as that question, and none changed.
- **200 bytes can hold 180 MB.** Such a stream was opened and all of it packed, for 16 seconds, to save 200 bytes. A block now stays shut if it holds more than 20,000 times its size.

### What didn't help

- A milder limit for sorting against last bytes within packed streams: no effect on 278 files.
- All searches one level deeper for pictures within archives: packing took 5 to 7% longer, and one picture got larger. Only the search for few colors goes that deep now.
- **Known gap:** a packed picture that is packed again, in a zip file, mostly begins with a block that isn't packed at all. Such streams aren't recognized. In 148 MB of archives that concerned 5 different files, which could save 53 KB.
- **What became of a byte's forebears.** Along a match each byte inherits how often the bytes that it repeats had themselves been a surprise. Two maps for a globe viewer got 11% and 13% smaller,
  but everything else 0.03% to 0.2%, for 3% to 6% more work when restoring, and one log got 4% larger. Not worth its time.
- **The number of the color channel** as part of the contexts for pixels: 0.1% worse than without.
- **Contexts that skip the numbers woven into text**, as PDF pages have between their letters: from 6.6% smaller to 1.8% larger there, and mostly larger elsewhere, by up to 26%. Taking the
  numbers out into a stream of their own gave nothing either (76,047 bytes against 74,879).
- **Line breaks that a program put in** (Word breaks RTF after 255 characters, which cost 19% of one file) are too rare for a way of their own: in 60,000 system files and 158 development files,
  practically only RTF had them.
- **Judging pictures by windows that are learned from together** wasn't better than by separate ones.

### A match breaks at the same places each time

A long repeat is cheap until it ends. In a log, each record repeats the last one up to the number that is new, and there the predictor was sure of the wrong byte: about 10 bits each time. How long the match had been and what the last two bytes
were didn't tell. But the place is the same each time. So it is also counted how often matches were right after bytes of this **form**: the last 16, with each digit read as the same sign. `at 12:07:3` and `at 12:08:1` have one form.
It took the place of two other counters.

The same form settles quarrels. Several voices may contradict the match: a sum that a row has to give, a word as far back as before, a kept distance. For each of them it is now counted by form who was right when they disagreed.

And where a match is sure, it may be surer. Probabilities had 12 bits, so each byte of a repeat cost at least 0.00035 bits, which is 44 bytes for each MB. They now go on to 24 bits where the predictor is that certain.

| | Published | Before | Now | |
|---|---:|---:|---:|---:|
| 12 regular logs, 29.6 MB | 32,334 | 14,914 | 12,475 | -16.4% |
| Map for a globe viewer (`gov-0.kmz`) | 76,241 | 38,921 | 27,011 | -30.6% |
| Another one (`gov-1.kmz`) | 19,048 | 10,668 | 6,683 | -37.4% |
| 158 files of other kinds, average by file | | | | -0.7% |
| 193 other pieces of development data, average | | | | -0.3% |
| 40 programs, average | | | | +0.1% |

Before: the state with all that is described above. It takes 1% more instructions than that to pack and to restore.

- **Everything is a trade:** the largest loss is 1.7%, for a 3D shape (`brainstem.glb`).
- **The finer probabilities had a trap.** Where the coder's two bounds are closer than 2^24, a rare answer had no room at all, and the restorer would have read something else. No file had shown it, but a test with made-up bounds did, 33,369 times in 200,000. One is now taken
  off, which leaves room.
- **What didn't help:** a finer scale from further below, other speeds for the counters, and more forms.

### Pictures of points

Scanned pages in PDF files are black and white. They are packed as fax machines do (ITU-T T.6), or stand there as rows of bits, such as the small pictures of letters that a scanner's program found on the page. Both were noise to the engine.

- **How they are found.** Not by the names that PDF has for them. Text ends, other bytes begin, and numbers in the text before give a width and a height. A fax has to come out right with one of these numbers as its width, to the last code. For rows of bits, the bits have to agree
  with those above them, and the pair of numbers that fits most of the pictures in the file is taken.
- **How a fax comes back.** A row is told by where its colors change, seen from the row above, and there is one way to write it. Almost: where a run of the row above has nothing below it, some programs look ahead and write a run at once, and others don't. Both ways are known,
  and the packer writes each row again to see which one it was.
- **How the points are coded.** One at a time, all pictures of a file by the same predictor, so the thousandth letter `e` is cheap. Eight neighborhoods of points above and to the left each say what usually came, and weights mix them. White paper is one question for eight points.

| | Before | Now | |
|---|---:|---:|---:|
| `gov-5.pdf`, first 600 KB | 431,568 | 268,738 | -37.7% |
| `gov-4.pdf`, first 600 KB | 319,672 | 249,149 | -22.1% |
| `gov-2.pdf` | 134,225 | 106,839 | -20.4% |
| `gov-6.pdf` | 14,344 | 12,821 | -10.6% |

- **An empty run gave the way back away.** In 4 of 150 made-up files a row held a run of length 0 in its middle. That can be read, but nobody writes it, so it came out differently. A row may only begin or end with one now. Since then 25,242 pictures of such files came back.
- **Names in Cyrillic letters** passed for pictures. In UTF-8 every other byte of such a word is nearly the same, which looks like two columns of points, and in a list there may be a date before it whose numbers fit. That made a list 3% larger. Bytes that make up proper letters are left alone now.
- **Tried and left out, for speed:** a second set of weights, a last correction and matches by neighborhood, for 0.5% each, and tables twice as large, for 0.9%.
- **Known gaps:** TIFF files, since their sizes aren't written as text, the older form of fax (T.4), and rows that begin at whole bytes.

### Photos as the camera's sensor saw them

Raw films were recognized by the frame before, which a single photo doesn't have. So photos in raw formats went to the coders for numbers, which don't know that red, green and blue take turns. That is now seen
from the data ([still.h](fast/still.h)): each point is like the ones two to the left and two rows above, and not like its neighbors. Two of the four places in a cell are alike. No other data that we have looks like that.

| Raw photo | Original | Published | Now | |
|---|---:|---:|---:|---:|
| Pentax, DNG | 20,079,134 | 10,687,953 | 9,147,861 | -14.4% |
| Olympus | 22,052,992 | 10,183,497 | 9,149,260 | -10.2% |
| Google, DNG | 24,479,668 | 6,846,719 | 6,490,274 | -5.2% |
| DJI, DNG | 24,524,288 | 10,144,613 | 9,760,410 | -3.8% |
| Leica, DNG | 18,324,480 | 6,556,632 | 6,389,482 | -2.6% |
| Fujifilm | 25,326,928 | 13,655,216 | 13,654,867 | 0.0% |

Fujifilm's sensors have cells of 6 x 6, which aren't known yet. Six more photos (Canon, Nikon, Panasonic, Sony and another Pentax) are packed by the camera itself, in ways that aren't opened, and only get 4% to 22% smaller than that. The one from Olympus had lost 6% already by the changes before this one.

### Which of two channels comes first

Whether two numbers belong together was judged with a pair that began at the first one. After a short header that may be the right channel of one sample and the left one of the next. So a sound was taken as one channel, and took 16% more. Now it is found first where a pair
begins. And as one channel learns faster than two, one has to win by 1% in the short trial to be believed. Over 22 sounds that costs nothing.

### The race that ended too early

For text and programs, several lists of contexts run side by side on the first bytes, and those that fall behind are dropped. A list that was 32 bytes behind after 2 KB was out, and the one that won took 17% more for all of a program. From 256 KB on, more is at
stake and the race is a small part of the work, so lists may stay further behind. Over 632 files of 128 KB and more it gains 0.12% on average. To let all of them run to the end wasn't better.

### A sample can't know what is learned later

Whether data is worth sorting or foretelling by its last bytes is judged from windows of it, which must promise a certain part less than what the plan before took. For short data that was too strict: a window of 16 KB knows nothing yet that the
predictor learns from the whole. Up to 1 MiB the windows may now promise 12% more than before. Of 443 files three change, and all three get smaller: a raw photo's first 600 KB by 9.9%, two others by 18% and 5.5%. The work stays the same.

### Nine megabytes that nobody recognized

In noise, only stretches that come again can be left out, and the table that finds them held the last 17 MiB. So 9 MiB that came again 20 MiB later were stored twice, though both lay in one block. Data of more than 4 MiB has a second table now,
with one word in 16, chosen by the word itself, which reaches back over all of the block.

### Faults found by the checks of this version

- **Numbers rounded twice came out a third larger**, 217,153 bytes instead of 165,329, if they were 8 bytes wide: the trial compared them with the coder for few colors, but only looked for numbers of up to 4 bytes.
- **A film that shows one picture all the time** was taken for a film without asking whether the usual ways do better. For a short one of small frames they did, by 2.4%. Now both are tried.
- **Lists that nobody counted.** What a block copies from earlier ones waits until those are written, and the block itself is done by then. With many threads and a slow disk, 20 full lists could have taken half a gigabyte beyond the 2 GB that are promised. No file did that; it was
  found by reading. They are counted now.
- **A test that proved less than it said.** One was to show that each list is chosen where it is the best, also from the end to the start. For one kind of its data the choice was 10% off, and the data wasn't what the comment said. With better data it also asks that no choice
  is more than 8% off, and the version before fails it.
- **A damaged fax crashed the decoder.** Which of the numbers before a picture tells its size is itself a number in the file. It was only held against how large it may be, so a damaged one below 0 led to a place in front of an array. No whole file could do that, but what is damaged has to be
  refused. A test that damages each of its files six times had shown it by luck. Looking for the same slip elsewhere showed one more, a shift by a number below 0 in streams of bzip2.
- **Damage is tested far more often now.** `tests/hurt.c` restores damaged files within one process, with checks of every access. It goes through the bytes at the start of each file one after the other, since that is where the settings are, and then changes any. Before the
  repair, 180,000 files that were changed anywhere showed the first fault three times and the second never, and 32,000 changes of the first bytes showed both. Since then 900,000 files have shown nothing.

## After the version of 2026-12-29

What follows came with the version of 2026-12-31. "Before" is the version of 2026-12-29.

### Two opinions for short data

No list of contexts learns enough from 100 KB. A second one that learns beside the first, with contexts that were searched to go with it, has a say wherever a bit is coded, and two weights that are learned from the data mix the two. What the first list is sure of, it codes alone.
It is used from 2 to 128 KB. With 1 MB as the limit, 126 files took 0.65% less on average, but packing took 30% more work and restoring 52%. With 128 KB it is 0.24% for 1.5% and 2%.

What it costs shows on single files: `osdb`, a database table, takes 67% more work to restore for 138 bytes less, since one of its parts has 102,693 bytes. A test on the first quarter of each part, with and without the second opinion,
takes more packing work than it saves. The gain is 1% to 2.6% at every length, so a smaller limit doesn't pick the better half either. So it stays.

### The column, not the number of the field

Fields were numbered by the signs between them, so a comma within quotes moved all that followed. Now the commonest sign of a line, outside of quotes, is what separates columns, and once eight lines in a row agree on how many there are, each column has numbers of its own.
With one line instead of eight, a log got 4.9% larger, since lines of text agree by chance too. Counting numbers got a third key: the byte in front of a number, and how often that came since a number last followed it. It may only speak if it says something else than the first two,
otherwise a spreadsheet grew by 2.7%.

| | Original | Before | Now | |
|---|---:|---:|---:|---:|
| Drawing of a part, STEP | 600,000 | 14,003 | 12,897 | -7.9% |
| Chess games | 600,000 | 74,933 | 72,008 | -3.9% |
| Earthquakes, GeoJSON | 600,000 | 26,161 | 25,614 | -2.1% |

### What a surface knows about itself

Things in three dimensions are stored as lists of numbers that follow from each other in ways no predictor of bytes can see.

- **Directions have length 1.** Of three or four numbers whose squares add up to 1, the last one follows from the others, but for its sign and its rounding. Runs of such vectors are found by arithmetic alone, and the last number is replaced by its sign and by how many floats it is off
  ([vectors.h](fast/vectors.h)).
- **Triangles share edges.** A list of triangles names three corners each. Most lie against an earlier one, and run along the shared edge the other way. So the open edges give a few guesses for each corner, beside the highest number yet plus one ([corners.h](fast/corners.h)).

| Model, glTF | Original | Before | Now | |
|---|---:|---:|---:|---:|
| Chess set | 35,656,984 | 6,917,016 | 5,544,617 | -19.8% |
| Toy car | 5,422,412 | 3,279,261 | 2,936,829 | -10.4% |
| Walking robot | 3,194,848 | 674,447 | 531,603 | -21.2% |
| Shader ball | 2,513,656 | 770,897 | 610,231 | -20.8% |
| Radio | 153,844 | 83,035 | 70,074 | -15.6% |

Neither looks at the format of the file. What didn't help: foretelling the *positions* of corners from the triangle next to them. One of four models gained 0.9%, and the others lost 8% to 48%. The numbers are in no order that a parallelogram knows, and what is next to them in the file says more.

### A list that looked like triangles

Small numbers of 16 bits, as tables in programs have, share "edges" by chance. No development file showed it, but two of the files kept for scoring grew by 7.9% and 6.6%. Now 1,024 triangles from the middle of each list are coded both ways, and a list is only taken if it needs less than
four fifths. In 9,000 system files that separates the 6 real lists (0.57 and less) from 47 false ones (1.2 and more). It is the same lesson as before: a choice that is taken without a trial is where files get larger.

### Pages that were sorted

Whether short text is better foretold by its last bytes than sorted was decided from two windows, which can't show what is learned later. Below 512 KB it is tried in full now, but only where 8% of the bytes are digits: sorting knows no arithmetic, and prose never gained. Two PostScript files
of 131 and 79 KB take 14.9% and 13.8% less, and the text of a PDF's page, by itself, 19.9%.

### Steps between numbers

Measured values have few different steps. The path of a research ship, printed with six decimals, comes from floats of 32 bits, so each position differs from the last by 31, 38, 30 or 15 in the last place, and seldom by
anything else. A coder that goes digit by digit has to learn that anew for each last digit. So each place in a table now keeps its last 15 steps and which came after which, and they say how likely each digit is
([token.h](fast/token.h)).

What they say is one more voice in the mix, with a weight of its own that is learned. Three other ways were worse:

| On 8 texts that are coded as tokens | Size |
|---|---:|
| A symbol of its own first, "which step is it?", wherever its cost so far was lower | -1.4%, but one table 23% larger |
| The same, by a wider margin | on 39 texts -0.48% on average instead of -0.64%, and that table still 14% larger |
| As a relation that `arith.h` may find: the step that came after this one last time, in five places | nothing (-0.002% to +0.019% on 139 texts) |
| As a voice in the mix for each digit | -2.4%, none larger |

With all 139 texts coded as tokens, 136 get smaller and none larger, by 1.1% on average. The ship's path takes 23.6% less, two other tables of measurements 13.0% and 6.0%. Of 59 texts that were held back until the end, the two
that are coded this way take 14.6% and 11.3% less.

### Bets that are checked

Tokens learn slowly, so where they came near on 32 KB, they were taken to win in the end. With the steps they came near more often, and a drawing got 10.7% larger. Now such a bet is checked on twice as much. In 722
made-up texts that changes 14, nine for the better (up to 12.5%) and five for the worse (up to 5.3%). In texts of 512 KB and more it is won more often, so there tokens may still be 8% behind, and not 3%.

These windows also asked for the second opinion where the whole text is too long to get one. Coding them the way the whole text will be coded saves 0.7% of the packing work on 183 files and changes no result.

### A race that goes on while it is close

The list of contexts for long data is chosen in a race on short pieces. On long binary files a third of what a perfect choice would bring is won by letting it go on over 16 more pieces while two lists are close: 0.05% on 183 files
for 1% more work, and a disk image that had become 2.1% larger is back. In made-up mixtures of two kinds of data, 38 of 120 get smaller and none larger; of 240 others, 12 smaller and 4 larger.

### Sixteen bytes that always said the same

Codes for words stand on bytes that a text doesn't use, and 16 bytes told which. In plain text they are always the same ones, so now only that is said: 0.68% on 632 files of 300 bytes to 128 KB.

### Memory that came back with holes

The port to Rattle found that restoring a table with very many columns took more memory than its block says: 103 MB instead of 90 in the published version. All tables were counted, but the C library keeps freed memory once a
large piece was given back, and tables that grow leave holes in it. Now they are allocated once, and when restoring, large pieces go back to the system at once. That costs up to 2.5% of the time on 16 threads and nothing on one.

### Numbers by place

Many texts count. The number of a line goes up by one, a time by a step, an angle by nearly the same from line to line, and a line that names another one mostly means the one before. Contexts of bytes only see
digits that never came in this order. So each number of a text gets a place, and each place its own rule: as it is, less the one at this place before, less what the last step leads to, less the number before it in
the line, or by the difference between the two steps. What is written is how far a number is from the one that its rule foretells. A number that wouldn't come back byte by byte stays as it is, behind a mark.

- A place is told by one of three things: its order in the line and the two bytes before it, only those two bytes, or all that stands since the last number. No one of the three is best everywhere. Trials choose.
- An estimate finds the rules, from how often a value came at its place. It is good at that, but it often errs between the three kinds of places. So all that come within 40% of the best are packed
  as a trial, 32 KB first and 64 KB if in doubt. After the first 32 KB, a result that is 1% smaller at least goes on. Of 17 files with two looks, the six that fell short of that failed the second one as well.
- Digits before a number count as one and the same digit. With the last digit of the number before as part of the place, places split tenfold, and a table took 66,119 bytes instead of 32,909.
- Made for all texts with numbers: `Pencil-Generic.gdyn` 55% smaller, a color table 29%, a table of a government site 29%, a STEP file 27%, a table of a statistical distribution 22%. Over the 158 development
  files, the mean gap to paq8px went from 2.67% to 1.95%. It costs 3.3% more packing work on 183 files, 1.2% on 632 short ones, and restoring takes 1% less.
- Logs don't gain. Their times cost less as they are than as differences.
- Rules that change along the text, one set for each of 16 parts, were worse, also with a common set to begin with.
- A trial must not leave anything behind. Results of short data are kept, so that nothing is packed twice, and a result from a trial, which leaves out the second opinion, was taken for the real one. One file
  got 2.75% larger although the trial had said no.

### Films, the third time

Made on clips for tuning only, each size against the version before the step. The 21 scored clips were measured once, at the end: 0.21% smaller in all, 11 of them smaller, by up to 2.7%, and 10 larger, by 0.6% at most. All are still smaller than the best other format, by 14.9% in total.

- **Weights that depend on the place.** Cameras, codecs and scalers leave patterns that repeat every few columns and rows. Each place in such a small period gets a small change of its own to the weights and to how wide the errors are taken to be: -0.9% on 405 films, up to -14.7%.
  The packer keeps these changes in mind when it chooses the weights of a unit: another -0.1%, and -9 to -10% on short films of a camera in RGB.
- **Colors by place.** In films with full height of color, what a plane has in common with the planes before it goes by places as well: camera masters -2.3 to -5.4%, for 9 to 18% more work when restoring them.
- **Colors that were made from fewer.** Red, green and blue that came from a film with halved colors take twice the room for nothing. The source is found again and packed instead: 135 such films -44.4%, one is 97 bytes larger.
- **Black bars** above and below a picture hid where its frames begin. 256 films with bars are 1.0% smaller and take 23.5% less work to pack, though five kinds of them got larger, by 20.5% at most.
- **Small films** of 10, 12 or 14 bits without gaps are looked for from 1 MiB on, not from 4: 314 pieces -5.1%.
- **Speed.** Lines are put together 64 bytes at a time, 16 samples are foretold at once, and what comes next is fetched ahead. In turns with the version before, on 8 threads, each of the 21 scored clips restores 5% to 33% faster and packs 2% to 31% faster. The two camera masters, 7% and 16% faster to restore, still don't play in real time.

### Threads for one file

One file at a time used few of 16 threads. Two things changed that for files that hold packed streams. Other threads now look ahead for the next deflate stream while one is still being rebuilt, and the parts that an
opened file falls into are packed side by side. 33 files of 2 to 20 MB (254 MB) took 46.9 s to pack on 8 threads, then 42.6 s with the first and 38.4 s with both. Starting the searches ahead as well gave 4% more
and isn't built in.

### What didn't help this time

- **Words of binary data differenced in place,** before the predictor of last bytes: 0.07% on average over 102 files, nearly all from one scan.
- **The second opinion for long data too,** only at bytes that aren't sure: 0.36% on 183 files for 18% more packing work and 23% more restoring work.

- **More samples for choosing the list of contexts**, 32 or 64 pieces instead of 16 for data of 256 KB to 2 MB: 0.14% to 0.19% less for 7% to 17% more packing work.
- **Larger tables for where matches end**, or other rates for them: 0.006% at most.
- **Trials with the second opinion too:** 1 of 632 short files changes, and it gets larger.
- **All ways for all short texts:** 0.012% on average over 632 files.
- **Checksums of network packets** could all be left out, but that is 1.2% of one file.
- **Where paq8px gets its lead now:** on 24 texts and tables, places where we were wrongly sure of a byte make up 14% of the lag. The rest is spread over all bytes, so no single new voice will close it.
- **Taking paq8px apart** on logs and tables, where it leads by 11% to 26%. Without its 71 contexts of words and fields it gets 5.2% and 7.7% larger on two logs, 1.8% on a CSV file and 2.0% on GeoJSON. But no group of them
  is worth more than 1.6% there: words with some skipped 1.1% and 1.6%, plain words 0.3% and 0.5%, fields under the fields of the line above 0.2%. Its other parts are worth 1.4% at most on the logs, and tables 3.4% on the CSV file. Its lead
  is made of very many small votes.
- **Its tokens in our list:** words that include numbers, and pairs with one to four skipped, 20 candidates at each of 12 places. On 51 logs, tables and files full of digits the best three save 0.30%.
- **Kerning numbers in PDF pages** stand between the letters of a word, so contexts of letters break. On the pages of two files we are 44% and 35% behind paq8px. Taken out and coded as ranks by the letters on both
  sides, with the letters and the new numbers apart: 5.4% larger on one, 1.5% smaller on the other, and up to 11% larger on seven PostScript files. What the letters save, the ranks cost.
- **Moves that go back** in PDF pages: only 121 of 1,563 are minus the sum of the moves since the line began.
- **Numbers of Excel cells:** row and column numbers, types and string numbers take 3% to 11% of what five files pack to, and most of them count or repeat. Told outright what a record holds, the predictor of last bytes
  saved 1.6% to 5%. Not built in: it would need to know the format.

## After the version of 2026-12-31

What follows came with the version of 2027-01-01. "Before" is the version of 2026-12-31. On 183 development files it takes 0.40% fewer bytes in all and 4.0% less work to pack. Nearly all of the bytes come from a few files with measurements and scans:
of the 101 new files only one changed, `air.nc`, which is 7.8% smaller.

### A count that was scaled

An instrument counts. What it counted is multiplied by a step, a background is taken off that changes slowly from place to place, and the result is rounded to a float. Of the whole numbers nothing is left to see: a survey's picture of the sky
looks like noise of 7.3 bits in each pixel. But within any few neighbors the floats still lie on a line, one step apart, and only where that line begins drifts.

So the step is found from the differences of neighbors, and the length of a row from how the steps of the columns come again. Then the steps and the background, a coarse grid with straight lines between its knots, are fitted to the whole picture.
What is stored is the whole numbers, which are a picture of their own, the steps, the knots, and for each float by how many of its last places the line missed it, which is mostly 0. Restoring takes sums and products of whole numbers only,
so it gives the same on any machine. This is the 35th way to pack ([calib.h](fast/calib.h)), and the restorer in Rattle has it too, with its theorem.
The port found a fault in it before it was published: for the bytes around the picture the packer counted less memory than restoring holds.

| Picture of the sky, 32-bit floats | Original | Before | Now | paq8px |
|---|---:|---:|---:|---:|
| its first 600 KB | 600,000 | 135,193 | 101,589 | 114,157 |
| all of it, on 4 threads | 12,444,480 | 2,875,099 | 1,998,494 | |

Fields of temperature, pressure or wind whose background was never taken off count as well. Made-up ones got up to 28% smaller. Of the 183 development files the sky is the only one that gains, so this is for data from science, not for the totals here.

### A sign that tore pictures apart

-1 and 0 are neighbors, but as 16-bit words they are 65535 and 0. Where a scan has values on both sides of 0, every such step looked like a jump. Now these words are turned into ranks first, and the picture of ranks may be a film of slices.
The scan of a belly takes 3,852,467 bytes instead of 4,940,100, 22% less, and much less work both ways.

### Noise that wasn't

Data of 6.5 to 7.5 bits a byte was taken for noise, and nothing else was tried. Now the last bytes are tried on it too. The first 600 KB of a seismograph's record take 6.7% less, and those of a detector of gravitational waves 4.8%.
The two files as a whole take as many bytes as before, so this gain is only one of the pieces that we measure.

### A picture is a film of one frame

The code for films has better weights than the older one for pictures, and restores faster. So a single picture may take it, too. On the 183 files that is worth 0.05%, and restoring takes 1% to 6% less work.

### Work whose result nobody used

Each encoder was made to log the time it took for itself and 24 bytes from the middle of what it wrote. If those bytes aren't in the archive, the work was for nothing. On the 126 files, before the last of the changes
below, 61% of the time went into bytes that were used, 16% into bytes that were thrown away, and 14% into looking only. (9% has no label.) Some of the larger items could be avoided, and the archives of 183 files stay as large as they were, to 0.001%:

- **Two plans where the second wins.** When the first plan disappoints, the packer also tries the plain way. Of 33 such cases the plain way won 29, and it lost the other four by 2% at most. So where it is certain that it will be
  tried, it goes first, and if it is as small as was hoped, the other isn't packed at all.
- **Lists of contexts that read backward.** The race between lists ran each forward and backward. In 42 of the 46 races that a backward one won, its forward twin was in the lead after the first cut, or within 1% of it. Now only those
  run backward, and only with a lead of 0.3% do they go on to the second stage. No backward lists at all would take 3.2% less work, but one file gets 13% larger.
- **A film that isn't one.** What looks like a film is given up as soon as it is larger than what zstd takes at its fastest. An archive of source code packs with 15% less work.
- **Records that are really whole rows.** No chains are learned where records of more than 4,000 bytes hold over a tenth of the data, and the size of the sorted way is known first and serves as the limit.
- **Lines through floats** are tried with 64 lengths at once, and not at all if every float already lies on the line. Two files that reach this take 55% and 68% less time.

Two of these rules were too bold at first, and no file showed it. Made-up data in the tests did. Data that is best read backward led by only 0.8% after 4 KB, where a lead of 1% was asked for, and came out 30% larger. And cubes of numbers
take 0.59 of what the trials promise once there is 1 MB of them, so plain sorting, which took 0.82, was settled for too early, and the file came out 39% larger. Beyond 64 KB it now has to take less than half of the promise.

A third case was in whole files only: for 25 MB of `mozilla`, the best list read backward, and its twin was 2.3% behind after the first cut. So the race takes its shortcuts only for data below 1 MB. For longer data it takes little of the time anyway.

Together that is 4.2% less work on 183 files. If all of the work that isn't used could be avoided, packing would still not be as fast as restoring, since both run the same predictor. So a large gain in speed can only come from a cheaper predictor.

### Two compilers

The predictor of the last bytes takes 8% fewer cycles if Clang compiles it, and nearly everything else is faster with GCC: the grid coder, motion search, chains and sound. So it has its own file now, `lastbytes.c`, which can be compiled apart
by another compiler. The archives are the same, byte for byte, and a test compares them for three kinds of processor. With one compiler, `fast.c` alone is still the whole program.

### What didn't help this time

- **Half a byte decoded in one step**, by comparing with all 15 limits at once: 38% fewer mispredicted branches, and no time saved.
- **Loops of that step written out** with constant lengths: nothing.
- **Builds that learn from a profile:** within 1% of the usual ones, with GCC and with Clang. Twelve flags of GCC don't bring it to Clang's speed either.
- **Dropping forward lists earlier** in the race: 0.15% less work, and one spreadsheet gets 3.3% larger.
- **paq8px taken apart on a DLL** (`ooffice`, 1,259,389 bytes against our 1,639,227 on one thread). Left out one at a time, its predictor for programs is worth 5.6%, that for words 1.1%, and each of the others less. Without all of the special ones it takes 1,639,618,
  which is just our size. Added to that one at a time, words bring it to 1,447,679, and skipped bytes to 1,444,249. So each replaces most of the others, and the lead is the sum of many votes again. `mozilla`, where it leads most, holds programs for a DEC Alpha,
  for which it has a predictor of its own.
- **Contexts from a reader of x86 instructions:** between 1.5% smaller and 1.0% larger on five programs. It would also be knowledge of a format.
- **Even larger tables for long data:** up to 3.4% smaller for `mozilla`, but 3% to 25% slower to restore.
- **Votes that count by how often a counter was asked:** 0.01% to 0.14%. **45 other contexts** in place of one of ours on long programs: 0.36% at most.
- **Comparing the last bytes with every picture by rows:** up to 1.3% on single files, but a few rows flatter that predictor, and made-up recordings got up to 8.5% larger.
- **Numbers computed from those of the same name in other lines** of a log: a rule was right 1,963 times and wrong twice, and is worth about 5% of such a log. But only 3 of 61 texts have any, all from one program.

### A first row that took more than the whole picture

A picture is tried on samples of a few rows. The first row of a sample has none above it, which would count too much, so its cost is taken out again. In made-up data with rows of 7,936 bytes, the first row alone took more than all four rows of the
sample. The length of what had been written fell below 0, and the next byte went in front of the buffer. The program crashed while it packed, so no archive was made and nothing could get lost. The version of 2026-12-31 has the fault too. No earlier run of
made-up files had shown it, and no real file did. What the first rows take is counted apart now.

A longer search followed: 300 made-up inputs for each of 52 kinds and 300 of the mixture, 15,900 in all, under the sanitizers and with parts of the usual size. It found one more fault. The search for where the rows of a table
begin took the difference of two 64-bit words as signed numbers, which C leaves open where the result is out of range. Floats with both signs have such differences, as where -9999 stands for a missing value. The version of 2026-12-31
has it in three places. None of the 183 development files gets there. The three only steer a choice of the packer, and with the sums made to wrap around, the archives of all 183 development files stayed the same.

## Caveats

- Each dataset is a slice of 1 MiB at most. Whole files would favor long-range predictors, xz included.
- The search keeps the two best configurations of each predictor by a cheap proxy (zlib at level 1),
  so it can miss better ones.
- Speed has not been tuned. The search takes up to about 4 minutes a MiB on one core, because it
  codes many candidates fully. The context-mixing coder runs at about 0.7 MB/s each way and uses up
  to 300 MB; the grid coder runs at about 1 MB/s.
- The benchmark was used for tuning. The held-out data above is the check that the tuning
  generalizes.
- `waves` and `piecewise` compute their predictions in floating point, and so does the grid's
  per-pixel least squares (in C, built with `-ffp-contract=off`). They use nothing but sums,
  products, quotients and square roots, one at a time, and each of these is rounded the same on any
  machine. Until 2026-12-24 the first two also used `cos`, `sin` and `pow`, whose last bit depends on
  the processor and on numpy's version. Files from before are still read by the old way, which is right
  where numpy rounds as it did then.

## What this means for the Rattle engine

The parts that need proofs are small. Each decoder is a short loop: context mixing, the grid
coder, inverse linear prediction, running sums, rebuilding records from columns, the inverse BWT,
and regenerating a shift register. The theorem is the same for every predictor: `decode(encode(x)) == x`.
The coders are the largest of these. Their proof is simpler than it looks, because encoder and
decoder run the same predictor code on the same history, so only the arithmetic coder and the order of
updates need to be shown to agree.

The search does not need a proof: analysis, least squares and predictor choice. That matches how
Rattle's zlib treats its match finder, whose heuristics only affect size. A natural first step is
to port the 2-D predictor or linear prediction, with a small coder, and to prove its round trip.
