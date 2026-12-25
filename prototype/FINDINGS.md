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
- **bytes**: zstd at level 7, for data where nothing else is clearly better, and in place of any
  plan that zstd beats on the whole input. Data that zstd can't shrink at all is stored.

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
both, each file has one thread. **One file spread over 2 or more threads comes out larger**, as it is coded in parts: 34 KB or 0.6% over
the 25 datasets, all of it in 7 of them (sao +1.5%, kodim23 +3.5%), which leaves 10.6% under paq8px.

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

### Whole files, not slices

The benchmark holds the first MiB of each file or less, as paq8px takes a minute per MiB. On the whole files the comparison is a different one. paq8px -8 (one thread, 17 to 25 KB/s) against ours on 12 threads:

| File | What it is | MB | Ours | bsc | paq8px -8 | Ours against paq8px |
|---|---|---:|---:|---:|---:|---:|
| sao | a star catalog | 7.3 | 2,067,085 | 4,679,764 | 3,726,975 | -44.5% |
| jena_climate.csv | weather, CSV | 43.2 | 2,589,466 | 8,948,154 | 3,375,034 | -23.3% |
| mr | MRI pictures | 10.0 | 1,536,500 | 2,206,012 | 1,819,380 | -15.5% |
| osdb | a database table | 10.1 | 1,797,682 | 2,224,780 | 2,008,025 | -10.5% |
| x-ray | an X-ray picture | 8.5 | 3,490,563 | 3,756,584 | 3,530,580 | -1.1% |
| dickens | English prose | 10.2 | 2,044,634 | 2,259,134 | 1,889,651 | +8.2% |
| reymont | a Polish book in PDF | 6.6 | 828,915 | 982,364 | 716,142 | +15.7% |
| nci | chemical tables, text | 33.6 | 877,976 | 1,210,336 | 720,985 | +21.8% |
| webster | a dictionary, HTML | 41.5 | 5,997,444 | 6,448,532 | 4,586,384 | +30.8% |
| ooffice | a Windows DLL | 6.2 | 1,705,323 | 2,559,108 | 1,259,389 | +35.4% |
| xml | XML files in a tar | 5.3 | 349,814 | 393,180 | 246,322 | +42.0% |
| samba | source code in a tar | 21.6 | 2,528,188 | 3,909,928 | 1,597,129 | +58.3% |
| mozilla | programs in a tar, for a DEC Alpha | 51.2 | 9,487,724 | 15,907,194 | 6,365,579 | +49.0% |
| **All** | | 255 | **35,301,314** | 55,485,070 | 31,841,575 | **+10.9%** |

**The 100 MB/s don't hold for one large file.** They are for many files at once, one on each core. One file is packed at 17 to 52 MB/s with 12 threads and restored at 18 to 140 (with other programs running).
The published version codes it at 3 to 16 MB/s, on one thread; now data over 2 MB is coded in parts, each with a predictor of its own, which costs 1% to 5% in size.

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

The first changes what the notes say, so the stream's marker became FST3, and older streams are refused (it is FST4 since the byte predictor and the parts). forge.py takes a second build that restores what
the first one made, for the second kind. No proof was needed for either: checked arithmetic and a second, independent decoder were enough.

**The last three predictors of the Python engine** (`grid`, `piecewise` and `waves`) showed two more, both in Python's half and before the port had run once:

- The grid coder weighs its twelve predictions by 2^40 / (error^2 + 1), in whole numbers. Next to a few wild numbers in 32-bit data all errors can be over 2^20, so all weights are 0, and
  the division by their sum stopped the program. Only packing could meet it, so no file was lost. The prediction that is least far off is used then.
- `cos`, `sin` and `pow` are rounded as each library likes, so a file could come back changed on another machine. A wave is now turned step by step with sums and products from
  the cosine and sine of one step, twice as far each time, which takes 8 bytes more for each wave.

The port restores all 220 made-up pictures, waves and polynomials that Python packed, and
978 pieces of the 34 datasets, one for each predictor and each back end that takes it, and the 34 datasets whole. The other way round, Python restores everything that the port packs: 2,526 pieces of the datasets in every way that the port has, 72,704 packed files
of 1,200 made-up inputs, the 34 datasets whole (9,305,289 bytes against Python's 9,306,657), and the 101 new files.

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
