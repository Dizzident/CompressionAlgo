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
   14 channels of 32-bit values, as rows of pixels, or as columns of records. Then a model predicts
   each value and we code only the error. With zip's own coder this alone beats zip by a quarter.
2. **Better coders.** These are a context-mixing coder for bytes, in the style of lpaq and paq8, and
   a coder for 2-D grids with its own predictors. They win on text and images, where the structure
   is in the context rather than in a formula.

## How we closed the gap to the specialists

At the first count, 17 of the 25 were within 0.5% of the best tool. We lost to JPEG XL on the three
images (+11% to +16%), to xz on the fax, the CSV and the small executable (+9% to +17%), to PPMd on
XML (+2.9%) and to brotli on mozilla (+1.3%). General models closed all of it.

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

**A model for records (`records`).** It looks for a byte that ends records and another that splits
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

**A stronger context-mixing coder.** It was an lpaq-like coder with orders 0 to 6, a match model and
one mixer. The new one has:

- contexts of orders 2 to 6, 8, 12 and 20; words; bytes skipped (sparse contexts); the position in a
  4-byte word; and the byte above, for a row length that it finds from repeated distances between
  equal bytes (as in paq8's record model);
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

| Data | Best model | vs zip | What it found |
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

**Re-encoding data as base pairs makes it larger, never more repetitive.** The `dna` model writes
each byte as four letters from A, C, G and T. It was worse than leaving the bytes alone on all 34
datasets: by about 1% on random data, and by 4% to 170% on the rest. This is the counting argument
in practice: a reversible re-encoding can only rename patterns that are already there. The useful
direction is the reverse. When data really is drawn from four symbols, as the genome is, packing it
at 2 bits a symbol (`alphabet`) is about as good as the best model.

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

**On real signals, a formula refit locally beats one formula for everything.** The `waves` model
fits one sum of sinusoids to the whole signal. It wins only on synthetic sines. On real audio it
leaves 665 to 709 KB, against 494 KB for linear prediction refit every 4,096 samples. Linear
prediction is the same mathematics: a sum of k sinusoids obeys a linear recurrence of order 2k
exactly (Prony). Real sounds change their frequencies over time, so the recurrence has to follow
them.

**The pattern that works is to search, predict and correct.** First try many ways of reading the data
and many models. Keep the one whose description plus correction is smallest, which is the minimum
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
bit for bit. That would also shrink the zip file to about a quarter. It is a model for one format,
though, which the goal rules out unless we decide otherwise.

Elsewhere, the next gains are likely to come from feeding what one model knows into another: the
row width and the predictions of the grid into the byte coder, or a column's numbers into a numeric
model.

## Held-out data

The benchmark was used for tuning, so [`heldout.py`](heldout.py) measures 23 inputs that it does
not contain, against the same tools. All 23 are within 0.5% of the best tool or better.

| Held out | Count | vs the best tool |
|---|---:|---|
| Kodak photos 02, 03, 05 | 3 | -12.5% to -27.2% (JPEG XL) |
| Canterbury files outside the benchmark | 8 | -0.7% to -12.2% |
| The second MiB of each Silesia file | 12 | -4.7% to -23.9%, and mozilla +0.2% |

The second MiB of mozilla is almost all another JAR, so it hits the same limit as the first.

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
- **grid**: rows of pixels, found from the autocorrelation of the bytes. Six predictors, one of
  them least squares fitted for each band of rows, are weighted by their errors nearby. The
  residual is coded with four contexts mixed: one of them hashes the exact prediction with the
  exact values of the planes before at the same pixel.
- **bwt**: the Burrows-Wheeler transform (libsais), then one of two coders. Distance coding
  ([fast/dc.h](fast/dc.h)) reads the output as runs: the decoder keeps the byte values in the
  order in which they next occur, so it knows each run's byte and the next run's byte, and is told
  only after how many other bytes this one comes back and how long its run is. The other coder
  sends each byte as "is it the last byte?", then "is it the one before?", and otherwise by a
  small context-mixing model. Samples of the transform choose between them. The data can first be
  read as columns of fixed-length records, or field by field between separators.
- **records**: bytes in records of a fixed length, by context mixing with two contexts: the byte
  above in the same column, and the byte before. Each column has its own weights, and a column the
  model can't beat is sent as it is.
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
- **words** ([words.h](fast/words.h)): common English words as codes of one or two bytes, ahead of
  the transform, from two lists of about 11,700.
- **mixing at fixed distances** ([mixcm.h](fast/mixcm.h)): 16 predictions a bit, in one vector, for
  data such as machine code, where the byte two or four back says more than sorting finds.
- **few values** ([few.h](fast/few.h)): data of at most four byte values, such as DNA letters.

On the 25 real datasets it is 5,367,084 bytes: 52% smaller than zstd at the best level that keeps
100 MB/s, 25% smaller than the Python engine, and 9.3% smaller than paq8px (5,917,203). Read that
last number with care:

| Datasets | Against paq8px |
|---|---:|
| all 25 | -9.3% |
| without dickens.zip | -3.3% |
| without dickens.zip and the two sound clips | +6.3% |

It is smaller than paq8px on 10 of the 25: where the process was found, it wins by 1% to 51%
(sound, photos, weather, jena.csv, osdb, pressure, the zip). On plain text it is 15% to 38% larger,
and on machine code 37% to 52%, because there paq8px's hundreds of contexts have no short cut.

Speed, with many 1 MiB inputs at once on all 16 threads of a Ryzen 7 9800X3D: 105 to 111 MB/s
compressing and 140 to 146 MB/s decompressing, in 11 runs of 8 copies of each file while other programs took about 17% of the
machine. When they took 29%, the build before did 93 and 114. On half of the cores, with 95% of them to
itself, it compresses at 61 MB/s, so an idle machine should reach about 120. One input at a time on one
thread is far slower, about 5 to 50 MB/s: the goal is met as throughput over many inputs.

The build after that is 0.8% smaller. Side by side with the one above, it compressed at 105 MB/s
against 108, and decompressed at 149 against 138.

What made it smaller costs no time for each byte:

- **A starting state from experience** ([born.py](fast/born.py)). Each model used to start with every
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
- The masks of mixcm.h were found by a random search on 25 programs that are not in the benchmark:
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

The records path came from a measurement: on sao, a context-mixing model of the raw bytes was 17%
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
37 MB/s. Ours is our own model of the same idea. Its first version was 2% smaller on text but
larger on binary data, at the same speed. What closed most of the gap was the mixer's learning
rate: a quarter of the rank coder's made it 4.5% smaller than the rank coder on dickens. Larger
hashed tables, full context trees for the rank's low bits, a refinement stage after the mixer,
and faster-adapting counters each gained under 0.3% or lost. So did contexts of the previous
run's byte, and coding the rank as one decision per upcoming byte ("does it come back before
that one?"). It is still about 1.5% behind bsc. It loses by far on one kind of data: the plain
transform of kennedy.xls, where the bytes before predict the next byte and the rank coder's
byte model sees that (distance coding there is 65% larger, and bsc 34% larger than ours). The
choice samples two 8K pieces of the transform, but trusts the rank coder only if it is 20%
smaller there, since distance coding learns more slowly: on whole files it lost only on sum
(+0.8%), yet on samples it lost on three files that it wins.

Splitting the BWT output into parts, each coded alone, costs the rank coder nothing in size: the
transform puts alike contexts side by side, so a model that starts afresh soon catches up.
Distance coding learns more slowly, and 16 parts of 64K cost it 1% against 4 of 256K, so a part
is now at least 256K. Parts are what let one input's coding run on many threads; many inputs at
once don't need them. A context-mixing coder on the raw bytes, split into 16, loses 27% on
dickens; the records path keeps segments of at least 256 KB for that reason.

What did not help: the byte that follows each position, which the decoder can know from the byte
counts (tried twice, as a context of the escapes and of the first question: 0.06% smaller in
total, 3.5% slower); deltas between columns of records (worse on every dataset tried); a second
hashed context in the grid (kodim -3%, but mr +0.8%); a context-mixing model of the raw bytes on
anything but sao-like records (worse than the bwt path on ooffice, osdb, x-ray and every other
dataset tried, and 2-4 times slower); a word-replacing transform ahead of the BWT (-0.2% to -0.7%
on English, worse on reymont and nci). Coding the 2nd to 8th most recent bytes as ranks was
30-45% faster to decode, but 1-4% larger.

What did not help the later version:

- Renumbering the byte values so that alike bytes are neighbors, ahead of the transform: up to 76%
  larger.
- Reading DNA on the opposite strand too, reversed and with the letters swapped in pairs: 0.1% on
  ecoli, as 1 MiB holds few such copies. Contexts of 12 letters give 0.6%, but take 134 MB a thread.
- In the code coder, one question for a byte that a context has seen several times: 1% larger, for 5%
  less time.
- Dropping a plan after one trial window. One window is often not like the rest: kodim01 grew
  2.9 times.
- Keeping the coder's state in registers, and updating counters with one vector division: fewer
  instructions, but no faster in the batch.
- Profile-guided builds and other compiler flags: no difference beyond noise.
- Judging the code coder's predictions by their confidence, and refining its output: under 0.3%, for
  14% more time.

## Caveats

- Each dataset is a slice of 1 MiB at most. Whole files would favor long-range models, xz included.
- The search keeps the two best configurations of each model by a cheap proxy (zlib at level 1),
  so it can miss better ones.
- Speed has not been tuned. The search takes up to about 4 minutes a MiB on one core, because it
  codes many candidates fully. The context-mixing coder runs at about 0.7 MB/s each way and uses up
  to 300 MB; the grid coder runs at about 1 MB/s.
- The benchmark was used for tuning. The held-out data above is the check that the tuning
  generalizes.
- `waves` and `piecewise` compute their predictions in floating point, and so does the grid's
  per-pixel least squares (in C, built with `-ffp-contract=off`). Encoder and decoder agree on the
  same machine and build, but nothing guarantees it across machines. Every other model is integer
  arithmetic; the grid's per-block weights are fitted in floats but sent as integers. A Rattle
  version would use integers or Rattle's verified floats.

## What this means for the Rattle engine

The parts that need proofs are small. Each decoder is a short loop: context mixing, the grid
coder, inverse linear prediction, running sums, rebuilding records from columns, the inverse BWT,
and regenerating a shift register. The theorem is the same for every model: `decode(encode(x)) == x`.
The coders are the largest of these. Their proof is simpler than it looks, because encoder and
decoder run the same model code on the same history, so only the arithmetic coder and the order of
updates need to be shown to agree.

The search does not need a proof: analysis, least squares and model choice. That matches how
Rattle's zlib treats its match finder, whose heuristics only affect size. A natural first step is
to port the 2-D predictor or linear prediction, with a small coder, and to prove its round trip.
