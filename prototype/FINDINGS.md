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
- **wrapped text** ([wrap.h](fast/wrap.h)): the line breaks that a program put in where the next word
  did not fit. The width is found for each 64 KiB, and the breaks that it explains are left out.
- **words** ([words.h](fast/words.h)): common English words as codes of one or two bytes, ahead of
  the transform, from two lists of about 11,700.
- **mixing at fixed distances** ([mixcm.h](fast/mixcm.h)): 16 predictions a bit, in one vector, for
  data such as machine code, where the byte two or four back says more than sorting finds.
- **the same, slimmer** ([mixtx.h](fast/mixtx.h)): 8 predictions a bit, for source code and technical text.
- **rows of bits** ([bitcm.h](fast/bitcm.h)): pages in black and white, each bit predicted from the bits around it.
- **few values** ([few.h](fast/few.h)): data of at most four byte values, such as DNA letters.
- **hidden units** ([unit.h](fast/unit.h)): floats that are whole numbers of an unknown unit, read as those numbers.
- **turned words** ([turn.h](fast/turn.h)): numbers with their high byte first, or that start between two words, put in the order
  that the number models read. Before, such data took up to 2.4 times the space: a sound clip with its bytes swapped
  took 642,783 bytes and now takes 269,881, about as much as with them in order.

On the 25 real datasets it is 4,978,251 bytes: 56% smaller than zstd at the best level that keeps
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
| **ours** | **4,978,251** | 82-88 | 118-120 |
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

**More weights for the code model.** Its sixteen predictions were joined by two sets of weights, chosen by the
bits so far and by the last byte. Two more sets, chosen by the byte before that and the one before
that again, and a learning rate of half the size made ooffice 2.5% smaller, samba 0.8% and held-out
programs 2.8%, for 1% more CPU time. All sets are added before the one product with the predictions, so a set costs
a load, an addition and an update.

**Learned automata in the code model** ([automaton.c](fast/automaton.c)). A context is usually the last few bytes, but in machine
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
takes 3% less CPU time for the whole batch; decoding with the code model takes 30% less (240 to 167 ns a byte on dickens). The code model
also asks for a whole byte after a match of 4 bytes, not 8, but only where that is 71% likely. That was tried
before and left out as too slow; here it is 0.1% smaller and 4% to 7% faster. Together: 4% less CPU time.

What the code model costs is mostly fixed: 3 contexts took 111 ns a byte on dickens, 7 took 113, and all 11 took 126. That
matters since it beats sorting on more than programs. Forced on all streams it is 16% smaller on technical
text, 4% on webster and 1% on dickens, but larger on reymont and nci, and it takes two to three times as long.

**A slim code model for text** (`mixtx.h`). As that cost is mostly fixed, a second model halves the fixed part: 8 predictions
for each bit and not 16. They are the byte before, four hashed contexts (the last 2, 3 and 4 bytes, and the last with the third
last; the fourth has since made way for the second match below), an automaton, the match, and a bias. The automaton is a third one, learned from text after its words have become codes;
it saves about 1%. On five streams of text it takes 60 ns a byte to compress and 74 to decompress, where the full
model takes 84 and 111, and is 1% larger. Two samples of 16 KB choose: sorting, unless the slim model is 10.5% smaller, and then the full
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

**A second match that forgives** (`mixcm.h`, `mixtx.h`). Both code models followed one earlier place, and dropped it at the first wrong byte.
But in programs and source code often only a name or a number is another, and then the old place fits again. Aligners of genes
go on past a mismatch, and so does this now: a match of 8 bytes or more that fails is followed until it has failed 8 times without 8 right bytes in a row between, with a prediction of its own beside the new match. To hold on to the old place *instead* of taking the new one
made a program 3.5% smaller but text 1% larger, so both are kept. It took the place of one hashed context in each model, so there are fewer
reads of memory. samba is 1.6% smaller, sum 1.2%, ooffice 0.3%.

The choice between the models had an edge: a program for which the slim model was 9.7% smaller than sorting, and not 10%, never had the full one
tried, which was 21% smaller. Now the full one is tried on a sample there too. That made one of two held-out technical texts choose a code model at last.
Held-out files, both changes: 3.0% smaller (technical text 8.7%, programs 0.8%). CPU time: 1% more.

**A better search for sound** (`lapped.h`). The curve of a block is searched for post by post, with lines from the best few levels at each. Which
levels are best was judged by what led to them alone. Now what the next coefficient costs at that level counts too, which is known already. So most of
the 64 levels at the first post fall away before a line is drawn, and 3 starts do at a post and not 5. With one instruction for an addition
that stops at the top, compressing the two clips takes about 17% fewer cycles, and they are 2.2% and 0.7% smaller. Only these two clips were at hand to tune it on.
What did not help: to score curves on a sample of the coefficients (each is needed to tell the steps apart, and the full
search ran 1.6 times as often); to drop curves that a bound shows can't win (it comes too late); to begin where the last block began.

**Noise goes a byte at a time.** A column of records that the model can't predict was sent as 8 separate even bits. `code_byte` in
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

That is 45% to 47%, and sao takes 18% fewer cycles, as fewer bytes are left to model. paq8px takes 541,232 bytes for it. How often such columns
occur elsewhere isn't known: of the 25 datasets one more has a unit, pressure-f64 (k / 100), which the model for decimals handled already, and none of the held-out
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
So most of the gap is not knowledge of the processor. As a test only, the model was given contexts from a perfect decoder, `objdump`: which instruction a byte
is in, what came of it so far, and the ones before. Five of them in place of others gave 2.5% on ooffice, and 1.6% and 3.1% on two other files.
That bounds what larger automata could add. The rest is the number of predictions: hundreds for each bit against 16.

Better teachers for the automata were free, though. They had learned from raw 64-bit Linux programs. Now 28 pieces of 32-bit code are added, from Linux
libraries and Wine's, and all are taken as the model sees them, with absolute addresses. ooffice is 0.4% smaller, held-out programs 0.3%, and six
32-bit files that were kept apart 1.1% to 2.2%.

**A context that is a memory** (`tx_past` in `mixtx.h`). Contexts were stretches of the data: the last two, three or four bytes. The slim model's
third is now the byte before and *what came after it the last two times*. After a quote mark, say, that tells which name is due. It
took the place of the last four bytes, which the two matches cover well enough, and costs a table of 512 bytes. samba is 1.4% smaller,
mozilla 0.5%, held-out technical text 0.6%, and nine held-out kinds of source, markup and settings 0.4% to 1.7%, in the same time. On prose it is up to 1.7% worse than the four bytes were, but prose goes to
the sorting coder. (Contexts from past outcomes are known from paq8's "indirect" models. New here is that one can replace a longer
context, where only three are affordable.) Of 23 forms tried, with pairs, automaton states and longer memories, the simplest was best.

In the full model for programs it isn't worth it: 1% on the files that it was chosen on when keyed by the automata, which learned from those same files, but
0.1% to 0.2% on others. Forgetting rates picked for each file could gain 0.2% to 0.6% at the very most, by hundreds of trials on the file itself, so that
was not built.

**How soon each counter forgets.** All counters of the code models moved by at least a 16th of the error, however often they were asked. Now each
prediction has its own floor (`MX_MOST`, `TX_MOST`), searched for one at a time on the training files. In the slim model only the
counters of the byte before want to learn faster: samba is 0.9% smaller, mozilla 0.6%, prose the same. In the full one 6 of 15 do: held-out programs are 0.5% smaller, but
ooffice is 0.1% larger. It takes no time, as a constant became a table.

Weights chosen by an automaton's state in place of the third byte back gave held-out programs another 0.2%, but made ooffice 0.1% and sum 0.6% larger. The
held-out programs come from the system that the automata learned from and those two don't, so it was left out.

The choice of model had a sharp edge again: after one window at 93.1% of the size of sorting, where 93.0% was the limit, a held-out text was given up
and came out 20% larger. One window is too noisy for that, so the limit is now 96% (`TX_FAR`), and the second window decides.

**No slim model for program code.** ooffice is 4% of the data and about 13% of the time, as it takes the full model with 16 predictions a
bit. The slim one with 8, and three contexts searched for on ten other programs, gives 407,755 bytes for ooffice's stream where the full one gives
383,809 (+6.2%), and is 5.4% larger over ooffice, sum and five held-out programs. Too much to give up for the time.

**No gain from a warm start or finer probabilities.** To begin the code models with what they learn from this project's own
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
- Eight predictions and not four for each decision of the text coder, with hints from three bytes in the list, from the run
  before, and from longer histories: 0.01% smaller. After sorting, such hints are used up.
- One decision for the next eight bytes of a long match in the code model: 0.01% larger and no faster.
- In the code model, weighing each counter by how often it was asked: larger by up to 1% if young counters count less,
  and no better if they count more. The learned weights make up for it already.
- In the code model, a prediction for each set of weights, joined by a second mixer: no smaller than adding
  the sets, and 45% slower. A last correction of the prediction gave less than one more set of weights.
- Leaving out any one of its thirteen contexts, as they were then: 0.2% to 1% larger, for at most 3% less time.
- Profile-guided compilation: 1.5% less CPU time at best.
- In the code model, asking "is it the byte after the match?" only where that is likely: 0.6% to 0.8% smaller,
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

### What the port to Rattle found

The first real piece to move to Rattle was the decoder of those streams ([engine/deflate](../engine/deflate)), because the faults had been there. It found two more on the
same day, that all tests and 92,000 made-up inputs had missed:

| Fault | How it showed | Effect |
|---|---|---|
| The search for the nearest match could find the string that it started from, since zlib's look at the next byte had entered it already. It then said "none". | Rattle's arithmetic is checked, and stopped at a distance below zero on the first real file. C went on. | No wrong output, as both sides did it. Streams of a packer that starts afresh now and then: 57,062 to 43,362 bytes. One PDF: 313,788 to 298,906 |
| The vector code compares eight prices where six exist, and the two that fill up cost less than "impossible". Near a block's end one of them could win. | The port and the C decoder disagreed on 18 of 3,000 made-up inputs. | A stream made with AVX-512 couldn't be restored without it, or the other way around |

The first changes what the notes say, so the stream's marker is FST3 now, and older streams are refused. forge.py takes a second build that restores what
the first one made, for the second kind. No proof was needed for either: checked arithmetic and a second, independent decoder were enough.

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

A matrix of low rank inside the mixing model (context by next bit) gave 0.05% to 0.7% in a trial model, for 15% to 20% more time there. Pixel weights from
a variogram, which would be cheaper to find than by least squares, took up to 62% more bits on scans.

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
