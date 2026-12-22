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
