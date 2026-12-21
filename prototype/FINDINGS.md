# Findings from the first benchmark

The goal for now is to compress better than zip, which is Deflate at level 9, on each kind of data.
The full tables are in [results/RESULTS.md](results/RESULTS.md). This page says what we learned
from them. Every size here is a complete compressed blob that was decoded back to the input and
compared byte for byte.

## The goal is met

On the 25 real-world datasets, the engine is smaller than zip on 24. The remaining one is data that
zip had already compressed, where both store it. All datasets are 1 MiB except three Canterbury
files (38 KB to 1 MB) and the temperature series (841 KB).

| Real-world datasets (25) | Bytes | vs zip |
|---|---:|---:|
| zip | 11,621,973 | |
| bz2 | 9,530,876 | -18.0% |
| xz (level 9, extreme) | 9,532,108 | -18.0% |
| ours, with zip's own Deflate as the only coder | 8,667,653 | -25.4% |
| ours, with our context-mixing coder too | 7,824,160 | **-32.7%** |

We also beat xz on 19 of those 25. The nine synthetic datasets aren't in these totals, because
some of them shrink a thousandfold and would swamp everything else.

The gain has two separate sources:

1. **Finding structure (-25.4%).** This means choosing how to read the data: as bytes, as 16-bit
   samples, as 14 channels of 32-bit values, or as rows of pixels. Then a model predicts each value
   and we code only the error. This alone, with zip's own coder, beats zip by a quarter.
2. **A better coder (a further -7 points).** This is a small context-mixing arithmetic coder in the
   style of lpaq. It is what wins on text, where numeric structure doesn't help.

## Against the best specialized tools

zip is a low bar, so [`specialists.py`](specialists.py) also measures zstd -22, brotli 11, 7-Zip's
PPMd, FLAC -8 for audio and lossless JPEG XL for images. The full table is in
[results/SPECIALISTS.md](results/SPECIALISTS.md). On the 25 real-world datasets:

| | Bytes | vs zip |
|---|---:|---:|
| xz | 9,532,108 | -18.0% |
| The best of all those tools, picked for each dataset | 7,891,875 | -32.1% |
| ours | 7,824,160 | -32.7% |

Against the best tool for each dataset, we are smaller on 13, within 0.5% on 4, and larger on 8.
We beat FLAC on both audio sets and PPMd on English text. We lose to JPEG XL on the three images
(+11% to +16%), to xz on the fax, the CSV and the small executable, to PPMd on XML (+2.9%), and to
brotli on mozilla (+1.3%).

## Which idea wins on which data

| Data | Best model | vs zip | What it found |
|---|---|---:|---|
| English, dictionary, XML, code | statistical (context mixing) | -17% to -35% | nothing numeric: text is predicted from its recent bytes |
| PDF, databases | BWT, then context mixing | -30% to -41% | sorting bytes by what follows them groups similar ones |
| Executables | statistical | -3% to -18% | little; every tool gains little on mozilla |
| Excel sheet | delta on 13 byte channels | -79% | records of 13 bytes, from autocorrelation |
| 14-channel weather sensors | delta on 14 int32 channels | -59% | the record layout, with no hint given |
| Temperature series | linear prediction, order 8 | -48% | a recurrence refit every 4,096 samples |
| Audio (tonal and noisy) | linear prediction, order 32 | -46% to -50% | the same, at order 32 |
| Photos, MRI | 2-D predictor (LOCO-I) | -37% to -44% | the row width (768 pixels, 512 for the MRI) |
| 12-bit X-ray | delta on 16-bit samples | -38% | the sample size; the 2-D predictor tied |
| Measured floats (pressure) | BWT | -61% | decimal readings repeat as byte strings |
| Star catalog floats | byte planes | -16% | little: it is close to random |
| DNA | statistical | -13% | 2 bits a base is the floor, and we reach about 1.95 |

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

## Where we still lose to xz

| Dataset | vs xz | A likely fix |
|---|---:|---|
| SPARC executable (38 KB) | +17% | tune the coder's adaptation for short inputs |
| Fax image, 1 bit a pixel | +11% | contexts made of the neighboring pixels in the row above (JBIG-style) |
| Weather CSV | +9% | contexts that know which column of the CSV a byte is in |
| mozilla, star catalog | +0.4% | about even; executables would gain from an x86 branch filter |

The deeper fix is to feed what the structure models know (row width, record layout, the prediction
itself) into the context-mixing coder as contexts. Right now the two stages only meet through a
residual stream.

## Caveats

- Each dataset is a slice of 1 MiB at most. Whole files would favor long-range models, xz included.
- The search keeps the two best configurations of each model by a cheap proxy (zlib at level 1),
  so it can miss better ones.
- Speed has not been tuned: the search takes up to 60 seconds a MiB on one core, and the
  context-mixing coder runs at about 2 MB/s each way.
- `waves` and `piecewise` compute their predictions in floating point. Encoder and decoder agree
  on the same machine and the same NumPy, but nothing guarantees it across machines. Every other
  model is integer arithmetic. A Rattle version would use integers or Rattle's verified floats.

## What this means for the Rattle engine

The parts that need proofs are small. Each decoder is a short integer loop: context mixing,
inverse linear prediction, the 2-D predictor, running sums, the inverse BWT, and regenerating a
shift register. The theorem is the same for every model: `decode(encode(x)) == x`.

The search does not need a proof: analysis, least squares and model choice. That matches how
Rattle's zlib treats its match finder, whose heuristics only affect size. A natural first step is
to port the 2-D predictor or linear prediction, with a small coder, and to prove its round trip.
