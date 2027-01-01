# Prototype

A Python engine for trying lossless predictors quickly, before writing them in Rattle. For each input
it searches for a way to read the data, picks the predictor with the smallest output, and codes what
the predictor didn't predict exactly.

Results: [FINDINGS.md](FINDINGS.md) for what we learned, and [results/RESULTS.md](results/RESULTS.md)
for every number.

## Running

You need [uv](https://docs.astral.sh/uv/), gcc and ffmpeg. ffmpeg only decodes two PNG images.

```sh
uv run python fetch_corpus.py     # about 86 MB of public data into corpus/, checked against corpus.lock
uv run pytest -q tests            # every predictor round-trips on small inputs
uv run python bench.py            # all datasets, about 7 minutes on 16 cores
uv run python bench.py kodim23 x-ray    # or some of them
uv run python specialists.py      # zstd, brotli, 7-Zip PPMd, FLAC and JPEG XL, if installed
uv run python heldout.py          # the same, on 23 inputs the benchmark does not contain (~10 min)
```

The C kernels in `native/coder.c` are compiled on first use.

To use the engine directly:

```python
from engine import compress, decompress
blob = compress(data)
assert decompress(blob) == data
```

## Layout

| Path | Contents |
|---|---|
| `engine/predictors.py` | The predictors, and `analyze`, which finds the likely word sizes, channels and periods |
| `engine/codec.py` | The container, the back ends (store, Deflate, context mixing) and the search |
| `engine/container.py` | Variable-length integers, and views of data as words, residuals and byte planes |
| `native/coder.c` | The context-mixing coder, the grid coder, and the decoders that run one step at a time |
| `datasets.py` | The 34 datasets: public files and synthetic ones |
| `bench.py` | Runs and checks everything, and writes `results/` |
| `specialists.py` | Measures stronger and specialized compressors on the same data, for setting goals |
| `heldout.py` | Checks that tuning carries over: Kodak, Canterbury and Silesia data outside the benchmark |
| `fast/fast.c` and its headers | The fast engine, and `fast/bench.py`, which builds and measures it. If Clang is there, `fast/lastbytes.c` is compiled with it and the rest with gcc, which is a bit faster and packs to the same bytes |
| `fast/forge.py` | Made-up data of every kind, for finding files that the fast engine doesn't give back |
| `wide.py`, `wide_list.py` | The fast engine and its rivals on 101 other files, which are never tuned on. `wide.py report` writes the grids of the main README |
| `video.py` | The fast engine against the lossless modes of video formats. `video.py report` writes the table of the main README |
| `quiet.py` | For all speeds: repeats a run in which other programs used much of the processor |
| `port.py`, `fast/both.py` | Compare the Rattle engine with the Python engine, and with the fast engine's decoder of zip-style streams |

## Predictors

| Family | Predictor | Idea |
|---|---|---|
| statistical | `identity` | The bytes as they are, for the back end to predict |
| re-encoding | `dna` | Each byte as four bases, A C G T |
| | `alphabet` | Data with at most 16 distinct bytes, packed at 1, 2 or 4 bits |
| | `bwt` | The Burrows-Wheeler transform, with or without move-to-front |
| | `shuffle` | Words split into byte planes |
| structure | `records` | Records split by one byte into fields by another, coded column by column |
| local polynomial | `delta` | The difference of order 1, 2 or 3 between neighboring words |
| | `xor` | XOR with the previous word, for floats |
| | `piecewise` | A polynomial for each segment, like NeaTS |
| wave / recurrence | `lpc` | A linear recurrence refit every 4,096 samples, which is Prony's method made adaptive |
| | `waves` | One sum of sinusoids for the whole signal, fitted by Gauss-Newton |
| 2-D structure | `image` | LOCO-I's median predictor over rows of a discovered width |
| | `grid` | Blended and least-squares predictors over rows, with its own context-mixing coder |
| generator | `lfsr` | A GF(2) recurrence, found by Berlekamp-Massey |
| | `mt19937` | The Mersenne Twister's state, from 624 outputs |
| | `lcg` | A 32-bit linear congruential generator, solved from three outputs |
