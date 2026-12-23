# CompressionAlgo

An exploration of building a compression engine in
[Rattle](https://github.com/anthropics/rattle), Anthropic's Rust-like language
with machine-checked contracts and proofs.

**Status:** a Python prototype in [`prototype/`](prototype/README.md) meets the goal below on all 25
real-world datasets, and on 23 held-out inputs. It is 38.8% smaller than zip in total, and 9.4%
smaller than the best specialist picked for each dataset. [The findings](prototype/FINDINGS.md) say which ideas worked on which data.
It is not the best known, though: paq8px is smaller on 24 of the 25, and 17% smaller in total
([`OPPONENTS.md`](prototype/results/OPPONENTS.md)).
A separate engine in C, [`prototype/fast/`](prototype/FINDINGS.md#a-fast-engine), aims at
100 MB/s each way and at 8% less than paq8px ([`FAST.md`](prototype/results/FAST.md)). In total it is
15.9% smaller than paq8px, but unevenly: it is smaller on 11 of the 25 datasets, and most of the lead
is one zip file, a star catalog and two sound clips. Without those four it is 4.1% larger. With many inputs at once on 16 threads
it compresses at 103 to 118 MB/s and decompresses at 156 to 172 MB/s with about three quarters of the machine to itself. With 65% it
compresses at 94. Versions up to commit 026022e could hang on some tables or restore them wrongly
([what happened](prototype/FINDINGS.md#faults-that-the-benchmark-could-not-show)); don't use those.
In Rattle, [`engine/`](engine/README.md) has a proved arithmetic coder and a small whole compressor
whose round trip is proved for every input.

## Goal

One generic engine, which chooses its models from the content alone, within 0.5% of the best
specialized compressor on every real-world dataset in the benchmark. The specialists are xz,
zstd, brotli, 7-Zip's PPMd, FLAC for audio and lossless JPEG XL for images, as
`prototype/specialists.py` measures them. No model may depend on a file's type or extension.
Models describe general structure, such as grids, recurrences and records, and the engine finds it.

Progress is the count of datasets that meet this, out of 25, at the top of
[`prototype/results/SPECIALISTS.md`](prototype/results/SPECIALISTS.md): 25 of 25. The first goal,
beating zip, is met too.

## Setup

```sh
git clone --recurse-submodules --shallow-submodules <this repo>
```

The Rattle checkout takes about 1 GB of disk. The compiler has no prebuilt
release that we use here; it is bootstrapped from source:

- x86-64 Linux with AVX2, 32 GiB of memory, gcc, rustup
- [Bazelisk](https://bazel.build/install/bazelisk) installed as `bazel`
- four to six hours on 12 cores, according to Rattle's README

```sh
cd third_party/rattle/rattle
(cd ../antt && rustup target add x86_64-unknown-linux-musl)
./bootstrap.sh        # result: build/rattle
```

## Layout

| Path | Contents |
|---|---|
| `.claude/skills/rattle`, `.claude/skills/antt` | Agent skills copied unmodified from Rattle (Apache-2.0) |
| `third_party/rattle` | Rattle, as a pinned submodule |
| `prototype/` | A Python engine and benchmark for trying models before porting them to Rattle |

## Prior art to start from

Rattle ships a [verified zlib](third_party/rattle/rattle/examples/zlib/README.md)
whose contracts prove that decompressing a compressed stream returns the
original bytes.

Rattle is an unmaintained research preview and has not been security audited.

## Updating Rattle

```sh
git -C third_party/rattle fetch --depth 1 origin main
git -C third_party/rattle checkout FETCH_HEAD
rm -r .claude/skills/rattle .claude/skills/antt
cp -r third_party/rattle/skills/rattle third_party/rattle/skills/antt .claude/skills/
```

Commit the submodule and the skills together, so that they stay in step.
