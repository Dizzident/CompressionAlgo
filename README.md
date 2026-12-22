# CompressionAlgo

An exploration of building a compression engine in
[Rattle](https://github.com/anthropics/rattle), Anthropic's Rust-like language
with machine-checked contracts and proofs.

**Status:** a Python prototype in [`prototype/`](prototype/README.md) meets the goal below on all 25
real-world datasets, and on 23 held-out inputs. It is 38.8% smaller than zip in total, and 9.4%
smaller than the best specialist picked for each dataset. [The findings](prototype/FINDINGS.md) say which ideas worked on which data.
Nothing is written in Rattle yet.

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
