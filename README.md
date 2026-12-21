# CompressionAlgo

An exploration of building a compression engine in
[Rattle](https://github.com/anthropics/rattle), Anthropic's Rust-like language
with machine-checked contracts and proofs.

**Status:** a Python prototype in [`prototype/`](prototype/README.md) compresses better than zip on 24 of
25 real-world datasets, and is 32.7% smaller in total. [The findings](prototype/FINDINGS.md) say which
ideas worked on which data. Nothing is written in Rattle yet.

The current goal is to beat zip (Deflate, level 9) on each kind of data.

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
