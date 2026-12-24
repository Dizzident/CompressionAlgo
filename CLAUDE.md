# CompressionAlgo

We are exploring a compression engine written in Rattle, with proofs in AnTT.

- Neither language is Rust, Lean or Agda. Before writing any, use the `rattle`
  skill (`.rt`, `specs/`, `proofs/`) and the `antt` skill (`.antt`).
- The skills give paths from the root of Rattle's repository. Here that root is
  `third_party/rattle/`, so `rattle/docs/GUIDE.md` means
  `third_party/rattle/rattle/docs/GUIDE.md`.
- If `third_party/rattle` is empty, run `git submodule update --init --depth 1`.
- Check for `third_party/rattle/rattle/build/rattle` before assuming that the
  compiler exists. Bootstrapping takes hours, so ask before starting it.
- `third_party/rattle` and `.claude/skills/{rattle,antt}` are upstream copies.
  Don't edit them; see "Updating Rattle" in the README.
- Closest prior art: `third_party/rattle/rattle/examples/zlib`.
- `prototype/` is a Python engine for trying predictors quickly (`uv run pytest -q tests`,
  `uv run python bench.py`). Every predictor must round-trip exactly; the tests check each one.
  Read `prototype/FINDINGS.md` before proposing a new predictor.
- The goal is in README.md: one generic engine within 0.5% of the best specialist on every
  real-world dataset. Never add a predictor that keys on a file's type, extension or format headers.
