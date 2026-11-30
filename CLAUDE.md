# CLAUDE.md

Guidance for agents working in **nam-rs**: pure-Rust, real-time-safe inference for
[Neural Amp Modeler](https://www.neuralampmodeler.com/) (NAM) `.nam` files. Published on
crates.io; `rustortion` is the first consumer.

## The two contracts

Every change holds both. The "Design contract" section of the crate doc in `src/lib.rs`
states them for users.

1. **Parity** — output matches the reference implementations for the same file and
   input, from the first sample. The bounds are `MAX_ESR` and `MAX_SAMPLE_ERROR` in
   `tests/common/mod.rs`; quote them from there. Expected values come from an oracle
   (Python NAM or NAM Core), never from a hand or from nam-rs itself.
2. **Real-time safety** — processing, `reset` and slimmable switching allocate nothing,
   take no locks and make no system calls. All scratch is allocated at construction.
   `tests/rt_safety.rs` enforces it with `assert_no_alloc`; a new hot-path entry point
   gets a test there.

## Vocabulary

`CONTEXT.md` is the glossary. Read it before writing any doc comment, README text,
commit, issue or PR, then use its terms and keep to its _Avoid_ lists. The one most often
misused: **parity** is the numeric claim only, and how much of NAM Core's feature surface
is implemented is **feature coverage**.

## The published surface

- Any public-API change is breaking. Stay in `0.x`, where a breaking change bumps the
  minor; `1.0.0` waits until the surface has settled.
- Rustdoc is part of the API and changes in the same commit as the code: the crate-level
  `//!` doc in `src/lib.rs`, the `///` on every public item, and `README.md`. The crate
  doc and the README are doctested, so `cargo test --doc` is the staleness guard.
- `README.md` is the landing page and `src/lib.rs` is the reference. Detail goes in
  `lib.rs`; the README stays short and links to it.
- `Cargo.toml`'s `exclude` keeps `tests/` out of the published crate, so anything a user
  needs lives in `src/`, `examples/` or `benches/`.

## Reference implementations

The forward pass is a port. Where the sources disagree, the Python trainer is the truth,
and NAM Core's `.cpp` outranks its header comments.

- [neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler) (MIT) — Python
  trainer and exporter. Defines the weight layout (`export_weights`) and the forward math.
- [NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore) (MIT) —
  canonical C++ inference. Pinned as a submodule under `tests/oracle/`, where it is the
  oracle for A2.
- [NeuralAudio](https://github.com/mikeoliphant/NeuralAudio) (MIT) — high-performance C++
  runtime built to match NAM Core. The porting reference for code structure.
- [waveny](https://github.com/nlpodyssey/waveny) (Apache-2.0) — Go port. A conceptual
  cross-check only; its code stays out of this crate.

License texts are in `NOTICE`. Keep attribution intact.

## Format gotchas

- `weights` is one flat `f32` array consumed in `export_weights` order. A WaveNet's final
  element is `head_scale`.
- `sample_rate` is optional and defaults to 48 kHz.
- An LSTM streams from the initial hidden and cell state exported in the file, not from
  zeros.
- A Sequential's own `weights` are empty: each child in `config.models` is a whole file
  with its own. It is settled as a chain, never child by child.

## Dev workflow

```bash
cargo test                                  # parser, parity, rt-safety; fixtures are committed
cargo test --doc                            # crate doc and README examples
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

- `tests/examples/` is gitignored. When it holds real captures, the real-capture tests
  run every one through the oracle and `cargo test` takes minutes; when it is empty, as in
  CI, they skip. For a fast loop run `cargo test --lib` or one test by name.
- Before adding or regenerating a fixture, read `tests/fixtures/README.md`, and
  `tests/oracle/README.md` for the oracle build.

## Conventions

- **TDD.** Forward-pass code starts from a failing test, and the parity test drives the
  implementation. Build a new architecture bottom-up, smallest component first, with a
  unit test for each, as WaveNet was (`Conv1d` → `Layer` → `LayerArray` → `WaveNet`).
- Conventional commits (`feat:`, `fix:`, …), with no `Co-Authored-By` or "Generated with"
  footers.
- Work on feature branches and PR into `main`.
- GitHub issues are the roadmap; #33 is the feature-coverage checklist. `*.md` is
  gitignored apart from `README.md`, `CONTEXT.md`, this file and the READMEs under
  `tests/`, so plans and working notes stay local.

## Releasing

Only when asked to release:

1. Merge a version-bump PR into `main`.
2. `cargo publish` from `main`.
3. Push an annotated tag `vX.Y.Z` on that commit.
4. Write a GitHub release in the Added / Fixed / Compatibility shape of the earlier ones.
   Those notes are the changelog; there is no `CHANGELOG.md`.
