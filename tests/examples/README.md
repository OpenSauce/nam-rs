# Real captures (gitignored)

This directory holds real, trained `.nam` captures, A1 and A2, used as parity inputs.
They are **gitignored** because each carries its author's licence. Committed fixtures
live in `tests/fixtures/` and are synthetic or taken from NAM Core's MIT examples.

Tests that read this directory **skip cleanly when it is empty**, as it is in CI. When
it holds captures, each one is run through the NAM Core oracle (`tests/oracle/`), so a
full `cargo test` takes minutes.

Drop any `.nam` file here to add it to the real-capture parser, metadata and parity
tests. Nothing in the tests depends on a particular file being present.
