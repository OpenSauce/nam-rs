//! Real-time safety harness: the audio hot path MUST NOT allocate.
//!
//! `WaveNet::process_buffer` is the function called from the audio thread. It may
//! not allocate, lock, or make syscalls. We enforce the allocation half here with
//! `assert_no_alloc`: any heap activity inside the guarded closure fails the test.
//!
//! `WaveNet::new` is allowed to allocate (it runs off the audio thread), so it sits
//! outside the guard.

use assert_no_alloc::*;
use nam_rs::{Linear, Lstm, Model, NamModel, WaveNet};

#[cfg(debug_assertions)]
#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

#[test]
fn process_buffer_does_not_allocate() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference.nam");
    let json = std::fs::read_to_string(path).expect("reference.nam (see tests/fixtures/README.md)");
    let model = NamModel::from_json_str(&json).expect("parse model");
    let mut wn = WaveNet::new(&model).expect("build WaveNet");
    // Longer than the block kernel's MAX_BLOCK (1024) so the multi-chunk loop in
    // `process_buffer` runs under the alloc guard, not just a single chunk.
    let mut buffer = vec![0.0_f32; 2100];

    // Warm up any lazy-but-bounded state outside the guard, then assert the steady
    // state allocates nothing.
    wn.process_buffer(&mut buffer);
    assert_no_alloc(|| {
        wn.process_buffer(&mut buffer);
    });
}

#[test]
fn conv_head_process_buffer_does_not_allocate() {
    // The multi-tap convolutional head (A2) takes a different build path than the
    // 1-tap A1 head (a per-array `Conv1d` ring instead of a plain rechannel). Its
    // ring is pre-allocated in `new`, so the hot path must still be alloc-free —
    // pin that here so a future head-path change can't regress it unnoticed.
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/conv_head.nam");
    let json = std::fs::read_to_string(path).expect("conv_head.nam");
    let model = NamModel::from_json_str(&json).expect("parse model");
    let mut wn = WaveNet::new(&model).expect("build WaveNet");
    // Longer than MAX_BLOCK (1024) so the multi-chunk loop runs under the guard.
    let mut buffer = vec![0.0_f32; 2100];

    wn.process_buffer(&mut buffer); // warm up off-guard
    assert_no_alloc(|| {
        wn.process_buffer(&mut buffer);
    });
}

#[test]
fn dilated_head_process_buffer_does_not_allocate() {
    // A per-array head with `head_dilation > 1` keeps a longer history than the
    // same head undilated (its taps are further apart), in the same pre-allocated
    // `Conv1d` buffer. `process_buffer` must stay alloc-free with it.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/a2_head_dilation.nam");
    let json = std::fs::read_to_string(path).expect("a2_head_dilation.nam");
    let model = NamModel::from_json_str(&json).expect("parse model");
    let mut wn = WaveNet::new(&model).expect("build WaveNet");
    // Longer than MAX_BLOCK (1024) so the multi-chunk loop runs under the guard.
    let mut buffer = vec![0.0_f32; 2100];

    wn.process_buffer(&mut buffer); // warm up off-guard
    assert_no_alloc(|| {
        wn.process_buffer(&mut buffer);
    });
}

#[test]
fn post_stack_head_process_buffer_does_not_allocate() {
    // The post-stack head (an `activation -> Conv1d` chain after the arrays) runs on
    // the hot path. Its convs and the `head_scale` scaling scratch are pre-allocated
    // in `new`, so `process_buffer` must stay alloc-free — pin it here.
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/post_stack_head.nam");
    let json = std::fs::read_to_string(path).expect("post_stack_head.nam");
    let model = NamModel::from_json_str(&json).expect("parse model");
    let mut wn = WaveNet::new(&model).expect("build WaveNet");
    let mut buffer = vec![0.0_f32; 2100]; // > MAX_BLOCK

    wn.process_buffer(&mut buffer); // warm up off-guard
    assert_no_alloc(|| {
        wn.process_buffer(&mut buffer);
    });
}

#[test]
fn condition_dsp_process_buffer_does_not_allocate() {
    // The nested condition_dsp model runs on the hot path: its output replaces the
    // array conditioning. The nested `Model::process_buffer` is RT-safe by contract,
    // and the parent's feeding scratch (`cond_dsp_out`) is pre-allocated in `new`, so
    // the whole `process_buffer` must stay alloc-free.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/condition_dsp_mono.nam");
    let json = std::fs::read_to_string(path).expect("condition_dsp_mono.nam");
    let model = NamModel::from_json_str(&json).expect("parse model");
    let mut wn = WaveNet::new(&model).expect("build WaveNet");
    let mut buffer = vec![0.0_f32; 2100]; // > MAX_BLOCK

    wn.process_buffer(&mut buffer); // warm up off-guard (both nested + outer)
    assert_no_alloc(|| {
        wn.process_buffer(&mut buffer);
    });
}

#[test]
fn multi_channel_condition_dsp_process_buffer_does_not_allocate() {
    // A multi-channel-output condition_dsp (the `wavenet_condition_dsp.nam` example,
    // `condition_size == 3`) runs the nested model via `process_block_multi`, writing
    // its 3 output rows into the parent's pre-allocated `cond_dsp_out` (sized
    // `cond_out_ch × MAX_BLOCK` in `new`). The nested `Model::process_block_multi` is
    // RT-safe by contract, so the whole `process_buffer` must stay alloc-free.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wavenet_condition_dsp.nam");
    let json = std::fs::read_to_string(path).expect("wavenet_condition_dsp.nam");
    let model = NamModel::from_json_str(&json).expect("parse model");
    let mut wn = WaveNet::new(&model).expect("multi-channel condition_dsp builds");
    let mut buffer = vec![0.0_f32; 2100]; // > MAX_BLOCK

    wn.process_buffer(&mut buffer); // warm up off-guard (both nested + outer)
    assert_no_alloc(|| {
        wn.process_buffer(&mut buffer);
    });
}

#[test]
fn a2_synthetic_process_buffer_does_not_allocate() {
    // The richest A2 path: FiLM + BLENDED gating + layer1x1_post_film. Every FiLM owns
    // pre-allocated scratch, Gating is scratchless, and the Layer's `*_blk` buffers are
    // sized in `new`, so the hot path must allocate nothing. Skips if the fixture is
    // absent (e.g. the oracle could not be built in this environment).
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/a2_blended.nam");
    if !path.exists() {
        eprintln!("skip: a2_blended.nam absent");
        return;
    }
    let json = std::fs::read_to_string(&path).unwrap();
    let model = NamModel::from_json_str(&json).unwrap();
    let mut wn = WaveNet::new(&model).expect("a2_blended builds");
    let mut buffer = vec![0.1_f32; 2048];

    wn.process_buffer(&mut buffer); // warm up off-guard
    assert_no_alloc(|| {
        wn.process_buffer(&mut buffer);
    });
}

#[test]
fn hardtanh_softsign_silu_hardswish_and_fasttanh_do_not_allocate() {
    // The two WaveNets that use all five as primary and as gate activations, and the
    // one with Hardswish in its post-stack head: the block path and the per-sample
    // path, which reach an activation through different code.
    for name in [
        "a2_activations_gated.nam",
        "a2_activations_blended.nam",
        "post_stack_head_hardswish.nam",
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        let json = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let model = NamModel::from_json_str(&json).unwrap();
        let mut m = Model::from_nam(&model).unwrap_or_else(|e| panic!("{name} builds: {e}"));
        let mut buffer = vec![0.1_f32; 2048];

        m.process_buffer(&mut buffer); // warm up off-guard
        assert_no_alloc(|| {
            m.process_buffer(&mut buffer);
            for x in &mut buffer[..64] {
                *x = m.process_sample(*x);
            }
            m.reset();
        });
    }
}

#[test]
fn lstm_process_buffer_does_not_allocate() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference_lstm.nam");
    let json = std::fs::read_to_string(path).expect("reference_lstm.nam");
    let model = NamModel::from_json_str(&json).expect("parse model");
    let mut net = Lstm::new(&model).expect("build Lstm");
    let mut buffer = vec![0.0_f32; 512];

    net.process_buffer(&mut buffer); // warm up off-guard
    assert_no_alloc(|| {
        net.process_buffer(&mut buffer);
    });
}

#[test]
fn linear_process_and_reset_do_not_allocate() {
    // The raw type, with no warm-up call outside the guard: both entry points and
    // `reset`. One response is longer than the block kernel's block and one shorter,
    // and each is fed enough for its history to be moved back to the front of its
    // buffer more than once, so that move runs under the guard as well.
    for name in ["linear_long.nam", "linear_short_bias.nam"] {
        let mut net = Linear::new(&parse_fixture(name)).expect("build Linear");
        let mut buffer = vec![0.0_f32; 2100]; // > the block kernel's block
        assert_no_alloc(|| {
            for _ in 0..4 {
                net.process_buffer(&mut buffer);
                for s in buffer.iter_mut() {
                    *s = net.process_sample(*s);
                }
            }
            net.reset();
            net.process_buffer(&mut buffer);
            let _ = net.process_sample(0.5);
        });
    }
}

#[test]
fn slimmable_process_and_select_do_not_allocate() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/slimmable_container.nam");
    let json = std::fs::read_to_string(path).expect("slimmable_container.nam");
    let model = NamModel::from_json_str(&json).expect("parse container");
    let mut m = Model::from_nam(&model).expect("build container");
    let mut buffer = vec![0.0_f32; 512];

    // Warm up each submodel off-guard (select then process), so any lazy-but-bounded
    // state is initialized before the guard.
    for i in 0..m.as_slimmable().unwrap().len() {
        m.as_slimmable_mut().unwrap().select(i);
        m.process_buffer(&mut buffer);
    }

    assert_no_alloc(|| {
        // Switching the active submodel is a single index write — no allocation.
        m.as_slimmable_mut().unwrap().select(2);
        m.process_buffer(&mut buffer);
        m.as_slimmable_mut().unwrap().set_slim_size(0.0);
        m.process_buffer(&mut buffer);
        // The breakpoints are a borrow of the stored thresholds, not a fresh Vec.
        assert_eq!(m.as_slimmable().unwrap().size_breakpoints().len(), 2);
        // reset() restores *every* submodel's settled state (iterate a Vec, copy into
        // pre-allocated buffers): still allocation-free, so a host may call it on the
        // audio thread. The same goes for the un-prewarmed variant.
        m.reset();
        m.process_buffer(&mut buffer);
        m.reset_without_prewarm();
    });
}

/// A WaveNet with a dilated head, a WaveNet with a nested condition_dsp, a WaveNet
/// conditioned by an LSTM, an LSTM, a container (an LSTM and two WaveNets), a Linear,
/// a WaveNet conditioned by a Linear, and two Sequential chains (an LSTM then a Linear
/// that settles with the LSTM's resting output in its history; a container then
/// another chain): every shape state can take.
const STATEFUL_FIXTURES: [&str; 9] = [
    "a2_head_dilation.nam",
    "wavenet_condition_dsp.nam",
    "condition_dsp_lstm.nam",
    "reference_lstm.nam",
    "slimmable_container.nam",
    "linear_long.nam",
    "condition_dsp_linear.nam",
    "sequential_unsettled.nam",
    "sequential_nested.nam",
];

fn parse_fixture(name: &str) -> NamModel {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let json = std::fs::read_to_string(path).expect("fixture");
    NamModel::from_json_str(&json).expect("parse model")
}

/// A fixture model as raw JSON, for nesting in a file assembled by a test.
fn fixture_json(name: &str) -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let json = std::fs::read_to_string(path).expect("fixture");
    serde_json::from_str(&json).expect("fixture model must be JSON")
}

/// Every committed Sequential: a WaveNet then a Linear, an LSTM then a Linear, one of
/// each, a chain whose LSTM does not start settled, and a container then a chain.
const SEQUENTIAL_FIXTURES: [&str; 5] = [
    "sequential_wavenet_linear.nam",
    "sequential_lstm_linear.nam",
    "sequential_three.nam",
    "sequential_unsettled.nam",
    "sequential_nested.nam",
];

#[test]
fn sequential_process_and_reset_do_not_allocate() {
    // A chain passes one block through its children in place, so it has no buffer
    // of its own to grow: both entry points and both resets, on a chain from each
    // constructor, with no warm-up call outside the guard.
    for name in SEQUENTIAL_FIXTURES {
        let nam = parse_fixture(name);
        let mut buffer = vec![0.0_f32; 2100]; // > MAX_BLOCK
        for mut m in [
            Model::from_nam(&nam).expect("build chain"),
            Model::from_nam_without_prewarm(&nam).expect("build chain"),
        ] {
            assert!(matches!(m, Model::Sequential(_)), "{name}");
            assert_no_alloc(|| {
                m.process_buffer(&mut buffer);
                for s in buffer.iter_mut().take(300) {
                    *s = m.process_sample(*s);
                }
                m.process_buffer(&mut buffer);
                m.reset();
                m.process_buffer(&mut buffer);
                let _ = m.process_sample(0.5);
                m.reset_without_prewarm();
                m.process_buffer(&mut buffer);
                m.reset();
                // The accessors are plain reads.
                let _ = (m.prewarm_samples(), m.receptive_field());
                let _ = (m.expected_sample_rate(), m.loudness());
            });
        }
    }
}

#[test]
fn a_container_of_sequential_submodels_switches_without_allocating() {
    // A chain nested the other way: as a container's submodel. Switching to one
    // with a reset copies back the settled state of every child of that chain.
    let container = serde_json::json!({
        "version": "0.7.0",
        "architecture": "SlimmableContainer",
        "sample_rate": 48000,
        "config": { "submodels": [
            { "max_value": 0.5, "model": fixture_json("sequential_unsettled.nam") },
            { "max_value": 1.0, "model": fixture_json("sequential_nested.nam") },
        ]},
        "weights": [],
    });
    let nam = NamModel::from_json_str(&container.to_string()).expect("parse container");
    let mut buffer = vec![0.0_f32; 2100]; // > MAX_BLOCK
    for mut m in [
        Model::from_nam(&nam).expect("build container"),
        Model::from_nam_without_prewarm(&nam).expect("build container"),
    ] {
        assert_no_alloc(|| {
            for i in [0, 1, 0, 1] {
                m.as_slimmable_mut().unwrap().select_and_reset(i);
                m.process_buffer(&mut buffer);
                let _ = m.process_sample(0.5);
            }
            m.as_slimmable_mut().unwrap().set_slim_size(0.0);
            m.process_buffer(&mut buffer);
            m.reset();
            m.process_buffer(&mut buffer);
            m.reset_without_prewarm();
            m.prewarm();
        });
    }
}

#[test]
fn slimmable_select_and_reset_does_not_allocate() {
    // `select_and_reset` restores the incoming submodel's settled state (a copy into
    // pre-allocated buffers) and then writes the index. Checked across every
    // submodel, on a container from each constructor, with no warm-up call outside
    // the guard.
    let nam = parse_fixture("slimmable_container.nam");
    let mut buffer = vec![0.0_f32; 2100]; // > MAX_BLOCK
    for mut m in [
        Model::from_nam(&nam).expect("build container"),
        Model::from_nam_without_prewarm(&nam).expect("build container"),
    ] {
        let n = m.as_slimmable().unwrap().len();
        assert_no_alloc(|| {
            // Twice round, so every submodel is switched to both clean and dirty.
            for i in (0..n).chain(0..n) {
                m.as_slimmable_mut().unwrap().select_and_reset(i);
                m.process_buffer(&mut buffer);
            }
            // The no-change path, and the clamped one.
            m.as_slimmable_mut().unwrap().select_and_reset(n - 1);
            m.as_slimmable_mut().unwrap().select_and_reset(usize::MAX);
            m.process_buffer(&mut buffer);
            // The dial-flavoured twin: down to the first submodel, up to the last,
            // then a move that crosses no breakpoint.
            for v in [0.0, 1.0, 0.9] {
                m.as_slimmable_mut().unwrap().set_slim_size_and_reset(v);
                m.process_buffer(&mut buffer);
            }
        });
    }
}

#[test]
fn reset_and_reset_without_prewarm_do_not_allocate() {
    // `reset` restores the settled state captured at construction by copying it back;
    // `reset_without_prewarm` clears to the zero-filled state. Neither may allocate:
    // a host is allowed to call them on the audio thread. Checked on a model from
    // each constructor, with no warm-up call outside the guard.
    for name in STATEFUL_FIXTURES {
        let nam = parse_fixture(name);
        let mut buffer = vec![0.0_f32; 2100]; // > MAX_BLOCK
        for mut m in [
            Model::from_nam(&nam).expect("build model"),
            Model::from_nam_without_prewarm(&nam).expect("build model"),
        ] {
            assert_no_alloc(|| {
                m.reset();
                m.process_buffer(&mut buffer);
                m.reset();
                m.process_buffer(&mut buffer);
                m.reset_without_prewarm();
                m.process_buffer(&mut buffer);
                m.reset_without_prewarm();
                m.reset();
            });
        }
    }
}

#[test]
fn prewarm_does_not_allocate() {
    // `prewarm` is a setup call rather than an audio-thread one, but it is still
    // allocation-free on every architecture: the silence it pushes lives on the stack.
    for name in STATEFUL_FIXTURES {
        let mut m = Model::from_nam_without_prewarm(&parse_fixture(name)).expect("build model");
        assert_no_alloc(|| {
            m.prewarm();
            m.reset_without_prewarm();
            m.prewarm();
        });
    }
}

#[test]
fn reset_on_a_hand_wrapped_raw_model_does_not_allocate() {
    // A `Model` assembled around a raw `WaveNet::new` / `Lstm::new` has no captured
    // settled state, so `reset` clears and re-runs the prewarm. Slower, but it must
    // still not allocate. (A raw `Linear::new` has nothing to capture: its reset is
    // the same clear either way.)
    let mut wavenet = Model::WaveNet(Box::new(
        WaveNet::new(&parse_fixture("wavenet_condition_dsp.nam")).expect("build WaveNet"),
    ));
    let mut lstm = Model::Lstm(Lstm::new(&parse_fixture("reference_lstm.nam")).expect("build"));
    let mut linear =
        Model::Linear(Linear::new(&parse_fixture("linear_short_bias.nam")).expect("build"));
    assert_no_alloc(|| {
        wavenet.reset();
        lstm.reset();
        linear.reset();
    });
}
