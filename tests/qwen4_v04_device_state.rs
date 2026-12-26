//! Device-resident Qwen4 state against direct host math on every compiled backend.
//! Shapes are deliberately uneven, so swapped dimensions cannot cancel out.

#![cfg(feature = "gpu")]

#[path = "common/gpu.rs"]
mod gpu;

use cria_kernels::recurrent::{DeltaNetWeights, DeviceDeltaNet, DeviceLexical, LexicalWeights};
use cria_kernels::sparse_attention::{DeviceQsa, QsaNorms, QsaShape};
use cria_recipes::LinearAttentionConfig;
use cria_runtime::{DeltaNetLayerState, gated_deltanet_step, learned_decay, sigmoid, silu};
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;

const EPS: f32 = 1e-6;

/// Deterministic values in `[-scale, scale]`.
fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

fn upload(c: &Client, v: &[f32]) -> Handle {
    c.create_from_slice(bytemuck::cast_slice(v))
}

fn download(c: &Client, h: Handle) -> Vec<f32> {
    bytemuck::cast_slice(&c.read_one(h).unwrap()).to_vec()
}

fn relative_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let norm = expected.iter().map(|e| e * e).sum::<f32>().sqrt().max(1e-6);
    let diff = actual.iter().zip(expected).map(|(a, e)| (a - e).powi(2));
    diff.sum::<f32>().sqrt() / norm
}

#[track_caller]
fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    let error = relative_error(actual, expected);
    assert!(error < 1e-5, "{label}: relative error {error}");
}

fn rms_normalize(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    x.iter()
        .zip(w)
        .map(|(v, w)| v / (mean + EPS).sqrt() * w)
        .collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cube(launch_unchecked)]
fn exp_neg_kernel(x: &[f32], out: &mut [f32]) {
    out[ABSOLUTE_POS] = cria_kernels::ops::dequant::exp_neg_cube(x[ABSOLUTE_POS]);
}

fn exponential_is_accurate(c: &Client) {
    let n = 1 << 16;
    // Decay factors have small arguments and are multiplied thousands of times. There the mean
    // error matters most. Elsewhere scaling the argument costs up to half a unit of `x * log2(e)`.
    for (low, high, bias, worst) in [(0.0, 0.5, 1e-8, 1.5e-7), (-20.0, 40.0, 3e-7, 3e-6)] {
        let x: Vec<f32> = (0..n)
            .map(|i| low + (high - low) * i as f32 / n as f32)
            .collect();
        let out = c.empty(n * 4);
        unsafe {
            exp_neg_kernel::launch_unchecked(
                c,
                CubeCount::Static((n / 256) as u32, 1, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(upload(c, &x), n),
                BufferArg::from_raw_parts(out.clone(), n),
            );
        }
        let errors: Vec<f64> = download(c, out)
            .iter()
            .zip(&x)
            .map(|(&y, &x)| f64::from(y) / (-f64::from(x)).exp() - 1.0)
            .collect();
        let mean = errors.iter().sum::<f64>() / n as f64;
        let max = errors.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        eprintln!("exp(-x) on [{low}, {high}]: mean error {mean:.1e}, worst {max:.1e}");
        assert!(mean.abs() < bias && max < worst, "inaccurate exponential");
    }
}

/// Slow decay keeps old tokens alive for thousands of steps, as long prompts do.
fn deltanet_does_not_drift(c: &Client) {
    let lin: LinearAttentionConfig = serde_json::from_value(serde_json::json!({
        "kind": "gated_deltanet", "num_k_heads": 1, "num_v_heads": 2, "key_head_dim": 32,
        "value_head_dim": 32, "conv_kernel": 4, "gate_activation": "sigmoid", "state_dtype": "f32"
    }))
    .unwrap();
    let n = 2 * 32 + 2 * 32;
    let (conv, norm) = (values(1, n * 4, 0.6), values(2, 32, 1.0));
    let (log_rate, bias) = ([-9.0f32, -7.0], [0.3f32, -0.2]);
    let rate = log_rate.map(f32::exp);
    let weights = DeltaNetWeights {
        conv: upload(c, &conv),
        norm: upload(c, &norm),
        rate: upload(c, &rate),
        bias: upload(c, &bias),
        key_heads: 1,
        value_heads: 2,
        key_dim: 32,
        value_dim: 32,
        taps: 4,
    };
    let mut host = DeltaNetLayerState::new(&lin, false);
    let mut device = DeviceDeltaNet::new(c, &weights);
    for t in 0..2500 {
        let qkv = values(100 + t as u64, n, 1.0);
        let z = values(9000 + t as u64, 64, 1.0);
        let mut a = vec![0.1, -0.4];
        // Rare writes leave the state dominated by decay.
        let b = vec![if t < 8 { 4.0 } else { -14.0 }; 2];
        let h = |v: &[f32]| upload(c, v);
        let out = device.step(c, &weights, t, h(&qkv), h(&z), h(&a), h(&b), EPS);
        learned_decay(&mut a, &log_rate, &bias);
        let expected = gated_deltanet_step(&lin, &qkv, &z, &a, &b, &conv, &norm, EPS, &mut host);
        if t % 500 == 499 {
            let state = device.head_state(c);
            let error = relative_error(&state, &host.state);
            eprintln!(
                "DeltaNet state after {} steps: relative error {error:.1e}",
                t + 1
            );
            assert_close(&state, &host.state, &format!("state after {} steps", t + 1));
            assert_close(
                &download(c, out),
                &expected,
                &format!("output after {} steps", t + 1),
            );
        }
    }
}

fn deltanet_matches_host(c: &Client) {
    let lin: LinearAttentionConfig = serde_json::from_value(serde_json::json!({
        "kind": "gated_deltanet", "num_k_heads": 3, "num_v_heads": 6, "key_head_dim": 32,
        "value_head_dim": 64, "conv_kernel": 4, "gate_activation": "sigmoid", "state_dtype": "f32"
    }))
    .unwrap();
    let n = 2 * 3 * 32 + 6 * 64;
    let conv = values(1, n * 4, 0.6);
    let norm = values(2, 64, 1.0);
    let log_rate = values(3, 6, 2.0);
    let bias = values(4, 6, 3.0);
    let rate: Vec<_> = log_rate.iter().map(|a| a.exp()).collect();
    let weights = DeltaNetWeights {
        conv: upload(c, &conv),
        norm: upload(c, &norm),
        rate: upload(c, &rate),
        bias: upload(c, &bias),
        key_heads: 3,
        value_heads: 6,
        key_dim: 32,
        value_dim: 64,
        taps: 4,
    };
    let mut host = DeltaNetLayerState::new(&lin, false);
    let mut device = DeviceDeltaNet::new(c, &weights);
    // A snapshot in the middle must keep producing the original sequence.
    let mut snapshot = None;
    let step = |device: &mut DeviceDeltaNet, t: usize| {
        let seed = 100 + 10 * t as u64;
        let qkv = values(seed, n, 2.0);
        let z = values(seed + 1, 6 * 64, 3.0);
        // Large values cover the linear end of softplus.
        let a = values(seed + 2, 6, if t.is_multiple_of(5) { 40.0 } else { 3.0 });
        let b = values(seed + 3, 6, 4.0);
        let h = |v: &[f32]| upload(c, v);
        let out = device.step(c, &weights, t, h(&qkv), h(&z), h(&a), h(&b), EPS);
        (qkv, z, a, b, download(c, out))
    };
    let mut outputs = Vec::new();
    for t in 0..24 {
        if t == 11 {
            snapshot = Some(device.clone());
        }
        let (qkv, z, mut a, b, actual) = step(&mut device, t);
        learned_decay(&mut a, &log_rate, &bias);
        let expected = gated_deltanet_step(&lin, &qkv, &z, &a, &b, &conv, &norm, EPS, &mut host);
        assert_close(&actual, &expected, &format!("DeltaNet step {t}"));
        outputs.push(actual);
    }
    let mut snapshot = snapshot.unwrap();
    for (t, expected) in outputs.iter().enumerate().skip(11) {
        assert_eq!(&step(&mut snapshot, t).4, expected, "snapshot step {t}");
    }
}

fn lexical_matches_host(c: &Client) {
    let (streams, hidden) = (3, 96);
    let n = streams * hidden;
    let conv = values(1, n * 4, 0.7);
    let norms: Vec<_> = (2..5)
        .map(|s| {
            values(s, n, 0.4)
                .iter()
                .map(|v| v + 1.0)
                .collect::<Vec<_>>()
        })
        .collect();
    let weights = LexicalWeights {
        conv: upload(c, &conv),
        key_norm: upload(c, &norms[0]),
        query_norm: upload(c, &norms[1]),
        conv_norm: upload(c, &norms[2]),
        streams,
        hidden,
        taps: 4,
        dilation: 3,
    };
    let by_stream = |x: &[f32], w: &[f32]| -> Vec<f32> {
        x.chunks(hidden)
            .zip(w.chunks(hidden))
            .flat_map(|(x, w)| rms_normalize(x, w))
            .collect()
    };
    let mut device = DeviceLexical::new(c, &weights);
    let mut history: Vec<Vec<f32>> = Vec::new();
    for t in 0..25 {
        let seed = 100 + 10 * t as u64;
        let x = values(seed, n, 1.5);
        // An all-zero key gives a zero dot product, whose gate must be exactly one half.
        let key = values(seed + 1, n, if t == 7 { 0.0 } else { 1.0 });
        let value = values(seed + 2, hidden, 2.0);
        let out = device.step(
            c,
            &weights,
            t,
            upload(c, &x),
            upload(c, &key),
            upload(c, &value),
            EPS,
        );
        let (k, q) = (by_stream(&key, &norms[0]), by_stream(&x, &norms[1]));
        let gated: Vec<f32> = k
            .chunks(hidden)
            .zip(q.chunks(hidden))
            .flat_map(|(k, q)| {
                let d = dot(k, q) / (hidden as f32).sqrt();
                let sign = if d == 0.0 { 0.0 } else { d.signum() };
                let gate = sigmoid(sign * d.abs().max(1e-6).sqrt());
                value.iter().map(move |v| gate * v).collect::<Vec<_>>()
            })
            .collect();
        history.push(by_stream(&gated, &norms[2]));
        let expected: Vec<_> = (0..n)
            .map(|i| {
                let tap = |back: usize| t.checked_sub(back).map_or(0.0, |s| history[s][i]);
                let sum: f32 = (0..4).map(|j| conv[i * 4 + j] * tap((3 - j) * 3)).sum();
                gated[i] + silu(sum)
            })
            .collect();
        assert_close(&download(c, out), &expected, &format!("lexical step {t}"));
    }
}

fn rotate(x: &mut [f32], rotary: usize, pos: usize, theta: f64) {
    let half = rotary / 2;
    for i in 0..half {
        let angle = pos as f64 / theta.powf((2 * i) as f64 / rotary as f64);
        let (sin, cos) = (angle as f32).sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = b * cos + a * sin;
    }
}

/// The cache starts with room for 64 tokens, and `s` drops groups once `4 * group_budget` tokens
/// are complete. `steps` should cross both limits. Host math runs for the steps in `checks`.
fn sparse_attention_matches_host(c: &Client, s: QsaShape, steps: usize, checks: &[usize]) {
    let (d, id) = (s.head_dim, s.index_dim);
    let norm = |seed, n| -> Vec<f32> { values(seed, n, 0.4).iter().map(|v| v + 1.0).collect() };
    let (qn, kn, iqn, ikn) = (norm(1, d), norm(2, d), norm(3, id), norm(4, id));
    let norms = QsaNorms {
        query: upload(c, &qn),
        key: upload(c, &kn),
        index_query: upload(c, &iqn),
        index_key: upload(c, &ikn),
    };
    let mut device = DeviceQsa::new(c, &s);
    let (mut keys, mut vals, mut raw_index) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..steps {
        let seed = 100 + 10 * t as u64;
        let q = values(seed, 2 * s.heads * d, 1.0);
        let k = values(seed + 1, s.kv_heads * d, 1.0);
        let v = values(seed + 2, s.kv_heads * d, 1.0);
        let fused = values(seed + 3, (s.index_heads + 1) * id, 1.0);
        // Continue on a copy sometimes. The abandoned original must not affect it.
        if t % 17 == 3 {
            let mut other = device.clone();
            std::mem::swap(&mut device, &mut other);
            let junk = upload(c, &vec![9.0; q.len()]);
            let part = upload(c, &vec![9.0; k.len()]);
            let index = upload(c, &vec![9.0; fused.len()]);
            other.step(c, &s, &norms, s.rope(c, t), junk, part.clone(), part, index);
        }
        let h = |x: &[f32]| upload(c, x);
        let out = device.step(c, &s, &norms, s.rope(c, t), h(&q), h(&k), h(&v), h(&fused));
        assert_eq!(device.seq_len(), t + 1);

        let prepare = |x: &[f32], w: &[f32], pos| {
            let mut y = rms_normalize(x, w);
            rotate(&mut y, s.rotary_dim, pos, s.theta);
            y
        };
        keys.push(k.chunks(d).map(|k| prepare(k, &kn, t)).collect::<Vec<_>>());
        vals.push(v);
        raw_index.push(fused[s.index_heads * id..].to_vec());
        if !checks.contains(&t) {
            continue;
        }
        let complete = (t + 1) / 4;
        let mut ranked: Vec<_> = (0..complete)
            .map(|g| {
                let mean: Vec<_> = (0..id)
                    .map(|j| {
                        raw_index[4 * g..4 * g + 4]
                            .iter()
                            .map(|k| k[j])
                            .sum::<f32>()
                            / 4.0
                    })
                    .collect();
                let key = prepare(&mean, &ikn, 4 * g);
                let score = fused[..s.index_heads * id]
                    .chunks(id)
                    .map(|q| dot(&prepare(q, &iqn, t), &key).max(0.0))
                    .sum::<f32>();
                (g, score)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(s.group_budget);
        let mut tokens: Vec<_> = ranked.iter().flat_map(|(g, _)| 4 * g..4 * g + 4).collect();
        tokens.extend(4 * complete..t + 1);

        let expected: Vec<f32> = (0..s.heads)
            .flat_map(|head| {
                let pair = &q[2 * head * d..2 * (head + 1) * d];
                let query = prepare(&pair[..d], &qn, t);
                let kv = head / (s.heads / s.kv_heads);
                let scores: Vec<_> = tokens
                    .iter()
                    .map(|&u| dot(&query, &keys[u][kv]) / (d as f32).sqrt())
                    .collect();
                let high = scores.iter().copied().fold(f32::MIN, f32::max);
                let weights: Vec<_> = scores.iter().map(|x| (x - high).exp()).collect();
                let total: f32 = weights.iter().sum();
                (0..d)
                    .map(|i| {
                        let sum: f32 = tokens
                            .iter()
                            .zip(&weights)
                            .map(|(&u, w)| w * vals[u][kv * d + i])
                            .sum();
                        sum / total * sigmoid(pair[d + i])
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_close(&download(c, out), &expected, &format!("attention step {t}"));
    }
}

/// Expert ids are ordered by logit, and equal logits by index.
fn routing_matches_host(c: &Client) {
    for (seed, n, k) in [(1, 256, 8), (2, 256, 8), (3, 60, 4), (4, 300, 6), (5, 8, 8)] {
        let mut logits = values(seed, n, 6.0);
        // Ties among the best experts, and across the selection boundary.
        let best = logits.iter().copied().fold(f32::MIN, f32::max);
        logits[n - 1] = best;
        logits[2] = best;
        if seed == 2 {
            logits.fill(-1.25);
        }
        let (ids, weights) = cria_kernels::resident::route(c, upload(c, &logits), n, k);
        let ids: Vec<u32> = bytemuck::cast_slice(&c.read_one(ids).unwrap()).to_vec();
        let (expected_ids, expected) = cria_runtime::top_k_softmax(&logits, k, true);
        assert_eq!(ids, expected_ids, "experts for case {seed}");
        assert_close(&download(c, weights), &expected, "expert weights");
    }
}

fn run(_: &str, c: Client) {
    routing_matches_host(&c);
    deltanet_does_not_drift(&c);
    exponential_is_accurate(&c);
    deltanet_matches_host(&c);
    lexical_matches_host(&c);
    let small = QsaShape {
        heads: 4,
        kv_heads: 2,
        head_dim: 64,
        rotary_dim: 16,
        index_heads: 3,
        index_dim: 32,
        group_budget: 5,
        theta: 1e7,
        eps: EPS,
    };
    sparse_attention_matches_host(&c, small, 90, &Vec::from_iter(0..90));
    let qwen4 = QsaShape {
        heads: 16,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        index_heads: 4,
        index_dim: 128,
        group_budget: 512,
        ..small
    };
    // The first step that drops a group is the 2052nd.
    let checks = [64, 1023, 2047, 2048, 2050, 2051, 2052, 2055, 2098, 2099];
    sparse_attention_matches_host(&c, qwen4, 2100, &checks);
}

gpu::gpu_tests! {
    device_state_matches_host: crate::run;
}
