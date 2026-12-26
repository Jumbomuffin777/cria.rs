//! v0.2 End-to-End Parity Suite:
//! - Verifies fused `MXFP4`, `MXFP8`, `BF16`, and grouped MoE `#[cube]` kernels on GPU.
//! - Verifies full 2-layer `Qwen4` forward pass (Gated DeltaNet + QSA + 4-branch gated residual +
//!   grouped MoE + zero-copy `mmap` PLE/n-gram offload with `gpu_ple_bytes() == 0`).
//! - Gates: **KL-divergence < 0.05** and **>= 95% top-1 agreement** vs pure-Rust BF16 reference.
//! - Verifies multi-stage asymmetric split matches single-stage GPU execution.

#[cfg(feature = "gpu")]
#[path = "common/gpu.rs"]
mod gpu;

use cria_ocp::open_source;
#[cfg(feature = "gpu")]
use cria_ocp::{OcpBundle, PackOptions, pack_bundle};
use cria_recipes::ModelRecipe;
#[cfg(feature = "gpu")]
use cria_recipes::QuantRecipe;
use cria_runtime::{Qwen4State, ReferenceEngine};
use half::bf16;
use safetensors::tensor::{Dtype, TensorView};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn synthetic_values(seed: usize, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = (i.wrapping_add(seed * 97)) as f32;
            ((t * 0.137).sin() * 0.35 + (t * 0.043).cos() * 0.2) * 0.5
        })
        .collect()
}

fn write_tiny_qwen4_safetensors(path: &Path, model: &ModelRecipe) {
    let specs = model.expected_tensor_specs();
    let mut raw_bytes: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let mut vals = synthetic_values(idx + 1, spec.numel());
        // Add realistic token-preference salience on lm_head rows so top-1 isn't a near-zero tie.
        if spec.name == "lm_head.weight" {
            let cols = spec.cols();
            for row in 0..spec.rows() {
                if row % 17 == 0 {
                    let boost = 2.0 + (row % 5) as f32 * 0.4;
                    for c in 0..cols {
                        vals[row * cols + c] *= boost;
                    }
                }
            }
        }
        let bf16_vals: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
        let bytes = bytemuck::cast_slice(&bf16_vals).to_vec();
        raw_bytes.push((spec.name.clone(), spec.shape.clone(), bytes));
    }
    let views: Vec<(&str, TensorView<'_>)> = raw_bytes
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::BF16, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();
    safetensors::tensor::serialize_to_file(views, None, path).unwrap();
}

#[test]
fn reference_qwen4_tiny_fixture_runs_and_updates_states() {
    let root = repo_root();
    let model =
        ModelRecipe::from_file(root.join("recipes/models/qwen4-tiny-fixture.toml")).unwrap();
    let tmp = TempDir::new().unwrap();
    let st_path = tmp.path().join("model.safetensors");
    write_tiny_qwen4_safetensors(&st_path, &model);

    let src = open_source(&st_path).unwrap();
    let eng = ReferenceEngine::from_source(model.clone(), src.as_ref()).unwrap();
    let mut state = Qwen4State::new(&model);

    for tok in [1u32, 42, 7, 19, 3, 88] {
        let logits = eng.forward_token(tok, &mut state).unwrap();
        assert_eq!(logits.len(), model.dimensions.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
    assert_eq!(state.pos, 6);
    assert_eq!(state.recent_tokens, [19, 3, 88]);
}

#[cfg(feature = "gpu")]
fn run_backend_parity_suite(backend_name: &str, client: cubecl::client::Client) {
    use cria_kernels::{launch_gemv_bf16, launch_gemv_mxfp4, launch_gemv_mxfp8};
    use cria_ocp::{dequantize_tensor, quantize_tensor};
    use cria_recipes::QuantFormat;
    use cria_runtime::{GpuEngine, kl_divergence, top1_argmax};
    use std::sync::Arc;

    // 1. Standalone kernel accuracy vs CPU dequant dot
    let (m, k) = (64usize, 128usize);
    let w_f32: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.071).sin() * 0.8)
        .collect();
    let x_f32: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.113).cos()).collect();
    let x_h = client.create_from_slice(bytemuck::cast_slice(&x_f32));

    for fmt in [
        QuantFormat::Mxfp4E2m1,
        QuantFormat::Mxfp8E4m3,
        QuantFormat::Bf16,
    ] {
        let qt = quantize_tensor(&w_f32, &[m, k], fmt).unwrap();
        let dq = dequantize_tensor(
            &qt.data,
            &qt.scales,
            qt.tensor_scale,
            &[m, k],
            &qt.padded_shape,
            fmt,
        )
        .unwrap();
        let wd = client.create_from_slice(&qt.data);
        let out_h = client.empty(m * 4);
        match fmt {
            QuantFormat::Mxfp4E2m1 => {
                let ws = client.create_from_slice(&qt.scales);
                launch_gemv_mxfp4(&client, wd, ws, x_h.clone(), out_h.clone(), m, k, 1);
            }
            QuantFormat::Mxfp8E4m3 => {
                let ws = client.create_from_slice(&qt.scales);
                launch_gemv_mxfp8(&client, wd, ws, x_h.clone(), out_h.clone(), m, k, 1);
            }
            QuantFormat::Bf16 => {
                launch_gemv_bf16(&client, wd, x_h.clone(), out_h.clone(), m, k, 1);
            }
            _ => unreachable!(),
        }
        let bytes = client.read_one(out_h).unwrap();
        let gpu = bytemuck::cast_slice::<u8, f32>(&bytes);
        let mut max_err = 0.0f32;
        for r in 0..m {
            let cpu: f32 = (0..k).map(|j| dq[r * k + j] * x_f32[j]).sum();
            max_err = max_err.max((gpu[r] - cpu).abs());
        }
        eprintln!("[{backend_name}] gemv {fmt:?} max_err={max_err:.6}");
        assert!(
            max_err < 1e-3,
            "[{backend_name}] gemv {fmt:?} max_err too high: {max_err}"
        );
    }

    // 2. Full 2-layer Qwen4 parity (prefill 6 tokens + decode 4 steps)
    let root = repo_root();
    let model =
        ModelRecipe::from_file(root.join("recipes/models/qwen4-tiny-fixture.toml")).unwrap();
    let quant =
        QuantRecipe::from_file(root.join("recipes/quants/mxfp4-moe-mxfp8-attn.toml")).unwrap();
    let tmp = TempDir::new().unwrap();
    let st_path = tmp.path().join("model.safetensors");
    write_tiny_qwen4_safetensors(&st_path, &model);

    let bundle_dir = tmp.path().join("qwen4.cria");
    let src = open_source(&st_path).unwrap();
    pack_bundle(
        src.as_ref(),
        &model,
        &quant,
        &bundle_dir,
        PackOptions::default(),
    )
    .unwrap();

    let ref_eng = ReferenceEngine::from_source(model.clone(), src.as_ref()).unwrap();
    let ocp = Arc::new(OcpBundle::open(&bundle_dir).unwrap());
    let gpu_eng = GpuEngine::load_single(Arc::clone(&ocp), client.clone()).unwrap();
    assert_eq!(gpu_eng.gpu_ple_bytes(), 0, "PLE table must stay off VRAM");

    let mut ref_state = Qwen4State::new(&model);
    let mut gpu_state = Qwen4State::new(&model);
    let prompt = [1u32, 42, 7, 19, 3, 88];
    let mut max_kl = 0.0f32;
    let mut agree = 0usize;
    let mut total_steps = 0usize;

    let mut last_ref = Vec::new();
    for &tok in &prompt {
        last_ref = ref_eng.forward_token(tok, &mut ref_state).unwrap();
        let last_gpu = gpu_eng.forward_token(tok, &mut gpu_state).unwrap();
        max_kl = max_kl.max(kl_divergence(&last_ref, &last_gpu));
        if top1_argmax(&last_ref) == top1_argmax(&last_gpu) {
            agree += 1;
        }
        total_steps += 1;
    }
    for _ in 0..4 {
        let next = top1_argmax(&last_ref) as u32;
        last_ref = ref_eng.forward_token(next, &mut ref_state).unwrap();
        let last_gpu = gpu_eng.forward_token(next, &mut gpu_state).unwrap();
        max_kl = max_kl.max(kl_divergence(&last_ref, &last_gpu));
        if top1_argmax(&last_ref) == top1_argmax(&last_gpu) {
            agree += 1;
        }
        total_steps += 1;
    }

    let agree_pct = (agree as f64 / total_steps as f64) * 100.0;
    eprintln!(
        "[{backend_name}] Qwen4 parity: max_KL={max_kl:.6}, top1={agree}/{total_steps} ({agree_pct:.1}%)"
    );
    assert!(
        max_kl < 0.05,
        "[{backend_name}] KL divergence too high: {max_kl}"
    );
    assert!(
        agree_pct >= 95.0,
        "[{backend_name}] top-1 agreement too low: {agree_pct:.1}%"
    );

    // 3. Multi-stage pipeline split (stage 0 = layer 0, stage 1 = layer 1) must match single-stage
    let staged_eng = GpuEngine::load_stages(
        Arc::clone(&ocp),
        vec![(client.clone(), 0..1), (client, 1..2)],
    )
    .unwrap();
    assert_eq!(staged_eng.stage_count(), 2);
    let mut single_state = Qwen4State::new(&model);
    let mut staged_state = Qwen4State::new(&model);
    let s1 = gpu_eng.forward_token(42, &mut single_state).unwrap();
    let s2 = staged_eng.forward_token(42, &mut staged_state).unwrap();
    let stage_diff = s1
        .iter()
        .zip(s2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[{backend_name}] 2-stage split max_diff={stage_diff:.7}");
    assert!(stage_diff < 1e-5, "multi-stage diff too high: {stage_diff}");
}

#[cfg(feature = "gpu")]
gpu::gpu_tests! {
    qwen4_v02_parity: crate::run_backend_parity_suite;
}
