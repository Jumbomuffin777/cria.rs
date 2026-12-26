//! v0.3 Verification Suite:
//! 1. Native CPU SIMD (AVX2+FMA / NEON / optional AVX-512) MXFP4/MXFP8 exact parity.
//! 2. 3-Tier Expert Hierarchy (VRAM ↔ RAM CPU-SIMD ↔ Async NVMe) under tight VRAM/RAM caps.
//! 3. 8-Slot Radix-Tree Prefix Cache (QSA Paged KV + O(1) DeltaNet snapshots + PLE history):
//!    - >= 90% warm-slot KV reuse, > 5× aggregate prefill compute reduction
//!    - Bit-exact logits (`max_abs_diff < 1e-5`) vs cold uncached single-slot execution
//!    - Zero page leaks on cancel / drain
//!    - KV quantization formats (`Fp16`, `Fp8E4m3`, `Int8`) exact warm==cold parity
//! 4. Real Hugging Face `tokenizer.json` (`tokenizers = "1.0"`) + Jinja2 chat template E2E.

#[cfg(feature = "gpu")]
#[path = "common/gpu.rs"]
mod gpu;

use cria_kernels::{
    cpu_moe_expert_ffn_mxfp4, detect_cpu_simd_isa, dot_mxfp4_row_scalar, dot_mxfp8_row_scalar,
    matvec_mxfp4_cpu, matvec_mxfp8_cpu,
};
#[cfg(feature = "gpu")]
use cria_ocp::{OcpBundle, PackOptions, open_source, pack_bundle};
use cria_ocp::{dequantize_tensor, quantize_tensor};
use cria_recipes::QuantFormat;
#[cfg(feature = "gpu")]
use cria_recipes::{ModelRecipe, QuantRecipe};
#[cfg(feature = "gpu")]
use cria_runtime::{
    ChatMessage, CriaTokenizer, GpuEngine, KvCacheFormat, Limits, Qwen4State, Request,
    SequentialExecutor, SlotConfig, SlotManager, TieredExpertConfig, kl_divergence, top1_argmax,
};
#[cfg(feature = "gpu")]
use half::bf16;
#[cfg(feature = "gpu")]
use safetensors::tensor::{Dtype, TensorView};
#[cfg(feature = "gpu")]
use std::path::{Path, PathBuf};
#[cfg(feature = "gpu")]
use std::sync::Arc;
#[cfg(feature = "gpu")]
use tempfile::TempDir;

#[cfg(feature = "gpu")]
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

#[cfg(feature = "gpu")]
fn synthetic_values(seed: usize, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = (i.wrapping_add(seed * 97)) as f32;
            ((t * 0.137).sin() * 0.35 + (t * 0.043).cos() * 0.2) * 0.5
        })
        .collect()
}

#[cfg(feature = "gpu")]
fn build_tiny_qwen4_bundle(tmp: &TempDir) -> (ModelRecipe, Arc<OcpBundle>) {
    build_with_quant(tmp, "mxfp4")
}

#[cfg(feature = "gpu")]
fn build_with_quant(tmp: &TempDir, quant_name: &str) -> (ModelRecipe, Arc<OcpBundle>) {
    let root = repo_root();
    let model =
        ModelRecipe::from_file(root.join("recipes/models/qwen4-tiny-fixture.toml")).unwrap();
    build_model(tmp, model, quant_name)
}

#[cfg(feature = "gpu")]
fn build_model(
    tmp: &TempDir,
    model: ModelRecipe,
    quant_name: &str,
) -> (ModelRecipe, Arc<OcpBundle>) {
    let quant = QuantRecipe::from_file(
        repo_root().join(format!("recipes/quants/{quant_name}-moe-mxfp8-attn.toml")),
    )
    .unwrap();
    let st_path = tmp.path().join("model.safetensors");
    let specs = model.expected_tensor_specs();
    let mut raw_bytes: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let mut vals = synthetic_values(idx + 1, spec.numel());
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
    if model.qwen4.is_some() {
        for (k, v) in [
            ("layer_multipliers", vec![7i64, 13, 29]),
            ("ngram_heads_offsets", vec![0, 256, 512, 768]),
            ("ngram_heads_vocab_sizes", vec![251; 4]),
        ] {
            raw_bytes.push((
                format!("model.layers.0.ple.ple_embedding.{k}"),
                vec![v.len()],
                bytemuck::cast_slice(&v).to_vec(),
            ));
        }
    }
    let views: Vec<(&str, TensorView<'_>)> = raw_bytes
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(
                    if name.ends_with(".weight")
                        || name.ends_with("A_log")
                        || name.ends_with("dt_bias")
                    {
                        Dtype::BF16
                    } else {
                        Dtype::I64
                    },
                    shape.clone(),
                    bytes,
                )
                .unwrap(),
            )
        })
        .collect();
    safetensors::tensor::serialize_to_file(views, None, &st_path).unwrap();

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
    (model, Arc::new(OcpBundle::open(&bundle_dir).unwrap()))
}

#[test]
fn cpu_simd_mxfp4_and_mxfp8_exact_parity() {
    let isa = detect_cpu_simd_isa();
    eprintln!("Detected CPU SIMD ISA: {}", isa.as_str());

    let (m, k) = (96usize, 256usize);
    let w: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.097).sin() * 0.85)
        .collect();
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.173).cos() * 0.7).collect();

    // MXFP4
    let qt4 = quantize_tensor(&w, &[m, k], QuantFormat::Mxfp4E2m1).unwrap();
    let mut out4 = vec![0.0f32; m];
    matvec_mxfp4_cpu(&qt4.data, &qt4.scales, &x, m, k, &mut out4);
    let mut max_err4 = 0.0f32;
    for (r, &v) in out4.iter().enumerate() {
        let ref_v = dot_mxfp4_row_scalar(
            &qt4.data[r * (k / 2)..(r + 1) * (k / 2)],
            &qt4.scales[r * (k / 32)..(r + 1) * (k / 32)],
            &x,
        );
        max_err4 = max_err4.max((v - ref_v).abs());
    }
    assert!(max_err4 < 1e-5, "MXFP4 SIMD err={max_err4}");

    // MXFP8
    let qt8 = quantize_tensor(&w, &[m, k], QuantFormat::Mxfp8E4m3).unwrap();
    let mut out8 = vec![0.0f32; m];
    matvec_mxfp8_cpu(&qt8.data, &qt8.scales, &x, m, k, &mut out8);
    let mut max_err8 = 0.0f32;
    for (r, &v) in out8.iter().enumerate() {
        let ref_v = dot_mxfp8_row_scalar(
            &qt8.data[r * k..(r + 1) * k],
            &qt8.scales[r * (k / 32)..(r + 1) * (k / 32)],
            &x,
        );
        max_err8 = max_err8.max((v - ref_v).abs());
    }
    assert!(max_err8 < 1e-5, "MXFP8 SIMD err={max_err8}");

    // Full CPU MoE expert FFN
    let (h, mi) = (128usize, 64usize);
    let gw = quantize_tensor(
        &(0..mi * h)
            .map(|i| ((i as f32) * 0.03).sin())
            .collect::<Vec<_>>(),
        &[mi, h],
        QuantFormat::Mxfp4E2m1,
    )
    .unwrap();
    let uw = quantize_tensor(
        &(0..mi * h)
            .map(|i| ((i as f32) * 0.05).cos())
            .collect::<Vec<_>>(),
        &[mi, h],
        QuantFormat::Mxfp4E2m1,
    )
    .unwrap();
    let dw = quantize_tensor(
        &(0..h * mi)
            .map(|i| ((i as f32) * 0.07).sin())
            .collect::<Vec<_>>(),
        &[h, mi],
        QuantFormat::Mxfp4E2m1,
    )
    .unwrap();
    let xh: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.11).cos()).collect();
    let mut acc = vec![0.0f32; h];
    cpu_moe_expert_ffn_mxfp4(
        &xh, &gw.data, &gw.scales, &uw.data, &uw.scales, &dw.data, &dw.scales, h, mi, 0.5, &mut acc,
    );
    let gd = dequantize_tensor(
        &gw.data,
        &gw.scales,
        None,
        &[mi, h],
        &gw.padded_shape,
        QuantFormat::Mxfp4E2m1,
    )
    .unwrap();
    let ud = dequantize_tensor(
        &uw.data,
        &uw.scales,
        None,
        &[mi, h],
        &uw.padded_shape,
        QuantFormat::Mxfp4E2m1,
    )
    .unwrap();
    let dd = dequantize_tensor(
        &dw.data,
        &dw.scales,
        None,
        &[h, mi],
        &dw.padded_shape,
        QuantFormat::Mxfp4E2m1,
    )
    .unwrap();
    let act: Vec<f32> = (0..mi)
        .map(|r| {
            let g: f32 = (0..h).map(|j| gd[r * h + j] * xh[j]).sum();
            let u: f32 = (0..h).map(|j| ud[r * h + j] * xh[j]).sum();
            (g / (1.0 + (-g).exp())) * u
        })
        .collect();
    let (max_moe_err, max_rel_err) = (0..h)
        .map(|r| {
            let expected: f32 = 0.5 * (0..mi).map(|j| dd[r * mi + j] * act[j]).sum::<f32>();
            let abs = (acc[r] - expected).abs();
            let rel = abs / expected.abs().max(1.0);
            (abs, rel)
        })
        .fold((0.0f32, 0.0f32), |(ma, mr), (a, r)| (ma.max(a), mr.max(r)));
    assert!(
        max_rel_err < 1e-4,
        "CPU MoE FFN abs_err={max_moe_err} rel_err={max_rel_err}"
    );
}

#[cfg(feature = "gpu")]
fn run_tiered_expert_test(backend_name: &str, client: cubecl::client::Client) {
    let tmp = TempDir::new().unwrap();
    for format in ["nvfp4", "mxfp4"] {
        let dir = TempDir::new_in(tmp.path()).unwrap();
        let (model, ocp) = build_with_quant(&dir, format);

        let full_eng = GpuEngine::load_single(Arc::clone(&ocp), client.clone()).unwrap();
        let tiered_cfg = TieredExpertConfig {
            max_vram_experts_per_layer: Some(2),
            max_ram_experts_per_layer: Some(2),
            ..TieredExpertConfig::default()
        };
        let tiered_eng =
            GpuEngine::load_single_with_config(ocp, client.clone(), tiered_cfg).unwrap();

        let mut full_state = Qwen4State::new(&model);
        let mut tiered_state = Qwen4State::new(&model);
        let seq: Vec<u32> = (0..32).map(|i| [1u32, 42, 7, 19][i % 4]).collect();

        let mut max_kl = 0.0f32;
        let mut max_diff = 0.0f32;
        for &tok in &seq {
            let lf = full_eng.forward_token(tok, &mut full_state).unwrap();
            let lt = tiered_eng.forward_token(tok, &mut tiered_state).unwrap();
            max_kl = max_kl.max(kl_divergence(&lf, &lt));
            let d = lf
                .iter()
                .zip(lt.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_diff = max_diff.max(d);
        }

        let tel = tiered_eng.expert_telemetry();
        for (vram, ram) in tiered_eng.layer_expert_counts() {
            assert!(vram <= 2, "VRAM cap exceeded: {vram}");
            assert!(ram <= 2, "RAM cap exceeded: {ram}");
        }
        eprintln!(
            "[{backend_name}] 3-tier experts: T1={} T2_cpu={} prefetch={} T3_miss={} promos={} evicts={} hit_rate={:.1}% max_KL={max_kl:.6} max_diff={max_diff:.6}",
            tel.tier1_hits,
            tel.tier2_cpu_hits,
            tel.prefetch_hits,
            tel.tier3_nvme_misses,
            tel.promotions,
            tel.evictions,
            tel.hot_hit_rate() * 100.0
        );
        assert!(
            tel.promotions > 0,
            "expected adaptive Tier-2 -> Tier-1 promotions"
        );
        assert!(tel.tier1_hits > 0, "expected Tier-1 VRAM hits");
        assert!(
            tel.tier2_cpu_hits + tel.tier3_nvme_misses > 0,
            "expected Tier-2/Tier-3 execution"
        );
        assert!(max_kl < 0.001, "3-tier KL too high: {max_kl}");
        assert!(max_diff < 1e-4, "3-tier max_diff too high: {max_diff}");
    }
}

/// A greedy request whose last logits are compared.
#[cfg(feature = "gpu")]
fn with_logits(prompt: &[u32], max_new_tokens: usize) -> Request {
    Request {
        prompt: prompt.to_vec(),
        max_new_tokens,
        logits: true,
        ..Request::default()
    }
}

/// Slots over the token-by-token path, which every model supports.
#[cfg(feature = "gpu")]
fn slot_manager(
    engine: &Arc<GpuEngine>,
    slots: usize,
    pages: usize,
    format: KvCacheFormat,
    snapshots: usize,
) -> SlotManager {
    let limits = Limits {
        slots,
        rows: 16,
        outputs: slots,
        context: engine.model.dimensions.max_position_embeddings,
        pages,
        drafts: 0,
        snapshots,
        vocab: 0,
        recurrent: false,
    };
    let executor = SequentialExecutor::new(Arc::clone(engine), format, limits);
    SlotManager::new(Box::new(executor), SlotConfig::default())
}

#[cfg(feature = "gpu")]
fn run_radix_8_slots_test(backend_name: &str, client: cubecl::client::Client) {
    let tmp = TempDir::new().unwrap();
    let (model, ocp) = build_tiny_qwen4_bundle(&tmp);
    let eng = Arc::new(GpuEngine::load_single(ocp, client).unwrap());

    // 256-token shared prefix (16 pages of page_size=16) + 8 distinct 16-token suffixes
    let shared_prefix: Vec<u32> = (0..256).map(|i| ((i * 7 + 3) % 120) as u32).collect();
    let mut prompts = Vec::with_capacity(8);
    for s in 0..8usize {
        let mut p = shared_prefix.clone();
        for j in 0..16u32 {
            p.push(((s as u32 * 13 + j * 5 + 1) % 120) + 1);
        }
        prompts.push(p);
    }

    // Ground-truth cold single-slot execution (uncached contiguous Qwen4State)
    let mut cold_logits = Vec::with_capacity(8);
    let mut cold_gen = Vec::with_capacity(8);
    for p in &prompts {
        let mut st = Qwen4State::new(&model);
        let mut last = Vec::new();
        for &tok in p {
            last = eng.forward_token(tok, &mut st).unwrap();
        }
        let mut generated = vec![top1_argmax(&last) as u32];
        while generated.len() < 4 {
            last = eng
                .forward_token(generated[generated.len() - 1], &mut st)
                .unwrap();
            generated.push(top1_argmax(&last) as u32);
        }
        cold_logits.push(last);
        cold_gen.push(generated);
    }

    // 8 concurrent slots sharing the Radix-Tree Prefix Cache
    let mut mgr = slot_manager(&eng, 8, 512, KvCacheFormat::F32Exact, 16);
    for p in &prompts {
        mgr.submit(with_logits(p, 4)).unwrap();
    }
    let outs = mgr.run_to_completion().unwrap();
    let metrics = mgr.metrics();

    eprintln!(
        "[{backend_name}] 8-slot radix KV: reused={} computed={} agg_reuse={:.1}% warm_reuse={:.1}% prefill_reduction={:.2}x pages_alloc={} shared={}",
        metrics.prefix_tokens_reused,
        metrics.prefix_tokens_computed,
        metrics.kv_reuse_ratio * 100.0,
        metrics.warm_kv_reuse_ratio * 100.0,
        metrics.prefill_compute_reduction,
        metrics.pages_allocated,
        metrics.pages_shared
    );

    assert!(
        metrics.warm_kv_reuse_ratio >= 0.90,
        "warm KV reuse ratio too low: {}",
        metrics.warm_kv_reuse_ratio
    );
    assert!(
        metrics.prefill_compute_reduction > 5.0,
        "prefill compute reduction too low: {}",
        metrics.prefill_compute_reduction
    );
    assert!(
        metrics.peak_pages_shared > 0,
        "expected shared physical KV pages"
    );

    let mut worst_diff = 0.0f32;
    for (i, out) in outs.iter().enumerate() {
        assert_eq!(out.generated_tokens, cold_gen[i], "slot {i} token mismatch");
        let d = out
            .last_logits
            .iter()
            .zip(cold_logits[i].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        worst_diff = worst_diff.max(d);
    }
    eprintln!("[{backend_name}] 8-slot bit-exactness worst_diff={worst_diff:.8}");
    assert!(
        worst_diff < 1e-5,
        "8-slot radix logits diverged from cold prefill: {worst_diff}"
    );

    // Zero page leaks check
    mgr.drain_and_clear();
    assert_eq!(
        mgr.metrics().pages_allocated,
        0,
        "leaked KV pages after drain_and_clear"
    );

    // Also verify quantized KV formats (`Fp16`, `Fp8E4m3`, `Int8`) work cleanly and match warm==cold
    for fmt in [
        KvCacheFormat::Fp16,
        KvCacheFormat::Fp8E4m3,
        KvCacheFormat::Int8,
    ] {
        let mut qmgr = slot_manager(&eng, 2, 64, fmt, 4);
        for _ in 0..2 {
            qmgr.submit_prompt(prompts[0][..48].to_vec(), 2, Vec::new())
                .unwrap();
        }
        let qouts = qmgr.run_to_completion().unwrap();
        assert_eq!(qouts[0].generated_tokens, qouts[1].generated_tokens);
        qmgr.drain_and_clear();
        assert_eq!(qmgr.metrics().pages_allocated, 0);
    }
}

#[cfg(feature = "gpu")]
fn run_hf_tokenizer_e2e_test(backend_name: &str, client: cubecl::client::Client) {
    let tmp = TempDir::new().unwrap();
    let (model, ocp) = build_tiny_qwen4_bundle(&tmp);
    let eng = GpuEngine::load_single(ocp, client).unwrap();

    // Minimal real Hugging Face v1.0 WordLevel tokenizer.json + tokenizer_config.json
    let tok_json = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 4, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": {"type": "WordPiece", "prefix": "\u0023\u0023", "cleanup": true},
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<|endoftext|>": 0,
      "<|im_start|>": 1,
      "<|im_end|>": 2,
      "<think>": 3,
      "</think>": 4,
      "system": 5,
      "user": 6,
      "assistant": 7,
      "Hello": 8,
      "world": 9,
      "from": 10,
      "cria": 11,
      "Rust": 12
    },
    "unk_token": "<|endoftext|>"
  }
}"#;
    let cfg_json = r#"{
  "eos_token": "<|im_end|>",
  "bos_token": "<|endoftext|>",
  "chat_template": "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
}"#;

    let tok_dir = tmp.path().join("tok");
    std::fs::create_dir_all(&tok_dir).unwrap();
    std::fs::write(tok_dir.join("tokenizer.json"), tok_json).unwrap();
    std::fs::write(tok_dir.join("tokenizer_config.json"), cfg_json).unwrap();

    let tok = CriaTokenizer::from_dir(&tok_dir).unwrap();
    let rendered = tok.apply_chat_template(
        &[
            ChatMessage {
                role: "system".into(),
                content: "Rust".into(),
                ..Default::default()
            },
            ChatMessage {
                role: "user".into(),
                content: "Hello world from cria".into(),
                ..Default::default()
            },
        ],
        &[],
        true,
        cria_runtime::ReasoningEffort::Off,
    );
    let rendered = rendered.unwrap();
    assert!(rendered.contains("<|im_start|>system\nRust<|im_end|>"));
    assert!(rendered.contains("<|im_start|>assistant\n"));

    let ids = tok.encode(&rendered).unwrap();
    assert!(!ids.is_empty());
    let roundtrip = tok.decode(&ids, true).unwrap();
    assert!(roundtrip.contains("Hello"), "roundtrip={roundtrip}");

    let mut state = Qwen4State::new(&model);
    let mut logits = Vec::new();
    for &id in &ids {
        logits = eng.forward_token(id, &mut state).unwrap();
    }
    let next = (top1_argmax(&logits) as u32) % 13;
    let decoded = tok.decode(&[next], false).unwrap();
    eprintln!(
        "[{backend_name}] tokenizer E2E: prompt_ids={} next_id={next} decoded={decoded:?}",
        ids.len()
    );
    assert!(!decoded.is_empty());
    assert!(tok.eos_token_ids().contains(&2));
}

#[cfg(feature = "gpu")]
fn stabilization(_: &str, client: cubecl::client::Client) {
    use cria_recipes::{AttentionKind, LayerKind, Qwen4Config, ResidualKind};
    let fixture = || {
        ModelRecipe::from_file(repo_root().join("recipes/models/qwen4-tiny-fixture.toml")).unwrap()
    };
    for kind in [
        LayerKind::GqaDense,
        LayerKind::GqaMoe,
        LayerKind::DeltaNetMoe,
    ] {
        let mut m = fixture();
        if kind == LayerKind::DeltaNetMoe {
            m.qwen4 = Some(Qwen4Config {
                indexer_dim: 16,
                indexer_heads: 4,
                ple_heads_per_order: 2,
                ple_shards: 8,
                source_prefix: "model.language_model.".into(),
                ple_kernel: 4,
                eos: 255,
            });
            m.attention.as_mut().unwrap().partial_rotary_factor = 0.25;
            m.attention.as_mut().unwrap().top_k_blocks = Some(2);
            m.ple.inject_layer = 0;
            m.linear_attention.as_mut().unwrap().gate_activation = "sigmoid".into();
        } else {
            m.layer_pattern.repeat = vec![kind];
            m.residual.kind = ResidualKind::Standard;
            m.ple.enabled = false;
            m.ple.ngram_orders.clear();
            let a = m.attention.as_mut().unwrap();
            a.kind = AttentionKind::Gqa;
            a.indexer_block_size = None;
            a.top_k_blocks = None;
            m.moe.as_mut().unwrap().num_shared_experts = 0;
            if kind == LayerKind::GqaDense {
                m.moe = None;
                m.dimensions.intermediate_size = Some(256);
            }
        }
        let tmp = TempDir::new().unwrap();
        let (model, bundle) = build_model(&tmp, m, "nvfp4");
        let hw = cria_recipes::HardwareRecipe::from_file(
            repo_root().join("recipes/hardware/nvidia-sm89-ada.toml"),
        )
        .unwrap();
        let topo =
            cria_planner::MemoryTopology::from_simulated_vram(&[8 << 30, 8 << 30], 16 << 30, 16.);
        let req = cria_planner::PlanRequest {
            context_len: 64,
            slots: 1,
            ..Default::default()
        };
        let mut plan = cria_planner::build_plan(
            &model,
            &bundle.manifest.quant_recipe,
            &hw,
            &topo,
            &req,
            Some(&bundle.manifest),
        )
        .unwrap();
        if kind == LayerKind::GqaMoe {
            plan.gpus[1].hot_experts_resident = 0;
        }
        let mut devices = Vec::new();
        let eng = GpuEngine::from_plan(
            bundle.clone(),
            &plan,
            |ordinal| {
                devices.push(ordinal);
                Ok(client.clone())
            },
            Default::default(),
        )
        .unwrap();
        assert_eq!(devices, [0, 1]);
        assert_eq!(eng.stage_count(), 2);
        if kind == LayerKind::GqaMoe {
            let counts = eng.layer_expert_counts();
            assert_eq!(counts[0].0, model.moe.as_ref().unwrap().num_routed_experts);
            assert_eq!(counts.last().unwrap().0, 0);
        }
        assert_eq!(eng.uses_resident_decode(), kind != LayerKind::DeltaNetMoe);
        let mut cold = Qwen4State::new(&model);
        let prompt: Vec<_> = (0..21u32).collect();
        let mut expected = vec![];
        for &id in &prompt {
            expected = eng.forward_token(id, &mut cold).unwrap();
        }
        assert!(expected.iter().all(|x| x.is_finite()));
        let eng = Arc::new(eng);
        let mut mgr = slot_manager(&eng, 1, 3, KvCacheFormat::F32Exact, 1);
        mgr.submit(with_logits(&prompt, 0)).unwrap();
        let out = mgr.run_to_completion().unwrap().remove(0);
        assert!(out.last_logits.iter().all(|x| x.is_finite()));
        let max = expected
            .iter()
            .zip(&out.last_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("{kind:?} resident vs paged max diff {max}");
        assert!(max < 1e-4);
        let metrics = mgr.metrics();
        assert_eq!(metrics.pages_allocated, metrics.pages_cached);
        mgr.submit(with_logits(&prompt, 0)).unwrap();
        let warm = mgr.run_to_completion().unwrap().remove(0);
        assert!(warm.prefix_tokens_reused > 0);
        assert_eq!(warm.last_logits, out.last_logits);
        for n in 1..=3 {
            mgr.submit_prompt(vec![n; 21], 0, vec![]).unwrap();
            assert_eq!(mgr.run_to_completion().unwrap().len(), 1);
            assert!(mgr.metrics().snapshots <= 1);
        }
        mgr.drain_and_clear();
        assert_eq!(mgr.metrics().pages_allocated, 0);
        drop(mgr);
        if kind == LayerKind::GqaMoe {
            drop(eng);
            let mut bundle = Arc::try_unwrap(bundle).ok().unwrap();
            let w = bundle
                .manifest
                .tensors
                .iter_mut()
                .find(|t| t.name.contains(".experts."))
                .unwrap();
            w.format = QuantFormat::Bf16;
            assert!(cria_runtime::validate_experts(&bundle).is_err());
        }
    }
}

#[cfg(feature = "gpu")]
gpu::gpu_tests! {
    tiered_expert_hierarchy_constrained_budget: crate::run_tiered_expert_test;
    radix_prefix_8_slots_bit_exact_and_reuse: crate::run_radix_8_slots_test;
    hf_tokenizer_and_chat_template_e2e: crate::run_hf_tokenizer_e2e_test;
    stabilization: crate::stabilization;
}
