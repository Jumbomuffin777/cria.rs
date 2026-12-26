//! Published checkpoints, checked by the headers of their shards alone. `tools/headers.py` wrote the
//! files in `headers`.

use cria_ocp::{PackOptions, SafetensorsSource, TensorSource, plan_bundle, validate_text_tensors};
use cria_recipes::{ModelRecipe, QuantFormat, QuantRecipe, arch};
use safetensors::Dtype;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;

/// All tensors of a checkpoint, and the recipe that its configuration gives.
struct Published {
    tensors: Vec<(String, Dtype, Vec<usize>)>,
    model: ModelRecipe,
}

/// Every name that a pattern like `layers.{0-3,7}.weight` stands for.
fn names(pattern: &str) -> Vec<String> {
    let Some((start, rest)) = pattern.split_once('{') else {
        return vec![pattern.to_string()];
    };
    let (numbers, rest) = rest.split_once('}').unwrap();
    let ends = names(rest);
    let mut found = Vec::new();
    for span in numbers.split(',') {
        let (first, last) = span.split_once('-').unwrap_or((span, span));
        for n in first.parse::<usize>().unwrap()..=last.parse().unwrap() {
            found.extend(ends.iter().map(|end| format!("{start}{n}{end}")));
        }
    }
    found
}

fn published(name: &str) -> Published {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/headers");
    let read = |kind: &str| std::fs::read_to_string(dir.join(format!("{name}.{kind}"))).unwrap();
    let text = read("txt");
    let mut lines = text.lines();
    let [_, _, _, count, digest] = lines
        .next()
        .unwrap()
        .split(' ')
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let mut tensors = Vec::new();
    let mut listed = Vec::new();
    for line in lines {
        let [pattern, dtype, shape] = line.split(' ').collect::<Vec<_>>().try_into().unwrap();
        let sizes = shape.split('x').filter(|s| *s != "scalar");
        let sizes: Vec<usize> = sizes.map(|n| n.parse().unwrap()).collect();
        let kind: Dtype = serde_json::from_value(dtype.into()).unwrap();
        for name in names(pattern) {
            listed.push(format!("{name} {dtype} {shape}"));
            tensors.push((name, kind, sizes.clone()));
        }
    }
    // The short form stands for exactly the published tensors.
    listed.sort();
    assert_eq!(tensors.len().to_string(), count);
    assert_eq!(
        hex::encode(Sha256::digest(listed.join("\n").as_bytes())),
        digest
    );
    let config = serde_json::from_str(&read("json")).unwrap();
    let model = arch::detect(&config).unwrap().recipe(&config).unwrap();
    model.validate().unwrap();
    Published { tensors, model }
}

fn kept(source: &SafetensorsSource, format: QuantFormat) -> usize {
    let tensors = source.tensors().iter();
    tensors
        .filter(|t| source.stored_format(&t.name) == Some(format))
        .count()
}

/// One tensor more, one less, or one of another shape is an error.
fn notices_changes(tensors: &[(String, Dtype, Vec<usize>)], model: &ModelRecipe, name: &str) {
    let refused = |tensors: Vec<_>| {
        let source = SafetensorsSource::from_headers(tensors, model);
        source
            .and_then(|s| validate_text_tensors(&s, model))
            .is_err()
    };
    let tensors = tensors.to_vec();
    assert!(!refused(tensors.clone()));
    let at = tensors.iter().position(|t| t.0 == name).unwrap();
    let mut changed = tensors.clone();
    changed[at].2[0] += 1;
    assert!(refused(changed));
    let mut changed = tensors.clone();
    changed.remove(at);
    assert!(refused(changed));
    let mut changed = tensors.clone();
    changed.push(("extra.weight".into(), Dtype::BF16, vec![1]));
    assert!(refused(changed));
    let mut changed = tensors;
    changed[at].0 = format!("other.{name}");
    assert!(refused(changed));
}

fn recipe(name: &str) -> QuantRecipe {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../recipes/quants");
    QuantRecipe::from_file(root.join(name)).unwrap()
}

/// Lay out a bundle, and check that every weight is in it with its published codes.
fn dry_run(source: &SafetensorsSource, model: &ModelRecipe) {
    let options = PackOptions::default();
    let (manifest, report) = plan_bundle(source, model, &QuantRecipe::native(), &options).unwrap();
    assert_eq!(manifest.tensors.len(), source.tensors().len());
    let published = source
        .tensors()
        .iter()
        .map(|t| (t.name.as_str(), t.byte_len));
    let published: HashMap<&str, u64> = published.collect();
    assert_eq!(published.values().sum::<u64>(), report.total_input_bytes);
    for t in &manifest.tensors {
        // Tables of integers have no such format, and are read as floats.
        let stored = source.stored_format(&t.name).unwrap_or(QuantFormat::Fp32);
        assert_eq!(t.format, stored, "{}", t.name);
        // Values that come with FP8 scales are rounded. And neighboring rows can share their scales.
        let (codes, scales) = (t.data_len, t.scale_len);
        let bytes = published[t.name.as_str()];
        let rounded = t.format == QuantFormat::Mxfp8E4m3
            && (bytes == 2 * codes + 4 * scales || bytes == codes + scales.div_ceil(32));
        assert!(rounded || bytes == codes + scales, "{}", t.name);
        let shard = &manifest.shards[t.shard as usize];
        assert!(t.scale_offset + t.scale_len <= shard.byte_len);
        assert!(t.data_offset + t.data_len <= t.scale_offset);
    }
}

#[test]
fn muse_glimmer_15_30b_int4() {
    let Published { tensors, model } = published("muse-glimmer-1.5-30b-int4");
    let count = tensors.len();
    let source = SafetensorsSource::from_headers(tensors.clone(), &model).unwrap();
    assert_eq!(validate_text_tensors(&source, &model).unwrap(), 627);
    // All 418 language matrices are fractional_q4 (gs=256), and the 209 norms BF16.
    assert_eq!(kept(&source, QuantFormat::FractionalQ4), 418);
    assert_eq!(kept(&source, QuantFormat::Bf16), 209);
    let skipped = source.skipped();
    assert_eq!(skipped["vision encoder"], count - 627 - 2 * 418);
    dry_run(&source, &model);

    let name = "model.language_model.layers.7.self_attn.gate_proj.weight_packed";
    notices_changes(&tensors, &model, name);
}

#[test]
fn muse_glimmer_15_30b_nvfp4() {
    let Published { tensors, model } = published("muse-glimmer-1.5-30b-nvfp4");
    let count = tensors.len();
    let source = SafetensorsSource::from_headers(tensors.clone(), &model).unwrap();
    assert_eq!(validate_text_tensors(&source, &model).unwrap(), 627);
    // All matrices are NVFP4, and the norms BF16.
    assert_eq!(kept(&source, QuantFormat::Nvfp4E2m1), 418);
    assert_eq!(kept(&source, QuantFormat::Bf16), 209);
    let skipped = source.skipped();
    assert_eq!(skipped["activation scales"], 3 * 52);
    assert_eq!(skipped["vision encoder"], count - 627 - 2 * 418 - 3 * 52);
    dry_run(&source, &model);

    let name = "model.language_model.layers.7.self_attn.gate_proj.weight";
    notices_changes(&tensors, &model, name);
}

#[test]
fn nemotron_cascade_3_30b_a3b() {
    let Published { tensors, model } = published("nemotron-cascade-3-30b-a3b");
    let source = SafetensorsSource::from_headers(tensors.clone(), &model).unwrap();
    // There is nothing but text, in BF16 except for the biases of the routers.
    assert_eq!(validate_text_tensors(&source, &model).unwrap(), 6243);
    assert_eq!(tensors.len(), 6243);
    assert_eq!(kept(&source, QuantFormat::Fp32), 23);
    assert_eq!(kept(&source, QuantFormat::Bf16), 6243 - 23);
    dry_run(&source, &model);
    let name = "backbone.layers.1.mixer.experts.5.up_proj.weight";
    notices_changes(&tensors, &model, name);

    // Four-bit experts bring it to a size for one GPU.
    let quant = recipe("nvfp4-moe-mxfp8-attn.toml");
    let options = PackOptions::default();
    let (manifest, report) = plan_bundle(&source, &model, &quant, &options).unwrap();
    assert_eq!(report.format_counts["nvfp4_e2m1"], 23 * 128 * 2);
    assert_eq!(report.format_counts["fp32"], 23);
    assert_eq!(manifest.expert_slices.len(), 23 * 128);
    assert!((18 << 30..19 << 30).contains(&report.total_output_bytes));
    let format = |name: &str| {
        let tensor = manifest.tensors.iter().find(|t| t.name == name);
        tensor.unwrap().format
    };
    assert_eq!(format("model.layers.0.linear_attn.D"), QuantFormat::Bf16);
    let name = "model.layers.0.linear_attn.in_proj.weight";
    assert_eq!(format(name), QuantFormat::Mxfp8E4m3);
}

#[test]
fn nemotron_dory2_4b_bf16() {
    let Published { tensors, model } = published("nemotron-dory2-4b-bf16");
    let source = SafetensorsSource::from_headers(tensors.clone(), &model).unwrap();
    assert_eq!(validate_text_tensors(&source, &model).unwrap(), 774);
    assert_eq!(tensors.len(), 774);
    assert_eq!(kept(&source, QuantFormat::Bf16), 774);
    dry_run(&source, &model);
    for name in [
        "model.layers.0.mixer.k_proj.weight",
        "model.layers.20.loop_conditioning.up_proj.weight",
    ] {
        notices_changes(&tensors, &model, name);
    }
}

#[test]
fn nemochonk_nano_95b_a7b() {
    let Published { tensors, model } = published("nemochonk-nano-95b-a7b");
    let source = SafetensorsSource::from_headers(tensors.clone(), &model).unwrap();
    assert_eq!(validate_text_tensors(&source, &model).unwrap(), 30_777);
    assert_eq!(source.skipped()["vision encoder"], 276);
    // Experts come packed. Other matrices have the scales with which the model learned to round them.
    assert_eq!(kept(&source, QuantFormat::Mxfp4E2m1), 29 * 512 * 2);
    assert_eq!(kept(&source, QuantFormat::Mxfp8E4m3), 112);
    assert_eq!(kept(&source, QuantFormat::Fp32), 29);
    assert_eq!(kept(&source, QuantFormat::Bf16), 940);
    dry_run(&source, &model);
    for name in [
        "layers.5.routed_expert_down_proj.weight",
        "layers.5.attention.indexer.weights_proj.weight",
    ] {
        notices_changes(&tensors, &model, name);
    }
}

#[test]
fn nemochonk_flash_422b_a24b() {
    let Published { tensors, model } = published("nemochonk-flash-422b-a24b");
    let source = SafetensorsSource::from_headers(tensors.clone(), &model).unwrap();
    assert_eq!(validate_text_tensors(&source, &model).unwrap(), 39_268);
    assert_eq!(source.skipped()["vision encoder"], 276);
    assert_eq!(kept(&source, QuantFormat::Mxfp4E2m1), 37 * 512 * 2);
    assert_eq!(kept(&source, QuantFormat::Fp32), 37);
    assert_eq!(kept(&source, QuantFormat::Bf16), 1_343);
    dry_run(&source, &model);
    let name = "mtp_layers.0.routed_expert_up_proj.weight";
    notices_changes(&tensors, &model, name);
}

#[test]
fn hy41_flash() {
    let Published { tensors, model } = published("hy4.1-flash");
    let source = SafetensorsSource::from_headers(tensors.clone(), &model).unwrap();
    // The experts of a layer come as two tensors, and every one has three matrices.
    let count = 1436 - 41 * 2 + 41 * 512 * 3;
    assert_eq!(validate_text_tensors(&source, &model).unwrap(), count);
    let skipped = source.skipped();
    assert_eq!(skipped["vision encoder"], 441);
    assert_eq!(skipped["separate drafter"], 91);
    // The weights of the streams, the routers' biases, the sinks, and what makes keys of groups
    let full = 3 * (2 * 42 + 1) + 41 + 42 + 4 * 12;
    assert_eq!(kept(&source, QuantFormat::Fp32), full);
    // Four tables map tokens to numbers.
    assert_eq!(kept(&source, QuantFormat::Bf16), count - full - 4);
    dry_run(&source, &model);
    for name in [
        "model.layers.2.self_attn.kv_b_proj.weight",
        "model.layers.1.engram_layer.key_projs.3.weight",
        "model.layers.41.self_attn.compressed_indexer.query_projection.weight",
    ] {
        notices_changes(&tensors, &model, name);
    }
}

#[test]
fn deepseek_v41_flash() {
    let Published { tensors, model } = published("deepseek-v4.1-flash");
    let source = SafetensorsSource::from_headers(tensors.clone(), &model).unwrap();
    // Two tables with the numbers of all tokens have to be made from the tokenizer.
    let count = 46_966;
    assert_eq!(validate_text_tensors(&source, &model).unwrap(), count + 2);
    let skipped = source.skipped();
    assert_eq!(skipped["vision encoder"], 266);
    assert_eq!(skipped["routing of images"], 40);
    assert_eq!(skipped["separate drafter"], 2401);
    let experts = 40 * 384 * 3;
    assert_eq!(kept(&source, QuantFormat::Mxfp4E2m1), experts);
    assert_eq!(kept(&source, QuantFormat::Mxfp8E4m3), 332);
    // The weights of the streams, the routers' biases and the sinks
    assert_eq!(kept(&source, QuantFormat::Fp32), 3 * 2 * 40 + 40 + 40);
    assert_eq!(
        kept(&source, QuantFormat::Bf16),
        count - experts - 332 - 320
    );
    dry_run(&source, &model);
    for name in [
        "layers.2.attn.wkv.weight",
        "layers.14.engram.wkv.weight",
        "layers.39.ffn.experts.383.w2.weight",
    ] {
        notices_changes(&tensors, &model, name);
    }
}

#[test]
fn glm_54() {
    let Published { tensors, model } = published("glm-5.4");
    let source = SafetensorsSource::from_headers(tensors.clone(), &model).unwrap();
    let count = 58_798;
    assert_eq!(validate_text_tensors(&source, &model).unwrap(), count);
    let skipped = source.skipped();
    assert_eq!(skipped["vision encoder"], 347);
    assert_eq!(skipped["draft layer"], 1569);
    // Attention, 21 indexes, three layers without experts, and 75 with 256 of them and a shared one
    let matrices = 78 * 5 + 21 * 2 + 3 * 3 + 75 * 257 * 3;
    assert_eq!(kept(&source, QuantFormat::Mxfp8E4m3), matrices);
    // The routers' biases
    assert_eq!(kept(&source, QuantFormat::Fp32), 75);
    assert_eq!(kept(&source, QuantFormat::Bf16), count - matrices - 75);
    dry_run(&source, &model);
    for name in [
        "model.language_model.layers.26.self_attn.indexer.k_norm.bias",
        "model.language_model.layers.77.mlp.experts.255.up_proj.weight",
        "loop_region_gate_1_1.weight",
    ] {
        notices_changes(&tensors, &model, name);
    }
}
