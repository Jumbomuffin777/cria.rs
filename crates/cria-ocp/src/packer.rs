//! Streaming `.cria` OCP Microscaling bundle packer.
//!
//! Reads source tensors in bounded batches via Rayon, packs into split Data/Scale planes
//! with 4096-byte page alignment (and contiguous 4 KiB-aligned Expert-Grouped slices for MoE),
//! isolates PLE/n-gram tables into a dedicated shard, and writes incremental SHA-256 headers.

use crate::{
    ExpertSliceEntry, Manifest, OCP_VERSION, OcpBundle, OcpError, OcpShardHeader, PAGE_ALIGN,
    PLANE_ALIGN, ShardEntry, SourceInfo, TensorEntry, TensorSource,
};
use cria_recipes::{
    Engine, ModelRecipe, PackLayout, QuantFormat, QuantRecipe, ResolvedQuantRule, SCHEMA_VERSION,
    TierHint,
};

use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct PackOptions {
    pub max_shard_bytes: u64,
    pub verify: bool,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            max_shard_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB
            verify: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PackReport {
    pub tensor_count: usize,
    pub shard_count: usize,
    pub expert_slice_count: usize,
    pub total_input_bytes: u64,
    pub total_output_bytes: u64,
    pub elapsed_secs: f64,
    pub throughput_mb_s: f64,
    pub format_counts: BTreeMap<String, usize>,
    pub tier_bytes: BTreeMap<String, u64>,
}

struct ShardWriter {
    index: u32,
    rel_path: String,
    tier_group: String,
    /// None while a layout is only planned.
    file: Option<File>,
    cursor: u64,
    tensor_count: u64,
    hasher: Sha256,
}

impl ShardWriter {
    fn create(
        shards_dir: Option<&Path>,
        index: u32,
        filename: String,
        tier_group: String,
    ) -> Result<Self, OcpError> {
        let mut file = shards_dir
            .map(|dir| File::create(dir.join(&filename)))
            .transpose()?;
        // Reserve 4096-byte header page (filled on finalize).
        if let Some(file) = &mut file {
            file.write_all(&[0u8; PAGE_ALIGN])?;
        }
        Ok(Self {
            index,
            rel_path: format!("shards/{filename}"),
            tier_group,
            file,
            cursor: PAGE_ALIGN as u64,
            tensor_count: 0,
            hasher: Sha256::new(),
        })
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), OcpError> {
        if let Some(file) = &mut self.file {
            file.write_all(bytes)?;
            self.hasher.update(bytes);
        }
        self.cursor += bytes.len() as u64;
        Ok(())
    }

    fn pad_to(&mut self, align: usize) -> Result<u64, OcpError> {
        let rem = (self.cursor as usize) % align;
        if rem != 0 {
            let pad_len = align - rem;
            let zeros = vec![0u8; pad_len];
            self.write_bytes(&zeros)?;
        }
        Ok(self.cursor)
    }

    fn finalize(self, shard_count: u32) -> Result<ShardEntry, OcpError> {
        let mut entry = ShardEntry {
            index: self.index,
            path: self.rel_path,
            byte_len: self.cursor,
            payload_sha256: String::new(),
            tier_group: self.tier_group,
        };
        let Some(mut file) = self.file else {
            return Ok(entry);
        };
        let digest: [u8; 32] = self.hasher.finalize().into();
        let header = OcpShardHeader {
            version: OCP_VERSION,
            flags: 0,
            shard_index: self.index,
            shard_count,
            alignment: PAGE_ALIGN as u64,
            tensor_count: self.tensor_count,
            payload_sha256: digest,
        };
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header.to_bytes())?;
        file.flush()?;
        entry.payload_sha256 = hex::encode(digest);
        Ok(entry)
    }
}

/// Extract `(layer, expert)` from canonical names like `model.layers.12.mlp.experts.5.gate_proj.weight`.
pub fn parse_layer_expert(name: &str) -> Option<(usize, usize)> {
    let mut parts = name.split('.');
    let mut layer = None;
    let mut expert = None;
    while let Some(part) = parts.next() {
        if part == "layers"
            && let Some(n) = parts.next()
        {
            layer = n.parse().ok();
        } else if part == "experts"
            && let Some(n) = parts.next()
        {
            expert = n.parse().ok();
        }
    }
    match (layer, expert) {
        (Some(l), Some(e)) => Some((l, e)),
        _ => None,
    }
}

type PackItem = (String, Vec<usize>, ResolvedQuantRule, u64);

/// Tensor groups encoded in parallel before they are written in order. Bounds peak memory.
const ENCODE_BATCH: usize = 32;

/// Pack any [`TensorSource`] into a canonical `.cria` bundle directory.
pub fn pack_bundle(
    source: &dyn TensorSource,
    model: &ModelRecipe,
    quant: &QuantRecipe,
    output_dir: impl AsRef<Path>,
    opts: PackOptions,
) -> Result<PackReport, OcpError> {
    let output_dir = output_dir.as_ref();
    let (manifest, mut report) = pack(source, model, quant, Some(output_dir), &opts)?;
    let started = Instant::now();
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(output_dir.join("cria.manifest.json"), manifest_json)?;

    if opts.verify {
        let bundle = OcpBundle::open(output_dir)?;
        bundle.verify_all_sha256()?;
    }
    report.elapsed_secs += started.elapsed().as_secs_f64();
    report.throughput_mb_s =
        (report.total_input_bytes as f64 / (1024.0 * 1024.0)) / report.elapsed_secs;
    Ok(report)
}

/// Check a checkpoint and lay out its bundle as [`pack_bundle`] would, without reading a weight or
/// writing a file. The manifest has every offset, but no checksums and no tensor-wide factors.
pub fn plan_bundle(
    source: &dyn TensorSource,
    model: &ModelRecipe,
    quant: &QuantRecipe,
    opts: &PackOptions,
) -> Result<(Manifest, PackReport), OcpError> {
    pack(source, model, quant, None, opts)
}

fn pack(
    source: &dyn TensorSource,
    model: &ModelRecipe,
    quant: &QuantRecipe,
    output_dir: Option<&Path>,
    opts: &PackOptions,
) -> Result<(Manifest, PackReport), OcpError> {
    let start = Instant::now();
    if model.engine() != Engine::Sequential {
        validate_text_tensors(source, model)?;
    }
    let shards_dir = output_dir.map(|dir| dir.join("shards"));
    if let Some(dir) = &shards_dir {
        fs::create_dir_all(dir)?;
    }

    let matcher = quant.compile()?;
    let src_tensors = source.tensors();

    let mut core_items: Vec<PackItem> = Vec::new();
    let mut expert_groups: BTreeMap<(usize, usize), Vec<PackItem>> = BTreeMap::new();
    let mut ple_items: Vec<PackItem> = Vec::new();
    let mut total_input_bytes = 0u64;

    for t in src_tensors {
        total_input_bytes += t.byte_len;
        // Auxiliary towers are preserved but never participate in text routing.
        let mut rule = matcher
            .resolve(&t.name)
            .for_source(source.stored_format(&t.name));
        if t.name.starts_with("mtp.") || t.name.starts_with("model.visual.") {
            rule.pack_layout = PackLayout::RowMajor;
            rule.tier_hint = TierHint::Nvme;
        }
        if matches!(rule.tier_hint, TierHint::RamOrNvme | TierHint::Nvme) {
            ple_items.push((t.name.clone(), t.shape.clone(), rule, t.byte_len));
        } else if rule.pack_layout == PackLayout::ExpertGrouped
            && let Some(le) = parse_layer_expert(&t.name)
        {
            expert_groups.entry(le).or_default().push((
                t.name.clone(),
                t.shape.clone(),
                rule,
                t.byte_len,
            ));
        } else {
            core_items.push((t.name.clone(), t.shape.clone(), rule, t.byte_len));
        }
    }

    let mut shard_writers: Vec<ShardWriter> = Vec::new();
    let mut tensor_entries: Vec<TensorEntry> = Vec::with_capacity(src_tensors.len());
    let mut expert_slices: Vec<ExpertSliceEntry> = Vec::with_capacity(expert_groups.len());
    let mut format_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut tier_bytes: BTreeMap<String, u64> = BTreeMap::new();

    // Tensor planes are streamed in row order. Keep small expert groups indivisible.
    let groups: Vec<_> = expert_groups
        .into_iter()
        .map(|(id, items)| (Some(id), items))
        .collect();
    let singles = |items: Vec<PackItem>| {
        items
            .into_iter()
            .map(|item| (None, vec![item]))
            .collect::<Vec<_>>()
    };
    for (tier, groups) in [
        ("core_vram", singles(core_items)),
        ("moe_experts", groups),
        ("ple_offload", singles(ple_items)),
    ] {
        let mut current: Option<ShardWriter> = None;
        let mut local = 0;
        let mut groups = groups.into_iter();
        let mut batch = std::collections::VecDeque::new();
        loop {
            if batch.is_empty() {
                let next: Vec<_> = groups.by_ref().take(ENCODE_BATCH).collect();
                let encoded = next
                    .par_iter()
                    .map(|(_, items)| {
                        let encode = |item| match output_dir {
                            Some(_) => encode_small(source, item),
                            None => Ok(None),
                        };
                        items.iter().map(encode).collect::<Result<Vec<_>, _>>()
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                batch.extend(next.into_iter().zip(encoded));
            }
            let Some(((expert, items), encoded)) = batch.pop_front() else {
                break;
            };
            let estimate = items
                .iter()
                .map(|(_, shape, rule, _)| {
                    let cols = shape.last().copied().unwrap_or(1).max(1);
                    let sizes = rule
                        .format
                        .packed_sizes(shape.iter().product::<usize>() / cols, cols);
                    (sizes.data_bytes + sizes.scale_bytes + 2 * PLANE_ALIGN) as u64
                })
                .sum::<u64>()
                + PAGE_ALIGN as u64;
            if let Some(w) = current.take() {
                if w.cursor + estimate > opts.max_shard_bytes {
                    shard_writers.push(w);
                } else {
                    current = Some(w);
                }
            }
            if current.is_none() {
                let idx = shard_writers.len();
                let filename = if tier == "ple_offload" {
                    format!("shard-ple-{local:05}.ocp")
                } else {
                    format!("shard-{idx:05}.ocp")
                };
                current = Some(ShardWriter::create(
                    shards_dir.as_deref(),
                    idx as u32,
                    filename,
                    tier.into(),
                )?);
                local += 1;
            }
            let writer = current.as_mut().unwrap();
            let start = writer.pad_to(PAGE_ALIGN)?;
            let id = expert.map(|(l, e)| format!("L{l}.E{e}"));
            for (item, planes) in items.into_iter().zip(encoded) {
                let rule = item.2;
                let entry = write_tensor(writer, source, item, planes, id.clone())?;
                *format_counts
                    .entry(rule.format.as_str().into())
                    .or_insert(0) += 1;
                *tier_bytes
                    .entry(format!("{:?}", rule.tier_hint))
                    .or_insert(0) += entry.data_len + entry.scale_len;
                tensor_entries.push(entry);
            }
            if let Some((layer, expert)) = expert {
                let end = writer.pad_to(PAGE_ALIGN)?;
                expert_slices.push(ExpertSliceEntry {
                    id: id.unwrap(),
                    layer,
                    expert,
                    shard: writer.index,
                    offset: start,
                    byte_len: end - start,
                });
            }
        }
        if let Some(w) = current {
            shard_writers.push(w);
        }
    }

    let shard_count = shard_writers.len() as u32;
    let mut shards = Vec::with_capacity(shard_count as usize);
    let mut total_output_bytes = 0u64;
    for w in shard_writers {
        let entry = w.finalize(shard_count)?;
        total_output_bytes += entry.byte_len;
        shards.push(entry);
    }

    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        integer_metadata: source.integer_metadata(),
        model_recipe: model.clone(),
        quant_recipe: quant.clone(),
        source: SourceInfo {
            format: source.format_name().to_string(),
            repo_or_path: source.source_path().to_string(),
        },
        shards,
        tensors: tensor_entries,
        expert_slices,
    };

    let elapsed_secs = start.elapsed().as_secs_f64().max(1e-6);
    let throughput_mb_s = (total_input_bytes as f64 / (1024.0 * 1024.0)) / elapsed_secs;

    let report = PackReport {
        tensor_count: manifest.tensors.len(),
        shard_count: manifest.shards.len(),
        expert_slice_count: manifest.expert_slices.len(),
        total_input_bytes,
        total_output_bytes,
        elapsed_secs,
        throughput_mb_s,
        format_counts,
        tier_bytes,
    };
    Ok((manifest, report))
}

/// Data and scale planes of one tensor, or of one row range of it.
struct Planes {
    data: Vec<u8>,
    scales: Vec<u8>,
    tensor_scale: Option<f32>,
    padded_cols: usize,
}

/// Row ranges of at most 4M elements. Wider rows are processed one at a time.
fn row_ranges(name: &str, shape: &[usize]) -> Result<(usize, Vec<(usize, usize)>), OcpError> {
    let invalid = || OcpError::InvalidShape(name.into());
    let cols = *shape.last().filter(|&&c| c > 0).ok_or_else(invalid)?;
    let count = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n > 0)
        .ok_or_else(invalid)?;
    let tile = ((4 * 1024 * 1024 / cols) / 256)
        .max(1)
        .min((count / cols).div_ceil(256))
        * 256;
    let step = if cols > 16384 { cols } else { tile * cols };
    let ranges = (0..count)
        .step_by(step)
        .map(|start| (start, (count - start).min(step)))
        .collect();
    Ok((cols, ranges))
}

fn encode(
    source: &dyn TensorSource,
    name: &str,
    cols: usize,
    (start, len): (usize, usize),
    format: QuantFormat,
    amax: Option<f32>,
) -> Result<Planes, OcpError> {
    if source.stored_format(name) == Some(format) {
        // The source already has this layout. Deriving new scales would round a second time.
        let (data, scales) = source.read_stored(name, start, len)?;
        return Ok(Planes {
            data,
            scales,
            tensor_scale: source.stored_factor(name)?,
            padded_cols: cols,
        });
    }
    let values = source.read_range(name, start, len)?;
    let qt = crate::codec::quantize_chunk(&values, &[len / cols, cols], format, amax)?;
    Ok(Planes {
        data: qt.data,
        scales: qt.scales,
        tensor_scale: qt.tensor_scale,
        padded_cols: qt.padded_shape[1],
    })
}

/// Encode a whole tensor when it fits one range. Larger tensors are streamed by [`write_tensor`].
fn encode_small(
    source: &dyn TensorSource,
    (name, shape, rule, _): &PackItem,
) -> Result<Option<Planes>, OcpError> {
    let (cols, ranges) = row_ranges(name, shape)?;
    match ranges[..] {
        [range] => encode(source, name, cols, range, rule.format, None).map(Some),
        _ => Ok(None),
    }
}

/// One pass for block-local formats, two for a shared tensor scale. Only the
/// compact scale plane and one 4M-element tile are live at a time.
fn write_tensor(
    writer: &mut ShardWriter,
    source: &dyn TensorSource,
    (name, shape, rule, _): PackItem,
    ready: Option<Planes>,
    expert_slice_id: Option<String>,
) -> Result<TensorEntry, OcpError> {
    let (cols, ranges) = row_ranges(&name, &shape)?;
    let planned = writer.file.is_none();
    let mut amax = None;
    if ready.is_none()
        && !planned
        && ranges.len() > 1
        && source.stored_format(&name) != Some(rule.format)
        && matches!(
            rule.format,
            QuantFormat::Nvfp4E2m1 | QuantFormat::Fp8E4m3 | QuantFormat::Fp8E5m2
        )
    {
        let mut maximum = 0.0f32;
        for &(offset, len) in &ranges {
            for v in source.read_range(&name, offset, len)? {
                maximum = maximum.max(v.abs());
            }
        }
        amax = Some(maximum);
    }
    let data_offset = writer.pad_to(PLANE_ALIGN)?;
    let mut ready = ready;
    let mut scales = Vec::new();
    let mut tensor_scale = None;
    let mut padded_shape = shape.clone();
    let sizes = rule
        .format
        .packed_sizes(shape.iter().product::<usize>() / cols, cols);
    if planned {
        *padded_shape.last_mut().unwrap() = sizes.padded_cols;
        writer.cursor += sizes.data_bytes as u64;
    }
    for range in ranges.into_iter().take_while(|_| !planned) {
        let planes = match ready.take() {
            Some(planes) => planes,
            None => encode(source, &name, cols, range, rule.format, amax)?,
        };
        tensor_scale = planes.tensor_scale;
        *padded_shape.last_mut().unwrap() = planes.padded_cols;
        writer.write_bytes(&planes.data)?;
        scales.extend_from_slice(&planes.scales);
    }
    let data_len = writer.cursor - data_offset;
    let scale_offset = writer.pad_to(PLANE_ALIGN)?;
    writer.write_bytes(&scales)?;
    if planned {
        writer.cursor += sizes.scale_bytes as u64;
    }
    let scale_len = writer.cursor - scale_offset;
    writer.tensor_count += 1;
    Ok(TensorEntry {
        name,
        shard: writer.index,
        data_offset,
        data_len,
        scale_shard: None,
        scale_offset,
        scale_len,
        offset_shard: None,
        offset_offset: 0,
        offset_len: 0,
        tensor_scale,
        logical_shape: shape,
        padded_shape,
        format: rule.format,
        block_size: rule.block_size,
        scale_dtype: rule.scale_dtype,
        layout: rule.pack_layout,
        tier_hint: rule.tier_hint,
        expert_slice_id,
    })
}

/// Validate canonical decoder names and shapes before creating any output files.
/// Vision and MTP tensors remain available as auxiliary weights.
pub fn validate_text_tensors(
    source: &dyn TensorSource,
    model: &ModelRecipe,
) -> Result<usize, OcpError> {
    // Recipes with a decoder section describe every tensor, also those of draft layers.
    let auxiliary = |name: &str| {
        let extra = name.starts_with("model.visual.") || name.starts_with("mtp.");
        extra && model.decoder.is_none()
    };
    let mut shapes: std::collections::HashMap<_, _> = source
        .tensors()
        .iter()
        .filter(|t| !auxiliary(&t.name))
        .map(|t| (t.name.as_str(), t.shape.as_slice()))
        .collect();
    let count = shapes.len();
    for spec in model.expected_tensor_specs() {
        let shape = shapes
            .remove(spec.name.as_str())
            .ok_or_else(|| OcpError::TensorNotFound(spec.name.clone()))?;
        if shape != spec.shape {
            return Err(OcpError::InvalidShape(format!(
                "{}: expected {:?}, found {shape:?}",
                spec.name, spec.shape
            )));
        }
    }
    if let Some(extra) = shapes.keys().next() {
        return Err(OcpError::InvalidShape(format!(
            "unexpected decoder tensor {extra}"
        )));
    }
    if let Some(q) = &model.qwen4 {
        let meta = source.integer_metadata();
        let heads = q.ple_heads_per_order * model.ple.ngram_orders.len();
        for (name, len) in [
            ("layer_multipliers", 3),
            ("ngram_heads_offsets", heads),
            ("ngram_heads_vocab_sizes", heads),
        ] {
            let key = format!(
                "model.layers.{}.ple.ple_embedding.{name}",
                model.ple.inject_layer
            );
            if meta.get(&key).is_none_or(|v| v.len() != len) {
                return Err(OcpError::InvalidShape(key));
            }
        }
    }
    Ok(count)
}
