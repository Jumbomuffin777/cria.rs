//! Range-based Hugging Face Safetensors reader (single-file or sharded).
//!
//! Checkpoints store quantized weights in many ways. The family says which tensors are scales, and
//! types and shapes tell how they apply. Codes that a bundle can hold are passed on unchanged.

use super::numbers::token_numbers;
use crate::{
    OcpError, ShardEntry, SourceDtype, SourceTensorInfo, TensorEntry, TensorSource, e2m1_to_f32,
    e4m3_to_f32, e5m2_to_f32, f32_to_e4m3_rne, ue8m0_to_f32,
};
use cria_recipes::arch::{self, ScalePart, Source};
use cria_recipes::{ModelRecipe, QuantFormat, QuantRecipe};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Values that share a scale in MXFP8.
const MXFP8_BLOCK: usize = 32;

/// Rows that share their scales in checkpoints with square tiles of [`MXFP8_BLOCK`] values.
const TILE_ROWS: usize = 32;

/// Bytes of a tensor inside a shard.
#[derive(Debug, Clone)]
pub(crate) struct Region {
    pub(crate) shard: usize,
    pub(crate) offset: u64,
    pub(crate) len: usize,
    dtype: Dtype,
    shape: Vec<usize>,
}

impl Region {
    fn width(&self) -> usize {
        self.dtype.bitsize() / 8
    }

    fn read(&self, paths: &[PathBuf], start: usize, len: usize) -> Result<Vec<u8>, OcpError> {
        let width = self.width();
        if width == 0 || start.checked_add(len).is_none_or(|n| n > self.len / width) {
            return Err(OcpError::InvalidShape("source range".into()));
        }
        let path = paths.get(self.shard).ok_or_else(|| {
            OcpError::Safetensors("only the headers of this checkpoint are known".into())
        })?;
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(self.offset + (start * width) as u64))?;
        let mut bytes = vec![0; len * width];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn read_values(&self, paths: &[PathBuf]) -> Result<Vec<f32>, OcpError> {
        decode(self.dtype, &self.read(paths, 0, self.len / self.width())?)
    }

    fn is_float(&self) -> bool {
        matches!(self.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16)
    }

    fn is_one_float(&self) -> bool {
        self.is_float() && self.shape.iter().product::<usize>() == 1
    }
}

/// How the values of a tensor are stored.
#[derive(Debug, Clone)]
enum Codes {
    /// One number per value.
    Plain,
    /// FP8 codes with one factor per tile of 128 × 128 values, or a single factor.
    Tiles(Region),
    /// Full values of a model that was trained to run with MXFP8, and the scale of every block. The
    /// model has the values that rounding leaves.
    Rounded(Region),
    /// MXFP8 codes. Neighboring rows can share their scales, so there is one line of them for this many
    /// rows.
    Shared { scales: Region, rows: usize },
    /// The planes of a block format, as a bundle holds them. NVFP4 has a factor for the whole tensor.
    Blocks {
        format: QuantFormat,
        scales: Region,
        factor: Option<Region>,
    },
    /// Unsigned 4-bit affine codes (`fractional_q4`, gs=256) with separate FP16 scales and offsets.
    Affine { scales: Region, offsets: Region },
}

#[derive(Debug)]
struct Entry {
    region: Region,
    codes: Codes,
    /// Factors of [`Codes::Tiles`], or the one of [`Codes::Blocks`], once they are read.
    factors: OnceLock<Vec<f32>>,
}

/// Scales that belong to a weight.
#[derive(Default)]
struct Scales {
    block: Option<Region>,
    offset: Option<Region>,
    tensor: Option<Region>,
}

pub struct SafetensorsSource {
    source_path: String,
    paths: Vec<PathBuf>,
    tensors: Vec<SourceTensorInfo>,
    index: HashMap<String, Entry>,
    /// Tables that no file has, see [`TokenTable`](arch::TokenTable).
    made: HashMap<String, Vec<f32>>,
    integers: BTreeMap<String, Vec<i64>>,
    skipped: BTreeMap<&'static str, usize>,
}

fn decode(dtype: Dtype, raw: &[u8]) -> Result<Vec<f32>, OcpError> {
    Ok(match dtype {
        Dtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        Dtype::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect(),
        Dtype::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect(),
        // Tables of small integers, which a float holds exactly
        Dtype::I32 => {
            let words = raw.as_chunks::<4>().0.iter();
            let exact = |&b: &[u8; 4]| {
                let value = i32::from_le_bytes(b);
                (value.unsigned_abs() <= 1 << 24).then_some(value as f32)
            };
            let values: Option<Vec<f32>> = words.map(exact).collect();
            values.ok_or_else(|| OcpError::Safetensors("integers beyond 2^24".into()))?
        }
        Dtype::F8_E4M3 => raw.iter().map(|&b| e4m3_to_f32(b)).collect(),
        Dtype::F8_E5M2 => raw.iter().map(|&b| e5m2_to_f32(b)).collect(),
        _ => {
            return Err(OcpError::Safetensors(format!(
                "unsupported dtype {dtype:?}"
            )));
        }
    })
}

/// MXFP8 codes of whole blocks of `values`, and their scales as exponents.
fn round(name: &str, values: &[f32], scales: &[f32]) -> Result<(Vec<u8>, Vec<u8>), OcpError> {
    let mut codes = Vec::with_capacity(values.len());
    let mut exponents = Vec::with_capacity(scales.len());
    for (block, &scale) in values.as_chunks::<MXFP8_BLOCK>().0.iter().zip(scales) {
        // Positive, normal, and with an empty mantissa
        let bits = scale.to_bits();
        if bits & 0x807F_FFFF != 0 || !(1..=254).contains(&(bits >> 23)) {
            return Err(OcpError::Safetensors(format!(
                "{name} has a scale that is not a power of two"
            )));
        }
        exponents.push((bits >> 23) as u8);
        let code = |v: &f32| f32_to_e4m3_rne((v / scale).clamp(-448.0, 448.0));
        codes.extend(block.iter().map(code));
    }
    Ok((codes, exponents))
}

impl Codes {
    /// Recognize the storage of a weight by the types and shapes of its scales. Also returns the
    /// shape in values.
    fn of(name: &str, r: &Region, s: Scales) -> Result<(Self, Vec<usize>), OcpError> {
        let unknown = || OcpError::InvalidShape(format!("unknown scales of {name}"));
        let shape = r.shape.clone();
        match r.dtype {
            Dtype::F32 | Dtype::F16 | Dtype::BF16 => match s {
                Scales {
                    block: None,
                    offset: None,
                    tensor: None,
                } => Ok((Self::Plain, shape)),
                Scales {
                    block: Some(scales),
                    offset: None,
                    tensor: None,
                } if scales.dtype == Dtype::F32
                    && shape.len() == 2
                    && shape[1].is_multiple_of(MXFP8_BLOCK)
                    && scales.shape == [shape[0], shape[1] / MXFP8_BLOCK] =>
                {
                    Ok((Self::Rounded(scales), shape))
                }
                _ => Err(unknown()),
            },
            Dtype::I32 if s.block.is_none() && s.offset.is_none() && s.tensor.is_none() => {
                Ok((Self::Plain, shape))
            }
            Dtype::F8_E4M3
                if s.tensor.is_none()
                    && s.offset.is_none()
                    && s.block
                        .as_ref()
                        .is_some_and(|b| matches!(b.dtype, Dtype::F8_E8M0 | Dtype::U8)) =>
            {
                let (&[rows, columns], Some(scales)) = (&shape[..], s.block) else {
                    return Err(unknown());
                };
                let lines = [(1, rows), (TILE_ROWS, rows.div_ceil(TILE_ROWS))];
                let fits = |lines: usize| scales.shape == [lines, columns / MXFP8_BLOCK];
                let line = lines.into_iter().find(|(_, lines)| fits(*lines));
                let (Some((rows, _)), true) = (line, columns.is_multiple_of(MXFP8_BLOCK)) else {
                    return Err(unknown());
                };
                Ok((Self::Shared { scales, rows }, shape))
            }
            Dtype::F8_E4M3 | Dtype::F8_E5M2 => {
                let factors = match s {
                    Scales {
                        block: Some(tiles),
                        offset: None,
                        tensor: None,
                    } if tiles.is_float()
                        && shape.len() == 2
                        && tiles.shape == [shape[0].div_ceil(128), shape[1].div_ceil(128)] =>
                    {
                        tiles
                    }
                    Scales {
                        block: None,
                        offset: None,
                        tensor: Some(factor),
                    } if factor.is_one_float() => factor,
                    Scales {
                        block: None,
                        offset: None,
                        tensor: None,
                    } => return Err(OcpError::TensorNotFound(format!("scales of {name}"))),
                    _ => return Err(unknown()),
                };
                Ok((Self::Tiles(factors), shape))
            }
            Dtype::U8 | Dtype::I8 => {
                let (&[rows, bytes], Some(scales)) = (&shape[..], s.block) else {
                    return Err(unknown());
                };
                let columns = 2 * bytes;
                let blocks = |size: usize| {
                    columns.is_multiple_of(size) && scales.shape == [rows, columns / size]
                };
                if let Some(offsets) = s.offset {
                    if s.tensor.is_none()
                        && r.dtype == Dtype::U8
                        && scales.dtype == Dtype::F16
                        && offsets.dtype == Dtype::F16
                        && blocks(256)
                        && offsets.shape == [rows, columns / 256]
                    {
                        return Ok((Self::Affine { scales, offsets }, vec![rows, columns]));
                    }
                    return Err(unknown());
                }
                let format = match (scales.dtype, &s.tensor) {
                    (Dtype::F8_E4M3, Some(factor)) if blocks(16) && factor.is_one_float() => {
                        QuantFormat::Nvfp4E2m1
                    }
                    (Dtype::F8_E8M0 | Dtype::U8, None) if blocks(32) => QuantFormat::Mxfp4E2m1,
                    _ => return Err(unknown()),
                };
                let codes = Self::Blocks {
                    format,
                    scales,
                    factor: s.tensor,
                };
                Ok((codes, vec![rows, columns]))
            }
            other => Err(OcpError::Safetensors(format!(
                "unsupported dtype {other:?} for {name}"
            ))),
        }
    }
}

impl SafetensorsSource {
    /// Open a checkpoint with standard tensor names.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, OcpError> {
        Self::open_with(path.as_ref(), &|name| Some(arch::standard_source(name)))
    }

    /// Open a checkpoint of `model`'s family.
    pub fn open_of(path: impl AsRef<Path>, model: &ModelRecipe) -> Result<Self, OcpError> {
        let path = path.as_ref();
        let source = Self::open_with(path, &|name| arch::of(model).source(model, name))?;
        let dir = if path.is_file() {
            path.parent()
        } else {
            Some(path)
        };
        source.with_tables(model, dir)
    }

    /// Add the tables that follow from the tokenizer in `dir`. Without a folder, they are empty.
    fn with_tables(mut self, model: &ModelRecipe, dir: Option<&Path>) -> Result<Self, OcpError> {
        for table in arch::of(model).token_tables(model) {
            let values = match dir {
                Some(dir) => token_numbers(dir, &table)?,
                None => vec![0.0; table.tokens],
            };
            self.tensors.push(SourceTensorInfo {
                name: table.name.clone(),
                shape: vec![table.tokens],
                dtype: SourceDtype::F32,
                byte_len: 4 * table.tokens as u64,
            });
            self.made.insert(table.name, values);
        }
        self.tensors.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(self)
    }

    /// Describe a checkpoint by the type and shape of its tensors. It can be checked and planned like
    /// any other, but it has no values.
    pub fn from_headers(
        tensors: impl IntoIterator<Item = (String, Dtype, Vec<usize>)>,
        model: &ModelRecipe,
    ) -> Result<Self, OcpError> {
        let region = |(name, dtype, shape): (String, Dtype, Vec<usize>)| {
            let len = shape.iter().product::<usize>() * dtype.bitsize() / 8;
            let region = Region {
                shard: 0,
                offset: 0,
                len,
                dtype,
                shape,
            };
            (name, region)
        };
        let raw = tensors.into_iter().map(region).collect();
        let names = |name: &str| arch::of(model).source(model, name);
        Self::catalog("headers".into(), Vec::new(), raw, &names)?.with_tables(model, None)
    }

    fn open_with(path: &Path, names: &dyn Fn(&str) -> Option<Source>) -> Result<Self, OcpError> {
        let paths = discover_shards(path)?;
        let mut raw = HashMap::new();
        for (shard, filename) in paths.iter().enumerate() {
            let file = File::open(filename)?;
            // SAFETY: checkpoint files must remain immutable while cataloguing offsets.
            // Drop each mapping immediately so streaming never pins old payload pages.
            let map = unsafe { Mmap::map(&file)? };
            let st =
                SafeTensors::deserialize(&map).map_err(|e| OcpError::Safetensors(e.to_string()))?;
            for (name, v) in st.tensors() {
                let relative = (v.data().as_ptr() as usize) - (map.as_ptr() as usize);
                let r = Region {
                    shard,
                    offset: relative as u64,
                    len: v.data().len(),
                    dtype: v.dtype(),
                    shape: v.shape().to_vec(),
                };
                if raw.insert(name.clone(), r).is_some() {
                    return Err(OcpError::Safetensors(format!("duplicate {name}")));
                }
            }
        }
        if path.is_dir()
            && let Some(index) = index_file(path)
        {
            let idx: serde_json::Value = serde_json::from_reader(File::open(index)?)?;
            let map = idx["weight_map"]
                .as_object()
                .ok_or_else(|| OcpError::Safetensors("invalid weight_map".into()))?;
            if map.len() != raw.len()
                || map.iter().any(|(key, file)| {
                    raw.get(key).is_none_or(|r| {
                        file.as_str().is_none_or(|s| path.join(s) != paths[r.shard])
                    })
                })
            {
                return Err(OcpError::Safetensors(
                    "index disagrees with shard contents".into(),
                ));
            }
        }
        Self::catalog(path.display().to_string(), paths, raw, names)
    }

    /// Sort all tensors into weights, scales and tables, and leave out what text does not need.
    fn catalog(
        source_path: String,
        paths: Vec<PathBuf>,
        raw: HashMap<String, Region>,
        names: &dyn Fn(&str) -> Option<Source>,
    ) -> Result<Self, OcpError> {
        let mut source = Self {
            source_path,
            paths,
            tensors: vec![],
            index: HashMap::new(),
            made: HashMap::new(),
            integers: BTreeMap::new(),
            skipped: BTreeMap::new(),
        };
        let mut weights = Vec::new();
        let mut scales: HashMap<String, Scales> = HashMap::new();
        let mut groups = Vec::new();
        for (name, r) in raw {
            let kind = names(&name).ok_or_else(|| {
                OcpError::Safetensors(format!("the model has no use for the tensor {name}"))
            })?;
            match kind {
                Source::Weight(name) => weights.push((name, r)),
                Source::Experts { prefix, parts } => {
                    let [n, rows, cols] = r.shape[..] else {
                        return Err(OcpError::InvalidShape(name));
                    };
                    if !rows.is_multiple_of(parts.len()) || !r.is_float() {
                        return Err(OcpError::InvalidShape(name));
                    }
                    let rows = rows / parts.len();
                    let len = rows * cols * r.width();
                    for e in 0..n {
                        for (p, part) in parts.iter().enumerate() {
                            let region = Region {
                                offset: r.offset + ((e * parts.len() + p) * len) as u64,
                                shape: vec![rows, cols],
                                len,
                                ..r.clone()
                            };
                            weights.push((format!("{prefix}.{e}.{part}_proj.weight"), region));
                        }
                    }
                }
                Source::Scale(prefix, ScalePart::Group) => groups.push((prefix, r)),
                Source::Scale(_, ScalePart::Input) => {
                    *source.skipped.entry("activation scales").or_default() += 1;
                }
                Source::Scale(weight, part) => {
                    let own = scales.entry(weight).or_default();
                    let slot = match part {
                        ScalePart::Block => &mut own.block,
                        ScalePart::Offset => &mut own.offset,
                        _ => &mut own.tensor,
                    };
                    if slot.replace(r).is_some() {
                        return Err(OcpError::Safetensors(format!("duplicate scale {name}")));
                    }
                }
                Source::Integers(name) => {
                    if r.dtype != Dtype::I64 || r.len > 4096 {
                        return Err(OcpError::InvalidShape(name));
                    }
                    // Headers alone tell the length of a table, but not its entries.
                    let values = if source.paths.is_empty() {
                        vec![0; r.len / 8]
                    } else {
                        let data = r.read(&source.paths, 0, r.len / 8)?;
                        let words = data.as_chunks::<8>().0.iter();
                        words.map(|&b| i64::from_le_bytes(b)).collect()
                    };
                    source.integers.insert(name, values);
                }
                Source::Skip(why) => *source.skipped.entry(why).or_default() += 1,
            }
        }
        for (name, r) in weights {
            let mut own = scales.remove(&name).unwrap_or_default();
            if let Some((_, factor)) = groups.iter().find(|(prefix, _)| name.starts_with(prefix)) {
                own.tensor = Some(factor.clone());
            }
            source.add(name, r, own)?;
        }
        if let Some(name) = scales.keys().next() {
            return Err(OcpError::TensorNotFound(name.clone()));
        }
        source.tensors.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(source)
    }

    fn add(&mut self, name: String, region: Region, scales: Scales) -> Result<(), OcpError> {
        let (codes, shape) = Codes::of(&name, &region, scales)?;
        let (dtype, scale_bytes) = match (&codes, region.dtype) {
            (Codes::Blocks { scales, .. }, _) => (SourceDtype::F4E2m1, scales.len),
            (Codes::Affine { scales, offsets }, _) => {
                (SourceDtype::U4Affine, scales.len + offsets.len)
            }
            (Codes::Shared { scales, .. }, _) => (SourceDtype::F8E4m3, scales.len),
            (Codes::Rounded(scales), Dtype::BF16) => (SourceDtype::Bf16, scales.len),
            (Codes::Rounded(_), other) => {
                return Err(OcpError::Safetensors(format!(
                    "unsupported dtype {other:?} for {name}, which has scales"
                )));
            }
            (_, Dtype::F32) => (SourceDtype::F32, 0),
            (_, Dtype::I32) => (SourceDtype::I32, 0),
            (_, Dtype::BF16) => (SourceDtype::Bf16, 0),
            (_, Dtype::F16) => (SourceDtype::F16, 0),
            (_, Dtype::F8_E4M3) => (SourceDtype::F8E4m3, 0),
            (_, _) => (SourceDtype::F8E5m2, 0),
        };
        self.tensors.push(SourceTensorInfo {
            name: name.clone(),
            shape,
            dtype,
            byte_len: (region.len + scale_bytes) as u64,
        });
        let entry = Entry {
            region,
            codes,
            factors: OnceLock::new(),
        };
        if self.index.insert(name.clone(), entry).is_some() {
            return Err(OcpError::Safetensors(format!(
                "duplicate normalized tensor {name}"
            )));
        }
        Ok(())
    }

    /// Scales of `count` rows from `first` on, if every line of them counts for `rows` rows.
    fn row_scales(
        &self,
        scales: &Region,
        rows: usize,
        first: usize,
        count: usize,
    ) -> Result<Vec<u8>, OcpError> {
        let width = scales.shape[1];
        let (low, high) = (first / rows, (first + count).div_ceil(rows));
        let lines = scales.read(&self.paths, low * width, (high - low) * width)?;
        let line = |row: usize| &lines[(row / rows - low) * width..][..width];
        Ok((first..first + count).flat_map(line).copied().collect())
    }

    fn entry(&self, name: &str) -> Result<&Entry, OcpError> {
        let entry = self.index.get(name);
        entry.ok_or_else(|| OcpError::TensorNotFound(name.into()))
    }

    /// Factors in full precision. The file is read once.
    fn factors<'a>(&self, entry: &'a Entry) -> Result<&'a [f32], OcpError> {
        if let Some(factors) = entry.factors.get() {
            return Ok(factors);
        }
        let factors = match &entry.codes {
            Codes::Tiles(r)
            | Codes::Blocks {
                factor: Some(r), ..
            } => r.read_values(&self.paths)?,
            _ => vec![1.0],
        };
        Ok(entry.factors.get_or_init(|| factors))
    }

    pub(crate) fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    /// Describe the files as the shards of a bundle, which then needs no copy of any weight.
    pub(crate) fn as_shards(
        &self,
        quant: &QuantRecipe,
    ) -> Result<(Vec<ShardEntry>, Vec<TensorEntry>), OcpError> {
        let matcher = quant.compile()?;
        let shards = self.paths.iter().enumerate().map(|(i, path)| {
            let name = path.file_name().unwrap_or_default();
            Ok(ShardEntry {
                index: i as u32,
                path: name.to_string_lossy().into_owned(),
                byte_len: std::fs::metadata(path)?.len(),
                payload_sha256: String::new(),
                tier_group: "source".into(),
            })
        });
        let tensors = self.tensors.iter().map(|t| {
            let convert = || {
                OcpError::Safetensors(format!(
                    "{} has a format that must be converted first, so pack this checkpoint",
                    t.name
                ))
            };
            let entry = self.index.get(&t.name).ok_or_else(convert)?;
            let format = match entry.codes {
                Codes::Rounded(_) | Codes::Shared { rows: 2.., .. } => None,
                _ => self.stored_format(&t.name),
            };
            let format = format.ok_or_else(convert)?;
            let rule = matcher.resolve(&t.name).for_source(Some(format));
            let (scales, offsets) = match &entry.codes {
                Codes::Blocks { scales, .. } | Codes::Shared { scales, .. } => (Some(scales), None),
                Codes::Affine { scales, offsets } => (Some(scales), Some(offsets)),
                _ => (None, None),
            };
            Ok(TensorEntry {
                name: t.name.clone(),
                shard: entry.region.shard as u32,
                data_offset: entry.region.offset,
                data_len: entry.region.len as u64,
                scale_shard: scales
                    .filter(|s| s.shard != entry.region.shard)
                    .map(|s| s.shard as u32),
                scale_offset: scales.map_or(0, |s| s.offset),
                scale_len: scales.map_or(0, |s| s.len as u64),
                offset_shard: offsets
                    .filter(|o| o.shard != entry.region.shard)
                    .map(|o| o.shard as u32),
                offset_offset: offsets.map_or(0, |o| o.offset),
                offset_len: offsets.map_or(0, |o| o.len as u64),
                tensor_scale: self.stored_factor(&t.name)?,
                logical_shape: t.shape.clone(),
                padded_shape: t.shape.clone(),
                format,
                block_size: rule.block_size,
                scale_dtype: rule.scale_dtype,
                layout: rule.pack_layout,
                tier_hint: rule.tier_hint,
                expert_slice_id: None,
            })
        });
        Ok((
            shards.collect::<Result<_, OcpError>>()?,
            tensors.collect::<Result<_, OcpError>>()?,
        ))
    }
}

/// The index of a sharded checkpoint, under the name that its publisher uses.
fn index_file(dir: &Path) -> Option<PathBuf> {
    [
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
    ]
    .iter()
    .map(|name| dir.join(name))
    .find(|path| path.exists())
}

fn discover_shards(path: &Path) -> Result<Vec<PathBuf>, OcpError> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if let Some(index_path) = index_file(path) {
        let text = std::fs::read_to_string(&index_path)?;
        let val: serde_json::Value = serde_json::from_str(&text)?;
        let map = val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| OcpError::Safetensors("missing weight_map in index json".into()))?;
        let mut unique = BTreeSet::new();
        for v in map.values() {
            if let Some(filename) = v.as_str() {
                unique.insert(path.join(filename));
            }
        }
        if unique.is_empty() {
            return Err(OcpError::Safetensors(
                "weight_map contained no shard files".into(),
            ));
        }
        return Ok(unique.into_iter().collect());
    }

    let mut shards = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let p = entry?.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            shards.push(p);
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err(OcpError::Safetensors(format!(
            "no .safetensors files found in {}",
            path.display()
        )));
    }
    Ok(shards)
}

impl TensorSource for SafetensorsSource {
    fn format_name(&self) -> &'static str {
        "safetensors"
    }
    fn source_path(&self) -> &str {
        &self.source_path
    }
    fn tensors(&self) -> &[SourceTensorInfo] {
        &self.tensors
    }
    fn integer_metadata(&self) -> BTreeMap<String, Vec<i64>> {
        self.integers.clone()
    }
    fn skipped(&self) -> BTreeMap<&'static str, usize> {
        self.skipped.clone()
    }
    fn stored_format(&self, name: &str) -> Option<QuantFormat> {
        let entry = self.index.get(name)?;
        match (&entry.codes, entry.region.dtype) {
            (Codes::Blocks { format, .. }, _) => Some(*format),
            (Codes::Affine { .. }, _) => Some(QuantFormat::FractionalQ4),
            (Codes::Rounded(_) | Codes::Shared { .. }, _) => Some(QuantFormat::Mxfp8E4m3),
            (Codes::Tiles(factors), Dtype::F8_E4M3) if factors.is_one_float() => {
                Some(QuantFormat::Fp8E4m3)
            }
            (Codes::Plain, Dtype::BF16) => Some(QuantFormat::Bf16),
            (Codes::Plain, Dtype::F16) => Some(QuantFormat::Fp16),
            (Codes::Plain, Dtype::F32) => Some(QuantFormat::Fp32),
            _ => None,
        }
    }
    fn stored_factor(&self, name: &str) -> Result<Option<f32>, OcpError> {
        let entry = self.entry(name)?;
        Ok(match &entry.codes {
            Codes::Tiles(_)
            | Codes::Blocks {
                factor: Some(_), ..
            } => Some(self.factors(entry)?[0]),
            _ => None,
        })
    }
    fn read_stored(
        &self,
        name: &str,
        start: usize,
        len: usize,
    ) -> Result<(Vec<u8>, Vec<u8>), OcpError> {
        let entry = self.entry(name)?;
        if let Codes::Blocks { format, scales, .. } = &entry.codes {
            let block = format.block_size();
            if !start.is_multiple_of(block) || !len.is_multiple_of(block) {
                return Err(OcpError::InvalidShape(format!("partial blocks of {name}")));
            }
            let codes = entry.region.read(&self.paths, start / 2, len / 2)?;
            let scales = scales.read(&self.paths, start / block, len / block)?;
            return Ok((codes, scales));
        }
        if let Codes::Affine { scales, offsets } = &entry.codes {
            const BLOCK: usize = 256;
            if !start.is_multiple_of(BLOCK) || !len.is_multiple_of(BLOCK) {
                return Err(OcpError::InvalidShape(format!("partial blocks of {name}")));
            }
            let codes = entry.region.read(&self.paths, start / 2, len / 2)?;
            let s_raw = scales.read(&self.paths, start / BLOCK, len / BLOCK)?;
            let o_raw = offsets.read(&self.paths, start / BLOCK, len / BLOCK)?;
            let mut paired = Vec::with_capacity(s_raw.len() + o_raw.len());
            for (s, o) in s_raw
                .as_chunks::<2>()
                .0
                .iter()
                .zip(o_raw.as_chunks::<2>().0)
            {
                paired.extend_from_slice(s);
                paired.extend_from_slice(o);
            }
            return Ok((codes, paired));
        }
        if let Codes::Shared { scales, rows } = &entry.codes {
            let r = &entry.region;
            let columns = r.shape[1];
            if !start.is_multiple_of(columns) || !len.is_multiple_of(columns) {
                return Err(OcpError::InvalidShape(format!("partial rows of {name}")));
            }
            let (first, count) = (start / columns, len / columns);
            let codes = r.read(&self.paths, start, len)?;
            return Ok((codes, self.row_scales(scales, *rows, first, count)?));
        }
        if let Codes::Rounded(scales) = &entry.codes {
            if !start.is_multiple_of(MXFP8_BLOCK) || !len.is_multiple_of(MXFP8_BLOCK) {
                return Err(OcpError::InvalidShape(format!("partial blocks of {name}")));
            }
            let r = &entry.region;
            let values = decode(r.dtype, &r.read(&self.paths, start, len)?)?;
            let (first, count) = (start / MXFP8_BLOCK, len / MXFP8_BLOCK);
            let scales = decode(scales.dtype, &scales.read(&self.paths, first, count)?)?;
            return round(name, &values, &scales);
        }
        Ok((entry.region.read(&self.paths, start, len)?, Vec::new()))
    }
    fn read_range(&self, name: &str, start: usize, len: usize) -> Result<Vec<f32>, OcpError> {
        if let Some(values) = self.made.get(name) {
            let range = values.get(start..start + len);
            let range = range.ok_or_else(|| OcpError::InvalidShape("source range".into()))?;
            return Ok(range.to_vec());
        }
        let entry = self.entry(name)?;
        let r = &entry.region;
        match &entry.codes {
            Codes::Plain => decode(r.dtype, &r.read(&self.paths, start, len)?),
            Codes::Rounded(_) => {
                let first = start / MXFP8_BLOCK * MXFP8_BLOCK;
                let end = (start + len).next_multiple_of(MXFP8_BLOCK);
                let (codes, scales) = self.read_stored(name, first, end - first)?;
                let value = |i: usize| {
                    let i = i - first;
                    e4m3_to_f32(codes[i]) * ue8m0_to_f32(scales[i / MXFP8_BLOCK])
                };
                Ok((start..start + len).map(value).collect())
            }
            Codes::Shared { .. } => {
                if len == 0 {
                    return Ok(Vec::new());
                }
                let columns = r.shape[1];
                let first = start / columns * columns;
                let end = (start + len).next_multiple_of(columns);
                let (codes, scales) = self.read_stored(name, first, end - first)?;
                let value = |i: usize| {
                    let i = i - first;
                    e4m3_to_f32(codes[i]) * ue8m0_to_f32(scales[i / MXFP8_BLOCK])
                };
                Ok((start..start + len).map(value).collect())
            }
            Codes::Tiles(_) => {
                let mut out = decode(r.dtype, &r.read(&self.paths, start, len)?)?;
                let factors = self.factors(entry)?;
                let cols = *r.shape.last().unwrap_or(&1);
                for (i, v) in out.iter_mut().enumerate() {
                    let idx = start + i;
                    let tile = (idx / cols / 128) * cols.div_ceil(128) + idx % cols / 128;
                    *v *= if factors.len() == 1 {
                        factors[0]
                    } else {
                        factors[tile]
                    };
                }
                Ok(out)
            }
            Codes::Blocks { format, scales, .. } => {
                if len == 0 {
                    return Ok(Vec::new());
                }
                let block = format.block_size();
                let (first, last) = (start / 2, (start + len - 1) / 2);
                let codes = r.read(&self.paths, first, last - first + 1)?;
                let (low, high) = (start / block, (start + len - 1) / block);
                let scales = scales.read(&self.paths, low, high - low + 1)?;
                let factor = self.factors(entry)?[0];
                let value = |i: usize| {
                    let scale = scales[i / block - low];
                    let scale = match format {
                        QuantFormat::Nvfp4E2m1 => e4m3_to_f32(scale) * factor,
                        _ => ue8m0_to_f32(scale),
                    };
                    e2m1_to_f32(codes[i / 2 - first] >> (4 * (i % 2))) * scale
                };
                Ok((start..start + len).map(value).collect())
            }
            Codes::Affine { scales, offsets } => {
                if len == 0 {
                    return Ok(Vec::new());
                }
                const BLOCK: usize = 256;
                let (first, last) = (start / 2, (start + len - 1) / 2);
                let codes = r.read(&self.paths, first, last - first + 1)?;
                let (low, high) = (start / BLOCK, (start + len - 1) / BLOCK);
                let s_raw = scales.read(&self.paths, low, high - low + 1)?;
                let o_raw = offsets.read(&self.paths, low, high - low + 1)?;
                let value = |i: usize| {
                    let b = i / BLOCK - low;
                    let s = f16::from_le_bytes([s_raw[b * 2], s_raw[b * 2 + 1]]).to_f32();
                    let o = f16::from_le_bytes([o_raw[b * 2], o_raw[b * 2 + 1]]).to_f32();
                    let q = (codes[i / 2 - first] >> (4 * (i % 2))) & 0x0F;
                    (q as f32 + o) * s
                };
                Ok((start..start + len).map(value).collect())
            }
        }
    }
}
