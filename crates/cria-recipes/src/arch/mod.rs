//! Model families.
//!
//! A family knows its published checkpoints: how their configuration becomes a [`ModelRecipe`], and
//! what each of their tensors is for. Everything after that works on recipes and on the tensor names
//! of bundles. To support a new family, add it to [`FAMILIES`].

mod deepseek_v41;
mod dory2;
mod glm_loop;
mod hy_v4_flash;
mod muse_glimmer;
mod nemochonk;
mod nemotron_h;
mod qwen;

pub use deepseek_v41::DeepSeekV41;
pub use dory2::Dory2;
pub use glm_loop::GlmLoop;
pub use hy_v4_flash::HyV4Flash;
pub use muse_glimmer::MuseGlimmer;
pub use nemochonk::NemoChonk;
pub use nemotron_h::NemotronH;
pub use qwen::Qwen;

use crate::{LogicalTensorSpec, ModelRecipe, RecipeError};
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// What a tensor of a published checkpoint is for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// A weight, with its name in a bundle.
    Weight(String),
    /// The weights of all experts of a layer, `[experts, parts * rows, columns]`. Part `p` of expert
    /// `e` gets the name `{prefix}.{e}.{p}_proj.weight`.
    Experts {
        prefix: String,
        parts: &'static [&'static str],
    },
    /// Scales of the weight with this name.
    Scale(String, ScalePart),
    /// Integers that the engine reads as they are.
    Integers(String),
    /// Left out, because text generation does not use it.
    Skip(&'static str),
}

/// Which scale of a weight a tensor holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalePart {
    /// One factor per block of values.
    Block,
    /// One additive zero-point/offset per block of values (e.g. `fractional_q4`).
    Offset,
    /// One factor for the whole tensor.
    Tensor,
    /// One factor for every tensor whose name starts with the given one.
    Group,
    /// A fixed scale for quantized activations. They keep their full precision here.
    Input,
}

/// A table of the numbers of all tokens, for lookups by their hash, that has to be made from the
/// tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenTable {
    pub name: String,
    /// Length of the table.
    pub tokens: usize,
    /// Token whose number stands for entries without a token.
    pub pad: u32,
    /// How many different numbers there have to be.
    pub numbers: Option<usize>,
}

/// A family of checkpoints.
pub trait ModelArchitecture: Sync {
    /// Values of `meta.family` in recipes.
    fn families(&self) -> &'static [&'static str];

    /// Values of `model_type` in published configurations.
    fn model_types(&self) -> &'static [&'static str];

    /// Whether a published configuration belongs to this family.
    fn recognizes(&self, config: &Value) -> bool {
        let name = config.get("model_type").and_then(Value::as_str);
        name.is_some_and(|name| self.model_types().contains(&name))
    }

    /// The recipe of a checkpoint with this configuration.
    fn recipe(&self, config: &Value) -> Result<ModelRecipe, RecipeError>;

    /// What the published tensor `name` is for. `None` if the family has no such tensor.
    fn source(&self, model: &ModelRecipe, name: &str) -> Option<Source>;

    /// Tables that the published checkpoints of this family leave to their reader.
    fn token_tables(&self, _model: &ModelRecipe) -> Vec<TokenTable> {
        Vec::new()
    }

    /// Every weight of the text model, under its name in a bundle.
    fn tensors(&self, model: &ModelRecipe) -> Vec<LogicalTensorSpec> {
        let decoder = model.decoder.as_ref().expect("validated");
        decoder.tensors(&model.dimensions)
    }

    /// Check settings that only this family has.
    fn validate(&self, model: &ModelRecipe) -> Result<(), RecipeError> {
        match &model.decoder {
            Some(_) => Ok(()),
            None => invalid(format!("{} needs a [decoder] section", model.meta.family)),
        }
    }
}

/// All known families.
pub const FAMILIES: &[&dyn ModelArchitecture] = &[
    &Qwen,
    &MuseGlimmer,
    &NemotronH,
    &Dory2,
    &NemoChonk,
    &HyV4Flash,
    &DeepSeekV41,
    &GlmLoop,
];

/// The family of a recipe. Unknown names stand for standard decoders.
pub fn of(model: &ModelRecipe) -> &'static dyn ModelArchitecture {
    let name = model.meta.family.as_str();
    let known = FAMILIES.iter().find(|f| f.families().contains(&name));
    *known.unwrap_or(&FAMILIES[0])
}

/// The family of a published configuration.
pub fn detect(config: &Value) -> Option<&'static dyn ModelArchitecture> {
    FAMILIES.iter().find(|f| f.recognizes(config)).copied()
}

/// The published configuration in `dir`: a `config.json`, or a `params.json` in Mistral's format.
pub fn config_file(dir: &Path) -> Option<PathBuf> {
    let names = ["config.json", "params.json"];
    names
        .map(|name| dir.join(name))
        .into_iter()
        .find(|p| p.is_file())
}

/// Read the recipe of the checkpoint in `dir` from its configuration.
pub fn recipe_of(dir: &Path) -> Result<ModelRecipe, RecipeError> {
    let path = config_file(dir).unwrap_or_else(|| dir.join("config.json"));
    let text = std::fs::read_to_string(&path).map_err(|source| RecipeError::Io {
        path: path.clone(),
        source,
    })?;
    let config: Value = serde_json::from_str(&text)?;
    let Some(family) = detect(&config) else {
        let name = config.get("model_type").and_then(Value::as_str);
        return invalid(format!("unknown model type {name:?} in {}", path.display()));
    };
    let recipe = family.recipe(&config)?;
    recipe.validate()?;
    Ok(recipe)
}

/// What a tensor is for in checkpoints that come without a recipe. They use the names of Qwen, or
/// already those of a bundle.
pub fn standard_source(name: &str) -> Source {
    qwen::source(name)
}

pub(crate) fn invalid<T>(why: impl Into<String>) -> Result<T, RecipeError> {
    Err(RecipeError::Validation(why.into()))
}

/// Read the fields that a family uses. A missing field is an error that names it.
fn read<T: DeserializeOwned>(config: &Value) -> Result<T, RecipeError> {
    Ok(serde_json::from_value(config.clone())?)
}

/// Refuse settings that would change results without the engine knowing them.
fn require(holds: bool, what: &str) -> Result<(), RecipeError> {
    if holds {
        Ok(())
    } else {
        invalid(format!("unsupported configuration: {what}"))
    }
}

/// Split `layers.12.rest` into the layer and the rest.
fn layer_of(name: &str) -> Option<(usize, &str)> {
    let (layer, rest) = name.strip_prefix("layers.")?.split_once('.')?;
    Some((layer.parse().ok()?, rest))
}
