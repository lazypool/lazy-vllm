//! HF config.json helpers. Mirrors the normalisation vLLM does in
//! transformers_utils (rope_scaling/rope_theta -> rope_parameters).
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;

pub struct RawConfig {
    pub v: Value,
    pub gen_cfg: Value,
}

impl RawConfig {
    /// Load config.json, then shallow-merge `overrides` (an object) on top.
    pub fn load(dir: &Path, overrides: &Value) -> Result<Self> {
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        if let (Some(o), Some(m)) = (overrides.as_object(), v.as_object_mut()) {
            for (k, x) in o {
                m.insert(k.clone(), x.clone());
            }
        }
        let gen_cfg = std::fs::read_to_string(dir.join("generation_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null);
        Ok(Self { v, gen_cfg })
    }
    pub fn get(&self, k: &str) -> Option<&Value> {
        self.v.get(k).filter(|x| !x.is_null())
    }
    pub fn usize(&self, k: &str) -> Result<usize> {
        self.get(k).and_then(Value::as_u64).map(|x| x as usize).with_context(|| format!("config: missing {k}"))
    }
    pub fn usize_or(&self, k: &str, d: usize) -> usize {
        self.get(k).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d)
    }
    pub fn f64_or(&self, k: &str, d: f64) -> f64 {
        self.get(k).and_then(Value::as_f64).unwrap_or(d)
    }
    pub fn bool_or(&self, k: &str, d: bool) -> bool {
        self.get(k).and_then(Value::as_bool).unwrap_or(d)
    }
    pub fn str_or<'a>(&'a self, k: &str, d: &'a str) -> &'a str {
        self.get(k).and_then(Value::as_str).unwrap_or(d)
    }
    pub fn model_type(&self) -> &str {
        self.str_or("model_type", "")
    }
    pub fn architecture(&self) -> &str {
        self.get("architectures").and_then(|a| a.get(0)).and_then(Value::as_str).unwrap_or("")
    }
    /// EOS ids from generation_config (preferred) or config.
    pub fn eos(&self) -> Vec<u32> {
        let pick = |v: &Value| -> Option<Vec<u32>> {
            match v.get("eos_token_id")? {
                Value::Number(n) => Some(vec![n.as_u64()? as u32]),
                Value::Array(a) => Some(a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect()),
                _ => None,
            }
        };
        pick(&self.gen_cfg).or_else(|| pick(&self.v)).unwrap_or_default()
    }
    /// The rope parameter dict, merging legacy `rope_scaling` + `rope_theta`.
    pub fn rope_parameters(&self, default_theta: f64) -> Value {
        let mut p = self
            .get("rope_parameters")
            .or_else(|| self.get("rope_scaling"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let obj = p.as_object_mut().unwrap();
        if let Some(t) = obj.remove("type") {
            obj.entry("rope_type").or_insert(t);
        }
        obj.entry("rope_type").or_insert("default".into());
        if !obj.contains_key("rope_theta") {
            obj.insert("rope_theta".into(), self.f64_or("rope_theta", default_theta).into());
        }
        p
    }
}

/// Parsed RoPE variant. Inverse-frequency formulas follow
/// vllm/model_executor/layers/rotary_embedding/*.py.
#[derive(Debug, Clone, PartialEq)]
pub enum RopeKind {
    Default,
    Linear { factor: f64 },
    Llama3 { factor: f64, low: f64, high: f64, orig_max: f64 },
}

#[derive(Debug, Clone)]
pub struct RopeSpec {
    pub theta: f64,
    pub kind: RopeKind,
    pub rotary_dim: usize,
    pub max_pos: usize,
}

impl RopeSpec {
    pub fn parse(p: &Value, head_dim: usize, max_pos: usize) -> Result<Self> {
        let f = |k: &str| p.get(k).and_then(Value::as_f64).with_context(|| format!("rope: missing {k}"));
        let theta = f("rope_theta")?;
        let partial = p.get("partial_rotary_factor").and_then(Value::as_f64).unwrap_or(1.0);
        if partial != 1.0 {
            bail!("partial rotary is out of scope");
        }
        let kind = match p.get("rope_type").and_then(Value::as_str).unwrap_or("default") {
            "default" => RopeKind::Default,
            "linear" => RopeKind::Linear { factor: f("factor")? },
            "llama3" => RopeKind::Llama3 {
                factor: f("factor")?,
                low: f("low_freq_factor")?,
                high: f("high_freq_factor")?,
                orig_max: f("original_max_position_embeddings")?,
            },
            other => bail!("rope_type {other} not supported"),
        };
        Ok(Self { theta, kind, rotary_dim: head_dim, max_pos })
    }

    /// (cos, sin) tables, each `[max_pos, rotary_dim/2]` in f32.
    pub fn tables(&self) -> (Vec<f32>, Vec<f32>) {
        let half = self.rotary_dim / 2;
        // vLLM computes inv_freq in float32.
        let mut inv: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / (self.theta as f32).powf((2 * i) as f32 / self.rotary_dim as f32))
            .collect();
        let mut pos_scale = 1.0f32;
        match self.kind {
            RopeKind::Default => {}
            RopeKind::Linear { factor } => pos_scale = 1.0 / factor as f32,
            RopeKind::Llama3 { factor, low, high, orig_max } => {
                let (factor, low, high, orig) = (factor as f32, low as f32, high as f32, orig_max as f32);
                let low_wl = orig / low;
                let high_wl = orig / high;
                for x in inv.iter_mut() {
                    let wl = 2.0 * std::f32::consts::PI / *x;
                    let smooth = if low != high { (orig / wl - low) / (high - low) } else { 0.0 };
                    *x = if wl < high_wl {
                        *x
                    } else if wl > low_wl {
                        *x / factor
                    } else {
                        (1.0 - smooth) * *x / factor + smooth * *x
                    };
                }
            }
        }
        let mut cos = Vec::with_capacity(self.max_pos * half);
        let mut sin = Vec::with_capacity(self.max_pos * half);
        for p in 0..self.max_pos {
            let t = p as f32 * pos_scale;
            for f in &inv {
                let a = t * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        (cos, sin)
    }
}
