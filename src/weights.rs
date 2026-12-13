//! Memory-mapped safetensors loading with dtype conversion.
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor, safetensors::MmapedSafetensors};
use std::path::{Path, PathBuf};

pub struct Weights {
    st: MmapedSafetensors,
    pub dtype: DType,
    pub device: Device,
}

pub fn safetensor_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    v.sort();
    anyhow::ensure!(!v.is_empty(), "no safetensors in {}", dir.display());
    Ok(v)
}

/// Bytes the weights will occupy once converted to `dtype` (read from headers only).
pub fn estimate_bytes(dir: &Path, dtype: DType) -> Result<usize> {
    let st = unsafe { MmapedSafetensors::multi(&safetensor_files(dir)?)? };
    Ok(st.tensors().iter().map(|(_, v)| v.shape().iter().product::<usize>() * dtype.size_in_bytes()).sum())
}

impl Weights {
    pub fn load(dir: &Path, dtype: DType, device: &Device) -> Result<Self> {
        let st = unsafe { MmapedSafetensors::multi(&safetensor_files(dir)?)? };
        Ok(Self { st, dtype, device: device.clone() })
    }
    pub fn has(&self, name: &str) -> bool {
        self.st.get(name).is_ok()
    }
    pub fn get(&self, name: &str) -> Result<Tensor> {
        self.get_as(name, self.dtype)
    }
    pub fn get_as(&self, name: &str, dtype: DType) -> Result<Tensor> {
        // Convert on the host in f32 first: identical to torch's `.to(dtype)` rounding
        // and avoids dtype pairs a backend may lack.
        let t = self.st.load(name, &Device::Cpu).with_context(|| format!("weight {name}"))?;
        let t = if t.dtype() == dtype { t } else { t.to_dtype(DType::F32)?.to_dtype(dtype)? };
        Ok(t.to_device(&self.device)?)
    }
    pub fn opt(&self, name: &str) -> Result<Option<Tensor>> {
        if self.has(name) { Ok(Some(self.get(name)?)) } else { Ok(None) }
    }
}
