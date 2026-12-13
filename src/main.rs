fn main() -> anyhow::Result<()> {
    #[cfg(feature = "cuda")]
    let dev = candle_core::Device::new_cuda(0)?;
    #[cfg(not(feature = "cuda"))]
    let dev = candle_core::Device::Cpu;
    let a = candle_core::Tensor::arange(0f32, 6., &dev)?.reshape((2, 3))?;
    println!("{:?} {}", dev, a.matmul(&a.t()?)?);
    Ok(())
}
