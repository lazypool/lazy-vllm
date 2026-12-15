// With the `cuda` feature, compile kernels/*.cu to PTX (loaded at runtime by candle).
fn main() {
    println!("cargo:rerun-if-changed=kernels/paged_decode.cu");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("paged_decode.ptx");
    let cap = std::env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| "80".into());
    let st = std::process::Command::new("nvcc")
        .args(["--ptx", "-O3", &format!("-arch=sm_{cap}"), "kernels/paged_decode.cu", "-o"])
        .arg(&out)
        .status()
        .expect("nvcc not found (needed for the cuda feature)");
    assert!(st.success(), "nvcc failed on kernels/paged_decode.cu");
}
