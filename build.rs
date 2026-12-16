// With the `cuda` feature, compile kernels/*.cu to PTX (loaded at runtime by candle).
fn main() {
    println!("cargo:rerun-if-changed=kernels/paged_decode.cu");
    println!("cargo:rerun-if-changed=kernels/ops.cu");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let cap = std::env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| "80".into());
    for name in ["paged_decode", "ops"] {
        let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join(format!("{name}.ptx"));
        let st = std::process::Command::new("nvcc")
            .args(["--ptx", "-O3", &format!("-arch=sm_{cap}"), &format!("kernels/{name}.cu"), "-o"])
            .arg(&out)
            .status()
            .expect("nvcc not found (needed for the cuda feature)");
        assert!(st.success(), "nvcc failed on kernels/{name}.cu");
    }
}
