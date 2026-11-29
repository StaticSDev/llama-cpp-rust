use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo must set OUT_DIR"));
    let archive = out_dir.join("liblcrcuda.a");

    let nvcc = env::var_os("NVCC")
        .map(PathBuf::from)
        .or_else(|| {
            ["nvcc", "/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"]
                .iter()
                .map(PathBuf::from)
                .find(|p| p.exists())
        })
        .unwrap_or_else(|| PathBuf::from("nvcc"));

    let status = Command::new(&nvcc)
        .args(["-O3", "-arch=sm_75", "-lib", "-o"])
        .arg(&archive)
        .arg("cuda/lcr_kernels.cu")
        .arg("cuda/lcr_batch.cu")
        .status();

    match status {
        Ok(status) if status.success() => {}
        Ok(status) => fail(&format!("nvcc exited with {status}")),
        Err(e) => fail(&format!("could not run nvcc: {e}")),
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if let Ok(path) = env::var("CUDA_PATH") {
        println!("cargo:rustc-link-search=native={path}/lib64");
    }
    println!("cargo:rustc-link-search=native=/opt/cuda/lib64");
    println!("cargo:rustc-link-lib=static=lcrcuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rerun-if-changed=cuda/lcr_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/lcr_kernels.cuh");
    println!("cargo:rerun-if-changed=cuda/lcr_batch.cu");
    println!("cargo:rerun-if-changed=cuda/lcr_batch.cuh");
}

fn fail(reason: &str) -> ! {
    println!("cargo:warning=CUDA unavailable: {reason}; build with default features for CPU only");
    panic!("CUDA is unavailable: {reason}. Install nvcc and CUDA Runtime, or build without --features cuda");
}
