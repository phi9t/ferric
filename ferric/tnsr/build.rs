// Cargo's opt-in resident backend compiles the same source as the Bazel target.
use std::{env, path::PathBuf, process::Command};

fn run(command: &mut Command) {
    let status = command
        .status()
        .expect("could not start CUDA build command");
    assert!(status.success(), "CUDA build command failed: {command:?}");
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=FERRIC_CUDA_ARCH");
    println!("cargo:rerun-if-changed=../cuda_kernels/resident/qwen3.cu");
    if env::var_os("CARGO_FEATURE_RESIDENT_CUDA").is_none() {
        return;
    }
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    let obj = out.join("qwen3.o");
    let arch = env::var("FERRIC_CUDA_ARCH").unwrap_or_else(|_| "native".into());
    run(Command::new(cuda.join("bin/nvcc"))
        .args(["-std=c++17", "-O3", "-Xcompiler", "-fPIC"])
        .arg(format!("-arch={arch}"))
        .args(["-c", "../cuda_kernels/resident/qwen3.cu", "-o"])
        .arg(&obj));
    run(Command::new("ar")
        .arg("crs")
        .arg(out.join("libferric_resident.a"))
        .arg(&obj));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static=ferric_resident");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
