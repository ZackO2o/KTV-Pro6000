fn main() {
    #[cfg(target_os = "linux")]
    {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let csrc_build = format!("{manifest_dir}/../../csrc/build");
        println!("cargo:rustc-link-search=native={csrc_build}");
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=static=ktv_cuda_sm120");
        println!("cargo:rustc-link-lib=static=ktv_cpu_zen5");
        println!("cargo:rustc-link-lib=static=ktv_io_engram");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=png16");
        println!("cargo:rustc-link-lib=dylib=jpeg");
        println!("cargo:rustc-link-lib=dylib=webp");
        println!("cargo:rustc-link-lib=dylib=uring");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=m");
        println!("cargo:rerun-if-changed=../../csrc/build/libktv_cpu_zen5.a");
        println!("cargo:rerun-if-changed=../../csrc/build/libktv_cuda_sm120.a");
        println!("cargo:rerun-if-changed=../../csrc/build/libktv_io_engram.a");
    }
}
