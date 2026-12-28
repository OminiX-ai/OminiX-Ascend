#[path = "../ascend_kernels/build_aicore.rs"]
mod aicore;
use std::path::PathBuf;
use std::process::Command;

fn detect_cxx_system_includes() -> Vec<String> {
    let output = Command::new("g++")
        .args(["-E", "-x", "c++", "-", "-v"])
        .stdin(std::process::Stdio::null())
        .output()
        .expect("g++ required to locate C++ stdlib headers for Ascend C ccec");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut in_list = false;
    let mut dirs = Vec::new();
    for line in stderr.lines() {
        if line.contains("#include <...> search starts here:") {
            in_list = true;
            continue;
        }
        if line.contains("End of search list.") {
            break;
        }
        if in_list {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                dirs.push(trimmed.to_string());
            }
        }
    }
    dirs
}

fn build_ascendc_kernels(cann_home: &str) {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let kernel_src = manifest_dir.join("kernels/dsv41_aiv_kernels.cpp");
    println!("cargo:rerun-if-changed={}", kernel_src.display());
    println!("cargo:rerun-if-changed=../ascend_kernels/qli_q_prep.h");
    println!("cargo:rerun-if-changed=../ascend_kernels/lm_head.h");
    println!("cargo:rerun-if-changed=../ascend_kernels/expert_pack.h");
    println!("cargo:rerun-if-changed=../ascend_kernels/fp8_weights.h");
    println!("cargo:rerun-if-changed=kernels/fp8_bf16.h");
    println!("cargo:rerun-if-changed=kernels/partial_rope.h");
    println!("cargo:rerun-if-changed=kernels/compressor.h");
    println!("cargo:rerun-if-changed=kernels/vision_aiv.h");
    println!("cargo:rerun-if-changed=../ascend_kernels/router_topk.h");
    println!("cargo:rerun-if-changed=../ascend_kernels/moe_dispatch.h");
    println!("cargo:rerun-if-changed=../ascend_kernels/routed_swiglu.h");

    let obj_path = out_dir.join("dsv41_aiv_kernels.o");
    let elf_path = out_dir.join("dsv41_aiv_kernels.elf");
    let cann_arch = format!("{cann_home}/aarch64-linux");

    let mut ccec = Command::new(format!("{cann_arch}/bin/ccec"));
    ccec.args([
        "--cce-aicore-only",
        "--cce-aicore-arch=dav-c220-vec",
        "-O2",
        "-x",
        "cce",
        "-std=c++17",
        &format!("-I{cann_arch}/asc"),
        &format!("-I{cann_arch}/asc/include"),
        &format!("-I{cann_arch}/ascendc/include/basic_api"),
        &format!("-I{cann_arch}/ascendc/include/basic_api/interface"),
        &format!("-I{cann_arch}/ascendc/include/basic_api/impl"),
        &format!("-I{cann_arch}/ascendc/include/basic_api/impl/utils"),
        &format!("-I{cann_arch}/include"),
    ]);
    for inc in detect_cxx_system_includes() {
        ccec.arg("-isystem").arg(inc);
    }
    ccec.arg("-c").arg(&kernel_src).arg("-o").arg(&obj_path);
    let status = ccec
        .status()
        .expect("Failed to execute CANN ccec compiler for dav-c220-vec Ascend C kernels");
    assert!(status.success(), "ccec failed compiling {}", kernel_src.display());

    let lld_status = Command::new(format!("{cann_arch}/bin/ld.lld"))
        .args(["-m", "aicorelinux", "-Ttext=0"])
        .arg(&obj_path)
        .args(["-static", "-o"])
        .arg(&elf_path)
        .status()
        .expect("Failed to execute CANN ld.lld for dav-c220-vec Ascend C kernels");
    assert!(lld_status.success(), "ld.lld failed linking {}", obj_path.display());
}

fn detect_cann_home() -> String {
    if let Ok(p) = std::env::var("ASCEND_HOME_PATH") {
        if !p.is_empty() {
            return p;
        }
    }
    for candidate in [
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/data/cann/cann-9.3.0.P257",
    ] {
        if PathBuf::from(candidate).join("aarch64-linux/bin/ccec").exists() {
            return candidate.to_string();
        }
    }
    panic!(
        "Could not locate Huawei CANN 9.3 toolkit (aarch64-linux/bin/ccec). \
         Set ASCEND_HOME_PATH=/path/to/cann-9.3.0 before running cargo build."
    );
}

fn main() {
    let cann_home = detect_cann_home();
    let cann_lib = format!("{cann_home}/aarch64-linux/lib64");
    let opp_tiling = format!("{cann_home}/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64");
    let plugin_opskernel = format!("{cann_lib}/plugin/opskernel");
    let plugin_nnengine = format!("{cann_lib}/plugin/nnengine");
    let drv_lib = "/usr/local/Ascend/driver/lib64";
    let drv_common = "/usr/local/Ascend/driver/lib64/common";
    let drv_driver = "/usr/local/Ascend/driver/lib64/driver";

    for dir in [&cann_lib, &opp_tiling, &plugin_opskernel, &plugin_nnengine, drv_lib, drv_common, drv_driver] {
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }

    println!("cargo:rustc-link-lib=dylib=ascendcl");
    println!("cargo:rustc-link-lib=dylib=hccl");
    println!("cargo:rustc-link-lib=dylib=hcomm");
    println!("cargo:rustc-link-lib=dylib=nnopbase");
    println!("cargo:rustc-link-lib=dylib=opapi");
    println!("cargo:rustc-link-lib=dylib=opapi_transformer");
    println!("cargo:rerun-if-env-changed=ASCEND_HOME_PATH");

    build_ascendc_kernels(&cann_home);
    aicore::compile(&cann_home, false);
}
