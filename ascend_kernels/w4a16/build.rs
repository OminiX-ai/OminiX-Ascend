//! Build a mixed AI Core image alongside the vector-only image.
//! Each logical block launches one Cube core and two vector subblocks.
use std::{path::PathBuf, process::Command};

pub(super) fn compile(cann_home: &str, fp16: bool) {
    let cann = format!("{cann_home}/aarch64-linux");
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("../ascend_kernels/w4a16");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", root.display());
    let system_headers = super::detect_cxx_system_includes();
    let mut linker = Command::new(format!("{cann}/bin/ld.lld"));
    linker.args(["-m", "aicorelinux", "-Ttext=0"]);
    for engine in ["cube", "vec"] {
        let object = out.join(format!("w4a16_{engine}.o"));
        let mut ccec = Command::new(format!("{cann}/bin/ccec"));
        ccec.args([
            "--cce-aicore-only",
            &format!("--cce-aicore-arch=dav-c220-{engine}"),
            &format!("-Dg_tilingKey=g_tilingKey_{engine}"),
            "-O2",
            "-x",
            "cce",
            "-std=c++17",
            &format!("-I{cann}/asc"),
            &format!("-I{cann}/asc/include"),
            &format!("-I{cann}/ascendc/include/basic_api"),
            &format!("-I{cann}/ascendc/include/basic_api/interface"),
            &format!("-I{cann}/ascendc/include/basic_api/impl"),
            &format!("-I{cann}/ascendc/include/basic_api/impl/utils"),
            &format!("-I{cann}/include"),
        ]);
        if fp16 {
            ccec.arg("-DOMINIX_W4_FP16");
        }
        for inc in &system_headers {
            ccec.arg("-isystem").arg(inc);
        }
        let status = ccec
            .arg("-c")
            .arg(root.join("routed.cpp"))
            .arg("-o")
            .arg(&object)
            .status()
            .expect("launch CANN compiler for routed W4A16");
        assert!(status.success(), "failed to build W4A16 {engine} object");
        linker.arg(object);
    }
    let status = linker
        .args(["-static", "-o"])
        .arg(out.join("w4a16.elf"))
        .status()
        .expect("link mixed W4A16 image");
    assert!(status.success(), "cannot link mixed W4A16 image");
}
