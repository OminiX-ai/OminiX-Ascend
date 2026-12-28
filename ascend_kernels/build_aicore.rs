//! Build AI Core images alongside the vector-only image.
//! Each mixed block launches one Cube core and two vector subblocks.
use std::{path::PathBuf, process::Command};

pub(super) fn compile(cann_home: &str, glm: bool) {
    let includes = super::detect_cxx_system_includes();
    compile_image(cann_home, "w4a16", "w4a16/routed.cpp", true, glm, &includes);
    if glm {
        compile_image(
            cann_home,
            "heads",
            "heads/heads.cpp",
            false,
            false,
            &includes,
        );
    }
}

fn compile_image(
    cann_home: &str,
    family: &str,
    file: &str,
    mixed: bool,
    fp16: bool,
    system_headers: &[String],
) {
    let cann = format!("{cann_home}/aarch64-linux");
    let root =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("../ascend_kernels");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    println!(
        "cargo:rerun-if-changed={}",
        root.join(file).parent().unwrap().display()
    );
    let mut linker = Command::new(format!("{cann}/bin/ld.lld"));
    linker.args(["-m", "aicorelinux", "-Ttext=0"]);
    for engine in ["cube", "vec"] {
        if engine == "vec" && !mixed {
            continue;
        }
        let object = out.join(format!("{family}_{engine}.o"));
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
        for inc in system_headers {
            ccec.arg("-isystem").arg(inc);
        }
        let status = ccec
            .arg("-c")
            .arg(root.join(file))
            .arg("-o")
            .arg(&object)
            .status()
            .expect("launch CANN compiler for AI Core kernel");
        assert!(status.success(), "failed to build {family} {engine} object");
        linker.arg(object);
    }
    let status = linker
        .args(["-static", "-o"])
        .arg(out.join(format!("{family}.elf")))
        .status()
        .expect("link AI Core image");
    assert!(status.success(), "cannot link AI Core image");
}
