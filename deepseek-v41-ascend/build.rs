fn main() {
    let cann_home = std::env::var("ASCEND_HOME_PATH")
        .unwrap_or_else(|_| "/data/cann/cann-9.3.0.P257".to_string());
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
}
