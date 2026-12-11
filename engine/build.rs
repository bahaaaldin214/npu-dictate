use std::{env, path::PathBuf};

fn main() {
    // QNN headers come from the Qualcomm AI Runtime SDK (not redistributable).
    let sdk = env::var("QAIRT_SDK").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(env::var("HOME").unwrap()).join(".local/share/npu-stage/sdk/qairt/2.45.0.260326")
    });
    let inc = sdk.join("include/QNN");
    assert!(inc.join("QnnInterface.h").exists(), "QNN headers not found in {inc:?}; set QAIRT_SDK");
    cc::Build::new().cpp(true).std("c++17").include(&inc).file("shim/qnn_shim.cpp").warnings(false).compile("qnn_shim");
    println!("cargo:rerun-if-changed=shim/qnn_shim.cpp");
    println!("cargo:rerun-if-env-changed=QAIRT_SDK");
    println!("cargo:rustc-link-lib=dl");
}
