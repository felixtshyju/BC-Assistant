use std::env;
use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=ui/bc_icon.ico");
    println!("cargo:rerun-if-changed=bc.rc");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        return;
    }

    let out_dir = env::var("OUT_DIR").expect("OUT_DIR missing");
    let res_obj = Path::new(&out_dir).join("bc_res.o");

    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let local_windres = Path::new(&manifest_dir)
        .join("toolchain")
        .join("mingw64")
        .join("bin")
        .join("windres.exe");

    // Compile Windows resource file (.ico) cleanly using MinGW windres
    let mut tools = vec![local_windres.to_string_lossy().to_string()];
    tools.push("x86_64-w64-mingw32-windres".to_string());
    tools.push("windres".to_string());

    for tool in tools {
        if let Ok(status) = Command::new(&tool)
            .args(["bc.rc", "-O", "coff", "-o"])
            .arg(&res_obj)
            .status()
        {
            if status.success() {
                println!("cargo:rustc-link-arg-bin=bc_assistant={}", res_obj.display());
                return;
            }
        }
    }
}
