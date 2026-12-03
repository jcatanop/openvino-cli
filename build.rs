//! Incrusta en el binario el commit de git con el que se compiló, para que la
//! bienvenida y `--version` digan exactamente qué versión se está ejecutando.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?.trim().to_string();
    (!text.is_empty()).then_some(text)
}

fn main() {
    let hash = git(&["rev-parse", "--short", "HEAD"]).unwrap_or_default();
    let date = git(&["log", "-1", "--format=%cd", "--date=short"]).unwrap_or_default();
    println!("cargo:rustc-env=OV_CLIENT_GIT_HASH={}", hash);
    println!("cargo:rustc-env=OV_CLIENT_GIT_DATE={}", date);

    // Volver a calcularlo cuando cambie el commit (nuevo commit o cambio de rama)
    println!("cargo:rerun-if-changed=.git/HEAD");
    println!("cargo:rerun-if-changed=.git/refs/heads");
    println!("cargo:rerun-if-changed=.git/packed-refs");
}
