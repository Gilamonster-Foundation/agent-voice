//! Windows only: put the piper-phonemize DLLs where built binaries can load
//! them.
//!
//! Windows links piper-phonemize as a DLL (see the workspace Cargo.toml for
//! the CRT collision that forces this). piper-phonemize-sys 0.3.6 copies
//! runtime DLLs from the archive's `lib/` directory, but the Windows shared
//! archive ships them under `bin/`, so nothing is copied and every binary
//! that links agent-voice-tts fails to start with STATUS_DLL_NOT_FOUND. This
//! script copies them into the profile output dir (and `examples/`), which
//! cargo puts on PATH for `cargo test` / `cargo run`.
//!
//! ponytail: couples to piper-phonemize-sys's cache layout
//! (`<target>/piper-phonemize-prebuilt/<archive>/bin`); delete this file once
//! the sys crate copies from `bin/` itself.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    // A user-provided lib dir is handled by the sys crate itself.
    if env::var_os("PIPER_PHONEMIZE_LIB_DIR").is_some() {
        return;
    }
    if let Err(e) = copy_piper_dlls() {
        panic!("agent-voice-tts: could not stage piper-phonemize DLLs: {e}");
    }
}

fn copy_piper_dlls() -> Result<(), String> {
    let out_dir = PathBuf::from(env::var("OUT_DIR").map_err(|e| e.to_string())?);
    let profile = env::var("PROFILE").map_err(|e| e.to_string())?;
    // Same resolution the sys crate uses for its download cache.
    let target_dir = match env::var("CARGO_TARGET_DIR") {
        Ok(t) => PathBuf::from(t),
        Err(_) => ancestor_named(&out_dir, "target").ok_or("no `target` ancestor of OUT_DIR")?,
    };
    let profile_dir = ancestor_named(&out_dir, &profile).ok_or("no profile ancestor of OUT_DIR")?;

    let cache = target_dir.join("piper-phonemize-prebuilt");
    let mut dlls = Vec::new();
    for entry in fs::read_dir(&cache).map_err(|e| format!("{}: {e}", cache.display()))? {
        let dir = entry.map_err(|e| e.to_string())?.path();
        let name = dir.file_name().and_then(OsStr::to_str).unwrap_or("");
        // The cache holds the downloaded .tar.bz2 next to its extracted dir.
        if !dir.is_dir() || !(name.contains("windows") && name.contains("shared")) {
            continue;
        }
        let bin = dir.join("bin");
        println!("cargo:rerun-if-changed={}", bin.display());
        for f in fs::read_dir(&bin).map_err(|e| format!("{}: {e}", bin.display()))? {
            let f = f.map_err(|e| e.to_string())?.path();
            if f.extension() == Some(OsStr::new("dll")) {
                dlls.push(f);
            }
        }
    }
    if dlls.is_empty() {
        return Err(format!("no DLLs under {}", cache.display()));
    }
    for dest_dir in [profile_dir.clone(), profile_dir.join("examples")] {
        fs::create_dir_all(&dest_dir).map_err(|e| e.to_string())?;
        for dll in &dlls {
            let dest = dest_dir.join(dll.file_name().ok_or("dll without a file name")?);
            fs::copy(dll, &dest)
                .map_err(|e| format!("{} -> {}: {e}", dll.display(), dest.display()))?;
        }
    }
    Ok(())
}

fn ancestor_named(p: &Path, name: &str) -> Option<PathBuf> {
    p.ancestors()
        .find(|a| a.file_name() == Some(OsStr::new(name)))
        .map(Path::to_path_buf)
}
