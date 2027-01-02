// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Build-only rustc wrapper: normalizes path-dependent crate identity and generated-source locations.

use std::{
    env,
    ffi::OsString,
    path::Path,
    process::{Command, ExitCode},
};

fn main() -> ExitCode {
    let mut input = env::args_os().skip(1);
    let Some(compiler) = input.next() else {
        return ExitCode::FAILURE;
    };
    let original = input.collect::<Vec<_>>();
    let Some(name) = env::var_os("CARGO_PKG_NAME") else {
        return run(compiler, original);
    };
    let version = env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let mut arguments = Vec::<OsString>::new();
    let mut index = 0;
    while index < original.len() {
        let argument = original[index].to_string_lossy();
        if argument == "-C"
            && original
                .get(index + 1)
                .is_some_and(|next| next.to_string_lossy().starts_with("metadata="))
        {
            index += 2;
        } else if argument.starts_with("-Cmetadata=") {
            index += 1;
        } else {
            arguments.push(original[index].clone());
            index += 1;
        }
    }
    // The locked graph has one version of each crate, so this stays distinct without the checkout URL.
    let target = original
        .windows(2)
        .find(|pair| pair[0] == "--target")
        .map_or_else(
            || "host".into(),
            |pair| pair[1].to_string_lossy().into_owned(),
        );
    arguments.push(
        format!(
            "-Cmetadata=studio:{}:{version}:{target}",
            name.to_string_lossy()
        )
        .into(),
    );
    // `OUT_DIR` contains Cargo's path-dependent hash, which a root-only remap leaves.
    if let Some(output) = env::var_os("OUT_DIR") {
        let mut remap = OsString::from("--remap-path-prefix=");
        remap.push(Path::new(&output));
        remap.push(format!(
            "=/mimir-generated/{}-{version}",
            name.to_string_lossy()
        ));
        arguments.push(remap);
    }
    run(compiler, arguments)
}

fn run(compiler: OsString, arguments: Vec<OsString>) -> ExitCode {
    match Command::new(compiler).args(arguments).status() {
        Ok(status) => ExitCode::from(status.code().unwrap_or(1) as u8),
        Err(error) => {
            eprintln!("production component compiler launch failed: {error}");
            ExitCode::FAILURE
        }
    }
}
