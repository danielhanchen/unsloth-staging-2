// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::same_length_and_capacity,
    reason = "generated canonical ABI buffer reconstruction"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            import mimir:host/process@2.0.0;
            export run: interface {
                use mimir:plugin-core/plugin-runtime@3.0.0.{call-context};
                run: async func(context: borrow<call-context>) -> result<string, string>;
            }
        }"#,
    world: "fixture",
    generate_all,
});
use mimir::{host::process, plugin_core::plugin_runtime as runtime};
struct ProcessGuest;

fn start(
    context: &runtime::CallContext,
    script: &str,
    stdin: Option<wit_bindgen::StreamReader<u8>>,
) -> Result<process::Running, String> {
    process::start(
        context,
        &process::StartOptions {
            program: "/bin/sh".into(),
            arguments: vec!["-c".into(), script.into()],
            working_directory: None,
            environment: vec![process::EnvironmentVariable {
                name: "MIMIR_PROCESS_TEST_OVERRIDE".into(),
                value: "child".into(),
            }],
        },
        stdin,
    )
    .map_err(|error| format!("{error:?}"))
}
async fn drain(mut output: process::Output) -> Vec<u8> {
    let mut bytes = Vec::new();
    loop {
        let (status, chunk) = output.data.read(Vec::with_capacity(8192)).await;
        bytes.extend(chunk);
        if matches!(status, wit_bindgen::StreamResult::Dropped) {
            break;
        }
    }
    output.completion.await.unwrap();
    bytes
}
impl exports::run::Guest for ProcessGuest {
    #[expect(
        clippy::too_many_lines,
        reason = "the guest exercises independent process contract scenarios through one exported entry point"
    )]
    async fn run(context: &runtime::CallContext) -> Result<String, String> {
        match runtime::configuration().as_str() {
            "io" | "large" => {
                let large = runtime::configuration() == "large";
                let bytes = if large {
                    (0..768 * 1024)
                        .map(|i| u8::try_from(i % 251).unwrap())
                        .collect()
                } else {
                    b"contract\n".to_vec()
                };
                let expected = bytes.clone();
                let (mut writer, reader) = wit_stream::new();
                let process = start(
                    context,
                    if large {
                        "exec cat"
                    } else {
                        "read line; printf 'guest:%s' \"$line\"; printf 'diagnostic' >&2"
                    },
                    Some(reader),
                )?;
                let (remaining, stdout, stderr, status) = futures::join!(
                    async {
                        let remaining = writer.write_all(bytes).await;
                        drop(writer);
                        remaining
                    },
                    drain(process.stdout),
                    drain(process.stderr),
                    async { process.completion.await }
                );
                assert!(remaining.is_empty());
                process.stdin_completion.await.unwrap();
                assert!(status.unwrap().success);
                if large {
                    assert_eq!(stdout, expected);
                } else {
                    assert_eq!(stdout, b"guest:contract");
                    assert_eq!(stderr, b"diagnostic");
                }
            }
            "output" => {
                let process = start(context, "yes x | head -c 700000", None)?;
                let (stdout, stderr, status) =
                    futures::join!(drain(process.stdout), drain(process.stderr), async {
                        process.completion.await
                    });
                assert_eq!(stdout.len(), 700_000);
                assert!(stderr.is_empty());
                assert!(status.unwrap().success);
            }
            "cwd" | "env" | "session" => {
                let process = start(
                    context,
                    match runtime::configuration().as_str() {
                        "cwd" => "pwd",
                        "env" => {
                            "printf '%s:%s' \"$MIMIR_PROCESS_TEST_INHERITED\" \"$MIMIR_PROCESS_TEST_OVERRIDE\""
                        }
                        _ => {
                            "read pid comm state ppid group session rest < /proc/$$/stat; printf '%s' \"$((session == $$))\""
                        }
                    },
                    None,
                )?;
                let (stdout, _, status) =
                    futures::join!(drain(process.stdout), drain(process.stderr), async {
                        process.completion.await
                    });
                assert!(status.unwrap().success);
                process.child.cancel().await.unwrap();
                process.child.cancel().await.unwrap();
                return String::from_utf8(stdout).map_err(|error| error.to_string());
            }
            "cancel" | "deadline" => {
                let (mut writer, reader) = wit_stream::new();
                let process = start(context, "echo $$ > child.pid; exec sleep 60", Some(reader))?;
                let (remaining, status) =
                    futures::join!(writer.write_all(vec![0; 768 * 1024]), async {
                        process.completion.await
                    });
                assert!(
                    !remaining.is_empty(),
                    "a blocked stdin write must stop on cancellation"
                );
                if runtime::configuration() == "deadline" {
                    assert!(matches!(status, Err(process::ProcessError::Deadline)));
                } else {
                    assert!(matches!(status, Err(process::ProcessError::Cancelled)));
                }
                assert!(process.stdin_completion.await.is_err());
            }
            "drop" => {
                let mut process = start(
                    context,
                    "sleep 60 & echo $! > descendant.pid; echo ready; wait",
                    None,
                )?;
                assert!(
                    !process
                        .stdout
                        .data
                        .read(Vec::with_capacity(64))
                        .await
                        .1
                        .is_empty()
                );
                drop(process.child);
                assert!(matches!(
                    process.completion.await,
                    Err(process::ProcessError::Cancelled)
                ));
            }
            "limit" => {
                let Err(error) = start(context, "touch started", None) else {
                    panic!("spawn must reject before launching");
                };
                assert!(error.contains("LimitExhausted"));
            }
            _ => return Err("unknown process fixture scenario".into()),
        }
        Ok("process:complete".into())
    }
}
export!(ProcessGuest);
