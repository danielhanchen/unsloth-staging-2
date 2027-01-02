// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{net::SocketAddr, time::Duration};

use tokio::net::{TcpListener, TcpStream};

/// Drops local port probes.
///
/// # Panics
///
/// Panics when the listener fails or no request arrives within 30 seconds, so a client that never sends fails its test instead of hanging it.
pub async fn accept_request(listener: &TcpListener) -> (TcpStream, SocketAddr) {
    let mut pending = tokio::task::JoinSet::new();
    let accept = async {
        loop {
            tokio::select! {
                accepted = listener.accept() => {
                    let (stream, address) = accepted.expect("accept connection");
                    pending.spawn(async move {
                        (!is_probe(&stream).await).then_some((stream, address))
                    });
                }
                Some(classified) = pending.join_next() => {
                    if let Some(request) = classified.expect("classify connection") {
                        return request;
                    }
                }
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(30), accept)
        .await
        .expect("no request arrived within 30 seconds")
}

async fn is_probe(stream: &TcpStream) -> bool {
    let mut head = [0; 4];
    let peek = async {
        loop {
            match stream.peek(&mut head).await {
                Ok(0) | Err(_) => return true,
                Ok(read) if read >= 4 || !b"HEAD".starts_with(&head[..read]) => {
                    return &head == b"HEAD";
                }
                Ok(_) => tokio::time::sleep(Duration::from_millis(5)).await,
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(5), peek)
        .await
        .unwrap_or(true)
}
