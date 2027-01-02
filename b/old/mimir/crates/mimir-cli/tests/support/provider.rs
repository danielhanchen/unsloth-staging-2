// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Anything but a chat completion request, including local port probes, gets a 404.

#![allow(
    dead_code,
    reason = "each integration-test crate uses a different subset of this shared provider"
)]

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::JoinHandle,
    time::Duration,
};

use serde_json::{Value, json};

const IO_DEADLINE: Duration = Duration::from_secs(30);

pub(crate) struct ProviderRequest {
    pub(crate) body: Value,
    response: Sender<ProviderResponse>,
}

struct ProviderResponse {
    status: &'static str,
    content_type: &'static str,
    body: ProviderBody,
}

enum ProviderBody {
    Complete(String),
    Streaming(Receiver<String>),
}

impl ProviderRequest {
    pub(crate) fn reply(self, status: &'static str, content_type: &'static str, body: &str) {
        self.response
            .send(ProviderResponse {
                status,
                content_type,
                body: ProviderBody::Complete(body.to_string()),
            })
            .expect("provider request is still active");
    }

    pub(crate) fn respond(self, body: &str) {
        self.reply("200 OK", "text/event-stream", body);
    }

    /// Dropping the sender closes the response.
    pub(crate) fn begin_stream(self) -> Sender<String> {
        let (send, receive) = mpsc::channel();
        self.response
            .send(ProviderResponse {
                status: "200 OK",
                content_type: "text/event-stream",
                body: ProviderBody::Streaming(receive),
            })
            .expect("provider request is still active");
        send
    }

    pub(crate) fn text(self, text: &str) {
        self.respond(&text_completion(text));
    }

    pub(crate) fn tool(self, id: &str, name: &str, arguments: &Value) {
        assert!(
            self.body["tools"]
                .as_array()
                .is_some_and(|tools| tools.iter().any(|tool| tool["function"]["name"] == name)),
            "tool {name:?} is not advertised: {}",
            self.body
        );
        self.respond(&tool_completion(id, name, arguments.clone()));
    }
}

pub(crate) struct ProviderServer {
    address: String,
    requests: Receiver<ProviderRequest>,
    stop: Arc<AtomicBool>,
    task: Option<JoinHandle<()>>,
}

impl ProviderServer {
    pub(crate) fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind local provider");
        let address = format!("http://{}/v1", listener.local_addr().unwrap());
        listener
            .set_nonblocking(true)
            .expect("make provider listener nonblocking");
        let stop = Arc::new(AtomicBool::new(false));
        let task_stop = Arc::clone(&stop);
        let (send, requests) = mpsc::channel();
        let task = std::thread::spawn(move || {
            while !task_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let send = send.clone();
                        std::thread::spawn(move || serve_provider_connection(stream, &send));
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => panic!("accept provider connection: {error}"),
                }
            }
        });
        Self {
            address,
            requests,
            stop,
            task: Some(task),
        }
    }

    pub(crate) fn base_url(&self) -> &str {
        &self.address
    }

    pub(crate) fn request(&self) -> ProviderRequest {
        self.requests
            .recv_timeout(IO_DEADLINE)
            .expect("provider request deadline")
    }

    pub(crate) fn assert_no_request(&self) {
        assert!(
            matches!(
                self.requests.recv_timeout(Duration::from_millis(250)),
                Err(RecvTimeoutError::Timeout)
            ),
            "command unexpectedly reached the provider"
        );
    }
}

impl Drop for ProviderServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.task
            .take()
            .expect("provider listener task")
            .join()
            .expect("join provider listener");
    }
}

fn serve_provider_connection(mut stream: TcpStream, requests: &Sender<ProviderRequest>) {
    stream
        .set_read_timeout(Some(IO_DEADLINE))
        .expect("set provider read deadline");
    let Some((path, body)) = read_http_request(&mut stream) else {
        return;
    };
    if !path.ends_with("/chat/completions") {
        write_http_response(&mut stream, "404 Not Found", "text/plain", "not found");
        return;
    }
    let body = serde_json::from_slice(&body).expect("provider request JSON");
    let (send, receive) = mpsc::channel();
    requests
        .send(ProviderRequest {
            body,
            response: send,
        })
        .expect("provider fixture receiver");
    let response = receive
        .recv_timeout(IO_DEADLINE)
        .expect("test must answer provider request before deadline");
    match response.body {
        ProviderBody::Complete(body) => {
            write_http_response(&mut stream, response.status, response.content_type, &body);
        }
        ProviderBody::Streaming(chunks) => {
            stream.set_write_timeout(Some(IO_DEADLINE)).unwrap();
            if write!(
                stream,
                "HTTP/1.1 {}\r\nContent-Type: {}\r\nConnection: close\r\n\r\n",
                response.status, response.content_type
            )
            .is_err()
            {
                return;
            }
            while let Ok(chunk) = chunks.recv_timeout(IO_DEADLINE) {
                if stream
                    .write_all(chunk.as_bytes())
                    .and_then(|()| stream.flush())
                    .is_err()
                {
                    break;
                }
            }
        }
    }
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, Vec<u8>)> {
    const MAX_REQUEST: usize = 4 * 1024 * 1024;
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 8192];
    let header_end = loop {
        let read = match stream.read(&mut buffer) {
            Ok(0) => return None,
            Ok(read) => read,
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return None;
            }
            Err(error) => panic!("read provider request: {error}"),
        };
        bytes.extend_from_slice(&buffer[..read]);
        assert!(
            bytes.len() <= MAX_REQUEST,
            "provider request exceeded limit"
        );
        if let Some(index) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
            break index + 4;
        }
    };
    let headers = std::str::from_utf8(&bytes[..header_end]).expect("provider request headers");
    let path = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .expect("provider request target")
        .to_string();
    let content_length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().expect("content length"))
        })
        .unwrap_or(0);
    assert!(header_end + content_length <= MAX_REQUEST);
    while bytes.len() < header_end + content_length {
        let read = stream
            .read(&mut buffer)
            .expect("read provider request body");
        assert!(read > 0, "provider connection closed before complete body");
        bytes.extend_from_slice(&buffer[..read]);
    }
    Some((
        path,
        bytes[header_end..header_end + content_length].to_vec(),
    ))
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.flush();
}

pub(crate) fn text_completion(text: &str) -> String {
    format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        json!({"choices":[{"delta":{"content":text},"finish_reason":null}]}),
        json!({"choices":[{"delta":{},"finish_reason":"stop"}]})
    )
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
)]
pub(crate) fn tool_completion(id: &str, name: &str, arguments: Value) -> String {
    format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":name,"arguments":arguments.to_string()}}]},"finish_reason":"tool_calls"}]})
    )
}
