//! Asks the running Studio about a command. Loading its checks in a new process would take seconds each time.

use serde::Deserialize;

pub struct Studio {
    host: String,
    key: String,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Decision {
    Run,
    Ask,
    Refuse,
}

#[derive(Debug, Deserialize)]
pub struct Answer {
    pub decision: Decision,
    pub reason: Option<String>,
    /// Whether this computer has a sandbox, which every mode but Full access then has to use.
    pub sandbox: bool,
}

impl Studio {
    pub fn from_host() -> Option<Self> {
        Some(Self {
            host: std::env::var("UNSLOTH_CODING_TERMINAL_HOST").ok()?,
            key: std::env::var("UNSLOTH_CODING_TERMINAL_KEY").ok()?,
        })
    }

    pub async fn check(&self, mode: &str, command: &str, cwd: &str) -> Result<Answer, String> {
        let request = serde_json::json!({"mode": mode, "command": command, "cwd": cwd});
        let (status, body) = self.post(request.to_string().into_bytes()).await?;
        if status != 200 {
            return Err(format!("Studio answered with status {status}."));
        }
        serde_json::from_slice(&body).map_err(|error| error.to_string())
    }

    #[cfg(target_os = "wasi")]
    async fn post(&self, body: Vec<u8>) -> Result<(u16, Vec<u8>), String> {
        use wasip3::{
            http::{
                client,
                types::{Fields, Method, Request, Response, Scheme},
            },
            wit_future, wit_stream,
        };

        let headers = Fields::from_list(&[
            ("content-type".into(), b"application/json".to_vec()),
            (
                "authorization".into(),
                format!("Bearer {}", self.key).into_bytes(),
            ),
        ])
        .map_err(|error| format!("{error:?}"))?;
        let (mut writer, contents) = wit_stream::new();
        let (trailers, no_trailers) = wit_future::new(|| Ok(None));
        let (request, _sent) = Request::new(headers, Some(contents), no_trailers, None);
        request
            .set_method(&Method::Post)
            .and_then(|()| request.set_scheme(Some(&Scheme::Http)))
            .and_then(|()| request.set_authority(Some(&self.host)))
            .and_then(|()| request.set_path_with_query(Some("/api/coding/terminal/check")))
            .map_err(|()| "Studio's address is invalid.")?;
        let (response, ()) = futures::join!(client::send(request), async {
            writer.write_all(body).await;
            drop(writer);
            drop(trailers);
        });
        let response = response.map_err(|error| format!("{error:?}"))?;
        let status = response.get_status_code();
        let (_done, read) = wit_future::new(|| Ok(()));
        let (contents, _trailers) = Response::consume_body(response, read);
        Ok((status, contents.collect().await))
    }

    #[cfg(not(target_os = "wasi"))]
    async fn post(&self, _: Vec<u8>) -> Result<(u16, Vec<u8>), String> {
        let Self { host, key: _ } = self;
        Err(format!("{host} is reachable only from the plugin."))
    }
}
