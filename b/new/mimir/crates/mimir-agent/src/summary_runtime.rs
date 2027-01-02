// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

// Provider tokenizers are not exposed, so cap the conservative token-to-character estimate.
const SUMMARY_INPUT_HARD_CAP_CHARS: usize = 24_000;
const SUMMARY_REQUEST_OVERHEAD_TOKENS: u64 = 256;
const LETTERS_PER_TOKEN: u64 = 2;

use mimir_provider::{
    CompletionRequest, CompletionResponse, Provider, ProviderOptions, StreamAccumulator,
    catalog::{CatalogModel, ModelDescriptor, ModelProviderCatalog, NativeProviderFactory},
};
use mimir_types::{MimirError, Result, StreamEvent, Usage};

pub(crate) struct SummaryRuntime {
    runtime: crate::model_runtime::ModelRuntime,
    selection: CatalogModel,
    _registration: Option<mimir_provider::catalog::ProviderRegistration>,
    max_output_tokens: Option<u32>,
    options: ProviderOptions,
    cache_scope_id: String,
    session_id: String,
    workspace: PathBuf,

    usage_recorder: Option<crate::UsageRecorder>,
    /// Set when a request spent its whole output on thinking; no further summary request is sent.
    only_thinks: AtomicBool,
    #[cfg(test)]
    usage_observation_handshake: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
}

#[expect(
    clippy::large_enum_variant,
    reason = "the owned response variant stays inline to avoid an allocation for each message or completion; the larger enum size is intentional"
)]
pub(crate) enum TimedSummaryCompletion {
    Completed(CompletionResponse),
    Failed(crate::CompletionFailure),
    TimedOut(Option<Usage>),
}

impl SummaryRuntime {
    pub(crate) fn new(
        provider: Arc<dyn Provider>,
        model: &str,
        max_output_tokens: Option<u32>,
        options: ProviderOptions,
        cache_scope_id: String,
        session_id: String,
    ) -> Self {
        let provider_id = provider.name().to_string();
        let descriptor = ModelDescriptor {
            id: model.to_string(),
            name: None,
            context_window: Some(provider.context_window(model)),
            context_window_measured: false,
            max_output_tokens,
            capabilities: provider.capabilities(model),
            thinking_level_map: None,
            thinking_toggle: false,
            cache_hints: provider.cache_hint_policy(),
        };
        let catalog = ModelProviderCatalog::new();
        let factory = Arc::new(NativeProviderFactory::from_models(vec![(
            descriptor.clone(),
            provider,
        )]));
        let registration = catalog
            .register_models("native-summary", &provider_id, factory, vec![descriptor])
            .expect("direct summary provider identity and model must be valid");
        let qualified = format!("{provider_id}/{model}");
        let runtime = Self::new_catalog(
            catalog,
            &qualified,
            max_output_tokens,
            options,
            cache_scope_id,
            session_id,
            PathBuf::from("."),
        )
        .expect("newly registered summary model must resolve");
        Self {
            _registration: Some(registration),
            ..runtime
        }
    }

    pub(crate) fn new_catalog(
        catalog: ModelProviderCatalog,
        qualified_model: &str,
        max_output_tokens: Option<u32>,
        options: ProviderOptions,
        cache_scope_id: String,
        session_id: String,
        workspace: PathBuf,
    ) -> Result<Self> {
        let runtime =
            crate::model_runtime::ModelRuntime::new(catalog).pin_primary(qualified_model)?;
        let selection = runtime.resolve(qualified_model)?;
        Ok(Self {
            max_output_tokens: match (
                max_output_tokens.filter(|tokens| *tokens > 0),
                selection
                    .model
                    .max_output_tokens
                    .filter(|tokens| *tokens > 0),
            ) {
                (Some(configured), Some(model)) => Some(configured.min(model)),
                (configured, model) => configured.or(model),
            },
            runtime,
            selection,
            _registration: None,
            options,
            cache_scope_id,
            session_id,
            workspace,
            usage_recorder: None,
            only_thinks: AtomicBool::new(false),
            #[cfg(test)]
            usage_observation_handshake: None,
        })
    }

    pub(crate) fn is_current(&self) -> bool {
        self.runtime.primary_is_current()
    }

    pub(crate) fn input_char_budget(&self, target_output_tokens: u32, input: &str) -> usize {
        self.window_chars(target_output_tokens, input)
            .min(SUMMARY_INPUT_HARD_CAP_CHARS)
    }

    pub(crate) fn window_chars(&self, target_output_tokens: u32, input: &str) -> usize {
        let context_window = self.selection.model.context_window.unwrap_or_default();
        if context_window == 0 {
            return usize::MAX;
        }
        let output_tokens = u64::from(self.bounded_max_tokens(target_output_tokens));
        let input_tokens = context_window
            .saturating_sub(output_tokens)
            .saturating_sub(SUMMARY_REQUEST_OVERHEAD_TOKENS);
        chars_within(input, input_tokens)
    }

    pub(crate) fn bounded_max_tokens(&self, target: u32) -> u32 {
        let reasoning = self.selection.model.capabilities.thinking
            && self.summary_effort() != Some(mimir_provider::registry::ReasoningEffort::Off);
        let requested = if reasoning {
            4096.max(
                self.options
                    .thinking_budget
                    .unwrap_or_default()
                    .saturating_add(target),
            )
        } else {
            target
        };
        let output = self
            .max_output_tokens
            .map_or(requested, |cap| requested.min(cap));
        match self
            .selection
            .model
            .context_window
            .filter(|window| *window > 0)
        {
            Some(window) => output.min(
                u32::try_from(window.saturating_sub(SUMMARY_REQUEST_OVERHEAD_TOKENS))
                    .unwrap_or(u32::MAX),
            ),
            None => output,
        }
    }

    fn summary_effort(&self) -> Option<mimir_provider::registry::ReasoningEffort> {
        use mimir_provider::registry::ReasoningEffort;
        if self.options.reasoning_effort.is_some() {
            return self.options.reasoning_effort;
        }
        let model = &self.selection.model;
        if !model.capabilities.thinking {
            return None;
        }
        if model.thinking_toggle
            || model
                .thinking_level_map
                .as_ref()
                .is_some_and(|map| map.supports_effort(ReasoningEffort::Off))
        {
            return Some(ReasoningEffort::Off);
        }
        None
    }

    fn budget_failure(&self, target: u32) -> Option<crate::CompletionFailure> {
        let allowance = self.bounded_max_tokens(target);
        let thinking = self.selection.model.capabilities.thinking
            && self.summary_effort() != Some(mimir_provider::registry::ReasoningEffort::Off);
        (allowance == 0 || (thinking && self.options.thinking_budget.is_some_and(|budget| budget >= allowance))).then(|| crate::CompletionFailure {
            error: MimirError::Config("summary skipped: configured thinking budget does not fit model output/context allowance".into()),
            usage: None,
        })
    }

    pub(crate) fn provider_name(&self) -> &str {
        &self.selection.provider_id
    }

    pub(crate) fn model(&self) -> &str {
        &self.selection.model.id
    }

    pub(crate) fn with_usage_recorder(mut self, recorder: crate::UsageRecorder) -> Self {
        self.usage_recorder = Some(recorder);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_usage_observation_handshake(
        mut self,
        observed: Arc<tokio::sync::Notify>,
        resume: Arc<tokio::sync::Notify>,
    ) -> Self {
        self.usage_observation_handshake = Some((observed, resume));
        self
    }

    pub(crate) async fn record_usage(
        &self,
        source: mimir_memory::UsageSource,
        usage: &mimir_types::Usage,
    ) -> Result<()> {
        let Some(recorder) = &self.usage_recorder else {
            return Ok(());
        };
        recorder
            .record(source, self.provider_name(), self.model(), usage)
            .await
    }

    pub(crate) async fn complete_recorded(
        &self,
        source: mimir_memory::UsageSource,
        request: CompletionRequest,
    ) -> Result<CompletionResponse> {
        let attempt = self.complete(request).await;
        let Some(recorder) = &self.usage_recorder else {
            return attempt.map_err(|failure| failure.error);
        };
        recorder
            .finalize(
                source,
                self.provider_name(),
                self.model(),
                attempt,
                |response| &response.usage,
            )
            .await
    }

    #[expect(
        clippy::result_large_err,
        reason = "completion failures retain typed provider diagnostics and observed usage"
    )]
    pub(crate) async fn complete(
        &self,
        request: CompletionRequest,
    ) -> std::result::Result<CompletionResponse, crate::CompletionFailure> {
        if let Some(failure) = self.budget_failure(request.max_tokens) {
            return Err(failure);
        }
        let request = self.prepare_request(request);
        let context = self.invocation_context(None);
        let stream = self
            .runtime
            .complete_exact(&self.selection, request, context)
            .await
            .map_err(|error| crate::CompletionFailure { error, usage: None })?;
        collect_stream(stream).await
    }

    pub(crate) async fn complete_with_timeout(
        &self,
        request: CompletionRequest,
        timeout: Duration,
        cancellation: impl std::future::Future<Output = ()>,
    ) -> TimedSummaryCompletion {
        if let Some(failure) = self.budget_failure(request.max_tokens) {
            return TimedSummaryCompletion::Failed(failure);
        }
        if self.only_thinks.load(Ordering::Relaxed) {
            return TimedSummaryCompletion::Failed(crate::CompletionFailure {
                error: MimirError::Config(
                    "summary skipped: an earlier one held only a thought".into(),
                ),
                usage: None,
            });
        }
        let deadline = tokio::time::Instant::now() + timeout;
        tokio::pin!(cancellation);
        let request = self.prepare_request(request);
        let opening = tokio::time::timeout_at(
            deadline,
            self.runtime.complete_exact(
                &self.selection,
                request,
                self.invocation_context(Some(deadline)),
            ),
        );
        let mut stream = match tokio::select! {
            biased;
            result = opening => result,
            () = &mut cancellation => return TimedSummaryCompletion::Failed(crate::CompletionFailure { error: MimirError::Cancelled, usage: None }),
        } {
            Err(_) => return TimedSummaryCompletion::TimedOut(None),
            Ok(Err(error)) => {
                return TimedSummaryCompletion::Failed(crate::CompletionFailure {
                    error,
                    usage: None,
                });
            }
            Ok(Ok(stream)) => stream,
        };
        let mut accumulator = StreamAccumulator::new();
        let mut usage_observed = false;
        let (mut thought, mut answer) = (false, false);
        loop {
            let event = tokio::select! {
                biased;
                event = stream.recv() => event,
                () = &mut cancellation => return settle_interrupted_summary(&mut stream, &accumulator, usage_observed, false).await,
                () = tokio::time::sleep_until(deadline) => {
                    self.only_thinks.fetch_or(thought && !answer, Ordering::Relaxed);
                    return settle_interrupted_summary(&mut stream, &accumulator, usage_observed, true).await;
                }
            };
            let Some(event) = event else {
                break;
            };
            let reports_usage = matches!(event, StreamEvent::MessageDelta { usage: Some(_), .. });
            if reports_usage {
                usage_observed = true;
            }
            if let StreamEvent::Error { failure } = &event {
                stream.cancel();
                let _ = stream.finish().await;
                return TimedSummaryCompletion::Failed(crate::CompletionFailure {
                    error: MimirError::ProviderStream {
                        failure: failure.clone(),
                    },
                    usage: usage_observed.then(|| accumulator.usage().clone()),
                });
            }
            thought |= matches!(event, StreamEvent::ThinkingDelta { .. });
            answer |=
                matches!(&event, StreamEvent::TextDelta { text, .. } if !text.trim().is_empty());
            accumulator.process_event(event);
            #[cfg(test)]
            if reports_usage && let Some((observed, resume)) = &self.usage_observation_handshake {
                observed.notify_one();
                resume.notified().await;
            }
        }
        self.only_thinks
            .fetch_or(thought && !answer, Ordering::Relaxed);
        let outcome = tokio::select! {
            biased;
            outcome = stream.finish() => outcome,
            () = &mut cancellation => return settle_interrupted_summary(&mut stream, &accumulator, usage_observed, false).await,
            () = tokio::time::sleep_until(deadline) => return settle_interrupted_summary(&mut stream, &accumulator, usage_observed, true).await,
        };
        let failure_usage = outcome
            .usage
            .clone()
            .or_else(|| usage_observed.then(|| accumulator.usage().clone()));
        match accumulator
            .into_response()
            .and_then(|response| outcome.apply(response))
        {
            Ok(response) => TimedSummaryCompletion::Completed(response),
            Err(error) => TimedSummaryCompletion::Failed(crate::CompletionFailure {
                error,
                usage: failure_usage,
            }),
        }
    }

    fn prepare_request(&self, mut request: CompletionRequest) -> CompletionRequest {
        request.model.clone_from(&self.selection.id);
        request.max_tokens = self.bounded_max_tokens(request.max_tokens);
        request.options.reasoning_effort = self.summary_effort();
        request.options.thinking_budget =
            if self.summary_effort() == Some(mimir_provider::registry::ReasoningEffort::Off) {
                None
            } else {
                self.options.thinking_budget
            };
        let stable_hash = crate::cache_affinity::shape_hash(
            request.instructions.stable.as_deref().unwrap_or_default(),
        );
        let tool_hash = crate::cache_affinity::shape_hash(
            &serde_json::to_string(&request.tools).unwrap_or_default(),
        );
        let policy = self.selection.model.cache_hints;
        request.options.cache_affinity = crate::cache_affinity::for_request(
            crate::cache_affinity::CacheIdentity {
                scope_id: &self.cache_scope_id,
                session_id: &self.session_id,
                provider_id: &self.selection.provider_id,
                model: &self.selection.model.id,
                lane: "summary",
                stable_prompt_hash: &stable_hash,
                tool_schema_hash: &tool_hash,
            },
            policy,
        );
        request.options.prompt_cache_breakpoint = policy.prompt_cache_breakpoint;
        request.options.local_cache_prompt = policy.local_cache_prompt;
        request
    }

    fn invocation_context(
        &self,
        deadline: Option<tokio::time::Instant>,
    ) -> mimir_provider::catalog::InvocationContext {
        mimir_provider::catalog::InvocationContext {
            workspace: self.workspace.clone(),
            workspace_id: self.workspace.display().to_string(),
            session_id: Some(self.session_id.clone()),
            conversation_revision: None,
            operation_id: uuid::Uuid::new_v4().to_string(),
            deadline,
            cancellation: tokio_util::sync::CancellationToken::new(),
        }
    }
}

/// A digit or sign counts as a whole token, so logs fit fewer characters than prose.
fn chars_within(input: &str, tokens: u64) -> usize {
    let budget = tokens.saturating_mul(LETTERS_PER_TOKEN);
    let mut used = 0_u64;
    for (count, character) in input.chars().enumerate() {
        used += if character.is_ascii_alphabetic() || character == ' ' {
            1
        } else {
            LETTERS_PER_TOKEN
        };
        if used > budget {
            return count;
        }
    }
    usize::try_from(budget).unwrap_or(usize::MAX)
}

/// Retain usage observed before interruption and await the transport's cleanup.
async fn settle_interrupted_summary(
    stream: &mut mimir_provider::CompletionStream,
    accumulator: &StreamAccumulator,
    usage_observed: bool,
    timed_out: bool,
) -> TimedSummaryCompletion {
    stream.cancel();
    let outcome = stream.finish().await;
    let usage = outcome
        .usage
        .or_else(|| usage_observed.then(|| accumulator.usage().clone()))
        .map(|mut usage| {
            usage.total_tokens = usage.total();
            usage
        });
    if timed_out {
        TimedSummaryCompletion::TimedOut(usage)
    } else {
        TimedSummaryCompletion::Failed(crate::CompletionFailure {
            error: MimirError::Cancelled,
            usage,
        })
    }
}

#[expect(
    clippy::result_large_err,
    reason = "completion failures retain typed provider diagnostics and observed usage"
)]
async fn collect_stream(
    mut stream: mimir_provider::CompletionStream,
) -> std::result::Result<CompletionResponse, crate::CompletionFailure> {
    let mut observed_usage = None;
    let mut accumulator = StreamAccumulator::new();
    while let Some(event) = stream.recv().await {
        let reports_usage = matches!(event, StreamEvent::MessageDelta { usage: Some(_), .. });
        if let StreamEvent::Error { failure } = &event {
            return Err(crate::CompletionFailure {
                error: MimirError::ProviderStream {
                    failure: failure.clone(),
                },
                usage: observed_usage,
            });
        }
        accumulator.process_event(event);
        if reports_usage {
            observed_usage = Some(accumulator.usage().clone());
        }
    }
    let outcome = stream.finish().await;
    let failure_usage = outcome.usage.clone().or(observed_usage);
    accumulator
        .into_response()
        .and_then(|response| outcome.apply(response))
        .map_err(|error| crate::CompletionFailure {
            error,
            usage: failure_usage,
        })
}
