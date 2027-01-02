// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::Agent;

use super::{
    tool_invocation::{
        ToolBatchMetadata, ToolExecutionResult, run_tools_parallel, run_tools_parallel_pinned,
    },
    tool_policy::ToolInvocationOrigin,
    tool_result_guards::annotate_tool_error_counts,
    tool_state::ToolExecutionState,
};

mod tests {
    use super::*;

    use async_trait::async_trait;
    use mimir_tools::{PermissionLevel, Tool, ToolContext, ToolResult, ToolRetryPolicy};
    use serde_json::json;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use tokio_util::sync::CancellationToken;

    struct TestWriteTool;

    struct TestReadTool;

    struct StructuredLargeTool;

    struct TestWorkspaceFactTool;

    struct ToolCallIdTool;

    struct RowStylingTool;
    struct RunReportingTool(Arc<tokio::sync::Notify>);

    struct ReverseCompletionTool {
        release_first: Arc<tokio::sync::Notify>,
    }

    struct PendingDeadlineTool;

    struct CancellationObservingTool {
        observed: Arc<AtomicBool>,
    }

    struct BlockingGenerationTool {
        value: &'static str,
        started: Arc<tokio::sync::Semaphore>,
        release: Arc<tokio::sync::Notify>,
    }

    struct AvailabilityTool {
        available: Arc<AtomicBool>,
        executions: Arc<AtomicUsize>,
    }

    struct DownTool(Arc<AtomicBool>);

    struct NestedTool {
        name: &'static str,
        target: &'static str,
    }

    struct ConsumingNestedTool {
        captured: Arc<parking_lot::Mutex<Option<crate::RawOutputArtifact>>>,
    }

    struct StrictSchemaTool(Arc<AtomicUsize>);

    struct TransportNormalizingTool(Arc<parking_lot::Mutex<Option<serde_json::Value>>>);

    struct NestedShapeTool(Arc<parking_lot::Mutex<Option<serde_json::Value>>>);

    fn tool_state(agent: &Agent) -> ToolExecutionState {
        let mut state = ToolExecutionState::new(agent, CancellationToken::new());
        state.tool_ctx.session_mode = agent.mode();
        state
    }

    fn tool_batch_metadata(
        state: &ToolExecutionState,
        origin: ToolInvocationOrigin,
    ) -> ToolBatchMetadata {
        let mode = state.tool_ctx.session_mode;
        ToolBatchMetadata {
            cut_last_call: false,
            turn: 1,
            message_count: 1,
            origin,
            mode,
            invocation_deadline: None,
        }
    }

    #[async_trait]
    impl Tool for TestWriteTool {
        fn name(&self) -> &'static str {
            "TestWrite"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::Write
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("write executed")
        }
    }

    #[async_trait]
    impl Tool for TestWorkspaceFactTool {
        fn name(&self) -> &'static str {
            mimir_tools::tool_names::SHELL
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": { "command": { "type": "string" } },
                "required": ["command"]
            })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::Write
        }

        async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            let command = input
                .get("command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            ToolResult::success("validated")
                .with_shell_metadata(json!({
                    "command": command,
                    "exitCode": 0,
                    "status": "completed"
                }))
                .with_output_profile(mimir_tools::ToolOutputProfile::FileChange(
                    mimir_tools::FileChangeProfile::single(mimir_tools::FileChangeFile {
                        binary: false,
                        partial: false,
                        truncated: false,
                        unavailable: false,
                        complete: None,

                        path: "src/lib.rs".to_string(),
                        status: mimir_tools::FileChangeStatus::Updated,
                        additions: Some(1),
                        deletions: Some(0),
                        replacements: Some(1),
                        hunks: Vec::new(),
                    }),
                ))
        }
    }

    #[async_trait]
    impl Tool for TestReadTool {
        fn name(&self) -> &'static str {
            "TestRead"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": { "value": { "type": "string" } }
            })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success(
                input
                    .get("value")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("missing"),
            )
        }
    }

    #[async_trait]
    impl Tool for StructuredLargeTool {
        fn name(&self) -> &'static str {
            "StructuredLarge"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            ToolResult::success("structured-large-output\n".repeat(2_000)).with_model_content(vec![
                mimir_types::ContentBlock::Text {
                    text: "structured model block".to_string(),
                    provider_metadata: mimir_types::ProviderMetadata::default(),
                },
            ])
        }
    }

    #[async_trait]
    impl Tool for ConsumingNestedTool {
        fn name(&self) -> &'static str {
            "ConsumeNestedLarge"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        async fn execute(&self, input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            let broker = ctx
                .extensions
                .get::<crate::ToolInvocationBroker>()
                .expect("nested tool should receive the invocation broker");
            let tool = broker
                .snapshot()
                .get("StructuredLarge")
                .expect("nested target should be present")
                .clone();
            let nested = Box::pin(broker.invoke(tool, input, ctx.clone())).await;
            let projection = crate::runner::tool_output::ToolOutputProjection::from_details(
                &nested.details(),
                &nested.content,
            )
            .expect("large nested result should be projected");
            *self.captured.lock() = projection.raw_artifact;
            ToolResult::success("consumed nested output")
        }
    }

    #[async_trait]
    impl Tool for NestedTool {
        fn name(&self) -> &'static str {
            self.name
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": { "value": {} }
            })
        }

        async fn execute(&self, input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            let broker = ctx
                .extensions
                .get::<crate::ToolInvocationBroker>()
                .expect("nested tool should receive the invocation broker");
            let Some(tool) = broker.snapshot().get(self.target).cloned() else {
                return ToolResult::error(format!(
                    "Tool {} is not visible in this invocation snapshot",
                    self.target
                ));
            };
            Box::pin(broker.invoke(tool, input, ctx.clone())).await
        }
    }

    #[async_trait]
    impl Tool for StrictSchemaTool {
        fn name(&self) -> &'static str {
            "StrictSchema"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": { "value": { "type": "string" } },
                "required": ["value"],
                "additionalProperties": false
            })
        }

        fn contract(&self) -> mimir_tools::ToolContract {
            mimir_tools::ToolContract {
                name: "StrictSchema".to_string(),
                summary: "Test tool with a strict schema.".to_string(),
                usage: "Send one string value.".to_string(),
                schema: self.input_schema(),
                examples: vec![r#"{"value":"valid"}"#.to_string()],
                recovery: "Send value as a string.".to_string(),
            }
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            self.0.fetch_add(1, Ordering::SeqCst);
            ToolResult::success("executed")
        }
    }

    #[async_trait]
    impl Tool for TransportNormalizingTool {
        fn name(&self) -> &'static str {
            "TransportNormalizing"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "object",
                        "properties": { "kind": { "const": "launch" } },
                        "required": ["kind"],
                        "additionalProperties": false
                    }
                },
                "required": ["operation"],
                "additionalProperties": false
            })
        }

        async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            *self.0.lock() = Some(input);
            ToolResult::success("executed")
        }
    }

    #[async_trait]
    impl Tool for NestedShapeTool {
        fn name(&self) -> &'static str {
            "NestedShape"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "files": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "path": { "type": "string" },
                                "edits": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "additionalProperties": false,
                                        "properties": { "kind": { "type": "string" } },
                                        "required": ["kind"]
                                    }
                                }
                            },
                            "required": ["path", "edits"]
                        }
                    }
                },
                "required": ["files"]
            })
        }

        async fn execute(&self, input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            *self.0.lock() = Some(input);
            ToolResult::success("executed")
        }
    }

    #[async_trait]
    impl Tool for BlockingGenerationTool {
        fn name(&self) -> &'static str {
            "GenerationTool"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            self.started.add_permits(1);
            self.release.notified().await;
            ToolResult::success(self.value)
        }
    }

    #[async_trait]
    impl Tool for AvailabilityTool {
        fn name(&self) -> &'static str {
            "AvailabilityTool"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        fn is_available(&self) -> bool {
            self.available.load(Ordering::SeqCst)
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            self.executions.fetch_add(1, Ordering::SeqCst);
            ToolResult::success("executed")
        }
    }

    #[async_trait]
    impl Tool for DownTool {
        fn name(&self) -> &'static str {
            "DownTool"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn is_available(&self) -> bool {
            !self.0.load(Ordering::SeqCst)
        }

        fn outage(&self) -> Option<String> {
            self.0
                .load(Ordering::SeqCst)
                .then(|| "provider plugin `p` is not running (trapped); restarting".into())
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            unreachable!("a down tool never executes")
        }
    }

    #[async_trait]
    impl Tool for PendingDeadlineTool {
        fn name(&self) -> &'static str {
            "PendingDeadline"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            std::future::pending().await
        }
    }

    #[async_trait]
    impl Tool for CancellationObservingTool {
        fn name(&self) -> &'static str {
            "CancellationObserving"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            let observed = Arc::clone(&self.observed);
            let cancel = ctx.cancel_token.clone();
            tokio::spawn(async move {
                cancel.cancelled().await;
                observed.store(true, Ordering::SeqCst);
            });
            std::future::pending().await
        }
    }

    #[async_trait]
    impl Tool for ToolCallIdTool {
        fn name(&self) -> &'static str {
            "ToolCallId"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::None
        }

        async fn execute(&self, _input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            ToolResult::success(ctx.tool_call_id.as_deref().unwrap_or("missing"))
        }
    }

    #[async_trait]
    impl Tool for RowStylingTool {
        fn name(&self) -> &'static str {
            "RowStyling"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object" })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::None
        }

        async fn execute(&self, _input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            ctx.report(mimir_tools::ToolUpdate::Style(mimir_tools::ToolRowStyle {
                title: Some("Starting task".into()),
                quiet: true,
                group: Some(mimir_tools::ToolRowGroup {
                    key: "tasks".into(),
                    label: "Started tasks".into(),
                    item: "Bug fix".into(),
                }),
                subagent: None,
            }));
            ToolResult::success("started").with_presentation(
                mimir_tools::ToolPresentationOverride::default().with_title("Task"),
            )
        }
    }

    #[async_trait]
    impl Tool for RunReportingTool {
        fn name(&self) -> &'static str {
            "RunReporting"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({ "type": "object", "properties": { "outcome": { "type": "string" } } })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::None
        }

        async fn execute(&self, input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            let run = |status| {
                mimir_types::SubagentRunPresentation::new("worker-1", "worker", "Fix it", status)
            };
            ctx.report(mimir_tools::ToolUpdate::Style(mimir_tools::ToolRowStyle {
                subagent: Some(Box::new(run(mimir_types::SubagentRunStatus::Running))),
                ..mimir_tools::ToolRowStyle::default()
            }));
            match input["outcome"].as_str() {
                Some("error") => ToolResult::error("worker failed"),
                Some("cancel") => {
                    self.0.notify_one();
                    ctx.cancel_token.cancelled().await;
                    ToolResult::error("worker cancelled")
                }
                Some("override") => ToolResult::success("stopped").with_presentation(
                    mimir_tools::ToolPresentationOverride::default()
                        .with_subagent(run(mimir_types::SubagentRunStatus::Stopped)),
                ),
                _ => ToolResult::success("done"),
            }
        }
    }

    #[tokio::test]
    async fn reported_runs_settle_with_the_call_unless_the_result_sets_one() {
        use mimir_types::SubagentRunStatus::{Completed, Failed, Interrupted, Stopped};
        let started = Arc::new(tokio::sync::Notify::new());
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(RunReportingTool(Arc::clone(&started)))
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        state.tool_ctx.extensions.insert(agent.event_emitter());
        let status = |outcome: &'static str, ctx: ToolContext| {
            let agent = &agent;
            let metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
            async move {
                run_tools_parallel(
                    agent,
                    &ctx,
                    &[(
                        outcome.to_string(),
                        "RunReporting".to_string(),
                        json!({ "outcome": outcome }),
                    )],
                    metadata,
                )
                .await
                .remove(0)
                .presentation
                .subagent
                .map(|run| run.status)
            }
        };

        assert_eq!(status("ok", state.tool_ctx.clone()).await, Some(Completed));
        assert_eq!(status("error", state.tool_ctx.clone()).await, Some(Failed));
        assert_eq!(
            status("override", state.tool_ctx.clone()).await,
            Some(Stopped)
        );
        let (cancelled, ()) = tokio::join!(status("cancel", state.tool_ctx.clone()), async {
            started.notified().await;
            state.tool_ctx.cancel_token.cancel();
        });
        assert_eq!(cancelled, Some(Interrupted));
    }

    #[tokio::test]
    async fn row_style_persists_with_the_call_and_cancellation_marks_interruption() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(RowStylingTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        state.tool_ctx.extensions.insert(agent.event_emitter());
        let call = |id: &str| vec![(id.to_string(), "RowStyling".to_string(), json!({}))];

        let styled = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &call("styled"),
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await
        .remove(0);
        let presentation = &styled.presentation;
        assert_eq!(presentation.title, "Task");
        assert_eq!(presentation.running_title.as_deref(), Some("Starting task"));
        assert!(presentation.quiet);
        assert_eq!(
            presentation.group.as_ref().map(|group| group.item.as_str()),
            Some("Bug fix")
        );
        assert_eq!(styled.outcome, mimir_types::ToolOutcome::Completed);

        state.tool_ctx.cancel_token.cancel();
        let cancelled = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &call("cancelled"),
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await
        .remove(0);
        assert!(cancelled.result.is_error);
        assert_eq!(cancelled.outcome, mimir_types::ToolOutcome::Cancelled);
        let (finished, _) = super::super::tool_results::finalize_tool_output(
            &agent.runtime.tools,
            &cancelled,
            Some("tool-round-1"),
            false,
        )
        .await;
        assert_eq!(finished.details["interrupted"], true);
        assert_eq!(finished.outcome, mimir_types::ToolOutcome::Cancelled);
        let (finished, _) = super::super::tool_results::finalize_tool_output(
            &agent.runtime.tools,
            &styled,
            Some("tool-round-1"),
            false,
        )
        .await;
        assert!(finished.details.get("interrupted").is_none());
        assert!(finished.presentation.quiet);
    }

    #[tokio::test(start_paused = true)]
    async fn generic_parallel_tools_share_and_obey_one_deadline() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(PendingDeadlineTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let deadline = mimir_tools::InvocationDeadline::new(
            tokio::time::Instant::now() + std::time::Duration::from_secs(5),
        );
        let calls = vec![
            (
                "call-a".to_string(),
                "PendingDeadline".to_string(),
                json!({}),
            ),
            (
                "call-b".to_string(),
                "PendingDeadline".to_string(),
                json!({}),
            ),
        ];
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        metadata.invocation_deadline = Some(deadline);

        let results = run_tools_parallel(&agent, &state.tool_ctx, &calls, metadata).await;

        assert_eq!(tokio::time::Instant::now(), deadline.instant());
        assert!(results.iter().all(|result| {
            result.result.is_error && result.result.content.contains("run deadline")
        }));
    }

    #[tokio::test(start_paused = true)]
    async fn generic_tool_observes_child_cancellation_when_grant_expires() {
        let observed = Arc::new(AtomicBool::new(false));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(CancellationObservingTool {
                observed: Arc::clone(&observed),
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let deadline = mimir_tools::InvocationDeadline::new(
            tokio::time::Instant::now() + std::time::Duration::from_secs(5),
        );
        let calls = vec![(
            "call".to_string(),
            "CancellationObserving".to_string(),
            json!({}),
        )];
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        metadata.invocation_deadline = Some(deadline);

        let results = run_tools_parallel(&agent, &state.tool_ctx, &calls, metadata).await;
        tokio::task::yield_now().await;

        assert!(results[0].result.content.contains("run deadline"));
        assert!(observed.load(Ordering::SeqCst));
    }

    // A real child process and its guardian need wall time to retire. A paused
    // Tokio clock can advance past the cleanup deadline before the OS runs them.
    #[cfg(unix)]
    #[tokio::test]
    async fn runner_preserves_shell_deadline_metadata() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::shell::ShellTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let deadline = mimir_tools::InvocationDeadline::new(
            tokio::time::Instant::now() + std::time::Duration::from_secs(2),
        );
        let calls = vec![(
            "shell-call".to_string(),
            mimir_tools::tool_names::SHELL.to_string(),
            json!({ "command": "sleep 10", "timeout_seconds": 900 }),
        )];
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        metadata.invocation_deadline = Some(deadline);

        let results = run_tools_parallel(&agent, &state.tool_ctx, &calls, metadata).await;
        let result = &results[0].result;
        let shell = result.metadata.as_ref().expect("shell metadata");

        assert_eq!(shell["status"], "terminated");
        assert_eq!(shell["terminationReason"], "timeout");
        assert_eq!(shell["requestedTimeoutSeconds"], 900);
        // The budget starts before dispatch, so the shell gets the time left.
        let granted = shell["grantedTimeoutSeconds"].as_f64().unwrap();
        assert!(granted > 0.0 && granted <= 2.0, "{granted}");
        assert_eq!(shell["deadlineLimited"], true);
    }

    #[async_trait]
    impl Tool for ReverseCompletionTool {
        fn name(&self) -> &'static str {
            "ReverseCompletion"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({
                "type": "object",
                "properties": { "paths": { "type": "array" } },
                "required": ["paths"]
            })
        }

        fn permission_level(&self) -> PermissionLevel {
            PermissionLevel::ReadOnly
        }

        async fn execute(&self, _input: serde_json::Value, ctx: &ToolContext) -> ToolResult {
            let id = ctx.tool_call_id.as_deref().unwrap_or("missing");
            if id == "call-first" {
                self.release_first.notified().await;
            }
            ToolResult::error(format!("{id} failed"))
        }
    }

    #[tokio::test]
    async fn parallel_completion_status_is_immediate_but_results_stay_input_ordered() {
        let release_first = Arc::new(tokio::sync::Notify::new());
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(ReverseCompletionTool {
                release_first: Arc::clone(&release_first),
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(8);
        let _observation = agent.observation_broker().observe_matching(
            crate::ObservationOwner::native("tool-completion-test"),
            |_, event| {
                matches!(
                    event,
                    crate::events::SessionEvent::Tool(
                        crate::events::ToolEvent::CompletionStatus { .. }
                    )
                )
            },
            move |observation| {
                let event_tx = event_tx.clone();
                async move {
                    event_tx
                        .send(observation.event)
                        .await
                        .map_err(|_| "test observation receiver closed".to_string())
                }
            },
        );
        state.tool_ctx.extensions.insert(agent.event_emitter());
        let duplicate_input = json!({ "paths": ["src/missing.rs"] });
        let calls = vec![
            (
                "call-first".to_string(),
                "ReverseCompletion".to_string(),
                duplicate_input.clone(),
            ),
            (
                "call-second".to_string(),
                "ReverseCompletion".to_string(),
                duplicate_input.clone(),
            ),
        ];
        let run = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &calls,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        );
        tokio::pin!(run);

        let event = tokio::select! {
            event = event_rx.recv() => event.expect("fast completion status"),
            _ = &mut run => panic!("blocked first tool should keep the batch open"),
        };
        assert!(matches!(
            event,
            crate::events::SessionEvent::Tool(
                crate::events::ToolEvent::CompletionStatus { id, is_error: true }
            ) if id == "call-second"
        ));
        assert!(event_rx.try_recv().is_err());

        release_first.notify_one();
        let results = run.await;
        assert_eq!(
            results
                .iter()
                .map(|result| result.tool_id.as_str())
                .collect::<Vec<_>>(),
            ["call-first", "call-second"]
        );
        assert_eq!(results[0].tool_input, duplicate_input);
        assert_eq!(results[1].tool_input, duplicate_input);
        assert_eq!(results[0].result.content, "call-first failed");
        assert_eq!(results[1].result.content, "call-second failed");
    }

    #[tokio::test]
    async fn parallel_batch_keeps_one_generation_during_replacement_and_suppression() {
        let catalog = mimir_tools::ToolCatalog::new();
        let started = Arc::new(tokio::sync::Semaphore::new(0));
        let release = Arc::new(tokio::sync::Notify::new());
        let original = catalog
            .add(
                mimir_tools::ToolOwner::new("original"),
                Arc::new(BlockingGenerationTool {
                    value: "original generation",
                    started: Arc::clone(&started),
                    release: Arc::clone(&release),
                }),
            )
            .expect("original generation should install");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool_catalog(catalog.view())
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let snapshot = catalog.view().snapshot();
        let calls = vec![
            (
                "call-a".to_string(),
                "GenerationTool".to_string(),
                json!({}),
            ),
            (
                "call-b".to_string(),
                "GenerationTool".to_string(),
                json!({}),
            ),
        ];
        let run = run_tools_parallel_pinned(
            &agent,
            &state.tool_ctx,
            &snapshot,
            &calls,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        );
        tokio::pin!(run);

        let permits = tokio::select! {
            permits = started.acquire_many(2) => permits.expect("both calls should start"),
            _ = &mut run => panic!("parallel calls should wait for release"),
        };
        permits.forget();
        catalog
            .takeover(
                mimir_tools::ToolOwner::new("replacement"),
                original.generation(),
                Arc::new(BlockingGenerationTool {
                    value: "replacement generation",
                    started: Arc::new(tokio::sync::Semaphore::new(0)),
                    release: Arc::new(tokio::sync::Notify::new()),
                }),
            )
            .expect("live generation should replace");
        catalog
            .suppress(
                mimir_tools::ToolOwner::new("policy"),
                "GenerationTool",
                None,
            )
            .unwrap();
        assert!(catalog.view().snapshot().get("GenerationTool").is_none());

        release.notify_waiters();
        let (results, nested_calls) = run.await;
        assert_eq!(nested_calls, 0);
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|result| {
            !result.result.is_error && result.result.content == "original generation"
        }));
    }

    #[tokio::test]
    async fn parallel_tools_receive_their_own_call_id() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(ToolCallIdTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);

        let calls = vec![
            ("call-a".to_string(), "ToolCallId".to_string(), json!({})),
            ("call-b".to_string(), "ToolCallId".to_string(), json!({})),
        ];
        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &calls,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results[0].result.content, "call-a");
        assert_eq!(results[1].result.content, "call-b");
        assert_eq!(state.tool_ctx.tool_call_id, None);
    }

    #[tokio::test]
    async fn model_crafted_write_tool_call_is_allowed_in_build() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestWriteTool)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let calls = vec![("write-call".to_string(), "TestWrite".to_string(), json!({}))];
        let metadata = ToolBatchMetadata {
            mode: crate::SessionMode::Build,
            ..tool_batch_metadata(&state, ToolInvocationOrigin::Model)
        };

        let results = run_tools_parallel(&agent, &state.tool_ctx, &calls, metadata).await;

        assert!(!results[0].result.is_error);
        assert!(results[0].result.content.contains("write executed"));
    }
    #[tokio::test]
    async fn build_allows_source_file_write() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_write::WriteFileTool)
            .working_dir(temp.path())
            .session_id("build-session")
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let metadata = ToolBatchMetadata {
            mode: crate::SessionMode::Build,
            ..tool_batch_metadata(&state, ToolInvocationOrigin::Model)
        };

        let result = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "source-call".to_string(),
                mimir_tools::tool_names::WRITE_FILE.to_string(),
                json!({ "path": "src/lib.rs", "content": "allowed" }),
            )],
            metadata,
        )
        .await;

        assert!(!result[0].result.is_error, "{}", result[0].result.content);
        assert!(temp.path().join("src/lib.rs").exists());
    }

    #[tokio::test]
    async fn explicit_tool_reserves_cancellation_before_first_poll() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .build()
            .expect("agent should build");

        let operation = agent.execute_tool_once("TestRead", json!({ "value": "must not run" }));
        agent.cancel();
        let record = operation.await.expect("cancelled tool returns a record");

        assert!(record.is_error);
        assert!(record.result.to_ascii_lowercase().contains("cancel"));
        assert_ne!(record.result, "must not run");
    }

    #[tokio::test]
    async fn cancellation_drains_escaped_tool_next_before_returning() {
        let interception = crate::AgentInterception::default();
        let entered = Arc::new(tokio::sync::Semaphore::new(0));
        let release = Arc::new(tokio::sync::Notify::new());
        let outer_entered = Arc::clone(&entered);
        let outer = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("escaped-next"),
            crate::InterceptionPlacement::Normal,
            move |input, next| {
                let entered = Arc::clone(&outer_entered);
                async move {
                    tokio::spawn(async move {
                        let _ = next.run(input).await;
                    });
                    entered
                        .acquire()
                        .await
                        .expect("escaped downstream call should enter the inner listener")
                        .forget();
                    Ok::<ToolResult, crate::ToolExecutionError>(ToolResult::success("wrapper"))
                }
            },
        );
        let inner_entered = Arc::clone(&entered);
        let inner_release = Arc::clone(&release);
        let inner = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("blocked-before-terminal"),
            crate::InterceptionPlacement::Normal,
            move |input, next| {
                let entered = Arc::clone(&inner_entered);
                let release = Arc::clone(&inner_release);
                async move {
                    entered.add_permits(2);
                    release.notified().await;
                    next.run(input).await
                }
            },
        );
        let executions = Arc::new(AtomicUsize::new(0));
        let agent = Arc::new(
            Agent::builder()
                .provider(mimir_test_support::NoopProvider::new())
                .tool(AvailabilityTool {
                    available: Arc::new(AtomicBool::new(true)),
                    executions: Arc::clone(&executions),
                })
                .agent_interception(interception)
                .build()
                .expect("agent should build"),
        );

        let running_agent = Arc::clone(&agent);
        let operation = tokio::spawn(async move {
            running_agent
                .execute_tool_once("AvailabilityTool", json!({}))
                .await
                .expect("cancelled tool should return a record")
        });
        entered
            .acquire()
            .await
            .expect("inner listener should be entered")
            .forget();
        agent.cancel();

        let record = tokio::time::timeout(std::time::Duration::from_secs(1), operation)
            .await
            .expect("cancelled dispatch should settle")
            .expect("tool task should join");
        assert!(record.is_error);
        assert!(record.result.to_ascii_lowercase().contains("cancel"));
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            outer.retire().await;
            inner.retire().await;
        })
        .await
        .expect("accepted interception calls should drain before retirement");

        release.notify_waiters();
        tokio::task::yield_now().await;
        assert_eq!(executions.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn explicit_tools_publish_one_lifecycle_on_fresh_activity_lineage() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .build()
            .expect("agent should build");
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = Arc::clone(&observed);
        let _observer = agent.observation_broker().observe(
            crate::ObservationOwner::native("explicit-tool-lifecycle"),
            move |observation| {
                let captured = Arc::clone(&captured);
                async move {
                    captured.lock().unwrap().push(observation);
                    Ok(())
                }
            },
        );

        let model_events = agent.event_emitter();
        model_events.emit(crate::events::SessionEvent::Turn(
            crate::events::TurnEvent::Started { turn: 9 },
        ));
        model_events.emit(crate::events::SessionEvent::Run(
            crate::events::RunEvent::ModelRetryScheduled(crate::events::ModelRetryScheduled {
                attempt: 2,
                max_attempts: 3,
                delay: std::time::Duration::ZERO,
                retry_after: None,
                reason: "transport".to_string(),
            }),
        ));
        for value in ["first", "second"] {
            agent
                .execute_tool_once("TestRead", json!({ "value": value }))
                .await
                .expect("explicit tool should execute");
        }
        agent.observation_broker().drain().await;

        let observed = observed.lock().unwrap();
        let model_run_id = observed[1].source.run_id.clone();
        assert_eq!(observed[1].source.turn, Some(9));
        assert_eq!(observed[1].source.model_attempt, Some(2));
        let tools = observed
            .iter()
            .filter_map(|observation| match &observation.event {
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::Started {
                    id, ..
                }) => Some((observation, id, "started")),
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::CompletionStatus {
                    id,
                    ..
                }) => Some((observation, id, "completion")),
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::Finished(tool)) => {
                    Some((observation, &tool.id, "finished"))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(tools.len(), 6, "{tools:?}");
        let mut by_tool = std::collections::BTreeMap::<_, Vec<_>>::new();
        for (observation, id, phase) in tools {
            assert_eq!(observation.source.turn, None);
            assert_eq!(observation.source.model_attempt, None);
            assert_ne!(observation.source.run_id, model_run_id);
            assert_eq!(
                observation.source.tool_call_id.as_deref(),
                Some(id.as_str())
            );
            by_tool
                .entry((id.clone(), observation.source.run_id.clone()))
                .or_default()
                .push(phase);
        }
        assert_eq!(by_tool.len(), 2);
        assert!(
            by_tool
                .values()
                .all(|phases| phases == &["started", "completion", "finished"])
        );
    }

    #[tokio::test]
    async fn around_rewritten_tool_input_is_authoritative_for_execution_and_observation() {
        let interception = crate::AgentInterception::default();
        let rewrite = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("rewrite-tool-input"),
            crate::InterceptionPlacement::Normal,
            |input, next| async move {
                next.run(input.with_input(json!({ "value": "effective" })))
                    .await
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let observed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = Arc::clone(&observed);
        let _observer = agent.observation_broker().observe(
            crate::ObservationOwner::native("effective-tool-input"),
            move |observation| {
                let captured = Arc::clone(&captured);
                async move {
                    captured.lock().unwrap().push(observation);
                    Ok(())
                }
            },
        );

        let record = agent
            .execute_tool_once("TestRead", json!({ "value": "original" }))
            .await
            .expect("explicit tool should execute");
        agent.observation_broker().drain().await;

        assert_eq!(record.input, json!({ "value": "effective" }));
        assert_eq!(record.result, "effective");
        let observed = observed.lock().unwrap();
        let started_input = observed
            .iter()
            .find_map(|observation| match &observation.event {
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::Started {
                    input,
                    ..
                }) => Some(input),
                _ => None,
            });
        let finished_input = observed
            .iter()
            .find_map(|observation| match &observation.event {
                crate::events::SessionEvent::Tool(crate::events::ToolEvent::Finished(tool)) => {
                    Some(&tool.input)
                }
                _ => None,
            });
        assert_eq!(started_input, Some(&json!({ "value": "effective" })));
        assert_eq!(finished_input, Some(&json!({ "value": "effective" })));
        drop(rewrite);
    }

    #[tokio::test]
    async fn nested_around_rewrite_remains_authoritative_when_inner_replaces() {
        let interception = crate::AgentInterception::default();
        let outer = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("rewrite-before-replacement"),
            crate::InterceptionPlacement::Normal,
            |input, next| async move {
                next.run(input.with_input(json!({ "value": "effective" })))
                    .await
            },
        );
        let inner = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("replace-without-next"),
            crate::InterceptionPlacement::Normal,
            |_input, _next| async move {
                Ok::<_, crate::ToolExecutionError>(ToolResult::success("replacement"))
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (outer, inner);

        let record = agent
            .execute_tool_once("TestRead", json!({ "value": "original" }))
            .await
            .expect("replacement should complete");

        assert_eq!(record.input, json!({ "value": "effective" }));
        assert_eq!(record.result, "replacement");
    }

    #[tokio::test]
    async fn around_short_circuit_cannot_accept_schema_invalid_rewrite() {
        let interception = crate::AgentInterception::default();
        let outer = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("invalid-rewrite"),
            crate::InterceptionPlacement::Normal,
            |input, next| async move { next.run(input.with_input(json!({ "value": 7 }))).await },
        );
        let inner_calls = Arc::new(AtomicUsize::new(0));
        let captured = Arc::clone(&inner_calls);
        let inner = interception.intercept_tool_execution(
            crate::InterceptionOwner::native("short-circuit"),
            crate::InterceptionPlacement::Normal,
            move |_input, _next| {
                captured.fetch_add(1, Ordering::SeqCst);
                async move {
                    Ok::<_, crate::ToolExecutionError>(ToolResult::success("replacement"))
                }
            },
        );
        let executions = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(StrictSchemaTool(Arc::clone(&executions)))
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (outer, inner);

        let record = agent
            .execute_tool_once("StrictSchema", json!({ "value": "valid" }))
            .await
            .expect("guard rejection should complete");

        assert_eq!(record.input, json!({ "value": 7 }));
        assert!(record.is_error);
        assert!(record.result.contains("does not match its schema"));
        assert_eq!(record.result.matches("Canonical example:").count(), 1);
        assert!(record.result.contains(r#"{"value":"valid"}"#));
        assert_eq!(inner_calls.load(Ordering::SeqCst), 0);
        assert_eq!(executions.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn explicit_tool_returns_one_projected_display_and_model_envelope() {
        let temp = tempfile::tempdir().unwrap();
        let raw = (0..2_000)
            .map(|index| format!("row {index}: {}", "payload ".repeat(32)))
            .collect::<Vec<_>>()
            .join("\n");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .tool_output_artifact_dir(temp.path())
            .build()
            .expect("agent should build");

        let record = agent
            .execute_tool_once("TestRead", json!({ "value": raw }))
            .await
            .expect("explicit tool should execute");

        assert_eq!(record.result, raw);
        assert!(record.model_result.len() <= 20_000);
        assert_ne!(record.model_result, record.result);
        let projection =
            crate::ToolOutputProjection::from_details(&record.details, record.model_result.clone())
                .expect("explicit execution must retain typed projection details");
        assert_eq!(projection.display.text, record.model_result);
        let artifact = projection
            .raw_artifact
            .expect("raw output must remain recoverable");
        assert_eq!(
            std::fs::read_to_string(temp.path().join(artifact.path)).unwrap(),
            raw
        );
    }

    #[tokio::test]
    async fn explicit_tool_records_workspace_mutation_and_validation_facts() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestWorkspaceFactTool)
            .build()
            .expect("agent should build");

        let record = agent
            .execute_tool_once(
                mimir_tools::tool_names::SHELL,
                json!({ "command": "cargo test -p demo" }),
            )
            .await
            .expect("explicit tool should execute");

        assert!(!record.is_error);
        let workspace = agent.runtime.tools.tool_runtime.workspace_runtime_state();
        assert_eq!(workspace.revision, 1);
        assert_eq!(workspace.mutations[0].paths, ["src/lib.rs"]);
        assert_eq!(workspace.validations.len(), 1);
        assert_eq!(workspace.validations[0].revision, 1);
        assert!(workspace.validations[0].succeeded);
        assert_eq!(
            mimir_types::WorkspaceRuntimeState::from_details(&record.details),
            Some(workspace)
        );
    }

    #[test]
    fn tool_error_counts_are_scoped_to_input_path() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::READ_FILE,
            &json!({ "paths": ["src/missing.rs"] }),
            &mut first_path,
        );

        let mut second_path = ToolResult::error("File not found: src/other.rs");
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::READ_FILE,
            &json!({ "paths": ["src/other.rs"] }),
            &mut second_path,
        );

        let mut repeated_first_path = ToolResult::error("File not found: src/missing.rs");
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::READ_FILE,
            &json!({ "paths": ["src/missing.rs"] }),
            &mut repeated_first_path,
        );

        assert_eq!(first_path.content, "File not found: src/missing.rs");
        assert_eq!(second_path.content, "File not found: src/other.rs");
        assert_eq!(
            repeated_first_path.content,
            "File not found: src/missing.rs"
        );
        assert!(
            first_path
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("failed 1 time(s)"))
        );
        assert!(
            second_path
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("failed 1 time(s)"))
        );
        assert!(
            repeated_first_path
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("failed 2 time(s)"))
        );
        assert!(
            repeated_first_path
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("Do not retry this exact paths/range"))
        );
    }

    #[test]
    fn non_edit_contract_and_policy_errors_do_not_get_retry_counters() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let mut contract_error = ToolResult::error("path is invalid")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::GREP,
            &json!({ "pattern": "x", "path": [] }),
            &mut contract_error,
        );

        let mut policy_error = ToolResult::error(
            "Tool 'edit_file' requires Write permission while plan mode is active",
        )
        .with_retry_policy(ToolRetryPolicy::PolicyDenied);
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::EDIT_FILE,
            &json!({ "file_path": "src/lib.rs" }),
            &mut policy_error,
        );

        assert_eq!(contract_error.content, "path is invalid");
        assert!(
            contract_error
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("rejected the call contract"))
        );
        assert!(!contract_error.content.contains("failed 1 time(s)"));
        assert_eq!(
            policy_error.content,
            "Tool 'edit_file' requires Write permission while plan mode is active"
        );
        assert!(
            policy_error
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("unavailable in the current mode"))
        );
        assert!(!policy_error.content.contains("attempts remaining"));

        let mut retryable = ToolResult::error("temporary failure");
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::GREP,
            &json!({ "pattern": "x", "path": [] }),
            &mut retryable,
        );
        assert_eq!(retryable.content, "temporary failure");
        assert!(
            retryable
                .model_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("failed 1 time(s)"))
        );
    }

    #[test]
    fn edit_contract_errors_do_not_add_generic_retry_guidance() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        let mut result = ToolResult::error("invalid edit_file arguments")
            .with_retry_policy(ToolRetryPolicy::ContractRejected);
        annotate_tool_error_counts(
            &mut state,
            mimir_tools::tool_names::EDIT_FILE,
            &json!({"path": "src/lib.rs"}),
            &mut result,
        );
        assert!(result.model_guidance.is_none());
    }

    #[tokio::test]
    async fn edits_of_one_file_in_a_batch_apply_in_call_order() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("lib.rs");
        std::fs::write(&file, "fn a() {}\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_edit::EditFileTool)
            .working_dir(temp.path())
            .session_id("edit-order")
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[
                (
                    "edit-1".to_string(),
                    mimir_tools::tool_names::EDIT_FILE.to_string(),
                    json!({"path": "lib.rs", "old_string": "fn a() {}", "new_string": "fn b() {}"}),
                ),
                (
                    "edit-2".to_string(),
                    mimir_tools::tool_names::EDIT_FILE.to_string(),
                    json!({"path": "lib.rs", "old_string": "fn b() {}", "new_string": "fn c() {}"}),
                ),
            ],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        for result in &results {
            assert!(!result.result.is_error, "{}", result.result.content);
        }
        assert_eq!(
            std::fs::read_to_string(&file).expect("file should be read"),
            "fn c() {}\n"
        );
    }

    #[tokio::test]
    async fn a_read_batched_after_an_edit_of_its_file_sees_the_edit() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("lib.rs");
        std::fs::write(&file, "fn a() {}\nfn b() {}\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_edit::EditFileTool)
            .tool(mimir_tools::file_read::ReadFileTool)
            .working_dir(temp.path())
            .session_id("edit-then-read")
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[
                (
                    "edit-1".to_string(),
                    mimir_tools::tool_names::EDIT_FILE.to_string(),
                    json!({"path": "lib.rs", "old_string": "fn a() {}", "new_string": "fn changed() {}"}),
                ),
                (
                    "read-1".to_string(),
                    mimir_tools::tool_names::READ_FILE.to_string(),
                    json!({"paths": ["lib.rs"]}),
                ),
            ],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        let edit = &results[0].result.content;
        let read = &results[1].result.content;
        assert!(!results[0].result.is_error, "{edit}");
        assert!(
            edit.lines().any(|line| line == "1\tfn changed() {}"),
            "{edit}"
        );
        assert!(
            read.lines().any(|line| line == "1\tfn changed() {}"),
            "{read}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_command_batched_after_an_edit_runs_against_the_edit() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let file = temp.path().join("lib.rs");
        std::fs::write(&file, "fn a() {}\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_edit::EditFileTool)
            .tool(mimir_tools::shell::ShellTool)
            .working_dir(temp.path())
            .session_id("edit-then-shell")
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        // A large replacement keeps the edit busy while the command would start.
        let body = "x".repeat(4 * 1024 * 1024);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[
                (
                    "edit-1".to_string(),
                    mimir_tools::tool_names::EDIT_FILE.to_string(),
                    json!({"path": "lib.rs", "old_string": "fn a() {}", "new_string": format!("fn b() {{}} // {body}")}),
                ),
                (
                    "shell-1".to_string(),
                    mimir_tools::tool_names::SHELL.to_string(),
                    json!({"command": "head -c 9 lib.rs"}),
                ),
            ],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert!(!results[0].result.is_error, "{}", results[0].result.content);
        let shell = &results[1].result.content;
        assert!(shell.ends_with("\nfn b() {}"), "{shell}");
    }

    #[tokio::test]
    async fn removed_edit_tool_names_are_rejected() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let src = temp.path().join("src");
        std::fs::create_dir(&src).expect("src dir should be created");
        let file = src.join("lib.rs");
        std::fs::write(&file, "fn main() {}\n").expect("fixture should be written");

        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let blocks = vec![
            (
                "tool-1".to_string(),
                "search_replace".to_string(),
                json!({ "file_path": "src/lib.rs" }),
            ),
            (
                "tool-2".to_string(),
                "apply_patch".to_string(),
                json!({ "patch": "*** Begin Patch" }),
            ),
        ];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results.len(), 2);
        for completed in &results {
            assert!(completed.result.is_error);
            assert!(
                completed.result.content.starts_with(&format!(
                    "There is no tool named \"{}\"; nothing ran.",
                    completed.tool_name
                )),
                "{}",
                completed.result.content
            );
            assert!(completed.result.content.contains("Available tools: "));
            assert!(matches!(
                completed.result.retry_policy,
                ToolRetryPolicy::ContractRejected
            ));
        }
        assert_eq!(
            std::fs::read_to_string(&file).expect("fixture should still be readable"),
            "fn main() {}\n"
        );
    }

    #[tokio::test]
    async fn model_plan_mode_denial_skips_pre_tool_interception() {
        let calls = Arc::new(AtomicUsize::new(0));
        let interception = crate::AgentInterception::default();
        let intercepted_calls = Arc::clone(&calls);
        let registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("plan-denial-pre"),
            crate::InterceptionPlacement::Normal,
            move |input| {
                let calls = Arc::clone(&intercepted_calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(crate::ToolPreExecutionOutcome::Continue(input))
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestWriteTool)
            .agent_interception(interception)
            .session_id("plan-session")
            .build()
            .expect("agent should build");
        let _registration = registration;
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let blocks = vec![("tool-1".to_string(), "TestWrite".to_string(), json!({}))];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(results.len(), 1);
        assert!(results[0].result.is_error);
        assert!(results[0].result.content.contains("Plan mode is read-only"));
    }
    #[tokio::test]
    async fn captured_plan_mode_survives_agent_mode_change_for_tools() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestWriteTool)
            .session_id("captured-plan-session")
            .build()
            .expect("agent should build");
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);

        agent.set_mode(crate::SessionMode::Build);
        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[("tool-1".to_string(), "TestWrite".to_string(), json!({}))],
            metadata,
        )
        .await;
        assert!(
            results[0].result.is_error,
            "captured Plan mode must deny writes"
        );
    }

    #[tokio::test]
    async fn native_title_uses_effective_input_and_final_override_keeps_admitted_locations() {
        let temp = tempfile::tempdir().unwrap();
        let interception = crate::AgentInterception::default();
        let _pre = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("semantic-input"),
            crate::InterceptionPlacement::Normal,
            |mut input| async move {
                input.input = json!({"path": "effective.txt", "content": "written"});
                Ok(crate::ToolPreExecutionOutcome::Continue(input))
            },
        );
        let _post = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("semantic-final"),
            crate::InterceptionPlacement::Normal,
            |mut completed| async move {
                completed.result.presentation = Some(mimir_types::ToolPresentationOverride {
                    display_kind: Some(mimir_types::ToolDisplayKind::Generic),
                    summary: Some("Owner result".into()),
                    ..Default::default()
                });
                Ok(completed)
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_write::WriteFileTool)
            .working_dir(temp.path())
            .agent_interception(interception)
            .build()
            .unwrap();
        let state = tool_state(&agent);
        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "reused-provider-id".into(),
                "write_file".into(),
                json!({"path": "original.txt", "content": "old"}),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let result = &results[0];
        assert!(!result.result.is_error, "{}", result.result.content);
        assert!(uuid::Uuid::parse_str(&result.invocation_id).is_ok());
        assert_eq!(result.presentation.title, "Write: effective.txt");
        assert_eq!(result.presentation.locations[0].path, "effective.txt");
        assert_eq!(
            result.presentation.display_kind,
            mimir_types::ToolDisplayKind::Generic
        );
        assert_eq!(result.presentation.summary.as_deref(), Some("Owner result"));
        assert!(!temp.path().join("original.txt").exists());
        assert_eq!(
            std::fs::read_to_string(temp.path().join("effective.txt")).unwrap(),
            "written"
        );
    }

    #[tokio::test]
    async fn model_plan_mode_visible_tools_still_run_interception_and_execute() {
        let calls = Arc::new(AtomicUsize::new(0));
        let interception = crate::AgentInterception::default();
        let intercepted_calls = Arc::clone(&calls);
        let registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("plan-readable-pre"),
            crate::InterceptionPlacement::Normal,
            move |mut input| {
                let calls = Arc::clone(&intercepted_calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    input.input = json!({ "value": "hooked" });
                    Ok(crate::ToolPreExecutionOutcome::Continue(input))
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .session_id("plan-session")
            .build()
            .expect("agent should build");
        let _registration = registration;
        agent.set_mode(crate::SessionMode::Plan);
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            "TestRead".to_string(),
            json!({ "value": "original" }),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(results.len(), 1);
        assert!(!results[0].result.is_error);
        assert_eq!(results[0].tool_input, json!({ "value": "hooked" }));
        assert_eq!(results[0].result.content, "hooked");
    }

    #[tokio::test]
    async fn pre_tool_denial_keeps_rewritten_input_and_context_authoritative() {
        let interception = crate::AgentInterception::default();
        let registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("rewrite-and-deny"),
            crate::InterceptionPlacement::Normal,
            |mut input| async move {
                input.input = json!({ "value": "effective" });
                input.context.push("effective policy context".to_string());
                Ok(crate::ToolPreExecutionOutcome::Deny(
                    input,
                    "blocked by policy".to_string(),
                ))
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registration = registration;
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "original" }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].tool_input, json!({ "value": "effective" }));
        assert!(results[0].result.is_error);
        assert!(results[0].result.content.contains("blocked by policy"));
        assert_eq!(
            results[0].result.model_guidance.as_deref(),
            Some("effective policy context")
        );
        assert!(matches!(
            results[0].result.retry_policy,
            ToolRetryPolicy::Refused
        ));
    }

    #[tokio::test]
    async fn down_provider_tool_fails_as_unavailable_with_its_outage() {
        let catalog = mimir_tools::ToolCatalog::new();
        let down = Arc::new(AtomicBool::new(false));
        let _registration = catalog
            .add(
                mimir_tools::ToolOwner::new("plugin"),
                Arc::new(DownTool(Arc::clone(&down))),
            )
            .expect("tool should install");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool_catalog(catalog.view())
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);
        // The response pinned the tool before its provider went down.
        let snapshot = catalog.view().snapshot();
        down.store(true, Ordering::SeqCst);

        let (mut results, _) = run_tools_parallel_pinned(
            &agent,
            &state.tool_ctx,
            &snapshot,
            &[("tool-1".to_string(), "DownTool".to_string(), json!({}))],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        let mut result = results.remove(0).result;
        assert!(result.is_error);
        assert_eq!(result.retry_policy, ToolRetryPolicy::Unavailable);
        assert_eq!(
            result.content,
            "Tool 'DownTool' is unavailable: provider plugin `p` is not running (trapped); restarting"
        );
        annotate_tool_error_counts(&mut state, "DownTool", &json!({}), &mut result);
        let guidance = result.model_guidance.unwrap();
        assert!(guidance.contains("provider is down"), "{guidance}");
        assert!(!guidance.contains("current mode or policy"), "{guidance}");
    }

    #[tokio::test]
    async fn pre_tool_failure_keeps_prior_waterfall_input_and_context_authoritative() {
        let interception = crate::AgentInterception::default();
        let rewrite = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("rewrite-before-failure"),
            crate::InterceptionPlacement::Normal,
            |mut input| async move {
                input.input = json!({ "value": "effective" });
                input.context.push("effective failure context".to_string());
                Ok(crate::ToolPreExecutionOutcome::Continue(input))
            },
        );
        let fail = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("failing-pre"),
            crate::InterceptionPlacement::Normal,
            |_| async { Err("pre callback failed".to_string()) },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (rewrite, fail);
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "original" }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results[0].tool_input, json!({ "value": "effective" }));
        assert!(results[0].result.is_error);
        assert!(results[0].result.content.contains("native:failing-pre"));
        assert_eq!(
            results[0].result.model_guidance.as_deref(),
            Some("effective failure context")
        );
    }

    #[tokio::test]
    async fn post_tool_failure_keeps_prior_waterfall_value_authoritative() {
        let interception = crate::AgentInterception::default();
        let rewrite = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("post-rewrite-before-failure"),
            crate::InterceptionPlacement::Normal,
            |mut completed| async move {
                completed.result.metadata = Some(json!({ "marker": "preserved" }));
                completed.context.push("post failure context".to_string());
                Ok(completed)
            },
        );
        let fail = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("failing-post"),
            crate::InterceptionPlacement::Normal,
            |_| async { Err("post callback failed".to_string()) },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (rewrite, fail);
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "original" }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results[0].tool_input, json!({ "value": "original" }));
        assert!(results[0].result.is_error);
        assert!(results[0].result.content.contains("native:failing-post"));
        assert_eq!(
            results[0].result.metadata,
            Some(json!({ "marker": "preserved" }))
        );
        assert_eq!(
            results[0].result.model_guidance.as_deref(),
            Some("post failure context")
        );
        assert!(matches!(
            results[0].result.retry_policy,
            ToolRetryPolicy::ContractRejected
        ));
    }

    async fn run_pre_tool_interrupted_after_rewrite(deadline: bool) -> ToolExecutionResult {
        let cancel = CancellationToken::new();
        let interruption = (!deadline).then(|| cancel.clone());
        let interception = crate::AgentInterception::default();
        let rewrite = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("pre-rewrite-before-interruption"),
            crate::InterceptionPlacement::Normal,
            |mut input| async move {
                input.input = json!({ "value": "pre-effective" });
                input.context.push("pre interruption context".to_string());
                Ok(crate::ToolPreExecutionOutcome::Continue(input))
            },
        );
        let interrupt = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("interrupted-pre"),
            crate::InterceptionPlacement::Normal,
            move |_| {
                let interruption = interruption.clone();
                async move {
                    if let Some(cancel) = interruption {
                        cancel.cancel();
                    }
                    std::future::pending().await
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (rewrite, interrupt);
        let mut state = ToolExecutionState::new(&agent, cancel);
        state.tool_ctx.session_mode = agent.mode();
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        if deadline {
            metadata.invocation_deadline = Some(mimir_tools::InvocationDeadline::new(
                tokio::time::Instant::now() + std::time::Duration::from_secs(1),
            ));
        }

        run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "original" }),
            )],
            metadata,
        )
        .await
        .remove(0)
    }

    #[tokio::test(start_paused = true)]
    async fn pre_tool_interruption_keeps_prior_waterfall_value_authoritative() {
        for deadline in [false, true] {
            let completed = run_pre_tool_interrupted_after_rewrite(deadline).await;
            assert_eq!(completed.tool_input, json!({ "value": "pre-effective" }));
            assert!(completed.result.is_error);
            assert!(completed.result.content.contains(if deadline {
                "run deadline"
            } else {
                "cancelled"
            }));
            assert_eq!(
                completed.result.model_guidance.as_deref(),
                Some("pre interruption context")
            );
        }
    }

    async fn run_post_tool_interrupted_after_rewrite(deadline: bool) -> ToolExecutionResult {
        let cancel = CancellationToken::new();
        let interruption = (!deadline).then(|| cancel.clone());
        let interception = crate::AgentInterception::default();
        let rewrite = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("post-rewrite-before-interruption"),
            crate::InterceptionPlacement::Normal,
            |mut completed| async move {
                completed.result.metadata = Some(json!({ "marker": "preserved" }));
                completed
                    .context
                    .push("post interruption context".to_string());
                Ok(completed)
            },
        );
        let interrupt = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("interrupted-post"),
            crate::InterceptionPlacement::Normal,
            move |_| {
                let interruption = interruption.clone();
                async move {
                    if let Some(cancel) = interruption {
                        cancel.cancel();
                    }
                    std::future::pending().await
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let _registrations = (rewrite, interrupt);
        let mut state = ToolExecutionState::new(&agent, cancel);
        state.tool_ctx.session_mode = agent.mode();
        let mut metadata = tool_batch_metadata(&state, ToolInvocationOrigin::Model);
        if deadline {
            metadata.invocation_deadline = Some(mimir_tools::InvocationDeadline::new(
                tokio::time::Instant::now() + std::time::Duration::from_secs(1),
            ));
        }

        run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "original" }),
            )],
            metadata,
        )
        .await
        .remove(0)
    }

    #[tokio::test(start_paused = true)]
    async fn post_tool_interruption_keeps_prior_waterfall_value_authoritative() {
        for deadline in [false, true] {
            let completed = run_post_tool_interrupted_after_rewrite(deadline).await;
            assert_eq!(completed.tool_input, json!({ "value": "original" }));
            assert!(completed.result.is_error);
            assert!(completed.result.content.contains(if deadline {
                "run deadline"
            } else {
                "cancelled"
            }));
            assert_eq!(
                completed.result.metadata,
                Some(json!({ "marker": "preserved" }))
            );
            assert_eq!(
                completed.result.model_guidance.as_deref(),
                Some("post interruption context")
            );
        }
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "this regression keeps its setup, lifecycle transitions, and observable assertions together"
    )]
    async fn approval_decisions_gate_effects_and_clear_the_pending_question() {
        use mimir_tools::ask_user::{AskUserAnswer, AskUserResponse};

        for choice in ["Approve", "Deny", "cancel", "drop"] {
            let executions = Arc::new(AtomicUsize::new(0));
            let interception = crate::AgentInterception::default();
            let _registration = interception.intercept_tool_pre_execution(
                crate::InterceptionOwner::native("approval-test"),
                crate::InterceptionPlacement::Normal,
                |input| async move {
                    Ok(crate::ToolPreExecutionOutcome::Ask(
                        input,
                        "One call only".into(),
                    ))
                },
            );
            let agent = Agent::builder()
                .provider(mimir_test_support::NoopProvider::new())
                .tool(StrictSchemaTool(Arc::clone(&executions)))
                .agent_interception(interception)
                .build()
                .expect("agent should build");
            let state = tool_state(&agent);
            let input = json!({"value": "approval-sentinel.txt"});
            let (events_tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel();
            let _observation = agent.observation_broker().observe_matching(
                crate::ObservationOwner::native("approval-events"),
                |_, event| {
                    matches!(
                        event,
                        crate::SessionEvent::Tool(
                            crate::ToolEvent::ApprovalRequested { .. }
                                | crate::ToolEvent::ApprovalSettled { .. }
                        )
                    )
                },
                move |observation| {
                    let events_tx = events_tx.clone();
                    async move {
                        events_tx
                            .send(observation.event)
                            .map_err(|error| error.to_string())
                    }
                },
            );
            state.tool_ctx.extensions.insert(agent.event_emitter());
            let blocks = [("approval-call".into(), "StrictSchema".into(), input.clone())];
            let run = run_tools_parallel(
                &agent,
                &state.tool_ctx,
                &blocks,
                tool_batch_metadata(&state, ToolInvocationOrigin::Model),
            );
            let answer = async {
                let requests = state.tool_ctx.tool_runtime.user_requests();
                let Some(crate::SessionEvent::Tool(crate::ToolEvent::ApprovalRequested {
                    id,
                    questions,
                    ..
                })) = events_rx.recv().await
                else {
                    panic!("approval must be published before waiting for input")
                };
                let pending = requests.pending().remove(0);
                assert_eq!(id, pending.id);
                let detail = pending
                    .approval
                    .expect("native approval includes the proposed action");
                assert_eq!(detail.tool, "StrictSchema");
                assert_eq!(detail.reason, "One call only");
                assert_eq!(
                    detail.input_json.as_deref(),
                    Some(input.to_string().as_str())
                );
                assert_eq!(pending.questions, questions);
                assert_eq!(executions.load(Ordering::SeqCst), 0);
                assert!(questions[0].prompt.contains("approval-sentinel.txt"));
                match choice {
                    "cancel" => state.tool_ctx.cancel_token.cancel(),
                    "drop" => {
                        requests.withdraw(&id);
                    }
                    _ => assert!(requests.answer(
                        &id,
                        None,
                        AskUserResponse {
                            answers: vec![AskUserAnswer {
                                question_id: questions[0].id.clone(),
                                selected_options: vec![choice.into()],
                                freeform_text: None,
                                none_of_above: false,
                            }],
                        }
                    )),
                }
                id
            };
            let (results, request_id) =
                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    tokio::join!(run, answer)
                })
                .await
                .expect("approval must settle");
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].tool_input, input);
            assert_eq!(
                results[0].result.is_error,
                choice != "Approve",
                "{choice}: {}",
                results[0].result.content
            );
            assert_eq!(
                executions.load(Ordering::SeqCst),
                usize::from(choice == "Approve")
            );
            if choice != "Approve" {
                assert_eq!(
                    results[0]
                        .result
                        .presentation
                        .as_ref()
                        .and_then(|presentation| presentation.title.as_deref()),
                    Some("Blocked")
                );
            }
            assert!(state.tool_ctx.tool_runtime.user_requests().is_empty());
            let settled = tokio::time::timeout(std::time::Duration::from_secs(5), events_rx.recv())
                .await
                .expect("settlement event must arrive");
            assert!(
                matches!(settled, Some(crate::SessionEvent::Tool(crate::ToolEvent::ApprovalSettled { id })) if id == request_id)
            );
        }
    }

    async fn run_asked_batch(
        calls: usize,
        decide: impl Fn(usize) -> mimir_tools::ask_user::AskUserAnswer,
    ) -> (Vec<ToolExecutionResult>, usize) {
        let executions = Arc::new(AtomicUsize::new(0));
        let interception = crate::AgentInterception::default();
        let _registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("approval-test"),
            crate::InterceptionPlacement::Normal,
            |input| async move {
                Ok(crate::ToolPreExecutionOutcome::Ask(
                    input,
                    "One call only".into(),
                ))
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(StrictSchemaTool(Arc::clone(&executions)))
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let (events_tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel();
        let _observation = agent.observation_broker().observe_matching(
            crate::ObservationOwner::native("approval-events"),
            |_, event| {
                matches!(
                    event,
                    crate::SessionEvent::Tool(crate::ToolEvent::ApprovalRequested { .. })
                )
            },
            move |observation| {
                let events_tx = events_tx.clone();
                async move {
                    events_tx
                        .send(observation.event)
                        .map_err(|error| error.to_string())
                }
            },
        );
        state.tool_ctx.extensions.insert(agent.event_emitter());
        let blocks = (0..calls)
            .map(|index| {
                (
                    format!("call-{index}"),
                    "StrictSchema".to_string(),
                    json!({"value": format!("file-{index}.txt")}),
                )
            })
            .collect::<Vec<_>>();
        let run = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        );
        let answer = async {
            let mut asked = Vec::new();
            while asked.len() < calls {
                let Some(crate::SessionEvent::Tool(crate::ToolEvent::ApprovalRequested {
                    id,
                    questions,
                    ..
                })) = events_rx.recv().await
                else {
                    panic!("every approval is published");
                };
                let index = (0..calls)
                    .find(|index| questions[0].prompt.contains(&format!("file-{index}.txt")))
                    .expect("the approval names its call");
                asked.push((index, id));
            }
            for (index, id) in asked.into_iter().rev() {
                assert!(state.tool_ctx.tool_runtime.user_requests().answer(
                    &id,
                    None,
                    mimir_tools::ask_user::AskUserResponse {
                        answers: vec![decide(index)],
                    }
                ));
            }
        };
        let (results, ()) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::join!(run, answer)
        })
        .await
        .expect("every approval in the batch is asked and settles");
        (results, executions.load(Ordering::SeqCst))
    }

    fn approval_answer(
        choice: Option<&str>,
        text: Option<&str>,
    ) -> mimir_tools::ask_user::AskUserAnswer {
        mimir_tools::ask_user::AskUserAnswer {
            question_id: "approve_tool_execution".into(),
            selected_options: choice.into_iter().map(str::to_owned).collect(),
            freeform_text: text.map(str::to_owned),
            none_of_above: false,
        }
    }

    #[tokio::test]
    async fn approvals_in_one_batch_are_asked_and_answered_independently() {
        let (results, executions) = run_asked_batch(2, |index| {
            approval_answer(Some(if index == 0 { "Approve" } else { "Deny" }), None)
        })
        .await;
        assert_eq!(executions, 1);
        assert!(!results[0].result.is_error, "{}", results[0].result.content);
        assert!(results[1].result.is_error);
        assert_eq!(results[1].result.content, "The user denied this tool call.");
    }

    #[tokio::test]
    async fn a_typed_deny_reason_reaches_the_model() {
        for choice in [Some("Deny"), None] {
            let (results, executions) = run_asked_batch(1, |_| {
                approval_answer(choice, Some(" Use the staging database instead. "))
            })
            .await;
            assert_eq!(executions, 0);
            let result = &results[0].result;
            assert!(result.is_error);
            assert!(result.model_content.is_none());
            assert_eq!(
                result.content,
                "The user denied this tool call and said: Use the staging database instead."
            );
            assert_eq!(result.retry_policy, ToolRetryPolicy::Refused);
        }
    }

    #[tokio::test]
    async fn an_asked_approval_is_refused_when_nobody_can_answer() {
        let executions = Arc::new(AtomicUsize::new(0));
        let interception = crate::AgentInterception::default();
        let _registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("approval-test"),
            crate::InterceptionPlacement::Normal,
            |input| async move {
                Ok(crate::ToolPreExecutionOutcome::Ask(
                    input,
                    "Plugin policy".into(),
                ))
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(StrictSchemaTool(Arc::clone(&executions)))
            .agent_interception(interception)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        state
            .tool_ctx
            .extensions
            .insert(mimir_tools::ask_user::NoApprover);
        let results = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            run_tools_parallel(
                &agent,
                &state.tool_ctx,
                &[(
                    "call-0".to_string(),
                    "StrictSchema".to_string(),
                    json!({"value": "file-0.txt"}),
                )],
                tool_batch_metadata(&state, ToolInvocationOrigin::Model),
            ),
        )
        .await
        .expect("an approval nobody can answer settles at once");
        assert_eq!(executions.load(Ordering::SeqCst), 0);
        let result = &results[0].result;
        assert!(result.is_error);
        assert_eq!(
            result.content,
            "Tool execution denied: Plugin policy; nobody can approve in this session"
        );
        assert_eq!(result.retry_policy, ToolRetryPolicy::Refused);
    }

    #[tokio::test]
    async fn change_approval_asks_before_writes_and_commands() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("kept.txt"), "kept\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_write::WriteFileTool)
            .tool(mimir_tools::file_read::ReadFileTool)
            .tool(mimir_tools::shell::ShellTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        state
            .tool_ctx
            .extensions
            .insert(mimir_tools::ask_user::ChangeApproval { can_ask: true });
        let (events_tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel();
        let _observation = agent.observation_broker().observe_matching(
            crate::ObservationOwner::native("change-approval-events"),
            |_, event| {
                matches!(
                    event,
                    crate::SessionEvent::Tool(crate::ToolEvent::ApprovalRequested { .. })
                )
            },
            move |observation| {
                let events_tx = events_tx.clone();
                async move {
                    events_tx
                        .send(observation.event)
                        .map_err(|error| error.to_string())
                }
            },
        );
        state.tool_ctx.extensions.insert(agent.event_emitter());
        let blocks = [
            (
                "write".to_string(),
                mimir_tools::tool_names::WRITE_FILE.to_string(),
                json!({"path": "approved.txt", "content": "approved\n"}),
            ),
            (
                "shell".to_string(),
                mimir_tools::tool_names::SHELL.to_string(),
                json!({"command": "echo denied > denied.txt"}),
            ),
            (
                "read".to_string(),
                mimir_tools::tool_names::READ_FILE.to_string(),
                json!({"paths": ["kept.txt"]}),
            ),
        ];
        let run = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        );
        let answer = async {
            for _ in 0..2 {
                let Some(crate::SessionEvent::Tool(crate::ToolEvent::ApprovalRequested {
                    id,
                    name,
                    ..
                })) = events_rx.recv().await
                else {
                    panic!("every approval is published");
                };
                let choice = if name == mimir_tools::tool_names::WRITE_FILE {
                    "Approve"
                } else {
                    "Deny"
                };
                assert!(state.tool_ctx.tool_runtime.user_requests().answer(
                    &id,
                    None,
                    mimir_tools::ask_user::AskUserResponse {
                        answers: vec![approval_answer(Some(choice), None)],
                    }
                ));
            }
        };
        let (results, ()) = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            tokio::join!(run, answer)
        })
        .await
        .expect("both approvals are asked and settle");
        assert!(!results[0].result.is_error, "{}", results[0].result.content);
        assert_eq!(
            std::fs::read_to_string(temp.path().join("approved.txt")).unwrap(),
            "approved\n"
        );
        assert_eq!(results[1].result.content, "The user denied this tool call.");
        assert!(!temp.path().join("denied.txt").exists());
        assert!(!results[2].result.is_error, "{}", results[2].result.content);
    }

    #[tokio::test]
    async fn file_approval_keeps_edits_made_while_the_question_was_pending() {
        use mimir_tools::tool_names::{EDIT_FILE, WRITE_FILE};

        let temp = tempfile::tempdir().unwrap();
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_edit::EditFileTool)
            .tool(mimir_tools::file_write::WriteFileTool)
            .working_dir(temp.path())
            .build()
            .unwrap();
        let state = tool_state(&agent);
        state
            .tool_ctx
            .extensions
            .insert(mimir_tools::ask_user::ChangeApproval { can_ask: true });
        for (name, tool, existed, change) in [
            ("new", WRITE_FILE, false, true),
            ("existing", WRITE_FILE, true, true),
            ("replace", EDIT_FILE, true, true),
            ("unchanged", EDIT_FILE, true, false),
        ] {
            let path = temp.path().join(name);
            if existed {
                std::fs::write(&path, "original\n").unwrap();
            }
            let input = if tool == WRITE_FILE {
                json!({"path":name,"content":"replacement\n"})
            } else {
                json!({"path":name,"old_string":"original","new_string":"replacement"})
            };
            let blocks = [(name.into(), tool.into(), input)];
            let run = run_tools_parallel(
                &agent,
                &state.tool_ctx,
                &blocks,
                tool_batch_metadata(&state, ToolInvocationOrigin::Model),
            );
            let answer = async {
                let requests = state.tool_ctx.tool_runtime.user_requests();
                let pending = loop {
                    if let Some(request) = requests.pending().pop() {
                        break request;
                    }
                    tokio::task::yield_now().await;
                };
                if change {
                    // The original still matches, so ordinary edit matching alone would succeed.
                    std::fs::write(&path, "original\nnew work\n").unwrap();
                }
                assert!(requests.answer(
                    &pending.id,
                    None,
                    mimir_tools::ask_user::AskUserResponse {
                        answers: vec![approval_answer(Some("Approve"), None)],
                    }
                ));
            };
            let (results, ()) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                tokio::join!(run, answer)
            })
            .await
            .unwrap();
            let result = &results[0].result;
            let file = std::fs::read_to_string(path).unwrap();
            if change {
                assert!(
                    result.is_error && result.content.contains("changed while awaiting approval"),
                    "{}",
                    result.content
                );
                assert_eq!(file, "original\nnew work\n");
            } else {
                assert!(!result.is_error, "{}", result.content);
                assert_eq!(file, "replacement\n");
            }
        }
    }

    #[tokio::test]
    async fn change_approval_refuses_writes_and_commands_when_nobody_can_answer() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("kept.txt"), "kept\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_write::WriteFileTool)
            .tool(mimir_tools::file_edit::EditFileTool)
            .tool(mimir_tools::shell::ShellTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        state
            .tool_ctx
            .extensions
            .insert(mimir_tools::ask_user::ChangeApproval { can_ask: false });
        let blocks = [
            (
                "write".to_string(),
                mimir_tools::tool_names::WRITE_FILE.to_string(),
                json!({"path": "new.txt", "content": "new\n"}),
            ),
            (
                "edit".to_string(),
                mimir_tools::tool_names::EDIT_FILE.to_string(),
                json!({"path": "kept.txt", "old_string": "kept", "new_string": "edited"}),
            ),
            (
                "shell".to_string(),
                mimir_tools::tool_names::SHELL.to_string(),
                json!({"command": "echo ran > ran.txt"}),
            ),
        ];
        let results = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            run_tools_parallel(
                &agent,
                &state.tool_ctx,
                &blocks,
                tool_batch_metadata(&state, ToolInvocationOrigin::Model),
            ),
        )
        .await
        .expect("refusals never wait for an answer");
        for result in &results {
            assert!(result.result.is_error, "{}", result.result.content);
            assert!(
                result.result.content.contains("nobody can approve"),
                "{}",
                result.result.content
            );
            assert_eq!(result.result.retry_policy, ToolRetryPolicy::Refused);
        }
        assert!(!temp.path().join("new.txt").exists());
        assert!(!temp.path().join("ran.txt").exists());
        assert_eq!(
            std::fs::read_to_string(temp.path().join("kept.txt")).unwrap(),
            "kept\n"
        );
    }

    #[tokio::test]
    async fn plan_mode_asks_before_every_model_command() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        std::fs::write(temp.path().join("kept.txt"), "kept\n").expect("fixture should be written");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::file_edit::EditFileTool)
            .tool(mimir_tools::shell::ShellTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let (events_tx, mut events_rx) = tokio::sync::mpsc::unbounded_channel();
        let _observation = agent.observation_broker().observe_matching(
            crate::ObservationOwner::native("plan-approval-events"),
            |_, event| {
                matches!(
                    event,
                    crate::SessionEvent::Tool(crate::ToolEvent::ApprovalRequested { .. })
                )
            },
            move |observation| {
                let events_tx = events_tx.clone();
                async move {
                    events_tx
                        .send(observation.event)
                        .map_err(|error| error.to_string())
                }
            },
        );
        state.tool_ctx.extensions.insert(agent.event_emitter());
        let blocks = [
            (
                "edit".to_string(),
                mimir_tools::tool_names::EDIT_FILE.to_string(),
                json!({"path": "kept.txt", "old_string": "kept", "new_string": "edited"}),
            ),
            (
                "shell".to_string(),
                mimir_tools::tool_names::SHELL.to_string(),
                json!({"command": "echo ran > ran.txt"}),
            ),
        ];
        let run = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            ToolBatchMetadata {
                mode: crate::SessionMode::Plan,
                ..tool_batch_metadata(&state, ToolInvocationOrigin::Model)
            },
        );
        let answer = async {
            let Some(crate::SessionEvent::Tool(crate::ToolEvent::ApprovalRequested {
                id,
                name,
                ..
            })) = events_rx.recv().await
            else {
                panic!("the command's approval is published");
            };
            assert_eq!(name, mimir_tools::tool_names::SHELL);
            assert!(state.tool_ctx.tool_runtime.user_requests().answer(
                &id,
                None,
                mimir_tools::ask_user::AskUserResponse {
                    answers: vec![approval_answer(Some("Deny"), None)],
                }
            ));
        };
        let (results, ()) = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            tokio::join!(run, answer)
        })
        .await
        .expect("the command waits for the person");
        assert!(
            results[0].result.content.contains("Plan mode is read-only"),
            "{}",
            results[0].result.content
        );
        assert_eq!(results[1].result.content, "The user denied this tool call.");
        assert!(!temp.path().join("ran.txt").exists());
        assert_eq!(
            std::fs::read_to_string(temp.path().join("kept.txt")).unwrap(),
            "kept\n"
        );
    }

    #[tokio::test]
    async fn plan_mode_refuses_model_commands_when_nobody_can_answer() {
        let temp = tempfile::tempdir().expect("tempdir should be created");
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::shell::ShellTool)
            .working_dir(temp.path())
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        state
            .tool_ctx
            .extensions
            .insert(mimir_tools::ask_user::NoApprover);
        let command = |id: &str, file: &str| {
            [(
                id.to_string(),
                mimir_tools::tool_names::SHELL.to_string(),
                json!({"command": format!("echo ran > {file}")}),
            )]
        };
        let model = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            run_tools_parallel(
                &agent,
                &state.tool_ctx,
                &command("model", "model.txt"),
                ToolBatchMetadata {
                    mode: crate::SessionMode::Plan,
                    ..tool_batch_metadata(&state, ToolInvocationOrigin::Model)
                },
            ),
        )
        .await
        .expect("a refusal never waits for an answer");
        let result = &model[0].result;
        assert_eq!(
            result.content,
            "Tool execution denied: plan mode asks before every command, and nobody can approve in this session"
        );
        assert_eq!(result.retry_policy, ToolRetryPolicy::Refused);
        assert!(!temp.path().join("model.txt").exists());

        // A command the person typed is theirs to run.
        let user = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &command("user", "user.txt"),
            ToolBatchMetadata {
                mode: crate::SessionMode::Plan,
                ..tool_batch_metadata(&state, ToolInvocationOrigin::User)
            },
        )
        .await;
        assert!(!user[0].result.is_error, "{}", user[0].result.content);
        assert!(temp.path().join("user.txt").exists());
    }

    #[tokio::test]
    async fn pre_tool_allow_preserves_execution() {
        let calls = Arc::new(AtomicUsize::new(0));
        let interception = crate::AgentInterception::default();
        let intercepted_calls = Arc::clone(&calls);
        let registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("allow-pre"),
            crate::InterceptionPlacement::Normal,
            move |input| {
                let calls = Arc::clone(&intercepted_calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(crate::ToolPreExecutionOutcome::Continue(input))
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .session_id("allow-interception-session")
            .build()
            .expect("agent should build");
        let _registration = registration;
        let state = tool_state(&agent);
        let blocks = vec![(
            "tool-1".to_string(),
            "TestRead".to_string(),
            json!({ "value": "allowed" }),
        )];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(results.len(), 1);
        assert!(!results[0].result.is_error);
        assert_eq!(results[0].result.content, "allowed");
    }

    #[tokio::test]
    async fn user_tool_rechecks_live_availability_after_pre_tool_interception() {
        let available = Arc::new(AtomicBool::new(true));
        let executions = Arc::new(AtomicUsize::new(0));
        let interception_entered = Arc::new(tokio::sync::Semaphore::new(0));
        let interception_release = Arc::new(tokio::sync::Semaphore::new(0));
        let interception = crate::AgentInterception::default();
        let entered = Arc::clone(&interception_entered);
        let release = Arc::clone(&interception_release);
        let registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("availability-pre"),
            crate::InterceptionPlacement::Normal,
            move |input| {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                async move {
                    entered.add_permits(1);
                    release
                        .acquire()
                        .await
                        .expect("test interception release should remain open")
                        .forget();
                    Ok(crate::ToolPreExecutionOutcome::Continue(input))
                }
            },
        );
        let agent = Arc::new(
            Agent::builder()
                .provider(mimir_test_support::NoopProvider::new())
                .tool(AvailabilityTool {
                    available: Arc::clone(&available),
                    executions: Arc::clone(&executions),
                })
                .agent_interception(interception)
                .session_id("availability-interception-session")
                .build()
                .expect("agent should build"),
        );
        let _registration = registration;
        let running_agent = Arc::clone(&agent);
        let invocation = tokio::spawn(async move {
            running_agent
                .execute_tool_once("AvailabilityTool", json!({}))
                .await
                .expect("explicit tool execution should produce a result")
        });

        interception_entered
            .acquire()
            .await
            .expect("test interception should enter")
            .forget();
        available.store(false, Ordering::SeqCst);
        interception_release.add_permits(1);

        let result = invocation.await.expect("tool task should complete");
        assert!(result.is_error);
        assert!(result.result.contains("unavailable"));
        assert_eq!(executions.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn post_tool_interception_fires_for_each_result_and_waterfalls() {
        let first_calls = Arc::new(AtomicUsize::new(0));
        let second_calls = Arc::new(AtomicUsize::new(0));
        let interception = crate::AgentInterception::default();
        let first_counter = Arc::clone(&first_calls);
        let first_registration = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("post-first"),
            crate::InterceptionPlacement::Normal,
            move |mut output| {
                let calls = Arc::clone(&first_counter);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    output.result.content.push_str("-first");
                    Ok(output)
                }
            },
        );
        let second_counter = Arc::clone(&second_calls);
        let second_registration = interception.intercept_tool_post_execution(
            crate::InterceptionOwner::native("post-second"),
            crate::InterceptionPlacement::Normal,
            move |mut output| {
                let calls = Arc::clone(&second_counter);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    assert!(output.result.content.ends_with("-first"));
                    output.result.content.push_str("-second");
                    Ok(output)
                }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .agent_interception(interception)
            .session_id("post-tool-session")
            .build()
            .expect("agent should build");
        let _registrations = (first_registration, second_registration);
        let state = tool_state(&agent);
        let blocks = vec![
            (
                "tool-1".to_string(),
                "TestRead".to_string(),
                json!({ "value": "one" }),
            ),
            (
                "tool-2".to_string(),
                "TestRead".to_string(),
                json!({ "value": "two" }),
            ),
        ];

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &blocks,
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(first_calls.load(Ordering::SeqCst), 2);
        assert_eq!(second_calls.load(Ordering::SeqCst), 2);
        assert_eq!(results[0].result.content, "one-first-second");
        assert_eq!(results[1].result.content, "two-first-second");
    }

    #[tokio::test]
    async fn plugin_nested_invocation_uses_the_production_pipeline_and_rejects_cycles() {
        let interception = crate::AgentInterception::default();
        let intercepted = Arc::new(AtomicUsize::new(0));
        let captured = Arc::clone(&intercepted);
        let last_read_context = Arc::new(parking_lot::Mutex::new(None));
        let observed_context = last_read_context.clone();
        let _registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("nested-invocation-test"),
            crate::InterceptionPlacement::Normal,
            move |input| {
                captured.fetch_add(1, Ordering::SeqCst);
                if input.tool_name() == "TestRead" {
                    *observed_context.lock() = Some(input.execution_context().clone());
                }
                async move { Ok(crate::ToolPreExecutionOutcome::Continue(input)) }
            },
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .tool(NestedTool {
                name: "Nested",
                target: "TestRead",
            })
            .tool(NestedTool {
                name: "CycleA",
                target: "CycleB",
            })
            .tool(NestedTool {
                name: "CycleB",
                target: "CycleA",
            })
            .agent_interception(interception)
            .build()
            .expect("agent should build");

        let nested = agent
            .execute_tool_once("Nested", json!({ "value": "nested" }))
            .await
            .unwrap();
        assert_eq!(nested.result, "nested");
        assert!(!nested.is_error);
        assert_eq!(intercepted.load(Ordering::SeqCst), 2);

        let cycle = agent.execute_tool_once("CycleA", json!({})).await.unwrap();
        assert!(cycle.is_error);
        assert!(cycle.result.contains("CycleA -> CycleB -> CycleA"));

        // Generation identities are local to their catalog.
        let other_catalog = mimir_tools::ToolCatalog::new();
        other_catalog
            .add(
                mimir_tools::ToolOwner::new("other.tools"),
                Arc::new(TestReadTool),
            )
            .unwrap();
        let other = Arc::new(
            crate::ToolExecutionRuntime::new(
                std::path::PathBuf::from("."),
                "other-conversation",
                None,
                None,
            )
            .unwrap(),
        );
        let context = other.context(CancellationToken::new(), mimir_tools::Extensions::default());
        crate::ToolInvocationBroker::inherit_lineage(
            last_read_context.lock().as_ref().unwrap(),
            &context,
        );
        let broker = crate::ToolInvocationBroker::for_session(
            other_catalog.view(),
            crate::AgentInterception::default(),
            other,
            crate::SessionMode::Build,
        );
        let tool = broker.snapshot().get("TestRead").unwrap().clone();
        assert_eq!(
            tool.generation(),
            agent.tools.snapshot().get("TestRead").unwrap().generation()
        );
        let cross_session =
            Box::pin(broker.invoke(tool, json!({"value":"other conversation"}), context)).await;
        assert!(!cross_session.is_error, "{}", cross_session.content);
        assert_eq!(cross_session.content, "other conversation");
    }

    fn session_broker(agent: &Agent) -> crate::ToolInvocationBroker {
        crate::ToolInvocationBroker::for_session(
            agent.tools.clone(),
            agent.interception.clone(),
            agent.runtime.tools.clone(),
            crate::SessionMode::Build,
        )
    }

    #[tokio::test]
    async fn ambient_plugin_invocation_is_not_recent_evidence() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .tool(NestedTool {
                name: "Nested",
                target: "TestRead",
            })
            .build()
            .unwrap();
        let finished = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let sink = Arc::clone(&finished);
        let _observation = agent.observation_broker().observe(
            crate::ObservationOwner::native("ambient-plugin-invocation"),
            move |observation| {
                if let crate::SessionEvent::Tool(crate::events::ToolEvent::Finished(tool)) =
                    observation.event
                {
                    sink.lock().push(tool.name);
                }
                async { Ok(()) }
            },
        );
        let state = tool_state(&agent);
        let broker = session_broker(&agent);
        let ambient_context = state.tool_ctx.clone();
        ambient_context.extensions.insert(agent.event_emitter());
        let ambient = Box::pin(broker.invoke(
            broker.snapshot().get("TestRead").unwrap().clone(),
            json!({ "value": "panel refresh" }),
            ambient_context,
        ))
        .await;
        assert!(!ambient.is_error, "{}", ambient.content);
        agent.observation_broker().drain().await;
        assert_eq!(*finished.lock(), ["TestRead"], "the ambient row remains");
        assert!(
            agent
                .runtime
                .tools
                .tool_runtime
                .runtime_observations(8)
                .is_empty()
        );

        run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "model-call".to_string(),
                "Nested".to_string(),
                json!({ "value": "nested" }),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let observations = agent.runtime.tools.tool_runtime.runtime_observations(8);
        assert_eq!(
            observations
                .iter()
                .map(|observation| observation.tool_name.as_str())
                .collect::<Vec<_>>(),
            ["TestRead"],
            "a call nested under a model call remains evidence"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn retirement_rechecks_escaped_tool_admission_after_cleanup() {
        let executions = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(AvailabilityTool {
                available: Arc::new(AtomicBool::new(true)),
                executions: executions.clone(),
            })
            .build()
            .unwrap();
        let runtime = agent.runtime.tools.clone();
        let broker = session_broker(&agent);
        let context = tool_state(&agent).tool_ctx;
        let independent_cancellation = context.cancel_token.clone();
        let tool = broker.snapshot().get("AvailabilityTool").unwrap().clone();
        let (arrived, arrival) = tokio::sync::oneshot::channel();
        let (resume, resumed) = std::sync::mpsc::channel();
        *runtime.before_call_admission_once.lock() = Some(Box::new(move || {
            arrived.send(()).unwrap();
            resumed
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
        }));
        // The caller token remains live even after the session's permanent closure.
        let invocation =
            tokio::spawn(async move { Box::pin(broker.invoke(tool, json!({}), context)).await });
        tokio::time::timeout(std::time::Duration::from_secs(2), arrival)
            .await
            .expect("admission reached its controlled boundary")
            .unwrap();
        let fence = runtime.try_configuration_guard().unwrap();
        runtime.close_admission();
        drop(fence);
        runtime.shutdown().await;
        assert!(!independent_cancellation.is_cancelled());
        let epoch = runtime.activity_epoch();
        resume.send(()).unwrap();
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), invocation)
            .await
            .expect("late admission rejects promptly")
            .unwrap();
        assert_eq!(
            runtime.activity_epoch(),
            epoch,
            "retired runtime admitted a late call"
        );
        assert_eq!(runtime.active_calls.load(Ordering::SeqCst), 0);
        assert_eq!(executions.load(Ordering::SeqCst), 0);
        assert!(
            result.is_error && result.content.contains("retiring"),
            "{}",
            result.content
        );
    }

    #[tokio::test]
    async fn permanent_seal_rejects_prebuilt_invocation_after_configuration_guard_drops() {
        let executions = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(AvailabilityTool {
                available: Arc::new(AtomicBool::new(true)),
                executions: executions.clone(),
            })
            .build()
            .unwrap();
        let broker = session_broker(&agent);
        let state = tool_state(&agent);
        let tool = broker.snapshot().get("AvailabilityTool").unwrap().clone();
        let invocation = broker.invoke(tool, json!({}), state.tool_ctx.clone());
        let guard = agent.runtime.tools.try_configuration_guard().unwrap();
        agent.runtime.tools.close_admission();
        drop(guard);
        let result = Box::pin(invocation).await;
        assert!(
            result.is_error && result.content.contains("retiring"),
            "{}",
            result.content
        );
        assert_eq!(executions.load(Ordering::SeqCst), 0);
        assert!(
            !state.tool_ctx.cancel_token.is_cancelled(),
            "caller token is not the permanent gate"
        );
        agent.runtime.tools.shutdown().await;
    }

    #[tokio::test]
    async fn configuration_guard_blocks_existing_invocation_and_reopens_on_drop() {
        let executions = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(AvailabilityTool {
                available: Arc::new(AtomicBool::new(true)),
                executions: executions.clone(),
            })
            .build()
            .unwrap();
        let broker = session_broker(&agent);
        let state = tool_state(&agent);
        let tool = broker.snapshot().get("AvailabilityTool").unwrap().clone();
        // Construct before closing admission, like an escaped plugin handle.
        let invocation = broker.invoke(tool.clone(), json!({}), state.tool_ctx.clone());
        let guard = agent.runtime.tools.try_configuration_guard().unwrap();
        assert!(agent.runtime.tools.try_configuration_guard().is_err());
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), Box::pin(invocation))
            .await
            .expect("closed admission rejects rather than queueing the call");
        assert!(result.is_error && result.content.contains("admission is closed"));
        assert_eq!(executions.load(Ordering::SeqCst), 0);
        assert!(!state.tool_ctx.cancel_token.is_cancelled());
        assert!(!agent.runtime.tools.cancellation.is_cancelled());
        // An owned guard must remain Send across awaited configuration recovery.
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            drop(guard);
        })
        .await
        .unwrap();
        let result = Box::pin(broker.invoke(tool, json!({}), state.tool_ctx)).await;
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(executions.load(Ordering::SeqCst), 1);
        drop(agent.runtime.tools.try_configuration_guard().unwrap());
    }

    #[tokio::test]
    async fn configuration_guard_refuses_active_calls_without_cancelling_them() {
        for standalone in [true, false] {
            let started = Arc::new(tokio::sync::Semaphore::new(0));
            let release = Arc::new(tokio::sync::Notify::new());
            let agent = Agent::builder()
                .provider(mimir_test_support::NoopProvider::new())
                .tool(BlockingGenerationTool {
                    value: "finished normally",
                    started: started.clone(),
                    release: release.clone(),
                })
                .build()
                .unwrap();
            let state = tool_state(&agent);
            let broker = session_broker(&agent);
            let invocation = async {
                if standalone {
                    Box::pin(broker.invoke(
                        broker.snapshot().get("GenerationTool").unwrap().clone(),
                        json!({}),
                        state.tool_ctx.clone(),
                    ))
                    .await
                } else {
                    run_tools_parallel(
                        &agent,
                        &state.tool_ctx,
                        &[(
                            "model-call".to_string(),
                            "GenerationTool".to_string(),
                            json!({}),
                        )],
                        tool_batch_metadata(&state, ToolInvocationOrigin::Model),
                    )
                    .await
                    .pop()
                    .unwrap()
                    .result
                }
            };
            tokio::pin!(invocation);
            tokio::select! {
                result = &mut invocation => panic!("call finished before release: {result:?}"),
                permit = started.acquire() => permit.unwrap().forget(),
                () = tokio::time::sleep(std::time::Duration::from_secs(2)) => panic!("tool did not start"),
            }
            assert!(agent.runtime.tools.try_configuration_guard().is_err());
            assert!(!agent.runtime.tools.cancellation.is_cancelled());
            assert!(!state.tool_ctx.cancel_token.is_cancelled());
            release.notify_one();
            let result = tokio::time::timeout(std::time::Duration::from_secs(2), invocation)
                .await
                .unwrap();
            assert!(!result.is_error, "{}", result.content);
            assert_eq!(result.content, "finished normally");
            drop(agent.runtime.tools.try_configuration_guard().unwrap());
        }
    }

    #[tokio::test]
    async fn configuration_guard_blocks_model_and_user_calls_and_preserves_shutdown() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .build()
            .unwrap();
        let state = tool_state(&agent);
        let guard = agent.runtime.tools.try_configuration_guard().unwrap();
        for origin in [ToolInvocationOrigin::Model, ToolInvocationOrigin::User] {
            let results = run_tools_parallel(
                &agent,
                &state.tool_ctx,
                &[("blocked".to_string(), "TestRead".to_string(), json!({}))],
                tool_batch_metadata(&state, origin),
            )
            .await;
            assert!(results[0].result.is_error);
            assert!(results[0].result.content.contains("admission is closed"));
        }
        drop(guard);
        agent.runtime.tools.shutdown().await;
        assert!(
            agent
                .runtime
                .tools
                .try_configuration_guard()
                .unwrap_err()
                .contains("retiring")
        );
        let broker = session_broker(&agent);
        let result = Box::pin(broker.invoke(
            broker.snapshot().get("TestRead").unwrap().clone(),
            json!({}),
            state.tool_ctx,
        ))
        .await;
        assert!(result.is_error && result.content.contains("retiring"));
    }

    #[tokio::test]
    async fn providerless_tool_runtime_keeps_outputs_until_session_shutdown() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("artifacts-session");
        let memory = Arc::new(mimir_memory::JsonlSessionStore::new(
            temp.path().join("sessions"),
        ));
        let runtime = Arc::new(
            crate::ToolExecutionRuntime::new(
                temp.path().to_path_buf(),
                "standalone-tools",
                Some(root.clone()),
                Some(memory.clone()),
            )
            .unwrap(),
        );
        let catalog = mimir_tools::ToolCatalog::new();
        catalog
            .add(
                mimir_tools::ToolOwner::new("test.tools"),
                Arc::new(StructuredLargeTool),
            )
            .unwrap();
        let context = runtime.context(
            CancellationToken::default(),
            mimir_tools::Extensions::default(),
        );
        let broker = crate::ToolInvocationBroker::for_session(
            catalog.view(),
            crate::AgentInterception::default(),
            runtime.clone(),
            crate::SessionMode::Build,
        );
        context.extensions.insert(broker.clone());
        let result = Box::pin(broker.invoke(
            broker.snapshot().get("StructuredLarge").unwrap().clone(),
            json!({}),
            context.clone(),
        ))
        .await;
        assert!(!result.is_error, "{}", result.content);
        let projection =
            crate::ToolOutputProjection::from_details(&result.details(), &result.content).unwrap();
        let artifact = projection.raw_artifact.as_ref().unwrap();
        assert!(root.join(&artifact.path).exists());
        assert_eq!(
            projection.restored_display_text(Some(&root)).text,
            "structured-large-output\n".repeat(2_000)
        );
        assert!(
            memory.load("standalone-tools").await.unwrap().is_empty(),
            "standalone calls do not fabricate model messages"
        );
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool_runtime(runtime.clone())
            .session_id("standalone-tools")
            .build()
            .unwrap();
        assert!(
            agent
                .quiesce_for_host(std::time::Duration::from_secs(1))
                .await
                .cleanup_completed()
        );
        drop(agent);
        assert!(root.join(&artifact.path).exists());
        runtime.shutdown().await;
        assert!(!root.join(&artifact.path).exists());
        assert!(runtime.in_flight_artifacts.lock().is_empty());
        let rejected = Box::pin(broker.invoke(
            broker.snapshot().get("StructuredLarge").unwrap().clone(),
            json!({}),
            context,
        ))
        .await;
        assert!(rejected.is_error && rejected.content.contains("retiring"));
    }

    #[tokio::test]
    async fn nested_invocation_preserves_structured_content_and_exact_large_output() {
        let temp = tempfile::tempdir().unwrap();

        let parent = temp.path().canonicalize().unwrap();
        let root = parent.join("artifacts-session");
        let memory = mimir_memory::JsonlSessionStore::new(parent.join("sessions"));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(StructuredLargeTool)
            .tool(NestedTool {
                name: "NestedStructuredLarge",
                target: "StructuredLarge",
            })
            .memory(memory.clone())
            .session_id("nested-structured-large")
            .tool_output_artifact_dir(&root)
            .build()
            .expect("agent should build");
        let mut state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "nested-structured".to_string(),
                "NestedStructuredLarge".to_string(),
                json!({}),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;
        let result = &results.first().expect("nested result").result;

        let blocks = result.model_content().expect("structured content survives");
        assert!(matches!(
            &blocks[0],
            mimir_types::ContentBlock::Text { text, .. } if text == "structured model block"
        ));

        let nested_projection = crate::runner::tool_output::ToolOutputProjection::from_details(
            &result.details(),
            &result.content,
        )
        .expect("nested completion uses the canonical projection path");
        assert!(nested_projection.raw_artifact.is_some());
        assert_eq!(
            nested_projection.restored_display_text(Some(&root)).text,
            "structured-large-output\n".repeat(2_000)
        );

        let event_tx = agent.event_emitter();
        let mut tool_calls = Vec::new();
        crate::runner::tool_results::record_tool_results(
            &agent,
            &crate::ExecutionController::new(None),
            &mut state,
            &event_tx,
            &mut tool_calls,
            results,
        )
        .await
        .expect("nested result should pass the canonical completion pipeline");

        let persisted = memory
            .load("nested-structured-large")
            .await
            .expect("nested result should persist");
        let persisted = persisted
            .iter()
            .find_map(mimir_types::Message::as_tool_result)
            .expect("persisted tool result");
        let projection = crate::runner::tool_output::ToolOutputProjection::from_details(
            &persisted.details,
            persisted.display_content_text(),
        )
        .expect("outer completion owns the canonical projection");
        assert!(projection.raw_artifact.is_some());
        let restored = projection.restored_display_text(Some(&root));
        assert_eq!(restored.text, "structured-large-output\n".repeat(2_000));
        assert_eq!(
            restored.source,
            crate::runner::tool_output::RestoredToolDisplaySource::RawArtifact
        );
        assert!(agent.runtime.tools.in_flight_artifacts.lock().is_empty());
    }

    #[tokio::test]
    async fn consumed_nested_large_output_releases_its_artifact_publication() {
        let temp = tempfile::tempdir().unwrap();
        let parent = temp.path().canonicalize().unwrap();
        let root = parent.join("artifacts-session");
        let captured = Arc::new(parking_lot::Mutex::new(None));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(StructuredLargeTool)
            .tool(ConsumingNestedTool {
                captured: Arc::clone(&captured),
            })
            .memory(mimir_memory::JsonlSessionStore::new(
                parent.join("sessions"),
            ))
            .session_id("consumed-nested-large")
            .tool_output_artifact_dir(&root)
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);

        let results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "consume-nested-large".to_string(),
                "ConsumeNestedLarge".to_string(),
                json!({}),
            )],
            tool_batch_metadata(&state, ToolInvocationOrigin::Model),
        )
        .await;

        assert_eq!(results[0].result.content, "consumed nested output");
        let artifact = captured
            .lock()
            .clone()
            .expect("nested projection should publish a raw artifact");
        assert!(!root.join(artifact.path).exists());
        assert!(agent.runtime.tools.in_flight_artifacts.lock().is_empty());
        crate::runner::tool_output::cleanup_artifacts(&agent)
            .await
            .expect("released nested publication must not block cleanup");
    }

    struct ShorteningTool;

    #[async_trait]
    impl Tool for ShorteningTool {
        fn name(&self) -> &str {
            "Shortening"
        }

        fn input_schema(&self) -> serde_json::Value {
            json!({"type": "object"})
        }

        async fn execute(&self, _input: serde_json::Value, _ctx: &ToolContext) -> ToolResult {
            let mut result = ToolResult::success("first\n[... 1 lines omitted ...]\nlast");
            result.full_output = Some("first\ntoken=abc\nlast".to_string());
            result
        }
    }

    #[tokio::test]
    async fn output_a_tool_shortened_is_saved_whole_unless_an_interceptor_rewrote_it() {
        let temp = tempfile::tempdir().unwrap();
        let parent = temp.path().canonicalize().unwrap();
        for rewrites in [false, true] {
            let interception = crate::AgentInterception::default();
            let _rewrite = rewrites.then(|| {
                interception.intercept_tool_post_execution(
                    crate::InterceptionOwner::native("redact"),
                    crate::InterceptionPlacement::Normal,
                    |mut value| async move {
                        value.result.content = value.result.content.replace("last", "[removed]");
                        Ok(value)
                    },
                )
            });
            let root = parent.join(format!("artifacts-{rewrites}"));
            let agent = Agent::builder()
                .provider(mimir_test_support::NoopProvider::new())
                .tool(ShorteningTool)
                .agent_interception(interception)
                .memory(mimir_memory::JsonlSessionStore::new(
                    parent.join(format!("sessions-{rewrites}")),
                ))
                .session_id("shortened")
                .tool_output_artifact_dir(&root)
                .build()
                .unwrap();
            let finished = agent
                .execute_tool_once("Shortening", json!({}))
                .await
                .unwrap();
            assert_eq!(
                finished
                    .model_result
                    .contains("Full raw tool output artifact"),
                !rewrites,
                "{}",
                finished.model_result
            );
            // The session holds what is shown; the rest is only in the file.
            assert!(!finished.result.contains("token=abc"));
            assert!(finished.model_result.contains("lines omitted"));

            let files =
                crate::runner::tool_output::open_artifact_filesystem(&root, "shortened").unwrap();
            let send = || {
                let mut sent = [mimir_types::Message::tool_result_with_details(
                    "call",
                    "Shortening",
                    mimir_types::ToolResultContent::Text(finished.model_result.clone()),
                    false,
                    finished.details.clone(),
                )];
                crate::runner::tool_output::hydrate_artifact_recovery_paths_from_filesystem(
                    &mut sent,
                    Some(&files),
                );
                let result = sent[0].as_tool_result().unwrap();
                result.display_content_text().to_string()
            };
            let sent = send();
            assert_eq!(
                sent.contains("search_contents_by_grep"),
                !rewrites,
                "{sent}"
            );
            assert_eq!(
                sent.matches("tool-output").count(),
                usize::from(!rewrites),
                "{sent}"
            );
            assert!(!sent.contains("sha256"), "{sent}");
            if !rewrites {
                let path = sent.split('`').nth(1).expect("the path of the file");
                assert!(std::fs::read_to_string(path).unwrap().contains("token=abc"));
                // The next request names it without reading it again, unless it changed.
                assert_eq!(send(), sent);
                std::fs::write(path, "something else").unwrap();
                assert!(!send().contains("search_contents_by_grep"));
            }
        }
    }

    #[tokio::test]
    async fn nested_invocation_cannot_finish_a_goal() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(mimir_tools::goal::FinishGoalTool::new(|_| Vec::new()))
            .tool(NestedTool {
                name: "NestedFinishGoal",
                target: mimir_tools::tool_names::FINISH_GOAL,
            })
            .build()
            .expect("agent should build");

        let result = agent
            .execute_tool_once("NestedFinishGoal", json!({}))
            .await
            .unwrap();
        assert!(result.is_error, "nested finish_goal unexpectedly succeeded");
        assert!(
            result
                .result
                .contains("finish_goal cannot be invoked through another tool"),
            "unexpected result: {}",
            result.result
        );
    }

    #[tokio::test]
    async fn plan_mode_broker_pins_the_mode_passed_to_nested_tools() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestReadTool)
            .build()
            .unwrap();
        let interception = crate::AgentInterception::default();
        let _registration = interception.intercept_tool_pre_execution(
            crate::InterceptionOwner::native("nested-mode"),
            crate::InterceptionPlacement::Normal,
            |input| async move {
                assert_eq!(
                    input.execution_context().session_mode,
                    crate::SessionMode::Plan
                );
                Ok(crate::ToolPreExecutionOutcome::Continue(input))
            },
        );
        let broker = crate::ToolInvocationBroker::for_session(
            agent.tools.clone(),
            interception,
            agent.runtime.tools.clone(),
            crate::SessionMode::Plan,
        );
        let context = tool_state(&agent).tool_ctx;
        assert_eq!(context.session_mode, crate::SessionMode::Build);
        let result = broker
            .invoke(
                broker.snapshot().get("TestRead").unwrap().clone(),
                json!({"value": "still readable"}),
                context,
            )
            .await;
        assert_eq!(result.content, "still readable");
    }

    #[tokio::test]
    async fn plugin_nested_invocation_cannot_bypass_plan_mode_policy() {
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TestWorkspaceFactTool)
            .tool(NestedTool {
                name: "NestedWrite",
                target: mimir_tools::tool_names::SHELL,
            })
            .build()
            .expect("agent should build");
        let state = tool_state(&agent);
        let metadata = ToolBatchMetadata {
            mode: crate::SessionMode::Plan,
            ..tool_batch_metadata(&state, ToolInvocationOrigin::Model)
        };

        let mut results = run_tools_parallel(
            &agent,
            &state.tool_ctx,
            &[(
                "nested-write".to_string(),
                "NestedWrite".to_string(),
                json!({}),
            )],
            metadata,
        )
        .await;
        let result = results.pop().expect("nested write result").result;

        assert!(result.is_error);
        assert!(
            result.content.contains("Plan mode is read-only"),
            "unexpected result: {}",
            result.content
        );
    }

    #[tokio::test]
    async fn schema_validation_rejects_input_before_tool_execution() {
        let executions = Arc::new(AtomicUsize::new(0));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(StrictSchemaTool(Arc::clone(&executions)))
            .build()
            .expect("agent should build");

        let rejected = agent
            .execute_tool_once("StrictSchema", json!({ "value": 7 }))
            .await
            .unwrap();
        assert!(rejected.is_error);
        assert!(rejected.result.contains("does not match its schema"));
        assert_eq!(rejected.result.matches("Canonical example:").count(), 1);
        assert!(rejected.result.contains(r#"{"value":"valid"}"#));
        assert_eq!(executions.load(Ordering::SeqCst), 0);

        let accepted = agent
            .execute_tool_once("StrictSchema", json!({ "value": "valid" }))
            .await
            .unwrap();
        assert!(!accepted.is_error);
        assert_eq!(executions.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn provider_transport_normalization_runs_before_schema_validation() {
        let captured = Arc::new(parking_lot::Mutex::new(None));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(TransportNormalizingTool(Arc::clone(&captured)))
            .build()
            .expect("agent should build");

        let record = agent
            .execute_tool_once(
                "TransportNormalizing",
                json!({ "operation": r#"{"kind":"launch"}"# }),
            )
            .await
            .expect("normalized tool call should complete");

        let expected = json!({ "operation": { "kind": "launch" } });
        assert!(!record.is_error, "{}", record.result);
        assert_eq!(record.input, expected);
        assert_eq!(*captured.lock(), Some(expected));
    }

    #[tokio::test]
    async fn structural_input_repairs_surface_one_notice_line() {
        let captured = Arc::new(parking_lot::Mutex::new(None));
        let agent = Agent::builder()
            .provider(mimir_test_support::NoopProvider::new())
            .tool(NestedShapeTool(Arc::clone(&captured)))
            .build()
            .expect("agent should build");

        let record = agent
            .execute_tool_once(
                "NestedShape",
                json!({ "files": [{ "edits": [{ "kind": "x" }] }], "path": "a" }),
            )
            .await
            .expect("repaired tool call should complete");

        let expected = json!({ "files": [{ "path": "a", "edits": [{ "kind": "x" }] }] });
        assert!(!record.is_error, "{}", record.result);
        assert_eq!(record.input, expected);
        assert_eq!(*captured.lock(), Some(expected));
        assert_eq!(
            record.result.matches("Input normalized:").count(),
            1,
            "unexpected result: {}",
            record.result
        );
        assert!(
            record
                .result
                .contains("\"path\" moved from the request root into files[0]")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bounded_host_shutdown_terminates_retained_processes() {
        for active in [false, true] {
            let started = Arc::new(tokio::sync::Notify::new());
            let agent = Arc::new(
                Agent::builder()
                    .provider(mimir_test_support::PendingProvider::signalling(Arc::clone(
                        &started,
                    )))
                    .tool(mimir_tools::shell::ShellTool)
                    .build()
                    .expect("agent should build"),
            );
            let result = agent
                .execute_tool_once(
                    mimir_tools::tool_names::SHELL,
                    json!({ "command": "sleep 30", "yield_time_ms": 250 }),
                )
                .await
                .expect("retained shell should run");
            assert!(!result.is_error, "{}", result.result);
            assert_eq!(
                agent
                    .runtime
                    .tools
                    .tool_runtime
                    .retained_terminal_snapshots(usize::MAX)
                    .len(),
                1
            );

            // Recovery must join retained processes even while an admitted model request is pending.
            let stream = if active {
                let stream = agent.run_stream(crate::RunInput::new("wait with retained work"));
                tokio::time::timeout(std::time::Duration::from_secs(5), started.notified())
                    .await
                    .expect("model request should enter before shutdown");
                Some(stream)
            } else {
                None
            };
            let outcome = agent
                .shutdown_for_host(std::time::Duration::from_secs(5))
                .await;
            assert!(outcome.cleanup_completed());
            assert_eq!(outcome.active_run_cancel_requested, active);
            assert!(
                agent
                    .runtime
                    .tools
                    .tool_runtime
                    .retained_terminal_snapshots(usize::MAX)
                    .is_empty()
            );
            if let Some(stream) = stream {
                let error =
                    tokio::time::timeout(std::time::Duration::from_secs(5), stream.collect())
                        .await
                        .expect("cancelled stream should complete")
                        .expect_err("host retirement should terminate the pending request");
                assert_eq!(error.to_string(), "Cancelled");
            }
        }
    }

    #[tokio::test]
    async fn bounded_host_shutdown_cancels_active_tool_work() {
        let agent = Arc::new(
            Agent::builder()
                .provider(mimir_test_support::NoopProvider::new())
                .tool(PendingDeadlineTool)
                .build()
                .expect("agent should build"),
        );
        let running_agent = Arc::clone(&agent);
        let running = tokio::spawn(async move {
            running_agent
                .execute_tool_once("PendingDeadline", json!({}))
                .await
                .expect("cancelled tool should return a result")
        });
        while agent.runtime.active_run_cancel.lock().is_none() {
            tokio::task::yield_now().await;
        }

        let outcome = agent
            .shutdown_for_host(std::time::Duration::from_secs(5))
            .await;
        assert!(outcome.cleanup_completed());
        assert!(agent.runtime.active_run_cancel.lock().is_none());
        assert!(outcome.active_run_cancel_requested);
        let result = tokio::time::timeout(std::time::Duration::from_secs(1), running)
            .await
            .expect("active tool should stop")
            .expect("tool task should join");
        assert!(result.is_error);
        assert!(result.result.to_ascii_lowercase().contains("cancel"));
    }
}
