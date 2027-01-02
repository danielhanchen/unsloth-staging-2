// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use mimir_agent::ToolInvocationBroker;
use mimir_plugin::{
    GuestAgentInterceptorCallback, GuestInterceptor, ToolCatalogDescriptor, ToolCatalogMutation,
    ToolCatalogService, agent_types as wit,
};
use mimir_runtime::UseGate;
use mimir_tools::{
    PermissionLevel, PinnedTool, Tool, ToolCatalog, ToolContext, ToolContract, ToolPresentation,
    ToolResult,
};
use serde_json::Value;

use super::guest_interception_codec::{
    json_from_wit, json_to_wit, tool_result_from_wit, tool_result_to_wit,
};

pub(crate) fn service(catalog: ToolCatalog) -> ToolCatalogService {
    ToolCatalogService::new(
        catalog,
        move |mutation: ToolCatalogMutation, guest, gate, publication| {
            let predecessor = Arc::clone(&mutation.predecessor);

            let generation = Arc::clone(&mutation.generation);
            let tool = Arc::new(GuestTool::new(
                mutation.callback,
                mutation.descriptor,
                guest,
                gate,
                publication,
                predecessor.clone(),
                generation,
            )?);
            Ok((tool, predecessor))
        },
    )
}

pub(crate) fn callback_context(context: &ToolContext) -> Result<ToolContext, String> {
    let mut context = context.clone();
    context.extensions = context.extensions.fork();
    let invocation = invocation(context.clone(), None)?;
    context.extensions.insert(invocation);
    Ok(context)
}

pub(crate) fn invocation(
    context: ToolContext,
    owner: Option<Arc<dyn mimir_plugin::session_control::PluginSession>>,
) -> Result<mimir_plugin::ToolInvocation, String> {
    let broker = context
        .extensions
        .get::<ToolInvocationBroker>()
        .ok_or("tool invocation broker is unavailable")?;
    let snapshot = broker.snapshot();
    let definitions = snapshot
        .definitions()
        .into_iter()
        .map(|definition| {
            Ok(wit::ToolDefinition {
                name: definition.name,
                description: definition.description,
                input_schema: json_to_wit(&definition.input_schema)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut context = context;
    context.extensions = context.extensions.fork();
    context.extensions.remove::<mimir_plugin::ToolInvocation>();
    Ok(mimir_plugin::ToolInvocation::new(
        snapshot,
        definitions,
        context,
        move |tool, input, context| {
            let broker = broker.clone();
            let owner = owner.clone();
            async move {
                let _owner = owner;
                let result = Box::pin(broker.invoke(tool, json_from_wit(input)?, context)).await;
                tool_result_to_wit(&result)
            }
        },
    ))
}

struct GuestTool {
    callback: GuestAgentInterceptorCallback,
    contract: ToolContract,
    permission_level: PermissionLevel,
    presentation: ToolPresentation,
    guest: GuestInterceptor,
    gate: UseGate,
    publication: Arc<AtomicBool>,
    predecessor: Arc<Mutex<Option<PinnedTool>>>,

    generation: Arc<Mutex<Option<mimir_tools::ToolGeneration>>>,
}

impl GuestTool {
    fn new(
        callback: GuestAgentInterceptorCallback,
        descriptor: ToolCatalogDescriptor,
        guest: GuestInterceptor,
        gate: UseGate,
        publication: Arc<AtomicBool>,
        predecessor: Arc<Mutex<Option<PinnedTool>>>,

        generation: Arc<Mutex<Option<mimir_tools::ToolGeneration>>>,
    ) -> Result<Self, String> {
        let schema = json_from_wit(descriptor.input_schema)?;
        let presentation =
            super::guest_presentation_codec::presentation_from_wit(descriptor.presentation);
        if presentation.title.trim().is_empty() {
            return Err("guest tool presentation requires a nonempty title".to_string());
        }
        Ok(Self {
            callback,
            contract: ToolContract {
                name: descriptor.name,
                summary: descriptor.summary,
                usage: descriptor.usage,
                schema,
                examples: descriptor.examples,
                recovery: descriptor.recovery,
            },
            permission_level: match descriptor.permission_level {
                mimir_plugin::tool_catalog::PermissionLevel::None => PermissionLevel::None,
                mimir_plugin::tool_catalog::PermissionLevel::ReadOnly => PermissionLevel::ReadOnly,
                mimir_plugin::tool_catalog::PermissionLevel::Write => PermissionLevel::Write,
                mimir_plugin::tool_catalog::PermissionLevel::Execute => PermissionLevel::Execute,
            },
            presentation,
            guest,
            gate,
            publication,
            predecessor,

            generation,
        })
    }
}

#[async_trait]
impl Tool for GuestTool {
    fn name(&self) -> &str {
        &self.contract.name
    }

    fn presentation(&self, _input: &Value) -> ToolPresentation {
        self.presentation.clone()
    }

    fn input_schema(&self) -> Value {
        self.contract.schema.clone()
    }

    fn permission_level(&self) -> PermissionLevel {
        self.permission_level
    }

    /// A guest wrapping a built-in file tool keeps that tool's place in its batch's call order.
    fn orders_file_access(&self) -> bool {
        self.predecessor
            .lock()
            .expect("guest predecessor pin mutex poisoned")
            .as_ref()
            .is_some_and(|predecessor| predecessor.tool().orders_file_access())
    }

    fn is_available(&self) -> bool {
        self.gate.is_accepting() && self.publication.load(Ordering::Acquire)
    }

    fn outage(&self) -> Option<String> {
        self.guest.outage()
    }

    fn contract(&self) -> ToolContract {
        self.contract.clone()
    }

    async fn execute(&self, input: Value, context: &ToolContext) -> ToolResult {
        if !self.publication.load(Ordering::Acquire) {
            return ToolResult::error("Guest tool activation is not published");
        }
        let predecessor = self
            .predecessor
            .lock()
            .expect("guest predecessor pin mutex poisoned")
            .clone();
        let Ok(_lease) = self.gate.acquire() else {
            return ToolResult::error("Guest tool activation is retiring");
        };
        let execution = wit::ToolExecution {
            tool_call_id: context
                .tool_call_id
                .clone()
                .unwrap_or_else(|| "guest-tool".to_string()),
            tool_name: self.name().to_string(),
            input: match json_to_wit(&input) {
                Ok(input) => input,
                Err(error) => return ToolResult::error(error),
            },
        };
        let invocation_cancel = context.cancel_token.child_token();
        let mut callback_context = context.clone();
        callback_context.cancel_token = invocation_cancel.clone();

        callback_context.extensions = callback_context.extensions.fork();
        if let Some(predecessor) = predecessor {
            callback_context.extensions.insert(predecessor);
        }
        match invocation(callback_context.clone(), None) {
            Ok(invocation) => callback_context.extensions.insert(invocation),
            Err(error) => return ToolResult::error(error),
        }
        let generation = self
            .generation
            .lock()
            .expect("guest tool generation mutex poisoned")
            .expect("guest tool generation is assigned before publication");
        let invocation = self.guest.execute_contributed_tool_at_generation(
            self.callback,
            execution,
            callback_context,
            generation,
        );
        tokio::pin!(invocation);
        let outcome = tokio::select! {
            biased;
            outcome = &mut invocation => outcome,
            () = self.gate.closed() => {
                invocation_cancel.cancel();
                Err("Guest tool activation is retiring".to_string())
            }
        };
        match outcome.and_then(tool_result_from_wit) {
            Ok(result) => result,
            Err(error) => ToolResult::error(error),
        }
    }
}
