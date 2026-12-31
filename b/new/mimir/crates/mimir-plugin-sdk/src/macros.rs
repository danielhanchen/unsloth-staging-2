// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

/// Exports the listed callback domains; each activation owns one plugin that concurrent callbacks borrow.
#[macro_export]
macro_rules! export {
    ($plugin:ty, tools: [$($tool:ty),* $(,)?] $(, $domain:ident)* $(,)?) => {
        $crate::export!(@plugin $plugin, [$($tool),*] $(, $domain)*);
    };
    ($plugin:ty $(, $domain:ident)* $(,)?) => {
        $crate::export!(@plugin $plugin, [] $(, $domain)*);
    };
    (@plugin $plugin:ty, [$($tool:ty),*] $(, $domain:ident)*) => {
        mod __mimir_plugin {
            use super::*;
            struct Adapter;
            ::std::thread_local! {
                static STATE: ::std::cell::OnceCell<::std::rc::Rc<$plugin>> = const { ::std::cell::OnceCell::new() };
                static TOOLS: ::std::cell::RefCell<Option<$crate::raw::tool_catalog::Registration>> = const { ::std::cell::RefCell::new(None) };
            }
            fn state() -> ::std::rc::Rc<$plugin> {
                STATE.with(|state| state.get().expect("plugin is activated").clone())
            }
            impl $crate::exports::lifecycle::Guest for Adapter {
                async fn activate(context: &$crate::CallContext) {
                    #[cfg(target_os = "wasi")]
                    $crate::__initialize_wasi();
                    let Some(plugin) = $crate::__cancellable(context, <$plugin as $crate::Plugin>::activate(context)).await else { return };
                    let plugin = plugin.unwrap_or_else(|error| panic!("plugin activation failed: {error}"));
                    STATE.with(|state| assert!(state.set(::std::rc::Rc::new(plugin)).is_ok(), "plugin activates once"));
                    let tools: ::std::vec::Vec<$crate::raw::tool_catalog::Contribution> =
                        ::std::vec![$($crate::tool::__contribution::<$tool>()),*];
                    // Runtime activations have no Tool Catalog; tools appear in sessions.
                    if !tools.is_empty() && $crate::has($crate::Capability::ToolCatalog) {
                        let registration = $crate::raw::tool_catalog::publish(tools)
                            .unwrap_or_else(|error| panic!("tool publication failed: {error}"));
                        TOOLS.with(|slot| *slot.borrow_mut() = Some(registration));
                    }
                }
            }
            $crate::export_raw!(Adapter);
            $crate::export!(@route $plugin, [$($tool),*], no, [$($domain),*]);
        }
    };
    // Typed tools and `tool_execution` share one tool-execution export.
    (@route $plugin:ty, $tools:tt, $raw:ident, [tool_execution $(, $rest:ident)*]) => {
        $crate::export!(@route $plugin, $tools, yes, [$($rest),*]);
    };
    (@route $plugin:ty, $tools:tt, $raw:ident, [$domain:ident $(, $rest:ident)*]) => {
        $crate::export!(@domain $plugin, $domain);
        $crate::export!(@route $plugin, $tools, $raw, [$($rest),*]);
    };
    (@route $plugin:ty, $tools:tt, $raw:ident, []) => {
        $crate::export!(@tools $plugin, $tools, $raw);
    };
    (@tools $plugin:ty, [], yes) => {
        $crate::export!(@domain $plugin, tool_execution);
    };
    (@tools $plugin:ty, [], no) => {};
    (@untyped yes, $plugin:ty, $plugin_state:ident, $context:ident, $name:ident, $input:ident) => {
        $crate::__cancellable($context, <$plugin as $crate::ToolExecution>::intercept_tool_execution(&$plugin_state, $context, &$name, $input))
            .await
            .unwrap_or_else(|| Err("plugin operation cancelled".into()))
    };
    (@untyped no, $plugin:ty, $plugin_state:ident, $context:ident, $name:ident, $input:ident) => {
        Err(format!("no tool is registered for handler {}", $name))
    };
    (@tools $plugin:ty, [$($tool:ty),+], $raw:ident) => {
        impl $crate::exports::tool_execution_handler::Guest for Adapter {
            async fn intercept_tool_execution(handler: &$crate::raw::agent_handlers::AgentInterceptor, context: &$crate::CallContext, input: $crate::raw::agent_types::ToolExecution) -> Result<$crate::raw::agent_types::ToolResult, String> {
                let plugin = state();
                let name = handler.id();
                $(
                    if name == <$tool as $crate::Tool>::NAME {
                        return $crate::__cancellable(context, $crate::tool::__run::<$tool>(&plugin, context, input.input))
                            .await
                            .ok_or_else(|| "plugin operation cancelled".into());
                    }
                )+
                $crate::export!(@untyped $raw, $plugin, plugin, context, name, input)
            }
        }
        $crate::export_raw!(@domain Adapter, tool_execution_handler);
    };
    (@domain $plugin:ty, provider) => {
        impl $crate::exports::provider_handler::Guest for Adapter {
            fn get_provider() -> $crate::raw::provider_handlers::Provider {
                $crate::raw::provider_handlers::Provider::new()
            }
            async fn infer(
                handler: &$crate::raw::provider_handlers::Provider,
                context: &$crate::CallContext,
                invocation: $crate::exports::provider_handler::Invocation,
                request: $crate::raw::agent_types::ModelRequest,
            ) -> Result<$crate::exports::provider_handler::Response, String> {
                $crate::__cancellable(
                    context,
                    <$plugin as $crate::ModelProvider>::infer(&state(), context, invocation, request),
                )
                .await
                .unwrap_or_else(|| Err("provider inference cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, provider_handler);
    };

    (@domain $plugin:ty, bus) => {
        impl $crate::exports::bus_provider::Guest for Adapter {
            async fn handle(context: &$crate::CallContext, service: String, method: String, input: $crate::raw::json::JsonValue) -> Result<$crate::raw::json::JsonValue, String> {
                let input = $crate::json::decode(input)?;
                $crate::__cancellable(context, <$plugin as $crate::BusProvider>::handle(&state(), context, &service, &method, input)).await.unwrap_or_else(|| Err("plugin service call cancelled".into())).map($crate::json::encode)
            }
        }
        $crate::export_raw!(@domain Adapter, bus_provider);
    };
    (@domain $plugin:ty, frontend) => {
        impl $crate::exports::frontend::Guest for Adapter {
            async fn run(context: &$crate::CallContext) -> Result<(), String> {
                $crate::__cancellable(context, <$plugin as $crate::Frontend>::run(&state(), context)).await.unwrap_or_else(|| Err("frontend cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, frontend);
    };
    (@domain $plugin:ty, services) => {
        impl $crate::exports::service_handler::Guest for Adapter {
            async fn run(context: &$crate::CallContext, name: String, input: $crate::raw::json::JsonValue) -> Result<(), String> {
                $crate::__cancellable(context, <$plugin as $crate::Services>::run_service(&state(), context, &name, input)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, service_handler);
    };
    (@domain $plugin:ty, commands) => {
        impl $crate::exports::human_command_handler::Guest for Adapter {
            fn get_handler() -> $crate::raw::command_handlers::HumanCommand { $crate::raw::command_handlers::HumanCommand::new() }
            async fn execute_command(_: &$crate::raw::command_handlers::HumanCommand, context: &$crate::CallContext, request: $crate::exports::human_command_handler::CommandRequest) -> Result<$crate::exports::human_command_handler::CommandOutcome, String> {
                $crate::__cancellable(context, <$plugin as $crate::Commands>::command(&state(), context, request)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, human_command_handler);
    };
    (@domain $plugin:ty, lazy_skills) => {
        impl $crate::exports::lazy_skill_handler::Guest for Adapter {
            fn get_handler() -> $crate::raw::skill_handlers::LazySkill { $crate::raw::skill_handlers::LazySkill::new() }
            async fn load_skill(_: &$crate::raw::skill_handlers::LazySkill, context: &$crate::CallContext, request: $crate::exports::lazy_skill_handler::PromptRequest) -> Result<String, String> {
                $crate::__cancellable(context, <$plugin as $crate::LazySkills>::load_skill(&state(), context, request)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, lazy_skill_handler);
    };
    (@domain $plugin:ty, observations) => {
        impl $crate::exports::session_observer::Guest for Adapter {
            async fn observe(context: &$crate::CallContext, observation: $crate::raw::session_observation::Observation) {
                let _ = $crate::__cancellable(context, <$plugin as $crate::Observations>::observe(&state(), context, observation)).await;
            }
        }
        $crate::export_raw!(@domain Adapter, session_observer);
    };
    (@domain $plugin:ty, tui) => {
        impl $crate::exports::tui_input_handler::Guest for Adapter {
            async fn input(handler: &$crate::raw::tui_broker::InputHandler, context: &$crate::CallContext, surface: &$crate::raw::tui_broker::SurfaceHandle, event: $crate::raw::tui_broker::InputEvent) -> Result<$crate::raw::tui_broker::Disposition, String> {
                $crate::__cancellable(context, <$plugin as $crate::Tui>::input(&state(), context, handler, surface, event)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, tui_input_handler);
    };

    (@domain $plugin:ty, completions) => {
        impl $crate::exports::completion_handler::Guest for Adapter {
            async fn complete(
                _: &$crate::raw::composer::CompletionProvider,
                context: &$crate::CallContext,
                request: $crate::exports::completion_handler::Request,
            ) -> Result<Vec<$crate::exports::completion_handler::Candidate>, String> {
                $crate::__cancellable(context, <$plugin as $crate::Completions>::complete(&state(), context, request)).await.unwrap_or_else(|| Err("completion cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, completion_handler);
    };
    (@domain $plugin:ty, turn_input) => {
        impl $crate::exports::turn_input_handler::Guest for Adapter {
            async fn intercept_turn_input(handler: &$crate::raw::agent_handlers::AgentInterceptor, context: &$crate::CallContext, input: $crate::raw::agent_types::TurnInput) -> Result<$crate::raw::agent_types::TurnInputOutcome, String> {
                $crate::__cancellable(context, <$plugin as $crate::TurnInput>::intercept_turn_input(&state(), context, &handler.id(), input)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, turn_input_handler);
    };
    (@domain $plugin:ty, model_request) => {
        impl $crate::exports::model_request_handler::Guest for Adapter {
            async fn intercept_model_request(handler: &$crate::raw::agent_handlers::AgentInterceptor, context: &$crate::CallContext, request: $crate::raw::agent_types::ModelRequest) -> Result<$crate::raw::agent_types::ModelRequestOutcome, String> {
                $crate::__cancellable(context, <$plugin as $crate::ModelRequest>::intercept_model_request(&state(), context, &handler.id(), request)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, model_request_handler);
    };
    (@domain $plugin:ty, model_response_stream) => {
        impl $crate::exports::model_response_stream_handler::Guest for Adapter {
            async fn intercept_model_response_stream(handler: &$crate::raw::agent_handlers::AgentInterceptor, context: &$crate::CallContext) -> Result<$crate::raw::agent_types::ModelResponseStream, String> {
                $crate::__cancellable(context, <$plugin as $crate::ModelResponseStream>::intercept_model_response_stream(&state(), context, &handler.id())).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, model_response_stream_handler);
    };
    (@domain $plugin:ty, tool_pre_execution) => {
        impl $crate::exports::tool_pre_execution_handler::Guest for Adapter {
            async fn intercept_tool_pre_execution(handler: &$crate::raw::agent_handlers::AgentInterceptor, context: &$crate::CallContext, input: $crate::raw::agent_types::ToolPreExecution) -> Result<$crate::raw::agent_types::ToolPreExecutionOutcome, String> {
                $crate::__cancellable(context, <$plugin as $crate::ToolPreExecution>::intercept_tool_pre_execution(&state(), context, &handler.id(), input)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, tool_pre_execution_handler);
    };
    (@domain $plugin:ty, tool_execution) => {
        impl $crate::exports::tool_execution_handler::Guest for Adapter {
            async fn intercept_tool_execution(handler: &$crate::raw::agent_handlers::AgentInterceptor, context: &$crate::CallContext, input: $crate::raw::agent_types::ToolExecution) -> Result<$crate::raw::agent_types::ToolResult, String> {
                $crate::__cancellable(context, <$plugin as $crate::ToolExecution>::intercept_tool_execution(&state(), context, &handler.id(), input)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, tool_execution_handler);
    };
    (@domain $plugin:ty, tool_post_execution) => {
        impl $crate::exports::tool_post_execution_handler::Guest for Adapter {
            async fn intercept_tool_post_execution(handler: &$crate::raw::agent_handlers::AgentInterceptor, context: &$crate::CallContext, input: $crate::raw::agent_types::ToolPostExecution) -> Result<$crate::raw::agent_types::ToolPostExecution, String> {
                $crate::__cancellable(context, <$plugin as $crate::ToolPostExecution>::intercept_tool_post_execution(&state(), context, &handler.id(), input)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, tool_post_execution_handler);
    };
    (@domain $plugin:ty, turn_stopping) => {
        impl $crate::exports::turn_stopping_handler::Guest for Adapter {
            async fn intercept_turn_stopping(handler: &$crate::raw::agent_handlers::AgentInterceptor, context: &$crate::CallContext, input: $crate::raw::agent_types::TurnStopping) -> Result<$crate::raw::agent_types::TurnStoppingOutcome, String> {
                $crate::__cancellable(context, <$plugin as $crate::TurnStopping>::intercept_turn_stopping(&state(), context, &handler.id(), input)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, turn_stopping_handler);
    };
    (@domain $plugin:ty, shell_launch) => {
        impl $crate::exports::shell_launch_handler::Guest for Adapter {
            async fn intercept_shell_launch(handler: &$crate::raw::agent_handlers::AgentInterceptor, context: &$crate::CallContext, launch: $crate::raw::agent_types::ShellLaunch) -> Result<Option<$crate::raw::agent_types::ShellLauncher>, String> {
                $crate::__cancellable(context, <$plugin as $crate::ShellLaunch>::intercept_shell_launch(&state(), context, &handler.id(), launch)).await.unwrap_or_else(|| Err("plugin operation cancelled".into()))
            }
        }
        $crate::export_raw!(@domain Adapter, shell_launch_handler);
    };
}
