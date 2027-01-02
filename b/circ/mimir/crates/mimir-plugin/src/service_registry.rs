// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::BTreeSet;

#[cfg(test)]
use std::path::Path;

use mimir_runtime::ComponentSpec;
use wasmtime::{Engine, component};

use crate::{
    carrier::{
        AGENT_RUNTIME_SERVICE, GuestStore, HUMAN_COMMANDS_SERVICE, PROVIDER_CATALOG_SERVICE,
        TOOL_CATALOG_SERVICE, bindings,
    },
    foundation::{PLUGIN_RUNTIME_SERVICE, PLUGIN_STATE_SERVICE, PROMPT_CONTEXT_SERVICE},
    host_system::HOST_SYSTEM_SERVICE,
    mcp_runtime::MCP_RUNTIME_SERVICE,
    model_runtime::MODEL_RUNTIME_SERVICE,
    tui::TUI_BROKER_SERVICE,
    usage::USAGE_QUERY_SERVICE,
};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum HostImport {
    WasiP2,
    WasiP3,
    WasiHttpP2,
    WasiHttpP3,
    Process,
    HostPaths,
    PluginRuntime,
    PluginServices,
    PluginState,
    PromptContext,
    HumanCommands,
    SessionControl,
    AgentRuntime,
    AgentInterception,
    ToolCatalog,
    ToolInvocation,
    ModelRuntime,
    ProviderCatalog,
    McpRuntime,
    TuiBroker,

    Composer,

    UsageQuery,
    Bus,
    CommandHandlers,
    SkillHandlers,
    AgentHandlers,
}

#[derive(Clone, Copy)]
struct ImportEntry {
    interface: &'static str,
    service: Option<HostImport>,
    #[allow(dead_code)]
    fixture: &'static str,
}

const fn entry(interface: &'static str, service: HostImport, fixture: &'static str) -> ImportEntry {
    ImportEntry {
        interface,
        service: Some(service),
        fixture,
    }
}

const IMPORT_REGISTRY: [ImportEntry; 29] = [
    entry(
        "mimir:host/host-paths@2.0.0",
        HostImport::HostPaths,
        "sdk_lifecycle",
    ),
    entry(
        "mimir:host/process@2.0.0",
        HostImport::Process,
        "host_system_process",
    ),
    entry(
        "mimir:plugin-core/plugin-runtime@3.0.0",
        HostImport::PluginRuntime,
        "issue_31_policy",
    ),
    entry(
        "mimir:services/plugin-services@2.0.0",
        HostImport::PluginServices,
        "sdk_lifecycle",
    ),
    entry(
        "mimir:state/plugin-state@3.0.0",
        HostImport::PluginState,
        "issue_31_policy",
    ),
    entry(
        "mimir:prompt/prompt-context@3.0.0",
        HostImport::PromptContext,
        "prompt_context",
    ),
    entry(
        "mimir:commands/human-commands@4.0.0",
        HostImport::HumanCommands,
        "human_command",
    ),
    entry(
        "mimir:sessions/session-control@17.0.0",
        HostImport::SessionControl,
        "session_control",
    ),
    ImportEntry {
        interface: "mimir:observations/session-observation@10.0.0",
        service: None,
        fixture: "issue_31_policy",
    },
    entry(
        "mimir:agents/agent-runtime@2.0.0",
        HostImport::AgentRuntime,
        "agent_runtime",
    ),
    entry(
        "mimir:agent/agent-interception@8.0.0",
        HostImport::AgentInterception,
        "agent_interceptor",
    ),
    entry(
        "mimir:tools/tool-invocation@15.0.0",
        HostImport::ToolInvocation,
        "tool_catalog",
    ),
    entry(
        "mimir:tool-catalog/tool-catalog@6.0.0",
        HostImport::ToolCatalog,
        "tool_catalog",
    ),
    entry(
        "mimir:model/model-runtime@5.0.0",
        HostImport::ModelRuntime,
        "model_runtime",
    ),
    entry(
        "mimir:model-configuration/model-configuration@1.0.0",
        HostImport::ModelRuntime,
        "model_runtime",
    ),
    entry(
        "mimir:model-provider/provider-handlers@5.0.0",
        HostImport::ProviderCatalog,
        "provider_contribution",
    ),
    entry(
        "mimir:model-provider/provider-catalog@5.0.0",
        HostImport::ProviderCatalog,
        "provider_contribution",
    ),
    entry(
        "mimir:mcp/mcp-runtime@2.0.0",
        HostImport::McpRuntime,
        "mcp_runtime",
    ),
    entry(
        "mimir:tui/tui-broker@9.0.0",
        HostImport::TuiBroker,
        "src/tui_broker_import.wat",
    ),
    entry(
        "mimir:tui/composer@9.0.0",
        HostImport::Composer,
        "src/tui_broker_import.wat",
    ),
    entry(
        "mimir:usage/aggregate-usage@1.0.0",
        HostImport::UsageQuery,
        "src/usage_query_import.wat",
    ),
    entry("mimir:bus/bus@1.0.0", HostImport::Bus, "bus_consumer"),
    entry(
        "mimir:commands/command-handlers@4.0.0",
        HostImport::CommandHandlers,
        "human_command",
    ),
    entry(
        "mimir:prompt/skill-handlers@3.0.0",
        HostImport::SkillHandlers,
        "prompt_context",
    ),
    entry(
        "mimir:agent/agent-handlers@8.0.0",
        HostImport::AgentHandlers,
        "agent_interceptor",
    ),
    ImportEntry {
        interface: "mimir:agent/agent-types@8.0.0",
        service: None,
        fixture: "agent_interceptor",
    },
    ImportEntry {
        interface: "mimir:json/types@1.0.0",
        service: None,
        fixture: "model_runtime",
    },
    ImportEntry {
        interface: "mimir:input/types@2.0.0",
        service: None,
        fixture: "human_command",
    },
    ImportEntry {
        interface: "mimir:presentation/types@4.0.0",
        service: None,
        fixture: "tool_catalog",
    },
];

impl HostImport {
    pub(crate) const fn is_host_system(self) -> bool {
        matches!(
            self,
            Self::WasiP2
                | Self::WasiP3
                | Self::WasiHttpP2
                | Self::WasiHttpP3
                | Self::Process
                | Self::HostPaths
        )
    }

    pub(crate) const fn diagnostic_name(self) -> &'static str {
        match self {
            import if import.is_host_system() => "Host System",
            Self::PluginRuntime | Self::PluginServices => "Plugin Runtime",
            Self::PluginState => "Plugin State",
            Self::PromptContext => "Prompt and Context Registry",
            Self::HumanCommands => "Human Command Registry",
            Self::SessionControl => "Session Control",
            Self::AgentRuntime | Self::AgentInterception => "Agent Runtime",
            Self::ToolCatalog => "Tool Catalog",
            Self::ToolInvocation => "Tool Invocation",
            Self::ModelRuntime => "Model Runtime",
            Self::ProviderCatalog => "Model Provider Catalog",

            Self::McpRuntime => "MCP Runtime",

            Self::TuiBroker | Self::Composer => "TUI Broker",

            Self::UsageQuery => "Aggregate Usage",
            Self::Bus => "Plugin Bus",

            Self::CommandHandlers => "Command Handlers",
            Self::SkillHandlers => "Skill Handlers",
            Self::AgentHandlers => "Agent Handlers",
            _ => "Host System",
        }
    }

    /// Services present in every root are required; the plugin activates without the optional ones.
    fn add_requirement(self, spec: ComponentSpec) -> ComponentSpec {
        match self {
            import if import.is_host_system() => spec.require(HOST_SYSTEM_SERVICE),
            Self::PluginRuntime | Self::PluginServices => spec.require(PLUGIN_RUNTIME_SERVICE),
            Self::PluginState => spec.require(PLUGIN_STATE_SERVICE),
            Self::SessionControl | Self::ToolInvocation => {
                spec.require(crate::session_control::SESSION_CONTROL_SERVICE)
            }
            Self::PromptContext => spec.optional(PROMPT_CONTEXT_SERVICE),
            Self::HumanCommands => spec.optional(HUMAN_COMMANDS_SERVICE),
            Self::AgentRuntime | Self::AgentInterception => spec.optional(AGENT_RUNTIME_SERVICE),
            Self::ToolCatalog => spec.optional(TOOL_CATALOG_SERVICE),
            Self::ModelRuntime => spec.optional(MODEL_RUNTIME_SERVICE),
            Self::ProviderCatalog => spec.optional(PROVIDER_CATALOG_SERVICE),
            Self::McpRuntime => spec.optional(MCP_RUNTIME_SERVICE),
            Self::TuiBroker | Self::Composer => spec.optional(TUI_BROKER_SERVICE),
            Self::UsageQuery => spec.optional(USAGE_QUERY_SERVICE),
            // The manifest `[services]` declare the bus Services.
            Self::Bus | Self::CommandHandlers | Self::SkillHandlers | Self::AgentHandlers => spec,
            _ => spec.require(HOST_SYSTEM_SERVICE),
        }
    }

    pub(crate) fn add_to_linker(
        self,
        linker: &mut component::Linker<GuestStore>,
    ) -> Result<(), String> {
        use bindings::mimir::{
            agent, agents, bus, commands, host, mcp, model, model_configuration, model_provider,
            plugin_core, prompt, services, sessions, state, tool_catalog, tools, tui, usage,
        };
        // All generated implementations share this store; each arm links only the interface the component imports.
        macro_rules! link {
            ($package:ident::$interface:ident) => {
                $package::$interface::add_to_linker::<_, component::HasSelf<GuestStore>>(
                    linker,
                    |store| store,
                )
            };
        }
        let result = match self {
            Self::WasiP2 => wasmtime_wasi::p2::add_to_linker_async(linker),
            Self::WasiP3 => wasmtime_wasi::p3::add_to_linker(linker),
            Self::WasiHttpP2 => wasmtime_wasi_http::p2::add_only_http_to_linker_async(linker),
            Self::WasiHttpP3 => wasmtime_wasi_http::p3::add_to_linker(linker),
            Self::HostPaths => link!(host::host_paths),
            Self::Process => link!(host::process),
            Self::PluginRuntime => link!(plugin_core::plugin_runtime),
            Self::PluginServices => link!(services::plugin_services),
            Self::PluginState => link!(state::plugin_state),
            Self::PromptContext => link!(prompt::prompt_context),
            Self::HumanCommands => link!(commands::human_commands),
            Self::SessionControl => link!(sessions::session_control),
            Self::AgentRuntime => link!(agents::agent_runtime),
            Self::AgentInterception => link!(agent::agent_interception),
            Self::ToolInvocation => link!(tools::tool_invocation),
            Self::ToolCatalog => link!(tool_catalog::tool_catalog),
            Self::ModelRuntime => {
                link!(model::model_runtime).map_err(|error| error.to_string())?;
                link!(model_configuration::model_configuration)
            }
            Self::ProviderCatalog => {
                link!(model_provider::provider_handlers).map_err(|error| error.to_string())?;
                link!(model_provider::provider_catalog)
            }
            Self::McpRuntime => link!(mcp::mcp_runtime),
            Self::TuiBroker => link!(tui::tui_broker),

            Self::Composer => link!(tui::composer),

            Self::UsageQuery => link!(usage::aggregate_usage),
            Self::Bus => link!(bus::bus),
            Self::CommandHandlers => link!(commands::command_handlers),
            Self::SkillHandlers => link!(prompt::skill_handlers),
            Self::AgentHandlers => link!(agent::agent_handlers),
        };
        result.map_err(|error| error.to_string())
    }
}

fn wasi_import(name: &str) -> Option<HostImport> {
    let (interface, version) = name.strip_prefix("wasi:")?.rsplit_once('@')?;
    let version = semver::Version::parse(version).ok()?;
    if version.major != 0 || !version.pre.is_empty() {
        return None;
    }
    match (version.minor, interface.starts_with("http/")) {
        (2, false) => Some(HostImport::WasiP2),
        (3, false) => Some(HostImport::WasiP3),
        (2, true) => Some(HostImport::WasiHttpP2),
        (3, true) => Some(HostImport::WasiHttpP3),
        _ => None,
    }
}

/// Shared value types convey no authority; a resource still needs the service's linker registration.
fn needs_runtime_import(engine: &Engine, item: &component::types::ComponentItem) -> bool {
    use component::types::ComponentItem;
    match item {
        ComponentItem::Type(_) => false,
        ComponentItem::ComponentInstance(instance) => instance
            .exports(engine)
            .any(|(_, export)| needs_runtime_import(engine, &export.ty)),
        _ => true,
    }
}

/// A matching name is not proof of compatibility; linking still checks every function and resource.
pub(crate) fn compatible_interface(requested: &str, supported: &str) -> bool {
    if requested == supported {
        return true;
    }
    let (Some((name, requested)), Some((expected, supported))) =
        (requested.rsplit_once('@'), supported.rsplit_once('@'))
    else {
        return false;
    };
    if name != expected {
        return false;
    }
    let (Ok(requested), Ok(supported)) = (
        semver::Version::parse(requested),
        semver::Version::parse(supported),
    ) else {
        return false;
    };
    requested.pre.is_empty()
        && supported.pre.is_empty()
        && requested.major == supported.major
        && (requested.major != 0
            || (requested.minor == supported.minor
                && (requested.minor != 0 || requested.patch == supported.patch)))
}

pub(crate) fn unsupported_interface<'a>(
    direction: &str,
    requested: &str,
    supported: impl IntoIterator<Item = &'a str>,
) -> String {
    let identity = requested.split('@').next().unwrap_or(requested);
    if let Some(supported) = supported
        .into_iter()
        .find(|name| name.split('@').next() == Some(identity))
    {
        format!("unsupported {direction} {requested:?}; supported compatible line: {supported}")
    } else {
        format!("unsupported {direction} {requested:?}; no host contract provides this interface")
    }
}

pub(crate) fn inspect_imports(
    engine: &Engine,
    component: &component::Component,
) -> Result<Vec<HostImport>, String> {
    let mut imports = BTreeSet::new();
    for (name, import) in component.component_type().imports(engine) {
        if let Some(import) = wasi_import(name) {
            imports.insert(import);
            continue;
        }
        let Some(entry) = IMPORT_REGISTRY
            .iter()
            .find(|entry| compatible_interface(name, entry.interface))
        else {
            return Err(unsupported_interface(
                "Component import",
                name,
                IMPORT_REGISTRY.iter().map(|entry| entry.interface),
            ));
        };
        if let Some(service) = entry.service
            && needs_runtime_import(engine, &import.ty)
        {
            imports.insert(service);
        }
    }
    Ok(imports.into_iter().collect())
}

pub(crate) fn requirements(imports: &[HostImport]) -> ComponentSpec {
    imports
        .iter()
        .copied()
        .fold(ComponentSpec::new(), |spec, import| {
            import.add_requirement(spec)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_identity_linking_and_fixtures_are_exhaustive() {
        let interfaces = IMPORT_REGISTRY
            .iter()
            .map(|entry| entry.interface)
            .collect::<BTreeSet<_>>();
        assert_eq!(interfaces.len(), IMPORT_REGISTRY.len());
        assert!(interfaces.iter().all(|name| {
            name.rsplit_once('@')
                .is_some_and(|(_, version)| semver::Version::parse(version).is_ok())
        }));
        for entry in IMPORT_REGISTRY {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(entry.fixture);
            let bytes = if path.extension().is_some_and(|extension| extension == "wat") {
                wat::parse_file(&path).expect("valid registry WAT fixture")
            } else {
                mimir_test_support::guest(entry.fixture)
            };
            let mut config = wasmtime::Config::new();
            config
                .wasm_component_model_async(true)
                .concurrency_support(true);
            let engine = Engine::new(&config).unwrap();
            let component = component::Component::new(&engine, bytes).unwrap_or_else(|error| {
                panic!(
                    "cannot compile registry fixture {}: {error}",
                    path.display()
                )
            });
            let imports = component
                .component_type()
                .imports(&engine)
                .map(|(name, _)| name.to_string())
                .collect::<BTreeSet<_>>();
            assert!(
                imports.contains(entry.interface),
                "registry fixture {} must executable-import {}",
                path.display(),
                entry.interface
            );

            if let Some(import) = entry.service {
                let isolated = wat::parse_str(format!(
                    "(component (type $service (instance)) (import {:?} (instance (type $service))))",
                    entry.interface
                ))
                .expect("valid isolated import fixture");
                let isolated = component::Component::new(&engine, isolated)
                    .expect("isolated import fixture compiles");
                let mut linker = component::Linker::<GuestStore>::new(&engine);
                import
                    .add_to_linker(&mut linker)
                    .unwrap_or_else(|error| panic!("cannot link {}: {error}", entry.interface));
                linker.instantiate_pre(&isolated).unwrap_or_else(|error| {
                    panic!("cannot preinstantiate {}: {error}", entry.interface)
                });
            }
        }
    }

    #[test]
    fn wasi_http_links_for_p2_and_p3_components() {
        let mut config = wasmtime::Config::new();
        config
            .wasm_component_model_async(true)
            .concurrency_support(true);
        let engine = Engine::new(&config).unwrap();
        for (version, expected) in [
            ("0.2.0", HostImport::WasiHttpP2),
            ("0.2.12", HostImport::WasiHttpP2),
            ("0.3.0", HostImport::WasiHttpP3),
        ] {
            let bytes = wat::parse_str(format!(
                r#"(component
                    (type $types (instance
                        (export "fields" (type $fields (sub resource)))
                        (type $owned (own $fields))
                        (export "[constructor]fields" (func (result $owned)))))
                    (import "wasi:http/types@{version}" (instance (type $types))))"#,
            ))
            .unwrap();
            let component = component::Component::new(&engine, bytes).unwrap();
            let imports = inspect_imports(&engine, &component).unwrap();
            assert_eq!(imports, [expected], "wasi:http@{version}");
            let mut linker = component::Linker::<GuestStore>::new(&engine);
            for import in imports {
                import.add_to_linker(&mut linker).unwrap();
            }
            linker
                .instantiate_pre(&component)
                .unwrap_or_else(|error| panic!("wasi:http@{version}: {error}"));
        }
    }

    #[test]
    fn compatible_patch_interface_reaches_structural_linking() {
        let mut config = wasmtime::Config::new();
        config
            .wasm_component_model_async(true)
            .concurrency_support(true);
        let engine = Engine::new(&config).unwrap();
        // An empty instance has no service authority, so import a real resource and constructor.
        for version in ["9.0.1", "9.1.0"] {
            let bytes = wat::parse_str(format!(
                r#"(component
                    (type $service (instance
                        (export "input-handler" (type $handler (sub resource)))
                        (type $owned (own $handler))
                        (export "[constructor]input-handler" (func (result $owned)))))
                    (import "mimir:tui/tui-broker@{version}" (instance (type $service))))"#,
            ))
            .unwrap();
            let component = component::Component::new(&engine, bytes).unwrap();
            let imports = inspect_imports(&engine, &component).unwrap();
            assert!(imports.contains(&HostImport::TuiBroker));
            let mut linker = component::Linker::<GuestStore>::new(&engine);
            for import in imports {
                import.add_to_linker(&mut linker).unwrap();
            }
            linker.instantiate_pre(&component).unwrap();
        }
    }

    #[test]
    fn session_control_guest_importing_a_subset_links() {
        let mut config = wasmtime::Config::new();
        config
            .wasm_component_model_async(true)
            .concurrency_support(true);
        let engine = Engine::new(&config).unwrap();
        let bytes = wat::parse_str(
            r#"(component
                (type $service (instance
                    (export "session" (type $session (sub resource)))
                    (type $error (variant
                        (case "closed") (case "not-ready") (case "not-found" string)
                        (case "busy" string) (case "invalid" string) (case "cancelled")
                        (case "failed" string)))
                    (export "session-error" (type $session-error (eq $error)))
                    (export "[method]session.steer"
                        (func (param "self" (borrow $session)) (param "text" string)
                            (result (result (error $session-error)))))
                    (export "[method]session.cancel-all"
                        (func (param "self" (borrow $session))))))
                (import "mimir:sessions/session-control@17.0.0" (instance (type $service))))"#,
        )
        .unwrap();
        let component = component::Component::new(&engine, bytes).unwrap();
        let imports = inspect_imports(&engine, &component).unwrap();
        assert_eq!(imports, [HostImport::SessionControl]);
        let mut linker = component::Linker::<GuestStore>::new(&engine);
        HostImport::SessionControl
            .add_to_linker(&mut linker)
            .unwrap();
        linker.instantiate_pre(&component).unwrap();
    }

    #[test]
    fn tool_invocation_guest_importing_a_subset_links() {
        let mut config = wasmtime::Config::new();
        config
            .wasm_component_model_async(true)
            .concurrency_support(true);
        let engine = Engine::new(&config).unwrap();
        let bytes = wat::parse_str(
            r#"(component
                (type $runtime (instance
                    (export "call-context" (type (sub resource)))))
                (import "mimir:plugin-core/plugin-runtime@3.0.0" (instance $runtime (type $runtime)))
                (alias export $runtime "call-context" (type $call-context))
                (type $service (instance
                    (alias outer 1 $call-context (type $context))
                    (export "call-context" (type $exported (eq $context)))
                    (type $status (enum "queued" "running" "completed" "failed" "deadline"
                        "stopped" "interrupted"))
                    (export "subagent-run-status" (type $status-type (eq $status)))
                    (type $run (record
                        (field "attempt" (option u32)) (field "agent-id" string)
                        (field "agent" string) (field "model" (option string))
                        (field "description" string) (field "status" $status-type)
                        (field "continued" bool) (field "background" bool) (field "turns" u32)
                        (field "timeout-ms" (option u64)) (field "remaining-ms" (option u64))
                        (field "phase" string) (field "tool-uses" u32) (field "tokens" u64)
                        (field "context-percent" (option u8)) (field "compactions" u32)
                        (field "elapsed-ms" u64)))
                    (export "subagent-run-presentation" (type $run-type (eq $run)))
                    (type $update (variant
                        (case "progress" string)
                        (case "stdout" (list u8))
                        (case "stderr" (list u8))
                        (case "run" $run-type)))
                    (export "update" (type $update-type (eq $update)))
                    (type $borrowed (borrow $exported))
                    (export "report"
                        (func (param "context" $borrowed) (param "update" $update-type)
                            (result (result (error string)))))))
                (import "mimir:tools/tool-invocation@15.0.0" (instance (type $service))))"#,
        )
        .unwrap();
        let component = component::Component::new(&engine, bytes).unwrap();
        let imports = inspect_imports(&engine, &component).unwrap();
        assert_eq!(
            imports,
            [HostImport::PluginRuntime, HostImport::ToolInvocation]
        );
        let mut linker = component::Linker::<GuestStore>::new(&engine);
        for import in imports {
            import.add_to_linker(&mut linker).unwrap();
        }
        linker.instantiate_pre(&component).unwrap();
    }

    #[test]
    fn tui_current_guest_links_and_previous_major_is_rejected() {
        let mut config = wasmtime::Config::new();
        config
            .wasm_component_model_async(true)
            .concurrency_support(true);
        let engine = Engine::new(&config).unwrap();
        for version in ["7.0.0", "8.0.0", "9.0.0"] {
            let bytes = wat::parse_str(format!(
                r#"(component
                    (type $service (instance
                        (export "input-handler" (type $handler (sub resource)))
                        (type $owned (own $handler))
                        (export "[constructor]input-handler" (func (result $owned)))
                        (export "[method]input-handler.id"
                            (func (param "self" (borrow $handler)) (result u64)))))
                    (import "mimir:tui/tui-broker@{version}" (instance (type $service))))"#,
            ))
            .unwrap();
            let component = component::Component::new(&engine, bytes).unwrap();
            if version != "9.0.0" {
                assert!(inspect_imports(&engine, &component).is_err(), "{version}");
                continue;
            }
            let imports = inspect_imports(&engine, &component).unwrap();
            assert_eq!(imports, [HostImport::TuiBroker], "{version}");
            let mut linker = component::Linker::<GuestStore>::new(&engine);
            HostImport::TuiBroker.add_to_linker(&mut linker).unwrap();
            linker
                .instantiate_pre(&component)
                .unwrap_or_else(|error| panic!("tui-broker@{version}: {error}"));
        }
    }

    #[test]
    fn superseded_mode_contract_majors_are_rejected_even_for_value_only_imports() {
        let engine = Engine::default();
        for (retired, current) in [
            (
                "mimir:observations/session-observation@7.0.0",
                "mimir:observations/session-observation@10.0.0",
            ),
            (
                "mimir:observations/session-observation@8.0.0",
                "mimir:observations/session-observation@10.0.0",
            ),
            (
                "mimir:sessions/session-control@9.0.0",
                "mimir:sessions/session-control@17.0.0",
            ),
            (
                "mimir:sessions/session-control@10.0.0",
                "mimir:sessions/session-control@17.0.0",
            ),
            (
                "mimir:tools/tool-invocation@7.0.0",
                "mimir:tools/tool-invocation@15.0.0",
            ),
            (
                "mimir:tools/tool-invocation@8.0.0",
                "mimir:tools/tool-invocation@15.0.0",
            ),
            ("mimir:input/types@1.0.0", "mimir:input/types@2.0.0"),
            (
                "mimir:sessions/session-control@13.0.0",
                "mimir:sessions/session-control@17.0.0",
            ),
            (
                "mimir:commands/human-commands@3.0.0",
                "mimir:commands/human-commands@4.0.0",
            ),
            (
                "mimir:tools/tool-invocation@11.0.0",
                "mimir:tools/tool-invocation@15.0.0",
            ),
            (
                "mimir:sessions/session-control@14.0.0",
                "mimir:sessions/session-control@17.0.0",
            ),
            (
                "mimir:tools/tool-invocation@12.0.0",
                "mimir:tools/tool-invocation@15.0.0",
            ),
            ("mimir:tui/composer@8.0.0", "mimir:tui/composer@9.0.0"),
        ] {
            let bytes = wat::parse_str(format!(
                "(component (type $service (instance)) (import {retired:?} (instance (type $service))))"
            ))
            .unwrap();
            let component = component::Component::new(&engine, bytes).unwrap();
            let error = inspect_imports(&engine, &component).unwrap_err();
            assert!(error.contains(retired), "{error}");
            assert!(
                error.contains(&format!("supported compatible line: {current}")),
                "{error}"
            );
        }
    }

    #[test]
    fn recognized_interface_with_unsupported_version_is_rejected() {
        let engine = Engine::default();
        let bytes = wat::parse_str(
            r#"(component
                (type $service (instance))
                (import "mimir:plugin-core/plugin-runtime@4.0.0"
                    (instance (type $service))))"#,
        )
        .unwrap();
        let component = component::Component::new(&engine, bytes).unwrap();
        let error = inspect_imports(&engine, &component).unwrap_err();
        assert!(error.contains("mimir:plugin-core/plugin-runtime@4.0.0"));
        assert!(
            error.contains("supported compatible line: mimir:plugin-core/plugin-runtime@3.0.0")
        );
    }

    #[test]
    fn retired_tool_catalog_mutation_contract_is_rejected_clearly() {
        let engine = Engine::default();
        let bytes = wat::parse_str(
            r#"(component
                (type $service (instance))
                (import "mimir:tools/tool-catalog@1.0.0"
                    (instance (type $service))))"#,
        )
        .unwrap();
        let component = component::Component::new(&engine, bytes).unwrap();
        let error = inspect_imports(&engine, &component).unwrap_err();
        assert!(error.contains("mimir:tools/tool-catalog@1.0.0"));
        assert!(error.contains("no host contract provides this interface"));
    }

    #[test]
    fn unsupported_wasi_versions_are_rejected() {
        let engine = Engine::default();
        for interface in [
            "wasi:cli/stdin@0.1.0",
            "wasi:cli/run@1.0.0",
            "wasi:sockets/tcp@0.3.0-rc.1",
        ] {
            let bytes = wat::parse_str(format!(
                "(component (type $service (instance)) (import {interface:?} (instance (type $service))))"
            ))
            .unwrap();
            let component = component::Component::new(&engine, bytes).unwrap();
            assert!(
                inspect_imports(&engine, &component)
                    .unwrap_err()
                    .contains(interface)
            );
        }
    }
}
