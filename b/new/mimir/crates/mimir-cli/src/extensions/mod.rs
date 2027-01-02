// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Configuration and live resources stay owned by their category; this module only projects them.

use std::path::PathBuf;

pub(crate) mod edit;
mod inventory;
mod live;
pub(crate) mod plugins;

pub(crate) use inventory::SkillSnapshot;

/// Saving and live application are separate outcomes: a partial application is never reported as success.
#[derive(Debug)]
pub(crate) enum ExtensionOutcome {
    Saved {
        removed: bool,
    },
    Applied {
        diagnostics: Vec<String>,
    },
    Reconnected {
        servers: Vec<crate::mcp::McpServerStatus>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtensionTab {
    Hooks,
    Plugins,
    Skills,
    Mcp,
}

impl ExtensionTab {
    pub const ALL: [Self; 4] = [Self::Hooks, Self::Plugins, Self::Skills, Self::Mcp];
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hooks => "Hooks",
            Self::Plugins => "Plugins",
            Self::Skills => "Skills",
            Self::Mcp => "MCP Servers",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtensionScope {
    Effective,
    Global,
    Workspace,
}

impl ExtensionScope {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Effective => "Effective",
            Self::Global => "Global",
            Self::Workspace => "Workspace",
        }
    }
    pub const fn next(self) -> Self {
        match self {
            Self::Effective => Self::Global,
            Self::Global => Self::Workspace,
            Self::Workspace => Self::Effective,
        }
    }
}

/// Mutation validates the document revision before touching this target.
#[derive(Debug, Clone)]
pub(crate) enum ExtensionTarget {
    Hook {
        edit: Option<crate::config::HookEdit>,
    },
    Plugin {
        id: String,
        runtime: bool,
    },
    Skill {
        name: String,
        path: Option<PathBuf>,
    },
    Mcp {
        name: String,
        edit: Option<crate::mcp::McpEdit>,
    },
    Diagnostic,
}

#[derive(Debug, Clone)]
pub(crate) struct ExtensionEntry {
    pub id: String,
    pub tab: ExtensionTab,
    pub scope: ExtensionScope,
    pub name: String,
    pub description: String,
    pub status: String,
    pub details: Vec<ExtensionDetail>,
    pub target: ExtensionTarget,
    pub enabled: bool,
    pub editable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ExtensionDetail {
    Field(&'static str, String),
    Path(&'static str, PathBuf),
    Issue(String),
}

impl ExtensionEntry {
    pub(crate) fn issue_count(&self) -> usize {
        self.details
            .iter()
            .filter(|detail| matches!(detail, ExtensionDetail::Issue(_)))
            .count()
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ExtensionInventory {
    pub entries: Vec<ExtensionEntry>,
}
