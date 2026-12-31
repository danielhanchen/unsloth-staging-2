// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

mod agents;
mod extensions;
pub(crate) use extensions::{ExtensionAction, ExtensionPage, ExtensionsOverlay};
mod login;
mod model;
mod sessions;

mod settings;
mod stats;
mod tree;
mod warnings;

use crate::commands::CommandPalette;

pub(crate) use self::agents::{
    AgentsAction, AgentsOverlay, AgentsRunMode, AgentsSection, SubagentSetting,
};
pub use self::login::{LoginField, LoginOverlay, LoginStage, OAuthLoginMethod};
pub use self::model::{
    ModelChoice, ModelFocus, ModelInventory, ModelNotice, ModelOverlay, ModelPhase, ProviderEntry,
    ProviderKey, ProviderRow, ProviderStatus,
};
pub use self::sessions::SessionsOverlay;

pub use self::settings::{SettingsChange, SettingsOverlay};
pub use self::stats::{StatsOverlay, StatsPeriod, StatsTab};
pub use self::tree::{
    TreeActionChoice as TreeOverlayActionChoice, TreeActionTarget, TreeMode,
    TreeNavigationSelection, TreeOverlay,
};
pub use self::warnings::WarningsOverlay;

#[derive(Debug, Clone, Default)]
pub enum Overlay {
    #[default]
    None,
    CommandMenu(Box<CommandPalette>),
    Commands(Box<CommandPalette>),
    Model(Box<ModelOverlay>),
    Settings(Box<SettingsOverlay>),
    Sessions(Box<SessionsOverlay>),

    Stats(Box<StatsOverlay>),
    Extensions(Box<ExtensionsOverlay>),
    Tree(Box<TreeOverlay>),
    Agents(Box<AgentsOverlay>),
    Warnings(Box<WarningsOverlay>),
}

impl Overlay {
    pub const fn is_open(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn insert_paste_text(&mut self, text: &str) -> bool {
        match self {
            Self::CommandMenu(commands) | Self::Commands(commands) => {
                commands.filter.insert_str(text);
                commands.clamp_selection();
                true
            }
            Self::Model(model) => model.insert_paste_text(text),
            Self::Sessions(sessions) if sessions.details.is_some() => false,
            Self::Sessions(sessions) => {
                sessions.filter.insert_str(text);
                sessions.clamp_selection();
                true
            }
            Self::Agents(agents) => agents.insert_paste_text(text),
            Self::Extensions(extensions) => extensions.insert_paste_text(text),
            Self::Tree(tree) => tree.insert_paste_text(text),
            Self::Settings(_) | Self::Stats(_) | Self::Warnings(_) | Self::None => false,
        }
    }
}
