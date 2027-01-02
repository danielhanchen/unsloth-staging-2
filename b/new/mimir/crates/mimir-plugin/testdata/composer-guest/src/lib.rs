// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::{
    CallContext, Commands, Completions, Plugin,
    exports::{
        completion_handler::{Candidate, Request},
        human_command_handler::{CommandOutcome, CommandRequest},
    },
    raw::{composer, human_commands, tui_broker},
};

struct Issues {
    _command: human_commands::Registration,
    _shortcut: composer::ShortcutRegistration,
    _provider: composer::CompletionProvider,
    _completions: composer::CompletionRegistration,
}

impl Plugin for Issues {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes activation as async"
    )]
    async fn activate(_: &CallContext) -> Result<Self, String> {
        let command = human_commands::add(&human_commands::Descriptor {
            name: "draft-issue".into(),
            description: "Prefix the native draft with an issue marker".into(),
            aliases: Vec::new(),
            argument: human_commands::Argument::None,
            availability: human_commands::Availability::IdleOnly,
            order: 0,
        })?;
        let shortcut = composer::bind_shortcut(
            composer::Shortcut {
                key: tui_broker::Key::Character('g'),
                modifiers: tui_broker::Modifiers::CONTROL,
            },
            &command,
        )?;
        let provider = composer::CompletionProvider::new();
        let completions = composer::register_completions("#", &provider)?;
        Ok(Self {
            _command: command,
            _shortcut: shortcut,
            _provider: provider,
            _completions: completions,
        })
    }
}

impl Commands for Issues {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes commands as async"
    )]
    async fn command(&self, _: &CallContext, _: CommandRequest) -> Result<CommandOutcome, String> {
        let draft = composer::snapshot()?;
        if !draft.text.starts_with("Issue: ") {
            composer::edit(&composer::TextEdit {
                token: draft.token,
                start: 0,
                end: 0,
                replacement: "Issue: ".into(),
                cursor: u32::try_from("Issue: ".len() + draft.cursor as usize).unwrap_or(u32::MAX),
            })?;
        }
        Ok(CommandOutcome::Display("Issue draft prepared.".into()))
    }
}

impl Completions for Issues {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes completions as async"
    )]
    async fn complete(&self, _: &CallContext, request: Request) -> Result<Vec<Candidate>, String> {
        const ISSUES: [(&str, &str); 3] = [
            ("#42", "Parser rejects escaped paths"),
            ("#108", "Retain draft across session reload"),
            ("#256", "Improve narrow composer layout"),
        ];
        let query = request.query.trim();
        let prefix = &request.draft.text[..request.draft.cursor as usize];
        let start = prefix.rfind('#').unwrap_or(request.draft.cursor as usize);
        Ok(ISSUES
            .into_iter()
            .filter(|(id, title)| {
                query.is_empty()
                    || id.contains(query)
                    || title.to_lowercase().contains(&query.to_lowercase())
            })
            .map(|(id, title)| Candidate {
                label: id.into(),
                description: Some(title.into()),
                edit: composer::TextEdit {
                    token: request.draft.token.clone(),
                    start: u32::try_from(start).unwrap_or(u32::MAX),
                    end: request.draft.cursor,
                    replacement: id.into(),
                    cursor: u32::try_from(start + id.len()).unwrap_or(u32::MAX),
                },
            })
            .collect())
    }
}

mimir_plugin_sdk::export!(Issues, commands, completions);
