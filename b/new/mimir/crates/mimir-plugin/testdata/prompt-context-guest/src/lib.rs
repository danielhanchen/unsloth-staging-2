// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    inline: r#"package mimir:fixture;
        world fixture {
            include mimir:plugin/component@6.0.0;
            export mimir:prompt/lazy-skill-handler@3.0.0;
        }
    "#,
    world: "fixture",
    generate_all,
});

use exports::mimir::prompt::lazy_skill_handler;
use mimir::prompt::{prompt_context, skill_handlers};

struct PromptContextGuest;
thread_local! { static REGISTRATIONS: std::cell::RefCell<Option<(prompt_context::Section, prompt_context::Skill)>> = const { std::cell::RefCell::new(None) }; }

impl exports::mimir::plugin_core::lifecycle::Guest for PromptContextGuest {
    async fn activate(_context: &mimir::plugin_core::plugin_runtime::CallContext) {
        let original = prompt_context::add_section(
            "rules",
            "guest rules",
            prompt_context::SectionStability::RequestLocal,
            7,
        )
        .unwrap();
        original
            .update(
                "guest rules replaced",
                prompt_context::SectionStability::RequestLocal,
                7,
            )
            .unwrap();
        let temporary = prompt_context::add_section(
            "temporary",
            "drop me",
            prompt_context::SectionStability::Stable,
            99,
        )
        .unwrap();
        drop(temporary);

        let skill = prompt_context::add_skill(
            "deploy",
            "guest deploy",
            9,
            prompt_context::SkillListing::Listed,
        )
        .unwrap();
        skill
            .update(
                "guest deploy replaced",
                9,
                prompt_context::SkillListing::Unlisted,
            )
            .unwrap();
        REGISTRATIONS.with(|registrations| *registrations.borrow_mut() = Some((original, skill)));
    }
}

impl lazy_skill_handler::Guest for PromptContextGuest {
    fn get_handler() -> skill_handlers::LazySkill {
        skill_handlers::LazySkill::new()
    }

    async fn load_skill(
        _handler: &skill_handlers::LazySkill,
        context: &mimir::plugin_core::plugin_runtime::CallContext,
        request: lazy_skill_handler::PromptRequest,
    ) -> Result<String, String> {
        if request.name != "deploy" {
            return Err(format!("unknown skill {}", request.name));
        }
        if request.path.as_deref() == Some("wait-cancel") {
            context.cancelled().await;
            return Err("cancelled".into());
        }

        assert!(
            request.path.as_deref() != Some("trap"),
            "requested lazy-skill trap"
        );

        match request.path {
            None => Ok("new guest body".into()),
            Some(path) => Err(format!("deploy has no related file {path}")),
        }
    }
}

export!(PromptContextGuest);
