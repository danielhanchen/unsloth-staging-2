// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::prompt_context::{
    PromptContribution, PromptLayer, PromptSectionSpec, PromptStability, SkillDescriptor,
    SkillListing,
};

use super::{
    GuestStore, Resource, bindings::mimir::prompt::prompt_context as wit, guest_skill_loader,
};

pub(super) struct RegisteredPrompt {
    name: String,
    contribution: PromptContribution,
    recovery_id: u64,
}

fn section(
    name: String,
    content: String,
    stability: wit::SectionStability,
    order: i32,
) -> PromptSectionSpec {
    PromptSectionSpec {
        local_name: name,
        content,
        stability: match stability {
            wit::SectionStability::Stable => PromptStability::Stable,
            wit::SectionStability::RequestLocal => PromptStability::RequestLocal,
        },
        layer: PromptLayer::Plugin,
        order,
    }
}

fn skill(
    name: String,
    description: String,
    order: i32,
    listing: wit::SkillListing,
) -> SkillDescriptor {
    SkillDescriptor {
        local_name: name,
        description,
        source_path: None,
        bundled: false,
        listing: match listing {
            wit::SkillListing::Listed => SkillListing::Listed,
            wit::SkillListing::Unlisted => SkillListing::Unlisted,
        },
        layer: PromptLayer::Plugin,
        order,
    }
}

impl GuestStore {
    fn prompt_registry(
        &self,
    ) -> Result<&mimir_tools::prompt_context::PromptContextRegistry, String> {
        self.activation()
            .prompt_context
            .as_ref()
            .ok_or_else(|| "Prompt Context is unavailable".to_string())
    }

    fn retain_prompt(
        &mut self,
        rep: u32,
        name: String,
        contribution: PromptContribution,
    ) -> Result<(), String> {
        let registry = self.prompt_registry()?.clone();
        let recovery = contribution.clone();
        let recovery_id = {
            let mut ledger = self
                .activation()
                .recovery_ledger
                .lock()
                .map_err(|_| "guest recovery ledger is unavailable")?;
            if let Some(previous) = self.prompts.get(&rep) {
                ledger
                    .remove(previous.recovery_id)
                    .ok_or("prompt registration has no recovery")?;
            }
            ledger.push(format!("guest prompt {name}"), move || async move {
                registry
                    .withdraw(&recovery)
                    .map_err(|error| error.to_string())
            })
        };
        self.prompts.insert(
            rep,
            RegisteredPrompt {
                name,
                contribution,
                recovery_id,
            },
        );
        Ok(())
    }

    fn withdraw_prompt(&mut self, rep: u32) -> wasmtime::Result<()> {
        let registration = self
            .prompts
            .get(&rep)
            .ok_or_else(|| wasmtime::format_err!("unknown prompt registration"))?;
        self.prompt_registry()
            .map_err(wasmtime::Error::msg)?
            .withdraw(&registration.contribution)?;
        self.activation()
            .recovery_ledger
            .lock()
            .map_err(|_| wasmtime::format_err!("guest recovery ledger is unavailable"))?
            .remove(registration.recovery_id);
        self.prompts.remove(&rep);
        Ok(())
    }
}

impl wit::Host for GuestStore {
    fn add_section(
        &mut self,
        name: String,
        content: String,
        stability: wit::SectionStability,
        order: i32,
    ) -> Result<Resource<wit::Section>, String> {
        let contribution = self
            .prompt_registry()?
            .add_section(
                self.activation().prompt_owner.clone(),
                section(name.clone(), content, stability, order),
            )
            .map_err(|error| error.to_string())?;
        let rep = self.next_callback_rep();
        self.retain_prompt(rep, name, contribution)?;
        Ok(Resource::new_own(rep))
    }

    fn add_skill(
        &mut self,
        name: String,
        description: String,
        order: i32,
        listing: wit::SkillListing,
    ) -> Result<Resource<wit::Skill>, String> {
        let callback = self
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable")?
            .lazy_skill
            .ok_or("guest did not export a lazy-skill handler")?;
        let contribution = self
            .prompt_registry()?
            .add_skill(
                self.activation().prompt_owner.clone(),
                skill(name.clone(), description, order, listing),
                guest_skill_loader(callback, name.clone(), self.activation().interceptor()),
            )
            .map_err(|error| error.to_string())?;
        let rep = self.next_callback_rep();
        self.retain_prompt(rep, name, contribution)?;
        Ok(Resource::new_own(rep))
    }
}

impl wit::HostSection for GuestStore {
    fn update(
        &mut self,
        handle: Resource<wit::Section>,
        content: String,
        stability: wit::SectionStability,
        order: i32,
    ) -> Result<(), String> {
        let registration = self
            .prompts
            .get(&handle.rep())
            .ok_or("unknown prompt section")?;
        let name = registration.name.clone();
        let contribution = self
            .prompt_registry()?
            .replace_section(
                self.activation().prompt_owner.clone(),
                registration.contribution.generation(),
                section(name.clone(), content, stability, order),
            )
            .map_err(|error| error.to_string())?;
        self.retain_prompt(handle.rep(), name, contribution)
    }

    fn drop(&mut self, handle: Resource<wit::Section>) -> wasmtime::Result<()> {
        self.withdraw_prompt(handle.rep())
    }
}

impl wit::HostSkill for GuestStore {
    fn update(
        &mut self,
        handle: Resource<wit::Skill>,
        description: String,
        order: i32,
        listing: wit::SkillListing,
    ) -> Result<(), String> {
        let registration = self
            .prompts
            .get(&handle.rep())
            .ok_or("unknown prompt skill")?;
        let name = registration.name.clone();
        let callback = self
            .activation()
            .contribution_handlers
            .lock()
            .map_err(|_| "guest contribution handlers are unavailable")?
            .lazy_skill
            .ok_or("guest did not export a lazy-skill handler")?;
        let contribution = self
            .prompt_registry()?
            .replace_skill(
                self.activation().prompt_owner.clone(),
                registration.contribution.generation(),
                skill(name.clone(), description, order, listing),
                guest_skill_loader(callback, name.clone(), self.activation().interceptor()),
            )
            .map_err(|error| error.to_string())?;
        self.retain_prompt(handle.rep(), name, contribution)
    }

    fn drop(&mut self, handle: Resource<wit::Skill>) -> wasmtime::Result<()> {
        self.withdraw_prompt(handle.rep())
    }
}
