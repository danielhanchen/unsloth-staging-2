// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_types::PlanProposal;

use super::document::PlanSection;

fn display_title(title: &str) -> String {
    title.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(crate) fn sections_from_proposal(plan: &PlanProposal) -> Vec<PlanSection> {
    let mut sections = plan
        .tabs
        .iter()
        .map(|tab| PlanSection {
            title: display_title(&tab.title),
            body: tab.body.trim().to_string(),
        })
        .collect::<Vec<_>>();
    if !plan.delivery_steps.is_empty() {
        sections.push(PlanSection {
            title: "Delivery Plan".to_string(),
            body: plan
                .delivery_steps
                .iter()
                .enumerate()
                .map(|(index, stage)| {
                    let heading = format!("### {}. {}", index + 1, display_title(&stage.title));
                    if stage.body.trim().is_empty() {
                        heading
                    } else {
                        format!("{heading}\n\n{}", stage.body.trim())
                    }
                })
                .collect::<Vec<_>>()
                .join("\n\n"),
        });
    }
    sections
}
