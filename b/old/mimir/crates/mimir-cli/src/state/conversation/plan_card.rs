// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_tools::status_update::{StatusItem, StatusItemStatus};
use mimir_types::proposed_plan::{self, PlanSegment};

use super::{TextPart, TurnPart};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanCard {
    pub markdown: String,
    /// False while the block is still streaming, or when it was cut off.
    pub complete: bool,
    pub progress: Vec<Option<StatusItemStatus>>,
    pub superseded: bool,
}

impl PlanCard {
    fn new(markdown: &str, complete: bool) -> Self {
        Self {
            markdown: markdown.to_string(),
            complete,
            progress: Vec::new(),
            superseded: false,
        }
    }

    pub(crate) fn track(&mut self, items: &[StatusItem]) -> bool {
        let Some(plan) = mimir_types::PlanProposal::from_markdown(&self.markdown) else {
            return false;
        };
        let progress = plan
            .delivery_steps
            .iter()
            .map(|stage| {
                items
                    .iter()
                    .find(|item| item.step.trim() == stage.title.trim())
                    .map(|item| item.status)
            })
            .collect::<Vec<_>>();
        let progress = if progress.iter().any(Option::is_some) {
            progress
        } else {
            Vec::new()
        };
        if progress == self.progress {
            return false;
        }
        self.progress = progress;
        true
    }
}

/// A block cut off by the output limit continues in the next text part, so the two are joined first.
pub(crate) fn split_plan_blocks(parts: Vec<TurnPart>) -> Vec<TurnPart> {
    let mut joined: Vec<TurnPart> = Vec::with_capacity(parts.len());
    for part in parts {
        // A plan continuation may open with its own reasoning; its text still continues the open block.
        if let TurnPart::Text(text) = &part
            && let Some(TurnPart::Text(open)) = joined
                .iter_mut()
                .rev()
                .find(|part| !matches!(part, TurnPart::Thinking(_)))
            && ends_inside_plan(open.content())
        {
            *open = TextPart::from(format!("{}{}", open.content(), text.content()));
            continue;
        }
        joined.push(part);
    }
    let mut split = Vec::with_capacity(joined.len());
    for part in joined {
        let TurnPart::Text(text) = &part else {
            split.push(part);
            continue;
        };
        let segments = proposed_plan::segments(text.content());
        if !segments
            .iter()
            .any(|segment| matches!(segment, PlanSegment::Plan { .. }))
        {
            split.push(part);
            continue;
        }
        for segment in segments {
            split.push(match segment {
                PlanSegment::Prose(prose) => {
                    TurnPart::Text(TextPart::from(prose.trim().to_string()))
                }
                PlanSegment::Plan { markdown, complete } => {
                    TurnPart::Plan(PlanCard::new(markdown, complete))
                }
            });
        }
    }
    split
}

pub(crate) fn ends_inside_plan(text: &str) -> bool {
    text.contains(proposed_plan::OPEN_TAG)
        && matches!(
            proposed_plan::segments(text).last(),
            Some(PlanSegment::Plan {
                complete: false,
                ..
            })
        )
}
