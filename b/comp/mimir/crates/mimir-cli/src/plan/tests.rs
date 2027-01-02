// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::fmt::Write as _;

use mimir_types::PlanProposal;

use super::frontmatter::normalize_markdown;
use super::{PlanArtifactSnapshot, PlanDocument, PlanStore};

pub(crate) fn plan_markdown(name: &str) -> String {
    format!(
        "# {name}\n\n## Requirements\n\nShip the requested behavior.\n\n## Delivery Plan\n\n### 1. Verify\n\nImplement and run focused tests.\n"
    )
}

pub(crate) fn proposal(name: &str) -> PlanProposal {
    PlanProposal::from_markdown(&plan_markdown(name)).unwrap()
}

pub(crate) fn markdown_for(plan: &PlanProposal) -> String {
    let mut markdown = format!("# {}\n", plan.name);
    for tab in &plan.tabs {
        let _ = write!(markdown, "\n## {}\n\n{}\n", tab.title, tab.body);
    }
    if !plan.delivery_steps.is_empty() {
        markdown.push_str("\n## Delivery Plan\n");
        for (index, stage) in plan.delivery_steps.iter().enumerate() {
            let _ = write!(
                markdown,
                "\n### {}. {}\n\n{}\n",
                index + 1,
                stage.title,
                stage.body
            );
        }
    }
    markdown
}

pub(crate) fn proposed(
    id: impl Into<String>,
    session_id: impl Into<String>,
    plan: &PlanProposal,
) -> mimir_agent::events::PlanEvent {
    mimir_agent::events::PlanEvent::Proposed {
        id: id.into(),
        session_id: session_id.into(),
        markdown: markdown_for(plan),
    }
}

fn reload(document: &PlanDocument) -> PlanDocument {
    PlanStore::load_artifact(&PlanArtifactSnapshot::from_document(document))
        .unwrap()
        .unwrap()
}

#[test]
fn save_proposed_writes_session_scoped_plan_file() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let markdown = plan_markdown("Structured plan");
    let document = store.save_proposed("session-a", &markdown).unwrap();
    let other = store.save_proposed("session-b", &markdown).unwrap();
    assert!(document.slug.ends_with("-structured-plan"));
    assert_eq!(other.slug, format!("{}-2", document.slug));
    assert_eq!(
        document.path,
        temp.path()
            .join(".mimir/plans")
            .join(format!("{}.md", document.slug))
    );
    assert_eq!(
        document.markdown,
        format!("---\nsessionId: session-a\n---\n\n{markdown}")
    );
    assert_eq!(document.proposal, proposal("Structured plan"));
    assert_eq!(document.sections.len(), 2);
    assert_eq!(document.sections[1].title, "Delivery Plan");
    assert_eq!(reload(&document).identity(), document.identity());
    assert!(other.path.exists());
}

#[test]
fn load_is_read_only_and_distinguishes_availability_and_ownership() {
    let temp = tempfile::tempdir().unwrap();
    let store = PlanStore::for_cwd(temp.path());
    let document = store
        .save_proposed("session-a", &plan_markdown("Exact name"))
        .unwrap();
    let snapshot = PlanArtifactSnapshot::from_document(&document);
    for body in ["", "## Summary\n---"] {
        let markdown = normalize_markdown("session-a", body);
        std::fs::write(&document.path, &markdown).unwrap();
        let error = PlanStore::load_artifact(&snapshot).unwrap_err();
        assert!(
            error.to_string().contains("invalid body"),
            "{body}: {error}"
        );
        assert!(error.to_string().contains(document.path.to_str().unwrap()));
        assert_eq!(std::fs::read_to_string(&document.path).unwrap(), markdown);
    }
    for metadata in [
        "sessionId: other",
        "sessionId: session-a\nstatus: review_pending",
        "sessionId:",
    ] {
        std::fs::write(
            &document.path,
            format!("---\n{metadata}\n---\ninvalid body"),
        )
        .unwrap();
        let error = PlanStore::load_artifact(&snapshot).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid session identity metadata")
        );
    }
    std::fs::remove_file(&document.path).unwrap();
    assert!(PlanStore::load_artifact(&snapshot).unwrap().is_none());
    std::fs::create_dir(&document.path).unwrap();
    let error = PlanStore::load_artifact(&snapshot).unwrap_err();
    assert!(error.to_string().contains("could not read file"));
}
