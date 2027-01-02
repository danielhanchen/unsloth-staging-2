// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    BTreeSet, ColumnWidth, InputHandlerId, MAX_SCENE_HEIGHT, MAX_SCENE_WIDTH, SceneBlock,
    SceneSnapshot, SceneSpan, SceneTab, SurfaceContribution, SurfaceKind, TuiBrokerError,
};

const MAX_TABLE_COLUMNS: usize = 16;
const MAX_LINK_BYTES: usize = 2048;

pub(super) fn validate_batch(contributions: &[SurfaceContribution]) -> Result<(), TuiBrokerError> {
    if contributions.is_empty() {
        return Err(TuiBrokerError::InvalidBatchSize);
    }
    let mut ids = BTreeSet::new();
    for contribution in contributions {
        if !valid_id(&contribution.stable_id) {
            return Err(TuiBrokerError::InvalidIdentity(
                contribution.stable_id.clone(),
            ));
        }
        if !ids.insert(contribution.stable_id.clone()) {
            return Err(TuiBrokerError::DuplicateSurface(
                contribution.stable_id.clone(),
            ));
        }
        match &contribution.kind {
            SurfaceKind::View { title, .. } if title.trim().is_empty() => {
                return Err(TuiBrokerError::InvalidIdentity(
                    contribution.stable_id.clone(),
                ));
            }
            SurfaceKind::Inline {
                title, fallback, ..
            } if title.trim().is_empty()
                || fallback.trim().is_empty()
                || fallback.len() > mimir_memory::MAX_PLUGIN_SNAPSHOT_TEXT_BYTES =>
            {
                return Err(TuiBrokerError::InvalidIdentity(
                    contribution.stable_id.clone(),
                ));
            }
            _ => {}
        }
        match (&contribution.kind, &contribution.scenes) {
            (SurfaceKind::Hidden { .. }, None) => {}
            (SurfaceKind::Hidden { .. }, Some(_)) | (_, None) => {
                return invalid_scene(
                    &contribution.stable_id,
                    "surface content does not match its kind",
                );
            }
            (_, Some(scenes)) => {
                for scene in std::iter::once(&scenes.wide)
                    .chain(scenes.narrow.iter())
                    .chain(scenes.tiny.iter())
                {
                    validate_scene(&contribution.stable_id, scene)?;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
}

pub(super) fn validate_scene(surface: &str, scene: &SceneSnapshot) -> Result<(), TuiBrokerError> {
    let bounds = scene.bounds;
    if bounds.min_width == 0
        || bounds.preferred_width < bounds.min_width
        || bounds.preferred_width > MAX_SCENE_WIDTH
        || bounds.min_height == 0
        || bounds.max_height < bounds.min_height
        || bounds.max_height > MAX_SCENE_HEIGHT
    {
        return invalid_scene(surface, "declared bounds are inconsistent or oversized");
    }
    let callback_set = scene
        .callbacks
        .iter()
        .map(|callback| &callback.handler)
        .collect::<BTreeSet<_>>();
    if callback_set.len() != scene.callbacks.len() {
        return invalid_scene(surface, "callback declarations are invalid or duplicated");
    }
    let mut control_ids = BTreeSet::new();
    for block in scene.all_blocks() {
        if let Some(control) = super::controls::block_control(block) {
            if !valid_id(&control.id) || !control_ids.insert(&control.id) {
                return invalid_scene(
                    surface,
                    "control IDs must be valid and unique within a scene",
                );
            }
            validate_callback(surface, Some(&control.handler), &callback_set)?;
        }
        validate_block(surface, block, &callback_set)?;
    }
    Ok(())
}

fn validate_block(
    surface: &str,
    block: &SceneBlock,
    callbacks: &BTreeSet<&InputHandlerId>,
) -> Result<(), TuiBrokerError> {
    match block {
        SceneBlock::Line(line) => {
            validate_callback(surface, line.callback.as_ref(), callbacks)?;
            validate_links(surface, &line.spans)?;
        }
        SceneBlock::Paragraph(spans) => validate_links(surface, spans)?,
        SceneBlock::Table(table) => {
            if table.columns.is_empty() || table.columns.len() > MAX_TABLE_COLUMNS {
                return invalid_scene(surface, "tables need 1 to 16 columns");
            }
            if table.columns.iter().any(
                |column| matches!(column.width, ColumnWidth::Fixed(width) if width > MAX_SCENE_WIDTH),
            ) {
                return invalid_scene(surface, "fixed table column is oversized");
            }
            for row in &table.rows {
                if row.cells.len() != table.columns.len() {
                    return invalid_scene(surface, "table rows need one cell per column");
                }
                validate_callback(surface, row.callback.as_ref(), callbacks)?;
                for cell in &row.cells {
                    validate_links(surface, cell)?;
                }
            }
        }
        SceneBlock::Tabs {
            items, selected, ..
        } => {
            validate_tabs(surface, items, selected)?;
            for item in items {
                validate_links(surface, &item.label)?;
            }
        }
        SceneBlock::TextField { value, label, .. } => {
            if value.contains(['\n', '\r']) {
                return invalid_scene(surface, "text fields are single-line");
            }
            validate_links(surface, label)?;
        }
        SceneBlock::Progress {
            current,
            total,
            label,
        } => {
            if total.is_some_and(|total| total == 0 || *current > total) {
                return invalid_scene(surface, "progress value is outside its total");
            }
            validate_links(surface, label)?;
        }
        SceneBlock::Spacer(rows) if *rows > MAX_SCENE_HEIGHT => {
            return invalid_scene(surface, "spacer is oversized");
        }
        SceneBlock::Markdown(_) | SceneBlock::Divider | SceneBlock::Spacer(_) => {}
    }
    Ok(())
}

/// Links open in the user's browser or mail client, so schemes are allowlisted.
fn validate_links(surface: &str, spans: &[SceneSpan]) -> Result<(), TuiBrokerError> {
    for link in spans.iter().filter_map(|span| span.link.as_deref()) {
        let lower = link.to_ascii_lowercase();
        let absolute = ["http://", "https://", "file://", "mailto:"]
            .iter()
            .any(|scheme| lower.len() > scheme.len() && lower.starts_with(scheme));
        if !absolute
            || link.len() > MAX_LINK_BYTES
            || link.chars().any(|ch| ch.is_control() || ch.is_whitespace())
        {
            return invalid_scene(
                surface,
                "links must be absolute http, https, mailto or file URLs",
            );
        }
    }
    Ok(())
}

pub(super) fn invalid_scene<T>(surface: &str, message: &str) -> Result<T, TuiBrokerError> {
    Err(TuiBrokerError::InvalidScene {
        surface: surface.to_string(),
        message: message.to_string(),
    })
}

pub(super) fn validate_callback(
    surface: &str,
    callback: Option<&InputHandlerId>,
    declarations: &BTreeSet<&InputHandlerId>,
) -> Result<(), TuiBrokerError> {
    if callback.is_some_and(|callback| !declarations.contains(callback)) {
        return invalid_scene(surface, "semantic block refers to an undeclared callback");
    }
    Ok(())
}

fn validate_tabs(surface: &str, items: &[SceneTab], selected: &str) -> Result<(), TuiBrokerError> {
    let mut ids = BTreeSet::new();
    for item in items {
        if !valid_id(&item.id) || !ids.insert(item.id.as_str()) {
            return invalid_scene(surface, "tab IDs must be valid and unique within a control");
        }
    }
    if !ids.contains(selected) {
        return invalid_scene(surface, "selected tab is absent");
    }
    Ok(())
}
