// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Details are offered only when they add a fact the dialog cannot already show in full.

use std::sync::LazyLock;

use mimir_provider::registry::ProviderRegistry;
use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    text::{Line, Span},
    widgets::{Paragraph, Widget, Wrap},
};

use crate::state::{ModelFocus, ModelNotice, ModelOverlay, ProviderKey, ProviderRow};
use crate::ui::status::compact_tokens;

use super::{identity_text, subtle_style, text_style};

static BUILTIN: LazyLock<ProviderRegistry> = LazyLock::new(ProviderRegistry::builtin);

pub(super) struct Details {
    pub rows: Vec<(&'static str, String)>,
    /// Whether a row says something the list and band cannot show in full.
    pub extra: bool,
}

pub(super) fn details(
    model: &ModelOverlay,
    row: Option<&ProviderRow<'_>>,
    band_width: u16,
) -> Details {
    let fits = |text: &str| text.cell_width() <= band_width;
    let mut rows = Vec::new();
    let mut extra = false;
    if let Some(ModelNotice::Error(message)) = &model.notice
        && !fits(message)
    {
        rows.push(("Error", message.clone()));
        extra = true;
    }
    let Some(row) = row.filter(|row| row.key != ProviderKey::Custom) else {
        return Details { rows, extra };
    };
    extra |= !fits(&identity_text(model, Some(row)));
    let choice = (model.focus == ModelFocus::Models)
        .then(|| model.selected_model())
        .flatten();
    if let Some(choice) = &choice {
        if choice.display_name() != choice.model {
            rows.push(("Model", choice.display_name().to_string()));
        }
        rows.push(("Model ID", choice.qualified_id()));
    } else {
        rows.push(("Provider", row.name.to_string()));
        rows.push(("Provider ID", row.id.to_string()));
    }
    let identity_rows = rows.len();
    if let Some((base_url, api)) = custom_endpoint(model) {
        rows.push(("Endpoint", base_url));
        rows.push(("API", api.to_string()));
    }
    if let Some(spec) = choice.as_ref().and_then(|choice| {
        model
            .selected_provider_entry()?
            .spec
            .as_ref()?
            .model(&choice.model)
    }) {
        if let Some(tokens) = spec.context_window {
            rows.push(("Context", format!("{} tokens", compact_tokens(tokens))));
        }
        if let Some(tokens) = spec.max_output_tokens {
            rows.push((
                "Max output",
                format!("{} tokens", compact_tokens(u64::from(tokens))),
            ));
        }
        if spec.capabilities.vision {
            rows.push(("Input", "Text and images".to_string()));
        }
        if spec.capabilities.thinking {
            rows.push(("Reasoning", "Supported".to_string()));
        }
    }
    extra |= rows.len() > identity_rows;
    Details { rows, extra }
}

/// Built-in defaults return `None`: they add nothing worth a details view.
fn custom_endpoint(model: &ModelOverlay) -> Option<(String, &'static str)> {
    let spec = if model.staged_is_selected() {
        model
            .staged_login()?
            .pending_connection()?
            .provider()
            .clone()
    } else {
        let spec = model.selected_provider_entry()?.spec.as_ref()?;
        let builtin = BUILTIN.provider(&spec.id);
        if builtin.is_some_and(|builtin| {
            builtin.base_url == spec.base_url && builtin.api_format == spec.api_format
        }) {
            return None;
        }
        spec.clone()
    };
    Some((spec.base_url, spec.api_format.as_str()))
}

pub(super) fn render(details: Details, scroll: u16, area: Rect, buf: &mut Buffer) {
    let label_width = details
        .rows
        .iter()
        .map(|(label, _)| label.len())
        .max()
        .unwrap_or(0)
        + 2;
    let lines = details
        .rows
        .into_iter()
        .map(|(label, value)| {
            Line::from(vec![
                Span::styled(format!("{label:<label_width$}"), subtle_style()),
                Span::styled(value, text_style()),
            ])
        })
        .collect::<Vec<_>>();
    Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll, 0))
        .style(text_style())
        .render(area, buf);
}
