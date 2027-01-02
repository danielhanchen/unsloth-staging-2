// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Style,
    text::{Line, Span},
    widgets::{Paragraph, Widget, Wrap},
};

use crate::state::{LoginField, LoginOverlay, LoginStage, OAuthLoginMethod};

use super::super::theme::{error_color, modal_bg, subtle_color, text_color};
use super::shell::{RowFocus, render_editor, render_field_label, render_rows, row_line};

const BASE_URL_EXAMPLE: &str = "http://127.0.0.1:8080/v1";

pub(super) fn setup_hints(login: &LoginOverlay) -> Vec<(&'static str, &'static str)> {
    match login.stage {
        LoginStage::ProviderApiKey => vec![("↵", "save key"), ("Esc", "back")],
        LoginStage::CustomCredentials => {
            let submit = if login.editing.is_some() {
                "save"
            } else {
                "validate"
            };
            vec![("Tab", "next field"), ("↵", submit), ("Esc", "back")]
        }
        LoginStage::OAuthMethod => vec![("↑↓", "choose"), ("↵", "start"), ("Esc", "back")],
        LoginStage::OAuthBrowserCode => vec![("↵", "exchange"), ("Esc", "methods")],
        LoginStage::OAuthDeviceCode => vec![("Esc", "methods")],
        LoginStage::Validating => vec![("Esc", "back")],
    }
}

pub(super) fn render_setup(
    login: &LoginOverlay,
    area: Rect,
    cursor_visible: bool,
    buf: &mut Buffer,
) {
    if area.is_empty() {
        return;
    }
    match login.stage {
        LoginStage::ProviderApiKey => render_api_key(login, area, cursor_visible, buf),
        LoginStage::CustomCredentials => render_custom(login, area, cursor_visible, buf),
        LoginStage::Validating => render_text(
            vec![text(format!(
                "Fetching models from {}...",
                validating_label(login)
            ))],
            area,
            buf,
        ),
        LoginStage::OAuthMethod => render_oauth_method(login, area, buf),
        LoginStage::OAuthBrowserCode => render_browser_code(login, area, cursor_visible, buf),
        LoginStage::OAuthDeviceCode => render_device_code(login, area, buf),
    }
    render_error(login, area, buf);
}

fn render_api_key(login: &LoginOverlay, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let rows = Rows::new(area, 0);
    if let Some(row) = rows.at(0) {
        Paragraph::new(text(format!("{} API key", login.provider_name()))).render(row, buf);
    }
    if let Some(row) = rows.full_width(1) {
        render_editor(&login.api_key, row, true, cursor_visible, None, buf);
    }
    if let Some(row) = rows.at(3) {
        Paragraph::new(subtle(
            "Saved to your global auth.json before model discovery.".to_string(),
        ))
        .render(row, buf);
    }
}

fn render_custom(login: &LoginOverlay, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let fields = [
        ("Name", LoginField::Name, &login.name, Some("optional")),
        (
            "Base URL",
            LoginField::BaseUrl,
            &login.base_url,
            Some(BASE_URL_EXAMPLE),
        ),
        (
            "API Key",
            LoginField::ApiKey,
            &login.api_key,
            Some(if login.editing.is_some() {
                "unchanged"
            } else {
                "only if the server asks for one"
            }),
        ),
    ];
    let active = fields
        .iter()
        .position(|(_, field, _, _)| *field == login.active_field)
        .unwrap_or(0);
    let active_bottom = u16::try_from(active * 3 + 2).unwrap_or(u16::MAX);
    let offset = active_bottom.saturating_sub(area.height.saturating_sub(1));
    let rows = Rows::new(area, offset);
    for (index, (label, field, editor, placeholder)) in fields.into_iter().enumerate() {
        let top = u16::try_from(index * 3).unwrap_or(u16::MAX);
        let focused = field == login.active_field;
        if let Some(row) = rows.at(top) {
            render_field_label(label, focused, row, buf);
        }
        if let Some(row) = rows.full_width(top + 1) {
            render_editor(editor, row, focused, cursor_visible, placeholder, buf);
        }
    }
}

fn render_oauth_method(login: &LoginOverlay, area: Rect, buf: &mut Buffer) {
    let rows = Rows::new(area, 0);
    if let Some(row) = rows.at(0) {
        Paragraph::new(subtle("Choose a ChatGPT login method".to_string())).render(row, buf);
    }
    let methods = [OAuthLoginMethod::BrowserCode, OAuthLoginMethod::DeviceCode];
    let selected = methods
        .iter()
        .position(|method| *method == login.oauth_method);
    let list = Rect::new(
        area.x,
        area.y.saturating_add(2),
        area.width,
        area.height.saturating_sub(2).min(2),
    );
    let lines = methods
        .iter()
        .map(|method| {
            row_line(
                vec![Span::styled(
                    method.label().to_string(),
                    Style::default().fg(text_color()).bg(modal_bg()),
                )],
                Vec::new(),
                list.width.saturating_sub(2),
            )
        })
        .collect();
    render_rows(lines, selected, 0, RowFocus::Focused, list, buf);
}

fn render_browser_code(login: &LoginOverlay, area: Rect, cursor_visible: bool, buf: &mut Buffer) {
    let url = login
        .oauth_authorization_url
        .as_deref()
        .unwrap_or("Starting browser login...");
    let instructions = vec![
        subtle("A browser window should open. If not, use this URL:".to_string()),
        text(url.to_string()),
        Line::default(),
        subtle("Paste the callback URL or code:".to_string()),
    ];
    let editor_row = area.height.saturating_sub(2).max(1);
    Paragraph::new(instructions)
        .wrap(Wrap { trim: false })
        .render(Rect::new(area.x, area.y, area.width, editor_row), buf);
    render_editor(
        &login.api_key,
        Rect::new(
            area.x.saturating_sub(1),
            area.y + editor_row,
            area.width.saturating_add(2),
            1,
        ),
        true,
        cursor_visible,
        Some("callback URL or code"),
        buf,
    );
}

fn render_device_code(login: &LoginOverlay, area: Rect, buf: &mut Buffer) {
    let (url, code) = login
        .oauth_device_code
        .as_ref()
        .map_or(("Requesting login code...", ""), |info| {
            (info.verification_uri.as_str(), info.user_code.as_str())
        });
    render_text(
        vec![
            subtle("Open this URL in your browser:".to_string()),
            text(url.to_string()),
            subtle("Enter this code:".to_string()),
            text(code.to_string()),
            Line::default(),
            subtle("Waiting for ChatGPT approval...".to_string()),
        ],
        area,
        buf,
    );
}

fn render_text(lines: Vec<Line<'static>>, area: Rect, buf: &mut Buffer) {
    Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .render(area, buf);
}

fn render_error(login: &LoginOverlay, area: Rect, buf: &mut Buffer) {
    let Some(error) = &login.error else {
        return;
    };
    let row = Rect::new(area.x, area.bottom().saturating_sub(1), area.width, 1);
    Paragraph::new(Span::styled(
        error.clone(),
        Style::default().fg(error_color()).bg(modal_bg()),
    ))
    .render(row, buf);
}

fn validating_label(login: &LoginOverlay) -> String {
    login.pending_connection().map_or_else(
        || login.provider_name(),
        crate::llm::connection::ConnectionDraft::status_label,
    )
}

fn text(content: String) -> Line<'static> {
    Line::from(Span::styled(
        content,
        Style::default().fg(text_color()).bg(modal_bg()),
    ))
}

fn subtle(content: String) -> Line<'static> {
    Line::from(Span::styled(
        content,
        Style::default().fg(subtle_color()).bg(modal_bg()),
    ))
}

/// Rows outside the body are skipped; the last row is reserved for errors.
struct Rows {
    area: Rect,
    offset: u16,
}

impl Rows {
    const fn new(area: Rect, offset: u16) -> Self {
        Self { area, offset }
    }

    fn at(&self, row: u16) -> Option<Rect> {
        let row = row.checked_sub(self.offset)?;
        (row < self.area.height.saturating_sub(1))
            .then(|| Rect::new(self.area.x, self.area.y + row, self.area.width, 1))
    }

    /// Editors draw their own prompt one cell into the dialog padding.
    fn full_width(&self, row: u16) -> Option<Rect> {
        self.at(row).map(|area| {
            Rect::new(
                area.x.saturating_sub(1),
                area.y,
                area.width.saturating_add(2),
                1,
            )
        })
    }
}
