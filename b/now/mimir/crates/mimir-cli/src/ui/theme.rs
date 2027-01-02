// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[cfg(not(test))]
use std::sync::OnceLock;
use std::sync::RwLock;

use opaline::{
    OpalineColor, OpalineStyle, Theme, ThemeInfo, ThemeVariant, list_available_themes,
    load_by_name,
    names::{styles, tokens},
};
use ratatui::style::{Color, Modifier, Style};
use syntect::highlighting::Theme as SyntectTheme;

pub(crate) fn pending_tool_marker_color(bright: Color, elapsed: std::time::Duration) -> Color {
    let phase = u32::try_from(elapsed.as_millis() % 1_600).unwrap_or_default();
    let intensity = u8::try_from(phase.min(1_600 - phase) * 255 / 800).unwrap_or(u8::MAX);
    blend_color(muted_color(), bright, intensity)
}

pub(crate) const DEFAULT_THEME_NAME: &str = "nord";

const PROMPT_BG_TOKEN: &str = "mimir.prompt.bg";
const PROMPT_MARKER_TOKEN: &str = "mimir.prompt.marker";
const SHELL_PROMPT_MARKER_TOKEN: &str = "mimir.prompt.shell_marker";
const USER_MARKER_TOKEN: &str = "mimir.transcript.user_marker";
const ASSISTANT_MARKER_TOKEN: &str = "mimir.transcript.assistant_marker";
const HEADING_TOKEN: &str = "mimir.markdown.heading";
const SHELL_OUTPUT_ROLE: &str = "mimir.transcript.shell_output";

const INLINE_CODE_TOKEN: &str = "mimir.markdown.inline_code";
const QUOTE_TOKEN: &str = "mimir.markdown.quote";
const DIFF_ADDITION_BG_TOKEN: &str = "mimir.diff.addition.bg";
const DIFF_DELETION_BG_TOKEN: &str = "mimir.diff.deletion.bg";

#[derive(Debug, Clone)]
struct ActiveTheme {
    name: String,
    theme: Theme,
    revision: u64,
}

impl ActiveTheme {
    fn default() -> Self {
        Self {
            name: DEFAULT_THEME_NAME.to_string(),
            theme: app_theme(DEFAULT_THEME_NAME).unwrap_or_default(),
            revision: 0,
        }
    }
}

#[cfg(not(test))]
static ACTIVE_THEME: OnceLock<RwLock<ActiveTheme>> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static ACTIVE_THEME: RwLock<ActiveTheme> = RwLock::new(ActiveTheme::default());
}

#[cfg(not(test))]
fn active_theme() -> &'static RwLock<ActiveTheme> {
    ACTIVE_THEME.get_or_init(|| RwLock::new(ActiveTheme::default()))
}

pub(crate) fn available_themes() -> Vec<ThemeInfo> {
    list_available_themes()
        .into_iter()
        .filter(|theme| theme.variant == ThemeVariant::Dark)
        .collect()
}

pub(crate) fn available_theme_names() -> Vec<String> {
    let mut names = available_themes()
        .into_iter()
        .map(|theme| theme.name)
        .collect::<Vec<_>>();
    if names.is_empty() {
        names.push(DEFAULT_THEME_NAME.to_string());
    }
    names
}

pub(crate) fn active_theme_name() -> String {
    read_active(|active| active.name.clone())
}

pub(crate) fn theme_revision() -> u64 {
    read_active(|active| active.revision)
}

pub(crate) fn set_active_theme(name: &str) -> Result<(), String> {
    let normalized = normalize_theme_name(name);

    if active_theme_name() == normalized {
        return Ok(());
    }
    let Some(theme) = app_theme(&normalized) else {
        return Err(format!("unknown theme {name:?}"));
    };

    write_active(|active| {
        active.name = normalized;
        active.theme = theme;
        active.revision = active.revision.saturating_add(1);
    });
    Ok(())
}

pub(crate) fn set_active_theme_or_default(name: &str) -> Result<(), String> {
    match set_active_theme(name) {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = set_active_theme(DEFAULT_THEME_NAME);
            Err(error)
        }
    }
}

pub(crate) fn syntect_theme() -> SyntectTheme {
    read_active(|active| opaline::adapters::syntect::to_syntect_theme(&active.theme))
}

pub(super) fn app_bg() -> Color {
    color(tokens::BG_BASE)
}

pub(super) fn chrome_bg() -> Color {
    color(tokens::BG_PANEL)
}

pub(super) fn modal_bg() -> Color {
    chrome_bg()
}

pub(super) fn prompt_bg() -> Color {
    color(PROMPT_BG_TOKEN)
}

pub(super) fn highlight_bg() -> Color {
    color(tokens::BG_HIGHLIGHT)
}

pub(super) fn border_color() -> Color {
    color(tokens::BORDER_UNFOCUSED)
}

pub(super) fn text_color() -> Color {
    color(tokens::TEXT_PRIMARY)
}

pub(super) fn muted_color() -> Color {
    color(tokens::TEXT_MUTED)
}

pub(super) fn subtle_color() -> Color {
    color(tokens::TEXT_DIM)
}

pub(super) fn accent_color() -> Color {
    color(tokens::ACCENT_PRIMARY)
}

pub(super) fn link_color() -> Color {
    color(tokens::ACCENT_SECONDARY)
}

pub(super) fn info_color() -> Color {
    color(tokens::INFO)
}

pub(super) fn info_highlight_color() -> Color {
    color(tokens::ACCENT_SECONDARY)
}

pub(super) fn warning_color() -> Color {
    color(tokens::WARNING)
}

pub(super) fn error_color() -> Color {
    color(tokens::ERROR)
}

pub(super) fn success_color() -> Color {
    color(tokens::SUCCESS)
}

pub(super) fn diff_addition_text() -> Color {
    success_color()
}

pub(super) fn diff_deletion_text() -> Color {
    error_color()
}

pub(super) fn diff_addition_bg() -> Color {
    color(DIFF_ADDITION_BG_TOKEN)
}

pub(super) fn diff_deletion_bg() -> Color {
    color(DIFF_DELETION_BG_TOKEN)
}

pub(super) fn prompt_style() -> Style {
    Style::default().fg(text_color()).bg(prompt_bg())
}

pub(super) fn prompt_marker_style() -> Style {
    Style::default()
        .fg(color(PROMPT_MARKER_TOKEN))
        .add_modifier(Modifier::BOLD)
}

pub(super) fn shell_prompt_marker_style() -> Style {
    Style::default()
        .fg(color(SHELL_PROMPT_MARKER_TOKEN))
        .add_modifier(Modifier::BOLD)
}

pub(super) fn input_border_style() -> Style {
    style(styles::UNFOCUSED_BORDER)
}

pub(super) fn modal_border_style() -> Style {
    Style::default().fg(subtle_color()).bg(modal_bg())
}

pub(super) fn dialog_title_style() -> Style {
    Style::default()
        .fg(accent_color())
        .bg(modal_bg())
        .add_modifier(Modifier::BOLD)
}

pub(super) fn user_marker_style() -> Style {
    Style::default()
        .fg(color(USER_MARKER_TOKEN))
        .add_modifier(Modifier::BOLD)
}

pub(super) fn system_marker_style() -> Style {
    Style::default()
        .fg(accent_color())
        .add_modifier(Modifier::BOLD)
}

pub(super) fn muted_style() -> Style {
    style(styles::MUTED)
}

pub(super) fn shell_output_style() -> Style {
    style(SHELL_OUTPUT_ROLE)
}

pub(super) fn body_style() -> Style {
    Style::default().fg(text_color())
}

pub(super) fn thinking_label_style() -> Style {
    Style::default()
        .fg(info_color())
        .add_modifier(Modifier::ITALIC | Modifier::DIM)
}

pub(super) fn thinking_shimmer_style(intensity: u8) -> Style {
    if intensity == 0 {
        return thinking_label_style();
    }
    Style::default()
        .fg(blend_color(info_color(), info_highlight_color(), intensity))
        .add_modifier(Modifier::ITALIC)
}

pub(crate) fn blend_color(base: Color, highlight: Color, intensity: u8) -> Color {
    let (Color::Rgb(base_r, base_g, base_b), Color::Rgb(high_r, high_g, high_b)) =
        (base, highlight)
    else {
        return if intensity < 128 { base } else { highlight };
    };
    let blend = |base: u8, highlight: u8| {
        let base = u16::from(base);
        let highlight = u16::from(highlight);
        let intensity = u16::from(intensity);
        let value = base
            .saturating_mul(255_u16.saturating_sub(intensity))
            .saturating_add(highlight.saturating_mul(intensity))
            .saturating_add(127)
            / 255;
        u8::try_from(value).unwrap_or(u8::MAX)
    };
    Color::Rgb(
        blend(base_r, high_r),
        blend(base_g, high_g),
        blend(base_b, high_b),
    )
}

pub(super) fn thinking_body_style() -> Style {
    Style::default()
        .fg(muted_color())
        .add_modifier(Modifier::ITALIC | Modifier::DIM)
}

pub(super) fn block_border_style() -> Style {
    style(styles::UNFOCUSED_BORDER)
}

pub(super) fn running_style() -> Style {
    Style::default()
        .fg(warning_color())
        .add_modifier(Modifier::BOLD)
}

pub(super) fn error_style() -> Style {
    style(styles::ERROR_STYLE).add_modifier(Modifier::BOLD)
}

pub(super) fn heading_style(_level: u8) -> Style {
    Style::default()
        .fg(color(HEADING_TOKEN))
        .add_modifier(Modifier::BOLD)
}

pub(super) fn inline_code_style() -> Style {
    style(styles::INLINE_CODE).fg(color(INLINE_CODE_TOKEN))
}

pub(super) fn link_style() -> Style {
    Style::default()
        .fg(link_color())
        .add_modifier(Modifier::UNDERLINED)
}

pub(super) fn list_marker_style() -> Style {
    Style::default()
        .fg(link_color())
        .add_modifier(Modifier::BOLD)
}

pub(super) fn blockquote_style() -> Style {
    Style::default()
        .fg(color(QUOTE_TOKEN))
        .add_modifier(Modifier::ITALIC)
}

pub(super) fn code_block_border_style() -> Style {
    block_border_style()
}

pub(super) fn table_border_style() -> Style {
    block_border_style()
}

pub(super) fn table_header_style() -> Style {
    Style::default()
        .fg(text_color())
        .add_modifier(Modifier::BOLD)
}

pub(super) fn table_cell_style() -> Style {
    body_style()
}

pub(super) fn tool_name_style() -> Style {
    Style::default()
        .fg(accent_color())
        .add_modifier(Modifier::BOLD)
}

pub(super) fn tool_lead_style() -> Style {
    muted_style()
}

pub(super) fn tool_activity_detail_style() -> Style {
    body_style()
}

pub(super) fn reference_mention_style() -> Style {
    Style::default()
        .fg(link_color())
        .add_modifier(Modifier::ITALIC)
}

pub(super) fn text_selection_style() -> Style {
    Style::default().fg(text_color()).bg(highlight_bg())
}

pub(super) fn cursor_style() -> Style {
    Style::default()
        .fg(app_bg())
        .bg(accent_color())
        .add_modifier(Modifier::BOLD)
}

pub(super) fn style(name: &str) -> Style {
    read_active(|active| active.theme.style(name).into())
}

fn color(name: &str) -> Color {
    read_active(|active| opaline_color_to_ratatui(active.theme.color(name)))
}

#[cfg(not(test))]
fn read_active<T>(read: impl FnOnce(&ActiveTheme) -> T) -> T {
    let guard = active_theme()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    read(&guard)
}

#[cfg(test)]
fn read_active<T>(read: impl FnOnce(&ActiveTheme) -> T) -> T {
    ACTIVE_THEME.with(|theme| {
        let guard = theme
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        read(&guard)
    })
}

#[cfg(not(test))]
fn write_active<T>(write: impl FnOnce(&mut ActiveTheme) -> T) -> T {
    let mut guard = active_theme()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    write(&mut guard)
}

#[cfg(test)]
fn write_active<T>(write: impl FnOnce(&mut ActiveTheme) -> T) -> T {
    ACTIVE_THEME.with(|theme| {
        let mut guard = theme
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        write(&mut guard)
    })
}

fn app_theme(name: &str) -> Option<Theme> {
    let mut theme = load_by_name(&normalize_theme_name(name))?;
    register_mimir_roles(&mut theme);
    Some(theme)
}

fn normalize_theme_name(name: &str) -> String {
    let name = name.trim();
    if name.is_empty() || name == "default" {
        DEFAULT_THEME_NAME.to_string()
    } else {
        name.to_string()
    }
}

fn register_mimir_roles(theme: &mut Theme) {
    let base = theme.color(tokens::BG_BASE);
    let panel = theme.color(tokens::BG_PANEL);
    let accent = theme.color(tokens::ACCENT_PRIMARY);
    let secondary = theme.color(tokens::ACCENT_SECONDARY);
    let success = theme.color(tokens::SUCCESS);
    let error = theme.color(tokens::ERROR);

    let shell_output = if theme.meta.name.eq_ignore_ascii_case("nord") {
        theme.color("nord3")
    } else {
        theme.color(tokens::TEXT_MUTED)
    };

    theme.register_default_token(SHELL_OUTPUT_ROLE, shell_output);

    theme.register_default_token(PROMPT_BG_TOKEN, mix(base, panel, 0.65));
    theme.register_default_token(PROMPT_MARKER_TOKEN, accent);
    theme.register_default_token(SHELL_PROMPT_MARKER_TOKEN, theme.color(tokens::WARNING));
    theme.register_default_token(USER_MARKER_TOKEN, success);
    theme.register_default_token(ASSISTANT_MARKER_TOKEN, secondary);
    theme.register_default_token(HEADING_TOKEN, secondary);
    theme.register_default_token(INLINE_CODE_TOKEN, accent);
    theme.register_default_token(QUOTE_TOKEN, theme.color(tokens::TEXT_MUTED));
    theme.register_default_token(DIFF_ADDITION_BG_TOKEN, mix(base, success, diff_mix(theme)));
    theme.register_default_token(DIFF_DELETION_BG_TOKEN, mix(base, error, diff_mix(theme)));

    theme.register_default_style(
        SHELL_OUTPUT_ROLE,
        OpalineStyle::fg(theme.color(SHELL_OUTPUT_ROLE)),
    );

    theme.register_default_style(
        styles::INLINE_CODE,
        OpalineStyle::fg(theme.color(INLINE_CODE_TOKEN)),
    );
}

fn diff_mix(theme: &Theme) -> f32 {
    if theme.is_light() { 0.12 } else { 0.20 }
}

fn mix(base: OpalineColor, accent: OpalineColor, amount: f32) -> OpalineColor {
    base.lerp(accent, amount)
}

fn opaline_color_to_ratatui(color: OpalineColor) -> Color {
    Color::Rgb(color.r, color.g, color.b)
}
