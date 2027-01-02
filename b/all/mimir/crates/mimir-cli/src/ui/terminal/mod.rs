// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::VecDeque,
    env, io,
    time::{Duration, Instant},
};

use ratatui::{
    Frame, Terminal,
    backend::{Backend, TerminaBackend},
    termina::{
        EventReader, PlatformHandle, PlatformTerminal, Terminal as TerminaTerminalMode,
        escape::csi::{self, Csi, KittyKeyboardFlags},
        style::CursorStyle,
    },
};

use crate::{
    app::App,
    ui::{
        app_view, prepare_app_view, prompt::PromptRenderCache, transcript::TranscriptRenderCache,
        update_selection_snapshot,
    },
};

mod colors;

use colors::ColorSupport;

const FRAME_METRICS_WINDOW: usize = 120;
const FRAME_METRICS_REPORT_EVERY: u64 = 120;

const KEYBOARD_ENHANCEMENT_STACK_DEPTH: u8 = 1;

type AppTerminal = Terminal<TerminaBackend<PlatformTerminal>>;

pub struct TerminalHost {
    terminal: Option<AppTerminal>,
    events: EventReader,
    transcript_cache: TranscriptRenderCache,

    prompt_cache: PromptRenderCache,
    restored: bool,
    mouse_capture: bool,
    colors: ColorSupport,

    frame_metrics: FrameMetrics,
}

impl TerminalHost {
    pub fn start() -> io::Result<Self> {
        let mouse_capture = mouse_capture_enabled();
        let mut output = PlatformTerminal::new()?;
        output.enter_raw_mode()?;
        output.set_panic_hook(move |handle: &mut PlatformHandle| {
            let _ = disable_terminal_modes(handle, mouse_capture);
        });

        let events = output.event_reader();
        let backend = TerminaBackend::new(output);
        let mut terminal = Terminal::new(backend)?;
        if let Err(error) = enable_terminal_modes(terminal.backend_mut(), mouse_capture) {
            let _ = disable_terminal_modes(terminal.backend_mut(), mouse_capture);
            drop(terminal);
            return Err(error);
        }

        Ok(Self {
            terminal: Some(terminal),
            events,
            transcript_cache: TranscriptRenderCache::default(),

            prompt_cache: PromptRenderCache::default(),
            restored: false,
            mouse_capture,
            colors: ColorSupport::from_env(),

            frame_metrics: FrameMetrics::from_env(),
        })
    }

    pub fn event_reader(&self) -> EventReader {
        self.events.clone()
    }

    pub fn draw(&mut self, app: &mut App) -> color_eyre::Result<()> {
        let terminal = self
            .terminal
            .as_mut()
            .ok_or_else(|| io::Error::other("terminal has already been restored"))?;
        draw_terminal(
            terminal,
            app,
            &mut self.transcript_cache,
            &mut self.prompt_cache,
            self.colors,
            &mut self.frame_metrics,
        )?;
        Ok(())
    }

    pub fn restore(&mut self) -> io::Result<()> {
        if self.restored {
            return Ok(());
        }

        let mode_result = if let Some(mut terminal) = self.terminal.take() {
            let result = disable_terminal_modes(terminal.backend_mut(), self.mouse_capture);
            drop(terminal);
            result
        } else {
            Ok(())
        };

        self.restored = true;
        mode_result
    }
}

impl Drop for TerminalHost {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

fn draw_terminal<B: Backend<Error = io::Error>>(
    terminal: &mut Terminal<B>,
    app: &mut App,
    transcript_cache: &mut TranscriptRenderCache,

    prompt_cache: &mut PromptRenderCache,
    colors: ColorSupport,
    frame_metrics: &mut FrameMetrics,
) -> io::Result<()> {
    let total_start = Instant::now();
    let mut timing = FrameTiming::default();
    terminal.draw(|frame| {
        timing = render_frame(frame, app, transcript_cache, prompt_cache, colors);
    })?;
    timing.total = total_start.elapsed();
    frame_metrics.record(timing);
    Ok(())
}

fn render_frame(
    frame: &mut Frame<'_>,
    app: &mut App,
    transcript_cache: &mut TranscriptRenderCache,

    prompt_cache: &mut PromptRenderCache,
    colors: ColorSupport,
) -> FrameTiming {
    let mut timing = FrameTiming::default();
    let area = frame.area();

    let prepare_start = Instant::now();
    let prepared = prepare_app_view(app, area, transcript_cache, prompt_cache);
    timing.prepare = prepare_start.elapsed();

    let render_start = Instant::now();
    frame.render_widget(app_view(app, &prepared, prompt_cache), area);
    timing.render = render_start.elapsed();

    let selection_start = Instant::now();
    update_selection_snapshot(app, &prepared, frame.buffer_mut());
    colors.apply(frame.buffer_mut());
    if cfg!(windows) {
        drop_text_selectors(frame.buffer_mut());
    }
    timing.selection = selection_start.elapsed();
    timing
}

/// The Windows console gives the selector after a marker (`◆︎`) a cell of its own, which shifts the
/// rest of the line. It never draws these markers as emoji.
fn drop_text_selectors(buffer: &mut ratatui::buffer::Buffer) {
    for cell in &mut buffer.content {
        if let Some(marker) = cell.symbol().strip_suffix('\u{fe0e}') {
            let marker = marker.to_string();
            cell.set_symbol(&marker);
        }
    }
}

fn enable_terminal_modes(writer: &mut impl io::Write, mouse_capture: bool) -> io::Result<()> {
    write_dec_set(
        writer,
        csi::DecPrivateModeCode::ClearAndEnableAlternateScreen,
    )?;
    write_dec_reset(writer, csi::DecPrivateModeCode::ShowCursor)?;
    write_dec_set(writer, csi::DecPrivateModeCode::BracketedPaste)?;

    write_csi(
        writer,
        &Csi::Keyboard(csi::Keyboard::PushFlags(keyboard_enhancement_flags())),
    )?;
    if mouse_capture {
        write_dec_set(writer, csi::DecPrivateModeCode::MouseTracking)?;
        write_dec_set(writer, csi::DecPrivateModeCode::ButtonEventMouse)?;
        write_dec_set(writer, csi::DecPrivateModeCode::SGRMouse)?;
    }
    writer.flush()
}

fn disable_terminal_modes(writer: &mut impl io::Write, mouse_capture: bool) -> io::Result<()> {
    write_csi(
        writer,
        &Csi::Keyboard(csi::Keyboard::PopFlags(KEYBOARD_ENHANCEMENT_STACK_DEPTH)),
    )?;

    write_dec_reset(writer, csi::DecPrivateModeCode::BracketedPaste)?;
    if mouse_capture {
        write_dec_reset(writer, csi::DecPrivateModeCode::SGRMouse)?;
        write_dec_reset(writer, csi::DecPrivateModeCode::ButtonEventMouse)?;
        write_dec_reset(writer, csi::DecPrivateModeCode::MouseTracking)?;
    }
    write_csi(
        writer,
        &Csi::Cursor(csi::Cursor::CursorStyle(CursorStyle::Default)),
    )?;
    write_dec_set(writer, csi::DecPrivateModeCode::ShowCursor)?;
    write_dec_reset(
        writer,
        csi::DecPrivateModeCode::ClearAndEnableAlternateScreen,
    )?;
    writer.flush()
}

#[derive(Debug)]
struct FrameMetrics {
    enabled: bool,
    timings: VecDeque<FrameTiming>,
    frames_seen: u64,
}

impl FrameMetrics {
    fn from_env() -> Self {
        Self {
            enabled: env_flag_enabled("MIMIR_TUI_PROFILE"),
            timings: VecDeque::new(),
            frames_seen: 0,
        }
    }

    fn record(&mut self, timing: FrameTiming) {
        if !self.enabled {
            return;
        }

        self.frames_seen = self.frames_seen.saturating_add(1);
        self.timings.push_back(timing);
        while self.timings.len() > FRAME_METRICS_WINDOW {
            self.timings.pop_front();
        }
        if self.frames_seen.is_multiple_of(FRAME_METRICS_REPORT_EVERY) {
            eprintln!("{}", self.summary());
        }
    }

    fn summary(&self) -> String {
        format!(
            "mimir tui profile frames={} total_us[p50={},p95={},max={}] prepare_p95={} render_p95={} selection_p95={}",
            self.frames_seen,
            percentile_us(self.timings.iter().map(|timing| timing.total), 50),
            percentile_us(self.timings.iter().map(|timing| timing.total), 95),
            max_us(self.timings.iter().map(|timing| timing.total)),
            percentile_us(self.timings.iter().map(|timing| timing.prepare), 95),
            percentile_us(self.timings.iter().map(|timing| timing.render), 95),
            percentile_us(self.timings.iter().map(|timing| timing.selection), 95),
        )
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct FrameTiming {
    prepare: Duration,
    render: Duration,
    selection: Duration,
    total: Duration,
}

fn percentile_us(values: impl Iterator<Item = Duration>, percentile: usize) -> u128 {
    let mut values = values
        .map(|duration| duration.as_micros())
        .collect::<Vec<_>>();
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    let index = values.len().saturating_sub(1).saturating_mul(percentile) / 100;
    values[index]
}

fn max_us(values: impl Iterator<Item = Duration>) -> u128 {
    values
        .map(|duration| duration.as_micros())
        .max()
        .unwrap_or(0)
}

fn keyboard_enhancement_flags() -> KittyKeyboardFlags {
    // Disambiguation lets terminals report modified Enter as CSI-u; event types report real key repeats.
    KittyKeyboardFlags::DISAMBIGUATE_ESCAPE_CODES | KittyKeyboardFlags::REPORT_EVENT_TYPES
}

fn write_dec_set(writer: &mut impl io::Write, code: csi::DecPrivateModeCode) -> io::Result<()> {
    write_csi(
        writer,
        &dec_mode(csi::Mode::SetDecPrivateMode, dec_code(code)),
    )
}

fn write_dec_reset(writer: &mut impl io::Write, code: csi::DecPrivateModeCode) -> io::Result<()> {
    write_csi(
        writer,
        &dec_mode(csi::Mode::ResetDecPrivateMode, dec_code(code)),
    )
}

fn dec_code(code: csi::DecPrivateModeCode) -> csi::DecPrivateMode {
    csi::DecPrivateMode::Code(code)
}

fn dec_mode(mode: fn(csi::DecPrivateMode) -> csi::Mode, private_mode: csi::DecPrivateMode) -> Csi {
    Csi::Mode(mode(private_mode))
}

fn write_csi(writer: &mut impl io::Write, csi: &Csi) -> io::Result<()> {
    write!(writer, "{csi}")
}

fn mouse_capture_enabled() -> bool {
    !env_flag_disabled("MIMIR_MOUSE_CAPTURE")
}

fn env_flag_enabled(name: &str) -> bool {
    env::var(name).is_ok_and(|value| !is_disabled_flag(&value))
}

fn env_flag_disabled(name: &str) -> bool {
    env::var(name).is_ok_and(|value| is_disabled_flag(&value))
}

fn is_disabled_flag(value: &str) -> bool {
    matches!(value, "0" | "false" | "FALSE" | "off" | "OFF")
}
