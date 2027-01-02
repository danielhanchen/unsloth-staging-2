// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Themes use 24-bit colors. A terminal that cannot show them gets the nearest
//! of its 256 colors, and `NO_COLOR` gets none.

use std::env;

use ratatui::{
    buffer::Buffer,
    style::{Color, Modifier},
};

use crate::ui::theme::{accent_color, highlight_bg};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ColorSupport {
    True,
    Indexed,
    None,
}

impl ColorSupport {
    pub(super) fn from_env() -> Self {
        Self::detect(|name| env::var(name).ok())
    }

    fn detect(var: impl Fn(&str) -> Option<String>) -> Self {
        let is = |name: &str, value: &str| var(name).is_some_and(|found| found == value);
        if var("NO_COLOR").is_some_and(|value| !value.is_empty()) {
            return Self::None;
        }
        if is("COLORTERM", "truecolor") || is("COLORTERM", "24bit") {
            return Self::True;
        }
        // Only terminals known not to understand 24-bit colors: many that do
        // are not named by the environment, for example over SSH.
        if is("TERM_PROGRAM", "Apple_Terminal") || is("TERM", "linux") {
            Self::Indexed
        } else {
            Self::True
        }
    }

    pub(super) fn apply(self, buffer: &mut Buffer) {
        if self == Self::True {
            return;
        }
        let marks = [accent_color(), highlight_bg()];
        for cell in &mut buffer.content {
            // The cursor, a chosen row and selected text differ only by color.
            if self == Self::None && marks.contains(&cell.bg) {
                cell.modifier.insert(Modifier::REVERSED);
            }
            cell.fg = self.color(cell.fg);
            cell.bg = self.color(cell.bg);
        }
    }

    fn color(self, color: Color) -> Color {
        match (self, color) {
            (Self::None, _) => Color::Reset,
            (Self::Indexed, Color::Rgb(red, green, blue)) => {
                Color::Indexed(nearest([red, green, blue]))
            }
            _ => color,
        }
    }
}

/// The nearest color of the 6x6x6 cube or the gray ramp.
fn nearest(color: [u8; 3]) -> u8 {
    const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let distance = |other: [u8; 3]| -> u32 {
        color
            .iter()
            .zip(other)
            .map(|(left, right)| u32::from(left.abs_diff(right)).pow(2))
            .sum()
    };
    let steps = color.map(|value| {
        (0_u8..6)
            .min_by_key(|step| LEVELS[usize::from(*step)].abs_diff(value))
            .unwrap_or(0)
    });
    let cube = steps.map(|step| LEVELS[usize::from(step)]);
    let mean = color.iter().map(|value| u32::from(*value)).sum::<u32>() / 3;
    let ramp = u8::try_from((mean.saturating_sub(3) / 10).min(23)).unwrap_or(23);
    let gray = 8 + ramp * 10;
    if distance([gray; 3]) < distance(cube) {
        232 + ramp
    } else {
        16 + 36 * steps[0] + 6 * steps[1] + steps[2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colors_follow_what_the_terminal_can_show() {
        for (vars, expected) in [
            (&[][..], ColorSupport::True),
            (&[("TERM", "xterm-256color")], ColorSupport::True),
            (&[("TERM_PROGRAM", "Apple_Terminal")], ColorSupport::Indexed),
            (
                &[
                    ("TERM_PROGRAM", "Apple_Terminal"),
                    ("COLORTERM", "truecolor"),
                ],
                ColorSupport::True,
            ),
            (&[("TERM", "linux")], ColorSupport::Indexed),
            (
                &[("NO_COLOR", "1"), ("COLORTERM", "truecolor")],
                ColorSupport::None,
            ),
            (&[("NO_COLOR", "")], ColorSupport::True),
        ] {
            let found = ColorSupport::detect(|name| {
                vars.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| (*value).to_string())
            });
            assert_eq!(found, expected, "{vars:?}");
        }
        assert_eq!(nearest([255, 0, 0]), 196);
        assert_eq!(nearest([255, 255, 255]), 231);
        assert_eq!(nearest([36, 41, 51]), 235);
        assert_eq!(ColorSupport::None.color(Color::Red), Color::Reset);
    }

    #[test]
    fn the_cursor_stays_visible_without_colors() {
        let mut buffer = Buffer::with_lines(["ab"]);
        buffer[(0, 0)].set_bg(accent_color());
        buffer[(1, 0)].set_fg(accent_color());
        ColorSupport::None.apply(&mut buffer);
        assert!(buffer[(0, 0)].modifier.contains(Modifier::REVERSED));
        assert!(!buffer[(1, 0)].modifier.contains(Modifier::REVERSED));
        assert_eq!(buffer[(0, 0)].bg, Color::Reset);
        assert_eq!(buffer[(1, 0)].fg, Color::Reset);
    }
}
