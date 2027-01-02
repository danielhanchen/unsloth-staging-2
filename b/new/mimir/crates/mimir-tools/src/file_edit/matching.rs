// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{Document, Strings, lines_of};
use std::cmp::{Ordering, Reverse};
use std::collections::HashSet;
use std::ops::Range;

const BLOCK_MIDDLE_SIMILARITY: f64 = 0.65;
const MAX_QUOTED_CHARS: usize = 60;
const CLOSEST_SIMILARITY: f64 = 0.5;
const MAX_CLOSEST_WORK: usize = 20_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Level {
    Exact,
    LineTrimmed,
    Normalized,
    Escape,
    /// At least three lines: similar between distinctive equal ends, or all equal but one.
    SimilarBlock,
}

impl Level {
    const ALL: [Self; 5] = [
        Self::Exact,
        Self::LineTrimmed,
        Self::Normalized,
        Self::Escape,
        Self::SimilarBlock,
    ];

    fn find(self, document: &Document<'_>, strings: &Strings) -> Option<Matches> {
        // Whitespace alone would match nearly anywhere once tolerated.
        if self != Self::Exact && strings.old.trim().is_empty() {
            return None;
        }
        let old_lines = lines_of(&strings.old);
        let (ranges, tolerated, strings) = match self {
            Self::Exact => (
                occurrences(&document.text, &strings.old),
                String::new(),
                strings.clone(),
            ),
            Self::LineTrimmed => (
                document.windows(old_lines.len(), |line, index| {
                    line.trim() == old_lines[index].trim()
                }),
                "ignoring whitespace at the start and end of lines".into(),
                strings.clone(),
            ),
            Self::Normalized => {
                let wanted = old_lines.iter().map(|line| fold(line)).collect::<Vec<_>>();
                (
                    document.windows(old_lines.len(), |line, index| fold(line) == wanted[index]),
                    "ignoring whitespace and typographic quotes, dashes and spaces".into(),
                    strings.clone(),
                )
            }
            Self::Escape => {
                let kinds = escape_kinds(&strings.old);
                if kinds.is_empty() {
                    return None;
                }
                let unescaped = Strings {
                    old: unescape(&strings.old, &kinds),
                    new: unescape(&strings.new, &kinds),
                };
                let listed = kinds
                    .iter()
                    .map(|kind| format!("\\{kind}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                (
                    occurrences(&document.text, &unescaped.old),
                    format!("after unescaping {listed} in old_string and new_string"),
                    unescaped,
                )
            }
            Self::SimilarBlock => {
                let (ranges, tolerated) = similar_blocks(document, &old_lines);
                (ranges, tolerated, strings.clone())
            }
        };
        (!ranges.is_empty()).then_some(Matches {
            level: self,
            ranges,
            strings,
            tolerated,
        })
    }

    pub(super) fn ignored_difference(self, strings: &Strings) -> Option<&'static str> {
        let lines = |text: &str, map: fn(&str) -> String| {
            lines_of(text).into_iter().map(map).collect::<Vec<_>>()
        };
        let (equal, ignored) = match self {
            Self::Exact => return None,
            Self::Escape => (strings.old == strings.new, "escaping"),
            Self::LineTrimmed | Self::SimilarBlock => {
                let trimmed = |line: &str| line.trim().to_string();
                (
                    lines(&strings.old, trimmed) == lines(&strings.new, trimmed),
                    "whitespace at the start and end of lines",
                )
            }
            Self::Normalized => (
                lines(&strings.old, fold) == lines(&strings.new, fold),
                "whitespace and typographic quotes, dashes and spaces",
            ),
        };
        equal.then_some(ignored)
    }

    /// Whether a match is applied as a line diff, not by replacing the matched text.
    pub(super) const fn applies_lines(self) -> bool {
        matches!(
            self,
            Self::LineTrimmed | Self::Normalized | Self::SimilarBlock
        )
    }
}

pub(super) struct Matches {
    pub(super) level: Level,
    pub(super) ranges: Vec<Range<usize>>,
    /// Unescaped for [`Level::Escape`], as requested otherwise.
    pub(super) strings: Strings,
    pub(super) tolerated: String,
}

pub(super) fn find(document: &Document<'_>, strings: &Strings) -> Option<Matches> {
    Level::ALL
        .into_iter()
        .find_map(|level| level.find(document, strings))
}

pub(super) fn occurrences(text: &str, needle: &str) -> Vec<Range<usize>> {
    let mut found = Vec::new();
    if needle.is_empty() {
        return found;
    }
    let mut from = 0;
    while let Some(at) = text[from..].find(needle) {
        let start = from + at;
        found.push(start..start + needle.len());
        from = start + text[start..].chars().next().map_or(1, char::len_utf8);
    }
    found
}

pub(super) fn fold(line: &str) -> String {
    let mut folded = String::with_capacity(line.len());
    let mut space = false;
    for ch in line.chars() {
        let ch = match ch {
            '\u{200B}'..='\u{200D}' | '\u{2060}' | '\u{FEFF}' => continue,
            '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
            '\u{2018}'..='\u{201B}' => '\'',
            '\u{201C}'..='\u{201F}' => '"',
            ch if ch.is_whitespace() => {
                space = true;
                continue;
            }
            ch => ch,
        };
        if space && !folded.is_empty() {
            folded.push(' ');
        }
        space = false;
        folded.push(ch);
    }
    folded
}

/// `\r` is left out: file lines are compared without it.
fn escape_kinds(text: &str) -> Vec<char> {
    let mut kinds = Vec::new();
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\'
            && let Some(kind @ ('n' | 't' | '"' | '\'' | '`' | '\\' | '$')) = chars.next()
            && !kinds.contains(&kind)
        {
            kinds.push(kind);
        }
    }
    kinds
}

fn unescape(text: &str, kinds: &[char]) -> String {
    let mut output = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            output.push(ch);
            continue;
        }
        match chars.next() {
            Some(kind) if kinds.contains(&kind) => output.push(match kind {
                'n' => '\n',
                't' => '\t',
                other => other,
            }),
            Some(other) => {
                output.push('\\');
                output.push(other);
            }
            None => output.push('\\'),
        }
    }
    output
}

pub(super) fn is_generic(line: &str) -> bool {
    let word = line
        .trim()
        .trim_start_matches(['}', ')', ']'])
        .trim_end_matches([';', ':', ',', '{', '('])
        .trim();
    !word.chars().any(char::is_alphanumeric)
        || matches!(
            word,
            "end"
                | "fi"
                | "done"
                | "esac"
                | "else"
                | "endif"
                | "then"
                | "do"
                | "begin"
                | "try"
                | "finally"
                | "pass"
                | "return"
                | "break"
                | "continue"
        )
}

enum BlockFit {
    Ends(f64),
    AllBut(usize),
}

fn similar_blocks(document: &Document<'_>, old_lines: &[&str]) -> (Vec<Range<usize>>, String) {
    let count = old_lines.len();
    let lines = document.lines();
    if count < 3 || count > lines.len() {
        return (Vec::new(), String::new());
    }
    let wanted = old_lines.iter().map(|line| line.trim()).collect::<Vec<_>>();
    let distinctive_ends = !is_generic(wanted[0]) && !is_generic(wanted[count - 1]);
    let mut fits = Vec::new();
    for start in 0..=lines.len() - count {
        let block = &lines[start..start + count];
        let ends = (distinctive_ends
            && block[0].trim() == wanted[0]
            && block[count - 1].trim() == wanted[count - 1])
            .then(|| {
                (1..count - 1)
                    .map(|offset| similarity(block[offset].trim(), wanted[offset]))
                    .sum::<f64>()
                    / count_f64(count - 2)
            })
            .filter(|middle| *middle >= BLOCK_MIDDLE_SIMILARITY);
        if let Some(fit) = ends
            .map(BlockFit::Ends)
            .or_else(|| all_but_one(block, &wanted).map(BlockFit::AllBut))
        {
            fits.push((start, fit));
        }
    }
    let tolerated = match fits.as_slice() {
        [] => String::new(),
        [(start, BlockFit::AllBut(index))] => {
            let line = lines[start + index].trim();
            let file = if line.is_empty() {
                "a blank line".to_string()
            } else if line.chars().count() > MAX_QUOTED_CHARS {
                let quoted = line.chars().take(MAX_QUOTED_CHARS).collect::<String>();
                format!("`{quoted}…`")
            } else {
                format!("`{line}`")
            };
            format!(
                "in every line but its line {} (the file has {file} there)",
                index + 1
            )
        }
        fits if fits.iter().all(|(_, fit)| matches!(fit, BlockFit::Ends(_))) => {
            let lowest = fits
                .iter()
                .filter_map(|(_, fit)| match fit {
                    BlockFit::Ends(middle) => Some(*middle),
                    BlockFit::AllBut(_) => None,
                })
                .fold(1.0, f64::min);
            format!(
                "by its first and last lines; the lines between were {}% similar",
                percent(lowest)
            )
        }
        _ => "as similar blocks".into(),
    };
    let ranges = fits
        .iter()
        .map(|(start, _)| document.block(*start, start + count - 1))
        .collect();
    (ranges, tolerated)
}

fn all_but_one(block: &[String], wanted: &[&str]) -> Option<usize> {
    let mut differing = None;
    for (index, (line, wanted)) in block.iter().zip(wanted).enumerate() {
        if line.trim() != *wanted && differing.replace(index).is_some() {
            return None;
        }
    }
    let differing = differing?;
    wanted
        .iter()
        .enumerate()
        .any(|(index, line)| index != differing && !is_generic(line))
        .then_some(differing)
}

/// Rounded down so only equal text reads as 100%.
pub(super) fn percent(similarity: f64) -> String {
    format!("{:.0}", (similarity * 100.0).floor())
}

/// Sørensen–Dice coefficient of character pairs, cheaper than a full diff.
fn similarity(left: &str, right: &str) -> f64 {
    if left == right {
        return 1.0;
    }
    let pairs = |text: &str| {
        let chars = text.chars().collect::<Vec<_>>();
        let mut pairs = chars
            .windows(2)
            .map(|pair| (pair[0], pair[1]))
            .collect::<Vec<_>>();
        pairs.sort_unstable();
        pairs
    };
    let (left, right) = (pairs(left), pairs(right));
    let (mut i, mut j, mut shared) = (0, 0, 0);
    while i < left.len() && j < right.len() {
        match left[i].cmp(&right[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                shared += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let total = left.len() + right.len();
    if total == 0 {
        0.0
    } else {
        count_f64(2 * shared) / count_f64(total)
    }
}

fn count_f64(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

/// Past [`MAX_CLOSEST_WORK`], only the blocks sharing the most words are compared.
pub(super) fn closest(document: &Document<'_>, old_lines: &[&str]) -> Option<(usize, usize, f64)> {
    let wanted = old_lines.iter().map(|line| line.trim()).collect::<Vec<_>>();
    if wanted.iter().all(|line| line.is_empty()) {
        return None;
    }
    let lines = document.lines();
    let count = wanted.len().min(lines.len());
    let windows = lines.len() - count + 1;
    let candidates = if windows.saturating_mul(count) <= MAX_CLOSEST_WORK {
        (0..windows).collect::<Vec<_>>()
    } else {
        let words = |line: &str| {
            line.split(|ch: char| !(ch.is_alphanumeric() || ch == '_'))
                .filter(|word| word.len() >= 3)
                .map(str::to_string)
                .collect::<Vec<_>>()
        };
        let wanted_words = wanted
            .iter()
            .flat_map(|line| words(line))
            .collect::<HashSet<_>>();
        let hits = lines
            .iter()
            .map(|line| {
                words(line)
                    .iter()
                    .filter(|word| wanted_words.contains(*word))
                    .count()
            })
            .collect::<Vec<_>>();
        let mut shared = Vec::with_capacity(windows);
        let mut sum = hits[..count].iter().sum::<usize>();
        shared.push(sum);
        for first in 1..windows {
            sum = sum + hits[first + count - 1] - hits[first - 1];
            shared.push(sum);
        }
        let mut ranked = (0..windows)
            .filter(|&first| shared[first] > 0)
            .collect::<Vec<_>>();
        ranked.sort_by_key(|&first| (Reverse(shared[first]), first));
        ranked.truncate((MAX_CLOSEST_WORK / count).max(1));
        ranked
    };
    let mut best: Option<(usize, f64)> = None;
    for first in candidates {
        let score = (0..count)
            .map(|offset| similarity(lines[first + offset].trim(), wanted[offset]))
            .sum::<f64>()
            / count_f64(wanted.len());
        if best.is_none_or(|(_, best)| score > best) {
            best = Some((first, score));
        }
    }
    best.filter(|(_, score)| *score >= CLOSEST_SIMILARITY)
        .map(|(first, score)| (first, first + count - 1, score))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_ranks_small_slips_above_unrelated_lines() {
        assert!((similarity("same", "same") - 1.0).abs() < f64::EPSILON);
        assert!(similarity("let mut sum = 0;", "let mut sum = 0u32;") > 0.8);
        assert!(similarity("let mut sum = 0;", "return other(value);") < 0.3);
        assert!(similarity("a", "b") < f64::EPSILON);
    }
}
