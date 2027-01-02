// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

//! Lines of folded tool results, chosen from the saved originals at each checkpoint, never from an earlier one.

use std::collections::{HashMap, HashSet};

use mimir_memory::{SessionCompactionTrigger, SessionDisplayEntry, SessionDisplayItem};
use mimir_types::Message;

use super::processor::{bounded, one_line};
use crate::ToolOutputProjection;

pub(super) const EVIDENCE_HEADING: &str = "DONE SO FAR";
const EVIDENCE_NOTE: &str = "Calls already made, oldest first. Of a result that is no longer shown, only the lines quoted here are left. A file can be read again and a command run again.\n";
const MAX_EVIDENCE_CHARS: usize = 16_384;
const LINE_CHARS: usize = 320;
const SOURCE_CHARS: usize = 160;
const LINES_PER_RESULT: usize = 8;
/// A request word in more than this share of the lines tells none apart.
const COMMON_SHARE: usize = 4;
/// A line shown by more files or commands than this is a standing phrase.
const COMMON_SOURCES: usize = 2;
/// From this many lines of one shape on they are rows of a table or a log.
const ROWS_ALIKE: usize = 5;

struct Folded {
    source: String,
    first: usize,
    times: usize,
    shown: bool,
    path: Option<String>,
    lines: Vec<String>,
}

impl Folded {
    fn label(&self) -> String {
        let mut label = self.source.clone();
        if self.times > 1 {
            label.push_str(&format!(" ({} times)", self.times));
        }
        if self.shown {
            label.push_str(" (result shown below)");
        }
        label
    }
}

/// The room for the quotes: a sixteenth of the window at four characters per
/// token, and no more than at 64k, as they stay in every request from then on.
#[derive(Clone, Copy)]
struct Room {
    chars: usize,
    /// A table of numbers takes a token for every digit.
    digits_as_tokens: bool,
}

impl Room {
    fn of(context_window: u64) -> Self {
        let small = crate::context_analyzer::is_small_window(context_window);
        Self {
            chars: usize::try_from(context_window / 4)
                .ok()
                .filter(|_| small)
                .unwrap_or(MAX_EVIDENCE_CHARS),
            digits_as_tokens: !small,
        }
    }

    fn cost(self, text: &str) -> usize {
        let digits = if self.digits_as_tokens {
            text.bytes().filter(u8::is_ascii_digit).count()
        } else {
            0
        };
        text.chars().count() + 3 * digits
    }
}

/// Repeated calls keep their place and get a count; without both the model goes in circles.
pub(super) fn render_evidence(
    originals: &[SessionDisplayEntry],
    kept: &[Message],
    requests: &[String],
    context_window: u64,
) -> String {
    let folded = folded_results(originals, kept);
    if folded.iter().all(|result| result.shown) {
        return String::new();
    }
    let room = Room::of(context_window);
    let chosen = choose_lines(&folded, requests, room);
    let mut output = String::new();
    let notices = missing_lines(&folded, &chosen, room);
    let mut listed = folded.iter().zip(chosen).zip(notices).collect::<Vec<_>>();
    listed.sort_by_key(|((result, _), _)| result.first);
    for ((result, picked), notice) in listed {
        let Some(mut picked) = picked else {
            continue;
        };
        output.push_str("- ");
        output.push_str(&result.label());
        output.push('\n');
        picked.sort_unstable();
        for line in picked {
            output.push_str("  > ");
            output.push_str(&result.lines[line]);
            output.push('\n');
        }
        output.push_str(&notice);
    }
    if output.is_empty() {
        return output;
    }
    format!("\n## {EVIDENCE_HEADING}\n{EVIDENCE_NOTE}{output}")
}

/// How many lines of each result are gone: without it the rows still shown were
/// taken for all of them. A few are not worth a line. Quoted lines take the room
/// first, then the newest results.
fn missing_lines(folded: &[Folded], chosen: &[Option<Vec<usize>>], limit: Room) -> Vec<String> {
    let used = folded
        .iter()
        .zip(chosen)
        .filter_map(|(result, picked)| {
            let quoted = picked
                .as_ref()?
                .iter()
                .map(|line| limit.cost(&result.lines[*line]) + 5);
            Some(limit.cost(&result.label()) + 3 + quoted.sum::<usize>())
        })
        .sum::<usize>();
    let mut room = limit.chars.saturating_sub(used);
    let mut notices = vec![String::new(); folded.len()];
    for (index, picked) in chosen.iter().enumerate().rev() {
        let missing = picked
            .as_ref()
            .map_or(0, |picked| folded[index].lines.len() - picked.len());
        if missing >= ROWS_ALIKE {
            let notice = format!("  [{missing} more lines, no longer shown]\n");
            if let Some(left) = room.checked_sub(notice.len()) {
                room = left;
                notices[index] = notice;
            }
        }
    }
    notices
}

fn folded_results(originals: &[SessionDisplayEntry], kept: &[Message]) -> Vec<Folded> {
    let kept = kept
        .iter()
        .filter_map(|message| Some(message.as_tool_result()?.tool_call_id.as_str()))
        .collect::<HashSet<_>>();
    let start = originals
        .iter()
        .rposition(|entry| {
            matches!(&entry.item, SessionDisplayItem::Compaction(checkpoint)
                if checkpoint.trigger == SessionCompactionTrigger::PlanHandoff)
        })
        .map_or(0, |index| index + 1);
    let mut folded = Vec::<Folded>::new();
    for (place, entry) in originals[start..].iter().enumerate() {
        let SessionDisplayItem::Message(Message::ToolResult(result)) = &entry.item else {
            continue;
        };
        let Some(projection) =
            ToolOutputProjection::from_details(&result.details, result.display_content_text())
        else {
            continue;
        };
        let retention = &projection.retention;
        for file in &retention.file_changes {
            // Lines read before the change may be gone from the file.
            for earlier in &mut folded {
                if earlier.path.as_ref() == Some(&file.path) {
                    earlier.lines.clear();
                }
            }
        }
        let shown = kept.contains(result.tool_call_id.as_str());
        if result.tool_name == mimir_tools::tool_names::UPDATE_STATUS {
            continue;
        }
        let mut push = |subject: &str, path: Option<&str>, lines: Vec<String>| {
            let source = bounded(
                &format!("{}: {}", result.tool_name, one_line(subject)),
                SOURCE_CHARS,
            );
            let earlier = folded
                .iter()
                .position(|earlier| earlier.source == source)
                .map(|index| folded.remove(index));
            folded.push(Folded {
                source,
                first: earlier.as_ref().map_or(place, |earlier| earlier.first),
                times: earlier.map_or(0, |earlier| earlier.times) + 1,
                shown,
                path: path.map(str::to_string),
                lines: if shown { Vec::new() } else { lines },
            });
        };
        if let Some(shell) = &retention.shell {
            push(
                &shell.command,
                None,
                kept_lines(projection.model_text.lines()),
            );
        } else if !retention.source_reads.is_empty() {
            for read in &retention.source_reads {
                let subject = match (read.start_line, read.end_line) {
                    (Some(start), Some(end)) if start > 1 || end < read.total_lines => format!(
                        "{} (lines {start} to {end} of {})",
                        read.path, read.total_lines
                    ),
                    _ => read.path.clone(),
                };
                push(
                    &subject,
                    Some(&read.path),
                    kept_lines(file_section(&projection.model_text, &read.path)),
                );
            }
        } else if retention.file_changes.is_empty() {
            let title = result
                .presentation
                .as_ref()
                .and_then(|presentation| presentation.summary.as_deref())
                .unwrap_or_default();
            push(title, None, kept_lines(projection.model_text.lines()));
        } else {
            // A changed file is only named: its result repeats the call.
            for file in &retention.file_changes {
                push(&file.path, Some(&file.path), Vec::new());
            }
        }
    }
    folded
}

fn file_section<'a>(text: &'a str, path: &str) -> impl Iterator<Item = &'a str> {
    let marker = format!("--- {path} ---");
    text.lines()
        .skip_while(move |line| *line != marker)
        .skip(1)
        .take_while(|line| !(line.starts_with("--- ") && line.ends_with(" ---")))
        .filter(|line| mimir_tools::source_rows::split_numbered_row(line).is_some())
}

fn kept_lines<'a>(lines: impl Iterator<Item = &'a str>) -> Vec<String> {
    lines
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| bounded(line, LINE_CHARS))
        .collect()
}

/// The chosen lines per result, `None` when its name does not fit. Results are
/// named first, newest first, in at most half of the room. Then the results
/// take turns: lines that share words with the user's requests, best first, the
/// first and the last line, and at the end asked rows of a table, whose rows
/// all read alike.
fn choose_lines(folded: &[Folded], requests: &[String], limit: Room) -> Vec<Option<Vec<usize>>> {
    let mut budget = limit.chars;
    let mut names = budget / 2;
    let mut chosen = folded
        .iter()
        .rev()
        .map(|result| {
            let cost = limit.cost(&result.label()) + 3;
            let fits = cost <= names;
            if fits {
                names -= cost;
                budget -= cost;
            }
            fits.then(Vec::new)
        })
        .collect::<Vec<Option<Vec<usize>>>>();
    chosen.reverse();

    let mut asked = HashSet::<String>::new();
    for text in requests {
        each_word(text, |word| {
            asked.insert(word.to_string());
        });
    }
    let mut uses = HashMap::<&str, usize>::new();
    // The newest result with a line, and the files or commands that show it.
    let mut holders = HashMap::<&str, (usize, Vec<&str>)>::new();
    let mut total = 0usize;
    let shared = folded
        .iter()
        .enumerate()
        .map(|(index, result)| {
            for line in &result.lines {
                let (newest, sources) = holders.entry(line).or_default();
                *newest = index;
                let source = result.path.as_deref().unwrap_or(&result.source);
                // More than this many are all the same to `own`.
                if sources.len() <= COMMON_SOURCES && !sources.contains(&source) {
                    sources.push(source);
                }
            }
            result
                .lines
                .iter()
                .map(|line| {
                    total += 1;
                    let mut shared = Vec::new();
                    each_word(line, |word| {
                        if let Some(word) = asked.get(word)
                            && !shared.contains(&word.as_str())
                        {
                            shared.push(word.as_str());
                        }
                    });
                    for word in &shared {
                        *uses.entry(*word).or_default() += 1;
                    }
                    shared
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let weight = |word: &&str| {
        let uses = uses[word];
        if uses > 3 && uses * COMMON_SHARE > total {
            return 0;
        }
        // Whole numbers keep the order the same on every machine.
        (total / uses).ilog2() + 1
    };

    // (turn, score, result, line)
    let mut candidates = Vec::new();
    for (index, result) in folded.iter().enumerate() {
        if chosen[index].is_none() {
            continue;
        }
        let shapes = result
            .lines
            .iter()
            .map(|line| shape(line))
            .collect::<Vec<_>>();
        let mut alike = HashMap::<&str, usize>::new();
        for shape in &shapes {
            *alike.entry(shape).or_default() += 1;
        }
        let own = |line: &usize| {
            let (newest, sources) = &holders[result.lines[*line].as_str()];
            *newest == index && sources.len() <= COMMON_SOURCES
        };
        let (mut rows, mut asked_lines): (Vec<_>, Vec<_>) = shared[index]
            .iter()
            .enumerate()
            .map(|(line, shared)| (shared.iter().map(weight).sum::<u32>(), line))
            .filter(|(score, line)| *score > 0 && own(line))
            .partition(|(_, line)| alike[shapes[*line].as_str()] >= ROWS_ALIKE);
        for lines in [&mut rows, &mut asked_lines] {
            lines.sort_by_key(|(score, line)| (std::cmp::Reverse(*score), *line));
            lines.truncate(LINES_PER_RESULT);
        }
        let ends = [
            (0..result.lines.len()).find(own),
            (0..result.lines.len()).rfind(own),
        ];
        asked_lines.extend(ends.into_iter().flatten().map(|line| (0, line)));
        asked_lines.extend(rows);
        for (turn, (score, line)) in asked_lines.into_iter().enumerate() {
            candidates.push((turn, score, index, line));
        }
    }
    candidates.sort_by_key(|(turn, score, index, _)| {
        (*turn, std::cmp::Reverse(*score), std::cmp::Reverse(*index))
    });
    for (_, _, index, line) in candidates {
        let cost = limit.cost(&folded[index].lines[line]) + 5;
        let picked = chosen[index]
            .as_mut()
            .expect("only named results have candidates");
        if cost <= budget && !picked.contains(&line) {
            budget -= cost;
            picked.push(line);
        }
    }
    chosen
}

fn shape(line: &str) -> String {
    let mut shape = String::new();
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if !ch.is_alphanumeric() {
            shape.push(ch);
            continue;
        }
        let mut digit = ch.is_numeric();
        while let Some(next) = chars.next_if(|next| next.is_alphanumeric()) {
            digit |= next.is_numeric();
        }
        shape.push(if digit { '0' } else { 'a' });
    }
    shape
}

/// Calls `found` with every word and number in lower case; scripts without
/// spaces give pairs of characters. One buffer serves all words, as this runs
/// over the whole history.
fn each_word(text: &str, mut found: impl FnMut(&str)) {
    let mut word = String::new();
    for run in text.split(|ch: char| !ch.is_alphanumeric()) {
        word.clear();
        word.extend(run.chars().flat_map(char::to_lowercase));
        if word
            .chars()
            .any(|ch| ('\u{2E80}'..='\u{D7FF}').contains(&ch))
        {
            let starts = word
                .char_indices()
                .map(|(start, _)| start)
                .chain([word.len()])
                .collect::<Vec<_>>();
            for pair in starts.windows(3) {
                found(&word[pair[0]..pair[2]]);
            }
        } else if word.chars().nth(1).is_some() {
            found(&word);
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::history_compression) fn read(index: usize, text: &str) -> SessionDisplayEntry {
        let mut result = Message::tool_result(format!("call-{index}"), "shell", text, false);
        let Message::ToolResult(message) = &mut result else {
            unreachable!("built as a tool result");
        };
        let projection = ToolOutputProjection {
            display: crate::ToolDisplayProjection {
                text: String::new(),
                availability: crate::ToolDisplayAvailability::CanonicalMessage,
            },
            model_text: text.to_string(),
            raw_artifact: None,
            reductions: Vec::new(),
            retention: crate::ToolRetentionFacts {
                shell: Some(crate::RetainedShellFacts {
                    command: format!("cat report_{index}.txt"),
                    exit_code: Some(0),
                    timed_out: false,
                    timeout_seconds: None,
                    cwd: None,
                    new_cwd: None,
                    duration_ms: 0,
                }),
                source_reads: Vec::new(),
                file_changes: Vec::new(),
                retrieval: None,
                failure: crate::ToolFailureFacts {
                    is_error: false,
                    retry_policy: "none".to_string(),
                    critical_lines: Vec::new(),
                },
            },
        };
        projection.write_to_details(&mut message.details);
        SessionDisplayEntry {
            entry_id: format!("result-{index}"),
            at: String::new(),
            item: SessionDisplayItem::Message(result),
        }
    }

    #[test]
    fn a_changed_file_is_named_without_its_old_lines() {
        let mut view = read(0, "--- lib.rs ---\n[Lines: 1-1 of 1]\n1\tThe code is old\n");
        let mut change = read(1, "Edited lib.rs");
        for (entry, changed) in [(&mut view, false), (&mut change, true)] {
            let SessionDisplayItem::Message(Message::ToolResult(message)) = &mut entry.item else {
                unreachable!("built as a tool result");
            };
            let mut projection = ToolOutputProjection::from_details(
                &message.details,
                message.display_content_text(),
            )
            .expect("projection");
            projection.retention.shell = None;
            if changed {
                message.tool_name = "edit_file".to_string();
                projection.retention.file_changes = vec![crate::RetainedFileChange {
                    path: "lib.rs".to_string(),
                    status: mimir_tools::FileChangeStatus::Updated,
                    additions: None,
                    deletions: None,
                    replacements: None,
                }];
            } else {
                message.tool_name = "read_file".to_string();
                projection.retention.source_reads = vec![crate::RetainedSourceRead {
                    path: "lib.rs".to_string(),
                    start_line: None,
                    end_line: None,
                    total_lines: 1,
                    content_fingerprint: String::new(),
                }];
            }
            projection.write_to_details(&mut message.details);
        }
        let asked = ["What is the code?".to_string()];
        let before = render_evidence(std::slice::from_ref(&view), &[], &asked, 32_768);
        assert!(before.contains("- read_file: lib.rs\n  > 1\tThe code is old\n"));
        let after = render_evidence(&[view, change], &[], &asked, 32_768);
        assert!(
            after.ends_with("- read_file: lib.rs\n- edit_file: lib.rs\n"),
            "{after}"
        );
    }

    #[test]
    fn a_total_comes_before_rows_that_share_more_with_the_request() {
        let mut lines = (1..=90)
            .map(|row| format!("order {row} costs {}", row * 22 % 97))
            .collect::<Vec<_>>();
        lines.push("total 95de46".to_string());
        let asked = ["Run it for 22, 40 and 52, then list the totals of 7, 69 and 77.".to_string()];
        let text = render_evidence(&[read(0, &lines.join("\n"))], &[], &asked, 1_024);
        assert!(text.contains("  > total 95de46\n"), "{text}");
    }

    #[test]
    fn each_file_of_one_read_gets_its_own_lines() {
        let text = (0..6)
            .map(|index| format!("--- inbox/{index}.txt ---\n1\tOrder list\n2\tTOTAL {index}77\n"))
            .collect::<String>();
        let mut view = read(0, &text);
        let SessionDisplayItem::Message(Message::ToolResult(message)) = &mut view.item else {
            unreachable!("built as a tool result");
        };
        message.tool_name = "read_file".to_string();
        let mut projection =
            ToolOutputProjection::from_details(&message.details, message.display_content_text())
                .expect("projection");
        projection.retention.shell = None;
        projection.retention.source_reads = (0..6)
            .map(|index| crate::RetainedSourceRead {
                path: format!("inbox/{index}.txt"),
                start_line: Some(1),
                end_line: Some(2),
                total_lines: if index == 5 { 40 } else { 2 },
                content_fingerprint: String::new(),
            })
            .collect();
        projection.write_to_details(&mut message.details);
        let text = render_evidence(&[view], &[], &["name each total".to_string()], 8_192);
        for index in 0..5 {
            let part = format!("- read_file: inbox/{index}.txt\n  > 2\tTOTAL {index}77\n");
            assert!(text.contains(&part), "{part} in {text}");
        }
        assert!(text.contains("- read_file: inbox/5.txt (lines 1 to 2 of 40)\n"));
    }

    fn reports(count: usize) -> Vec<SessionDisplayEntry> {
        (0..count)
            .map(|index| {
                let mut lines = (0..60)
                    .map(|row| format!("row {row} of store {index} holds {} boxes", row * 7))
                    .collect::<Vec<_>>();
                lines.insert(
                    31,
                    format!("The code of report {index} is K-{}", index * 37),
                );
                read(index, &lines.join("\n"))
            })
            .collect()
    }

    #[test]
    fn a_large_window_quotes_no_more_than_64k_would() {
        // Rows of digits take about a token per character.
        let rows = (0..200)
            .map(|row| format!("report {row}: {}", "1234567890".repeat(8)))
            .collect::<Vec<_>>();
        let originals = (0..40)
            .map(|index| read(index, &rows.join(&format!(" {index}\n"))))
            .collect::<Vec<_>>();
        let requests = ["Read every report.".to_string()];
        for window in [65_536, 1_048_576] {
            let text = render_evidence(&originals, &[], &requests, window);
            let digits = text.bytes().filter(u8::is_ascii_digit).count();
            let tokens = digits + (text.len() - digits) / 4;
            assert!((2_000..4_400).contains(&tokens), "{tokens}");
        }
    }

    #[test]
    fn asked_lines_of_every_folded_result_stay_word_for_word() {
        let originals = reports(40);
        let kept = [Message::tool_result("call-39", "shell", "", false)];
        let requests = ["Read all reports, then name the code of each report.".to_string()];
        let started = std::time::Instant::now();
        let text = render_evidence(&originals, &kept, &requests, 16_384);
        println!("40 results: {:?}", started.elapsed());
        for index in 0..39 {
            let line = format!("  > The code of report {index} is K-{}\n", index * 37);
            assert!(text.contains(&line), "{line} in {text}");
        }
        assert!(text.ends_with("- shell: cat report_39.txt (result shown below)\n"));
        assert!(text.chars().count() <= Room::of(16_384).chars + 400);
    }

    #[test]
    fn a_folded_result_says_how_many_lines_are_gone() {
        let originals = reports(2);
        let kept = [Message::tool_result("call-1", "shell", "", false)];
        let asked = ["code".to_string()];
        let text = render_evidence(&originals, &kept, &asked, 32_768);
        let quoted = text.matches("  > ").count();
        assert!(quoted > 0);
        let notice = format!("  [{} more lines, no longer shown]\n", 61 - quoted);
        assert_eq!(text.matches("no longer shown]").count(), 1, "{text}");
        assert!(text.contains(&notice), "{notice} in {text}");
        let text = render_evidence(&reports(40), &[], &asked, 8_192);
        assert!(text.contains("The code of report 39 is"), "{text}");
        assert!(text.chars().count() <= Room::of(8_192).chars + 400);
    }

    #[test]
    fn a_line_two_reads_share_is_quoted_from_the_newer_one() {
        let originals = [
            read(0, "head\nThe code is K-7\n"),
            read(1, "The code is K-7\nend\n"),
        ];
        let text = render_evidence(&originals, &[], &["code".to_string()], 8_192);
        assert_eq!(text.matches("The code is K-7").count(), 1, "{text}");
        assert!(
            text.contains("report_1.txt\n  > The code is K-7\n"),
            "{text}"
        );
    }

    #[test]
    fn a_repeated_call_keeps_its_place_and_is_counted() {
        let mut originals = reports(3);
        for round in 0..2 {
            let mut again = reports(1).remove(0);
            let SessionDisplayItem::Message(Message::ToolResult(message)) = &mut again.item else {
                unreachable!("built as a tool result");
            };
            message.tool_call_id = format!("again-{round}");
            originals.push(again);
        }
        let names = |kept: &[Message]| {
            render_evidence(&originals, kept, &["code".to_string()], 8_192)
                .lines()
                .filter(|line| line.starts_with("- "))
                .map(str::to_string)
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&[])[0], "- shell: cat report_0.txt (3 times)");
        assert_eq!(names(&[])[2], "- shell: cat report_2.txt");
        let kept = [Message::tool_result("again-1", "shell", "", false)];
        assert_eq!(
            names(&kept)[0],
            "- shell: cat report_0.txt (3 times) (result shown below)"
        );
    }

    #[test]
    fn a_full_budget_names_the_newest_results_and_a_plan_starts_over() {
        let mut originals = reports(500);
        let started = std::time::Instant::now();
        let text = render_evidence(&originals, &[], &["code of each report".to_string()], 8_192);
        println!("500 results: {:?}", started.elapsed());
        assert!(text.contains("cat report_499.txt"));
        assert!(!text.contains("cat report_0.txt"));

        originals.push(SessionDisplayEntry {
            entry_id: "plan".to_string(),
            at: String::new(),
            item: SessionDisplayItem::Compaction(mimir_memory::SessionCompactionDisplay {
                trigger: SessionCompactionTrigger::PlanHandoff,
                checkpoint_id: "plan".to_string(),
                messages: Vec::new(),
                measurement: None,
            }),
        });
        assert!(render_evidence(&originals, &[], &[], 8_192).is_empty());
    }
}
