// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! A question is answered in the broker, so its waiting guest never re-enters its own Activation actor.
use super::{
    Arc, Emphasis, InputHandlerId, InputKey, Ordering, PointerAction, ResponsiveScenes, SceneBlock,
    SceneBounds, SceneCallback, SceneLine, SceneSnapshot, SceneSpan, SurfaceContribution,
    SurfaceKind, Tone, TuiBrokerService, TuiInput, TuiOwner, TuiRegistration, bump_revision,
};
use tokio::sync::oneshot;

#[derive(Clone, Debug)]
pub struct QuestionChoice {
    pub label: String,
    pub description: String,
}

#[derive(Clone, Debug)]
pub struct Question {
    pub prompt: String,
    pub choices: Vec<QuestionChoice>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QuestionAnswer {
    Selected { index: u32, label: String },
    Custom(String),
    Cancelled,
}

pub struct QuestionHandle {
    registration: TuiRegistration,
    answer: oneshot::Receiver<QuestionAnswer>,
}

impl QuestionHandle {
    pub async fn receive(&mut self) -> Result<QuestionAnswer, oneshot::error::RecvError> {
        (&mut self.answer).await
    }
}

impl Drop for QuestionHandle {
    fn drop(&mut self) {
        let _ = self
            .registration
            .service
            .withdraw(&self.registration.owner, self.registration.generation);
    }
}

pub(super) struct QuestionState {
    request: Question,
    selected: usize,
    custom: String,
    answer: Option<oneshot::Sender<QuestionAnswer>>,
}

impl QuestionState {
    pub(super) fn scene(&self, width: u16, height: u16) -> SceneSnapshot {
        let width = width.max(1);
        let height = usize::from(height.max(1));
        let mut lines = wrapped(&self.request.prompt, width, None, false);
        // Even a tiny terminal keeps the selected answer and input instructions.
        lines.truncate(height.saturating_sub(3).max(1));
        let mut choices = Vec::new();
        let mut selected_start = 0;
        let mut selected_end = 0;
        for index in 0..=self.request.choices.len() {
            let text = if let Some(choice) = self.request.choices.get(index) {
                format!(
                    "{} {}. {} — {}",
                    if index == self.selected { "›" } else { " " },
                    index + 1,
                    choice.label,
                    choice.description
                )
            } else {
                format!(
                    "{} Custom: {}",
                    if index == self.selected { "›" } else { " " },
                    if self.custom.is_empty() {
                        "type an answer"
                    } else {
                        &self.custom
                    }
                )
            };
            if index == self.selected {
                selected_start = choices.len();
            }
            choices.extend(wrapped(
                &text,
                width,
                Some(InputHandlerId(
                    u32::try_from(index).expect("value is within the supported range"),
                )),
                index == self.selected,
            ));
            if index == self.selected {
                selected_end = choices.len();
            }
        }
        let available = height.saturating_sub(lines.len() + 1).max(1);
        let start = if selected_end <= available {
            0
        } else {
            selected_start.min(choices.len().saturating_sub(available))
        };
        lines.extend(choices.into_iter().skip(start).take(available));
        lines.extend(
            wrapped(
                "↑↓/Tab select · Enter send · Esc cancel",
                width,
                None,
                false,
            )
            .into_iter()
            .take(1),
        );
        let callbacks = (0..=self.request.choices.len())
            .map(|index| SceneCallback {
                handler: InputHandlerId(
                    u32::try_from(index).expect("value is within the supported range"),
                ),
                enabled: true,
                // The question moves its own `›` selection; choices are only clicked.
                focusable: false,
            })
            .collect();
        SceneSnapshot {
            header: Vec::new(),
            footer: Vec::new(),
            bounds: SceneBounds {
                min_width: 1,
                preferred_width: width,
                min_height: 1,
                max_height: u16::try_from(height.min(512))
                    .expect("value is within the supported range"),
            },
            callbacks,
            blocks: lines.into_iter().map(SceneBlock::Line).collect(),
        }
    }

    fn input(&mut self, input: &TuiInput, clicked: Option<usize>) -> bool {
        let count = self.request.choices.len() + 1;
        let answer = match input {
            TuiInput::Dismiss
            | TuiInput::Key {
                key: InputKey::Escape,
                ..
            } => Some(QuestionAnswer::Cancelled),
            TuiInput::Key {
                key: InputKey::Down | InputKey::Tab,
                ..
            }
            | TuiInput::Pointer {
                action: PointerAction::ScrollDown,
                ..
            } => {
                self.selected = (self.selected + 1) % count;
                None
            }
            TuiInput::Key {
                key: InputKey::Up | InputKey::BackTab,
                ..
            }
            | TuiInput::Pointer {
                action: PointerAction::ScrollUp,
                ..
            } => {
                self.selected = (self.selected + count - 1) % count;
                None
            }
            TuiInput::Key {
                key: InputKey::Enter,
                ..
            } => {
                if let Some(choice) = self.request.choices.get(self.selected) {
                    Some(QuestionAnswer::Selected {
                        index: u32::try_from(self.selected)
                            .expect("value is within the supported range"),
                        label: choice.label.clone(),
                    })
                } else if !self.custom.trim().is_empty() {
                    Some(QuestionAnswer::Custom(self.custom.clone()))
                } else {
                    None
                }
            }
            TuiInput::Key {
                key: InputKey::Backspace,
                ..
            } => {
                self.custom.pop();
                self.selected = count - 1;
                None
            }
            TuiInput::Key {
                key: InputKey::Character(ch),
                modifiers,
            } if !modifiers.control
                && !modifiers.alt
                && !modifiers.super_key
                && !ch.is_control() =>
            {
                if self.custom.len() + ch.len_utf8() <= 4096 {
                    self.custom.push(*ch);
                }
                self.selected = count - 1;
                None
            }
            TuiInput::Paste(text) => {
                for ch in text.chars().filter(|ch| !ch.is_control()) {
                    if self.custom.len() + ch.len_utf8() > 4096 {
                        break;
                    }
                    self.custom.push(ch);
                }
                self.selected = count - 1;
                None
            }
            TuiInput::Pointer {
                action: PointerAction::Down,
                button: 1,
                ..
            } => {
                if let Some(index) = clicked {
                    self.selected = index;
                }
                None
            }
            _ => None,
        };
        if let Some(answer) = answer {
            if let Some(sender) = self.answer.take() {
                let _ = sender.send(answer);
            }
            true
        } else {
            false
        }
    }
}

fn wrapped(
    text: &str,
    width: u16,
    callback: Option<InputHandlerId>,
    selected: bool,
) -> Vec<SceneLine> {
    // Controls other than newlines would take a column without being drawn.
    let text = text
        .chars()
        .filter(|character| *character == '\n' || !character.is_control())
        .collect::<String>();
    let span = SceneSpan {
        tone: if selected { Tone::Accent } else { Tone::Normal },
        emphasis: if selected {
            Emphasis::Bold
        } else {
            Emphasis::Plain
        },
        ..SceneSpan::plain(text)
    };
    let mut rows = vec![String::new()];
    let count = super::controls::layout_paragraph(
        std::slice::from_ref(&span),
        width,
        |row, grapheme, _| {
            if rows.len() <= row {
                rows.resize(row + 1, String::new());
            }
            if grapheme != "\n" {
                rows[row].push_str(grapheme);
            }
        },
    );
    rows.resize(count.max(1), String::new());
    rows.into_iter()
        .map(|text| SceneLine {
            spans: vec![SceneSpan {
                text,
                ..span.clone()
            }],
            callback,
        })
        .collect()
}

impl TuiBrokerService {
    pub fn begin_question(
        &self,
        owner: TuiOwner,
        request: Question,
    ) -> Result<QuestionHandle, String> {
        if request.prompt.trim().is_empty()
            || !(2..=4).contains(&request.choices.len())
            || request
                .choices
                .iter()
                .any(|choice| choice.label.trim().is_empty())
        {
            return Err("a question needs a prompt and two to four labeled choices".into());
        }
        if request.prompt.len()
            + request
                .choices
                .iter()
                .map(|choice| choice.label.len() + choice.description.len())
                .sum::<usize>()
            > 8192
        {
            return Err("question text exceeds 8192 bytes".into());
        }
        let (sender, answer) = oneshot::channel();
        let question = QuestionState {
            request,
            selected: 0,
            custom: String::new(),
            answer: Some(sender),
        };
        let publication = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let contribution = SurfaceContribution {
            stable_id: "question".into(),
            author_order: i32::MAX,
            kind: SurfaceKind::Overlay { modal: true },
            scenes: Some(ResponsiveScenes {
                wide: question.scene(76, 30),
                narrow: None,
                tiny: None,
            }),
        };
        let registration = self
            .commit(owner, vec![contribution], publication.clone())
            .map_err(|error| error.to_string())?
            .remove(0);
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| "TUI Broker unavailable")?;
        state.questions.insert(registration.generation, question);
        publication.store(true, Ordering::Release);
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(QuestionHandle {
            registration,
            answer,
        })
    }

    pub(super) fn route_question(&self, input: &TuiInput) -> Result<bool, String> {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| "TUI Broker unavailable")?;
        state.reconcile_input();
        let Some(generation) = state
            .input
            .modal
            .filter(|generation| state.questions.contains_key(generation))
        else {
            return Ok(false);
        };
        let clicked = if let TuiInput::Pointer { x, y, .. } = input {
            state
                .input
                .prepared
                .iter()
                .find(|surface| surface.generation == generation)
                .and_then(|surface| {
                    let content = surface.content_area();
                    if *x < content.x
                        || *x >= content.x.saturating_add(content.width)
                        || *y < content.y
                        || *y >= content.y.saturating_add(content.height)
                    {
                        return None;
                    }
                    surface
                        .scene
                        .blocks
                        .get(usize::from(*y - content.y))
                        .and_then(|block| {
                            if let SceneBlock::Line(line) = block {
                                line.callback.map(|id| id.0 as usize)
                            } else {
                                None
                            }
                        })
                })
        } else {
            None
        };
        if state
            .questions
            .get_mut(&generation)
            .expect("question exists")
            .input(input, clicked)
            && let Some(stored) = state.contributions.get(&generation)
        {
            let key = (stored.owner.clone(), stored.contribution.stable_id.clone());
            state.input.dismissed.insert(key);
        }
        let revision = bump_revision(&mut state);
        drop(state);
        self.inner.changes.send_replace(revision);
        Ok(true)
    }
}
