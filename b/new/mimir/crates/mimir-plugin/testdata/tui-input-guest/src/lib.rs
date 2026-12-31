// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({ path: "../../../mimir-plugin-sdk/wit", inline: r#"package mimir:fixture;
    world fixture { include mimir:plugin/component@6.0.0; export mimir:tui/tui-input-handler@9.0.0; }"#, world: "fixture", generate_all });

use exports::mimir::tui::tui_input_handler;
use mimir::tui::tui_broker as tui;
use std::cell::RefCell;

struct GuestUi;
struct State {
    first: tui::InputHandler,
    second: tui::InputHandler,
    surface: tui::SurfaceHandle,
    calls: usize,
    fired: &'static str,
}
thread_local! { static STATE: RefCell<Option<State>> = const { RefCell::new(None) }; }

fn span(text: impl Into<String>) -> tui::Span {
    tui::Span {
        text: text.into(),
        tone: tui::Tone::Normal,
        emphasis: tui::Emphasis::Plain,
        decoration: tui::Decoration::empty(),
        link: None,
    }
}

fn line(text: String, handler: &tui::InputHandler) -> tui::Block<'_> {
    tui::Block::Line(tui::Line {
        spans: vec![span(text)],
        callback: Some(handler),
    })
}

fn row(handler: &tui::InputHandler) -> tui::Block<'_> {
    let column = |width, align| tui::Column { width, align };
    tui::Block::Table(tui::Table {
        columns: vec![
            column(tui::ColumnWidth::Fill, tui::Align::Start),
            column(tui::ColumnWidth::Fit, tui::Align::End),
        ],
        rows: vec![tui::TableRow {
            cells: vec![
                vec![tui::Span {
                    link: Some("https://example.com/second".into()),
                    decoration: tui::Decoration::UNDERLINE,
                    ..span("second")
                }],
                vec![span("2")],
            ],
            callback: Some(handler),
        }],
    })
}

fn scene<'a>(
    first: &'a tui::InputHandler,
    second: &'a tui::InputHandler,
    calls: usize,
    fired: &str,
) -> tui::Contribution<'a> {
    tui::Contribution {
        stable_id: "fixture".into(),
        author_order: 0,
        surface: tui::Surface::Overlay(tui::Overlay { modal: true }),
        scenes: vec![tui::SizedScene {
            layout: tui::LayoutClass::Wide,
            scene: tui::Scene {
                header: Vec::new(),
                footer: Vec::new(),
                bounds: tui::Bounds {
                    min_width: 1,
                    preferred_width: 40,
                    min_height: 2,
                    max_height: 3,
                },
                callbacks: [first, second]
                    .into_iter()
                    .map(|handler| tui::Callback {
                        handler,
                        enabled: true,
                        focusable: true,
                    })
                    .collect(),
                blocks: vec![
                    line(format!("calls:{calls} fired:{fired}"), first),
                    row(second),
                    tui::Block::Markdown("**Guest Markdown** and `code`".into()),
                ],
            },
        }],
    }
}

impl exports::mimir::plugin_core::lifecycle::Guest for GuestUi {
    async fn activate(_context: &mimir::plugin_core::plugin_runtime::CallContext) {
        let first = tui::InputHandler::new();
        let second = tui::InputHandler::new();
        assert_ne!(first.id(), second.id(), "handler identities are unique");
        let Ok(mut surfaces) = tui::commit(&[scene(&first, &second, 0, "none")]) else {
            return;
        };
        let surface = surfaces.remove(0);
        STATE.with(|state| {
            *state.borrow_mut() = Some(State {
                first,
                second,
                surface,
                calls: 0,
                fired: "none",
            });
        });
    }
}

impl tui_input_handler::Guest for GuestUi {
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "the generated WIT guest ABI fixes this callback as async while this deterministic fixture completes synchronously"
    )]
    async fn input(
        handler: &tui::InputHandler,
        _context: &mimir::plugin_core::plugin_runtime::CallContext,
        surface: &tui::SurfaceHandle,
        event: tui::InputEvent,
    ) -> Result<tui::Disposition, String> {
        STATE.with(|state| {
            let mut state = state.borrow_mut();
            let state = state.as_mut().unwrap();
            state.calls += 1;
            // The borrow is a fresh handle; only its identity names the handler.
            let id = handler.id();
            state.fired = if id == state.first.id() {
                "first"
            } else if id == state.second.id() {
                "second"
            } else {
                "unknown"
            };
            match event {
                tui::InputEvent::Key(tui::Keyboard {
                    key: tui::Key::Character('t'),
                    ..
                }) => panic!("TUI callback trap"),
                tui::InputEvent::Key(tui::Keyboard {
                    key: tui::Key::Character('s'),
                    ..
                }) => loop {
                    core::hint::spin_loop();
                },
                tui::InputEvent::Key(tui::Keyboard {
                    key: tui::Key::Character('f'),
                    ..
                }) => return Err("TUI callback error".into()),
                tui::InputEvent::Key(tui::Keyboard {
                    key: tui::Key::Character('p'),
                    ..
                }) => return Ok(tui::Disposition::Pass),
                tui::InputEvent::Key(tui::Keyboard {
                    key: tui::Key::Character('d'),
                    ..
                }) => {
                    tui::dismiss(surface)?;
                    return Ok(tui::Disposition::Consumed);
                }
                tui::InputEvent::Dismiss => return Ok(tui::Disposition::Consumed),
                _ => {}
            }
            tui::refresh(&[tui::SceneRefresh {
                surface,
                contribution: scene(&state.first, &state.second, state.calls, state.fired),
            }])?;
            let focused = if state.fired == "second" {
                &state.second
            } else {
                &state.first
            };
            tui::focus(&state.surface, &tui::FocusTarget::Handler(focused))?;
            Ok(tui::Disposition::Consumed)
        })
    }
}

export!(GuestUi);
