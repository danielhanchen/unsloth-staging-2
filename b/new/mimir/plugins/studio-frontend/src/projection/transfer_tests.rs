// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;

#[test]
fn more_than_128_live_blocks_are_not_omitted() {
    let mut projection = Projection::default();
    for index in 0..300 {
        let public = projection
            .event(&tests::live(
                observed::Event::TextDelta(observed::IndexedValue {
                    index,
                    value: format!("block-{index}"),
                }),
                index as u64 + 1,
            ))
            .unwrap();
        assert_eq!(public["type"], "text_delta");
        assert_eq!(public["delta"], format!("block-{index}"));
        assert_eq!(public["offset"], 0);
    }
}

#[test]
fn a_large_public_tool_event_can_be_transferred_without_frame_failure() {
    let public = "large public output 🦀\n".repeat(crate::protocol::MAX_FRAME / 20);
    let event = Projection::default()
        .event(&tests::live(
            observed::Event::ToolFinished(observed::ToolFinished {
                name: "shell".into(),
                id: "call-exact".into(),
                invocation_id: "invocation-exact".into(),
                input_json: "PRIVATE_INPUT".into(),
                output: "PRIVATE_FALLBACK".into(),
                model_output: "PRIVATE_MODEL".into(),
                outcome: agent::ToolOutcome::Completed,
                details_json: "PRIVATE_DETAILS".into(),
                output_profile: presentation::ToolOutputProfile::Generic,
                presentation: tests::style(),
                display_content: vec![presentation::DisplayContent::Text(public.clone())],
                duration_ms: 1,
            }),
            123,
        ))
        .unwrap();
    let expected_bytes = serde_json::to_string(&event).unwrap().len();
    let mut encoded = String::new();
    let mut parts = 0;
    for (part, frame) in
        crate::transfer::EventFrames::new("view-exact".into(), 123, event).enumerate()
    {
        assert!(frame.len() - 4 <= 65536);
        let decoded: Value = serde_json::from_slice(&frame[4..]).unwrap();
        assert_eq!(decoded["subscription"], "view-exact");
        assert_eq!(decoded["position"], 123);
        assert_eq!(decoded["event"]["type"], "fragment");
        assert_eq!(decoded["event"]["part"], part);
        assert!(
            crate::protocol::encode(
                &json!({"id":crate::protocol::MAX_REQUEST_ID,"result":decoded})
            )
            .unwrap()
            .len()
                - 4
                <= 65536
        );
        encoded.push_str(decoded["event"]["data"].as_str().unwrap());
        parts += 1;
        assert_eq!(decoded["event"]["last"], encoded.len() == expected_bytes);
    }
    assert!(parts > 500);
    assert!(!encoded.contains("PRIVATE_"));
    let decoded: Value = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded["rows"][0]["tool"]["output"], public);
}

#[test]
fn compact_start_and_reset_install_complete_activity_then_seed_later_offsets() {
    let text = "snapshot 🦀é\0".repeat(6000);
    let observation = |text: &str, child: bool| {
        let api::ViewItem::Observation(mut value) = tests::live(
            observed::Event::TextDelta(observed::IndexedValue {
                index: 3,
                value: text.into(),
            }),
            1,
        )
        .item
        else {
            unreachable!()
        };
        if child {
            value.child_attempt = Some(2);
            value.observation.source.agent_id = "child-exact".into();
            value.observation.source.parent_agent_id = Some("root".into());
        }
        value
    };
    let capture = api::ViewStart {
        state: tests::native_state(),
        children: vec![],
        root: api::ViewCheckpoint {
            cut: api::JournalCut {
                journal: api::JournalRef::Root,
                leaf: Some("saved-cut".into()),
            },
            live_invocations: vec![],
        },
        activity: vec![
            api::ViewActivity {
                position: 4,
                item: api::ViewActivityItem::Observation(observation(&text, false)),
            },
            api::ViewActivity {
                position: 7,
                item: api::ViewActivityItem::Display("public command display".into()),
            },
            api::ViewActivity {
                position: 9,
                item: api::ViewActivityItem::Observation(observation("child snapshot 🦀", true)),
            },
        ],
    };
    let mut projection = Projection::default();
    for reset in [false, true] {
        let native = api::ViewEvent {
            position: 5000,
            item: if reset {
                api::ViewItem::Reset(capture.clone())
            } else {
                api::ViewItem::Start(capture.clone())
            },
        };
        let event = projection.event(&native).unwrap();
        assert_eq!(event["activity"].as_array().unwrap().len(), 3);
        assert_eq!(event["activity"][0]["offset"], 0);
        assert_eq!(event["activity"][0]["delta"], text);
        assert_eq!(event["activity"][1]["rows"][0]["id"], "display:7");
        assert_eq!(event["activity"][2]["offset"], 0);
        assert_eq!(
            event["activity"][2]["child"],
            json!({"handle":"child-exact","attempt":2})
        );
        assert!(!event.to_string().contains("PRIVATE_"));
        let expected = event.clone();
        let mut assembled = String::new();
        let frames =
            crate::transfer::EventFrames::new("view".into(), 5000, event).collect::<Vec<_>>();
        assert!(frames.len() > 1);
        for (part, frame) in frames.iter().enumerate() {
            let envelope: Value = serde_json::from_slice(&frame[4..]).unwrap();
            assert!(frame.len() - 4 <= 65536);
            assert_eq!(envelope["position"], 5000);
            assert_eq!(envelope["event"]["part"], part);
            assert_eq!(envelope["event"]["last"], part == frames.len() - 1);
            if part == 0 {
                assert!(
                    crate::protocol::encode(
                        &json!({"id":crate::protocol::MAX_REQUEST_ID,"result":envelope})
                    )
                    .unwrap()
                    .len()
                        - 4
                        <= 65536
                );
            }
            assembled.push_str(envelope["event"]["data"].as_str().unwrap());
        }
        assert_eq!(serde_json::from_str::<Value>(&assembled).unwrap(), expected);
        for (child, offset, index) in [(false, text.len(), 0), (true, "child snapshot 🦀".len(), 2)]
        {
            let later = projection
                .event(&api::ViewEvent {
                    position: 5001,
                    item: api::ViewItem::Observation(observation(" next", child)),
                })
                .unwrap();
            assert_eq!(later["offset"], offset);
            assert_eq!(later["delta"], " next");
            assert_eq!(later["row"], expected["activity"][index]["row"]);
        }
    }
}

#[test]
fn four_thousand_live_deltas_transfer_only_new_content() {
    let mut projection = Projection::default();
    let mut content = String::new();
    let mut wire_bytes = 0;
    for position in 1..=4000 {
        let event = projection
            .event(&tests::live(
                observed::Event::TextDelta(observed::IndexedValue {
                    index: 0,
                    value: "🦀x".into(),
                }),
                position,
            ))
            .unwrap();
        assert_eq!(event["offset"], content.len());
        assert_eq!(event["delta"], "🦀x");
        content.push_str(event["delta"].as_str().unwrap());
        let frames =
            crate::transfer::EventFrames::new("view".into(), position, event).collect::<Vec<_>>();
        assert_eq!(frames.len(), 1);
        wire_bytes += frames[0].len();
    }
    assert_eq!(content, "🦀x".repeat(4000));
    assert!(
        wire_bytes < 4000 * 400,
        "live transfer cannot grow with accumulated prefixes"
    );
    assert!(
        projection
            .event(&tests::live(
                observed::Event::TextDelta(observed::IndexedValue {
                    index: 0,
                    value: String::new()
                }),
                4001
            ))
            .is_none()
    );
}
