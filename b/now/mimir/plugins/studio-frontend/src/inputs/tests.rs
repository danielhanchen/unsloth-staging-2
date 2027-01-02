// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::*;
use crate::protocol::{self, Command, Request};

fn picture(format: image::ImageFormat, width: u32) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(width, 1)
        .write_to(&mut bytes, format)
        .unwrap();
    bytes.into_inner()
}

fn attachment(mime_type: &str, bytes: &[u8]) -> Image {
    Image {
        mime_type: mime_type.into(),
        data: STANDARD.encode(bytes),
        name: None,
    }
}

fn mention(name: &str, path: Option<&str>, start: u64, end: u64) -> SkillMention {
    SkillMention {
        name: name.into(),
        path: path.map(str::to_string),
        start,
        end,
    }
}

#[test]
fn subagent_mentions_reject_authority_claims_bad_ranges_and_overlap() {
    let wire = json!({"id":1,"method":"prompt","params":{
        "conversation_id":"conversation","submission_key":"key","text":"é @explore",
        "subagent_mentions":[{"name":"explore","start":3,"end":11}]
    }});
    for field in ["description", "plan_eligible", "tools", "profile"] {
        let mut invalid = wire.clone();
        invalid["params"]["subagent_mentions"][0][field] = json!("untrusted");
        let request: Request = serde_json::from_value(invalid).unwrap();
        assert_eq!(request.command().unwrap_err().1.code, "invalid");
    }
    for (start, end) in [(1, 11), (2, 10), (3, 10), (3, 12), (11, 3)] {
        let mut invalid = wire.clone();
        invalid["params"]["subagent_mentions"][0]["start"] = json!(start);
        invalid["params"]["subagent_mentions"][0]["end"] = json!(end);
        let request: Request = serde_json::from_value(invalid).unwrap();
        assert_eq!(request.command().unwrap_err().1.code, "invalid_subagent");
    }
    let mut overlap = wire;
    overlap["params"]["skill_mentions"] = json!([{"name":"explore","start":3,"end":11}]);
    let request: Request = serde_json::from_value(overlap).unwrap();
    assert_eq!(request.command().unwrap_err().1.code, "invalid_subagent");
    let mentions = (0..65)
        .map(|_| SubagentMention {
            name: "explore".into(),
            start: 3,
            end: 11,
        })
        .collect();
    assert_eq!(
        native_input("é @explore".into(), vec![], mentions, vec![], Vec::new())
            .unwrap_err()
            .code,
        "mention_limit"
    );
}

#[test]
fn four_images_at_the_total_byte_limit_fit_the_frame() {
    let mut png = picture(image::ImageFormat::Png, 1);
    png.resize(5 * 1024 * 1024, 0);
    let images: Vec<_> = (0..4)
        .map(|_| json!({"mime_type":"image/png","data":STANDARD.encode(&png)}))
        .collect();
    let wire = json!({"id":1,"method":"prompt","params":{
        "conversation_id":"conversation","submission_key":"key","text":"Inspect","images":images
    }});
    let frame = protocol::encode(&wire).unwrap();
    assert!(frame.len() > 20 * 1024 * 1024);
    let request: Request = serde_json::from_slice(&frame[4..]).unwrap();
    let (_, Command::Prompt { input, .. }) = request.command().unwrap() else {
        panic!("expected prompt")
    };
    assert_eq!(input.images.len(), 4);
    assert_eq!(
        input
            .images
            .iter()
            .map(|image| image.data.len())
            .sum::<usize>(),
        20 * 1024 * 1024
    );
}

#[test]
fn discovery_preserves_qualified_collisions_and_disk_identity() {
    let value = skills(vec![
        api::SkillDescription {
            name: "org.first:review".into(),
            description: "first".into(),
            path: None,
            bundled: false,
        },
        api::SkillDescription {
            name: "org.second:review".into(),
            description: "second".into(),
            path: None,
            bundled: false,
        },
        api::SkillDescription {
            name: "review".into(),
            description: "project".into(),
            path: Some("/project/.agents/skills/review/SKILL.md".into()),
            bundled: false,
        },
    ]);
    assert_eq!(value["skills"][0]["qualified_name"], "org.first:review");
    assert_eq!(value["skills"][1]["qualified_name"], "org.second:review");
    for skill in value["skills"].as_array().unwrap() {
        assert_eq!(skill["name"], skill["qualified_name"]);
        assert!(skill.get("body").is_none());
    }
    assert_eq!(
        value["skills"][2]["path"],
        "/project/.agents/skills/review/SKILL.md"
    );
}

#[test]
fn ranges_are_utf8_bytes_and_keep_each_selected_occurrence() {
    let text = "🦀 é @org.first:review @org.second:review @review @review";
    let names = ["org.first:review", "org.second:review", "review", "review"];
    let mut from = 0;
    let mut mentions = Vec::new();
    for name in names {
        let token = format!("@{name}");
        let start = from + text[from..].find(&token).unwrap();
        let end = start + token.len();
        mentions.push(mention(
            name,
            (name == "review").then_some("/project/review/SKILL.md"),
            start as u64,
            end as u64,
        ));
        from = end;
    }
    let input = native_input(text.into(), mentions, vec![], vec![], Vec::new()).unwrap();
    assert_eq!(input.text, text);
    assert_eq!(input.skills.len(), 4);
    assert_eq!(input.skills[0].text_range.as_ref().unwrap().start, 8);
    assert_eq!(input.skills[0].visible_text, "@org.first:review");
    assert_eq!(input.skills[1].name, "org.second:review");
    assert_eq!(
        input.skills[2].path.as_deref(),
        Some("/project/review/SKILL.md")
    );
    assert_ne!(
        input.skills[2].text_range.as_ref().unwrap().start,
        input.skills[3].text_range.as_ref().unwrap().start
    );
    let literal = native_input(
        "@org.first:review".into(),
        vec![],
        vec![],
        vec![],
        Vec::new(),
    )
    .unwrap();
    assert!(
        literal.skills.is_empty(),
        "plain text is not a selected skill"
    );
}

#[test]
fn invalid_edited_overlapping_or_non_byte_ranges_are_rejected() {
    let text = "é @review";
    for mentions in [
        vec![mention("review", None, 2, 9)],  // JS character indices
        vec![mention("review", None, 1, 10)], // mid-codepoint
        vec![mention("review", None, 3, 9)],  // edited token
        vec![mention("review", None, 3, 11)], // out of bounds
        vec![mention("other", None, 3, 10)],
        vec![mention("review", Some(""), 3, 10)],
        vec![
            mention("review", None, 3, 10),
            mention("review", None, 3, 10),
        ],
        vec![mention("review", None, u64::MAX, u64::MAX)],
    ] {
        assert_eq!(
            native_input(text.into(), mentions, vec![], vec![], Vec::new())
                .unwrap_err()
                .code,
            "invalid_skill"
        );
    }
    let too_many = (0..65).map(|_| mention("review", None, 3, 10)).collect();
    assert_eq!(
        native_input(text.into(), too_many, vec![], vec![], Vec::new())
            .unwrap_err()
            .code,
        "mention_limit"
    );
}

#[test]
fn spoofed_corrupt_empty_unsupported_or_oversized_images_fail_explicitly() {
    let png = picture(image::ImageFormat::Png, 1);
    for image in [
        attachment("image/jpeg", &png),
        attachment("image/svg+xml", b"<svg/>"),
        attachment("image/png", b""),
        attachment("image/png", b"not an image"),
        attachment("image/png", &png[..png.len() / 2]),
        Image {
            mime_type: "image/png".into(),
            data: "not base64!".into(),
            name: None,
        },
        Image {
            mime_type: "image/png".into(),
            data: format!("data:image/png;base64,{}", STANDARD.encode(&png)),
            name: None,
        },
        attachment(
            "image/png",
            &picture(image::ImageFormat::Png, MAX_IMAGE_DIMENSION + 1),
        ),
    ] {
        assert_eq!(
            native_input("inspect".into(), vec![], vec![], vec![image], Vec::new())
                .unwrap_err()
                .code,
            "invalid_image"
        );
    }
    let images = (0..5).map(|_| attachment("image/png", &png)).collect();
    assert_eq!(
        native_input("inspect".into(), vec![], vec![], images, Vec::new())
            .unwrap_err()
            .code,
        "image_limit"
    );
    let mut padded = png.clone();
    padded.resize(MAX_TOTAL_IMAGE_BYTES / 3 + 1, 0);
    assert_eq!(
        native_input(
            "inspect".into(),
            vec![],
            vec![],
            vec![
                attachment("image/png", &padded),
                attachment("image/png", &padded),
                attachment("image/png", &padded)
            ],
            Vec::new()
        )
        .unwrap_err()
        .code,
        "image_limit"
    );
    padded.resize(MAX_IMAGE_BYTES, 0);
    assert!(
        native_input(
            "inspect".into(),
            vec![],
            vec![],
            vec![attachment("image/png", &padded)],
            Vec::new()
        )
        .is_ok()
    );
    padded.push(0);
    assert_eq!(
        native_input(
            "inspect".into(),
            vec![],
            vec![],
            vec![attachment("image/png", &padded)],
            Vec::new()
        )
        .unwrap_err()
        .code,
        "image_limit"
    );
}
