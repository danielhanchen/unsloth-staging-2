// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::super::*;

fn chatgpt_setup(app: &mut App, oauth_request_id: u64) {
    let provider = crate::llm::connection::registry_for_session(&app.session.config)
        .provider("chatgpt")
        .cloned()
        .expect("ChatGPT should be listed");
    let mut login = crate::state::LoginOverlay::for_provider(provider);
    login.begin_oauth_device_login(oauth_request_id);
    let mut model = crate::state::ModelOverlay::new(crate::state::ModelInventory::default(), 1);
    model.begin_setup(login);
    app.state.view.overlay = Overlay::Model(Box::new(model));
}

#[tokio::test]
async fn stale_chatgpt_oauth_completion_is_ignored() {
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let stale_request_id = app.next_background_request_id();
    let fresh_request_id = app.next_background_request_id();
    assert_ne!(stale_request_id, fresh_request_id);
    chatgpt_setup(&mut app, fresh_request_id);

    app.handle_chatgpt_oauth_finished(
        stale_request_id,
        Ok(mimir_provider::registry::ProviderCredential::oauth(
            "access",
            "refresh",
            1_900_000_000_000,
            Some("acct-1".to_string()),
        )),
    );

    let Overlay::Model(model) = &app.state.view.overlay else {
        panic!("model overlay should remain open");
    };
    let crate::state::ModelPhase::Setup(login) = &model.phase else {
        panic!("setup should remain open");
    };
    assert_eq!(login.stage, crate::state::LoginStage::OAuthDeviceCode);
    assert!(!app.provider_credentials.contains_key("chatgpt"));
}
