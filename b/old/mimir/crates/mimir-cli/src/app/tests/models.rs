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

#[tokio::test]
async fn under_studio_the_picker_lists_what_studio_offers() {
    use crate::runtime::studio_local;

    let provider = |id: &str| mimir_provider::registry::ProviderSpec {
        id: id.into(),
        name: id.into(),
        ..mimir_provider::registry::ProviderRegistry::builtin()
            .provider("ollama")
            .cloned()
            .expect("Ollama is built in")
    };
    let mut app = App::new_with_events(EventHandler::new_for_test());
    let studio = studio_local::StudioLocal::new(
        "http://127.0.0.1:1",
        "key".into(),
        uuid::Uuid::nil().to_string(),
    )
    .unwrap();
    app.config_store.studio_local = Some(studio);
    app.session.config.custom_providers =
        HashMap::from([("connection".into(), provider("connection"))]);
    app.state.view.overlay = Overlay::Model(Box::new(crate::state::ModelOverlay::new(
        crate::state::ModelInventory::default(),
        1,
    )));
    let listed = |app: &App| {
        let Overlay::Model(model) = &app.state.view.overlay else {
            panic!("model overlay should remain open");
        };
        let rows = model.provider_rows();
        rows.iter()
            .filter(|row| row.key != crate::state::ProviderKey::Custom)
            .map(|row| row.id.to_string())
            .collect::<Vec<_>>()
    };

    app.handle_studio_models_refreshed(Ok(provider(studio_local::PROVIDER)));
    assert_eq!(listed(&app), ["connection", studio_local::PROVIDER]);

    // Reading the settings files again keeps Studio's models, which are never saved there.
    app.session
        .config
        .apply_settings(crate::config::MimirSettings {
            custom_providers: HashMap::from([("connection".into(), provider("connection"))]),
            ..Default::default()
        });
    let offered = &app.session.config.custom_providers;
    assert!(offered.contains_key(studio_local::PROVIDER));

    app.handle_studio_models_refreshed(Err("Studio stopped".into()));
    assert_eq!(listed(&app), ["connection"]);
}
