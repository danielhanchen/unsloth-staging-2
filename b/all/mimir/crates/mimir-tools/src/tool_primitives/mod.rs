// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Tool primitives — low-level building blocks for agent tools.
//!
//! These are the foundational async functions that the built-in tools
//! are built on. Use them directly to build custom tools with fine-grained control.
//!
//! ```rust,ignore
//! use mimir_tools::tool_primitives::{fs, diff, http, search, git};
//!
//! // Resolve a tool path against the working directory
//! let path = fs::resolve_path(requested, &working_dir);
//!
//! // Produce line diff hunks with surrounding context
//! let hunks = diff::hunked_line_diff(&old_text, &new_text, 3);
//!
//! // Search files
//! let request = search::GrepRequest { pattern: "TODO".into(), case_sensitive: None, glob: None, include_ignored: false, keep: 100 };
//! let found = search::grep(request, path, workspace, &cancel).await?;
//!
//! // Fetch a URL
//! let response = http::request(reqwest::Method::GET, "https://example.com",
//!     Default::default(), None, http::NetworkPolicy::PublicOnly, &ctx).await?;
//!
//! // Check git status
//! let status = git::status(path).await?;
//! ```

pub mod diff;
pub mod fs;
pub mod git;
pub mod http;

pub mod process_control;
pub mod search;

pub mod shell;
