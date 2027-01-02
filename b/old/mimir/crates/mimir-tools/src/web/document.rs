// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use scraper::{ElementRef, Html, Node, Selector};

use crate::ToolContext;

#[derive(Clone, Debug)]
pub(crate) struct Document {
    pub final_url: String,
    pub title: Option<String>,
    pub text: String,
    pub warnings: Vec<String>,
}

pub(crate) enum Unextracted {
    /// Only a browser or a person gets past it: an access challenge or a
    /// script-rendered shell. A remote reader may still extract it.
    Unreadable(String),
    Failed(String),
}

const MAX_DOCUMENT_CHARS: usize = 500_000;

impl Document {
    pub(crate) fn bound(&mut self) {
        if self.text.chars().count() > MAX_DOCUMENT_CHARS {
            self.text = self.text.chars().take(MAX_DOCUMENT_CHARS).collect();
            self.warnings.push(format!(
                "Extracted document limited to {MAX_DOCUMENT_CHARS} characters"
            ));
        }
    }
}

fn selector(css: &str) -> Selector {
    Selector::parse(css).expect("static HTML selector")
}

fn validate_complexity(dom: &Html, ctx: &ToolContext) -> Result<(), String> {
    let mut stack = vec![(dom.tree.root(), 0_usize)];
    let mut visited = 0_usize;
    while let Some((node, depth)) = stack.pop() {
        visited += 1;
        if depth > 128 || visited > 100_000 {
            return Err("HTML complexity exceeds the document extraction limit".into());
        }
        if visited.is_multiple_of(256) {
            super::check(ctx, "Document extraction")?;
        }
        stack.extend(node.children().map(|child| (child, depth + 1)));
    }
    super::check(ctx, "Document extraction")
}

pub(crate) fn html_document(
    html: &str,
    url: &str,
    ctx: &ToolContext,
) -> Result<Document, Unextracted> {
    super::check(ctx, "Document extraction").map_err(Unextracted::Failed)?;
    let mut dom = Html::parse_document(html);
    validate_complexity(&dom, ctx).map_err(Unextracted::Failed)?;
    let title = dom
        .select(&selector("title"))
        .next()
        .map(|element| element.text().collect::<String>().trim().to_string())
        .filter(|title| !title.is_empty());
    let had_scripts = dom.select(&selector("script")).next().is_some();
    let chrome = selector(
        "script, style, noscript, template, nav, [role=navigation], [role=banner], [role=contentinfo], body > header, body > footer, [hidden], [aria-hidden=true]",
    );
    let removed: Vec<_> = dom.select(&chrome).map(|element| element.id()).collect();
    for id in removed {
        if let Some(mut node) = dom.tree.get_mut(id) {
            node.detach();
        }
    }
    let base =
        reqwest::Url::parse(url).map_err(|_| Unextracted::Failed("Invalid source URL".into()))?;
    let links: Vec<_> = dom
        .select(&selector("a[href]"))
        .map(|element| element.id())
        .collect();
    for id in links {
        if let Some(mut node) = dom.tree.get_mut(id)
            && let Node::Element(element) = node.value()
        {
            for (name, value) in &mut element.attrs {
                if name.local.as_ref() == "href" {
                    *value = base
                        .join(value.as_ref())
                        .ok()
                        .filter(|url| matches!(url.scheme(), "http" | "https"))
                        .map(|url| url.to_string())
                        .unwrap_or_default()
                        .into();
                }
            }
        }
    }
    let semantic = selector("main, [role=main], article");
    let roots: Vec<_> = dom
        .select(&semantic)
        .filter(|element| {
            !element
                .ancestors()
                .filter_map(ElementRef::wrap)
                .any(|ancestor| semantic.matches(&ancestor))
        })
        .filter(|element| element.text().map(str::len).sum::<usize>() >= 80)
        .collect();
    // Keep all articles, not just the largest: a continuation cannot recover silently removed sections.
    let selected = if roots.len() == 1 {
        roots[0].html()
    } else {
        dom.select(&selector("body"))
            .next()
            .map_or_else(|| dom.html(), |body| body.html())
    };
    super::check(ctx, "Document extraction").map_err(Unextracted::Failed)?;
    // No terminal-width reflow of preformatted source: it can corrupt URLs and string literals in examples.
    let text = htmd::convert(&selected)
        .map_err(|_| Unextracted::Failed("Could not extract HTML document".into()))?;
    super::check(ctx, "Document extraction").map_err(Unextracted::Failed)?;
    let text = text.trim().to_string();
    let lower = text.to_ascii_lowercase();
    let heading = title.as_deref().unwrap_or("").to_ascii_lowercase();
    if (text.len() < 8000
        && [
            "verify you are human",
            "checking your browser",
            "enable javascript and cookies to continue",
        ]
        .iter()
        .any(|needle| lower.contains(needle)))
        || matches!(
            heading.as_str(),
            "just a moment..." | "access denied" | "robot challenge"
        )
    {
        return Err(Unextracted::Unreadable(
            "the page is behind an access challenge".into(),
        ));
    }
    if text.is_empty() || (had_scripts && text.chars().count() < 100) {
        return Err(Unextracted::Unreadable(
            "the page has no readable content without JavaScript".into(),
        ));
    }
    Ok(Document {
        final_url: url.into(),
        title,
        text,
        warnings: Vec::new(),
    })
}
