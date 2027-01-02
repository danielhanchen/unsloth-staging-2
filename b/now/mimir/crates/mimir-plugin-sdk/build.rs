// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{env, fmt::Write as _, fs, path::PathBuf};

use wit_bindgen_core::{
    Files, WorldGenerator, name_package_module,
    wit_parser::{InterfaceId, Resolve, Type, TypeDefKind, TypeOwner, WorldItem},
};

#[expect(
    clippy::too_many_lines,
    reason = "one generation pass shares the resolved contract across selective callback exports"
)]
fn main() {
    println!("cargo:rerun-if-changed=wit");
    let mut resolve = Resolve::default();
    let (package, _) = resolve.push_dir("wit").expect("SDK contract parses");
    let world = resolve
        .select_world(&[package], Some("component-full"))
        .expect("SDK world exists");
    let exports = resolve.worlds[world].exports.clone();
    resolve.worlds[world].exports.clear();
    resolve.packages[package]
        .worlds
        .shift_remove("component-full");
    resolve.worlds[world].name = "sdk-bindings".into();
    resolve.packages[package]
        .worlds
        .insert("sdk-bindings".into(), world);
    let output = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    let mut files = Files::default();
    let mut options = wit_bindgen_rust::Opts {
        pub_export_macro: true,
        generate_all: true,
        generate_unused_types: true,
        additional_type_attributes: data_attributes(
            &resolve,
            resolve.worlds[world].imports.values().filter_map(|item| {
                if let WorldItem::Interface { id, .. } = item {
                    Some(*id)
                } else {
                    None
                }
            }),
        ),
        ..Default::default()
    };
    options
        .clone()
        .build()
        .generate(&mut resolve, world, &mut files)
        .expect("SDK bindings generate");
    for (name, contents) in files.iter() {
        let bindings = std::str::from_utf8(contents).expect("SDK bindings are text");
        fs::write(output.join(name), split_lifts(&read_only_views(bindings)))
            .expect("write SDK bindings");
    }

    let mut import_aliases = String::new();
    for (key, item) in &resolve.worlds[world].imports {
        if let WorldItem::Interface { id, .. } = item {
            let path = interface_path(&resolve, *id);
            let interface = &resolve.interfaces[*id];
            let name = interface.name.as_deref().expect("named SDK interface");
            let alias = if name == "types" {
                &resolve.packages[interface.package.expect("packaged SDK interface")]
                    .name
                    .name
            } else {
                name
            };
            let alias = wit_bindgen_rust::to_rust_ident(alias);
            writeln!(
                import_aliases,
                "pub use crate::bindings::{path} as {alias};"
            )
            .expect("format import alias");
            options.with.push((
                resolve.name_world_key(key),
                wit_bindgen_rust::WithOption::Path(format!("crate::bindings::{path}")),
            ));
        }
    }
    fs::write(output.join("import-aliases.rs"), import_aliases).expect("write import aliases");
    let mut modules = String::new();
    let mut aliases = String::new();
    let mut rules = String::from(
        "#[macro_export]\nmacro_rules! export_raw {\n($plugin:ident $(, $domain:ident)* $(,)?) => {\n$crate::__exports::lifecycle::export!($plugin with_types_in $crate::__exports::lifecycle);\n$($crate::export_raw!(@domain $plugin, $domain);)*\n};\n",
    );
    for (key, item) in exports {
        let name = match &item {
            WorldItem::Interface { id, .. } => resolve.interfaces[*id]
                .name
                .clone()
                .expect("named callback"),
            WorldItem::Function(function) => function.name.clone(),
            WorldItem::Type { .. } => continue,
        };
        let domain = name.replace('-', "_");
        let callback_path = match &item {
            WorldItem::Interface { id, .. } => interface_path(&resolve, *id),
            _ => panic!("SDK callbacks must be named interfaces"),
        };
        resolve.packages[package]
            .worlds
            .shift_remove(&resolve.worlds[world].name);
        resolve.worlds[world].name = format!("sdk-{name}");
        resolve.packages[package]
            .worlds
            .insert(format!("sdk-{name}"), world);
        resolve.worlds[world].exports.clear();
        options.additional_type_attributes = data_attributes(
            &resolve,
            match &item {
                WorldItem::Interface { id, .. } => Some(*id),
                _ => None,
            },
        );
        resolve.worlds[world].exports.insert(key, item);
        let mut files = Files::default();
        options
            .clone()
            .build()
            .generate(&mut resolve, world, &mut files)
            .expect("SDK callback generates");
        for (file, contents) in files.iter() {
            fs::write(output.join(file), contents).expect("write SDK callback");
            writeln!(
                modules,
                "pub mod {domain} {{ include!(concat!(env!(\"OUT_DIR\"), \"/{file}\")); }}"
            )
            .expect("format callback module");
        }
        writeln!(
            aliases,
            "pub use crate::__exports::{domain}::exports::{callback_path};"
        )
        .expect("format callback alias");
        if domain != "lifecycle" {
            writeln!(rules, "(@domain $plugin:ident, {domain}) => {{ $crate::__exports::{domain}::export!($plugin with_types_in $crate::__exports::{domain}); }};").expect("format export rule");
        }
    }
    rules.push_str("}\n");
    fs::write(output.join("export-aliases.rs"), aliases).expect("write callback aliases");
    fs::write(output.join("exports.rs"), modules).expect("write export modules");
    fs::write(output.join("export-macro.rs"), rules).expect("write export macro");
}

/// The generator reads everything a call returns in one function. A plugin's first start then waits
/// for the compiler, whose time grows much faster than a function, and Windows on ARM allows 1 MB
/// per function. So every part is read in a function of its own.
fn split_lifts(bindings: &str) -> String {
    let mut split = String::with_capacity(bindings.len() + bindings.len() / 16);
    let mut open = Vec::new();
    let mut start = 0;
    for (at, _) in bindings.match_indices(['{', '}']) {
        let end = at + 1;
        if bindings.as_bytes()[at] == b'}' {
            split.push_str(&bindings[start..end]);
            if open.pop() == Some(true) {
                split.push(')');
            }
        } else {
            let part = bindings[start..at]
                .rsplit_once("let e")
                .and_then(|(_, name)| name.strip_suffix(" = "))
                .is_some_and(|name| !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit()));
            split.push_str(&bindings[start..at]);
            if part {
                split.push_str("crate::in_own_function(|| ");
            }
            split.push('{');
            open.push(part);
        }
        start = end;
    }
    split.push_str(&bindings[start..]);
    split
}

/// Plugins only read view events. The code to write one would be the largest function of a frontend.
fn read_only_views(bindings: &str) -> String {
    let table = bindings
        .find("StreamVtable::<super::super::mimir::sessions::session_control::ViewEvent>")
        .expect("the SDK reads view events");
    let (before, after) = bindings.split_at(table);
    let mut after = after.to_owned();
    for (written, unused) in [
        (
            "dealloc_lists: Some(dealloc_lists)",
            "dealloc_lists: Some(|_| unreachable!())",
        ),
        ("lower: Some(lower)", "lower: Some(|_, _| unreachable!())"),
    ] {
        let at = after
            .find(written)
            .expect("the stream table names its writers");
        after.replace_range(at..at + written.len(), unused);
    }
    format!("{before}{after}")
}

// Each interface follows its owning WIT package, not the authoring world's package.
fn interface_path(resolve: &Resolve, id: InterfaceId) -> String {
    let interface = &resolve.interfaces[id];
    let package = interface.package.expect("packaged SDK interface");
    format!(
        "{}::{}::{}",
        wit_bindgen_rust::to_rust_ident(&resolve.packages[package].name.namespace),
        name_package_module(resolve, package),
        wit_bindgen_rust::to_rust_ident(interface.name.as_ref().expect("named SDK interface"))
    )
}

// Runtime resources and streams have ownership, not a serialized representation.
fn is_data(resolve: &Resolve, ty: Type) -> bool {
    let Type::Id(id) = ty else {
        return true;
    };
    match &resolve.types[id].kind {
        TypeDefKind::Record(record) => record.fields.iter().all(|field| is_data(resolve, field.ty)),
        TypeDefKind::Variant(variant) => variant
            .cases
            .iter()
            .all(|case| case.ty.is_none_or(|ty| is_data(resolve, ty))),
        TypeDefKind::Tuple(tuple) => tuple.types.iter().all(|ty| is_data(resolve, *ty)),
        TypeDefKind::Result(result) => [result.ok, result.err]
            .into_iter()
            .flatten()
            .all(|ty| is_data(resolve, ty)),
        TypeDefKind::Option(ty)
        | TypeDefKind::List(ty)
        | TypeDefKind::Type(ty)
        | TypeDefKind::FixedLengthList(ty, _) => is_data(resolve, *ty),
        TypeDefKind::Map(key, value) => is_data(resolve, *key) && is_data(resolve, *value),
        TypeDefKind::Enum(_) => true,
        TypeDefKind::Flags(_)
        | TypeDefKind::Resource
        | TypeDefKind::Handle(_)
        | TypeDefKind::Future(_)
        | TypeDefKind::Stream(_) => false,
        TypeDefKind::Unknown => unreachable!("the SDK WIT is fully resolved"),
    }
}

fn data_attributes(
    resolve: &Resolve,
    interfaces: impl IntoIterator<Item = InterfaceId>,
) -> Vec<(String, String)> {
    let interfaces = interfaces
        .into_iter()
        .collect::<std::collections::HashSet<_>>();
    resolve.types.iter().filter_map(|(id, ty)| {
        let TypeOwner::Interface(owner) = ty.owner else { return None; };
        if !interfaces.contains(&owner) || !matches!(ty.kind, TypeDefKind::Record(_) | TypeDefKind::Variant(_) | TypeDefKind::Enum(_)) || !is_data(resolve, Type::Id(id)) { return None; }
        Some((format!("{}/{}", resolve.id_of(owner)?, ty.name.as_ref()?), "#[derive(serde::Serialize, serde::Deserialize)] #[serde(rename_all = \"snake_case\")]".into()))
    }).collect()
}
