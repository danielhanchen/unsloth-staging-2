// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Gives host Message, display-entry and retained view values the SDK's JSON encoding without a second DTO schema.

use std::{collections::BTreeSet, env, fmt::Write as _, fs, path::PathBuf};

use heck::ToUpperCamelCase;
use wit_parser::{Resolve, Type, TypeDefKind, TypeId, TypeOwner};

fn visit(resolve: &Resolve, ty: Type, seen: &mut BTreeSet<TypeId>) {
    let Type::Id(id) = ty else { return };
    if !seen.insert(id) {
        return;
    }
    match &resolve.types[id].kind {
        TypeDefKind::Record(record) => {
            for field in &record.fields {
                visit(resolve, field.ty, seen);
            }
        }
        TypeDefKind::Variant(variant) => {
            for case in &variant.cases {
                if let Some(ty) = case.ty {
                    visit(resolve, ty, seen);
                }
            }
        }
        TypeDefKind::Tuple(tuple) => {
            for ty in &tuple.types {
                visit(resolve, *ty, seen);
            }
        }
        TypeDefKind::Type(ty) | TypeDefKind::List(ty) | TypeDefKind::Option(ty) => {
            visit(resolve, *ty, seen);
        }
        TypeDefKind::Enum(_) => {}
        _ => panic!("serialized roots must contain only serializable WIT data"),
    }
}

fn main() {
    let wit = "../mimir-plugin-sdk/wit";
    println!("cargo:rerun-if-changed={wit}");
    let mut resolve = Resolve::default();
    resolve.push_dir(wit).expect("shared WIT parses");
    let mut seen = BTreeSet::new();
    // These types are sized and chunked in the encoding SDK readers deserialize.
    for (interface, root) in [
        ("agent-types", "message"),
        ("session-control", "display-entry"),
        ("session-control", "view-child"),
        ("session-control", "view-state"),
    ] {
        let interface = resolve
            .interfaces
            .iter()
            .find(|(_, candidate)| candidate.name.as_deref() == Some(interface))
            .unwrap_or_else(|| panic!("{interface} interface exists"))
            .1;
        visit(&resolve, Type::Id(interface.types[root]), &mut seen);
    }
    let mut output = String::new();
    for id in seen {
        let ty = &resolve.types[id];
        let Some(name) = &ty.name else { continue };
        let TypeOwner::Interface(owner) = ty.owner else {
            continue;
        };
        let interface = &resolve.interfaces[owner];
        let package = &resolve.packages[interface.package.expect("packaged data")].name;
        let path = format!(
            "{}::{}::{}::{}",
            package.namespace.replace('-', "_"),
            package.name.replace('-', "_"),
            interface.name.as_ref().unwrap().replace('-', "_"),
            name.to_upper_camel_case()
        );
        let body = match &ty.kind {
            TypeDefKind::Record(record) => {
                let mut body = format!(
                    "let mut record = serde::Serializer::serialize_struct(serializer, {name:?}, {})?;\n",
                    record.fields.len()
                );
                for field in &record.fields {
                    let field = field.name.replace('-', "_");
                    writeln!(body, "serde::ser::SerializeStruct::serialize_field(&mut record, {field:?}, &self.r#{field})?;").unwrap();
                }
                body.push_str("serde::ser::SerializeStruct::end(record)");
                body
            }
            TypeDefKind::Enum(enumeration) => {
                let mut body = String::from("match self {\n");
                for (index, case) in enumeration.cases.iter().enumerate() {
                    writeln!(body, "Self::{} => serde::Serializer::serialize_unit_variant(serializer, {name:?}, {index}, {:?}),", case.name.to_upper_camel_case(), case.name.replace('-', "_")).unwrap();
                }
                body.push('}');
                body
            }
            TypeDefKind::Variant(variant) => {
                let mut body = String::from("match self {\n");
                for (index, case) in variant.cases.iter().enumerate() {
                    let case_name = case.name.replace('-', "_");
                    let rust_name = case.name.to_upper_camel_case();
                    if case.ty.is_some() {
                        writeln!(body, "Self::{rust_name}(value) => serde::Serializer::serialize_newtype_variant(serializer, {name:?}, {index}, {case_name:?}, value),").unwrap();
                    } else {
                        writeln!(body, "Self::{rust_name} => serde::Serializer::serialize_unit_variant(serializer, {name:?}, {index}, {case_name:?}),").unwrap();
                    }
                }
                body.push('}');
                body
            }
            _ => continue,
        };
        writeln!(output, "impl serde::Serialize for {path} {{ fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {{ {body} }} }}").unwrap();
    }
    let output_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    fs::write(output_dir.join("message-serde.rs"), output)
        .expect("write host Message serialization");
}
