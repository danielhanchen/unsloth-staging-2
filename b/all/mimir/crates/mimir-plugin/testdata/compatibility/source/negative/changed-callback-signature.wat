;; SPDX-License-Identifier: AGPL-3.0-only
;; Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
;; Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

(component
  (type $runtime-type (instance (export "call-context" (type (sub resource)))))
  (import "mimir:plugin-core/plugin-runtime@3.0.1" (instance $runtime (type $runtime-type)))
  (alias export $runtime "call-context" (type $context))
  (core module $module
    (func $start unreachable)
    (start $start)
    (func (export "activate") (param i32))
    (func (export "get-handler") (result i32) i32.const 7))
  (core instance $instance (instantiate $module))
  (func $activate (param "context" (borrow $context)) (canon lift (core func $instance "activate")))
  (func $get-handler (result u32) (canon lift (core func $instance "get-handler")))
  (instance $lifecycle (export "activate" (func $activate)))
  (instance $callback (export "get-handler" (func $get-handler)))
  (export "mimir:commands/human-command-handler@4.1.0" (instance $callback))
  (export "mimir:plugin-core/lifecycle@3.0.1" (instance $lifecycle)))
