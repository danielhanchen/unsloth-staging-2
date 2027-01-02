;; SPDX-License-Identifier: AGPL-3.0-only
;; Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
;; Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

(component
  (type $service (instance))
  (import "mimir:tui/tui-broker@9.0.0" (instance (type $service)))
  (import "mimir:tui/composer@9.0.0" (instance (type $service)))
)
