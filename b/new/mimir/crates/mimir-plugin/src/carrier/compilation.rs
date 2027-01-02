// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::{
    Arc, CarrierDiagnostic, CarrierStage, Config, DEFAULT_ACTIVATION_TIMEOUT, Digest, Duration,
    Engine, GuestActivation, GuestBindings, GuestComponent, GuestInstance, GuestObserver, GuestPre,
    GuestStore, HashMap, InstanceFactory, MountFailure, Mutex, OptionalExports, Ordering, Package,
    Path, PluginRuntime, PluginStatusSink, RuntimeCounters, Sha256, Store, component, fmt, fs,
    inspect_imports, tui, validate_exports,
};

impl fmt::Debug for InstanceFactory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("InstanceFactory")
            .field("plugin_id", &self.package.id)
            .field("fingerprint", &format_args!("{:02x?}", self.fingerprint))
            .finish_non_exhaustive()
    }
}

impl InstanceFactory {
    /// The grant is consumed once; replacement activations cannot replay input.
    pub fn with_frontend_stdio(mut self, stdio: crate::FrontendStdio) -> Result<Self, String> {
        if self.package.lifetime != crate::PluginLifetime::Runtime {
            return Err("a frontend must have runtime lifetime".into());
        }
        if self
            .component
            .get_export_index(None, "mimir:frontend/frontend@1.0.0")
            .is_none()
        {
            return Err("plugin has no mimir:frontend/frontend@1.0.0 export".into());
        }
        self.frontend_stdio = Some(Arc::new(Mutex::new(Some(stdio))));
        Ok(self)
    }

    /// Select a host-authorized per-memory ceiling for this factory's activations.
    #[must_use]
    pub fn with_memory_limit(mut self, limit: super::GuestMemoryLimit) -> Self {
        self.memory_limit = limit;
        self
    }
    #[must_use]
    pub fn with_activation_timeout(mut self, timeout: Duration) -> Self {
        self.activation_timeout = Some(timeout);
        self
    }

    /// Receives the carrier failures and supervised restarts of this factory's mounts.
    #[must_use]
    pub fn with_status_sink(mut self, sink: PluginStatusSink) -> Self {
        self.status_sink = Some(sink);
        self
    }
    #[must_use]
    pub fn plugin_id(&self) -> &str {
        &self.package.id
    }

    #[must_use]
    pub fn artifact(&self) -> &Path {
        &self.package.artifact
    }

    #[must_use]
    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    pub(crate) fn imported_interfaces(&self) -> Vec<String> {
        self.component
            .component_type()
            .imports(&self.engine)
            .map(|(name, _)| name.to_string())
            .collect()
    }

    pub(crate) fn exported_interfaces(&self) -> Vec<String> {
        self.component
            .component_type()
            .exports(&self.engine)
            .map(|(name, _)| name.to_string())
            .collect()
    }

    pub fn instantiate(&self) -> Result<GuestComponent, CarrierDiagnostic> {
        self.instantiate_with_configuration("{}".to_string())
    }

    pub fn instantiate_with_configuration(
        &self,
        configuration: String,
    ) -> Result<GuestComponent, CarrierDiagnostic> {
        if !self.package.services.provides.is_empty()
            && self
                .component
                .get_export_index(None, super::BUS_PROVIDER_EXPORT)
                .is_none()
        {
            return Err(CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Linking,
                "[services] provides requires the mimir:bus/bus-provider export",
            ));
        }
        let instance = Arc::new(Mutex::new(None));

        let mount_failure = MountFailure::new(self.package.id.clone(), self.status_sink.clone());
        if self.frontend_stdio.is_some() {
            mount_failure.prevent_restart();
        }

        let observer = self
            .component
            .get_export_index(None, super::SESSION_OBSERVER_EXPORT)
            .is_some()
            .then(|| GuestObserver {
                instance: Arc::clone(&instance),
                mount_failure: mount_failure.clone(),
                counters: Arc::clone(&self.counters),
            });
        Ok(GuestComponent {
            plugin_id: self.package.id.clone(),
            imports: Arc::clone(&self.imports),
            factory: self.clone(),
            configuration: configuration.into(),
            activation_timeout: self.activation_timeout,
            instance,
            mount_failure,

            observer,
        })
    }

    pub(super) fn preinstantiate(&self) -> Result<GuestPre, CarrierDiagnostic> {
        let mut linker = component::Linker::<GuestStore>::new(&self.engine);
        for import in self.imports.iter().copied() {
            let result = import.add_to_linker(&mut linker);
            result.map_err(|error| {
                CarrierDiagnostic::new(
                    &self.package,
                    CarrierStage::Linking,
                    format!("cannot link {}: {error}", import.diagnostic_name()),
                )
            })?;
        }
        let pre = linker.instantiate_pre(&self.component).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Linking,
                format!("component imports are incompatible with the supported capability contracts: {error:#}"),
            )
        })?;
        validate_exports(&pre).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Linking,
                format!("component callbacks are incompatible with the supported capability contracts: {error:#}"),
            )
        })?;
        Ok(pre)
    }

    pub(super) async fn create_instance(
        &self,
        configuration: String,
        activation: Option<GuestActivation>,
        retirements: super::store::GuestRetirements,
    ) -> Result<GuestInstance, CarrierDiagnostic> {
        let pre = self.preinstantiate()?;
        let stdio = self
            .frontend_stdio
            .as_ref()
            .map(|grant| {
                grant.lock().expect("frontend stdio grant mutex poisoned").take()
                .ok_or_else(|| CarrierDiagnostic::new(&self.package, CarrierStage::Instantiation,
                    "frontend stdio was already consumed; frontend activations cannot restart"))
            })
            .transpose()?;
        let mut store = Store::new(
            &self.engine,
            GuestStore::new(
                self.package.id.clone(),
                self.package.display_name().to_owned(),
                configuration,
                activation,
                self.memory_limit,
                self.counters.wasm_memory.account(&self.package.id),
                stdio,
            ),
        );
        store.data_mut().callback_exports = OptionalExports::present(&pre);
        store.data_mut().retirements = retirements;
        store.limiter(|state| &mut state.limits);
        store.set_fuel(u64::MAX).expect("fuel enabled");
        store
            .fuel_async_yield_interval(Some(10_000))
            .expect("async fuel enabled");
        let raw = pre.instantiate_async(&mut store).await.map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Instantiation,
                format!("component instantiation failed: {error:#}"),
            )
        })?;
        let mut bindings = GuestBindings::new(&pre, &mut store, &raw).map_err(|error| {
            CarrierDiagnostic::new(
                &self.package,
                CarrierStage::Instantiation,
                error.to_string(),
            )
        })?;
        let tui_bindings = if raw
            .get_export(&mut store, None, super::TUI_INPUT_EXPORT)
            .is_some()
        {
            Some(
                tui::callback::TuiCallback::new(&mut store, &raw).map_err(|error| {
                    CarrierDiagnostic::new(
                        &self.package,
                        CarrierStage::Instantiation,
                        error.to_string(),
                    )
                })?,
            )
        } else {
            None
        };
        let completion_bindings = if raw
            .get_export(&mut store, None, super::COMPLETION_EXPORT)
            .is_some()
        {
            Some(
                tui::completion_callback::CompletionCallback::new(&mut store, &raw).map_err(
                    |error| {
                        CarrierDiagnostic::new(
                            &self.package,
                            CarrierStage::Instantiation,
                            error.to_string(),
                        )
                    },
                )?,
            )
        } else {
            None
        };
        store.data_mut().tui_resources.has_handler_export = tui_bindings.is_some();
        store.data_mut().tui_resources.has_completion_export = completion_bindings.is_some();
        bindings.tui = tui_bindings;
        bindings.completion = completion_bindings;
        self.counters.live_instances.fetch_add(1, Ordering::SeqCst);
        Ok(GuestInstance {
            store,
            bindings: Arc::new(bindings),
            counters: self.counters.clone(),
        })
    }
}

impl PluginRuntime {
    pub fn new(cache_dir: Option<&Path>) -> Result<Self, String> {
        let mut config = Config::new();
        config
            .wasm_component_model(true)
            .wasm_component_model_async(true)
            .concurrency_support(true)
            .consume_fuel(true);
        let mut cache_warning = None;
        if let Some(directory) = cache_dir {
            let mut settings = wasmtime::CacheConfig::new();
            settings.with_directory(directory);
            match wasmtime::Cache::new(settings) {
                Ok(cache) => {
                    config.cache(Some(cache));
                }
                Err(error) => {
                    cache_warning = Some(format!("Plugin compilation cache unavailable: {error}"));
                }
            }
        }
        let engine = Engine::new(&config).map_err(|error| error.to_string())?;
        Ok(Self {
            cache_warning,
            engine,
            cache: Mutex::new(HashMap::new()),
            counters: Arc::new(RuntimeCounters::default()),
            activation_timeout: Some(DEFAULT_ACTIVATION_TIMEOUT),
        })
    }

    pub fn cache_warning(&self) -> Option<&str> {
        self.cache_warning.as_deref()
    }

    pub fn compile(&self, package: &Package) -> Result<InstanceFactory, CarrierDiagnostic> {
        let bytes = fs::read(&package.artifact).map_err(|error| {
            CarrierDiagnostic::new(
                package,
                CarrierStage::Compilation,
                format!(
                    "cannot read artifact {}: {error}",
                    package.artifact.display()
                ),
            )
        })?;
        self.compile_bytes(package, &bytes)
    }

    pub(super) fn compile_bytes(
        &self,
        package: &Package,
        bytes: &[u8],
    ) -> Result<InstanceFactory, CarrierDiagnostic> {
        let fingerprint: [u8; 32] = Sha256::digest(bytes).into();
        let mut cache = self.cache.lock().map_err(|_| {
            CarrierDiagnostic::new(
                package,
                CarrierStage::Runtime,
                "compiled artifact cache is unavailable",
            )
        })?;
        let component = if let Some(component) = cache.get(&fingerprint) {
            component.clone()
        } else {
            let component = component::Component::new(&self.engine, bytes).map_err(|error| {
                CarrierDiagnostic::new(
                    package,
                    CarrierStage::Compilation,
                    format!("cannot compile Component Model artifact: {error:#}"),
                )
            })?;
            let component = Arc::new(component);
            cache.insert(fingerprint, component.clone());
            self.counters.compilations.fetch_add(1, Ordering::SeqCst);
            component
        };
        let imports = inspect_imports(&self.engine, &component)
            .map_err(|error| CarrierDiagnostic::new(package, CarrierStage::Linking, error))?;
        let factory = InstanceFactory {
            engine: self.engine.clone(),
            component,
            counters: self.counters.clone(),
            package: package.clone(),
            fingerprint,
            memory_limit: super::GuestMemoryLimit::default(),
            imports: imports.into(),
            activation_timeout: self.activation_timeout,
            status_sink: None,
            frontend_stdio: None,
        };
        factory.preinstantiate()?;
        Ok(factory)
    }

    /// Counts explicitly owned service work; idle plugin activations do not count.
    pub fn service_activity(&self) -> tokio::sync::watch::Receiver<usize> {
        self.counters.services.subscribe()
    }

    pub fn cached_artifact_count(&self) -> usize {
        self.cache.lock().map_or(0, |cache| cache.len())
    }

    pub fn compilation_count(&self) -> usize {
        self.counters.compilations.load(Ordering::SeqCst)
    }

    pub fn live_instance_count(&self) -> usize {
        self.counters.live_instances.load(Ordering::SeqCst)
    }

    pub fn delivered_observation_count(&self) -> usize {
        self.counters.delivered_observations.load(Ordering::SeqCst)
    }

    pub fn wasm_memory(&self) -> Vec<crate::GuestMemoryUsage> {
        self.counters.wasm_memory.usage()
    }
}
