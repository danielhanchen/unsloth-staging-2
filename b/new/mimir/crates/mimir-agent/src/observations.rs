// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    collections::{BTreeMap, VecDeque},
    future::Future,
    panic::{AssertUnwindSafe, catch_unwind},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use futures::FutureExt;

use tokio::sync::{Notify, mpsc, oneshot};

mod delivery;
pub use delivery::{NativeDeliveryRegistration, NativeSessionDelivery};

use crate::events::{RunEvent, SessionEvent, StreamEvent, ToolEvent, TurnEvent};

const MAX_RETAINED_DIAGNOSTICS: usize = 256;

#[derive(Debug, Clone)]
pub struct SessionObservation {
    pub sequence: u64,
    pub source: SessionObservationSource,
    pub event: SessionEvent,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionObservationSource {
    pub session_id: String,
    pub run_id: String,
    pub agent_id: String,
    pub parent_agent_id: Option<String>,
    /// Host-only routing identity; distinct from the plugin/agent owner.
    pub command_invocation: Option<Arc<str>>,
    pub turn: Option<u32>,
    pub model_attempt: Option<u32>,
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ObservationOwner(String);

impl ObservationOwner {
    #[must_use]
    pub fn native(identity: impl Into<String>) -> Self {
        Self(format!("native:{}", identity.into()))
    }

    #[must_use]
    pub fn guest(plugin_id: impl Into<String>, activation: impl Into<String>) -> Self {
        Self(format!("guest:{}:{}", plugin_id.into(), activation.into()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Observer failures never alter the observed operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservationDiagnostic {
    pub sequence: u64,
    pub owner: ObservationOwner,
    pub generation: u64,
    pub message: String,
}

type ObserverFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'static>>;
type ObserverCallback = Arc<dyn Fn(SessionObservation) -> ObserverFuture + Send + Sync>;
type ObserverFilter = Arc<dyn Fn(&SessionObservationSource, &SessionEvent) -> bool + Send + Sync>;

type ObserverOverflow = Arc<dyn Fn(String) + Send + Sync>;

struct ObserverCallState {
    owner: ObservationOwner,
    generation: u64,
    in_flight: AtomicUsize,
    drained: Notify,
    callback: ObserverCallback,
}

impl ObserverCallState {
    fn finish_call(&self) {
        if self.in_flight.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.drained.notify_waiters();
        }
    }

    async fn wait_drained(&self) {
        while self.in_flight.load(Ordering::Acquire) != 0 {
            let notified = self.drained.notified();
            if self.in_flight.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}

struct ObserverEntry {
    generation: u64,
    accepting: AtomicBool,
    filter: ObserverFilter,

    capacity: Option<usize>,
    overflow: Option<ObserverOverflow>,
    calls: Arc<ObserverCallState>,
}

#[derive(Default)]
struct BrokerState {
    next_sequence: u64,
    next_generation: u64,

    next_run: u64,
    observers: BTreeMap<u64, Arc<ObserverEntry>>,

    retiring_observers: BTreeMap<u64, Arc<ObserverEntry>>,
    diagnostics: VecDeque<ObservationDiagnostic>,
}

#[expect(
    clippy::large_enum_variant,
    reason = "the owned response variant stays inline to avoid an allocation for each message or completion; the larger enum size is intentional"
)]
enum BrokerMessage {
    Observation {
        observation: SessionObservation,
        candidates: Vec<Arc<ObserverEntry>>,
    },
    Barrier(oneshot::Sender<()>),
    AfterDrain(Box<dyn FnOnce() + Send + 'static>),
}

struct BrokerCore {
    native_delivery: Arc<Mutex<delivery::NativeDeliveryState>>,
    projection_commit: Arc<tokio::sync::Mutex<()>>,
    sender: mpsc::UnboundedSender<BrokerMessage>,
    receiver: Mutex<Option<mpsc::UnboundedReceiver<BrokerMessage>>>,
    state: Arc<Mutex<BrokerState>>,
}

/// One ordered no-drop broker for a logical session.
#[derive(Clone)]
pub struct SessionObservationBroker {
    core: Arc<BrokerCore>,
}

impl std::fmt::Debug for SessionObservationBroker {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.core.state.lock().expect("observation broker lock");
        formatter
            .debug_struct("SessionObservationBroker")
            .field("observers", &state.observers.len())
            .field("next_sequence", &state.next_sequence)
            .finish()
    }
}

impl Default for SessionObservationBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionObservationBroker {
    #[must_use]
    pub fn new() -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        Self {
            core: Arc::new(BrokerCore {
                native_delivery: Arc::new(Mutex::new(delivery::NativeDeliveryState::default())),
                projection_commit: Arc::new(tokio::sync::Mutex::new(())),
                sender,
                receiver: Mutex::new(Some(receiver)),
                state: Arc::new(Mutex::new(BrokerState {
                    next_sequence: 1,
                    next_generation: 1,

                    next_run: 1,
                    ..BrokerState::default()
                })),
            }),
        }
    }

    #[must_use]
    pub fn observe<F, Fut>(&self, owner: ObservationOwner, callback: F) -> ObservationRegistration
    where
        F: Fn(SessionObservation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        self.register(owner, |_, _| true, None, None, callback)
    }

    /// Reaching `capacity` excludes this observer and calls `overflow`; panics if `capacity` is zero.
    #[must_use]
    pub fn observe_fail_stop<F, Fut, O>(
        &self,
        owner: ObservationOwner,
        capacity: usize,
        callback: F,
        overflow: O,
    ) -> ObservationRegistration
    where
        F: Fn(SessionObservation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
        O: Fn(String) + Send + Sync + 'static,
    {
        assert!(capacity > 0, "observation capacity must be positive");
        self.register(
            owner,
            |_, _| true,
            Some(capacity),
            Some(Arc::new(overflow)),
            callback,
        )
    }

    #[must_use]
    pub fn observe_matching<M, F, Fut>(
        &self,
        owner: ObservationOwner,
        matches: M,
        callback: F,
    ) -> ObservationRegistration
    where
        M: Fn(&SessionObservationSource, &SessionEvent) -> bool + Send + Sync + 'static,
        F: Fn(SessionObservation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        self.register(owner, matches, None, None, callback)
    }

    fn register<M, F, Fut>(
        &self,
        owner: ObservationOwner,
        matches: M,
        capacity: Option<usize>,
        overflow: Option<ObserverOverflow>,
        callback: F,
    ) -> ObservationRegistration
    where
        M: Fn(&SessionObservationSource, &SessionEvent) -> bool + Send + Sync + 'static,
        F: Fn(SessionObservation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(), String>> + Send + 'static,
    {
        let mut state = self.core.state.lock().expect("observation broker lock");
        let generation = state.next_generation;
        state.next_generation = state
            .next_generation
            .checked_add(1)
            .expect("observation generations exhausted");
        let calls = Arc::new(ObserverCallState {
            owner,
            generation,
            in_flight: AtomicUsize::new(0),
            drained: Notify::new(),
            callback: Arc::new(move |observation| Box::pin(callback(observation))),
        });
        let entry = Arc::new(ObserverEntry {
            generation,
            accepting: AtomicBool::new(true),
            filter: Arc::new(matches),

            capacity,
            overflow,
            calls,
        });
        state.observers.insert(generation, Arc::clone(&entry));
        drop(state);
        ObservationRegistration {
            broker: self.clone(),
            entry,
            retired: false,
        }
    }

    pub(crate) fn accept(&self, source: SessionObservationSource, event: SessionEvent) {
        self.ensure_worker();
        let mut state = self.core.state.lock().expect("observation broker lock");
        let sequence = state.next_sequence;
        state.next_sequence = state
            .next_sequence
            .checked_add(1)
            .expect("session observation sequence exhausted");
        let observation = SessionObservation {
            sequence,
            source,
            event,
        };
        self.deliver_native(NativeSessionDelivery::Observation(&observation));
        let mut candidates = Vec::new();
        let mut overflowed = Vec::new();
        for entry in state.observers.values() {
            if !entry.accepting.load(Ordering::Acquire) {
                continue;
            }
            if entry
                .capacity
                .is_some_and(|capacity| entry.calls.in_flight.load(Ordering::Acquire) >= capacity)
            {
                entry.accepting.store(false, Ordering::Release);
                overflowed.push(Arc::clone(entry));
            } else {
                entry.calls.in_flight.fetch_add(1, Ordering::AcqRel);
                candidates.push(Arc::clone(entry));
            }
        }
        for entry in &overflowed {
            if state
                .observers
                .get(&entry.generation)
                .is_some_and(|registered| Arc::ptr_eq(registered, entry))
            {
                state.observers.remove(&entry.generation);
            }
        }
        drop(state);

        for entry in overflowed {
            let message = format!(
                "ordered observation capacity {} exhausted",
                entry.capacity.expect("only bounded observers overflow")
            );
            record_diagnostic(
                &self.core.state,
                &observation,
                &entry.calls,
                message.clone(),
            );
            if let Some(overflow) = &entry.overflow
                && catch_unwind(AssertUnwindSafe(|| overflow(message))).is_err()
            {
                tracing::warn!(
                    owner = entry.calls.owner.as_str(),
                    generation = entry.generation,
                    "observation overflow handler panicked"
                );
            }
        }
        self.core
            .sender
            .send(BrokerMessage::Observation {
                observation,
                candidates,
            })
            .expect("session observation worker must outlive its broker");
    }

    /// Waits until every event accepted before this call has attempted all observers.
    pub async fn drain(&self) {
        self.ensure_worker();
        let (sender, receiver) = oneshot::channel();
        if self
            .core
            .sender
            .send(BrokerMessage::Barrier(sender))
            .is_ok()
        {
            let _ = receiver.await;
        }
    }

    /// Runs `action` after all previously accepted observations finish and before any later ones.
    pub fn enqueue_after_drain(&self, action: impl FnOnce() + Send + 'static) {
        self.ensure_worker();
        self.core
            .sender
            .send(BrokerMessage::AfterDrain(Box::new(action)))
            .expect("session observation worker must outlive its broker");
    }

    #[must_use]
    pub fn take_diagnostics(&self) -> Vec<ObservationDiagnostic> {
        self.core
            .state
            .lock()
            .expect("observation broker lock")
            .diagnostics
            .drain(..)
            .collect()
    }

    fn allocate_run_id(&self, agent_id: &str) -> String {
        let mut state = self.core.state.lock().expect("observation broker lock");
        let run = state.next_run;
        state.next_run = state
            .next_run
            .checked_add(1)
            .expect("observation run identities exhausted");
        format!("{agent_id}:run:{run}")
    }

    fn ensure_worker(&self) {
        let receiver = self
            .core
            .receiver
            .lock()
            .expect("observation receiver lock")
            .take();
        let Some(receiver) = receiver else {
            return;
        };
        let state = Arc::clone(&self.core.state);
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(run_broker(state, receiver));
        } else {
            std::thread::Builder::new()
                .name("mimir-session-observations".to_string())
                .spawn(move || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("observation runtime")
                        .block_on(run_broker(state, receiver));
                })
                .expect("observation worker thread");
        }
    }

    fn retire(&self, entry: &Arc<ObserverEntry>) {
        entry.accepting.store(false, Ordering::Release);
        let retain_until_drained = {
            let mut state = self.core.state.lock().expect("observation broker lock");
            if state
                .observers
                .get(&entry.generation)
                .is_some_and(|registered| Arc::ptr_eq(registered, entry))
            {
                state.observers.remove(&entry.generation);
            }
            if entry.calls.in_flight.load(Ordering::Acquire) == 0 {
                false
            } else {
                state
                    .retiring_observers
                    .insert(entry.generation, Arc::clone(entry));
                true
            }
        };
        if retain_until_drained {
            let state = Arc::clone(&self.core.state);
            let entry = Arc::clone(entry);
            spawn_observation_task(async move {
                entry.calls.wait_drained().await;
                let mut state = state.lock().expect("observation broker lock");
                if state
                    .retiring_observers
                    .get(&entry.generation)
                    .is_some_and(|retiring| Arc::ptr_eq(retiring, &entry))
                {
                    state.retiring_observers.remove(&entry.generation);
                }
            });
        }
    }
}

fn spawn_observation_task(future: impl Future<Output = ()> + Send + 'static) {
    if let Ok(runtime) = tokio::runtime::Handle::try_current() {
        runtime.spawn(future);
    } else {
        std::thread::Builder::new()
            .name("mimir-session-observations".to_string())
            .spawn(move || {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("observation runtime")
                    .block_on(future);
            })
            .expect("observation worker thread");
    }
}

async fn run_broker(
    state: Arc<Mutex<BrokerState>>,
    mut receiver: mpsc::UnboundedReceiver<BrokerMessage>,
) {
    while let Some(message) = receiver.recv().await {
        match message {
            BrokerMessage::Barrier(done) => {
                let _ = done.send(());
            }
            BrokerMessage::AfterDrain(action) => action(),
            BrokerMessage::Observation {
                observation,
                candidates,
            } => {
                dispatch_observation(&state, observation, candidates).await;
            }
        }
    }
}

async fn dispatch_observation(
    state: &Arc<Mutex<BrokerState>>,
    observation: SessionObservation,
    candidates: Vec<Arc<ObserverEntry>>,
) {
    let mut callbacks = Vec::with_capacity(candidates.len());
    for observer in candidates {
        match catch_unwind(AssertUnwindSafe(|| {
            (observer.filter)(&observation.source, &observation.event)
        })) {
            Ok(true) => callbacks.push(invoke_observer(
                Arc::clone(state),
                Arc::clone(&observer.calls),
                observation.clone(),
            )),
            Ok(false) => observer.calls.finish_call(),
            Err(payload) => {
                observer.calls.finish_call();
                record_diagnostic(
                    state,
                    &observation,
                    &observer.calls,
                    format!("observer filter panicked: {}", panic_message(payload)),
                );
            }
        }
    }
    futures::future::join_all(callbacks).await;
}

async fn invoke_observer(
    state: Arc<Mutex<BrokerState>>,
    calls: Arc<ObserverCallState>,
    observation: SessionObservation,
) {
    let outcome = match catch_unwind(AssertUnwindSafe(|| (calls.callback)(observation.clone()))) {
        Ok(callback) => match AssertUnwindSafe(callback).catch_unwind().await {
            Ok(outcome) => outcome,
            Err(payload) => Err(format!(
                "observer callback panicked: {}",
                panic_message(payload)
            )),
        },
        Err(payload) => Err(format!(
            "observer callback panicked: {}",
            panic_message(payload)
        )),
    };
    calls.finish_call();
    if let Err(message) = outcome {
        record_diagnostic(&state, &observation, &calls, message);
    }
}

fn record_diagnostic(
    state: &Arc<Mutex<BrokerState>>,
    observation: &SessionObservation,
    observer: &ObserverCallState,
    message: String,
) {
    tracing::warn!(
        sequence = observation.sequence,
        owner = observer.owner.as_str(),
        generation = observer.generation,
        %message,
        "session observation listener failed"
    );
    let mut state = state.lock().expect("observation broker lock");
    if state.diagnostics.len() == MAX_RETAINED_DIAGNOSTICS {
        state.diagnostics.pop_front();
    }
    state.diagnostics.push_back(ObservationDiagnostic {
        sequence: observation.sequence,
        owner: observer.owner.clone(),
        generation: observer.generation,
        message,
    });
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the unwind adapter consumes the caught panic payload after rendering its diagnostic"
)]
fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_string())
}

pub struct ObservationRegistration {
    broker: SessionObservationBroker,
    entry: Arc<ObserverEntry>,
    retired: bool,
}

impl ObservationRegistration {
    #[must_use]
    pub fn owner(&self) -> &ObservationOwner {
        &self.entry.calls.owner
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.entry.generation
    }

    /// Excludes this exact registration from new snapshots and drains accepted calls.
    pub async fn retire(mut self) {
        self.broker.retire(&self.entry);
        self.entry.calls.wait_drained().await;
        self.retired = true;
    }
}

impl Drop for ObservationRegistration {
    fn drop(&mut self) {
        if !self.retired {
            self.broker.retire(&self.entry);
        }
    }
}

#[derive(Debug, Default)]
struct PublisherState {
    run_id: String,
    turn: Option<u32>,
    model_attempt: Option<u32>,
    model_attempt_preallocated: bool,
    stream_tool_calls: BTreeMap<usize, String>,
}

/// Snapshots event lineage at acceptance time.
#[derive(Clone, Debug)]
pub(crate) struct ObservationPublisher {
    broker: SessionObservationBroker,
    session_id: Arc<str>,
    agent_id: Arc<str>,
    parent_agent_id: Option<Arc<str>>,
    command_invocation: Option<Arc<str>>,
    isolated_activity: bool,
    state: Arc<Mutex<PublisherState>>,
}

impl ObservationPublisher {
    pub(crate) fn new(
        broker: SessionObservationBroker,
        session_id: impl Into<Arc<str>>,
        agent_id: impl Into<Arc<str>>,
        parent_agent_id: Option<impl Into<Arc<str>>>,
    ) -> Self {
        Self {
            broker,
            session_id: session_id.into(),
            agent_id: agent_id.into(),
            parent_agent_id: parent_agent_id.map(Into::into),
            command_invocation: None,
            isolated_activity: false,
            state: Arc::new(Mutex::new(PublisherState::default())),
        }
    }

    pub(crate) fn broker(&self) -> &SessionObservationBroker {
        &self.broker
    }

    pub(crate) fn agent_id(&self) -> &str {
        &self.agent_id
    }

    fn new_activity(&self) -> Self {
        Self {
            broker: self.broker.clone(),
            session_id: Arc::clone(&self.session_id),
            agent_id: Arc::clone(&self.agent_id),
            parent_agent_id: self.parent_agent_id.clone(),
            command_invocation: self.command_invocation.clone(),
            isolated_activity: true,
            state: Arc::new(Mutex::new(PublisherState {
                run_id: self.broker.allocate_run_id(&self.agent_id),
                ..PublisherState::default()
            })),
        }
    }

    fn activity_id(&self) -> String {
        self.state
            .lock()
            .expect("observation publisher lock")
            .run_id
            .clone()
    }

    pub(crate) fn publish(&self, event: SessionEvent) {
        let source = self.source_for(&event);
        self.broker.accept(source, event);
    }

    fn source_for(&self, event: &SessionEvent) -> SessionObservationSource {
        let mut state = self.state.lock().expect("observation publisher lock");
        if matches!(event, SessionEvent::Run(RunEvent::ExecutionStarted(_))) {
            if !self.isolated_activity || state.run_id.is_empty() {
                state.run_id = self.broker.allocate_run_id(&self.agent_id);
            }
            state.turn = None;
            state.model_attempt = None;
            state.model_attempt_preallocated = false;
            state.stream_tool_calls.clear();
        }
        match event {
            SessionEvent::Turn(
                TurnEvent::Started { turn }
                | TurnEvent::Completed { turn, .. }
                | TurnEvent::ModelRequestStarted { turn, .. }
                | TurnEvent::ModelResponseStarted { turn, .. },
            ) if state.turn != Some(*turn) => {
                state.turn = Some(*turn);
                state.model_attempt = None;
                state.model_attempt_preallocated = false;
                state.stream_tool_calls.clear();
            }
            _ => {}
        }
        if matches!(
            event,
            SessionEvent::Turn(TurnEvent::ModelRequestStarted { .. })
        ) {
            if state.model_attempt.is_none() {
                state.model_attempt = Some(1);
            } else if !state.model_attempt_preallocated {
                state.model_attempt = Some(state.model_attempt.unwrap_or(1).saturating_add(1));
            }
            state.model_attempt_preallocated = false;
        } else if matches!(event, SessionEvent::Run(RunEvent::ModelRetryScheduled(_))) {
            state.model_attempt = Some(state.model_attempt.unwrap_or(1).saturating_add(1));
            state.model_attempt_preallocated = true;
            state.stream_tool_calls.clear();
        } else if matches!(event, SessionEvent::Run(RunEvent::ModelAttemptReset(_))) {
            state.model_attempt_preallocated = false;
            state.stream_tool_calls.clear();
        }
        if let SessionEvent::Stream(StreamEvent::ContentBlockStart {
            index,
            id: Some(id),
            name: Some(_),
            ..
        }) = event
        {
            state.stream_tool_calls.insert(*index, id.clone());
        }
        if state.run_id.is_empty() {
            state.run_id = self.broker.allocate_run_id(&self.agent_id);
        }
        let tool_call_id = tool_call_id(event, &state);
        if let SessionEvent::Stream(StreamEvent::ContentBlockStop { index }) = event {
            state.stream_tool_calls.remove(index);
        }
        SessionObservationSource {
            session_id: self.session_id.to_string(),
            run_id: state.run_id.clone(),
            agent_id: self.agent_id.to_string(),
            parent_agent_id: self.parent_agent_id.as_ref().map(ToString::to_string),
            command_invocation: self.command_invocation.clone(),
            turn: state.turn,
            model_attempt: state.model_attempt,
            tool_call_id,
        }
    }
}

fn tool_call_id(event: &SessionEvent, state: &PublisherState) -> Option<String> {
    match event {
        SessionEvent::Tool(
            ToolEvent::UserRequestReady {
                tool_call_id: id, ..
            }
            | ToolEvent::Started { id, .. }
            | ToolEvent::CompletionStatus { id, .. }
            | ToolEvent::Progress { id, .. }
            | ToolEvent::Styled { id, .. },
        ) => Some(id.clone()),
        SessionEvent::Tool(ToolEvent::Finished(tool)) => Some(tool.id.clone()),
        SessionEvent::Tool(ToolEvent::OutputDelta(delta)) => Some(delta.tool_call_id.clone()),
        SessionEvent::Tool(ToolEvent::ResultCompacted(compaction)) => {
            compaction.tool_call_id.clone()
        }
        SessionEvent::Stream(StreamEvent::ContentBlockStart { id, name, .. }) if name.is_some() => {
            id.clone()
        }
        SessionEvent::Stream(
            StreamEvent::InputJsonDelta { index, .. } | StreamEvent::ContentBlockStop { index },
        ) => state.stream_tool_calls.get(index).cloned(),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct SessionEventEmitter {
    publisher: ObservationPublisher,
}

impl SessionEventEmitter {
    /// Retains command attribution when a callback acquires another tool snapshot.
    #[must_use]
    pub fn command_invocation(&self) -> Option<Arc<str>> {
        self.publisher.command_invocation.clone()
    }

    /// Attributes this activity and its nested tools to an accepted command.
    #[must_use]
    pub fn with_command_invocation(mut self, invocation: Option<Arc<str>>) -> Self {
        self.publisher.command_invocation = invocation;
        self
    }

    /// Publishes an isolated non-model activity on the existing session broker.
    #[must_use]
    pub fn activity(broker: SessionObservationBroker, session_id: String, owner: String) -> Self {
        Self::new(ObservationPublisher::new(
            broker,
            session_id,
            owner,
            None::<String>,
        ))
        .new_activity()
    }

    pub fn attach(&self, context: &mimir_tools::ToolContext) {
        context.extensions.insert(self.clone());
        let events = self.clone();
        context
            .extensions
            .insert(mimir_tools::ask_user::RequestPublisher(Arc::new(
                move |tool_call_id, request| {
                    events.emit(SessionEvent::Tool(crate::ToolEvent::UserRequestReady {
                        tool_call_id,
                        request,
                    }));
                },
            )));
        let events = self.clone();
        let tool_call_id = context.tool_call_id.clone();
        context
            .extensions
            .insert(mimir_tools::ToolUpdateEmitter::new(move |update| {
                let Some(id) = &tool_call_id else {
                    return;
                };
                let event = match update {
                    mimir_tools::ToolUpdate::Progress(text) => crate::ToolEvent::Progress {
                        id: id.clone(),
                        text,
                    },
                    mimir_tools::ToolUpdate::Output { stream, bytes } => {
                        crate::ToolEvent::OutputDelta(mimir_tools::ShellOutputDelta {
                            tool_call_id: id.clone(),
                            stream,
                            bytes,
                        })
                    }
                    mimir_tools::ToolUpdate::Style(style) => crate::ToolEvent::Styled {
                        id: id.clone(),
                        style,
                    },
                };
                events.emit(SessionEvent::Tool(event));
            }));
    }

    pub(crate) fn new(publisher: ObservationPublisher) -> Self {
        Self { publisher }
    }

    pub(crate) fn new_activity(&self) -> Self {
        Self::new(self.publisher.new_activity())
    }

    pub(crate) fn activity_id(&self) -> String {
        self.publisher.activity_id()
    }

    pub fn emit(&self, event: SessionEvent) {
        self.publisher.publish(event);
    }
}
