// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! A capture owns its content and later cursor together; suffix eviction never discards an unfinished response.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    sync::{Arc, Weak},
};

use async_trait::async_trait;
use mimir_agent::{
    SessionObservation,
    events::{RunEvent, SessionEvent, StreamEvent, ToolEvent, TurnEvent},
};
use mimir_memory::SessionLeafTarget;
use mimir_plugin::session_control::{self as api, SessionError, SessionView};
use mimir_types::SubagentStopSource;

use super::SessionController;
use crate::subagents::runs::{ChildEnd, ChildView};

const MAX_RECORDS: usize = 4096;
/// Delta-suffix target in bytes; child anchors and headers cannot be evicted and may exceed it.
const MAX_BYTES: usize = 8 * 1024 * 1024;
/// Beyond this budget the view retains only headers; the canonical child keeps full details.
const MAX_CHILD_BYTES: usize = MAX_BYTES / 2;
const RECORD_BYTES: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Journal {
    Root,
    Child(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Checkpoint {
    pub(crate) journal: Journal,
    pub(crate) leaf: Option<String>,
    pub(crate) live: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChildCut {
    Saved(Option<String>),
    Unreadable,
}

impl ChildCut {
    fn to_wit(&self, handle: &str) -> Option<api::JournalCut> {
        match self {
            Self::Saved(leaf) => Some(api::JournalCut {
                journal: api::JournalRef::Child(handle.to_owned()),
                leaf: leaf.clone(),
            }),
            Self::Unreadable => None,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Saved(leaf) => leaf.as_ref().map_or(0, String::len),
            Self::Unreadable => 0,
        }
    }
}

/// Records and the current children share a version; the log counts it once while any of them does.
#[derive(Debug)]
pub(crate) struct ChildVersion {
    id: u64,
    details: api::ViewChild,
    bytes: usize,
}

impl ChildVersion {
    fn handle(&self) -> &str {
        match &self.details {
            api::ViewChild::Child(info) => &info.handle,
            api::ViewChild::Oversized(header) => &header.handle,
        }
    }

    pub(crate) const fn attempt(&self) -> u32 {
        match &self.details {
            api::ViewChild::Child(info) => info.attempt,
            api::ViewChild::Oversized(header) => header.attempt,
        }
    }

    pub(crate) fn to_wit(&self, cut: &ChildCut) -> api::ViewChild {
        let cut = cut.to_wit(self.handle());
        match &self.details {
            api::ViewChild::Child(info) => api::ViewChild::Child(api::ChildInfo {
                cut,
                ..info.clone()
            }),
            api::ViewChild::Oversized(header) => api::ViewChild::Oversized(api::ChildHeader {
                cut,
                ..header.clone()
            }),
        }
    }
}

#[derive(Clone, Debug)]
struct ChildAnchor {
    order: usize,
    version: Option<Arc<ChildVersion>>,
    cut: ChildCut,
}

impl ChildAnchor {
    fn bytes(&self, handle: &str) -> usize {
        RECORD_BYTES + handle.len() + self.cut.bytes()
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Record {
    Observation {
        observation: Arc<SessionObservation>,
        request: Option<String>,
        attempt: Option<u32>,
    },
    Checkpoint(Arc<Checkpoint>),
    State,
    Child {
        version: Arc<ChildVersion>,
        cut: ChildCut,
    },
    Display(String),
    Completed(api::Completion),
    Reset {
        root: Arc<Checkpoint>,
        state: Arc<api::ViewState>,
        activity: Arc<Vec<(u64, Record)>>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ActivitySource {
    journal: Journal,
    agent: String,
    run: String,
    turn: Option<u32>,
    model_attempt: Option<u32>,
    request: Option<String>,
    child_attempt: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ActivityPart {
    Block(usize, &'static str),
    Tool {
        call: String,
        invocation: Option<String>,
        kind: &'static str,
    },
    Latest(&'static str),
    Occurrence(u64),
}

#[derive(Default)]
struct Activity {
    records: BTreeMap<u64, Record>,
    positions: HashMap<(ActivitySource, ActivityPart), u64>,
    tools: HashMap<(ActivitySource, String), String>,
}

impl Activity {
    fn observe(&mut self, position: u64, journal: Journal, record: &Record) {
        let Record::Observation {
            observation,
            request,
            attempt,
        } = record
        else {
            unreachable!("activity observations have their source");
        };
        let source = ActivitySource {
            journal,
            agent: observation.source.agent_id.clone(),
            run: observation.source.run_id.clone(),
            turn: observation.source.turn,
            model_attempt: observation.source.model_attempt,
            request: request.clone(),
            child_attempt: *attempt,
        };
        let part = match &observation.event {
            SessionEvent::Stream(event) => match event {
                StreamEvent::ContentBlockStart { index, .. } => {
                    ActivityPart::Block(*index, "start")
                }
                StreamEvent::TextDelta { index, .. } => ActivityPart::Block(*index, "text"),
                StreamEvent::ThinkingDelta { index, kind, .. } => ActivityPart::Block(
                    *index,
                    match kind {
                        mimir_types::ThinkingKind::Hidden => "hidden",
                        mimir_types::ThinkingKind::Summary => "summary",
                        mimir_types::ThinkingKind::Full => "thinking",
                    },
                ),
                StreamEvent::InputJsonDelta { index, .. } => ActivityPart::Block(*index, "input"),
                StreamEvent::ContentBlockStop { index } => ActivityPart::Block(*index, "stop"),
            },
            SessionEvent::Tool(event) => {
                let (id, kind) = match event {
                    ToolEvent::Started {
                        id, invocation_id, ..
                    } => {
                        self.tools
                            .insert((source.clone(), id.clone()), invocation_id.clone());
                        (id, "start")
                    }
                    ToolEvent::Finished(tool) => {
                        self.tools.insert(
                            (source.clone(), tool.id.clone()),
                            tool.invocation_id.clone(),
                        );
                        self.finish_tool(&source, &tool.invocation_id);
                        (&tool.id, "finished")
                    }
                    ToolEvent::CompletionStatus { id, .. } => (id, "status"),
                    ToolEvent::Progress { id, .. } => (id, "progress"),
                    ToolEvent::Styled { id, .. } => (id, "style"),
                    ToolEvent::UserRequestReady { tool_call_id, .. } => (tool_call_id, "question"),
                    ToolEvent::ApprovalRequested { id, .. } => (id, "approval"),
                    ToolEvent::ApprovalSettled { id } => (id, "approval-settled"),
                    ToolEvent::ResultCompacted(value) => {
                        let part = value.tool_call_id.as_ref().map_or(
                            ActivityPart::Latest("compacted"),
                            |call| ActivityPart::Tool {
                                call: call.clone(),
                                invocation: self
                                    .tools
                                    .get(&(source.clone(), call.clone()))
                                    .cloned(),
                                kind: "compacted",
                            },
                        );
                        self.insert(source, part, position, record);
                        return;
                    }
                    // Terminal emitters can outlive their invocation, so raw logs remain live-only.
                    ToolEvent::OutputDelta(_) => return,
                };
                ActivityPart::Tool {
                    call: id.clone(),
                    invocation: self.tools.get(&(source.clone(), id.clone())).cloned(),
                    kind,
                }
            }
            SessionEvent::Turn(
                TurnEvent::InputAccepted { .. } | TurnEvent::SteeringApplied { .. },
            )
            | SessionEvent::Run(RunEvent::Error { .. }) => ActivityPart::Occurrence(position),
            _ => ActivityPart::Latest(observation.event.kind()),
        };
        self.insert(source, part, position, record);
    }

    fn insert(
        &mut self,
        source: ActivitySource,
        part: ActivityPart,
        position: u64,
        record: &Record,
    ) {
        let append = matches!(record, Record::Observation { observation, .. }
            if matches!(observation.event,
                SessionEvent::Stream(StreamEvent::TextDelta { .. } | StreamEvent::ThinkingDelta { .. } | StreamEvent::InputJsonDelta { .. })));
        let key = (source, part);
        let previous = self.positions.get(&key).copied();
        let first = if append {
            previous.unwrap_or(position)
        } else {
            position
        };
        if previous != Some(first) {
            if let Some(previous) = previous {
                self.records.remove(&previous);
            }
            self.positions.insert(key, first);
        }
        if let Some(Record::Observation {
            observation: current,
            ..
        }) = self.records.get_mut(&first)
            && let Record::Observation {
                observation: incoming,
                ..
            } = record
        {
            let current = Arc::make_mut(current);
            match (&mut current.event, &incoming.event) {
                (
                    SessionEvent::Stream(StreamEvent::TextDelta { text, .. }),
                    SessionEvent::Stream(StreamEvent::TextDelta { text: delta, .. }),
                ) => text.push_str(delta),
                (
                    SessionEvent::Stream(StreamEvent::ThinkingDelta { thinking, .. }),
                    SessionEvent::Stream(StreamEvent::ThinkingDelta {
                        thinking: delta, ..
                    }),
                ) => thinking.push_str(delta),
                (
                    SessionEvent::Stream(StreamEvent::InputJsonDelta { partial_json, .. }),
                    SessionEvent::Stream(StreamEvent::InputJsonDelta {
                        partial_json: delta,
                        ..
                    }),
                ) => partial_json.push_str(delta),
                _ => *current = incoming.as_ref().clone(),
            }
        } else {
            self.records.insert(first, record.clone());
        }
    }

    fn finish_tool(&mut self, source: &ActivitySource, invocation: &str) {
        let removed = self
            .positions
            .iter()
            .filter_map(|((owner, part), position)| {
                if owner != source {
                    return None;
                }
                match part {
                    ActivityPart::Tool {
                        invocation: Some(id),
                        kind,
                        ..
                    } if id == invocation && !matches!(*kind, "start" | "finished") => {
                        Some(*position)
                    }
                    _ => None,
                }
            })
            .collect::<HashSet<_>>();
        self.positions
            .retain(|_, position| !removed.contains(position));
        for position in removed {
            self.records.remove(&position);
        }
    }

    fn checkpoint(&mut self, checkpoint: &Checkpoint) {
        let keep = self
            .positions
            .iter()
            .filter_map(|((source, part), position)| {
                if source.journal != checkpoint.journal {
                    return Some(*position);
                }
                match part {
                    ActivityPart::Tool {
                        invocation: Some(id),
                        ..
                    } if checkpoint.live.contains(id) => Some(*position),
                    _ => None,
                }
            })
            .collect::<HashSet<_>>();
        self.records.retain(|position, record| {
            keep.contains(position)
                || (checkpoint.journal != Journal::Root
                    && !matches!(record, Record::Observation { .. }))
        });
        self.positions.retain(|_, position| keep.contains(position));
        self.tools.retain(|(source, _), invocation| {
            source.journal != checkpoint.journal || checkpoint.live.contains(invocation)
        });
    }

    fn snapshot(&self) -> Vec<(u64, Record)> {
        self.records
            .iter()
            .map(|(position, record)| (*position, record.clone()))
            .collect()
    }
}

/// `replaced` holds the anchor this record replaced, from which earlier children are recovered.
struct Entry {
    record: Record,
    bytes: usize,
    replaced: Option<(String, Option<ChildAnchor>)>,
}

#[derive(Clone, Debug)]
pub(crate) struct Start {
    pub(crate) root: Arc<Checkpoint>,
    pub(crate) children: Vec<(Arc<ChildVersion>, ChildCut)>,
    pub(crate) activity: Vec<(u64, Record)>,
    pub(crate) next: u64,
}

pub(crate) enum Read {
    Record(u64, Record),
    Reset(u64, Start, Arc<api::ViewState>),
    /// The reader's next record was evicted; it captures a new start.
    Lagged,
    Empty,
    Closed,
}

pub(crate) enum StateRead {
    Changing,
    Superseded,
    /// Read now, valid if this branch is unchanged once read.
    Current(u64),
}

/// Positions are contiguous: the oldest retained record is at `next - records.len()`.
pub(crate) struct ViewLog {
    next: u64,
    records: VecDeque<Entry>,
    /// Counts record sizes, current anchors, and each referenced child version once.
    bytes: usize,
    versions: HashMap<u64, usize>,
    version_ids: u64,
    root: Arc<Checkpoint>,
    activity: Activity,
    children: HashMap<String, ChildAnchor>,
    child_bytes: usize,
    /// Odd while the active branch moves.
    branch: u64,
    request: Option<String>,
    live: HashMap<Journal, BTreeSet<String>>,
    responding: HashSet<Journal>,
    asking: HashSet<String>,
    closed: bool,
}

impl std::fmt::Debug for ViewLog {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ViewLog")
            .field("next", &self.next)
            .field("records", &self.records.len())
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl Default for ViewLog {
    fn default() -> Self {
        Self {
            next: 1,
            records: VecDeque::new(),
            bytes: 0,
            versions: HashMap::new(),
            version_ids: 0,
            root: Arc::new(Checkpoint {
                journal: Journal::Root,
                leaf: None,
                live: Vec::new(),
            }),
            activity: Activity::default(),
            children: HashMap::new(),
            child_bytes: 0,
            branch: 0,
            request: None,
            live: HashMap::new(),
            responding: HashSet::new(),
            asking: HashSet::new(),
            closed: false,
        }
    }
}

impl ViewLog {
    fn first(&self) -> u64 {
        self.next - self.records.len() as u64
    }

    fn push(
        &mut self,
        record: Record,
        bytes: usize,
        replaced: Option<(String, Option<ChildAnchor>)>,
    ) {
        if matches!(record, Record::Display(_) | Record::Completed(_)) {
            self.activity.records.insert(self.next, record.clone());
        }
        if !matches!(record, Record::Observation { .. } | Record::Display(_)) {
            self.branch += 2;
        }
        self.next += 1;
        if let Record::Child { version, .. } = &record {
            self.retain(version);
        }
        let bytes = bytes
            + replaced.as_ref().map_or(0, |(handle, anchor)| {
                anchor
                    .as_ref()
                    .map_or(handle.len(), |anchor| anchor.bytes(handle))
            });
        self.bytes += bytes;
        self.records.push_back(Entry {
            record,
            bytes,
            replaced,
        });
        // A record too large to retain evicts everything, itself included, so its readers restart.
        while self.records.len() > MAX_RECORDS || self.bytes > MAX_BYTES {
            let Some(entry) = self.records.pop_front() else {
                break;
            };
            self.bytes -= entry.bytes;
            if let Record::Child { version, .. } = &entry.record {
                self.release(version);
            }
            if let Some((_, Some(anchor))) = &entry.replaced
                && let Some(version) = &anchor.version
            {
                self.release(version);
            }
        }
    }

    fn retain(&mut self, version: &ChildVersion) {
        let references = self.versions.entry(version.id).or_insert(0);
        if *references == 0 {
            self.bytes += version.bytes;
        }
        *references += 1;
    }

    fn release(&mut self, version: &ChildVersion) {
        let references = self
            .versions
            .get_mut(&version.id)
            .expect("a released child version is retained");
        *references -= 1;
        if *references == 0 {
            self.versions.remove(&version.id);
            self.bytes -= version.bytes;
        }
    }

    /// The returned anchor keeps its version reference, which its replacing record takes over.
    fn install(&mut self, handle: &str, anchor: ChildAnchor) -> Option<ChildAnchor> {
        if let Some(version) = &anchor.version {
            self.retain(version);
        }
        let size = anchor.bytes(handle);
        self.bytes += size;
        self.child_bytes += size + anchor.version.as_ref().map_or(0, |version| version.bytes);
        let previous = self.children.insert(handle.to_owned(), anchor)?;
        let size = previous.bytes(handle);
        self.bytes -= size;
        self.child_bytes -= size + previous.version.as_ref().map_or(0, |version| version.bytes);
        Some(previous)
    }

    /// Whole if current children still fit their share of the bound with it, else a header naming its encoded size.
    fn version(&mut self, view: &ChildView, cut: &ChildCut) -> Arc<ChildVersion> {
        let handle = &view.snapshot.id;
        let mut info = child_info(view);
        info.cut = cut.to_wit(handle);
        let encoded = encoded_len(&info);
        let replaced = self.children.get(handle).map_or(0, |anchor| {
            anchor.bytes(handle) + anchor.version.as_ref().map_or(0, |version| version.bytes)
        });
        let anchor = RECORD_BYTES + handle.len() + cut.bytes();
        info.cut = None;
        let details =
            if self.child_bytes - replaced + anchor + RECORD_BYTES + encoded <= MAX_CHILD_BYTES {
                api::ViewChild::Child(info)
            } else {
                api::ViewChild::Oversized(api::ChildHeader {
                    handle: info.handle,
                    attempt: info.attempt,
                    status: info.status,
                    completion_pending: info.completion_pending,
                    cut: None,
                    bytes: encoded as u64,
                })
            };
        self.version_ids += 1;
        Arc::new(ChildVersion {
            id: self.version_ids,
            bytes: RECORD_BYTES + encoded_len(&details),
            details,
        })
    }

    #[cfg(test)]
    pub(super) const fn head(&self) -> u64 {
        self.next
    }

    #[cfg(test)]
    pub(super) const fn accounted(&self) -> usize {
        self.bytes
    }

    #[cfg(test)]
    pub(super) fn retained_payload(&self) -> usize {
        fn count(
            versions: &mut HashMap<*const ChildVersion, usize>,
            version: &Arc<ChildVersion>,
            cut: &ChildCut,
        ) {
            versions
                .entry(Arc::as_ptr(version))
                .or_insert_with(|| encoded_len(&version.to_wit(cut)));
        }
        let mut versions = HashMap::new();
        for anchor in self.children.values() {
            if let Some(version) = &anchor.version {
                count(&mut versions, version, &anchor.cut);
            }
        }
        let mut records = 0;
        for entry in &self.records {
            if let Some((_, Some(anchor))) = &entry.replaced
                && let Some(version) = &anchor.version
            {
                count(&mut versions, version, &anchor.cut);
            }
            records += match &entry.record {
                Record::Observation { observation, .. } => encoded_len(&observation.event),
                Record::Display(text) => text.len(),
                Record::Completed(completion) => {
                    completion.request_id.len()
                        + completion.stop_reason.len()
                        + completion.error.as_ref().map_or(0, String::len)
                }
                Record::Child { version, cut } => {
                    count(&mut versions, version, cut);
                    0
                }
                Record::Reset {
                    state, activity, ..
                } => {
                    encoded_len(state.as_ref())
                        + activity
                            .iter()
                            .map(|(_, record)| match record {
                                Record::Observation { observation, .. } => {
                                    encoded_len(&observation.event)
                                }
                                Record::Display(text) => text.len(),
                                Record::Completed(completion) => {
                                    completion.request_id.len()
                                        + completion.stop_reason.len()
                                        + completion.error.as_ref().map_or(0, String::len)
                                }
                                _ => unreachable!("snapshot activity excludes boundaries"),
                            })
                            .sum::<usize>()
                }
                Record::Checkpoint(_) | Record::State => 0,
            };
        }
        records + versions.values().sum::<usize>()
    }

    pub(super) fn begin_request(&mut self, id: &str) {
        self.request = Some(id.to_owned());
        self.branch += 2;
    }

    pub(super) fn end_request(&mut self) {
        self.request = None;
        self.branch += 2;
    }

    pub(super) fn close(&mut self) {
        self.closed = true;
    }

    pub(super) const fn is_closed(&self) -> bool {
        self.closed
    }

    /// An agent commits a response before running its tools, so a message commit is the journal's cut.
    pub(super) fn observe(&mut self, observation: &SessionObservation, session_id: &str) {
        let source = &observation.source;
        let journal = if source.parent_agent_id.as_deref() == Some(session_id) {
            Journal::Child(source.agent_id.clone())
        } else if source.session_id == session_id {
            Journal::Root
        } else {
            return;
        };
        let own_agent = match &journal {
            Journal::Root => source.agent_id == session_id,
            Journal::Child(_) => true,
        };
        match &observation.event {
            SessionEvent::Run(RunEvent::MessageCommitted { entry_id }) => {
                if own_agent {
                    self.responding.remove(&journal);
                    self.push_checkpoint(journal, Some(entry_id.clone()));
                }
                return;
            }
            SessionEvent::Turn(TurnEvent::ModelResponseStarted { .. }) if own_agent => {
                self.responding.insert(journal.clone());
            }
            SessionEvent::Run(
                RunEvent::ExecutionFinished(_) | RunEvent::Error { .. } | RunEvent::Complete(_),
            ) if own_agent => {
                self.responding.remove(&journal);
            }
            SessionEvent::Tool(ToolEvent::Started { invocation_id, .. }) => {
                self.live
                    .entry(journal.clone())
                    .or_default()
                    .insert(invocation_id.clone());
            }
            SessionEvent::Tool(ToolEvent::Finished(tool)) => {
                if let Some(live) = self.live.get_mut(&journal) {
                    live.remove(&tool.invocation_id);
                }
            }
            _ => {}
        }
        let (request, attempt) = match &journal {
            Journal::Root => (
                source
                    .command_invocation
                    .as_deref()
                    .map(str::to_owned)
                    .or_else(|| self.request.clone()),
                None,
            ),
            Journal::Child(handle) => (
                None,
                self.children
                    .get(handle)
                    .and_then(|child| child.version.as_ref())
                    .map(|version| version.attempt()),
            ),
        };
        // Pending questions and approvals are state: readers that skip this observation must still learn them.
        let pending_changed = match &observation.event {
            SessionEvent::Tool(ToolEvent::UserRequestReady { tool_call_id, .. }) => {
                self.asking.insert(tool_call_id.clone());
                true
            }
            SessionEvent::Tool(ToolEvent::Finished(tool)) => self.asking.remove(&tool.id),
            SessionEvent::Tool(
                ToolEvent::ApprovalRequested { .. } | ToolEvent::ApprovalSettled { .. },
            ) => true,
            _ => false,
        };
        let bytes = observation_bytes(observation);
        let record = Record::Observation {
            observation: Arc::new(observation.clone()),
            request,
            attempt,
        };
        self.activity.observe(self.next, journal.clone(), &record);
        self.push(record, bytes, None);
        // Goal changes flush before these events; InputAccepted may precede initial goal persistence.
        let goal_boundary = matches!(journal, Journal::Root)
            && own_agent
            && match &observation.event {
                SessionEvent::Run(RunEvent::ExecutionStarted(_))
                | SessionEvent::Turn(
                    TurnEvent::Started { .. } | TurnEvent::ModelResponseStarted { .. },
                ) => true,
                SessionEvent::Tool(ToolEvent::Finished(tool)) => matches!(
                    tool.name.as_str(),
                    mimir_tools::tool_names::UPDATE_GOAL
                        | mimir_tools::tool_names::FINISH_GOAL
                        | mimir_tools::tool_names::UPDATE_STATUS
                ),
                _ => false,
            };
        if pending_changed || goal_boundary {
            self.state();
        }
    }

    /// A cut taken while the agent streams would drop its unsaved response from readers.
    pub(super) fn committed(&mut self, journal: Journal, target: &SessionLeafTarget) {
        if !self.responding.contains(&journal) {
            self.push_checkpoint(journal, leaf(target));
        }
    }

    pub(super) fn settled(&mut self, target: &SessionLeafTarget) {
        self.responding.remove(&Journal::Root);
        self.push_checkpoint(Journal::Root, leaf(target));
    }

    fn push_checkpoint(&mut self, journal: Journal, leaf: Option<String>) {
        let checkpoint = Arc::new(Checkpoint {
            live: self
                .live
                .get(&journal)
                .map(|live| live.iter().cloned().collect())
                .unwrap_or_default(),
            journal,
            leaf,
        });
        let replaced = match &checkpoint.journal {
            Journal::Root => {
                if *checkpoint == *self.root {
                    return;
                }
                self.root = checkpoint.clone();
                None
            }
            Journal::Child(handle) => {
                let anchor = self.children.get(handle).map_or_else(
                    || ChildAnchor {
                        order: self.children.len(),
                        version: None,
                        cut: ChildCut::Saved(None),
                    },
                    Clone::clone,
                );
                let replaced = self.install(
                    handle,
                    ChildAnchor {
                        cut: ChildCut::Saved(checkpoint.leaf.clone()),
                        ..anchor
                    },
                );
                Some((handle.clone(), replaced))
            }
        };
        self.activity.checkpoint(&checkpoint);
        let bytes = checkpoint_bytes(&checkpoint);
        self.push(Record::Checkpoint(checkpoint), bytes, replaced);
    }

    /// Readers read no state until the branch change ends.
    pub(super) fn change_branch(&mut self) {
        assert!(!self.changing(), "one branch change at a time");
        self.branch += 1;
    }

    pub(super) fn keep_branch(&mut self) {
        assert!(self.changing(), "only a branch change ends");
        self.branch += 1;
        self.state();
    }

    pub(super) fn reset(&mut self, target: &SessionLeafTarget, state: api::ViewState) {
        assert!(self.changing(), "a reset ends a branch change");
        self.branch += 1;
        self.responding.remove(&Journal::Root);
        let root = Arc::new(Checkpoint {
            journal: Journal::Root,
            leaf: leaf(target),
            live: Vec::new(),
        });
        self.root = root.clone();
        self.live.remove(&Journal::Root);
        self.activity.checkpoint(&root);
        let activity = Arc::new(self.activity.snapshot());
        let bytes = checkpoint_bytes(&root) + encoded_len(&state) + activity_bytes(&activity);
        self.push(
            Record::Reset {
                root,
                state: Arc::new(state),
                activity,
            },
            bytes,
            None,
        );
    }

    const fn changing(&self) -> bool {
        self.branch % 2 == 1
    }

    pub(super) fn state(&mut self) {
        self.push(Record::State, RECORD_BYTES, None);
    }

    pub(super) fn child(&mut self, view: &ChildView) {
        let handle = view.snapshot.id.clone();
        let (order, cut) = self.children.get(&handle).map_or_else(
            || (self.children.len(), ChildCut::Saved(None)),
            |anchor| (anchor.order, anchor.cut.clone()),
        );
        let version = self.version(view, &cut);
        let replaced = self.install(
            &handle,
            ChildAnchor {
                order,
                version: Some(version.clone()),
                cut: cut.clone(),
            },
        );
        let bytes = RECORD_BYTES + cut.bytes();
        self.push(
            Record::Child { version, cut },
            bytes,
            Some((handle, replaced)),
        );
    }

    /// A change already reported for the child is newer and wins.
    pub(super) fn seed_child(&mut self, view: &ChildView, cut: ChildCut) {
        let handle = &view.snapshot.id;
        if self.children.contains_key(handle) {
            return;
        }
        let version = self.version(view, &cut);
        let order = self.children.len();
        let replaced = self.install(
            handle,
            ChildAnchor {
                order,
                version: Some(version),
                cut,
            },
        );
        debug_assert!(replaced.is_none(), "a seeded child is new");
    }

    pub(super) fn display(&mut self, text: String) {
        let bytes = RECORD_BYTES + text.len();
        self.push(Record::Display(text), bytes, None);
    }

    pub(super) fn completed(&mut self, completion: api::Completion) {
        let bytes = RECORD_BYTES
            + completion.request_id.len()
            + completion.stop_reason.len()
            + completion.error.as_ref().map_or(0, String::len);
        self.push(Record::Completed(completion), bytes, None);
    }

    /// A lag reset replaces the entire projection rather than replaying a partial prefix.
    pub(super) fn capture(&self, delivered: Option<u64>) -> Option<(Start, u64)> {
        debug_assert!(delivered.is_none_or(|position| position < self.next));
        if self.changing() {
            return None;
        }
        Some((
            Start {
                root: self.root.clone(),
                children: listed(self.children.clone()),
                activity: self.activity.snapshot(),
                next: self.next,
            },
            self.branch,
        ))
    }

    /// Token deltas do not invalidate an activity snapshot already taken.
    pub(super) const fn unchanged(&self, branch: u64) -> bool {
        self.branch == branch
    }

    fn children_at(&self, position: u64) -> Vec<(Arc<ChildVersion>, ChildCut)> {
        let after = usize::try_from(position + 1 - self.first())
            .expect("records after a start position are retained");
        let mut children = self.children.clone();
        for entry in self.records.iter().skip(after).rev() {
            if let Some((handle, replaced)) = &entry.replaced {
                match replaced {
                    Some(anchor) => {
                        children.insert(handle.clone(), anchor.clone());
                    }
                    None => {
                        children.remove(handle);
                    }
                }
            }
        }
        listed(children)
    }

    pub(super) fn read(&self, next: u64) -> Read {
        let first = self.first();
        if next < first {
            return Read::Lagged;
        }
        let index = usize::try_from(next - first).expect("a cursor stays within the suffix");
        match self.records.get(index).map(|entry| &entry.record) {
            Some(Record::Reset {
                root,
                state,
                activity,
            }) => Read::Reset(
                next,
                Start {
                    root: root.clone(),
                    children: self.children_at(next),
                    activity: activity.as_ref().clone(),
                    next: next + 1,
                },
                state.clone(),
            ),
            Some(record) => Read::Record(next, record.clone()),
            None if self.closed => Read::Closed,
            None => Read::Empty,
        }
    }

    pub(super) fn state_read(&self, position: u64) -> StateRead {
        if position < self.first() {
            return StateRead::Superseded;
        }
        if self.changing() {
            return StateRead::Changing;
        }
        let after =
            usize::try_from((position + 1).saturating_sub(self.first())).unwrap_or(usize::MAX);
        if self
            .records
            .iter()
            .skip(after)
            .any(|entry| matches!(entry.record, Record::State | Record::Reset { .. }))
        {
            StateRead::Superseded
        } else {
            StateRead::Current(self.branch)
        }
    }
}

fn listed(children: HashMap<String, ChildAnchor>) -> Vec<(Arc<ChildVersion>, ChildCut)> {
    let mut children = children
        .into_values()
        .filter_map(|anchor| Some((anchor.order, anchor.version?, anchor.cut)))
        .collect::<Vec<_>>();
    children.sort_by_key(|(order, ..)| *order);
    children
        .into_iter()
        .map(|(_, version, cut)| (version, cut))
        .collect()
}

fn leaf(target: &SessionLeafTarget) -> Option<String> {
    match target {
        SessionLeafTarget::Entry(id) => Some(id.clone()),
        SessionLeafTarget::Root => None,
        SessionLeafTarget::Default => unreachable!("delivery cuts are exact"),
    }
}

/// A value that cannot be encoded counts as too large to retain.
fn encoded_len(value: &impl serde::Serialize) -> usize {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
            self.0 += buffer.len();
            Ok(buffer.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    serde_json::to_writer(&mut count, value).map_or(MAX_BYTES + 1, |()| count.0)
}

fn observation_bytes(observation: &SessionObservation) -> usize {
    let source = &observation.source;
    RECORD_BYTES
        + encoded_len(&observation.event)
        + source.session_id.len()
        + source.run_id.len()
        + source.agent_id.len()
        + source.parent_agent_id.as_ref().map_or(0, String::len)
        + source.command_invocation.as_ref().map_or(0, |id| id.len())
        + source.tool_call_id.as_ref().map_or(0, String::len)
}

fn activity_bytes(activity: &[(u64, Record)]) -> usize {
    activity
        .iter()
        .map(|(_, record)| match record {
            Record::Observation { observation, .. } => observation_bytes(observation),
            Record::Display(text) => RECORD_BYTES + text.len(),
            Record::Completed(completion) => {
                RECORD_BYTES
                    + completion.request_id.len()
                    + completion.stop_reason.len()
                    + completion.error.as_ref().map_or(0, String::len)
            }
            _ => unreachable!("snapshot activity excludes boundaries"),
        })
        .sum()
}

fn checkpoint_bytes(checkpoint: &Checkpoint) -> usize {
    RECORD_BYTES
        + checkpoint.leaf.as_ref().map_or(0, String::len)
        + checkpoint.live.iter().map(String::len).sum::<usize>()
}

impl Checkpoint {
    pub(crate) fn to_wit(&self) -> api::ViewCheckpoint {
        api::ViewCheckpoint {
            cut: api::JournalCut {
                journal: match &self.journal {
                    Journal::Root => api::JournalRef::Root,
                    Journal::Child(handle) => api::JournalRef::Child(handle.clone()),
                },
                leaf: self.leaf.clone(),
            },
            live_invocations: self.live.clone(),
        }
    }
}

fn view_start(
    start: &Start,
    state: api::ViewState,
    lifecycle_only: bool,
) -> Result<api::ViewStart, SessionError> {
    let mut activity = Vec::with_capacity(start.activity.len());
    for (position, record) in &start.activity {
        let item = match record {
            Record::Observation {
                observation,
                request,
                attempt,
            } => {
                let Some(observation) =
                    view_observation(observation, request.clone(), *attempt, lifecycle_only)?
                else {
                    continue;
                };
                api::ViewActivityItem::Observation(observation)
            }
            Record::Display(text) => api::ViewActivityItem::Display(text.clone()),
            Record::Completed(completion) => api::ViewActivityItem::Completed(completion.clone()),
            _ => unreachable!("snapshot activity excludes journal and state boundaries"),
        };
        activity.push(api::ViewActivity {
            position: *position,
            item,
        });
    }
    Ok(api::ViewStart {
        state,
        children: start
            .children
            .iter()
            .map(|(version, cut)| version.to_wit(cut))
            .collect(),
        root: start.root.to_wit(),
        activity,
    })
}

fn view_observation(
    observation: &SessionObservation,
    request_id: Option<String>,
    child_attempt: Option<u32>,
    lifecycle_only: bool,
) -> Result<Option<api::ViewObservation>, SessionError> {
    if lifecycle_only && !lifecycle_observation(&observation.event) {
        return Ok(None);
    }
    let Some(guest) = crate::runtime::host::observation::guest_observation(observation)
        .map_err(SessionError::Failed)?
    else {
        return Ok(None);
    };
    let answer = match &observation.event {
        SessionEvent::Tool(ToolEvent::Finished(tool)) => {
            super::plugin::accepted_answer(&tool.name, &tool.details)
        }
        _ => None,
    };
    Ok(Some(api::ViewObservation {
        request_id,
        child_attempt,
        observation: guest,
        answer,
    }))
}

/// Holding it does not keep the session alive.
pub(crate) struct PublicView {
    reader: super::delivery::ViewReader,
    controller: Weak<SessionController>,
    lifecycle_only: bool,
    delivered: Option<u64>,
    restart: bool,
}

impl PublicView {
    pub(super) fn new(
        reader: super::delivery::ViewReader,
        controller: Weak<SessionController>,
        detail: api::ViewDetail,
    ) -> Self {
        Self {
            reader,
            controller,
            lifecycle_only: detail == api::ViewDetail::Lifecycle,
            delivered: None,
            restart: true,
        }
    }

    async fn start(&mut self, controller: &SessionController) -> Option<api::ViewEvent> {
        loop {
            let (start, branch) = self.reader.capture(self.delivered).await?;
            let state = match controller.view_state().await {
                Ok(state) => state,
                Err(error) => {
                    tracing::warn!(error = %error.message(), "session view state is unreadable");
                    return None;
                }
            };
            if !self.reader.unchanged(branch) {
                continue;
            }
            let position = start.next - 1;
            let restarted = self.delivered.replace(position).is_some();
            self.restart = false;
            let start = match view_start(&start, state, self.lifecycle_only) {
                Ok(start) => start,
                Err(error) => {
                    tracing::warn!(error = %error.message(), "session view activity is unreadable");
                    return None;
                }
            };
            return Some(api::ViewEvent {
                position,
                item: if restarted {
                    api::ViewItem::Reset(start)
                } else {
                    api::ViewItem::Start(start)
                },
            });
        }
    }

    /// State is never read while the branch moves, and is read again if the branch moved during the read.
    async fn state(
        &self,
        controller: &SessionController,
        position: u64,
    ) -> Result<Option<api::ViewState>, SessionError> {
        loop {
            let Some(branch) = self.reader.state_branch(position).await else {
                return Ok(None);
            };
            let state = controller.view_state().await?;
            if self.reader.unchanged(branch) {
                return Ok(Some(state));
            }
        }
    }

    async fn item(
        &mut self,
        controller: &SessionController,
        position: u64,
        record: Record,
    ) -> Result<Option<api::ViewItem>, SessionError> {
        Ok(Some(match record {
            Record::Observation {
                observation,
                request,
                attempt,
            } => {
                let Some(observation) =
                    view_observation(&observation, request, attempt, self.lifecycle_only)?
                else {
                    return Ok(None);
                };
                api::ViewItem::Observation(observation)
            }
            Record::Display(text) => api::ViewItem::Display(text),
            Record::Checkpoint(checkpoint) => api::ViewItem::Checkpoint(checkpoint.to_wit()),
            Record::State => match self.state(controller, position).await? {
                Some(state) => api::ViewItem::State(state),
                None => return Ok(None),
            },
            Record::Child { version, cut } => api::ViewItem::Child(version.to_wit(&cut)),
            Record::Completed(completion) => api::ViewItem::Completed(completion),
            Record::Reset { .. } => unreachable!("resets are read as starts"),
        }))
    }
}

#[async_trait]
impl SessionView for PublicView {
    async fn next(&mut self) -> Option<api::ViewEvent> {
        loop {
            let controller = self.controller.upgrade()?;
            if controller.is_retiring() {
                return None;
            }
            if self.restart {
                return self.start(&controller).await;
            }
            drop(controller);
            let (position, record) = match self.reader.read().await {
                Read::Record(position, record) => (position, record),
                Read::Reset(position, start, state) => {
                    self.delivered = Some(position);
                    let start = match view_start(
                        &start,
                        state.as_ref().clone(),
                        self.lifecycle_only,
                    ) {
                        Ok(start) => start,
                        Err(error) => {
                            tracing::warn!(error = %error.message(), "session view activity is unreadable");
                            return None;
                        }
                    };
                    return Some(api::ViewEvent {
                        position,
                        item: api::ViewItem::Reset(start),
                    });
                }
                Read::Lagged => {
                    self.restart = true;
                    continue;
                }
                Read::Closed => return None,
                Read::Empty => unreachable!("the reader waits for records"),
            };
            let controller = self.controller.upgrade()?;
            match self.item(&controller, position, record).await {
                Ok(Some(item)) => {
                    self.delivered = Some(position);
                    return Some(api::ViewEvent { position, item });
                }
                Ok(None) => {}
                Err(error) => {
                    tracing::warn!(error = %error.message(), "session view state is unreadable");
                    return None;
                }
            }
        }
    }
}

fn lifecycle_observation(event: &SessionEvent) -> bool {
    matches!(
        event,
        SessionEvent::Turn(
            TurnEvent::InputAccepted { .. }
                | TurnEvent::SteeringApplied { .. }
                | TurnEvent::Started { .. }
                | TurnEvent::Completed { .. }
                | TurnEvent::ModelRequestStarted { .. }
        ) | SessionEvent::Tool(
            ToolEvent::Started { .. }
                | ToolEvent::CompletionStatus { .. }
                | ToolEvent::UserRequestReady { .. }
                | ToolEvent::ApprovalRequested { .. }
                | ToolEvent::ApprovalSettled { .. }
        ) | SessionEvent::Context(mimir_agent::events::ContextEvent::TokenWarning { .. })
            | SessionEvent::Run(
                RunEvent::Status(_) | RunEvent::ModelRetryScheduled(_) | RunEvent::Error { .. }
            )
    )
}

impl SessionController {
    pub(crate) fn open_view(
        self: &Arc<Self>,
        detail: api::ViewDetail,
    ) -> Result<Box<dyn SessionView>, SessionError> {
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()
            .map_err(|_| SessionError::Closed)?;
        Ok(Box::new(PublicView::new(
            self.updates.open_view(),
            Arc::downgrade(self),
            detail,
        )))
    }

    /// Reads saved requests without flushing or otherwise writing the journal.
    pub(crate) async fn view_state(&self) -> Result<api::ViewState, SessionError> {
        let state = self
            .memory
            .control_state(&self.session_id)
            .await
            .map_err(|error| {
                SessionError::Failed(format!("failed to read session state: {error}"))
            })?;
        Ok(super::plugin::view_state(self, &state))
    }

    pub(crate) async fn view_children(&self) -> Result<Vec<api::ChildInfo>, SessionError> {
        let mut children = Vec::new();
        for child in self.subagents().children() {
            let leaf = self.child_leaf(&child.snapshot.id).await?;
            let mut info = child_info(&child);
            info.cut = ChildCut::Saved(leaf).to_wit(&child.snapshot.id);
            children.push(info);
        }
        Ok(children)
    }

    /// Must run before the first root cut is published, while nothing can run.
    pub(crate) async fn seed_view_children(&self) {
        let seeds = self.subagents().children().into_iter().map(|child| async {
            let leaf = self.child_leaf(&child.snapshot.id).await;
            (child, leaf)
        });
        for (child, leaf) in futures::future::join_all(seeds).await {
            let cut = leaf.map_or_else(
                |error| {
                    tracing::warn!(
                        child = %child.snapshot.id,
                        error = %error.message(),
                        "child journal is unreadable"
                    );
                    ChildCut::Unreadable
                },
                ChildCut::Saved,
            );
            self.updates.seed_child(&child, cut);
        }
    }

    async fn child_leaf(&self, handle: &str) -> Result<Option<String>, SessionError> {
        match self
            .child_journals()
            .active_leaf_target(handle)
            .await
            .map_err(|error| {
                SessionError::Failed(format!("failed to read child journal: {error}"))
            })? {
            SessionLeafTarget::Entry(id) => Ok(Some(id)),
            SessionLeafTarget::Root | SessionLeafTarget::Default => Ok(None),
        }
    }

    /// A separate store, so a read never shares the child writer's cache.
    pub(crate) fn child_journals(&self) -> mimir_memory::JsonlSessionStore {
        mimir_memory::JsonlSessionStore::with_cwd(&self.child_journal_dir, &self.cwd)
    }
}

fn child_info(child: &ChildView) -> api::ChildInfo {
    use crate::agent::guest_presentation_codec::{status_to_wit, subagent_to_wit};
    let snapshot = &child.snapshot;
    api::ChildInfo {
        cut: None,
        presentation: subagent_to_wit(&snapshot.presentation()),
        activity: (!snapshot.activity.is_empty()).then(|| snapshot.activity.clone()),
        handle: snapshot.id.clone(),
        attempt: snapshot.attempt,
        profile: snapshot.agent.clone(),
        description: snapshot.description.clone(),
        model: snapshot.model.clone(),
        status: status_to_wit(snapshot.status),
        background: snapshot.background,
        spawned_by: snapshot.parent_invocation_id.clone(),
        completion_pending: child.completion_pending,
        can_modify_workspace: child.can_modify_workspace,
        ended_by: child.ended_by.as_ref().map(|end| match end {
            ChildEnd::Stopped(SubagentStopSource::User) => api::ChildEnd::User,
            ChildEnd::Stopped(SubagentStopSource::Parent) => api::ChildEnd::Parent,
            ChildEnd::Stopped(SubagentStopSource::Conversation) => api::ChildEnd::Conversation,
            ChildEnd::Stopped(SubagentStopSource::Goal) => api::ChildEnd::Goal,
            ChildEnd::Failed(error) => api::ChildEnd::Failure(error.clone()),
            ChildEnd::Deadline => api::ChildEnd::Deadline,
            ChildEnd::Restart => api::ChildEnd::Restart,
        }),
    }
}

#[cfg(test)]
#[path = "view_tests.rs"]
mod tests;
