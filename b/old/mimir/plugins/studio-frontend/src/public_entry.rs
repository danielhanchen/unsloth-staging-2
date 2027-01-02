// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::protocol::Error;
use futures::{
    StreamExt,
    future::{AbortHandle, Abortable, LocalBoxFuture},
    lock::Mutex,
    stream::LocalBoxStream,
};
use mimir_plugin_sdk::raw::session_control as api;
use serde_json::{Value, json};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
};

pub struct ContentOwner {
    pub conversation: String,
    active: Cell<bool>,
}

impl ContentOwner {
    pub fn new(conversation: String) -> Self {
        Self {
            conversation,
            active: Cell::new(true),
        }
    }

    fn check(&self) -> Result<(), Error> {
        if self.active.get() {
            Ok(())
        } else {
            Err(closed())
        }
    }
}

fn closed() -> Error {
    Error::new("closed", "Entry content has closed.")
}

struct Content {
    reader: Option<LocalBoxStream<'static, String>>,
    completion: Option<LocalBoxFuture<'static, Result<(), Error>>>,
    buffer: String,
    offset: u64,
}

struct PublicEntry {
    owner: Rc<ContentOwner>,
    identity: Value,
    abort: AbortHandle,
    content: Mutex<Content>,
}

impl PublicEntry {
    fn cancel(&self) {
        self.abort.abort();
        if let Some(mut content) = self.content.try_lock() {
            content.reader.take();
            content.buffer.clear();
        }
    }

    async fn close(&self) -> Result<(), Error> {
        self.cancel();
        let mut content = self.content.lock().await;
        content.reader.take();
        content.buffer.clear();
        if let Some(completion) = content.completion.take() {
            match completion.await {
                Err(error) if error.code == "cancelled" || error.code == "closed" => (),
                result => result?,
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct PublicEntries {
    transfers: RefCell<HashMap<String, Rc<PublicEntry>>>,
}

impl PublicEntries {
    pub fn close(&self, owner: &Rc<ContentOwner>) {
        owner.active.set(false);
        for transfer in self.transfers.borrow().values() {
            if Rc::ptr_eq(&transfer.owner, owner) {
                transfer.cancel();
            }
        }
    }

    pub fn open(
        &self,
        owner: Rc<ContentOwner>,
        transfer_id: String,
        cut: &api::JournalCut,
        entry_id: &str,
        reader: LocalBoxStream<'static, String>,
        completion: LocalBoxFuture<'static, Result<(), Error>>,
    ) -> Result<Value, Error> {
        owner.check()?;
        let mut transfers = self.transfers.borrow_mut();
        if transfers.contains_key(&transfer_id) {
            return Err(Error::invalid());
        }
        let identity = json!({"transfer_id":transfer_id,"conversation_id":owner.conversation,"cut":cut,"entry_id":entry_id});
        let (abort, registration) = AbortHandle::new_pair();
        transfers.insert(
            transfer_id,
            Rc::new(PublicEntry {
                owner,
                identity: identity.clone(),
                abort,
                content: Mutex::new(Content {
                    reader: Some(Abortable::new(reader, registration).boxed_local()),
                    completion: Some(completion),
                    buffer: String::new(),
                    offset: 0,
                }),
            }),
        );
        Ok(identity)
    }

    pub async fn read(
        &self,
        owner: &Rc<ContentOwner>,
        transfer_id: &str,
        max_bytes: usize,
    ) -> Result<Value, Error> {
        owner.check()?;
        let transfer = self
            .transfers
            .borrow()
            .get(transfer_id)
            .cloned()
            .ok_or_else(closed)?;
        if !Rc::ptr_eq(owner, &transfer.owner) {
            return Err(closed());
        }
        let mut content = transfer.content.lock().await;
        if content.buffer.is_empty()
            && let Some(reader) = content.reader.as_mut()
        {
            content.buffer = reader.next().await.unwrap_or_default();
            if content.buffer.is_empty() {
                content.reader.take();
                if let Some(completion) = content.completion.take() {
                    completion.await?;
                }
            }
        }
        owner.check()?;
        if transfer.abort.is_aborted() {
            return Err(closed());
        }
        let reply = crate::transfer::content_chunk(
            transfer.identity.clone(),
            &content.buffer,
            content.offset,
            content.reader.is_none(),
            max_bytes,
        )?;
        let count = reply["data"].as_str().expect("chunk data").len();
        content.buffer.drain(..count);
        content.offset += count as u64;
        Ok(reply)
    }

    pub async fn release(&self, conversation: &str, transfer_id: &str) -> Result<(), Error> {
        let transfer = self.transfers.borrow().get(transfer_id).cloned();
        if let Some(transfer) = transfer {
            if transfer.owner.conversation != conversation {
                return Err(Error::not_found());
            }
            let result = transfer.close().await;
            let mut transfers = self.transfers.borrow_mut();
            if transfers
                .get(transfer_id)
                .is_some_and(|current| Rc::ptr_eq(current, &transfer))
            {
                transfers.remove(transfer_id);
            }
            result?;
        }
        Ok(())
    }

    pub async fn shutdown(&self) -> Result<(), Error> {
        let transfers = self.transfers.take();
        for transfer in transfers.values() {
            transfer.cancel();
        }
        let mut failure = None;
        for transfer in transfers.into_values() {
            if let Err(error) = transfer.close().await {
                failure = Some(error);
            }
        }
        failure.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::{FutureExt, executor::block_on, stream};

    fn cut(journal: api::JournalRef) -> api::JournalCut {
        api::JournalCut {
            journal,
            leaf: Some("leaf".into()),
        }
    }

    fn open(
        entries: &PublicEntries,
        owner: Rc<ContentOwner>,
        id: &str,
        cut: &api::JournalCut,
        text: &str,
    ) {
        let pieces = text
            .chars()
            .collect::<Vec<_>>()
            .chunks(2048)
            .map(|chars| chars.iter().collect::<String>())
            .collect::<Vec<_>>();
        entries
            .open(
                owner,
                id.into(),
                cut,
                id,
                stream::iter(pieces).boxed_local(),
                async { Ok(()) }.boxed_local(),
            )
            .unwrap();
    }

    #[test]
    fn independent_transfers_preserve_unicode_under_alternating_reads() {
        block_on(async {
            let entries = PublicEntries::default();
            let owner = Rc::new(ContentOwner::new("root".into()));
            let other = Rc::new(ContentOwner::new("other".into()));
            let text = "🦀\"\n\0".repeat(300_000);
            open(
                &entries,
                owner.clone(),
                "a",
                &cut(api::JournalRef::Root),
                &text,
            );
            open(
                &entries,
                owner.clone(),
                "b",
                &cut(api::JournalRef::Child("child".into())),
                &text,
            );
            open(
                &entries,
                other.clone(),
                "c",
                &cut(api::JournalRef::Root),
                &text,
            );
            let mut actual = [String::new(), String::new(), String::new()];
            let mut done = [false; 3];
            while done.iter().any(|done| !done) {
                for (index, (id, owner)) in [("a", &owner), ("b", &owner), ("c", &other)]
                    .into_iter()
                    .enumerate()
                {
                    if done[index] {
                        continue;
                    }
                    let reply = entries.read(owner, id, 1024).await.unwrap();
                    assert_eq!(reply["offset"], actual[index].len());
                    assert!(
                        crate::protocol::encode(
                            &json!({"id":crate::protocol::MAX_REQUEST_ID,"result":reply})
                        )
                        .unwrap()
                        .len()
                            - 4
                            <= 1024
                    );
                    actual[index].push_str(reply["data"].as_str().unwrap());
                    done[index] = reply["done"] == true;
                }
            }
            for actual in actual {
                assert_eq!(actual, text);
            }
            entries.shutdown().await.unwrap();
            assert!(entries.transfers.borrow().is_empty());
        });
    }

    #[test]
    fn close_interrupts_a_pending_read_and_waits_for_native_completion() {
        block_on(async {
            let entries = PublicEntries::default();
            let owner = Rc::new(ContentOwner::new("conversation".into()));
            let (send, completed) = futures::channel::oneshot::channel();
            entries
                .open(
                    owner.clone(),
                    "transfer".into(),
                    &cut(api::JournalRef::Root),
                    "entry",
                    stream::pending().boxed_local(),
                    async {
                        completed.await.unwrap();
                        Ok(())
                    }
                    .boxed_local(),
                )
                .unwrap();
            let read = entries.read(&owner, "transfer", 1024);
            let release = entries.release("conversation", "transfer");
            futures::pin_mut!(read, release);
            assert!(read.as_mut().now_or_never().is_none());
            assert!(release.as_mut().now_or_never().is_none());
            assert!(read.as_mut().now_or_never().is_none());
            send.send(()).unwrap();
            assert_eq!(read.await.unwrap_err().code, "closed");
            release.await.unwrap();
            entries.release("conversation", "transfer").await.unwrap();
            assert!(entries.transfers.borrow().is_empty());
        });
    }

    #[test]
    fn overlapping_release_does_not_remove_a_reused_transfer_identity() {
        block_on(async {
            let entries = PublicEntries::default();
            let owner = Rc::new(ContentOwner::new("conversation".into()));
            let (send, completion) = futures::channel::oneshot::channel();
            entries
                .open(
                    owner.clone(),
                    "transfer".into(),
                    &cut(api::JournalRef::Root),
                    "old",
                    stream::pending().boxed_local(),
                    async {
                        completion.await.unwrap();
                        Ok(())
                    }
                    .boxed_local(),
                )
                .unwrap();
            let first = entries.release("conversation", "transfer");
            let second = entries.release("conversation", "transfer");
            futures::pin_mut!(first, second);
            assert!(first.as_mut().now_or_never().is_none());
            assert!(second.as_mut().now_or_never().is_none());
            send.send(()).unwrap();
            first.await.unwrap();
            open(
                &entries,
                owner.clone(),
                "transfer",
                &cut(api::JournalRef::Root),
                "[1]",
            );
            second.await.unwrap();
            assert_eq!(
                entries.read(&owner, "transfer", 1024).await.unwrap()["data"],
                "[1]"
            );
            entries.shutdown().await.unwrap();
        });
    }

    #[test]
    fn revoked_attachment_does_not_revive_on_reopen() {
        block_on(async {
            let entries = PublicEntries::default();
            let owner = Rc::new(ContentOwner::new("conversation".into()));
            open(
                &entries,
                owner.clone(),
                "old",
                &cut(api::JournalRef::Root),
                "[]",
            );
            entries.close(&owner);
            let reopened = Rc::new(ContentOwner::new("conversation".into()));
            assert_eq!(
                entries.read(&owner, "old", 1024).await.unwrap_err().code,
                "closed"
            );
            assert_eq!(
                entries.read(&reopened, "old", 1024).await.unwrap_err().code,
                "closed"
            );
            open(
                &entries,
                reopened.clone(),
                "new",
                &cut(api::JournalRef::Root),
                "[1]",
            );
            entries.release("conversation", "old").await.unwrap();
            assert_eq!(
                entries.read(&reopened, "new", 1024).await.unwrap()["data"],
                "[1]"
            );
            entries.shutdown().await.unwrap();
        });
    }
}
