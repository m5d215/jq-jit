//! Write a test's input to a spawned `jq-jit` child's stdin and close it.
//!
//! A child that exits before reading stdin — a compile error (exit 3), a
//! usage error, `halt`, or a filter that never calls `input` — closes the
//! read end of the pipe. Whether our write lands before that happens is a
//! scheduling race that a loaded CI runner can lose, and the resulting
//! `EPIPE` is an expected outcome, not a test failure: the assertions on exit
//! code and output decide. Any other write error still panics.
//!
//! This file is included with `#[path = "common/stdin_feed.rs"] mod
//! stdin_feed;` rather than through `mod common;` so the many small
//! single-purpose test binaries don't have to compile the proptest-heavy
//! helpers alongside it.

use std::io::{ErrorKind, Write};
use std::process::Child;

/// Write `input` to `child`'s piped stdin, then drop the handle so the child
/// sees EOF. A broken pipe (child already exited) is ignored.
pub fn feed_stdin(child: &mut Child, input: impl AsRef<[u8]>) {
    let mut stdin = child.stdin.take().expect("stdin was not piped");
    match stdin.write_all(input.as_ref()) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::BrokenPipe => {}
        Err(e) => panic!("failed to write jq-jit stdin: {e}"),
    }
    drop(stdin);
}
