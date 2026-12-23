//! Issue #1160: `debug(msgs)` must print each *message* to stderr and pass the
//! input through exactly once, i.e. `def debug(msgs): (msgs | debug | empty), .;`.
//!
//! `regression.test` / `corpus.test` compare stdout only, so the stderr side is
//! pinned here, for the default routing and both forced execution modes.

use std::process::{Command, Stdio};

#[path = "common/stdin_feed.rs"]
mod stdin_feed;

const MODES: [Option<&str>; 4] = [
    None,
    Some("JQJIT_FORCE_INTERPRETER"),
    Some("JQJIT_FORCE_CRANELIFT"),
    Some("JQJIT_FORCE_JITOP_INTERP"),
];

fn check(filter: &str, stderr: &str, stdout: &str) {
    for mode in MODES {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_jq-jit"));
        cmd.args(["-c", filter])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(var) = mode {
            cmd.env(var, "1");
        }
        let mut child = cmd.spawn().expect("failed to spawn jq-jit");
        stdin_feed::feed_stdin(&mut child, b"{\"a\":7}\n");
        let out = child.wait_with_output().expect("wait failed");
        assert_eq!(String::from_utf8_lossy(&out.stderr), stderr, "stderr of `{filter}` ({mode:?})");
        assert_eq!(String::from_utf8_lossy(&out.stdout), stdout, "stdout of `{filter}` ({mode:?})");
    }
}

#[test]
fn prints_the_message_not_the_input() {
    check("debug", "[\"DEBUG:\",{\"a\":7}]\n", "{\"a\":7}\n");
    check("debug(\"m\")", "[\"DEBUG:\",\"m\"]\n", "{\"a\":7}\n");
    check("debug(1)", "[\"DEBUG:\",1]\n", "{\"a\":7}\n");
    check("debug(.a)", "[\"DEBUG:\",7]\n", "{\"a\":7}\n");
    check("debug(\"v=\\(.a)\")", "[\"DEBUG:\",\"v=7\"]\n", "{\"a\":7}\n");
    check("[.a | debug(\"m\")]", "[\"DEBUG:\",\"m\"]\n", "[7]\n");
    check(".a |= debug(\"m\")", "[\"DEBUG:\",\"m\"]\n", "{\"a\":7}\n");
}

#[test]
fn passes_the_input_through_once_per_call() {
    let two = "[\"DEBUG:\",\"a\"]\n[\"DEBUG:\",\"b\"]\n";
    check("debug(\"a\",\"b\")", two, "{\"a\":7}\n");
    check("[limit(1; debug(\"a\",\"b\"))]", two, "[{\"a\":7}]\n");
    check("path(.a | debug(\"a\",\"b\"))", two, "[\"a\"]\n");
    check("debug(empty)", "", "{\"a\":7}\n");
}
