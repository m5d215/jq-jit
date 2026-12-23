//! Issue #1161: the raw-byte fast paths copy input bytes to the output, so an
//! escape jq would re-render (`\uXXXX` printables, `\/`, raw DEL) must be
//! canonical before any of them runs. Each filter below routed to a different
//! path that leaked at least one of these. Expected values are jq 1.8.2's.
//!
//! `regression.test` runs `-c` on stdin only; several leaks were specific to
//! pretty output, to non-compact input, or to file input.

use std::process::{Command, Stdio};

#[path = "common/stdin_feed.rs"]
mod stdin_feed;

const COMPACT: &str = "{\"s\":\"\\u3042\",\"n\":1,\"o\":{\"k\\u3042\":\"\\u00e9\\/\"}}\n";
const SPACED: &str = "{ \"s\" : \"\\u3042\" , \"n\" : 1 , \"o\" : { \"k\\u3042\" : \"\\u00e9\\/\" } }\n";

fn run(args: &[&str], input: &str, via_file: bool) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_jq-jit"));
    cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let path = std::env::temp_dir().join(format!(
        "jqjit_1161_{}_{:?}.json",
        std::process::id(),
        std::thread::current().id()
    ));
    if via_file {
        std::fs::write(&path, input).expect("write input");
        cmd.arg(&path);
    }
    let mut child = cmd.spawn().expect("failed to spawn jq-jit");
    stdin_feed::feed_stdin(&mut child, if via_file { b"" } else { input.as_bytes() });
    let out = child.wait_with_output().expect("wait failed");
    if via_file {
        let _ = std::fs::remove_file(&path);
    }
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).expect("utf-8 output")
}

fn check(args: &[&str], input: &str, expected: &str) {
    for via_file in [false, true] {
        assert_eq!(run(args, input, via_file), expected, "{args:?} file={via_file} input={input}");
    }
}

#[test]
fn compact_output() {
    let cases = [
        (".", r#"{"s":"あ","n":1,"o":{"kあ":"é/"}}"#),
        (".o", r#"{"kあ":"é/"}"#),
        (".n = 2", r#"{"s":"あ","n":2,"o":{"kあ":"é/"}}"#),
        (".n += 1", r#"{"s":"あ","n":2,"o":{"kあ":"é/"}}"#),
        (".z = 1", r#"{"s":"あ","n":1,"o":{"kあ":"é/"},"z":1}"#),
        (". + {z: 1}", r#"{"s":"あ","n":1,"o":{"kあ":"é/"},"z":1}"#),
        ("select(.n == 1)", r#"{"s":"あ","n":1,"o":{"kあ":"é/"}}"#),
        ("select(.n > 0) | {s, n}", r#"{"s":"あ","n":1}"#),
        ("{(.s): .n}", r#"{"あ":1}"#),
        ("tojson | fromjson", r#"{"s":"あ","n":1,"o":{"kあ":"é/"}}"#),
        (r#"walk(if type == "number" then . + 1 else . end)"#, r#"{"s":"あ","n":2,"o":{"kあ":"é/"}}"#),
    ];
    for (filter, expected) in cases {
        check(&["-c", filter], COMPACT, &format!("{expected}\n"));
        // `.k = v` copies whitespace nested in sibling values, which is
        // unrelated to escapes; no expected value contains a space.
        for via_file in [false, true] {
            let out = run(&["-c", filter], SPACED, via_file).replace(' ', "");
            assert_eq!(out, format!("{expected}\n"), "{filter} file={via_file} (spaced)");
        }
    }
}

#[test]
fn pretty_output() {
    for input in [COMPACT, SPACED] {
        check(&["."], input, "{\n  \"s\": \"あ\",\n  \"n\": 1,\n  \"o\": {\n    \"kあ\": \"é/\"\n  }\n}\n");
        check(&["--indent", "1", "."], input, "{\n \"s\": \"あ\",\n \"n\": 1,\n \"o\": {\n  \"kあ\": \"é/\"\n }\n}\n");
        check(&[".s"], input, "\"あ\"\n");
        check(&[".o"], input, "{\n  \"kあ\": \"é/\"\n}\n");
        check(&[".s, .n"], input, "\"あ\"\n1\n");
    }
}

#[test]
fn comparisons_use_the_decoded_string() {
    // The raw sort compared `\u3042` by its backslash, placing it before "b".
    check(&["-c", "[.s, .t] | sort"], "{\"s\":\"\\u3042\",\"t\":\"b\"}\n", "[\"b\",\"あ\"]\n");
}

#[test]
fn raw_del_is_escaped() {
    let input = "{\"s\":\"a\u{7f}\",\"n\":1}\n";
    check(&["-c", "."], input, "{\"s\":\"a\\u007f\",\"n\":1}\n");
    check(&["."], input, "{\n  \"s\": \"a\\u007f\",\n  \"n\": 1\n}\n");
    check(&["-c", ".s | ascii_upcase"], input, "\"A\\u007f\"\n");
    check(&["-c", ".s | split(\"a\")"], input, "[\"\",\"\\u007f\"]\n");
}

#[test]
fn escapes_that_must_survive() {
    // Control characters stay escaped (so records keep their line framing),
    // and an escaped backslash before `u` or `/` is not an escape.
    let input = "{\"a\":\"\\u000a\\u0001\"}\n{\"a\":\"\\\\u3042\\\\/\"}\n";
    check(&["-c", "."], input, "{\"a\":\"\\n\\u0001\"}\n{\"a\":\"\\\\u3042\\\\/\"}\n");
}
