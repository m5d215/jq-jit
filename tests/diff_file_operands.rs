//! File operands and stdin form one document stream that the main loop and
//! `input` / `inputs` share. Compares stdout and exit status with jq 1.8.x.

use std::path::PathBuf;
use std::process::Stdio;

#[path = "common/diff_harness.rs"]
#[allow(dead_code)]
mod diff_harness;
#[path = "common/stdin_feed.rs"]
mod stdin_feed;

const FILES: &[(&str, &str)] =
    &[("a", "1\n\"x\"\n3\n"), ("b", "{\"a\":1} [2,\n3]\n"), ("lines", "p\n\nq"), ("empty", ""), ("bad", "1\n{\"a\":tru}\n7\n")];

const FILTERS: &[&str] = &[
    ".", "input", "[., input]", "[., (input?)]", "[inputs]", "[., inputs]", "first(inputs)", "[limit(2; inputs)]",
    "[., input_filename, input_line_number]", "[inputs | [., input_filename, input_line_number]]",
    "try input catch .", ". as $x | input | [$x, .]", "reduce inputs as $i (.; [., $i])",
];

const MODES: &[&[&str]] = &[&["-c"], &["-cn"], &["-cs"], &["-cR"], &["-cRn"], &["-cRs"], &["-cns"], &["-c", "--unbuffered"]];

/// A directory with [`FILES`] in it, used as the working directory so that
/// `input_filename` is the same for both programs.
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("jqjit_operands_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create directory");
        for (name, text) in FILES {
            std::fs::write(dir.join(name), text).expect("write input");
        }
        Dir(dir)
    }

    fn run(&self, bin: &str, args: &[&str]) -> (String, Option<i32>, String) {
        let mut cmd = diff_harness::byte_exact_command(bin);
        cmd.args(args).current_dir(&self.0).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn");
        stdin_feed::feed_stdin(&mut child, b"8\n9\n");
        let out = child.wait_with_output().expect("wait");
        let text = |bytes: Vec<u8>| String::from_utf8_lossy(&bytes).into_owned();
        (text(out.stdout), out.status.code(), text(out.stderr))
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn operands_form_one_stream() {
    let Some(jq) = diff_harness::require_jq("diff_file_operands") else { return };
    let ours = env!("CARGO_BIN_EXE_jq-jit");
    let dir = Dir::new("stream");
    let mut failures = Vec::new();
    let operand_sets: &[&[&str]] =
        &[&[], &["a"], &["a", "b"], &["empty", "a"], &["a", "empty", "b"], &["a", "-", "b"], &["lines", "a"], &["empty"]];
    for operands in operand_sets {
        for mode in MODES {
            if operands.contains(&"lines") && !mode[0].contains('R') {
                continue; // not JSON
            }
            for filter in FILTERS {
                let args = [*mode, &[*filter], *operands].concat();
                let (expected, got) = (dir.run(&jq, &args), dir.run(ours, &args));
                if (&got.0, got.1) != (&expected.0, expected.1) {
                    failures.push(format!("{args:?}\n  jq:     {expected:?}\n  jq-jit: {got:?}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} divergences\n{}", failures.len(), failures[..failures.len().min(8)].join("\n"));
}

/// jq handles one more document after an unreadable operand and stops. We go
/// on through the readable ones; status and message are the same.
#[test]
fn an_unreadable_operand_is_skipped() {
    let ours = env!("CARGO_BIN_EXE_jq-jit");
    let dir = Dir::new("missing");
    for (args, stdout) in [
        (&["-c", ".", "a", "none", "b"][..], "1\n\"x\"\n3\n{\"a\":1}\n[2,3]\n"),
        (&["-c", ".", "none"], ""),
        (&["-cs", ".", "a", "none"], "[1,\"x\",3]\n"),
        (&["-cn", "[inputs]", "none", "a"], "[1,\"x\",3]\n"),
        (&["-cR", ".", "none", "a"], "\"1\"\n\"\\\"x\\\"\"\n\"3\"\n"),
        (&["-c", ".a?", "b", "none"], "1\n"),
    ] {
        let (out, status, err) = dir.run(ours, args);
        assert_eq!((out.as_str(), status), (stdout, Some(2)), "{args:?}");
        assert!(err.starts_with("jq: error: Could not open file none: "), "{args:?}: {err}");
        assert_eq!(err.lines().count(), 1, "{args:?}: {err}");
    }
    // An operand the filter never reaches is not opened.
    assert_eq!(dir.run(ours, &["-n", "input", "a", "none"]), ("1\n".to_string(), Some(0), String::new()));
}

#[test]
fn malformed_input_is_never_dropped_quietly() {
    let ours = env!("CARGO_BIN_EXE_jq-jit");
    let dir = Dir::new("malformed");
    for (args, stdout) in [
        (&["-c", ".", "bad", "a"][..], "1\n"),
        (&["-c", "[., (input?)]", "a", "bad"], "[1,\"x\"]\n[3,1]\n"),
        (&["-c", "[., (input?)]", "bad"], "[1]\n"),
        (&["-cs", ".", "bad"], ""),
    ] {
        let (out, status, _) = dir.run(ours, args);
        assert_eq!((out.as_str(), status), (stdout, Some(5)), "{args:?}");
    }
}
