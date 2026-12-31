//! Exit status, `input_line_number` and error positions must not depend on
//! which fast path serves a filter, nor on whether input is stdin or a file.
//!
//! jq's exit status is that of the *last* document: an error on an earlier one
//! is printed but does not fail the run. Compares with jq 1.8.x.

use std::path::{Path, PathBuf};
use std::process::Stdio;

#[path = "common/diff_harness.rs"]
#[allow(dead_code)]
mod diff_harness;
#[path = "common/stdin_feed.rs"]
mod stdin_feed;

const INPUTS: &[&str] = &[
    "{\"a\":1}\n\"x\"\n{\"a\":2}\n",
    "{\"a\":1}\n\"x\"\n",
    "\"x\"\n{\"a\":null}\n",
    "1\n\"x\"\n{\"a\":[1]}\n{\"b\":3}",
    "{\"a\":\"q\"} {\"a\":1}\n\n{\n\"a\":\n{}}\n{\"a\":4}\n",
];

const FILTERS: &[&str] = &[
    ".a", ".a + 1", "{a}", "[.a]", ".a | length", "select(.a > 1)", ".a = 5", ".a += 1", "del(.a)", ".a, .b",
    ".a | ascii_downcase", "keys", "to_entries", ".a * 2", ".a | floor", ".a | error", ".a.b", ".a | test(\"q\")",
    ".[]", "\"\\(.a)\"", "input_line_number", "[input_line_number, .a?]", "empty",
];

const MODES: &[&[&str]] = &[&["-c"], &[], &["-ce"], &["-r"], &["-S"], &["-c", "--unbuffered"]];

type Outcome = (Vec<u8>, Option<i32>, Vec<String>);

fn run(bin: &str, args: &[&str], stdin: &str) -> Outcome {
    let mut cmd = diff_harness::byte_exact_command(bin);
    cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn");
    stdin_feed::feed_stdin(&mut child, stdin.as_bytes());
    let out = child.wait_with_output().expect("wait");
    // Compare only where errors happened: `(at <stdin>:N)`. jq names the file
    // there, jq-jit always says `<stdin>`.
    let positions = String::from_utf8_lossy(&out.stderr)
        .lines()
        .filter_map(|l| l.split_once("(at ")?.1.split_once(')')?.0.rsplit_once(':').map(|(_, n)| n.to_string()))
        .collect();
    (out.stdout, out.status.code(), positions)
}

struct TempFiles(Vec<PathBuf>);

impl TempFiles {
    fn new(tag: &str, contents: &[&str]) -> Self {
        let dir = std::env::temp_dir();
        TempFiles(
            contents
                .iter()
                .enumerate()
                .map(|(i, text)| {
                    let path = dir.join(format!("jqjit_record_{tag}_{}_{i}", std::process::id()));
                    std::fs::write(&path, text).expect("write input");
                    path
                })
                .collect(),
        )
    }
    fn get(&self, i: usize) -> &str {
        Path::to_str(&self.0[i]).expect("utf-8 path")
    }
}

impl Drop for TempFiles {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn report(failures: Vec<String>) {
    assert!(failures.is_empty(), "{} divergences\n{}", failures.len(), failures[..failures.len().min(8)].join("\n"));
}

#[test]
fn status_and_positions_match_jq() {
    let Some(jq) = diff_harness::require_jq("diff_record_state") else { return };
    let ours = env!("CARGO_BIN_EXE_jq-jit");
    let files = TempFiles::new("inputs", INPUTS);
    let mut failures = Vec::new();
    for (i, input) in INPUTS.iter().enumerate() {
        for filter in FILTERS {
            for mode in MODES {
                let args = [*mode, &[*filter]].concat();
                let expected = run(&jq, &args, input);
                let with_file = [&args[..], &[files.get(i)]].concat();
                for got in [run(ours, &args, input), run(ours, &with_file, "")] {
                    if got != expected {
                        failures.push(format!("{args:?} {input:?}\n  jq:     {expected:?}\n  jq-jit: {got:?}"));
                    }
                }
            }
            // Workers do not track lines, so leave out positions.
            let expected = run(&jq, &["-c", filter], input);
            let got = run(ours, &["-c", "--parallel=2", filter], input);
            if (&got.0, got.1) != (&expected.0, expected.1) {
                failures.push(format!("--parallel {filter} {input:?}\n  jq:     {expected:?}\n  jq-jit: {got:?}"));
            }
        }
    }
    report(failures);
}

#[test]
fn file_operands_match_jq() {
    let Some(jq) = diff_harness::require_jq("diff_record_state") else { return };
    let ours = env!("CARGO_BIN_EXE_jq-jit");
    let files = TempFiles::new("files", &["1\n\"x\"\n3\n", "a\n\nb", "", "[1,\n2]\n"]);
    let mut failures = Vec::new();
    for operands in [&[0][..], &[1], &[2], &[0, 3], &[3, 0], &[1, 1, 0], &[0, 2], &[1, 2]] {
        for flags in ["-c", "-cR", "-cs", "-cRs"] {
            if !flags.contains('R') && operands.contains(&1) {
                continue; // not JSON
            }
            for filter in [".", "input_line_number", "length", ". + 1"] {
                let mut args = vec![flags, filter];
                args.extend(operands.iter().map(|&i| files.get(i)));
                let (expected, got) = (run(&jq, &args, ""), run(ours, &args, ""));
                if got != expected {
                    failures.push(format!("{args:?}\n  jq:     {expected:?}\n  jq-jit: {got:?}"));
                }
            }
        }
    }
    report(failures);
}
