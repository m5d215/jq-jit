//! Output layout must not depend on which fast path serves a filter.
//!
//! `corpus.test` and `regression.test` compare `-c` output on stdin only.
//! This runs filters that take different raw-byte paths under every layout
//! option, over stdin and file input, and compares the bytes with jq 1.8.x.

use std::process::Stdio;

#[path = "common/diff_harness.rs"]
#[allow(dead_code)]
mod diff_harness;
#[path = "common/stdin_feed.rs"]
mod stdin_feed;

/// Compact, spaced and multi-line documents, two of them sharing a line.
const INPUT: &str = r#"{"s":"a b","n":1,"o":{"k":"v","e":{}},"a":["x",1,[]],"t":"b"}
{ "s" : "c" , "n" : 2 , "o" : { "k" : [ 1 , { } ] } , "a" : [ [ 1 , 2 ] ] , "t" : "d" }
{
  "s": "e", "n": 3,
  "o": { "k": [
    1 ] },
  "a": [], "t": "f"
} {"s":"g","n":4,"o":{},"a":[0],"t":"h"}
"#;

const FILTERS: &[&str] = &[
    ".", ".s", ".o", ".a", ".[]", ".s, .n", "[.s, .n]", "[.s, .o]", "[.[]]", "{s}", "{s, n}", "{s, o}", "{a: .o}",
    ".n += 1", ".n = 2", ".s = \"x\"", ".z = 1", "del(.n)", "del(.n, .t)", ". + {z: 1}", "keys", "to_entries",
    "to_entries | map(.value)", "with_entries(.)", "select(.n > 1)", "select(.n > 1) | .o", "select(.n > 1) | {s, n}",
    "select(.n > 1) | [.s, .n]", "if .n > 1 then .o else .s end", ".zz // .o", "[.s, .t] | sort", "{(.t): .s}",
    "walk(if type == \"number\" then . + 1 else . end)", ".s | explode", ".s | split(\" \")", "\"x\\(.o)\"", "tojson",
    ".n | . as $x | {x: $x}", "[.o, .a]", ".a | map(.)", "empty",
];

const LAYOUTS: &[&[&str]] = &[
    &["-c"], &[], &["--tab"], &["--indent", "0"], &["--indent", "1"], &["--indent", "7"], &["-S"], &["-r"],
    &["--seq"], &["--unbuffered"],
];

fn run(bin: &str, args: &[&str], file: Option<&str>) -> Vec<u8> {
    let mut cmd = diff_harness::byte_exact_command(bin);
    cmd.args(args).args(file).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = cmd.spawn().expect("spawn");
    stdin_feed::feed_stdin(&mut child, if file.is_some() { b"" } else { INPUT.as_bytes() });
    child.wait_with_output().expect("wait").stdout
}

#[test]
fn layout_matches_jq_on_every_path() {
    let Some(jq) = diff_harness::require_jq("diff_layout") else { return };
    let ours = env!("CARGO_BIN_EXE_jq-jit");
    let path = std::env::temp_dir().join(format!("jqjit_layout_{}.json", std::process::id()));
    std::fs::write(&path, INPUT).expect("write input");
    let file = path.to_str().expect("utf-8 path");
    let mut failures = Vec::new();
    for layout in LAYOUTS {
        // `--seq` also changes how jq frames its input, so use `-n` there.
        for filter in FILTERS {
            let seq = layout.contains(&"--seq");
            let wrapped = INPUT.replace('\n', " ").replacen('{', "[{", 1).replace("} {", "}, {") + "]";
            let on_literal = format!("{} | .[] | {filter}", wrapped);
            let mut args = layout.to_vec();
            if seq {
                args.push("-n");
                args.push(&on_literal);
            } else {
                args.push(filter);
            }
            let expected = run(&jq, &args, None);
            for file in [None, Some(file)] {
                let got = run(ours, &args, file);
                if got != expected {
                    failures.push(format!(
                        "{args:?} file={}\n--- jq\n{}\n--- jq-jit\n{}",
                        file.is_some(),
                        String::from_utf8_lossy(&expected),
                        String::from_utf8_lossy(&got),
                    ));
                }
            }
        }
    }
    let _ = std::fs::remove_file(&path);
    assert!(failures.is_empty(), "{} divergences\n{}", failures.len(), failures[..failures.len().min(4)].join("\n\n"));
}
