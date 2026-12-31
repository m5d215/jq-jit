//! Issue #1159: malformed input must stop jq-jit exactly where it stops jq.
//!
//! Every raw-byte fast path skips parsing, so a corrupt record used to be
//! copied or projected through with exit 0, and records were lost when a
//! document did not sit on a line of its own. This corrupts well-formed
//! streams at random (fixed seed), including the number spellings jq reads
//! beyond the JSON grammar (#1162), and compares results and exit code with
//! jq 1.8.x, over stdin and file input, for filters that take different raw
//! paths. The filters never raise, so a nonzero exit always means a parse
//! error.

use std::path::Path;
use std::process::{Command, Stdio};

#[path = "common/diff_harness.rs"]
#[allow(dead_code)]
mod diff_harness;
#[path = "common/stdin_feed.rs"]
mod stdin_feed;

const DOCS: &[&[u8]] = &[
    b"{\"a\":1}",
    b"{\"a\":2,\"b\":\"x\"}",
    b"{\"a\":3,\"b\":[1,2,{\"c\":null}],\"d\":true}",
    b"{\"b\":\"\\u3042\\n\",\"a\":-15}",
    b"{ \"a\" : 4 , \"b\" : { \"k\" : [ ] } }",
    b"{\n\"a\":5,\"b\":\"\\ud83d\\ude00\\/\"\n}",
    "{\"a\":\"あ\",\"b\":false}".as_bytes(),
    b"{\"a\":01.50,\"b\":[.5,1.,-007,2e3]}",
];
const JUNK: &[&[u8]] = &[
    b"tru", b"\\q", b"\\u12", b"\\ud800", b",", b":", b"}", b"]", b"{", b"[", b"\"", b"-", b"\x01", b"\xff", b"x",
    b" ", b"\n", b"\"a\"", b"null", b"\\",
    b"0", b".", b"e1", b"+",
];
const FILTERS: &[&str] = &[".", ".a?", "{a:.a?}", "select(.a? != 1)", "empty", "type", "tojson", "[.]", "[.]|length"];

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

fn corrupt_stream(rng: &mut Rng) -> Vec<u8> {
    let mut docs: Vec<Vec<u8>> = (0..1 + rng.below(4)).map(|_| rng.pick(DOCS).to_vec()).collect();
    // One case in five stays well-formed, to cover framing alone.
    if rng.below(5) > 0 {
        let k = rng.below(docs.len());
        let doc = &mut docs[k];
        let at = rng.below(doc.len());
        match rng.below(4) {
            0 => doc.truncate(at),
            1 => drop(doc.remove(at)),
            2 => drop(doc.splice(at..at, rng.pick(JUNK).iter().copied())),
            _ => drop(doc.splice(at..=at, rng.pick(JUNK).iter().copied())),
        }
    }
    docs.join(rng.pick(&[&b"\n"[..], b"\n", b" ", b""]))
}

fn run(bin: &str, filter: &str, input: &[u8], file: Option<&Path>) -> (Vec<u8>, Option<i32>) {
    let mut cmd = diff_harness::byte_exact_command(bin);
    cmd.args(["-c", filter]).args(file).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = cmd.spawn().expect("spawn");
    stdin_feed::feed_stdin(&mut child, if file.is_some() { b"" } else { input });
    let out = child.wait_with_output().expect("wait");
    (out.stdout, out.status.code())
}

#[test]
fn malformed_input_matches_jq() {
    let Some(jq) = diff_harness::require_jq("diff_malformed_input") else { return };
    let ours = env!("CARGO_BIN_EXE_jq-jit");
    let path = std::env::temp_dir().join(format!("jqjit_1159_{}.json", std::process::id()));
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut failures = Vec::new();
    for _ in 0..1500 {
        let input = corrupt_stream(&mut rng);
        let filter = rng.pick(FILTERS);
        std::fs::write(&path, &input).expect("write input");
        let expected = run(&jq, filter, &input, None);
        for file in [None, Some(path.as_path())] {
            let got = run(ours, filter, &input, file);
            if got != expected {
                failures.push(format!(
                    "`{filter}` file={} input={:?}\n  jq:     {:?} {:?}\n  jq-jit: {:?} {:?}",
                    file.is_some(),
                    String::from_utf8_lossy(&input),
                    expected.1,
                    String::from_utf8_lossy(&expected.0),
                    got.1,
                    String::from_utf8_lossy(&got.0),
                ));
            }
        }
    }
    let _ = std::fs::remove_file(&path);
    assert!(failures.is_empty(), "{} divergences\n{}", failures.len(), failures[..failures.len().min(8)].join("\n"));
}

#[test]
fn invalid_utf8_on_stdin_keeps_the_other_records() {
    let ours = env!("CARGO_BIN_EXE_jq-jit");
    let input = b"{\"a\":1}\n{\"a\":\"x\xffy\"}\n{\"a\":3}\n";
    let expected = "1\n\"x\u{fffd}y\"\n3\n".as_bytes().to_vec();
    assert_eq!(run(ours, ".a", input, None), (expected, Some(0)));
}

#[test]
fn special_floats_are_not_copied_through() {
    let ours = env!("CARGO_BIN_EXE_jq-jit");
    let input = b"{\"a\":-nan}\n[nan]\n";
    let path = std::env::temp_dir().join(format!("jqjit_1162_{}.json", std::process::id()));
    std::fs::write(&path, input).expect("write input");
    for file in [None, Some(path.as_path())] {
        assert_eq!(run(ours, ".", input, file).0, b"{\"a\":null}\n[null]\n");
        assert_eq!(run(ours, "tojson", input, file).0, b"\"{\\\"a\\\":null}\"\n\"[null]\"\n");
    }
    let pretty = Command::new(ours).arg(".").arg(&path).output().expect("spawn");
    let _ = std::fs::remove_file(&path);
    assert_eq!(pretty.stdout, b"{\n  \"a\": null\n}\n[\n  null\n]\n");
}
