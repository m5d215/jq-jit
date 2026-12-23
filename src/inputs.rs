//! The document stream behind `input` / `inputs`.
//!
//! jq treats its file operands (or stdin) as one stream that the main loop and
//! `input` both pull from. Each operand is opened only when the stream reaches
//! it. One that cannot be read is reported and skipped, and makes the final
//! exit status 2; malformed JSON ends the stream.
//!
//! One deliberate difference: after an unreadable operand jq handles a single
//! further document and stops. We go on through all readable operands.

use std::cell::Cell;
use std::collections::VecDeque;
use std::io::{self, Read};
use std::rc::Rc;

use crate::eval::set_input_filename;
use crate::eval::set_input_line_number;
use crate::value::{json_stream_offsets, strip_json_comments, Value};

thread_local! {
    static UNREADABLE: Cell<bool> = const { Cell::new(false) };
}

/// Report an operand that could not be read, the way jq words it.
pub fn report_unreadable(path: &str, error: &io::Error) {
    UNREADABLE.set(true);
    // Rust appends the errno, jq does not.
    let text = error.to_string();
    let reason = text.split(" (os error").next().unwrap_or(&text);
    eprintln!("jq: error: Could not open file {path}: {reason}");
}

/// The process exit status, given the one the filter's results call for. An
/// unreadable operand takes precedence over anything else.
pub fn exit_status(status: i32) -> i32 {
    if UNREADABLE.get() { 2 } else { status }
}

/// Read all of stdin, replacing invalid UTF-8 with U+FFFD as jq does.
/// `read_to_string` instead discards the entire input on one bad byte. #1159
pub fn read_stdin_lossy() -> String {
    let mut bytes = Vec::new();
    if let Err(e) = io::stdin().lock().read_to_end(&mut bytes) {
        eprintln!("jq: error reading input: {}", e);
        std::process::exit(2);
    }
    into_string_lossy(bytes)
}

fn into_string_lossy(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

pub fn count_newlines(text: &str) -> u64 {
    memchr::memchr_iter(b'\n', text.as_bytes()).count() as u64
}

/// Feed the lines of one `-R` operand to `on_line` with their line numbers.
/// Only `\n` ends a line, so a `\r` before it stays (#889). jq reads all
/// operands as one text: a last line without a newline is left in `pending`
/// and continues in the next operand.
pub fn raw_lines(text: &str, pending: &mut String, mut on_line: impl FnMut(&str, u64)) {
    for (i, piece) in text.split_inclusive('\n').enumerate() {
        let Some(line) = piece.strip_suffix('\n') else {
            pending.push_str(piece);
            break;
        };
        pending.push_str(line);
        on_line(pending, i as u64 + 1);
        pending.clear();
    }
}

/// How operands turn into documents.
#[derive(Debug, Clone, Copy, Default)]
pub struct InputMode {
    /// `-R`: each line is a string.
    pub raw: bool,
    /// `-s`: the whole stream is one document.
    pub slurp: bool,
    /// `--jsonc`: allow comments.
    pub jsonc: bool,
}

struct Document {
    value: Value,
    /// `input_line_number` once this document has been read.
    line: u64,
    filename: Rc<str>,
}

/// Documents of all operands in order. See the module documentation.
pub struct InputStream {
    mode: InputMode,
    /// Operands not opened yet; `-` is stdin.
    operands: VecDeque<String>,
    /// Stdin, when it has been read already.
    stdin: Option<String>,
    ready: VecDeque<Document>,
    /// `-R`: the unfinished last line, or with `-s` all text so far.
    text: String,
    /// `-s`: the documents so far.
    slurped: Vec<Value>,
    filename: Rc<str>,
    line: u64,
    /// Malformed JSON, reported by every read once `ready` is used up.
    error: Option<String>,
    finished: bool,
}

impl InputStream {
    /// `operands` may be empty, which means stdin. `stdin` holds its text if
    /// the caller has already read it.
    pub fn new(operands: &[String], stdin: Option<String>, mode: InputMode) -> Self {
        let operands = if operands.is_empty() { VecDeque::from(["-".to_string()]) } else { operands.to_vec().into() };
        InputStream {
            mode,
            operands,
            stdin,
            ready: VecDeque::new(),
            text: String::new(),
            slurped: Vec::new(),
            filename: Rc::from("<stdin>"),
            line: 0,
            error: None,
            finished: false,
        }
    }

    /// The next document, updating `input_line_number` and `input_filename`.
    pub fn next_document(&mut self) -> Option<Result<Value, String>> {
        loop {
            if let Some(document) = self.ready.pop_front() {
                set_input_line_number(document.line);
                set_input_filename(Some(document.filename));
                return Some(Ok(document.value));
            }
            if self.finished {
                // Kept, so that `input?` cannot make the rest of the input
                // disappear quietly: the main loop meets the error again.
                return self.error.clone().map(Err);
            }
            match self.operands.pop_front() {
                Some(operand) => self.load(&operand),
                None => self.finish(),
            }
        }
    }

    fn load(&mut self, operand: &str) {
        let mut text = if operand == "-" {
            self.filename = Rc::from("<stdin>");
            self.stdin.take().unwrap_or_else(read_stdin_lossy)
        } else {
            match std::fs::read(operand) {
                Ok(bytes) => {
                    self.filename = Rc::from(operand);
                    into_string_lossy(bytes)
                }
                Err(e) => {
                    (self.filename, self.line) = (Rc::from(operand), 0);
                    return report_unreadable(operand, &e);
                }
            }
        };
        self.line = count_newlines(&text);
        if self.mode.raw {
            if self.mode.slurp {
                self.text.push_str(&text);
                return;
            }
            let (ready, filename) = (&mut self.ready, &self.filename);
            raw_lines(&text, &mut self.text, |line, number| {
                ready.push_back(Document { value: Value::from_str(line), line: number, filename: Rc::clone(filename) });
            });
            return;
        }
        if self.mode.jsonc {
            strip_json_comments(&mut text);
        }
        let mut counted = 0;
        let mut line = 0;
        let result = json_stream_offsets(&text, |value, _, end| {
            if self.mode.slurp {
                self.slurped.push(value);
            } else {
                line += count_newlines(&text[counted..end]);
                counted = end;
                // jq reads to the end of the document's last line.
                let number = (line + 1).min(self.line);
                self.ready.push_back(Document { value, line: number, filename: Rc::clone(&self.filename) });
            }
            Ok(())
        });
        if let Err(e) = result {
            self.error = Some(e.to_string());
            self.finished = true;
        }
    }

    /// All operands are read: hand out what only the end of input completes.
    fn finish(&mut self) {
        self.finished = true;
        let value = match self.mode {
            InputMode { slurp: true, raw: false, .. } => Value::Arr(Rc::new(std::mem::take(&mut self.slurped))),
            InputMode { raw: true, slurp, .. } if slurp || !self.text.is_empty() => {
                Value::from_string(std::mem::take(&mut self.text))
            }
            _ => return,
        };
        self.ready.push_back(Document { value, line: self.line, filename: Rc::clone(&self.filename) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::get_input_line_number;
    use crate::value::value_to_json;

    fn read(text: &str, mode: InputMode) -> Vec<String> {
        let mut stream = InputStream::new(&[], Some(text.to_string()), mode);
        let mut documents = Vec::new();
        while let Some(document) = stream.next_document() {
            let Ok(value) = document else {
                assert!(matches!(stream.next_document(), Some(Err(_))), "the error must persist");
                documents.push("error".to_string());
                break;
            };
            documents.push(format!("{}:{}", get_input_line_number(), value_to_json(&value)));
        }
        documents
    }

    #[test]
    fn json_documents_with_line_numbers() {
        let mode = InputMode::default();
        assert_eq!(read("1 2\n\n[3,\n4]\n5", mode), ["1:1", "1:2", "4:[3,4]", "4:5"]);
        assert_eq!(read("", mode), [""; 0]);
        assert_eq!(read("1\ntru\n2", mode), ["1:1", "error"]);
    }

    #[test]
    fn raw_and_slurped_input() {
        let raw = InputMode { raw: true, ..Default::default() };
        let slurp = InputMode { slurp: true, ..Default::default() };
        assert_eq!(read("a\r\n\nb", raw), ["1:\"a\\r\"", "2:\"\"", "2:\"b\""]);
        assert_eq!(read("1\n2\n", slurp), ["2:[1,2]"]);
        assert_eq!(read("", slurp), ["0:[]"]);
        assert_eq!(read("1\n[", slurp), ["error"]);
        assert_eq!(read("a\nb", InputMode { raw: true, slurp: true, jsonc: false }), ["1:\"a\\nb\""]);
    }
}
