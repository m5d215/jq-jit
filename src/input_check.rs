//! Validation of JSON input at the boundary (#1159).
//!
//! The raw-byte fast paths find record boundaries and copy, project or splice
//! input bytes without parsing them, so none of them can be relied on to
//! notice a malformed record. This module checks the whole input once, before
//! any of them runs: everything downstream may assume well-formed documents.
//!
//! The scanner builds nothing and allocates only its container stack. It
//! accepts the same language as `value::parse_json_value`.

use std::borrow::Cow;

use crate::value::{normalize_jq_repr, push_raw_canon_escapes, MAX_JSON_DEPTH};

/// JSON input that is safe to hand to the raw-byte fast paths.
pub struct Checked<'a> {
    /// The well-formed documents that precede any error: valid UTF-8, each
    /// one already spelled the way `-c` prints it. Escapes (#1161) and finite
    /// numbers (#1162) are canonical, and no document contains whitespace
    /// outside its strings.
    pub text: Cow<'a, str>,
    pub framing: Framing,
    /// No whitespace in `text` except one newline after each document, so the
    /// whole of it is already laid out as `-c` output.
    pub compact_lines: bool,
    /// Some value is `nan` or `infinity`: no canonical spelling keeps its
    /// meaning, so documents cannot be copied to the output unseen.
    pub special_float: bool,
    /// Why the input is malformed after `text`. jq prints the results for the
    /// leading documents first, then reports this and exits 5 (#856).
    pub error: Option<String>,
}

/// Check a whole input and normalise what the fast paths copy verbatim.
/// Well-formed input that is already canonical is borrowed, not copied.
///
/// Invalid UTF-8 inside a string becomes U+FFFD, as in jq.
pub fn prepare(input: &[u8]) -> Checked<'_> {
    let (scan, valid, error) = match check(input) {
        Ok(scan) => (scan, input, None),
        Err(bad) => {
            let before = &input[..bad.at.min(input.len())];
            let line = before.iter().filter(|&&c| c == b'\n').count() + 1;
            let column = before.len() - memchr::memrchr(b'\n', before).map_or(0, |nl| nl + 1) + 1;
            let error = format!("{} at line {line}, column {column}", bad.message);
            // The prefix is well-formed; assume the worst about the rest.
            let scan = Scan {
                noncanon_escape: true,
                noncanon_number: true,
                special_float: true,
                non_ascii: true,
                interior_ws: true,
                shares_line: true,
                compact_lines: false,
                chunked: false,
            };
            (scan, &input[..bad.doc_start], Some(error))
        }
    };
    let text = if scan.non_ascii {
        String::from_utf8_lossy(valid)
    } else {
        // SAFETY: the scan saw only ASCII.
        Cow::Borrowed(unsafe { std::str::from_utf8_unchecked(valid) })
    };
    let text = if scan.noncanon_escape || scan.noncanon_number || scan.interior_ws {
        let parts = match &text {
            // Every chunk held whole documents, so each can be rewritten alone.
            Cow::Borrowed(whole) if scan.chunked => {
                let chunks = split_at_newlines(whole.as_bytes(), threads_for(whole.len()));
                in_parallel(&chunks, |chunk| {
                    // SAFETY: cut after a newline, so on character boundaries.
                    canonicalize(unsafe { std::str::from_utf8_unchecked(chunk) }, scan.noncanon_escape)
                })
            }
            _ => None,
        };
        let bytes = parts.map_or_else(|| canonicalize(&text, scan.noncanon_escape), |parts| parts.concat());
        // SAFETY: tokens are copied from `text` or re-encoded as UTF-8.
        Cow::Owned(unsafe { String::from_utf8_unchecked(bytes) })
    } else {
        text
    };
    Checked {
        text,
        framing: if scan.shares_line { Framing::Free } else { Framing::Lines },
        compact_lines: scan.compact_lines,
        special_float: scan.special_float,
        error,
    }
}

/// Rewrite well-formed input the way `-c` prints it: canonical strings and
/// numbers, and no whitespace inside documents.
///
/// Whitespace between documents is kept, and newlines from inside a document
/// move in front of it, so the number of newlines up to the end of each
/// document (what `input_line_number` reports) does not change.
fn canonicalize(text: &str, noncanon_escape: bool) -> Vec<u8> {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    // `b[run..i]` needs no change and is copied when something does.
    let mut run = 0;
    let mut i = 0;
    let mut depth = 0usize;
    // Where the current outermost container starts in `out`, and how many
    // newlines were dropped from inside it.
    let mut doc_start = 0;
    let mut newlines = 0;
    while i < b.len() {
        let start = i;
        match b[i] {
            b'"' => {
                i = string_end(b, i + 1);
                if noncanon_escape {
                    out.extend_from_slice(&b[run..start]);
                    push_raw_canon_escapes(&mut out, &b[start..i]);
                    run = i;
                }
            }
            b'0'..=b'9' | b'+' | b'-' | b'.' => {
                while i < b.len() && (b[i].is_ascii_alphanumeric() || matches!(b[i], b'+' | b'-' | b'.')) {
                    i += 1;
                }
                if !is_canonical_number(&b[start..i]) {
                    out.extend_from_slice(&b[run..start]);
                    // Tokens are ASCII, so these are character boundaries.
                    out.extend_from_slice(canonical_number(&text[start..i]).as_bytes());
                    run = i;
                }
            }
            b' ' | b'\n' | b'\t' | b'\r' => {
                i = skip_ws(b, i);
                if depth > 0 {
                    out.extend_from_slice(&b[run..start]);
                    newlines += b[start..i].iter().filter(|&&c| c == b'\n').count();
                    run = i;
                }
            }
            b'{' | b'[' => {
                if depth == 0 {
                    doc_start = out.len() + (start - run);
                    newlines = 0;
                }
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                i += 1;
                if depth == 0 && newlines > 0 {
                    out.extend_from_slice(&b[run..i]);
                    out.splice(doc_start..doc_start, std::iter::repeat_n(b'\n', newlines));
                    run = i;
                }
            }
            _ => i += 1,
        }
    }
    out.extend_from_slice(&b[run..]);
    out
}

/// End of a well-formed string whose body starts at `i`.
#[inline(always)]
fn string_end(b: &[u8], mut i: usize) -> usize {
    loop {
        while let Some(chunk) = b.get(i..i + 8) {
            let mask = special_mask(u64::from_le_bytes(chunk.try_into().unwrap()));
            if mask != 0 {
                i += (mask.trailing_zeros() / 8) as usize;
                break;
            }
            i += 8;
        }
        match b[i] {
            b'"' => return i + 1,
            b'\\' => i += 2,
            _ => i += 1,
        }
    }
}

/// The spelling jq prints for a number lexeme it has read. Special floats
/// come back unchanged, except that a nan loses its sign.
fn canonical_number(lexeme: &str) -> Cow<'_, str> {
    if lexeme.get(1..).is_some_and(|rest| rest.eq_ignore_ascii_case("nan")) {
        return Cow::Borrowed(&lexeme[1..]);
    }
    let plain = respell_number(lexeme);
    match normalize_jq_repr(&plain) {
        Some(canonical) => Cow::Owned(canonical),
        None => plain,
    }
}

/// Reduce the spellings jq reads beyond the JSON grammar (`+1`, `01`, `1.`,
/// `.5`) to JSON ones. #1162
pub(crate) fn respell_number(lexeme: &str) -> Cow<'_, str> {
    let (sign, rest) = match lexeme.as_bytes().first() {
        Some(b'-') => ("-", &lexeme[1..]),
        Some(b'+') => ("", &lexeme[1..]),
        _ => ("", lexeme),
    };
    if !rest.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
        return Cow::Borrowed(lexeme);
    }
    let exp_at = rest.find(['e', 'E']).unwrap_or(rest.len());
    let (mantissa, exp) = rest.split_at(exp_at);
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let significant = int.trim_start_matches('0');
    let int_out = if significant.is_empty() { "0" } else { significant };
    let has_dot = int.len() < mantissa.len();
    if int_out == int && has_dot == !frac.is_empty() && !lexeme.starts_with('+') {
        return Cow::Borrowed(lexeme);
    }
    let dot = if frac.is_empty() { "" } else { "." };
    Cow::Owned(format!("{sign}{int_out}{dot}{frac}{exp}"))
}

/// How documents are laid out in a checked input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Framing {
    /// Every document occupies exactly one line of its own (NDJSON), so record
    /// boundaries can be found by searching for newlines.
    Lines,
    /// Some document shares a line with another.
    Free,
}

/// Outcome of [`scan`] for well-formed input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Scan {
    /// Some string holds a byte sequence the output encoder would re-render.
    noncanon_escape: bool,
    /// Some number is not spelled the way jq prints it.
    noncanon_number: bool,
    /// Some value is `nan` or `infinity`, which print as something else.
    special_float: bool,
    /// Some byte is outside ASCII, so UTF-8 validity is still unchecked.
    non_ascii: bool,
    /// Some document has whitespace between its tokens.
    interior_ws: bool,
    /// Some document starts on the line another one ends on.
    shares_line: bool,
    compact_lines: bool,
    /// Each of [`split_at_newlines`]'s chunks is well-formed by itself.
    chunked: bool,
}

/// The first malformed document of an input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Malformed {
    /// Where that document starts; everything before it is well-formed.
    doc_start: usize,
    /// Where in it the error was found.
    at: usize,
    message: &'static str,
}

/// An error message and the byte offset it applies to.
type Fault = (usize, &'static str);

const LO: u64 = 0x0101_0101_0101_0101;
const HI: u64 = 0x8080_8080_8080_8080;

/// High bit set in the lowest byte of `x` that is a control character, `"`,
/// `\` or DEL. Higher bytes may hold false positives from the borrow, so only
/// the lowest set bit is meaningful.
#[inline(always)]
fn special_mask(x: u64) -> u64 {
    #[inline(always)]
    fn zero(v: u64) -> u64 {
        v.wrapping_sub(LO) & !v
    }
    let quote = zero(x ^ (LO * b'"' as u64));
    let backslash = zero(x ^ (LO * b'\\' as u64));
    let del = zero(x ^ (LO * 0x7F));
    let control = x.wrapping_sub(LO * 0x20) & !x;
    (quote | backslash | del | control) & HI
}

#[inline(always)]
fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\n' | b'\t' | b'\r') {
        i += 1;
    }
    i
}

struct Scanner<'a> {
    b: &'a [u8],
    /// OR of every string byte seen; bit 7 of any byte marks non-ASCII.
    seen: u64,
    noncanon_escape: bool,
    noncanon_number: bool,
    special_float: bool,
    interior_ws: bool,
    shares_line: bool,
    compact_lines: bool,
}

impl Scanner<'_> {
    /// Skip whitespace inside a document.
    #[inline(always)]
    fn ws(&mut self, i: usize) -> usize {
        if self.b.get(i).is_some_and(|&c| c > b' ') {
            return i;
        }
        let end = skip_ws(self.b, i);
        self.interior_ws |= end > i;
        end
    }

    /// Scan a string body starting just after the opening quote; returns the
    /// position after the closing quote.
    #[inline(always)]
    fn string(&mut self, mut i: usize) -> Result<usize, Fault> {
        let b = self.b;
        loop {
            while let Some(chunk) = b.get(i..i + 8) {
                let x = u64::from_le_bytes(chunk.try_into().unwrap());
                let mask = special_mask(x);
                self.seen |= x;
                if mask != 0 {
                    i += (mask.trailing_zeros() / 8) as usize;
                    break;
                }
                i += 8;
            }
            let Some(&c) = b.get(i) else { return Err((b.len(), "Unterminated string")) };
            match c {
                b'"' => return Ok(i + 1),
                b'\\' => i = self.escape(i)?,
                0x7F => {
                    self.noncanon_escape = true;
                    i += 1;
                }
                0..=0x1F => {
                    return Err((i, "Invalid string: control characters from U+0000 through U+001F must be escaped"));
                }
                _ => {
                    self.seen |= c as u64;
                    i += 1;
                }
            }
        }
    }

    /// Validate the escape at `b[i] == '\\'`; returns the position after it.
    #[inline]
    fn escape(&mut self, i: usize) -> Result<usize, Fault> {
        match self.b.get(i + 1) {
            Some(b'"' | b'\\' | b'b' | b'f' | b'n' | b'r' | b't') => Ok(i + 2),
            Some(b'/') => {
                self.noncanon_escape = true;
                Ok(i + 2)
            }
            Some(b'u') => {
                self.noncanon_escape = true;
                let unit = self.hex4(i + 2)?;
                if !(0xD800..0xDC00).contains(&unit) {
                    // A lone low surrogate decodes to U+FFFD, as in jq.
                    return Ok(i + 6);
                }
                const PAIR: &str = "Invalid \\uXXXX\\uXXXX surrogate pair escape";
                if self.b.get(i + 6..i + 8) != Some(b"\\u") {
                    return Err((i, PAIR));
                }
                match self.hex4(i + 8)? {
                    0xDC00..=0xDFFF => Ok(i + 12),
                    _ => Err((i, PAIR)),
                }
            }
            Some(_) => Err((i, "Invalid escape")),
            None => Err((i, "Unterminated string")),
        }
    }

    fn hex4(&self, i: usize) -> Result<u32, Fault> {
        let digits = self.b.get(i..i + 4).ok_or((i, "Invalid \\uXXXX escape"))?;
        digits.iter().try_fold(0, |acc, &d| {
            let v = (d as char).to_digit(16).ok_or((i, "Invalid characters in \\uXXXX escape"))?;
            Ok(acc << 4 | v)
        })
    }

    /// Scan a number, `true`/`false`/`null`, or a special float.
    #[inline(always)]
    fn scalar(&mut self, start: usize) -> Result<usize, Fault> {
        let b = self.b;
        let mut i = start;
        // Plain integers, the overwhelmingly common case.
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i > start && (b[start] != b'0' || i == start + 1) && matches!(b.get(i), Some(b',' | b'}' | b']' | b'\n')) {
            return Ok(i);
        }
        self.scalar_slow(start)
    }

    fn scalar_slow(&mut self, start: usize) -> Result<usize, Fault> {
        let b = self.b;
        // jq reads a run of word/number characters as one token.
        let mut end = start;
        while end < b.len() && (b[end].is_ascii_alphanumeric() || matches!(b[end], b'+' | b'-' | b'.')) {
            end += 1;
        }
        let tok = &b[start..end];
        match tok {
            b"" => Err((start, "Unexpected character")),
            b"true" | b"false" | b"null" => Ok(end),
            _ => {
                let unsigned = tok.strip_prefix(b"-").or_else(|| tok.strip_prefix(b"+")).unwrap_or(tok);
                if is_number(unsigned) {
                    self.noncanon_number |= !is_canonical_number(tok);
                    Ok(end)
                } else if [&b"nan"[..], b"inf", b"infinity"].iter().any(|s| unsigned.eq_ignore_ascii_case(s)) {
                    self.special_float = true;
                    // The sign of a nan means nothing; `-null` is not JSON.
                    self.noncanon_number |= unsigned.len() < tok.len();
                    Ok(end)
                } else if tok[0].is_ascii_alphabetic() {
                    Err((start, "Invalid literal"))
                } else {
                    Err((start, "Invalid numeric literal"))
                }
            }
        }
    }
}

/// `digits [. digits] [e [sign] digits]` with at least one mantissa digit.
fn is_number(tok: &[u8]) -> bool {
    let digits = |mut i: usize| {
        while i < tok.len() && tok[i].is_ascii_digit() {
            i += 1;
        }
        i
    };
    let mut i = digits(0);
    let mut mantissa = i;
    if tok.get(i) == Some(&b'.') {
        let frac = i + 1;
        i = digits(frac);
        mantissa += i - frac;
    }
    if mantissa == 0 {
        return false;
    }
    if matches!(tok.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(tok.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let exp = i;
        i = digits(exp);
        if i == exp {
            return false;
        }
    }
    i == tok.len()
}

/// Whether a lexeme accepted by [`is_number`] is certain to be printed as is.
fn is_canonical_number(tok: &[u8]) -> bool {
    let unsigned = tok.strip_prefix(b"-").unwrap_or(tok);
    let int = unsigned.iter().take_while(|c| c.is_ascii_digit()).count();
    let frac = &unsigned[int..];
    int > 0
        && (int == 1 || unsigned[0] != b'0')
        // `1.` drops the dot, and `0.0000001` may turn scientific.
        && (frac.is_empty() || frac.len() > 1 && !frac.starts_with(b".000000"))
        && !frac.iter().any(|c| matches!(c, b'e' | b'E'))
}

/// Inputs below this size are scanned on the calling thread.
const PARALLEL_MIN_BYTES: usize = 4 << 20;
const MAX_THREADS: usize = 8;

fn threads_for(len: usize) -> usize {
    if len < PARALLEL_MIN_BYTES {
        return 1;
    }
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(MAX_THREADS)
}

/// Cut `b` into up to `threads` chunks, each ending after a newline.
fn split_at_newlines(b: &[u8], threads: usize) -> Vec<&[u8]> {
    let mut chunks = Vec::with_capacity(threads);
    let mut rest = b;
    for left in (2..=threads).rev() {
        let at = rest.len() / left;
        let Some(nl) = memchr::memchr(b'\n', &rest[at..]) else { break };
        let (chunk, tail) = rest.split_at(at + nl + 1);
        chunks.push(chunk);
        rest = tail;
    }
    chunks.push(rest);
    chunks
}

/// Run `f` on every chunk, one thread each, keeping the order. `None` when a
/// thread could not run.
fn in_parallel<T: Send>(chunks: &[&[u8]], f: impl Fn(&[u8]) -> T + Sync) -> Option<Vec<T>> {
    let (&last, others) = chunks.split_last()?;
    let f = &f;
    std::thread::scope(|scope| {
        let workers: Vec<_> = others
            .iter()
            .map(|&chunk| std::thread::Builder::new().spawn_scoped(scope, move || f(chunk)))
            .collect();
        let tail = f(last);
        let mut results = Vec::with_capacity(chunks.len());
        for worker in workers {
            results.push(worker.ok()?.join().ok()?);
        }
        results.push(tail);
        Some(results)
    })
}

/// Check a stream of JSON documents, splitting large inputs across threads.
///
/// If every chunk is a well-formed document stream by itself then so is their
/// concatenation, whatever the framing. If one is not, the input is either
/// malformed or has a document spanning a cut (pretty-printed JSON), and the
/// sequential scan decides.
fn check(b: &[u8]) -> Result<Scan, Malformed> {
    check_with(b, threads_for(b.len()))
}

fn check_with(b: &[u8], threads: usize) -> Result<Scan, Malformed> {
    // Only the input as a whole may start with a byte order mark; such input
    // is not worth a parallel path of its own.
    let bom = if b.starts_with(b"\xEF\xBB\xBF") { 3 } else { 0 };
    if threads < 2 || bom > 0 {
        return scan(b, bom);
    }
    let parts = in_parallel(&split_at_newlines(b, threads), |chunk| scan(chunk, 0).ok());
    let merged = parts.and_then(|parts| parts.into_iter().reduce(|x, y| x.zip(y).map(|(x, y)| x.merge(y))).flatten());
    merged.map_or_else(|| scan(b, bom), |scan| Ok(Scan { chunked: true, ..scan }))
}

impl Scan {
    fn merge(self, y: Scan) -> Scan {
        Scan {
            noncanon_escape: self.noncanon_escape | y.noncanon_escape,
            noncanon_number: self.noncanon_number | y.noncanon_number,
            special_float: self.special_float | y.special_float,
            non_ascii: self.non_ascii | y.non_ascii,
            interior_ws: self.interior_ws | y.interior_ws,
            shares_line: self.shares_line | y.shares_line,
            compact_lines: self.compact_lines & y.compact_lines,
            chunked: false,
        }
    }
}

/// Check a stream of JSON documents, starting at `i`, on the calling thread.
fn scan(b: &[u8], mut i: usize) -> Result<Scan, Malformed> {
    let mut s = Scanner { b, seen: 0, noncanon_escape: false, noncanon_number: false, special_float: false, interior_ws: false, shares_line: false, compact_lines: true };
    // Closing byte of each open container.
    let mut stack: Vec<u8> = Vec::new();
    let mut first = true;
    loop {
        let doc_start = skip_ws(b, i);
        s.compact_lines &= b[i.min(doc_start)..doc_start] == *(if first { &b""[..] } else { b"\n" });
        if doc_start >= b.len() {
            return Ok(Scan {
                noncanon_escape: s.noncanon_escape,
                noncanon_number: s.noncanon_number,
                special_float: s.special_float,
                non_ascii: s.seen & HI != 0,
                interior_ws: s.interior_ws,
                shares_line: s.shares_line,
                compact_lines: s.compact_lines && !s.interior_ws,
                chunked: false,
            });
        }
        if !first && !b[i..doc_start].contains(&b'\n') {
            s.shares_line = true;
        }
        first = false;
        i = document(&mut s, doc_start, &mut stack).map_err(|(at, message)| Malformed { doc_start, at, message })?;
    }
}

/// Scan one document at `i` (not whitespace); returns the position after it.
#[inline]
fn document(s: &mut Scanner, mut i: usize, stack: &mut Vec<u8>) -> Result<usize, Fault> {
    let b = s.b;
    'value: loop {
        // A value starts at `i`.
        if stack.len() >= MAX_JSON_DEPTH {
            return Err((i, "Exceeds depth limit for parsing"));
        }
        match b.get(i) {
            Some(b'"') => i = s.string(i + 1)?,
            Some(b'{') => {
                i = s.ws(i + 1);
                if b.get(i) == Some(&b'}') {
                    i += 1;
                } else {
                    stack.push(b'}');
                    i = key(s, i)?;
                    continue 'value;
                }
            }
            Some(b'[') => {
                i = s.ws(i + 1);
                if b.get(i) == Some(&b']') {
                    i += 1;
                } else {
                    stack.push(b']');
                    continue 'value;
                }
            }
            Some(_) => i = s.scalar(i)?,
            None => return Err((i, "Unexpected end of JSON")),
        }
        // A value ended at `i`: close containers until the next one starts.
        while let Some(&close) = stack.last() {
            i = s.ws(i);
            match b.get(i) {
                Some(b',') => {
                    i = s.ws(i + 1);
                    if close == b'}' {
                        i = key(s, i)?;
                    }
                    continue 'value;
                }
                Some(&c) if c == close => {
                    stack.pop();
                    i += 1;
                }
                Some(_) => return Err((i, if close == b'}' { "Expected ',' or '}'" } else { "Expected ',' or ']'" })),
                None => return Err((i, if close == b'}' { "Unterminated object" } else { "Unterminated array" })),
            }
        }
        return Ok(i);
    }
}

/// Scan `"key" :`; returns the position of the member's value.
#[inline(always)]
fn key(s: &mut Scanner, i: usize) -> Result<usize, Fault> {
    if s.b.get(i) != Some(&b'"') {
        return Err((i, "Expected string key"));
    }
    let i = s.string(i + 1)?;
    let i = s.ws(i);
    if s.b.get(i) != Some(&b':') {
        return Err((i, "Expected ':'"));
    }
    Ok(s.ws(i + 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(input: &str) -> Option<String> {
        prepare(input.as_bytes()).error
    }

    #[test]
    fn accepts_what_jq_reads() {
        for ok in [
            "", " \n", "null", "[]", "{}", "[ ]", "{ }", "-0", "1e5", "1E+5", "nan", "-NaN", "Infinity", "01", "1.",
            ".5", "-.5e3", "+1", "\"a\"\"b\"", "1[]", "[]1", "{\"a\":[1,{\"b\":null}]}", "\u{feff}1",
            "\"\\ud83d\\ude00\\udc00\\/\\b\"",
        ] {
            assert_eq!(message(ok), None, "{ok:?}");
        }
    }

    #[test]
    fn rejects_and_locates_errors() {
        for (bad, at) in [
            ("tru", "line 1, column 1"),
            ("nullnull", "line 1, column 1"),
            ("1\n{\"a\":1,\n \"b\":tru}", "line 3, column 6"),
            ("{\"a\":1,}", "line 1, column 8"),
            ("[1,]", "line 1, column 4"),
            ("[1", "line 1, column 3"),
            ("{\"a\" 1}", "line 1, column 6"),
            ("\"\\q\"", "line 1, column 2"),
            ("\"\\u12\"", "line 1, column 4"),
            ("\"\\ud83d\"", "line 1, column 2"),
            ("\"a\tb\"", "line 1, column 3"),
            ("\"\\\"", "line 1, column 4"),
            ("-", "line 1, column 1"),
            ("1e", "line 1, column 1"),
            ("1.2.3", "line 1, column 1"),
            ("[}", "line 1, column 2"),
            ("]", "line 1, column 1"),
        ] {
            let error = message(bad).unwrap_or_else(|| panic!("accepted {bad:?}"));
            assert!(error.ends_with(at), "{bad:?}: {error}");
        }
    }

    #[test]
    fn keeps_the_documents_before_an_error() {
        let checked = prepare(b"1\n[2] tru");
        assert_eq!((checked.text.as_ref(), checked.error.is_some()), ("1\n[2] ", true));
    }

    #[test]
    fn depth_limit() {
        let nested = |n| "[".repeat(n) + &"]".repeat(n);
        assert_eq!(message(&nested(MAX_JSON_DEPTH)), None);
        assert!(message(&nested(MAX_JSON_DEPTH + 1)).is_some());
    }

    #[test]
    fn invalid_utf8_is_replaced() {
        assert_eq!(prepare(b"\"a\xffb\"").text, "\"a\u{fffd}b\"");
        assert!(prepare(b"\xff").error.is_some());
    }

    #[test]
    fn framing() {
        for (input, expected) in [
            ("1\n2\n", Framing::Lines),
            (" { \"a\" : 1 } \r\n\n[2]", Framing::Lines),
            ("1 2\n", Framing::Free),
            ("{}{}\n", Framing::Free),
            // Documents spanning lines are joined onto one.
            ("1\n{\n\"a\":1}\n", Framing::Lines),
            ("[1,\n2] 3", Framing::Free),
        ] {
            assert_eq!(prepare(input.as_bytes()).framing, expected, "{input:?}");
        }
    }

    #[test]
    fn numbers_are_respelled() {
        for (input, expected) in [
            ("01", "1"),
            ("000", "0"),
            ("-00.10", "-0.10"),
            ("1.", "1"),
            (".5", "0.5"),
            ("-.5e3", "-5E+2"),
            ("+1", "1"),
            ("007.5e2", "7.5E+2"),
            ("1.e5", "1E+5"),
            ("1.50", "1.50"),
            ("-0", "-0"),
            ("-nan", "nan"),
            ("-Infinity", "-Infinity"),
            ("[01,{\"01\":.5}, 1.]", "[1,{\"01\":0.5},1]"),
        ] {
            assert_eq!(prepare(input.as_bytes()).text, expected, "{input:?}");
        }
        assert!(matches!(prepare(b"[1,-2.50,\"01\",true]").text, Cow::Borrowed(_)));
    }

    #[test]
    fn whitespace_inside_documents_is_dropped() {
        for (input, expected) in [
            ("{ \"a b\" : [ 1 , { } ] }\n", "{\"a b\":[1,{}]}\n"),
            (" 1 \t2\n", " 1 \t2\n"),
            // Newlines up to the end of each document stay the same.
            ("1\n{\n\"a\":\n1}\n[\r\n2]", "1\n\n\n{\"a\":1}\n\n[2]"),
        ] {
            assert_eq!(prepare(input.as_bytes()).text, expected, "{input:?}");
        }
    }

    #[test]
    fn parallel_rewrite_matches_sequential() {
        let doc = "{ \"a\" : [ 01 , \"\\u3042\" ] }\n{\n\"b\" : 1.5e3 } 2\n";
        let input = doc.repeat(2 * PARALLEL_MIN_BYTES / doc.len());
        let expected = canonicalize(&input, true);
        assert_eq!(prepare(input.as_bytes()).text.as_bytes(), expected);
        let chunks = split_at_newlines(input.as_bytes(), 5);
        assert_eq!((chunks.len(), chunks.concat() == input.as_bytes()), (5, true));
    }

    #[test]
    fn compact_lines() {
        for (input, expected) in [
            ("{\"a\":[1,2]}\n\"x y\"\n", true),
            ("", true),
            ("1\n2", false),
            ("1\n\n2\n", false),
            ("1 \n", false),
            (" 1\n", false),
            ("1\r\n", false),
            ("1\n2\n3\n{\"a\": 1}\n", false),
            ("[ ]\n", false),
            ("1 2\n", false),
        ] {
            assert_eq!(prepare(input.as_bytes()).compact_lines, expected, "{input:?}");
        }
    }

    /// Wherever the cuts fall, the result must not depend on them.
    #[test]
    fn chunked_check_matches_sequential() {
        for input in [
            "{\"a\":1}\n{\"b\":\"\\/\"}\n{\"c\":\"\u{3042}\"}\n",
            "{\"a\":\n1}\n[1,\n2,\n3]\n",
            "1\n2 3\n4\n",
            "1\n2\ntru\n4\n",
            "\u{feff}1\n2\n",
            "1\n\u{feff}2\n",
            "\n\n\n",
            "",
        ] {
            let sequential = check_with(input.as_bytes(), 1);
            for threads in 2..=9 {
                let chunked = check_with(input.as_bytes(), threads);
                match (sequential, chunked) {
                    (Ok(s), Ok(c)) => {
                        assert_eq!(
                            (s.noncanon_escape, s.interior_ws, s.shares_line, s.compact_lines),
                            (c.noncanon_escape, c.interior_ws, c.shares_line, c.compact_lines),
                            "{input:?}"
                        )
                    }
                    (s, c) => assert_eq!(s, c, "{input:?}"),
                }
            }
        }
    }
}
