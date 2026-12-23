//! Pretty-printing at the output boundary.
//!
//! The binary's many fast paths each append finished bytes to a buffer. When
//! every one of them had to honour the output layout itself, some printed a
//! fixed two-space indent and others printed compact JSON regardless. So they
//! only ever produce `-c` output, one JSON value per line, and this writer
//! lays it out on the way to stdout.

use std::io::{self, Write};

/// How to lay out each output value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Pass bytes through untouched.
    Verbatim,
    /// Reformat every line, which must hold one compact JSON value.
    Pretty { indent: usize, tab: bool },
}

/// Formatted output is handed on whenever this much has accumulated.
const FLUSH_BYTES: usize = 1 << 16;

pub struct LayoutWriter<W: Write> {
    inner: W,
    layout: Layout,
    /// Start of a line whose end has not been written yet.
    partial: Vec<u8>,
    formatted: Vec<u8>,
}

impl<W: Write> LayoutWriter<W> {
    pub fn new(inner: W, layout: Layout) -> Self {
        LayoutWriter { inner, layout, partial: Vec::new(), formatted: Vec::new() }
    }

    fn write_pretty(&mut self, mut bytes: &[u8], indent: usize, tab: bool) -> io::Result<()> {
        while let Some(nl) = memchr::memchr(b'\n', bytes) {
            let line = if self.partial.is_empty() {
                &bytes[..nl]
            } else {
                self.partial.extend_from_slice(&bytes[..nl]);
                &self.partial
            };
            push_pretty(&mut self.formatted, line, indent, tab);
            self.formatted.push(b'\n');
            self.partial.clear();
            bytes = &bytes[nl + 1..];
            if self.formatted.len() >= FLUSH_BYTES {
                self.inner.write_all(&self.formatted)?;
                self.formatted.clear();
            }
        }
        self.partial.extend_from_slice(bytes);
        self.inner.write_all(&self.formatted)?;
        self.formatted.clear();
        Ok(())
    }
}

impl<W: Write> Write for LayoutWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.write_all(bytes)?;
        Ok(bytes.len())
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        match self.layout {
            Layout::Verbatim => self.inner.write_all(bytes),
            Layout::Pretty { indent, tab } => self.write_pretty(bytes, indent, tab),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Append one line of `-c` output to `out`, laid out over several lines.
///
/// `line` is trusted to be compact JSON. A `--seq` record separator in front
/// of the value is copied like any other byte between tokens.
fn push_pretty(out: &mut Vec<u8>, line: &[u8], indent: usize, tab: bool) {
    if !matches!(line.last(), Some(b'}' | b']')) {
        out.extend_from_slice(line);
        return;
    }
    let (fill, width) = if tab { (b'\t', 1) } else { (b' ', indent) };
    let break_line = |out: &mut Vec<u8>, depth: usize| {
        out.push(b'\n');
        out.resize(out.len() + depth * width, fill);
    };
    let mut depth = 0;
    // `line[run..i]` is copied unchanged.
    let mut run = 0;
    let mut i = 0;
    while i < line.len() {
        match line[i] {
            b'"' => {
                i += 1;
                while line[i] != b'"' {
                    i += if line[i] == b'\\' { 2 } else { 1 };
                }
                i += 1;
            }
            b'{' | b'[' => {
                i += 1;
                if matches!(line[i], b'}' | b']') {
                    i += 1;
                } else {
                    out.extend_from_slice(&line[run..i]);
                    run = i;
                    depth += 1;
                    break_line(out, depth);
                }
            }
            b'}' | b']' => {
                out.extend_from_slice(&line[run..i]);
                run = i;
                i += 1;
                depth -= 1;
                break_line(out, depth);
            }
            b',' => {
                i += 1;
                out.extend_from_slice(&line[run..i]);
                run = i;
                break_line(out, depth);
            }
            b':' => {
                i += 1;
                out.extend_from_slice(&line[run..i]);
                run = i;
                out.push(b' ');
            }
            _ => i += 1,
        }
    }
    out.extend_from_slice(&line[run..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUT: &[u8] = b"{\"a\":[1,{}],\"b\":\"x, y]\"}\n[]\n\"\\\"]\"\n3\n";

    fn write_in_pieces(layout: Layout, size: usize) -> String {
        let mut writer = LayoutWriter::new(Vec::new(), layout);
        for piece in INPUT.chunks(size) {
            writer.write_all(piece).unwrap();
        }
        String::from_utf8(writer.inner).unwrap()
    }

    #[test]
    fn layout_does_not_depend_on_write_boundaries() {
        let one = Layout::Pretty { indent: 1, tab: false };
        let expected = "{\n \"a\": [\n  1,\n  {}\n ],\n \"b\": \"x, y]\"\n}\n[]\n\"\\\"]\"\n3\n";
        for size in 1..=INPUT.len() {
            assert_eq!(write_in_pieces(one, size), expected, "pieces of {size}");
        }
    }

    #[test]
    fn tab_and_verbatim() {
        let tab = write_in_pieces(Layout::Pretty { indent: 2, tab: true }, 7);
        assert_eq!(tab, "{\n\t\"a\": [\n\t\t1,\n\t\t{}\n\t],\n\t\"b\": \"x, y]\"\n}\n[]\n\"\\\"]\"\n3\n");
        assert_eq!(write_in_pieces(Layout::Verbatim, 7).as_bytes(), INPUT);
    }
}
