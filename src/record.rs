//! Which input document the main loop is on, and whether it failed.
//!
//! Every loop over an input (`json_stream*` in `value.rs`) calls [`enter`]
//! for each document before handing it to a filter, whichever fast path that
//! filter takes. `input_line_number`, the line in error messages, and the exit
//! status all derive from it, so no path has to maintain them.

use std::cell::Cell;
use std::marker::PhantomData;

/// Position in a tracked input. Lines are counted only when asked for.
#[derive(Clone, Copy)]
struct Tracked {
    text: *const u8,
    len: usize,
    /// `lines` newlines precede `counted`.
    counted: usize,
    lines: u64,
}

thread_local! {
    static END: Cell<usize> = const { Cell::new(0) };
    static FAILED: Cell<bool> = const { Cell::new(false) };
    static TRACKED: Cell<Option<Tracked>> = const { Cell::new(None) };
}

/// Move on to the document that ends at byte `end` of the current input.
#[inline(always)]
pub fn enter(end: usize) {
    END.set(end);
    FAILED.set(false);
}

/// Start on a document whose position is not known.
#[inline(always)]
pub fn restart() {
    FAILED.set(false);
}

/// Note that the filter raised an error for the current document.
pub fn fail() {
    FAILED.set(true);
}

/// Whether the current (after the main loop: the last) document failed. jq's
/// exit status reflects the last document only.
pub fn failed() -> bool {
    FAILED.get()
}

/// Makes [`line`] report positions in the borrowed input until dropped.
pub struct LineTracker<'a>(PhantomData<&'a str>);

impl<'a> LineTracker<'a> {
    #[must_use]
    pub fn new(input: &'a str) -> Self {
        END.set(0);
        TRACKED.set(Some(Tracked { text: input.as_ptr(), len: input.len(), counted: 0, lines: 0 }));
        LineTracker(PhantomData)
    }
}

impl Drop for LineTracker<'_> {
    fn drop(&mut self) {
        TRACKED.set(None);
    }
}

/// jq's `input_line_number` for the current document: the newlines read so
/// far, where jq always reads to the end of the document's last line. `None`
/// when no input is being tracked.
pub fn line() -> Option<u64> {
    let mut t = TRACKED.get()?;
    // SAFETY: `LineTracker` borrows the text for as long as `TRACKED` is set,
    // and clears it on drop.
    let text = unsafe { std::slice::from_raw_parts(t.text, t.len) };
    let end = END.get().min(t.len);
    if end < t.counted {
        (t.counted, t.lines) = (0, 0);
    }
    t.lines += memchr::memchr_iter(b'\n', &text[t.counted..end]).count() as u64;
    t.counted = end;
    TRACKED.set(Some(t));
    let line_is_terminated = memchr::memchr(b'\n', &text[end..]).is_some();
    Some(t.lines + line_is_terminated as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_newlines_through_the_end_of_the_line() {
        let text = "1 2\n\n[3]\n4";
        let at = |end| {
            enter(end);
            line()
        };
        assert_eq!(line(), None);
        {
            let _lines = LineTracker::new(text);
            assert_eq!([at(1), at(3), at(8), at(10), at(1)], [Some(1), Some(1), Some(3), Some(3), Some(1)]);
        }
        assert_eq!(line(), None);
    }

    #[test]
    fn a_new_document_clears_the_failure() {
        fail();
        assert!(failed());
        enter(0);
        assert!(!failed());
    }
}
