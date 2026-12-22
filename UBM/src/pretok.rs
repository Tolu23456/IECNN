//! Exact port of UBM's pre-tokenizer regex:
//!
//! ```text
//!  ?\p{L}+
//! | ?\p{N}{1,3}
//! | ?[^\s\p{L}\p{N}]+
//! |(?:\s+(?!\S))|\s+
//! ```
//!
//! This is a streaming iterator over the fixed pattern: it never builds a
//! `Vec<char>` or per-character table, so encoding a 38 MB corpus does not
//! allocate hundreds of megabytes just to find chunk boundaries.
//!
//! ASCII is scanned directly on bytes through a 128-entry class table; only
//! non-ASCII scalar values decode through `str::chars()` and the Unicode
//! property tables.

use crate::nfc::{is_letter, is_number, is_whitespace};

const CLASS_LETTER: u8 = 1;
const CLASS_NUMBER: u8 = 2;
const CLASS_OTHER: u8 = 3;
const CLASS_WHITESPACE: u8 = 4;

const fn build_ascii_classes() -> [u8; 128] {
    let mut table = [CLASS_OTHER; 128];
    let mut i = 0usize;
    while i < 128 {
        let b = i as u8;
        table[i] = if b.is_ascii_alphabetic() {
            CLASS_LETTER
        } else if b.is_ascii_digit() {
            CLASS_NUMBER
        } else if matches!(b, 0x09..=0x0D | 0x20) {
            CLASS_WHITESPACE
        } else {
            CLASS_OTHER
        };
        i += 1;
    }
    table
}

static ASCII_CLASS: [u8; 128] = build_ascii_classes();

#[inline]
fn class_of_char(ch: char) -> u8 {
    if ch.is_ascii() {
        return ASCII_CLASS[ch as usize];
    }
    if is_letter(ch) {
        CLASS_LETTER
    } else if is_number(ch) {
        CLASS_NUMBER
    } else if is_whitespace(ch) {
        CLASS_WHITESPACE
    } else {
        CLASS_OTHER
    }
}

/// Return the class and end offset of the character at `pos`.
#[inline]
fn class_at(text: &str, pos: usize) -> (u8, usize) {
    let b = text.as_bytes()[pos];
    if b < 0x80 {
        (ASCII_CLASS[b as usize], pos + 1)
    } else {
        let ch = text[pos..]
            .chars()
            .next()
            .expect("pos must point at a character boundary");
        (class_of_char(ch), pos + ch.len_utf8())
    }
}

/// Scan a run of characters in `class`, returning the end byte offset.
#[inline]
fn scan_run(text: &str, start: usize, class: u8) -> usize {
    let bytes = text.as_bytes();
    let mut end = start;
    while end < bytes.len() {
        let b = bytes[end];
        if b < 0x80 {
            if ASCII_CLASS[b as usize] != class {
                break;
            }
            end += 1;
        } else {
            let ch = text[end..]
                .chars()
                .next()
                .expect("end must point at a character boundary");
            if class_of_char(ch) != class {
                break;
            }
            end += ch.len_utf8();
        }
    }
    end
}

/// Scan up to three numbers starting at `start` (which starts at the first
/// number). Returns the end byte offset.
#[inline]
fn scan_number_group(text: &str, start: usize) -> usize {
    let mut end = start;
    for _ in 0..3 {
        if end >= text.len() {
            break;
        }
        let (class, next) = class_at(text, end);
        if class != CLASS_NUMBER {
            break;
        }
        end = next;
    }
    end
}

#[inline]
fn scan_whitespace_run(text: &str, start: usize) -> (usize, usize) {
    let bytes = text.as_bytes();
    let mut end = start;
    let mut last_start = start;
    let mut count = 0usize;
    while end < bytes.len() {
        let (class, next) = if bytes[end] < 0x80 {
            (ASCII_CLASS[bytes[end] as usize], end + 1)
        } else {
            let ch = text[end..]
                .chars()
                .next()
                .expect("end must point at a character boundary");
            (class_of_char(ch), end + ch.len_utf8())
        };
        if class != CLASS_WHITESPACE {
            break;
        }
        last_start = end;
        end = next;
        count += 1;
    }
    (end, if count >= 2 { last_start } else { end })
}

#[inline]
fn match_chunk(text: &str, start: usize) -> usize {
    let len = text.len();
    let (first_class, after_first) = class_at(text, start);

    // Branches with an optional leading ASCII space (branches 1-3).
    if first_class == CLASS_WHITESPACE
        && text.as_bytes()[start] == b' '
        && after_first < len
    {
        let (second_class, after_second) = class_at(text, after_first);
        if second_class == CLASS_LETTER {
            return scan_run(text, after_second, CLASS_LETTER);
        }
        if second_class == CLASS_NUMBER {
            return scan_number_group(text, after_first);
        }
        if second_class == CLASS_OTHER {
            return scan_run(text, after_second, CLASS_OTHER);
        }
    }

    // Branch 1 without a leading space.
    if first_class == CLASS_LETTER {
        return scan_run(text, after_first, CLASS_LETTER);
    }

    // Branch 2 without a leading space: up to 3 numbers.
    if first_class == CLASS_NUMBER {
        return scan_number_group(text, start);
    }

    // Branch 3 without a leading space.
    if first_class == CLASS_OTHER {
        return scan_run(text, after_first, CLASS_OTHER);
    }

    // Branches 4/5: "(?:\s+(?!\S))|\s+".
    if first_class == CLASS_WHITESPACE {
        let (run_end, chunk_end) = scan_whitespace_run(text, start);
        if run_end == len {
            // The whitespace run reaches the end: \s+(?!\S) takes all of it.
            return run_end;
        }
        // If the run is longer than one character, branch 4 leaves the final
        // whitespace for the next chunk. A one-character run makes branch 4
        // fail and branch 5 consumes that character.
        return chunk_end;
    }

    // Unreachable for Unicode scalar values, but mirrors findall skipping a
    // position it cannot match.
    after_first
}

/// Streaming pre-tokenizer over already-NFC-normalized text.
pub struct ChunkIter<'a> {
    text: &'a str,
    pos: usize,
}

impl<'a> ChunkIter<'a> {
    #[inline]
    pub fn new(text: &'a str) -> Self {
        ChunkIter { text, pos: 0 }
    }
}

impl<'a> Iterator for ChunkIter<'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let start = self.pos;
        if start >= self.text.len() {
            return None;
        }
        let end = match_chunk(self.text, start);
        debug_assert!(end > start);
        self.pos = end;
        Some(&self.text[start..end])
    }
}

/// Split `text` into pre-tokenizer chunks. `text` should already be NFC.
///
/// Prefer `ChunkIter` when streaming through a document so no slice vector is
/// allocated.
pub fn chunk_text(text: &str) -> Vec<&str> {
    ChunkIter::new(text).collect()
}
