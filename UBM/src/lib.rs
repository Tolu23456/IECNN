#![forbid(unsafe_code)]

//! Std-only Rust implementation of UBM tokenization.
//!
//! This is a drop-in implementation of the tokenizer in `UBM/tokenizer.py`:
//! NFC normalization, the fixed pre-tokenizer, greedy creation-order merges,
//! byte expansion and lossy UTF-8 decoding.

pub mod json;
pub mod nfc;
pub mod pairmap;
pub mod pretok;
pub mod sha256;
pub mod unicode_tables;

use std::borrow::Cow;
use std::fmt;
use std::fs;
use std::path::Path;

use crate::pairmap::PairMap;

pub const NUM_BYTES: usize = 256;
pub const FIRST_SPECIAL_ID: u32 = 256;
pub const FIRST_LEARNED_ID: u32 = 264;
pub const NORMALIZATION: &str = "NFC";
pub const PRETOKENIZER_PATTERN: &str =
    r" ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|(?:\s+(?!\S))|\s+";
pub const SPECIAL_TOKENS: [&str; 8] = [
    "<pad>", "<bos>", "<eos>", "<sep>", "<mask>", "<r1>", "<r2>", "<r3>",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UbmError(pub String);

impl fmt::Display for UbmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UbmError {}

impl From<json::JsonError> for UbmError {
    fn from(err: json::JsonError) -> Self {
        UbmError(err.to_string())
    }
}

impl From<std::io::Error> for UbmError {
    fn from(err: std::io::Error) -> Self {
        UbmError(err.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseRecord {
    pub id: u32,
    pub bytes: Vec<u8>,
    pub parts: Option<(u32, u32)>,
    pub active: bool,
}

#[derive(Debug, Clone)]
pub struct Ubm {
    pub vocab_version: i64,
    pub bases: Vec<BaseRecord>,
    pair_to_merged: PairMap,
    all_active: bool,
}

#[inline]
fn pair_key(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | right as u64
}

impl Ubm {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, UbmError> {
        let text = fs::read_to_string(path.as_ref()).map_err(|e| {
            UbmError(format!(
                "cannot read vocabulary {}: {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, UbmError> {
        let parsed = json::parse_vocab(text)?;
        let vocab_version = parsed.vocab_version;

        let mut bases = Vec::with_capacity(parsed.bases.len());
        for (index, item) in parsed.bases.into_iter().enumerate() {
            let id = item.id;
            if id < 0 || id as usize != index {
                return Err(UbmError(format!(
                    "base {index} has id {id}; expected sequential ids"
                )));
            }
            let bytes = decode_base64(&item.bytes)
                .map_err(|msg| UbmError(format!("base {index} has invalid base64: {msg}")))?;
            let parts = match item.parts {
                None => None,
                Some((left, right)) => {
                    if left < 0 || right < 0 {
                        return Err(UbmError(format!("base {index} has negative part id")));
                    }
                    Some((left as u32, right as u32))
                }
            };
            bases.push(BaseRecord {
                id: index as u32,
                bytes,
                parts,
                active: item.active,
            });
        }

        let len = bases.len() as u32;
        for (index, rec) in bases.iter().enumerate() {
            if let Some((left, right)) = rec.parts {
                if left >= len || right >= len {
                    return Err(UbmError(format!(
                        "base {index} parts ({left},{right}) reference missing base (vocab size {len})"
                    )));
                }
            }
        }

        let mut pair_to_merged =
            PairMap::with_capacity_for(bases.iter().filter(|b| b.parts.is_some()).count());
        for rec in &bases {
            if let Some((left, right)) = rec.parts {
                // Matches Python's load: later records overwrite earlier ones.
                pair_to_merged.insert(pair_key(left, right), rec.id);
            }
        }
        let all_active = bases.iter().all(|b| b.active);

        Ok(Ubm {
            vocab_version,
            bases,
            pair_to_merged,
            all_active,
        })
    }

    pub fn len(&self) -> usize {
        self.bases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bases.is_empty()
    }

    pub fn active_count(&self) -> usize {
        self.bases.iter().filter(|b| b.active).count()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        // ASCII needs no normalization allocation or scan; non-ASCII streams
        // through the small-segment NFC normalizer.
        let normalized: Cow<'_, str> = if text.is_ascii() {
            Cow::Borrowed(text)
        } else {
            Cow::Owned(nfc::normalize(text))
        };
        let mut out = Vec::with_capacity(text.len() / 3);
        let mut seq: Vec<u32> = Vec::with_capacity(32);
        if self.all_active {
            for chunk in pretok::ChunkIter::new(&normalized) {
                seq.clear();
                seq.extend(chunk.bytes().map(u32::from));
                self.apply_merges_all_active(&mut seq);
                out.extend_from_slice(&seq);
            }
        } else {
            for chunk in pretok::ChunkIter::new(&normalized) {
                seq.clear();
                seq.extend(chunk.bytes().map(u32::from));
                self.apply_merges_checked(&mut seq);
                out.extend_from_slice(&seq);
            }
        }
        out
    }

    #[inline]
    fn replace_pair_in_place(seq: &mut Vec<u32>, left: u32, right: u32, merged: u32) {
        let len = seq.len();
        let mut read = 0usize;
        let mut write = 0usize;
        while read < len {
            if read + 1 < len && seq[read] == left && seq[read + 1] == right {
                seq[write] = merged;
                write += 1;
                read += 2;
            } else {
                if write != read {
                    seq[write] = seq[read];
                }
                write += 1;
                read += 1;
            }
        }
        seq.truncate(write);
    }

    fn apply_merges_all_active(&self, seq: &mut Vec<u32>) {
        loop {
            let mut best = u32::MAX;
            for pair in seq.windows(2) {
                let merged = self.pair_to_merged.get_pair(pair[0], pair[1]);
                if merged < best {
                    best = merged;
                    if merged == FIRST_LEARNED_ID {
                        break;
                    }
                }
            }
            if best == u32::MAX {
                return;
            }
            let (left, right) = self.bases[best as usize]
                .parts
                .expect("pair_to_merged only contains records with parts");
            Self::replace_pair_in_place(seq, left, right, best);
        }
    }

    fn apply_merges_checked(&self, seq: &mut Vec<u32>) {
        loop {
            let mut best = u32::MAX;
            for pair in seq.windows(2) {
                let (left, right) = (pair[0], pair[1]);
                let merged = self.pair_to_merged.get_pair(left, right);
                if merged < best
                    && self.bases[merged as usize].active
                    && self.bases[left as usize].active
                    && self.bases[right as usize].active
                {
                    best = merged;
                    if merged == FIRST_LEARNED_ID {
                        break;
                    }
                }
            }
            if best == u32::MAX {
                return;
            }
            let (left, right) = self.bases[best as usize]
                .parts
                .expect("pair_to_merged only contains records with parts");
            Self::replace_pair_in_place(seq, left, right, best);
        }
    }

    pub fn expand(&self, base_id: u32) -> Result<Vec<u8>, UbmError> {
        if base_id as usize >= self.bases.len() {
            return Err(UbmError(format!(
                "base id {base_id} out of range (vocab size {})",
                self.bases.len()
            )));
        }
        let mut out = Vec::new();
        let mut stack = vec![base_id];
        let mut steps = 0usize;
        let limit = self.bases.len().saturating_mul(8).max(1024);
        while let Some(id) = stack.pop() {
            steps += 1;
            if steps > limit {
                return Err(UbmError("base expansion exceeded recursion/cycle limit".into()));
            }
            let rec = &self.bases[id as usize];
            if let Some((left, right)) = rec.parts {
                stack.push(right);
                stack.push(left);
            } else {
                out.extend_from_slice(&rec.bytes);
            }
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, UbmError> {
        let mut raw = Vec::new();
        for &id in ids {
            raw.extend(self.expand(id)?);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    pub fn parts(&self, base_id: u32) -> Result<Option<(u32, u32)>, UbmError> {
        self.bases
            .get(base_id as usize)
            .map(|rec| rec.parts)
            .ok_or_else(|| {
                UbmError(format!(
                    "base id {base_id} out of range (vocab size {})",
                    self.bases.len()
                ))
            })
    }
}

pub fn normalize_text(text: &str) -> String {
    nfc::normalize(text)
}

pub fn chunk_text(text: &str) -> Vec<&str> {
    pretok::chunk_text(text)
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    let clean_storage;
    let clean: &[u8] = if bytes.iter().any(|b| b.is_ascii_whitespace()) {
        let mut filtered: Vec<u8> = Vec::with_capacity(bytes.len());
        for &b in bytes {
            if !b.is_ascii_whitespace() {
                filtered.push(b);
            }
        }
        clean_storage = filtered;
        &clean_storage
    } else {
        bytes
    };
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if clean.len() % 4 != 0 {
        return Err("length is not a multiple of 4".into());
    }
    #[inline]
    fn value(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let blocks = clean.len() / 4;
    let mut out = Vec::with_capacity(blocks * 3);
    for (block_index, block) in clean.chunks_exact(4).enumerate() {
        let last = block_index + 1 == blocks;
        let pad = if last {
            block.iter().rev().take_while(|&&b| b == b'=').count()
        } else {
            0
        };
        if pad > 2 || (pad > 0 && block[..4 - pad].iter().any(|&b| b == b'=')) {
            return Err("invalid padding".into());
        }
        let mut vals = [0u8; 4];
        for i in 0..4 - pad {
            vals[i] = value(block[i]).ok_or_else(|| "invalid base64 character".to_string())?;
        }
        out.push((vals[0] << 2) | (vals[1] >> 4));
        if pad < 2 {
            out.push((vals[1] << 4) | (vals[2] >> 2));
        }
        if pad < 1 {
            out.push((vals[2] << 6) | vals[3]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes_and_validates() {
        assert_eq!(decode_base64("").unwrap(), b"");
        assert_eq!(decode_base64("IHQ=").unwrap(), b" t");
        assert_eq!(decode_base64("AA==").unwrap(), b"\0");
        assert_eq!(decode_base64("////").unwrap(), b"\xff\xff\xff");
        assert!(decode_base64("A===").is_err());
    }

    #[test]
    fn nfc_handles_decomposition_ordering_and_hangul() {
        assert_eq!(nfc::normalize("e\u{0301}"), "\u{00e9}");
        assert_eq!(nfc::normalize("e\u{0301}\u{0327}"), "\u{0229}\u{0301}");
        assert_eq!(nfc::normalize("s\u{0323}\u{0307}"), "\u{1e69}");
        assert_eq!(nfc::normalize("\u{1e63}\u{0307}"), "\u{1e69}");
        assert_eq!(nfc::normalize("\u{1100}\u{1161}\u{11a8}"), "\u{ac01}");
        assert_eq!(nfc::normalize("\u{2126}"), "\u{03a9}");
        assert_eq!(nfc::normalize("\u{0041}\u{030a}\u{0301}"), "\u{01fa}");
    }

    #[test]
    fn pretokenizer_matches_reference_examples() {
        assert_eq!(chunk_text("  abc"), vec![" ", " abc"]);
        assert_eq!(chunk_text("abc  "), vec!["abc", "  "]);
        assert_eq!(chunk_text("12 3456"), vec!["12", " 345", "6"]);
        assert_eq!(chunk_text("a \t b"), vec!["a", " \t", " b"]);
        assert_eq!(chunk_text("a\n\nb"), vec!["a", "\n", "\n", "b"]);
        assert_eq!(chunk_text("1234"), vec!["123", "4"]);
    }
}
