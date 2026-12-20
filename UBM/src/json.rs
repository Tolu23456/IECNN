//! Minimal JSON reader specialized for UBM vocabulary files.
//!
//! The crate has no external dependencies and does not need to build a generic
//! JSON DOM just to load a vocabulary. This parser still handles arbitrary key
//! order, standard string escapes, and ignores unknown fields, while writing
//! vocabulary records directly and keeping peak allocation low.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawBase {
    pub id: i64,
    pub bytes: String,
    pub parts: Option<(i64, i64)>,
    pub active: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedVocab {
    pub vocab_version: i64,
    pub bases: Vec<RawBase>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    pub offset: usize,
    pub message: String,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON error at byte {}: {}", self.offset, self.message)
    }
}

impl std::error::Error for JsonError {}

pub fn parse_vocab(input: &str) -> Result<ParsedVocab, JsonError> {
    let mut parser = Parser { input, pos: 0 };
    parser.skip_ws();
    parser.expect_byte(b'{')?;
    parser.skip_ws();

    let mut vocab_version: Option<i64> = None;
    let mut bases: Option<Vec<RawBase>> = None;

    if parser.peek() == Some(b'}') {
        parser.pos += 1;
    } else {
        loop {
            parser.skip_ws();
            let key = parser.parse_string()?;
            parser.skip_ws();
            parser.expect_byte(b':')?;
            parser.skip_ws();
            match key.as_str() {
                "vocab_version" => vocab_version = Some(parser.parse_number()?),
                "bases" => bases = Some(parser.parse_bases()?),
                _ => parser.skip_value()?,
            }
            parser.skip_ws();
            match parser.next_byte() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(parser.error("expected ',' or '}'")),
            }
        }
    }
    parser.skip_ws();
    if parser.pos != parser.input.len() {
        return Err(parser.error("trailing characters after JSON value"));
    }

    let vocab_version =
        vocab_version.ok_or_else(|| parser.error("vocabulary missing integer vocab_version"))?;
    let bases = bases.ok_or_else(|| parser.error("vocabulary missing bases array"))?;
    Ok(ParsedVocab {
        vocab_version,
        bases,
    })
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn error(&self, message: impl Into<String>) -> JsonError {
        JsonError {
            offset: self.pos,
            message: message.into(),
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.input.as_bytes().get(self.pos).copied()
    }

    #[inline]
    fn next_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn skip_ws(&mut self) {
        let bytes = self.input.as_bytes();
        while self.pos < bytes.len() {
            match bytes[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn expect_byte(&mut self, expected: u8) -> Result<(), JsonError> {
        match self.next_byte() {
            Some(b) if b == expected => Ok(()),
            _ => Err(self.error(format!("expected {:?}", expected as char))),
        }
    }

    fn parse_bases(&mut self) -> Result<Vec<RawBase>, JsonError> {
        self.expect_byte(b'[')?;
        let mut bases = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(bases);
        }
        loop {
            self.skip_ws();
            bases.push(self.parse_base()?);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b']') => return Ok(bases),
                _ => return Err(self.error("expected ',' or ']'")),
            }
        }
    }

    fn parse_base(&mut self) -> Result<RawBase, JsonError> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut id: Option<i64> = None;
        let mut bytes: Option<String> = None;
        let mut parts: Option<(i64, i64)> = None;
        let mut active: Option<bool> = None;

        if self.peek() == Some(b'}') {
            self.pos += 1;
        } else {
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.skip_ws();
                self.expect_byte(b':')?;
                self.skip_ws();
                match key.as_str() {
                    "id" => id = Some(self.parse_number()?),
                    "bytes" => bytes = Some(self.parse_string()?),
                    "parts" => parts = self.parse_parts()?,
                    "active" => active = Some(self.parse_bool()?),
                    _ => self.skip_value()?,
                }
                self.skip_ws();
                match self.next_byte() {
                    Some(b',') => continue,
                    Some(b'}') => break,
                    _ => return Err(self.error("expected ',' or '}'")),
                }
            }
        }

        Ok(RawBase {
            id: id.ok_or_else(|| self.error("base missing integer id"))?,
            bytes: bytes.ok_or_else(|| self.error("base missing string bytes"))?,
            parts,
            active: active.ok_or_else(|| self.error("base missing bool active"))?,
        })
    }

    fn parse_parts(&mut self) -> Result<Option<(i64, i64)>, JsonError> {
        match self.peek() {
            Some(b'n') => {
                self.parse_literal("null")?;
                Ok(None)
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                let left = self.parse_number()?;
                self.skip_ws();
                self.expect_byte(b',')?;
                self.skip_ws();
                let right = self.parse_number()?;
                self.skip_ws();
                self.expect_byte(b']')?;
                Ok(Some((left, right)))
            }
            _ => Err(self.error("parts must be null or [left,right]")),
        }
    }

    fn parse_bool(&mut self) -> Result<bool, JsonError> {
        match self.peek() {
            Some(b't') => {
                self.parse_literal("true")?;
                Ok(true)
            }
            Some(b'f') => {
                self.parse_literal("false")?;
                Ok(false)
            }
            _ => Err(self.error("expected boolean")),
        }
    }

    fn parse_literal(&mut self, literal: &str) -> Result<(), JsonError> {
        if self.input[self.pos..].starts_with(literal) {
            self.pos += literal.len();
            Ok(())
        } else {
            Err(self.error(format!("expected {literal}")))
        }
    }

    fn parse_number(&mut self) -> Result<i64, JsonError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.error("expected integer")),
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(self.error("non-integer numbers are not used by UBM vocab files"));
        }
        self.input[start..self.pos]
            .parse::<i64>()
            .map_err(|_| self.error("integer out of range"))
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        loop {
            let start = self.pos;
            let bytes = self.input.as_bytes();
            while self.pos < bytes.len() {
                let b = bytes[self.pos];
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            if self.pos > start {
                out.push_str(&self.input[start..self.pos]);
            }
            match self.peek() {
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.pos += 1;
                    let Some(esc) = self.next_byte() else {
                        return Err(self.error("unterminated escape"));
                    };
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let first = self.parse_hex4()?;
                            let cp = if (0xD800..=0xDBFF).contains(&first) {
                                if self.next_byte() != Some(b'\\')
                                    || self.next_byte() != Some(b'u')
                                {
                                    return Err(self.error("expected low surrogate escape"));
                                }
                                let second = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&second) {
                                    return Err(self.error("invalid low surrogate"));
                                }
                                0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00)
                            } else if (0xDC00..=0xDFFF).contains(&first) {
                                return Err(self.error("unexpected low surrogate"));
                            } else {
                                first
                            };
                            let Some(ch) = char::from_u32(cp) else {
                                return Err(self.error("invalid Unicode scalar value"));
                            };
                            out.push(ch);
                        }
                        _ => return Err(self.error("invalid escape")),
                    }
                }
                Some(0x00..=0x1F) => {
                    return Err(self.error("unescaped control character in string"))
                }
                None => return Err(self.error("unterminated string")),
                Some(_) => unreachable!(),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, JsonError> {
        let mut value = 0u32;
        for _ in 0..4 {
            let Some(b) = self.next_byte() else {
                return Err(self.error("unterminated Unicode escape"));
            };
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(self.error("invalid hex digit in Unicode escape")),
            };
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn skip_string(&mut self) -> Result<(), JsonError> {
        self.expect_byte(b'"')?;
        loop {
            let Some(b) = self.peek() else {
                return Err(self.error("unterminated string"));
            };
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(());
                }
                b'\\' => {
                    self.pos += 1;
                    match self.next_byte() {
                        Some(b'u') => {
                            self.parse_hex4()?;
                        }
                        Some(_) => {}
                        None => return Err(self.error("unterminated escape")),
                    }
                }
                0x00..=0x1F => {
                    return Err(self.error("unescaped control character in string"))
                }
                _ => self.pos += 1,
            }
        }
    }

    fn skip_value(&mut self) -> Result<(), JsonError> {
        match self.peek() {
            Some(b'n') => self.parse_literal("null"),
            Some(b't') => self.parse_literal("true"),
            Some(b'f') => self.parse_literal("false"),
            Some(b'"') => self.skip_string(),
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    self.skip_value()?;
                    self.skip_ws();
                    match self.next_byte() {
                        Some(b',') => continue,
                        Some(b']') => return Ok(()),
                        _ => return Err(self.error("expected ',' or ']'")),
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    self.skip_string()?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    self.skip_ws();
                    self.skip_value()?;
                    self.skip_ws();
                    match self.next_byte() {
                        Some(b',') => continue,
                        Some(b'}') => return Ok(()),
                        _ => return Err(self.error("expected ',' or '}'")),
                    }
                }
            }
            Some(b'-') | Some(b'0'..=b'9') => {
                while matches!(
                    self.peek(),
                    Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                ) {
                    self.pos += 1;
                }
                Ok(())
            }
            Some(_) => Err(self.error("unexpected character")),
            None => Err(self.error("unexpected end of input")),
        }
    }
}
