#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::process::ExitCode;

use ubm_rs::sha256::sha256_hex;
use ubm_rs::unicode_tables::{
    TABLE_PYTHON_VERSION, TABLE_REGEX_VERSION, TABLE_UNICODE_VERSION,
    UNICODE_TABLES_SHA256,
};
use ubm_rs::{chunk_text, normalize_text, Ubm};

const USAGE: &str = "\
ubm-rs: std-only UBM tokenizer

USAGE:
    ubm-rs info --vocab PATH
    ubm-rs fingerprint [--vocab PATH]
    ubm-rs normalize [--text TEXT | --input PATH]
    ubm-rs chunks [--text TEXT | --input PATH]
    ubm-rs encode --vocab PATH [--text TEXT | --input PATH]
    ubm-rs encode-batch --vocab PATH
    ubm-rs decode --vocab PATH [--ids \"ID ...\" | --input PATH]

With neither --text/--ids nor --input, text or ids are read from stdin.
encode prints whitespace-separated token ids on one line.
encode-batch reads frames of u64-LE byte length + UTF-8 bytes from stdin and
writes matching frames of u64-LE token count + u32-LE token ids to stdout;
the vocabulary is loaded once for all frames.
fingerprint prints JSON tokenizer/Unicode/vocabulary metadata.
decode prints the raw decoded UTF-8 text without an added newline.
chunks prints a JSON array of pre-tokenizer chunks.";

#[derive(Default)]
struct Options {
    vocab: Option<String>,
    text: Option<String>,
    input: Option<String>,
    ids: Option<String>,
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut opts = Options::default();
    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--vocab" | "--text" | "--input" | "--ids" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| format!("missing value for {flag}"))?
                    .clone();
                let slot = match flag {
                    "--vocab" => &mut opts.vocab,
                    "--text" => &mut opts.text,
                    "--input" => &mut opts.input,
                    "--ids" => &mut opts.ids,
                    _ => unreachable!(),
                };
                if slot.replace(value).is_some() {
                    return Err(format!("{flag} specified more than once"));
                }
                i += 2;
            }
            "-h" | "--help" => return Err(USAGE.to_string()),
            other => return Err(format!("unexpected argument {other:?}")),
        }
    }
    Ok(opts)
}

fn read_stdin_string() -> Result<String, String> {
    let mut out = String::new();
    io::stdin()
        .read_to_string(&mut out)
        .map_err(|e| format!("cannot read stdin as UTF-8: {e}"))?;
    Ok(out)
}

fn read_input_text(opts: &Options) -> Result<String, String> {
    match (&opts.text, &opts.input) {
        (Some(_), Some(_)) => Err("--text and --input cannot be used together".into()),
        (Some(text), None) => Ok(text.clone()),
        (None, Some(path)) => fs::read_to_string(path)
            .map_err(|e| format!("cannot read input {path}: {e}")),
        (None, None) => read_stdin_string(),
    }
}

fn load_vocab(opts: &Options) -> Result<Ubm, String> {
    let path = opts
        .vocab
        .as_deref()
        .ok_or_else(|| "--vocab PATH is required".to_string())?;
    Ubm::load(path).map_err(|e| e.to_string())
}

fn load_vocab_with_sha(path: &str) -> Result<(Ubm, String), String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read vocabulary {path}: {e}"))?;
    let sha = sha256_hex(&bytes);
    let text = String::from_utf8(bytes)
        .map_err(|e| format!("vocabulary {path} is not valid UTF-8: {e}"))?;
    let ubm = Ubm::from_json_str(&text).map_err(|e| e.to_string())?;
    Ok((ubm, sha))
}

fn run_fingerprint(opts: &Options) -> Result<(), String> {
    if opts.text.is_some() || opts.input.is_some() || opts.ids.is_some() {
        return Err("fingerprint accepts only --vocab PATH".into());
    }
    let mut out = String::from("{");
    out.push_str("\"normalization\":");
    json_string(&mut out, ubm_rs::NORMALIZATION);
    out.push_str(",\"pretokenizer\":");
    json_string(&mut out, ubm_rs::PRETOKENIZER_PATTERN);
    out.push_str(",\"unicode_tables_sha256\":");
    json_string(&mut out, UNICODE_TABLES_SHA256);
    out.push_str(",\"unicode_version\":");
    json_string(&mut out, TABLE_UNICODE_VERSION);
    out.push_str(",\"regex_version\":");
    json_string(&mut out, TABLE_REGEX_VERSION);
    out.push_str(",\"python_version\":");
    json_string(&mut out, TABLE_PYTHON_VERSION);
    if let Some(path) = opts.vocab.as_deref() {
        let (ubm, vocab_sha256) = load_vocab_with_sha(path)?;
        out.push_str(&format!(
            ",\"vocab_sha256\":\"{vocab_sha256}\",\"vocab_version\":{},\"bases\":{},\"active\":{}",
            ubm.vocab_version,
            ubm.len(),
            ubm.active_count()
        ));
    }
    out.push_str("}\n");
    io::stdout()
        .write_all(out.as_bytes())
        .map_err(|e| format!("stdout write failed: {e}"))
}

fn read_exact_or_eof<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    what: &str,
) -> Result<bool, String> {
    if buf.is_empty() {
        return Ok(true);
    }
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => {
                if filled == 0 {
                    return Ok(false);
                }
                return Err(format!("truncated {what}"));
            }
            Ok(n) => filled += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(format!("stdin read failed: {err}")),
        }
    }
    Ok(true)
}

fn run_encode_batch(opts: &Options) -> Result<(), String> {
    if opts.text.is_some() || opts.input.is_some() || opts.ids.is_some() {
        return Err("encode-batch accepts only --vocab PATH".into());
    }
    let ubm = load_vocab(opts)?;
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());

    let mut len_buf = [0u8; 8];
    while read_exact_or_eof(&mut reader, &mut len_buf, "frame header")? {
        let byte_len_u64 = u64::from_le_bytes(len_buf);
        if byte_len_u64 > (1u64 << 32) {
            return Err(format!("frame too large: {byte_len_u64} bytes"));
        }
        let byte_len = byte_len_u64 as usize;
        let mut text_bytes = vec![0u8; byte_len];
        if byte_len > 0
            && !read_exact_or_eof(&mut reader, &mut text_bytes, "frame body")?
        {
            return Err("truncated frame body".into());
        }
        let text = String::from_utf8(text_bytes)
            .map_err(|e| format!("frame is not valid UTF-8: {e}"))?;
        let ids = ubm.encode(&text);
        writer
            .write_all(&(ids.len() as u64).to_le_bytes())
            .map_err(|e| format!("stdout write failed: {e}"))?;
        let mut payload = Vec::with_capacity(ids.len().saturating_mul(4));
        for id in ids {
            payload.extend_from_slice(&id.to_le_bytes());
        }
        writer
            .write_all(&payload)
            .map_err(|e| format!("stdout write failed: {e}"))?;
    }
    writer
        .flush()
        .map_err(|e| format!("stdout flush failed: {e}"))
}

fn append_u32(out: &mut Vec<u8>, mut value: u32) {
    let start = out.len();
    if value == 0 {
        out.push(b'0');
        return;
    }
    while value > 0 {
        out.push(b'0' + (value % 10) as u8);
        value /= 10;
    }
    out[start..].reverse();
}

fn write_token_ids(ids: &[u32]) -> Result<(), String> {
    let mut out = Vec::with_capacity(ids.len().saturating_mul(6).saturating_add(1));
    for (idx, &id) in ids.iter().enumerate() {
        if idx > 0 {
            out.push(b' ');
        }
        append_u32(&mut out, id);
    }
    out.push(b'\n');
    io::stdout()
        .write_all(&out)
        .map_err(|e| format!("stdout write failed: {e}"))
}

fn json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        return Err(USAGE.to_string());
    }
    let command = args[0].as_str();
    if matches!(command, "-h" | "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    if args[1..].iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let opts = parse_options(&args[1..])?;

    match command {
        "info" => {
            let ubm = load_vocab(&opts)?;
            println!("vocab_version: {}", ubm.vocab_version);
            println!("bases: {}", ubm.len());
            println!("active: {}", ubm.active_count());
            Ok(())
        }
        "fingerprint" => run_fingerprint(&opts),
        "encode-batch" => run_encode_batch(&opts),
        "normalize" => {
            if opts.vocab.is_some() || opts.ids.is_some() {
                return Err("normalize accepts only --text/--input".into());
            }
            let text = read_input_text(&opts)?;
            io::stdout()
                .write_all(normalize_text(&text).as_bytes())
                .map_err(|e| format!("stdout write failed: {e}"))
        }
        "chunks" => {
            if opts.vocab.is_some() || opts.ids.is_some() {
                return Err("chunks accepts only --text/--input".into());
            }
            let text = read_input_text(&opts)?;
            let normalized = normalize_text(&text);
            let chunks = chunk_text(&normalized);
            let mut out = String::from("[");
            for (idx, chunk) in chunks.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                json_string(&mut out, chunk);
            }
            out.push_str("]\n");
            io::stdout()
                .write_all(out.as_bytes())
                .map_err(|e| format!("stdout write failed: {e}"))
        }
        "encode" => {
            if opts.ids.is_some() {
                return Err("encode does not accept --ids".into());
            }
            let ubm = load_vocab(&opts)?;
            let text = read_input_text(&opts)?;
            let ids = ubm.encode(&text);
            write_token_ids(&ids)
        }
        "decode" => {
            if opts.text.is_some() {
                return Err("decode accepts --ids or --input, not --text".into());
            }
            let ubm = load_vocab(&opts)?;
            let raw_ids = match (&opts.ids, &opts.input) {
                (Some(_), Some(_)) => {
                    return Err("--ids and --input cannot be used together".into())
                }
                (Some(ids), None) => ids.clone(),
                (None, Some(path)) => fs::read_to_string(path)
                    .map_err(|e| format!("cannot read input {path}: {e}"))?,
                (None, None) => read_stdin_string()?,
            };
            let mut ids = Vec::new();
            for token in raw_ids.split_whitespace() {
                let id = token
                    .parse::<u32>()
                    .map_err(|_| format!("invalid token id {token:?}"))?;
                ids.push(id);
            }
            let decoded = ubm.decode(&ids).map_err(|e| e.to_string())?;
            io::stdout()
                .write_all(decoded.as_bytes())
                .map_err(|e| format!("stdout write failed: {e}"))
        }
        other => Err(format!("unknown command {other:?}\n\n{USAGE}")),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("ubm-rs: {message}");
            ExitCode::FAILURE
        }
    }
}
