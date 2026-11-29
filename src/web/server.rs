//! Tiny std-only HTTP/1.1 server for the chat UI and generation API.

use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use crate::core::Result;
use crate::json::{Item, Json};
use crate::runtime::generate::{generate_stream, generate_stream_with_reasoning, Event, Stats};
use crate::runtime::types::Weights;

const MAX_HEADERS: usize = 8 * 1024;
const MAX_BODY: usize = 1024 * 1024;
const MAX_TOKENS: usize = 8192;

/// The generation worker is the only thread that ever touches these weights.
/// Raw CUDA buffer pointers inside the GPU workspace are not `Send` by type,
/// but ownership is transferred once before the worker starts.
struct SendWeights(Weights);
unsafe impl Send for SendWeights {}

enum GenKind {
    Chat { streaming: bool },
    OpenAi,
}

/// Serve `weights` on an already-bound listener until the process exits.
///
/// Status and static files are answered on the accept loop. Generation is
/// serialized in one worker thread so a long reply never blocks `/api/status`.
pub fn serve(listener: TcpListener, weights: Weights, model_path: String, gpu: String) {
    let (tx, rx) = mpsc::channel::<(TcpStream, Vec<u8>, GenKind, String)>();

    let owned = SendWeights(weights);
    std::thread::spawn(move || {
        for (stream, body, kind, model) in rx {
            let result = match kind {
                GenKind::Chat { streaming } => {
                    chat(&stream, &owned.0, &body, streaming)
                }
                GenKind::OpenAi => openai_chat(&stream, &owned.0, &body, &model),
            };
            if let Err(err) = result {
                if !matches!(
                    err.kind(),
                    io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset
                ) {
                    eprintln!("generation error: {err}");
                }
            }
        }
    });

    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(stream) => stream,
            Err(err) => {
                eprintln!("accept error: {err}");
                continue;
            }
        };
        let (method, path, body) = match read_request(&stream) {
            Ok(request) => request,
            Err(err) => {
                if !matches!(err.kind(), io::ErrorKind::UnexpectedEof | io::ErrorKind::TimedOut) {
                    eprintln!("request error: {err}");
                }
                continue;
            }
        };

        let result = match (method.as_str(), path.as_str()) {
            ("GET", "/") => serve_file(&stream, "index.html", "text/html; charset=utf-8"),
            ("GET", "/style.css") => serve_file(&stream, "style.css", "text/css; charset=utf-8"),
            ("GET", "/app.js") => {
                serve_file(&stream, "app.js", "application/javascript; charset=utf-8")
            }
            ("GET", "/api/status") => {
                let json = Json::object_from(vec![
                    Item::new("model", model_path.clone()),
                    Item::new("ready", true),
                    Item::new("gpu", gpu.clone()),
                ]);
                respond_json(&stream, "200 OK", &json)
            }
            ("GET", "/v1/models") => models(&stream, &model_path),
            ("POST", "/api/chat") => {
                match tx.send((stream, body, GenKind::Chat { streaming: false }, model_path.clone()))
                {
                    Ok(()) => Ok(()),
                    Err(_) => Err(io::Error::new(io::ErrorKind::Other, "generation worker stopped")),
                }
            }
            ("POST", "/api/chat/stream") => {
                match tx.send((stream, body, GenKind::Chat { streaming: true }, model_path.clone()))
                {
                    Ok(()) => Ok(()),
                    Err(_) => Err(io::Error::new(io::ErrorKind::Other, "generation worker stopped")),
                }
            }
            ("POST", "/v1/chat/completions") => {
                match tx.send((stream, body, GenKind::OpenAi, model_path.clone())) {
                    Ok(()) => Ok(()),
                    Err(_) => Err(io::Error::new(io::ErrorKind::Other, "generation worker stopped")),
                }
            }
            _ => respond(
                &stream,
                "404 Not Found",
                "text/plain; charset=utf-8",
                b"Not Found\n",
            ),
        };
        if let Err(err) = result {
            if !matches!(err.kind(), io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset) {
                eprintln!("connection error: {err}");
            }
        }
    }
}

fn read_request(stream: &TcpStream) -> io::Result<(String, String, Vec<u8>)> {
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    let mut reader = BufReader::new(stream);

    let mut head = Vec::new();
    loop {
        if reader.read_until(b'\n', &mut head)? == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty request"));
        }
        if head.ends_with(b"\r\n\r\n") || head.ends_with(b"\n\n") {
            break;
        }
        if head.len() > MAX_HEADERS {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "headers too large"));
        }
    }

    let head = String::from_utf8_lossy(&head);
    let request_line = head.lines().next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("");
    let path = target.split('?').next().unwrap_or(target).to_string();

    let mut content_length = 0usize;
    for line in head.lines().skip(1) {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_length > MAX_BODY {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "body too large"));
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body)?;
    Ok((method, path, body))
}

fn models(stream: &TcpStream, model_path: &str) -> io::Result<()> {
    let json = Json::object_from(vec![
        Item::new("object", "list"),
        Item::new(
            "data",
            Json::array_from(vec![Json::object_from(vec![
                Item::new("id", model_path),
                Item::new("object", "model"),
                Item::new("owned_by", "local"),
            ])]),
        ),
    ]);
    respond_json(stream, "200 OK", &json)
}

const THINK_DRAFT_TOKENS: usize = 96;
const THINK_SUMMARY_CHARS: usize = 900;
const THINK_CLOSE: &str = "</think>\n\n";

/// Qwen3.5 never closes an open `<think>` block, so bound reasoning ourselves:
/// draft thoughts, keep a short summary, then answer in no-think mode.
fn generate_with_reasoning<F: FnMut(Event)>(
    w: &Weights,
    prompt: &str,
    n: usize,
    temp: f32,
    top_p: f32,
    reasoning: bool,
    mut on_event: F,
) -> Result<(String, Stats)> {
    if !reasoning {
        return generate_stream_with_reasoning(w, prompt, n, temp, top_p, false, on_event);
    }

    // Thinking tokens stream live; the returned text carries only a summary.
    // Prompt events belong to the answer pass, so they are dropped here.
    let (draft, draft_stats) = generate_stream_with_reasoning(
        w,
        prompt,
        THINK_DRAFT_TOKENS,
        temp,
        top_p,
        true,
        |event| {
            if let Event::Token(text) = event {
                on_event(Event::Token(text));
            }
        },
    )?;
    let summary = thinking_summary(&draft);
    on_event(Event::Token(THINK_CLOSE));

    let (answer, answer_stats) = generate_stream(w, prompt, n, temp, top_p, &mut on_event)?;

    let mut text = String::with_capacity(summary.len() + THINK_CLOSE.len() + answer.len());
    text.push_str("<think>\n");
    text.push_str(&summary);
    text.push_str(THINK_CLOSE);
    text.push_str(&answer);

    let stats = Stats {
        prompt_tokens: answer_stats.prompt_tokens,
        prompt_ms: answer_stats.prompt_ms,
        tokens: draft_stats.tokens + answer_stats.tokens,
        gen_ms: draft_stats.gen_ms + answer_stats.gen_ms,
    };
    Ok((text, stats))
}

fn thinking_summary(draft: &str) -> String {
    let mut text = draft.strip_prefix("<think>").unwrap_or(draft);
    if let Some(rest) = text.strip_prefix("\r\n").or_else(|| text.strip_prefix('\n')) {
        text = rest;
    }
    let text = text.trim_start();
    let mut cut = text.len();
    let mut boundary = None;
    for (chars, (byte, c)) in text.char_indices().enumerate() {
        if chars >= THINK_SUMMARY_CHARS {
            cut = byte;
            break;
        }
        if matches!(c, '.' | '!' | '?') {
            boundary = Some(byte + c.len_utf8());
        }
    }
    // Prefer a complete line over a mid-word sentence cut: reasoning drafts
    // are mostly numbered lists, and a dangling bullet reads as truncation.
    let line_end = text[..cut].rfind('\n').filter(|p| *p > cut / 2);
    let end = line_end.or(boundary).unwrap_or(cut);
    text[..end].trim_end().to_string()
}

fn openai_chat(
    stream: &TcpStream,
    weights: &Weights,
    body: &[u8],
    model_path: &str,
) -> io::Result<()> {
    let text = String::from_utf8_lossy(body);
    let json = match Json::parse(&text) {
        Ok(json) => json,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    if !json.is_object() {
        return json_error(stream, "400 Bad Request", "body must be a JSON object");
    }

    // Only the last user turn becomes the prompt; other roles are ignored.
    let messages = match json.value("messages", Vec::<Json>::new()) {
        Ok(messages) => messages,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    let mut prompt: Option<String> = None;
    for message in &messages {
        if message.value_str("role", "").unwrap_or_default() != "user" {
            continue;
        }
        match message.value_str("content", "") {
            Ok(content) => prompt = Some(content),
            Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
        }
    }
    let prompt = match prompt {
        Some(prompt) if !prompt.is_empty() => prompt,
        _ => return json_error(stream, "400 Bad Request", "missing or empty 'messages' user content"),
    };

    let n = match json.value("max_tokens", 64i64) {
        Ok(n) => n.clamp(0, MAX_TOKENS as i64) as usize,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    let temp = match json.value("temperature", 0.0f32) {
        Ok(temp) => temp,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    // Accepted for wire compatibility; the runtime seeds its RNG from time.
    if let Err(err) = json.value("seed", 0i64) {
        return json_error(stream, "400 Bad Request", &err.to_string());
    }
    let reasoning = match json.value("reasoning", false) {
        Ok(reasoning) => reasoning,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    if !temp.is_finite() {
        return json_error(stream, "400 Bad Request", "temperature must be finite");
    }

    // In GPU mode generate_stream rejects temp > 0 (greedy-only sampler),
    // the same way /api/chat does.
    let (text, stats) = match generate_with_reasoning(
        weights,
        &prompt,
        n,
        temp,
        0.9,
        reasoning,
        |_| {},
    ) {
        Ok(result) => result,
        Err(err) => return json_error(stream, "500 Internal Server Error", &err.to_string()),
    };

    let json = Json::object_from(vec![
        Item::new("id", "lcr-1"),
        Item::new("object", "chat.completion"),
        Item::new("model", model_path),
        Item::new(
            "choices",
            Json::array_from(vec![Json::object_from(vec![
                Item::new("index", 0i64),
                Item::new(
                    "message",
                    Json::object_from(vec![
                        Item::new("role", "assistant"),
                        Item::new("content", text),
                    ]),
                ),
                Item::new("finish_reason", "stop"),
            ])]),
        ),
        Item::new(
            "usage",
            Json::object_from(vec![
                Item::new("prompt_tokens", stats.prompt_tokens),
                Item::new("completion_tokens", stats.tokens),
                Item::new("total_tokens", stats.prompt_tokens + stats.tokens),
            ]),
        ),
        Item::new(
            "timings",
            Json::object_from(vec![
                Item::new("prompt_n", stats.prompt_tokens),
                Item::new("prompt_per_second", stats.prompt_tokens_per_sec()),
                Item::new("predicted_n", stats.tokens),
                Item::new("predicted_per_second", stats.tokens_per_sec()),
                Item::new("prompt_ms", stats.prompt_ms as u64),
                Item::new("predicted_ms", stats.gen_ms as u64),
            ]),
        ),
    ]);
    respond_json(stream, "200 OK", &json)
}

fn chat(stream: &TcpStream, weights: &Weights, body: &[u8], streaming: bool) -> io::Result<()> {
    let text = String::from_utf8_lossy(body);
    let json = match Json::parse(&text) {
        Ok(json) => json,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    if !json.is_object() {
        return json_error(stream, "400 Bad Request", "body must be a JSON object");
    }
    if !json.contains("prompt") {
        return json_error(stream, "400 Bad Request", "missing 'prompt'");
    }

    let prompt = match json.value_str("prompt", "") {
        Ok(prompt) => prompt,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    let n = match json.value("n_predict", 64i64) {
        Ok(n) => n,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    if !(0..=MAX_TOKENS as i64).contains(&n) {
        return json_error(stream, "400 Bad Request", "n_predict out of range");
    }
    let temp = match json.value("temp", 0.0f32) {
        Ok(temp) => temp,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    let top_p = match json.value("top_p", 0.9f32) {
        Ok(top_p) => top_p,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    let reasoning = match json.value("reasoning", false) {
        Ok(reasoning) => reasoning,
        Err(err) => return json_error(stream, "400 Bad Request", &err.to_string()),
    };
    if !temp.is_finite() || !top_p.is_finite() {
        return json_error(stream, "400 Bad Request", "temp and top_p must be finite");
    }

    if !streaming {
        return match generate_with_reasoning(
            weights,
            &prompt,
            n as usize,
            temp,
            top_p,
            reasoning,
            |_| {},
        ) {
            Ok((text, _)) => {
                let json = Json::object_from(vec![Item::new("text", text)]);
                respond_json(stream, "200 OK", &json)
            }
            Err(err) => json_error(stream, "500 Internal Server Error", &err.to_string()),
        };
    }

    // Close-delimited NDJSON: one JSON object per line, flushed as it happens.
    // A failed write is remembered, not retried; generation still runs to the
    // end because the callback cannot unwind the sampler.
    let mut write_err: Option<io::Error> = None;
    let mut write = |data: &str| {
        if write_err.is_some() {
            return;
        }
        if let Err(err) = write_raw(stream, data.as_bytes()) {
            write_err = Some(err);
        }
    };

    let mut started = false;
    let result = generate_with_reasoning(
        weights,
        &prompt,
        n as usize,
        temp,
        top_p,
        reasoning,
        |event| {
            if !started {
                started = true;
                write(NDJSON_HEAD);
            }
            let line = match event {
                Event::Prompt { done, total } => Json::object_from(vec![
                    Item::new("type", "prompt"),
                    Item::new("done", done),
                    Item::new("total", total),
                ])
                .dump_safe(-1),
                Event::Token(text) => {
                    Json::object_from(vec![Item::new("type", "token"), Item::new("text", text)])
                        .dump_safe(-1)
                }
            };
            write(&(line + "\n"));
        },
    );

    if !started {
        write(NDJSON_HEAD);
    }
    match result {
        Ok((_, stats)) => write(&(stats_line(&stats) + "\n")),
        Err(err) => {
            let line = Json::object_from(vec![
                Item::new("type", "error"),
                Item::new("error", err.to_string()),
            ])
            .dump_safe(-1);
            write(&(line + "\n"));
        }
    }
    match write_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

const NDJSON_HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";

fn write_raw(stream: &TcpStream, bytes: &[u8]) -> io::Result<()> {
    let mut stream = stream;
    stream.write_all(bytes)?;
    stream.flush()
}

fn stats_line(stats: &Stats) -> String {
    Json::object_from(vec![
        Item::new("type", "done"),
        Item::new("prompt_tokens", stats.prompt_tokens),
        Item::new("prompt_ms", stats.prompt_ms as u64),
        Item::new("prompt_tok_s", stats.prompt_tokens_per_sec()),
        Item::new("tokens", stats.tokens),
        Item::new("gen_ms", stats.gen_ms as u64),
        Item::new("tok_s", stats.tokens_per_sec()),
    ])
    .dump_safe(-1)
}

fn serve_file(stream: &TcpStream, name: &str, content_type: &str) -> io::Result<()> {
    match fs::read(Path::new("web").join(name)) {
        Ok(bytes) => respond(stream, "200 OK", content_type, &bytes),
        Err(_) => respond(
            stream,
            "404 Not Found",
            "text/plain; charset=utf-8",
            b"Not Found\n",
        ),
    }
}

fn respond_json(stream: &TcpStream, status: &str, json: &Json) -> io::Result<()> {
    respond(stream, status, "application/json", json.dump_safe(-1).as_bytes())
}

fn json_error(stream: &TcpStream, status: &str, message: &str) -> io::Result<()> {
    let json = Json::object_from(vec![Item::new("error", message)]);
    respond_json(stream, status, &json)
}

fn respond(stream: &TcpStream, status: &str, content_type: &str, body: &[u8]) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let mut stream = stream;
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_summary_strips_tag_and_keeps_short_text() {
        assert_eq!(
            thinking_summary("<think>\nКоротко. Всё готово. Хвост"),
            "Коротко. Всё готово."
        );
    }

    #[test]
    fn thinking_summary_cuts_at_sentence_boundary() {
        let draft = format!("<think>\n{} Остальное не нужно.", "Предложение. ".repeat(60));
        let summary = thinking_summary(&draft);
        assert!(summary.chars().count() <= THINK_SUMMARY_CHARS);
        assert!(summary.ends_with('.'));
        assert!(!summary.contains("<think>"));
    }

    #[test]
    fn thinking_summary_never_splits_utf8() {
        let summary = thinking_summary(&format!("<think>\n{}", "ж".repeat(1200)));
        assert_eq!(summary.chars().count(), THINK_SUMMARY_CHARS);
        assert!(summary.chars().all(|c| c == 'ж'));
    }
}
