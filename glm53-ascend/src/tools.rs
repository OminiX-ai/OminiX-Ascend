//! GLM-5.3 `<think>...</think>` reasoning splitter and XML `<tool_call>` parser.
//!
//! Official GLM-5.3 tool-call format (from `chat_template.jinja`):
//! ```xml
//! <tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>
//! ```

use serde_json::{Map, Value};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String, // JSON string for OpenAI API
}

#[derive(Clone, Debug, Default)]
pub struct ParsedAssistantOutput {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Parse complete generated text (remembering that the GLM-5.3 generation prompt ends with `<think>`)
/// into `(reasoning_content, visible_content, tool_calls)`.
pub fn parse_assistant_output(raw: &str, started_in_think: bool) -> ParsedAssistantOutput {
    let (reasoning, after_think) = split_thinking(raw, started_in_think);
    let (visible, tool_calls) = extract_tool_calls(after_think);
    ParsedAssistantOutput {
        reasoning_content: reasoning,
        content: visible,
        tool_calls,
    }
}

pub fn split_thinking<'a>(raw: &'a str, started_in_think: bool) -> (Option<String>, &'a str) {
    if let Some(end_idx) = raw.find("</think>") {
        let pre = &raw[..end_idx];
        let reasoning = pre.strip_prefix("<think>").unwrap_or(pre);
        let rest = &raw[end_idx + "</think>".len()..];
        let rest = rest.strip_prefix('\n').unwrap_or(rest);
        let r_opt = if reasoning.is_empty() {
            None
        } else {
            Some(reasoning.to_string())
        };
        (r_opt, rest)
    } else if started_in_think {
        // Model hit max_tokens before closing </think>
        let reasoning = raw.strip_prefix("<think>").unwrap_or(raw);
        let r_opt = if reasoning.is_empty() {
            None
        } else {
            Some(reasoning.to_string())
        };
        (r_opt, "")
    } else {
        (None, raw)
    }
}

/// Extract all `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>` blocks
/// and return `(remaining_visible_text, tool_calls)`.
pub fn extract_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let mut visible = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut rest = text;
    let mut call_idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        visible.push_str(&rest[..start]);
        let after_open = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_open.find("</tool_call>") else {
            // Incomplete trailing tool call — keep as visible text
            visible.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let body = after_open[..end].trim();
        if let Some((name, args_json)) = parse_single_tool_call_body(body) {
            call_idx += 1;
            calls.push(ParsedToolCall {
                id: format!("call_{}_{call_idx}", &uuid::Uuid::new_v4().simple().to_string()[..12]),
                name,
                arguments: args_json,
            });
        }
        rest = &after_open[end + "</tool_call>".len()..];
    }
    visible.push_str(rest);
    (visible.trim().to_string(), calls)
}

fn parse_single_tool_call_body(body: &str) -> Option<(String, String)> {
    // Format 1: Official GLM XML `<arg_key>k</arg_key><arg_value>v</arg_value>`
    let first_key = body.find("<arg_key>");
    if let Some(fk) = first_key {
        let name = body[..fk].trim().to_string();
        if name.is_empty() {
            return None;
        }
        let mut args = Map::new();
        let mut cur = &body[fk..];
        while let Some(ks) = cur.find("<arg_key>") {
            let after_ks = &cur[ks + "<arg_key>".len()..];
            let Some(ke) = after_ks.find("</arg_key>") else {
                break;
            };
            let key = after_ks[..ke].trim().to_string();
            let after_ke = &after_ks[ke + "</arg_key>".len()..];
            let Some(vs) = after_ke.find("<arg_value>") else {
                break;
            };
            let after_vs = &after_ke[vs + "<arg_value>".len()..];
            let Some(ve) = after_vs.find("</arg_value>") else {
                break;
            };
            let val_raw = &after_vs[..ve];
            let val = parse_arg_value(val_raw);
            args.insert(key, val);
            cur = &after_vs[ve + "</arg_value>".len()..];
        }
        let json_str = serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string());
        return Some((name, json_str));
    }

    // Format 2: Bare JSON `{"name": "...", "arguments": {...}}` fallback
    if body.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(body) {
            if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                let args = match v.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                    None => "{}".to_string(),
                };
                return Some((name.to_string(), args));
            }
        }
    }

    // Format 3: Zero-argument tool call `<tool_call>fn_name</tool_call>`
    let name = body.trim();
    if !name.is_empty() && !name.contains(char::is_whitespace) {
        return Some((name.to_string(), "{}".to_string()));
    }
    None
}

fn parse_arg_value(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Value::String(String::new());
    }
    if matches!(trimmed.as_bytes()[0], b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9') {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
        }
    }
    Value::String(raw.to_string())
}

/// Incremental streaming splitter separating `reasoning_content`, visible `content`, and `<tool_call>` blocks.
pub struct StreamThinkToolParser {
    in_think: bool,
    in_tool_call: bool,
    eat_leading_newline: bool,
    pending: String,
    tool_buf: String,
    call_idx: usize,
}

#[derive(Default, Debug)]
pub struct StreamDelta {
    pub reasoning_delta: Option<String>,
    pub content_delta: Option<String>,
    pub finished_tool_calls: Vec<ParsedToolCall>,
}

impl StreamThinkToolParser {
    pub fn new(started_in_think: bool) -> Self {
        Self {
            in_think: started_in_think,
            in_tool_call: false,
            eat_leading_newline: false,
            pending: String::new(),
            tool_buf: String::new(),
            call_idx: 0,
        }
    }

    pub fn push(&mut self, piece: &str) -> StreamDelta {
        let mut delta = StreamDelta::default();
        self.pending.push_str(piece);

        loop {
            if self.in_think {
                if let Some(pos) = self.pending.find("</think>") {
                    let r = self.pending[..pos].to_string();
                    if !r.is_empty() {
                        delta.reasoning_delta.get_or_insert_with(String::new).push_str(&r);
                    }
                    let rest_start = pos + "</think>".len();
                    let mut rest = self.pending[rest_start..].to_string();
                    if rest.is_empty() {
                        self.eat_leading_newline = true;
                    } else if rest.starts_with('\n') {
                        rest.remove(0);
                    }
                    self.pending = rest;
                    self.in_think = false;
                    continue;
                }
                // Hold back up to 7 bytes in case `</think>` spans a chunk boundary
                let safe = safe_prefix_len(&self.pending, "</think>");
                if safe > 0 {
                    let emit = self.pending[..safe].to_string();
                    self.pending.drain(..safe);
                    delta.reasoning_delta.get_or_insert_with(String::new).push_str(&emit);
                }
                break;
            } else if self.in_tool_call {
                if let Some(pos) = self.pending.find("</tool_call>") {
                    self.tool_buf.push_str(&self.pending[..pos]);
                    self.pending.drain(..pos + "</tool_call>".len());
                    let body = self.tool_buf.trim().to_string();
                    self.tool_buf.clear();
                    self.in_tool_call = false;
                    if let Some((name, arguments)) = parse_single_tool_call_body(&body) {
                        self.call_idx += 1;
                        delta.finished_tool_calls.push(ParsedToolCall {
                            id: format!(
                                "call_{}_{}",
                                &uuid::Uuid::new_v4().simple().to_string()[..12],
                                self.call_idx
                            ),
                            name,
                            arguments,
                        });
                    }
                    continue;
                }
                let safe = safe_prefix_len(&self.pending, "</tool_call>");
                if safe > 0 {
                    self.tool_buf.push_str(&self.pending[..safe]);
                    self.pending.drain(..safe);
                }
                break;
            } else {
                if self.eat_leading_newline && !self.pending.is_empty() {
                    self.eat_leading_newline = false;
                    if self.pending.starts_with('\n') {
                        self.pending.remove(0);
                    }
                }
                if let Some(pos) = self.pending.find("<tool_call>") {
                    if pos > 0 {
                        let emit = self.pending[..pos].to_string();
                        delta.content_delta.get_or_insert_with(String::new).push_str(&emit);
                    }
                    self.pending.drain(..pos + "<tool_call>".len());
                    self.in_tool_call = true;
                    continue;
                }
                let safe = safe_prefix_len(&self.pending, "<tool_call>");
                if safe > 0 {
                    let emit = self.pending[..safe].to_string();
                    self.pending.drain(..safe);
                    delta.content_delta.get_or_insert_with(String::new).push_str(&emit);
                }
                break;
            }
        }
        delta
    }

    pub fn flush(&mut self) -> StreamDelta {
        let mut delta = StreamDelta::default();
        if !self.pending.is_empty() || (self.in_tool_call && !self.tool_buf.is_empty()) {
            let rem = std::mem::take(&mut self.pending);
            if self.in_think {
                delta.reasoning_delta = Some(rem);
            } else if self.in_tool_call {
                let mut full = String::from("<tool_call>");
                full.push_str(&self.tool_buf);
                full.push_str(&rem);
                self.tool_buf.clear();
                self.in_tool_call = false;
                delta.content_delta = Some(full);
            } else {
                delta.content_delta = Some(rem);
            }
        }
        delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_think_and_xml_tool_call() {
        let raw = "Let's check Tokyo weather.</think>\nCalling tool.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
        let out = parse_assistant_output(raw, true);
        assert_eq!(out.reasoning_content.as_deref(), Some("Let's check Tokyo weather."));
        assert_eq!(out.content, "Calling tool.");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&out.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Tokyo");
        assert_eq!(args["days"], 3);
    }

    #[test]
    fn test_stream_parser_char_by_char_utf8() {
        let raw = "思考中：37*43=1591</think>\n答案是 1591。<tool_call>calc<arg_key>expr</arg_key><arg_value>37*43</arg_value></tool_call>";
        let mut p = StreamThinkToolParser::new(true);
        let mut r = String::new();
        let mut c = String::new();
        let mut tcs = Vec::new();
        for ch in raw.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let d = p.push(s);
            if let Some(rd) = d.reasoning_delta { r.push_str(&rd); }
            if let Some(cd) = d.content_delta { c.push_str(&cd); }
            tcs.extend(d.finished_tool_calls);
        }
        let d = p.flush();
        if let Some(rd) = d.reasoning_delta { r.push_str(&rd); }
        if let Some(cd) = d.content_delta { c.push_str(&cd); }
        tcs.extend(d.finished_tool_calls);

        assert_eq!(r, "思考中：37*43=1591");
        assert_eq!(c, "答案是 1591。");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "calc");
        assert_eq!(tcs[0].arguments, r#"{"expr":"37*43"}"#);
    }
}

/// Return the longest byte prefix of `s` guaranteed not to be the start of `tag` (always on a char boundary).
fn safe_prefix_len(s: &str, tag: &str) -> usize {
    let max_hold = tag.len().saturating_sub(1);
    let mut keep_from = s.len().saturating_sub(max_hold);
    while keep_from < s.len() && !s.is_char_boundary(keep_from) {
        keep_from += 1;
    }
    for start in keep_from..s.len() {
        if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
            return start;
        }
    }
    s.len()
}
