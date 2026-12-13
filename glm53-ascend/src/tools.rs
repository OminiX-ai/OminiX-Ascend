//! GLM-5.3 `<think>...</think>` reasoning splitter and real-time streaming XML `<tool_call>` parser.
//!
//! Official GLM-5.3 tool-call format (from `chat_template.jinja`):
//! ```xml
//! <tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>
//! ```
//!
//! `StreamThinkToolParser` streams tool call names and JSON `arguments` deltas **incrementally
//! token-by-token** as `<arg_key>` / `<arg_value>` arrive — eliminating long silent buffering
//! pauses during large `write_file` / `edit_file` tool calls that would otherwise trip client
//! inter-chunk stream idle timeouts.

use serde_json::{Map, Value};
use std::collections::HashMap;

/// Map of `(tool_name, arg_name) -> declared JSON schema type` (e.g. `"string"`, `"integer"`, `"array"`, `"object"`).
/// Prevents string-typed arguments containing JSON/numbers (e.g. `write_file(content="{\"a\":1}")`)
/// from being mistakenly coerced into non-string JSON values, and enables zero-latency streaming
/// of string / array / object arguments.
pub type ToolSchemaTypes = HashMap<(String, String), String>;

/// Extract declared parameter types from an OpenAI `tools` JSON array.
pub fn extract_tool_schema_types(tools: Option<&Value>) -> ToolSchemaTypes {
    let mut map = ToolSchemaTypes::new();
    let Some(arr) = tools.and_then(|v| v.as_array()) else {
        return map;
    };
    for tool in arr {
        let f = tool.get("function").unwrap_or(tool);
        let Some(name) = f.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(props) = f
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        else {
            continue;
        };
        for (arg_name, schema) in props {
            if let Some(ty) = schema.get("type").and_then(|t| t.as_str()) {
                map.insert((name.to_string(), arg_name.clone()), ty.to_string());
            }
        }
    }
    map
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String, // JSON string for OpenAI API
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamToolCallDelta {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments_delta: String,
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
    parse_assistant_output_with_tools(raw, started_in_think, true, None)
}

/// Schema-aware variant of `parse_assistant_output`. When `parse_tools == false`,
/// `<tool_call>` blocks are left as plain text.
pub fn parse_assistant_output_with_tools(
    raw: &str,
    started_in_think: bool,
    parse_tools: bool,
    schemas: Option<&ToolSchemaTypes>,
) -> ParsedAssistantOutput {
    let (reasoning, after_think) = split_thinking(raw, started_in_think);
    let (visible, tool_calls) = if parse_tools {
        extract_tool_calls_with_schemas(after_think, schemas)
    } else {
        (after_think.trim().to_string(), Vec::new())
    };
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
    extract_tool_calls_with_schemas(text, None)
}

pub fn extract_tool_calls_with_schemas(
    text: &str,
    schemas: Option<&ToolSchemaTypes>,
) -> (String, Vec<ParsedToolCall>) {
    let mut visible = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut rest = text;
    let mut call_idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        visible.push_str(&rest[..start]);
        let after_open = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_open.find("</tool_call>") else {
            visible.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let body = after_open[..end].trim();
        if let Some((name, args_json)) = parse_single_tool_call_body(body, schemas) {
            call_idx += 1;
            calls.push(ParsedToolCall {
                id: format!(
                    "call_{}_{call_idx}",
                    &uuid::Uuid::new_v4().simple().to_string()[..12]
                ),
                name,
                arguments: args_json,
            });
        }
        rest = &after_open[end + "</tool_call>".len()..];
    }
    visible.push_str(rest);
    (visible.trim().to_string(), calls)
}

fn parse_single_tool_call_body(
    body: &str,
    schemas: Option<&ToolSchemaTypes>,
) -> Option<(String, String)> {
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
            let declared_type = schemas
                .and_then(|m| m.get(&(name.clone(), key.clone())))
                .map(String::as_str);
            let val = parse_arg_value(val_raw, declared_type);
            args.insert(key, val);
            cur = &after_vs[ve + "</arg_value>".len()..];
        }
        let json_str =
            serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".to_string());
        return Some((name, json_str));
    }

    if body.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(body) {
            if let Some(name) = v.get("name").and_then(|n| n.as_str()) {
                let args = match v.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => {
                        serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string())
                    }
                    None => "{}".to_string(),
                };
                return Some((name.to_string(), args));
            }
        }
    }

    let name = body.trim();
    if !name.is_empty() && !name.contains(char::is_whitespace) {
        return Some((name.to_string(), "{}".to_string()));
    }
    None
}

fn parse_arg_value(raw: &str, declared_type: Option<&str>) -> Value {
    if declared_type == Some("string") {
        return Value::String(raw.to_string());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Value::String(String::new());
    }
    if matches!(
        trimmed.as_bytes()[0],
        b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'
    ) {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
        }
    }
    Value::String(raw.to_string())
}

fn json_escape_inner(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    quoted[1..quoted.len() - 1].to_string()
}

#[derive(Debug, PartialEq, Eq)]
enum ToolParseState {
    None,
    /// Just saw `<tool_call>`, reading function name until `<arg_key>` or `</tool_call>`
    AwaitName,
    /// Inside `<arg_key>...</arg_key>`
    InArgKey,
    /// After `</arg_key>`, waiting for `<arg_value>`
    AwaitArgValOpen,
    /// Inside `<arg_value>` deciding whether to stream as JSON string, raw JSON container, or buffer scalar
    InArgValStart,
    /// Streaming string characters directly as JSON-escaped `arguments_delta` until `</arg_value>`
    StreamStringVal,
    /// Streaming raw JSON array/object bytes (`[...]` / `{...}`) directly as `arguments_delta` until `</arg_value>`
    StreamRawJsonVal,
    /// Buffering a short scalar (`integer`, `number`, `boolean`, etc.) until `</arg_value>`
    BufferScalarVal,
    /// After `</arg_value>`, waiting for next `<arg_key>` or `</tool_call>`
    BetweenArgs,
}

/// Incremental real-time streaming splitter separating `reasoning_content`, visible `content`,
/// and streaming OpenAI `tool_calls` deltas (`tool_call_start` + token-by-token `arguments_delta`).
pub struct StreamThinkToolParser {
    in_think: bool,
    parse_tools: bool,
    schemas: ToolSchemaTypes,
    tool_state: ToolParseState,
    eat_leading_newline: bool,
    pending: String,
    name_buf: String,
    cur_tool_idx: usize,
    cur_tool_id: String,
    cur_tool_name: String,
    cur_arg_key: String,
    arg_val_buf: String,
    arg_count: usize,
    next_call_idx: usize,
}

#[derive(Default, Debug)]
pub struct StreamDelta {
    pub reasoning_delta: Option<String>,
    pub content_delta: Option<String>,
    pub tool_call_deltas: Vec<StreamToolCallDelta>,
}

impl StreamDelta {
    pub fn is_empty(&self) -> bool {
        self.reasoning_delta.is_none()
            && self.content_delta.is_none()
            && self.tool_call_deltas.is_empty()
    }
}

impl StreamThinkToolParser {
    pub fn new(started_in_think: bool) -> Self {
        Self::with_tools(started_in_think, true, ToolSchemaTypes::new())
    }

    pub fn with_tools(started_in_think: bool, parse_tools: bool, schemas: ToolSchemaTypes) -> Self {
        Self {
            in_think: started_in_think,
            parse_tools,
            schemas,
            tool_state: ToolParseState::None,
            eat_leading_newline: false,
            pending: String::new(),
            name_buf: String::new(),
            cur_tool_idx: 0,
            cur_tool_id: String::new(),
            cur_tool_name: String::new(),
            cur_arg_key: String::new(),
            arg_val_buf: String::new(),
            arg_count: 0,
            next_call_idx: 0,
        }
    }

    fn alloc_call_id(&mut self) -> (usize, String) {
        let idx = self.next_call_idx;
        self.next_call_idx += 1;
        let id = format!(
            "call_{}_{}",
            &uuid::Uuid::new_v4().simple().to_string()[..12],
            idx + 1
        );
        (idx, id)
    }

    fn key_prefix(&self, key: &str, open_quote: bool) -> String {
        let mut s = String::new();
        if self.arg_count > 0 {
            s.push_str(", ");
        }
        s.push_str(&serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string()));
        s.push_str(if open_quote { ": \"" } else { ": " });
        s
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
                let safe = safe_prefix_len(&self.pending, "</think>");
                if safe > 0 {
                    let emit = self.pending[..safe].to_string();
                    self.pending.drain(..safe);
                    delta.reasoning_delta.get_or_insert_with(String::new).push_str(&emit);
                }
                break;
            }

            match self.tool_state {
                ToolParseState::None => {
                    if self.eat_leading_newline && !self.pending.is_empty() {
                        self.eat_leading_newline = false;
                        if self.pending.starts_with('\n') {
                            self.pending.remove(0);
                        }
                    }
                    if !self.parse_tools {
                        if !self.pending.is_empty() {
                            let emit = std::mem::take(&mut self.pending);
                            delta.content_delta.get_or_insert_with(String::new).push_str(&emit);
                        }
                        break;
                    }
                    if let Some(pos) = self.pending.find("<tool_call>") {
                        if pos > 0 {
                            let emit = self.pending[..pos].to_string();
                            delta.content_delta.get_or_insert_with(String::new).push_str(&emit);
                        }
                        self.pending.drain(..pos + "<tool_call>".len());
                        self.name_buf.clear();
                        self.tool_state = ToolParseState::AwaitName;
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

                ToolParseState::AwaitName => {
                    let ak = self.pending.find("<arg_key>");
                    let end = self.pending.find("</tool_call>");
                    match (ak, end) {
                        (Some(kpos), end_opt) if end_opt.map_or(true, |epos| kpos < epos) => {
                            self.name_buf.push_str(&self.pending[..kpos]);
                            self.pending.drain(..kpos + "<arg_key>".len());
                            let name = self.name_buf.trim().to_string();
                            self.name_buf.clear();
                            if name.is_empty() {
                                // Malformed tool call without name — skip until `</tool_call>`
                                self.tool_state = ToolParseState::BetweenArgs;
                                continue;
                            }
                            let (idx, id) = self.alloc_call_id();
                            self.cur_tool_idx = idx;
                            self.cur_tool_id = id.clone();
                            self.cur_tool_name = name.clone();
                            self.cur_arg_key.clear();
                            self.arg_count = 0;
                            delta.tool_call_deltas.push(StreamToolCallDelta {
                                index: idx,
                                id: Some(id),
                                name: Some(name),
                                arguments_delta: "{".to_string(),
                            });
                            self.tool_state = ToolParseState::InArgKey;
                            continue;
                        }
                        (_, Some(epos)) => {
                            // Zero-arg tool call OR bare JSON tool call
                            self.name_buf.push_str(&self.pending[..epos]);
                            self.pending.drain(..epos + "</tool_call>".len());
                            let body = self.name_buf.trim().to_string();
                            self.name_buf.clear();
                            self.tool_state = ToolParseState::None;
                            let schemas_opt = if self.schemas.is_empty() {
                                None
                            } else {
                                Some(&self.schemas)
                            };
                            if let Some((name, arguments)) =
                                parse_single_tool_call_body(&body, schemas_opt)
                            {
                                let (idx, id) = self.alloc_call_id();
                                delta.tool_call_deltas.push(StreamToolCallDelta {
                                    index: idx,
                                    id: Some(id),
                                    name: Some(name),
                                    arguments_delta: arguments,
                                });
                            }
                            continue;
                        }
                        _ => {
                            let safe = safe_prefix_len_two(&self.pending, "<arg_key>", "</tool_call>");
                            if safe > 0 {
                                self.name_buf.push_str(&self.pending[..safe]);
                                self.pending.drain(..safe);
                            }
                            break;
                        }
                    }
                }

                ToolParseState::InArgKey => {
                    if let Some(pos) = self.pending.find("</arg_key>") {
                        self.cur_arg_key.push_str(&self.pending[..pos]);
                        self.pending.drain(..pos + "</arg_key>".len());
                        self.cur_arg_key = self.cur_arg_key.trim().to_string();
                        self.tool_state = ToolParseState::AwaitArgValOpen;
                        continue;
                    }
                    if let Some(epos) = self.pending.find("</tool_call>") {
                        // Premature close
                        self.pending.drain(..epos + "</tool_call>".len());
                        delta.tool_call_deltas.push(StreamToolCallDelta {
                            index: self.cur_tool_idx,
                            id: None,
                            name: None,
                            arguments_delta: "}".to_string(),
                        });
                        self.tool_state = ToolParseState::None;
                        continue;
                    }
                    let safe = safe_prefix_len_two(&self.pending, "</arg_key>", "</tool_call>");
                    if safe > 0 {
                        self.cur_arg_key.push_str(&self.pending[..safe]);
                        self.pending.drain(..safe);
                    }
                    break;
                }

                ToolParseState::AwaitArgValOpen => {
                    if let Some(pos) = self.pending.find("<arg_value>") {
                        self.pending.drain(..pos + "<arg_value>".len());
                        self.arg_val_buf.clear();
                        let declared = self
                            .schemas
                            .get(&(self.cur_tool_name.clone(), self.cur_arg_key.clone()))
                            .map(String::as_str);
                        if declared == Some("string") {
                            let prefix = self.key_prefix(&self.cur_arg_key, true);
                            self.arg_count += 1;
                            delta.tool_call_deltas.push(StreamToolCallDelta {
                                index: self.cur_tool_idx,
                                id: None,
                                name: None,
                                arguments_delta: prefix,
                            });
                            self.tool_state = ToolParseState::StreamStringVal;
                        } else {
                            self.tool_state = ToolParseState::InArgValStart;
                        }
                        continue;
                    }
                    if let Some(epos) = self.pending.find("</tool_call>") {
                        self.pending.drain(..epos + "</tool_call>".len());
                        delta.tool_call_deltas.push(StreamToolCallDelta {
                            index: self.cur_tool_idx,
                            id: None,
                            name: None,
                            arguments_delta: "}".to_string(),
                        });
                        self.tool_state = ToolParseState::None;
                        continue;
                    }
                    break;
                }

                ToolParseState::InArgValStart => {
                    // Decide whether to stream raw JSON container (`[` / `{`) or buffer short scalar.
                    // Check if `</arg_value>` is already here (fast path for short scalars).
                    if self.pending.contains("</arg_value>") {
                        self.tool_state = ToolParseState::BufferScalarVal;
                        continue;
                    }
                    let trimmed = self.pending.trim_start();
                    if let Some(&first_b) = trimmed.as_bytes().first() {
                        if first_b == b'[' || first_b == b'{' {
                            // Stream JSON array/object (e.g. `edit_file.edits`) live token-by-token!
                            let prefix = self.key_prefix(&self.cur_arg_key, false);
                            self.arg_count += 1;
                            delta.tool_call_deltas.push(StreamToolCallDelta {
                                index: self.cur_tool_idx,
                                id: None,
                                name: None,
                                arguments_delta: prefix,
                            });
                            self.tool_state = ToolParseState::StreamRawJsonVal;
                            continue;
                        }
                        // If first char cannot start a JSON scalar (`"`, `t`, `f`, `n`, `-`, `0..9`),
                        // it is definitely a plain string -> stream immediately!
                        if !matches!(first_b, b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9') {
                            let prefix = self.key_prefix(&self.cur_arg_key, true);
                            self.arg_count += 1;
                            delta.tool_call_deltas.push(StreamToolCallDelta {
                                index: self.cur_tool_idx,
                                id: None,
                                name: None,
                                arguments_delta: prefix,
                            });
                            self.tool_state = ToolParseState::StreamStringVal;
                            continue;
                        }
                        self.tool_state = ToolParseState::BufferScalarVal;
                        continue;
                    }
                    break;
                }

                ToolParseState::StreamStringVal => {
                    if let Some(pos) = self.pending.find("</arg_value>") {
                        let tail = self.pending[..pos].to_string();
                        self.pending.drain(..pos + "</arg_value>".len());
                        let mut out = if !tail.is_empty() {
                            json_escape_inner(&tail)
                        } else {
                            String::new()
                        };
                        out.push('"');
                        delta.tool_call_deltas.push(StreamToolCallDelta {
                            index: self.cur_tool_idx,
                            id: None,
                            name: None,
                            arguments_delta: out,
                        });
                        self.tool_state = ToolParseState::BetweenArgs;
                        continue;
                    }
                    let safe = safe_prefix_len(&self.pending, "</arg_value>");
                    if safe > 0 {
                        let chunk = self.pending[..safe].to_string();
                        self.pending.drain(..safe);
                        let escaped = json_escape_inner(&chunk);
                        if !escaped.is_empty() {
                            delta.tool_call_deltas.push(StreamToolCallDelta {
                                index: self.cur_tool_idx,
                                id: None,
                                name: None,
                                arguments_delta: escaped,
                            });
                        }
                    }
                    break;
                }

                ToolParseState::StreamRawJsonVal => {
                    if let Some(pos) = self.pending.find("</arg_value>") {
                        let tail = self.pending[..pos].to_string();
                        self.pending.drain(..pos + "</arg_value>".len());
                        if !tail.is_empty() {
                            delta.tool_call_deltas.push(StreamToolCallDelta {
                                index: self.cur_tool_idx,
                                id: None,
                                name: None,
                                arguments_delta: tail,
                            });
                        }
                        self.tool_state = ToolParseState::BetweenArgs;
                        continue;
                    }
                    let safe = safe_prefix_len(&self.pending, "</arg_value>");
                    if safe > 0 {
                        let chunk = self.pending[..safe].to_string();
                        self.pending.drain(..safe);
                        delta.tool_call_deltas.push(StreamToolCallDelta {
                            index: self.cur_tool_idx,
                            id: None,
                            name: None,
                            arguments_delta: chunk,
                        });
                    }
                    break;
                }

                ToolParseState::BufferScalarVal => {
                    if let Some(pos) = self.pending.find("</arg_value>") {
                        self.arg_val_buf.push_str(&self.pending[..pos]);
                        self.pending.drain(..pos + "</arg_value>".len());
                        let declared = self
                            .schemas
                            .get(&(self.cur_tool_name.clone(), self.cur_arg_key.clone()))
                            .map(String::as_str);
                        let val = parse_arg_value(&self.arg_val_buf, declared);
                        self.arg_val_buf.clear();
                        let val_json =
                            serde_json::to_string(&val).unwrap_or_else(|_| "null".to_string());
                        let mut out = self.key_prefix(&self.cur_arg_key, false);
                        out.push_str(&val_json);
                        self.arg_count += 1;
                        delta.tool_call_deltas.push(StreamToolCallDelta {
                            index: self.cur_tool_idx,
                            id: None,
                            name: None,
                            arguments_delta: out,
                        });
                        self.tool_state = ToolParseState::BetweenArgs;
                        continue;
                    }
                    let safe = safe_prefix_len(&self.pending, "</arg_value>");
                    if safe > 0 {
                        self.arg_val_buf.push_str(&self.pending[..safe]);
                        self.pending.drain(..safe);
                    }
                    // Safety valve: if an untyped scalar grows > 128 bytes (e.g. a long string starting
                    // with a digit or quote), promote to StreamStringVal so we never silently buffer!
                    if self.arg_val_buf.len() > 128 {
                        let buf = std::mem::take(&mut self.arg_val_buf);
                        let mut out = self.key_prefix(&self.cur_arg_key, true);
                        out.push_str(&json_escape_inner(&buf));
                        self.arg_count += 1;
                        delta.tool_call_deltas.push(StreamToolCallDelta {
                            index: self.cur_tool_idx,
                            id: None,
                            name: None,
                            arguments_delta: out,
                        });
                        self.tool_state = ToolParseState::StreamStringVal;
                        continue;
                    }
                    break;
                }

                ToolParseState::BetweenArgs => {
                    let ak = self.pending.find("<arg_key>");
                    let end = self.pending.find("</tool_call>");
                    match (ak, end) {
                        (Some(kpos), end_opt) if end_opt.map_or(true, |epos| kpos < epos) => {
                            self.pending.drain(..kpos + "<arg_key>".len());
                            self.cur_arg_key.clear();
                            self.tool_state = ToolParseState::InArgKey;
                            continue;
                        }
                        (_, Some(epos)) => {
                            self.pending.drain(..epos + "</tool_call>".len());
                            if !self.cur_tool_name.is_empty() {
                                delta.tool_call_deltas.push(StreamToolCallDelta {
                                    index: self.cur_tool_idx,
                                    id: None,
                                    name: None,
                                    arguments_delta: "}".to_string(),
                                });
                            }
                            self.cur_tool_name.clear();
                            self.tool_state = ToolParseState::None;
                            continue;
                        }
                        _ => {
                            let safe = safe_prefix_len_two(&self.pending, "<arg_key>", "</tool_call>");
                            if safe > 0 {
                                self.pending.drain(..safe);
                            }
                            break;
                        }
                    }
                }
            }
        }
        delta
    }

    pub fn flush(&mut self) -> StreamDelta {
        let mut delta = StreamDelta::default();
        let rem = std::mem::take(&mut self.pending);
        if self.in_think {
            if !rem.is_empty() {
                delta.reasoning_delta = Some(rem);
            }
            return delta;
        }
        match self.tool_state {
            ToolParseState::None => {
                if !rem.is_empty() {
                    delta.content_delta = Some(rem);
                }
            }
            ToolParseState::AwaitName => {
                let mut full = String::from("<tool_call>");
                full.push_str(&std::mem::take(&mut self.name_buf));
                full.push_str(&rem);
                delta.content_delta = Some(full);
            }
            ToolParseState::StreamStringVal => {
                let mut out = if !rem.is_empty() {
                    json_escape_inner(&rem)
                } else {
                    String::new()
                };
                out.push_str("\"}");
                delta.tool_call_deltas.push(StreamToolCallDelta {
                    index: self.cur_tool_idx,
                    id: None,
                    name: None,
                    arguments_delta: out,
                });
            }
            ToolParseState::StreamRawJsonVal => {
                let mut out = rem;
                out.push('}');
                delta.tool_call_deltas.push(StreamToolCallDelta {
                    index: self.cur_tool_idx,
                    id: None,
                    name: None,
                    arguments_delta: out,
                });
            }
            ToolParseState::BufferScalarVal => {
                self.arg_val_buf.push_str(&rem);
                let declared = self
                    .schemas
                    .get(&(self.cur_tool_name.clone(), self.cur_arg_key.clone()))
                    .map(String::as_str);
                let val = parse_arg_value(&self.arg_val_buf, declared);
                self.arg_val_buf.clear();
                let mut out = self.key_prefix(&self.cur_arg_key, false);
                out.push_str(&serde_json::to_string(&val).unwrap_or_else(|_| "null".to_string()));
                out.push('}');
                delta.tool_call_deltas.push(StreamToolCallDelta {
                    index: self.cur_tool_idx,
                    id: None,
                    name: None,
                    arguments_delta: out,
                });
            }
            ToolParseState::InArgKey
            | ToolParseState::AwaitArgValOpen
            | ToolParseState::InArgValStart
            | ToolParseState::BetweenArgs => {
                if !self.cur_tool_name.is_empty() {
                    delta.tool_call_deltas.push(StreamToolCallDelta {
                        index: self.cur_tool_idx,
                        id: None,
                        name: None,
                        arguments_delta: "}".to_string(),
                    });
                }
            }
        }
        self.tool_state = ToolParseState::None;
        delta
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

fn safe_prefix_len_two(s: &str, tag1: &str, tag2: &str) -> usize {
    safe_prefix_len(s, tag1).min(safe_prefix_len(s, tag2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_stream(
        raw: &str,
        started_in_think: bool,
        schemas: ToolSchemaTypes,
    ) -> (String, String, Vec<(String, String, String)>, usize) {
        let mut p = StreamThinkToolParser::with_tools(started_in_think, true, schemas);
        let mut r = String::new();
        let mut c = String::new();
        let mut tcs: Vec<(String, String, String)> = Vec::new();
        let mut tc_delta_chunks = 0usize;
        let apply = |d: StreamDelta,
                     r: &mut String,
                     c: &mut String,
                     tcs: &mut Vec<(String, String, String)>,
                     chunks: &mut usize| {
            if let Some(rd) = d.reasoning_delta {
                r.push_str(&rd);
            }
            if let Some(cd) = d.content_delta {
                c.push_str(&cd);
            }
            for td in d.tool_call_deltas {
                *chunks += 1;
                while tcs.len() <= td.index {
                    tcs.push((String::new(), String::new(), String::new()));
                }
                if let Some(id) = td.id {
                    tcs[td.index].0 = id;
                }
                if let Some(name) = td.name {
                    tcs[td.index].1 = name;
                }
                tcs[td.index].2.push_str(&td.arguments_delta);
            }
        };
        for ch in raw.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let d = p.push(s);
            apply(d, &mut r, &mut c, &mut tcs, &mut tc_delta_chunks);
        }
        let d = p.flush();
        apply(d, &mut r, &mut c, &mut tcs, &mut tc_delta_chunks);
        (r, c, tcs, tc_delta_chunks)
    }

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
        let (r, c, tcs, chunks) = collect_stream(raw, true, ToolSchemaTypes::new());
        assert_eq!(r, "思考中：37*43=1591");
        assert_eq!(c, "答案是 1591。");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].1, "calc");
        let args: Value = serde_json::from_str(&tcs[0].2).unwrap();
        assert_eq!(args["expr"], "37*43");
        assert!(chunks >= 2);
    }

    #[test]
    fn test_stream_write_file_and_edit_file_incrementally() {
        let tools = serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "edits": {"type": "array"}
                        }
                    }
                }
            }
        ]);
        let schemas = extract_tool_schema_types(Some(&tools));
        let raw = concat!(
            "plan</think>\n",
            "<tool_call>write_file<arg_key>path</arg_key><arg_value>cfg.json</arg_value>",
            "<arg_key>content</arg_key><arg_value>{\"a\": 1,\n\"b\": \"hi\"}</arg_value></tool_call>",
            "<tool_call>edit_file<arg_key>path</arg_key><arg_value>a.py</arg_value>",
            "<arg_key>edits</arg_key><arg_value>[{\"old_string\": \"x\", \"new_string\": \"y\\nz\"}]</arg_value></tool_call>"
        );
        let (r, c, tcs, chunks) = collect_stream(raw, true, schemas);
        assert_eq!(r, "plan");
        assert_eq!(c, "");
        assert_eq!(tcs.len(), 2);
        // Must stream incrementally (many chunks, not 1 buffered chunk!)
        assert!(chunks > 20, "expected incremental streaming, got {chunks} chunks");

        assert_eq!(tcs[0].1, "write_file");
        let a0: Value = serde_json::from_str(&tcs[0].2).unwrap();
        assert_eq!(a0["path"], "cfg.json");
        assert_eq!(a0["content"], "{\"a\": 1,\n\"b\": \"hi\"}");

        assert_eq!(tcs[1].1, "edit_file");
        let a1: Value = serde_json::from_str(&tcs[1].2).unwrap();
        assert_eq!(a1["path"], "a.py");
        assert_eq!(a1["edits"][0]["old_string"], "x");
        assert_eq!(a1["edits"][0]["new_string"], "y\nz");
    }

    #[test]
    fn test_schema_aware_string_arg_preserves_json_text() {
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "line": {"type": "integer"}
                    }
                }
            }
        }]);
        let schemas = extract_tool_schema_types(Some(&tools));
        let raw = r#"write json</think><tool_call>write_file<arg_key>path</arg_key><arg_value>cfg.json</arg_value><arg_key>content</arg_key><arg_value>{"a": 1}</arg_value><arg_key>line</arg_key><arg_value>42</arg_value></tool_call>"#;
        let out = parse_assistant_output_with_tools(raw, true, true, Some(&schemas));
        assert_eq!(out.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&out.tool_calls[0].arguments).unwrap();
        assert_eq!(args["path"], Value::String("cfg.json".to_string()));
        assert_eq!(args["content"], Value::String(r#"{"a": 1}"#.to_string()));
        assert_eq!(args["line"], serde_json::json!(42));
    }
}
