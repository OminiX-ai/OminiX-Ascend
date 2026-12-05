use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

pub const DSML_CALLS_START: &str = "<｜DSML｜ calls>";
pub const DSML_CALLS_END: &str = "</｜DSML｜ calls>";
pub const DSML_INVOKE_PREFIX: &str = "<｜DSML｜ invoke name=\"";
pub const DSML_INVOKE_END: &str = "</｜DSML｜ invoke>";
pub const DSML_PARAM_PREFIX: &str = "<｜DSML｜ parameter name=\"";
pub const DSML_PARAM_END: &str = "</｜DSML｜ parameter>";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ParsedToolFunction,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParsedToolFunction {
    pub name: String,
    pub arguments: String,
}

/// Split DeepSeek-V4.1 assistant content into `(visible_content, tool_calls)`.
/// Handles `<｜DSML｜ calls> ... </｜DSML｜ calls>` blocks emitted by DeepSeek-V4.1-Flash.
pub fn parse_dsv41_tool_calls(content: &str) -> (String, Vec<ParsedToolCall>) {
    let Some(start) = content.find(DSML_CALLS_START) else {
        return (content.to_string(), Vec::new());
    };
    let visible = content[..start].trim_end().to_string();
    let after_start = &content[start + DSML_CALLS_START.len()..];
    let body = match after_start.find(DSML_CALLS_END) {
        Some(end) => &after_start[..end],
        None => after_start,
    };

    let mut calls = Vec::new();
    let mut cursor = body;
    while let Some(inv_pos) = cursor.find(DSML_INVOKE_PREFIX) {
        let rest = &cursor[inv_pos + DSML_INVOKE_PREFIX.len()..];
        let Some(name_end) = rest.find("\">") else {
            break;
        };
        let name = rest[..name_end].to_string();
        let after_name = &rest[name_end + 2..];
        let (inv_body, next_cursor) = match after_name.find(DSML_INVOKE_END) {
            Some(e) => (&after_name[..e], &after_name[e + DSML_INVOKE_END.len()..]),
            None => (after_name, ""),
        };

        let mut args_map = Map::new();
        let mut pcur = inv_body;
        while let Some(ppos) = pcur.find(DSML_PARAM_PREFIX) {
            let prest = &pcur[ppos + DSML_PARAM_PREFIX.len()..];
            let Some(pname_end) = prest.find('"') else {
                break;
            };
            let pname = prest[..pname_end].to_string();
            let after_pname = &prest[pname_end + 1..];
            let Some(tag_close) = after_pname.find('>') else {
                break;
            };
            let attr_part = &after_pname[..tag_close];
            let is_string = !attr_part.contains("string=\"false\"");
            let val_start = &after_pname[tag_close + 1..];
            let (raw_val, next_pcur) = match val_start.find(DSML_PARAM_END) {
                Some(e) => (&val_start[..e], &val_start[e + DSML_PARAM_END.len()..]),
                None => (val_start, ""),
            };
            let val = if is_string {
                Value::String(raw_val.to_string())
            } else {
                serde_json::from_str::<Value>(raw_val.trim())
                    .unwrap_or_else(|_| Value::String(raw_val.to_string()))
            };
            args_map.insert(pname, val);
            pcur = next_pcur;
        }

        let arguments = serde_json::to_string(&Value::Object(args_map))
            .unwrap_or_else(|_| "{}".to_string());
        let id = format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]);
        calls.push(ParsedToolCall {
            id,
            call_type: "function".to_string(),
            function: ParsedToolFunction { name, arguments },
        });
        cursor = next_cursor;
    }

    (visible, calls)
}

/// Incremental streaming splitter that yields normal content chunks immediately while buffering
/// any `<｜DSML｜ calls>...` tool-call block cleanly until completion.
#[derive(Default)]
pub struct ToolCallStreamFilter {
    in_calls: bool,
    held: String,
    calls_buf: String,
}

impl ToolCallStreamFilter {
    pub fn push(&mut self, piece: &str) -> String {
        if piece.is_empty() {
            return String::new();
        }
        if self.in_calls {
            self.calls_buf.push_str(piece);
            return String::new();
        }
        self.held.push_str(piece);
        if let Some(pos) = self.held.find(DSML_CALLS_START) {
            let emit = self.held[..pos].to_string();
            self.calls_buf.push_str(&self.held[pos..]);
            self.held.clear();
            self.in_calls = true;
            return emit;
        }
        // Hold back only a trailing prefix that could match DSML_CALLS_START
        let mut keep = 0usize;
        for k in (1..DSML_CALLS_START.len()).rev() {
            if self.held.len() >= k
                && self.held.is_char_boundary(self.held.len() - k)
                && DSML_CALLS_START.starts_with(&self.held[self.held.len() - k..])
            {
                keep = k;
                break;
            }
        }
        let cut = self.held.len() - keep;
        let emit = self.held[..cut].to_string();
        self.held = self.held[cut..].to_string();
        emit
    }

    /// Flush remaining buffered text and return `(trailing_content, parsed_tool_calls)`.
    pub fn finish(&mut self) -> (String, Vec<ParsedToolCall>) {
        if self.in_calls {
            let buf = std::mem::take(&mut self.calls_buf);
            let (_, calls) = parse_dsv41_tool_calls(&buf);
            if calls.is_empty() {
                (buf, Vec::new())
            } else {
                (String::new(), calls)
            }
        } else {
            (std::mem::take(&mut self.held), Vec::new())
        }
    }
}
