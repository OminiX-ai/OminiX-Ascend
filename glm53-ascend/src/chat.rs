//! Official GLM-5.3 chat template (`assets/glm53_chat_template.jinja`) rendered with `minijinja`
//! (with Python-compatible `.items()`, `.strip()`, `.split()`, and `tojson(ensure_ascii=False)`),
//! plus segment-cached HuggingFace BPE tokenizer and streaming incremental `Detok`.

use minijinja::value::{Kwargs, Value as MjValue, ValueKind};
use serde_json::Value;

pub const TEMPLATE: &str = include_str!("../assets/glm53_chat_template.jinja");

pub struct Template {
    env: minijinja::Environment<'static>,
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub messages: Value,
    pub tools: Option<Value>,
    pub thinking: bool,
    pub effort: Option<Value>,
    pub clear_thinking: bool,
}

#[derive(Clone, Debug)]
pub struct Rendered {
    pub text: String,
    pub stable: String,
    pub started_in_think: bool,
}

/// Normalize OpenAI-format `messages` for GLM-5.3's official chat template:
/// - Parse stringified `tool_calls[*].function.arguments` JSON into `Value::Object` (required by `.items()`)
/// - Mirror `reasoning` -> `reasoning_content` when `reasoning_content` is absent
/// - Ensure `content` is never JSON `null` (template calls `visible_text(m.content)` / `.strip()`)
fn normalize_messages_for_template(messages: &Value) -> Value {
    let mut out = messages.clone();
    let Some(arr) = out.as_array_mut() else {
        return out;
    };
    for m in arr.iter_mut() {
        let Some(obj) = m.as_object_mut() else {
            continue;
        };
        if obj.get("content").is_none_or(|v| v.is_null()) {
            obj.insert("content".to_string(), Value::String(String::new()));
        }
        if !obj.contains_key("reasoning_content") {
            if let Some(r) = obj.get("reasoning").cloned() {
                if r.is_string() {
                    obj.insert("reasoning_content".to_string(), r);
                }
            }
        }
        if let Some(Value::Array(tcs)) = obj.get_mut("tool_calls") {
            for tc in tcs.iter_mut() {
                if let Some(func) = tc.get_mut("function").and_then(|f| f.as_object_mut()) {
                    match func.get("arguments") {
                        Some(Value::String(s)) => {
                            let parsed = serde_json::from_str::<Value>(s)
                                .ok()
                                .filter(|v| v.is_object())
                                .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                            func.insert("arguments".to_string(), parsed);
                        }
                        Some(Value::Object(_)) => {}
                        _ => {
                            func.insert("arguments".to_string(), Value::Object(serde_json::Map::new()));
                        }
                    }
                }
            }
        }
    }
    out
}

impl Template {
    pub fn new() -> Result<Self, String> {
        let mut env = minijinja::Environment::new();
        env.set_undefined_behavior(minijinja::UndefinedBehavior::Lenient);
        env.add_filter("tojson", |v: MjValue, _kwargs: Kwargs| -> Result<String, minijinja::Error> {
            let j = serde_json::to_value(&v).map_err(|e| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
            })?;
            let mut out = String::new();
            py_json(&j, &mut out);
            Ok(out)
        });
        env.add_filter("capitalize", |s: String| -> String {
            let mut chars = s.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
            }
        });
        env.set_unknown_method_callback(|_state, value, method, args| {
            match (value.kind(), method) {
                (ValueKind::Map, "items") => {
                    let mut pairs = Vec::new();
                    if let Ok(iter) = value.try_iter() {
                        for k in iter {
                            let v = value.get_item(&k).unwrap_or(MjValue::UNDEFINED);
                            pairs.push(MjValue::from(vec![k, v]));
                        }
                    }
                    Ok(MjValue::from(pairs))
                }
                (ValueKind::String, "strip") => {
                    let s = value.as_str().unwrap_or_default();
                    let trimmed = if let Some(chars) = args.first().and_then(|a| a.as_str()) {
                        s.trim_matches(|c| chars.contains(c))
                    } else {
                        s.trim()
                    };
                    Ok(MjValue::from(trimmed.to_string()))
                }
                (ValueKind::String, "split") => {
                    let s = value.as_str().unwrap_or_default();
                    let parts: Vec<String> = if let Some(sep) = args.first().and_then(|a| a.as_str()) {
                        s.split(sep).map(String::from).collect()
                    } else {
                        s.split_whitespace().map(String::from).collect()
                    };
                    Ok(MjValue::from(parts))
                }
                _ => Err(minijinja::Error::new(
                    minijinja::ErrorKind::UnknownMethod,
                    format!("unknown method {method} on {:?}", value.kind()),
                )),
            }
        });
        env.add_template("chat", TEMPLATE).map_err(|e| format!("glm53 chat template: {e}"))?;
        Ok(Self { env })
    }

    pub fn render_with(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        thinking: bool,
        effort: Option<&Value>,
        clear_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let norm_msgs = normalize_messages_for_template(messages);
        let none = MjValue::from(());
        let ctx = minijinja::context! {
            messages => MjValue::from_serialize(&norm_msgs),
            tools => tools.filter(|t| !t.is_null()).map(MjValue::from_serialize).unwrap_or_else(|| none.clone()),
            reasoning_effort => effort.filter(|e| !e.is_null()).map(MjValue::from_serialize).unwrap_or(none),
            clear_thinking => clear_thinking,
            add_generation_prompt => add_generation_prompt,
        };
        let mut rendered = t.render(ctx).map_err(|e| format!("rendering glm53 chat: {e}"))?;
        if add_generation_prompt && !thinking {
            // Template closes with `<|assistant|><think>`; close immediately to disable thinking.
            rendered.push_str("</think>\n");
        }
        Ok(rendered)
    }

    pub fn render_prompt(&self, req: &ChatRequest) -> Result<String, String> {
        self.render_with(
            &req.messages,
            req.tools.as_ref(),
            req.thinking,
            req.effort.as_ref(),
            req.clear_thinking,
            true,
        )
    }

    pub fn render(&self, req: &ChatRequest) -> Result<Rendered, String> {
        let text = self.render_prompt(req)?;
        let bare = self.render_with(
            &req.messages,
            req.tools.as_ref(),
            req.thinking,
            req.effort.as_ref(),
            req.clear_thinking,
            false,
        )?;
        let stable = if text.starts_with(&bare) { bare } else { String::new() };
        Ok(Rendered {
            text,
            stable,
            started_in_think: req.thinking,
        })
    }
}

pub fn py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push_str(": ");
                py_json(x, out);
            }
            out.push('}');
        }
    }
}

fn field<'a>(root: &'a Value, name: &str) -> Option<&'a Value> {
    root.get(name)
        .or_else(|| root.get("chat_template_kwargs").and_then(|k| k.get(name)))
}

/// Extract `(thinking_enabled, reasoning_effort, clear_thinking)` from an OpenAI-compatible request.
pub fn thinking_of(root: &Value) -> (bool, Option<Value>, bool) {
    let effort = field(root, "reasoning_effort").filter(|e| !e.is_null()).cloned();
    let clear_thinking = field(root, "clear_thinking")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let explicit = if let Some(b) = field(root, "enable_thinking").and_then(|v| v.as_bool()) {
        Some(b)
    } else if let Some(m) = field(root, "thinking_mode").and_then(|v| v.as_str()) {
        Some(m == "thinking")
    } else if let Some(t) = field(root, "thinking") {
        match t {
            Value::Bool(b) => Some(*b),
            Value::Object(o) => o.get("type").and_then(|v| v.as_str()).map(|v| v != "disabled"),
            _ => None,
        }
    } else {
        None
    };
    let from_effort = effort.as_ref().map(|e| e.as_str() != Some("none"));
    let on = match (explicit, from_effort) {
        (Some(a), _) => a,
        (None, Some(b)) => b,
        (None, None) => true,
    };
    let effort = effort.filter(|e| matches!(e.as_str(), Some("low" | "high" | "max")));
    (on, if on { effort } else { None }, clear_thinking)
}

/// GLM-5.3 Tokenizer with multi-EOS `[154820, 154827, 154829]` and added-token segment caching.
pub struct Tokens {
    pub tok: tokenizers::Tokenizer,
    pub eos_ids: Vec<i32>,
    pub think_end: Option<i32>,
    added: Vec<(String, i32)>,
    first: [bool; 256],
    by2: std::collections::HashMap<[u8; 2], Vec<usize>>,
    segments: std::sync::Mutex<(std::collections::HashMap<String, std::sync::Arc<Vec<i32>>>, usize)>,
}

const SEGMENT_CACHE_TOKENS: usize = 16_000_000;

impl Tokens {
    pub fn load(model_dir: &str, cfg_eos: &[i32]) -> Result<Self, String> {
        let tok = tokenizers::Tokenizer::from_file(format!("{model_dir}/tokenizer.json"))
            .map_err(|e| format!("tokenizer.json: {e}"))?;
        let mut eos_ids = cfg_eos.to_vec();
        if eos_ids.is_empty() {
            for s in ["<|endoftext|>", "<|user|>", "<|observation|>"] {
                if let Some(id) = tok.token_to_id(s) {
                    eos_ids.push(id as i32);
                }
            }
        }
        let think_end = tok.token_to_id("</think>").map(|v| v as i32);
        let mut added: Vec<(String, i32)> = tok
            .get_added_tokens_decoder()
            .iter()
            .map(|(id, t)| (t.content.clone(), *id as i32))
            .collect();
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let identity = std::fs::read_to_string(format!("{model_dir}/tokenizer.json"))
            .ok()
            .and_then(|j| serde_json::from_str::<Value>(&j).ok())
            .map(|j| match &j["normalizer"] {
                Value::Null => true,
                n => n["type"] == "Sequence" && n["normalizers"].as_array().is_some_and(|a| a.is_empty()),
            })
            .unwrap_or(false);
        let exact = tok.get_added_tokens_decoder().values().all(|t| {
            !t.content.is_empty() && (identity || !t.normalized) && !t.single_word && !t.lstrip && !t.rstrip
        });
        if !exact || std::env::var("GLM53_TOKCACHE").map(|v| v == "0").unwrap_or(false) {
            added.clear();
        }
        let mut first = [false; 256];
        let mut by2: std::collections::HashMap<[u8; 2], Vec<usize>> = std::collections::HashMap::new();
        for (k, (s, _)) in added.iter().enumerate() {
            let b = s.as_bytes();
            first[b[0] as usize] = true;
            by2.entry([b[0], if b.len() > 1 { b[1] } else { 0 }])
                .or_default()
                .push(k);
        }
        Ok(Self {
            tok,
            eos_ids,
            think_end,
            added,
            first,
            by2,
            segments: std::sync::Mutex::new((std::collections::HashMap::new(), 0)),
        })
    }

    #[inline]
    pub fn is_eos(&self, id: i32) -> bool {
        self.eos_ids.contains(&id)
    }

    fn encode_segments(&self, text: &str) -> Result<Vec<i32>, String> {
        let (b, mut out, mut last, mut i) = (text.as_bytes(), Vec::new(), 0usize, 0usize);
        while i < b.len() {
            if self.first[b[i] as usize] {
                let two = if i + 1 < b.len() {
                    self.by2.get(&[b[i], b[i + 1]])
                } else {
                    None
                };
                let one = self.by2.get(&[b[i], 0]);
                let hit = two
                    .into_iter()
                    .chain(one)
                    .flat_map(|v| v.iter())
                    .map(|&k| &self.added[k])
                    .find(|(s, _)| b[i..].starts_with(s.as_bytes()));
                if let Some((s, id)) = hit {
                    if i > last {
                        out.extend_from_slice(&self.segment(&text[last..i])?);
                    }
                    out.push(*id);
                    i += s.len();
                    last = i;
                    continue;
                }
            }
            i += 1;
        }
        if last < text.len() {
            out.extend_from_slice(&self.segment(&text[last..])?);
        }
        Ok(out)
    }

    fn segment(&self, piece: &str) -> Result<std::sync::Arc<Vec<i32>>, String> {
        if let Some(v) = self.segments.lock().map_err(|_| "segment cache")?.0.get(piece).cloned() {
            return Ok(v);
        }
        let e = self.tok.encode(piece, false).map_err(|e| e.to_string())?;
        let v = std::sync::Arc::new(e.get_ids().iter().map(|&v| v as i32).collect::<Vec<i32>>());
        let mut g = self.segments.lock().map_err(|_| "segment cache")?;
        if g.1 + v.len() > SEGMENT_CACHE_TOKENS {
            g.0.clear();
            g.1 = 0;
        }
        g.1 += v.len();
        g.0.insert(piece.to_string(), v.clone());
        Ok(v)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>, String> {
        if !self.added.is_empty() {
            return self.encode_segments(text);
        }
        let e = self.tok.encode(text, false).map_err(|e| e.to_string())?;
        Ok(e.get_ids().iter().map(|&v| v as i32).collect())
    }

    /// Decode token IDs preserving `<think>`, `</think>`, `<tool_call>`, `</tool_call>` (which have `special=false`)
    /// while skipping true special tokens (`<|endoftext|>`, `<|user|>`, `<|observation|>`).
    pub fn decode(&self, ids: &[i32]) -> String {
        let v: Vec<u32> = ids.iter().map(|&v| v as u32).collect();
        self.tok.decode(&v, true).unwrap_or_default()
    }
}

/// O(1)-amortized incremental streaming detokenizer holding back partial multi-byte UTF-8 tails.
#[derive(Default)]
pub struct Detok {
    ids: Vec<i32>,
    prefix: usize,
    read: usize,
}

impl Detok {
    pub fn push(&mut self, tokens: &Tokens, id: i32) -> String {
        self.ids.push(id);
        let prev = tokens.decode(&self.ids[self.prefix..self.read]);
        let next = tokens.decode(&self.ids[self.prefix..]);
        if !next.starts_with(&prev) || next.ends_with('\u{FFFD}') {
            return String::new();
        }
        let piece = next[prev.len()..].to_string();
        if !piece.is_empty() {
            self.prefix = self.read;
            self.read = self.ids.len();
        }
        piece
    }

    pub fn flush(&mut self, tokens: &Tokens) -> String {
        if self.read >= self.ids.len() {
            return String::new();
        }
        let prev = tokens.decode(&self.ids[self.prefix..self.read]);
        let next = tokens.decode(&self.ids[self.prefix..]);
        self.prefix = self.read;
        self.read = self.ids.len();
        if next.starts_with(&prev) {
            next[prev.len()..].to_string()
        } else {
            next
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_template_matches_hf_jinja2_exact() {
        let tmpl = Template::new().expect("Template::new");

        // 1. Simple
        let r1 = tmpl
            .render_prompt(&ChatRequest {
                messages: json!([{"role": "user", "content": "Hi"}]),
                tools: None,
                thinking: true,
                effort: None,
                clear_thinking: false,
            })
            .unwrap();
        assert_eq!(
            r1,
            "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Hi<|assistant|><think>"
        );

        // 2. Effort low
        let r2 = tmpl
            .render_prompt(&ChatRequest {
                messages: json!([{"role": "user", "content": "Hi"}]),
                tools: None,
                thinking: true,
                effort: Some(json!("low")),
                clear_thinking: false,
            })
            .unwrap();
        assert_eq!(
            r2,
            "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Hi<|assistant|><think>"
        );

        // 3. Multi-turn keep thinking
        let r3 = tmpl
            .render_prompt(&ChatRequest {
                messages: json!([
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "2+2?"},
                    {"role": "assistant", "reasoning_content": "easy", "content": "4"},
                    {"role": "user", "content": "and +3?"}
                ]),
                tools: None,
                thinking: true,
                effort: None,
                clear_thinking: false,
            })
            .unwrap();
        assert_eq!(
            r3,
            "[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>Be brief.<|user|>2+2?<|assistant|><think>easy</think>4<|user|>and +3?<|assistant|><think>"
        );

        // 4. Multi-turn clear thinking
        let r4 = tmpl
            .render_prompt(&ChatRequest {
                messages: json!([
                    {"role": "user", "content": "2+2?"},
                    {"role": "assistant", "reasoning_content": "easy", "content": "4"},
                    {"role": "user", "content": "and +3?"}
                ]),
                tools: None,
                thinking: true,
                effort: None,
                clear_thinking: true,
            })
            .unwrap();
        assert_eq!(
            r4,
            "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>2+2?<|assistant|><think></think>4<|user|>and +3?<|assistant|><think>"
        );

        // 5. Tools + stringified OpenAI arguments + out-of-order tool_response sorting
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }]);
        let r5 = tmpl
            .render_prompt(&ChatRequest {
                messages: json!([
                    {"role": "user", "content": "Weather in Tokyo and Paris?"},
                    {
                        "role": "assistant",
                        "reasoning_content": "call both",
                        "content": null,
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\",\"unit\":\"celsius\"}"}},
                            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}}
                        ]
                    },
                    {"role": "tool", "tool_call_id": "c2", "content": "15C rainy"},
                    {"role": "tool", "tool_call_id": "c1", "content": "22C sunny"}
                ]),
                tools: Some(tools),
                thinking: true,
                effort: None,
                clear_thinking: false,
            })
            .unwrap();
        let expected_r5 = "[gMASK]<sop><|system|>Reasoning Effort: Max<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n\n{\"name\": \"get_weather\", \"description\": \"Get weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"unit\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}\n\n\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call><|user|>Weather in Tokyo and Paris?<|assistant|><think>call both</think>\n<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>unit</arg_key><arg_value>celsius</arg_value></tool_call><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>unit</arg_key><arg_value>celsius</arg_value></tool_call>\n<|observation|><tool_response>22C sunny</tool_response><tool_response>15C rainy</tool_response><|assistant|><think>";
        assert_eq!(r5, expected_r5);
    }
}
