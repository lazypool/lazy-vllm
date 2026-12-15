use anyhow::{Result, bail};
use serde_json::Value;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    ChatMl,
    Llama3,
    Gemma,
    Unknown,
    Plain,
}

#[derive(Clone, Debug)]
pub struct ChatTemplate {
    pub family: Family,
    pub bos: Option<String>,
    pub eos: Option<String>,
}

fn token_str(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("content").and_then(Value::as_str).map(str::to_string),
        _ => None,
    }
}

fn template_str(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => a
            .iter()
            .find(|t| t["name"] == "default")
            .or_else(|| a.first())
            .and_then(|t| t["template"].as_str())
            .map(str::to_string),
        _ => None,
    }
}

fn read_json(p: &Path) -> Value {
    std::fs::read_to_string(p).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Value::Null)
}

impl ChatTemplate {
    pub fn load(dir: &Path) -> Self {
        let tc = read_json(&dir.join("tokenizer_config.json"));
        let tj = read_json(&dir.join("tokenizer.json"));
        let tmpl = template_str(&tc["chat_template"])
            .or_else(|| template_str(&tj["chat_template"]))
            .or_else(|| std::fs::read_to_string(dir.join("chat_template.jinja")).ok());
        Self::from_parts(tmpl.as_deref(), token_str(&tc["bos_token"]), token_str(&tc["eos_token"]))
    }

    pub fn from_parts(tmpl: Option<&str>, bos: Option<String>, eos: Option<String>) -> Self {
        let family = match tmpl {
            None => Family::Plain,
            Some(t) if t.contains("<|im_start|>") => Family::ChatMl,
            Some(t) if t.contains("<|start_header_id|>") => Family::Llama3,
            Some(t) if t.contains("<start_of_turn>") => Family::Gemma,
            Some(_) => Family::Unknown,
        };
        Self { family, bos, eos }
    }

    pub fn render(&self, msgs: &[Message]) -> Result<String> {
        if msgs.is_empty() {
            bail!("messages is empty");
        }
        if let Some(m) = msgs.iter().find(|m| !matches!(m.role.as_str(), "system" | "user" | "assistant")) {
            bail!("unsupported role {:?}", m.role);
        }
        let mut s = String::new();
        match self.family {
            Family::ChatMl => {
                for m in msgs {
                    s += &format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content);
                }
                s += "<|im_start|>assistant\n";
            }
            Family::Llama3 => {
                s += self.bos.as_deref().unwrap_or("<|begin_of_text|>");
                for m in msgs {
                    s += &format!("<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>", m.role, m.content.trim());
                }
                s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
            Family::Gemma => {
                s += self.bos.as_deref().unwrap_or("<bos>");
                let (sys, rest) = match msgs[0].role.as_str() {
                    "system" => (Some(msgs[0].content.trim()), &msgs[1..]),
                    _ => (None, msgs),
                };
                for (i, m) in rest.iter().enumerate() {
                    let role = if m.role == "assistant" { "model" } else { "user" };
                    let body = match (i, sys) {
                        (0, Some(p)) => format!("{p}\n\n{}", m.content.trim()),
                        _ => m.content.trim().to_string(),
                    };
                    s += &format!("<start_of_turn>{role}\n{body}<end_of_turn>\n");
                }
                s += "<start_of_turn>model\n";
            }
            Family::Unknown => bail!("chat template is not one of the supported families (ChatML, Llama 3, Gemma)"),
            Family::Plain => {
                if self.bos.is_none() && self.eos.is_none() {
                    bail!("model has no chat template and no BOS/EOS token to build one");
                }
                s += self.bos.as_deref().unwrap_or("");
                let sep = self.eos.as_deref().unwrap_or("\n");
                for m in msgs {
                    s += &format!("{}: {}{sep}", m.role, m.content);
                }
                s += "assistant:";
            }
        }
        Ok(s)
    }
}

pub fn messages(v: &Value) -> Result<Vec<Message>> {
    let Some(a) = v.as_array() else { bail!("missing messages") };
    a.iter()
        .map(|m| {
            let role = m["role"].as_str().ok_or_else(|| anyhow::anyhow!("message without role"))?;
            let content = match &m["content"] {
                Value::String(s) => s.clone(),
                Value::Array(parts) => parts.iter().filter_map(|p| (p["type"] == "text").then(|| p["text"].as_str()).flatten()).collect::<Vec<_>>().join(""),
                _ => bail!("message without text content"),
            };
            Ok(Message { role: role.to_string(), content })
        })
        .collect()
}
