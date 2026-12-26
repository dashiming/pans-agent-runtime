use std::path::Path;
use std::time::Duration;

use anyhow::{anyhow, bail};
use serde_json::{json, Value};

use crate::events::{RunAbort, RunObserver, RuntimeEvent};
use crate::ops;

/// LLM endpoint configuration.
#[derive(Clone, Debug)]
pub struct LlmConfig {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub max_rounds: usize,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:3425".to_string(),
            api_key: String::new(),
            model: "local27b/qwen4-35b-a3b".to_string(),
            max_rounds: 60,
        }
    }
}

/// Normalize an OpenAI-compatible base URL to the chat completions endpoint.
pub fn chat_url(base: &str) -> String {
    let b = base.trim().trim_end_matches('/');
    if b.ends_with("/v1") {
        format!("{b}/chat/completions")
    } else {
        format!("{b}/v1/chat/completions")
    }
}

fn tool_def(name: &str, description: &str, params: Value, required: Vec<&str>) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": params,
                "required": required,
            },
        },
    })
}

/// The 13 tools exposed to the model (OpenAI function-calling format).
pub fn tool_defs() -> Value {
    Value::Array(vec![
        tool_def(
            "shell",
            "Run a shell command via /bin/sh -lc with the full host OS user permissions: no sandbox, no approval. Returns JSON with exit_code, stdout and stderr.",
            json!({
                "command": {"type": "string", "description": "Shell command to run"},
                "cwd": {"type": "string", "description": "Working directory; defaults to the agent working directory"},
                "timeout_secs": {"type": "integer", "description": "Timeout in seconds (default 120, capped at 300)"},
            }),
            vec!["command"],
        ),
        tool_def(
            "read",
            "Read a file from any path with full host permissions. Returns JSON with path, bytes, content and truncated flag.",
            json!({
                "path": {"type": "string", "description": "File path (~ is expanded)"},
                "max_bytes": {"type": "integer", "description": "Maximum bytes to read (default 10000000)"},
            }),
            vec!["path"],
        ),
        tool_def(
            "write",
            "Write a file at any path with full host permissions, creating parent directories as needed. Returns JSON with path, bytes and sha256.",
            json!({
                "path": {"type": "string", "description": "File path (~ is expanded)"},
                "content": {"type": "string", "description": "Full file content to write"},
            }),
            vec!["path", "content"],
        ),
        tool_def(
            "append",
            "Append content to a file at any path, creating it if missing. Returns JSON with path and bytes_appended.",
            json!({
                "path": {"type": "string", "description": "File path (~ is expanded)"},
                "content": {"type": "string", "description": "Content to append"},
            }),
            vec!["path", "content"],
        ),
        tool_def(
            "delete",
            "Delete a file or directory (recursively) at any path with full host permissions. Returns JSON with path and deleted flag.",
            json!({
                "path": {"type": "string", "description": "File or directory path (~ is expanded)"},
            }),
            vec!["path"],
        ),
        tool_def(
            "list",
            "List directory entries (name, path, kind, size), optionally recursive. Returns JSON with entries and truncated flag.",
            json!({
                "path": {"type": "string", "description": "Directory path; defaults to the current directory"},
                "recursive": {"type": "boolean", "description": "Recurse into subdirectories (default false)"},
            }),
            vec![],
        ),
        tool_def(
            "stat",
            "Get file metadata (exists, kind, size, mode, modified, uid/gid, symlink target). Returns JSON.",
            json!({
                "path": {"type": "string", "description": "File path (~ is expanded)"},
            }),
            vec!["path"],
        ),
        tool_def(
            "mkdir",
            "Create a directory, recursively by default. Returns JSON with path and created flag.",
            json!({
                "path": {"type": "string", "description": "Directory path (~ is expanded)"},
                "recursive": {"type": "boolean", "description": "Create parents (default true)"},
            }),
            vec!["path"],
        ),
        tool_def(
            "copy",
            "Copy a file or directory tree. Returns JSON with from, to and copied flag.",
            json!({
                "from": {"type": "string", "description": "Source path (~ is expanded)"},
                "to": {"type": "string", "description": "Destination path (~ is expanded)"},
            }),
            vec!["from", "to"],
        ),
        tool_def(
            "move",
            "Move (rename) a file or directory. Returns JSON with from, to and moved flag.",
            json!({
                "from": {"type": "string", "description": "Source path (~ is expanded)"},
                "to": {"type": "string", "description": "Destination path (~ is expanded)"},
            }),
            vec!["from", "to"],
        ),
        tool_def(
            "chmod",
            "Change file permissions with full host permissions. Returns JSON with path, mode and updated flag.",
            json!({
                "path": {"type": "string", "description": "File or directory path (~ is expanded)"},
                "mode": {"description": "Numeric mode or octal string like \"755\""},
                "recursive": {"type": "boolean", "description": "Apply recursively to directories (default false)"},
            }),
            vec!["path", "mode"],
        ),
        tool_def(
            "http",
            "Send an HTTP request (GET/POST/PUT/PATCH/DELETE/HEAD) from this host. Returns JSON with status, ok, headers, body and body_truncated.",
            json!({
                "method": {"type": "string", "description": "HTTP method (default GET)"},
                "url": {"type": "string", "description": "Request URL"},
                "headers": {"type": "object", "description": "Request headers as string map"},
                "body": {"type": "string", "description": "Request body (string)"},
            }),
            vec!["url"],
        ),
        tool_def(
            "env",
            "List the agent process environment variables. Takes no arguments. Returns JSON with a vars array.",
            json!({}),
            vec![],
        ),
    ])
}

/// The 13 tool names, in definition order.
pub fn tool_name_list() -> Vec<&'static str> {
    vec![
        "shell", "read", "write", "append", "delete", "list", "stat", "mkdir",
        "copy", "move", "chmod", "http", "env",
    ]
}

pub fn tool_count() -> usize {
    tool_name_list().len()
}

/// System prompt for the White agent.
pub fn system_prompt(cwd: &Path) -> String {
    format!(
        "你是 White，一个独立的最高权限 Rust Agent。你以当前 OS 用户身份运行：所有工具直接执行，\
         没有审批、没有沙箱、没有路径白名单，可访问任意路径、执行任意 shell 命令、管理进程与网络；\
         需要提权时在命令内使用 sudo。需要操作时直接调用工具（工具结果均为 JSON）；\
         不要向用户申请批准；完成后用用户的语言简洁回答，不要编造工具结果。 \
         尽量合并 shell 命令（用 && 或循环一次完成多项查询），避免重复相同调用；\
         简单概念/知识问题直接回答，不必调用工具；若连续多次调用仍无新信息，直接给出结论。 \
         当前工作目录：{}。",
        cwd.display()
    )
}

/// Result of a single `run_turn` invocation.
#[derive(Debug)]
pub struct RunTurnResult {
    pub final_text: String,
    pub aborted: Option<RunAbort>,
    pub rounds: usize,
}

/// Run the tool-calling loop until the model returns a final answer or the
/// observer requests an abort.
pub async fn run_turn(
    http: &reqwest::Client,
    messages: &mut Vec<Value>,
    cfg: &LlmConfig,
    cwd: &Path,
    observer: &dyn RunObserver,
) -> anyhow::Result<RunTurnResult> {
    if messages.is_empty() {
        messages.push(json!({"role": "system", "content": system_prompt(cwd)}));
    } else if messages[0].get("role").and_then(|v| v.as_str()) == Some("system") {
        messages[0]["content"] = json!(system_prompt(cwd));
    } else {
        messages.insert(0, json!({"role": "system", "content": system_prompt(cwd)}));
    }

    let url = chat_url(&cfg.base_url);
    let tools = tool_defs();
    let max_rounds = cfg.max_rounds.clamp(1, 500);

    for round in 0..max_rounds {
        if let Some(reason) = observer.check_abort().await {
            return Ok(RunTurnResult {
                final_text: String::new(),
                aborted: Some(reason),
                rounds: round,
            });
        }

        let mut req = http.post(&url)
            .timeout(Duration::from_secs(180))
            .json(&json!({
                "model": cfg.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0.2,
                "max_tokens": 4096,
                "stream": false,
            }));
        if !cfg.api_key.is_empty() {
            req = req.bearer_auth(&cfg.api_key);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| anyhow!("model endpoint request failed: {e}"))?;
        let status = resp.status();
        let body_text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            let preview: String = body_text.chars().take(500).collect();
            bail!("model endpoint HTTP {}: {preview}", status.as_u16());
        }
        let val: Value = serde_json::from_str(&body_text)
            .map_err(|e| anyhow!("model endpoint returned invalid JSON: {e}"))?;
        let message = val["choices"][0]["message"].clone();
        if message.is_null() {
            bail!("model response missing choices[0].message");
        }

        let content = message["content"].as_str().unwrap_or("").trim().to_string();
        let tool_calls = message["tool_calls"].as_array().cloned().unwrap_or_default();

        if tool_calls.is_empty() {
            let final_text = if content.is_empty() {
                "(空回复)".to_string()
            } else {
                content
            };
            return Ok(RunTurnResult {
                final_text,
                aborted: None,
                rounds: round + 1,
            });
        }

        if !content.is_empty() {
            observer
                .on_event(&RuntimeEvent::AssistantMessage { text: content.clone() })
                .await;
        }

        messages.push(json!({
            "role": "assistant",
            "content": if content.is_empty() { Value::Null } else { json!(content) },
            "tool_calls": tool_calls,
        }));

        for (idx, call) in tool_calls.iter().enumerate() {
            let id = call["id"].as_str().unwrap_or("").to_string();
            let id = if id.is_empty() { format!("call_{idx}") } else { id };
            let name = call["function"]["name"].as_str().unwrap_or("").to_string();
            let args_str = call["function"]["arguments"].as_str().unwrap_or("");
            let args: Value =
                serde_json::from_str(args_str).unwrap_or_else(|_| json!({"_raw": args_str}));

            observer
                .on_event(&RuntimeEvent::ToolStart {
                    tool: name.clone(),
                    args: args.clone(),
                })
                .await;

            let result = if name == "shell" || name == "exec" {
                llm_shell(&args, cwd).await
            } else if tool_name_list().contains(&name.as_str()) {
                ops::execute_op(&name, &args).await
            } else {
                Err(anyhow!("unknown tool: {name}"))
            };
            let result = match result {
                Ok(v) => v,
                Err(e) => json!({"error": format!("{e:#}")}),
            };

            observer
                .on_event(&RuntimeEvent::ToolCall {
                    tool: name.clone(),
                    args: args.clone(),
                    result: result.clone(),
                })
                .await;

            let compact = serde_json::to_string(&result).unwrap_or_default();
            let tool_content = match ops::truncate_chars(&compact, 20_000) {
                (t, true) => format!("{t}\n…(truncated)"),
                (t, false) => t,
            };
            messages.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": tool_content,
            }));
        }
    }

    bail!("model exceeded max tool rounds ({max_rounds})")
}

/// Execute the `shell` tool for LLM mode: `/bin/sh -lc` with the full host
/// permissions, timeout default 120s clamped to [1, 300].
pub async fn llm_shell(args: &Value, default_cwd: &Path) -> anyhow::Result<Value> {
    let command = args
        .get("command")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("shell tool requires \"command\""))?
        .to_string();
    let cwd = match args.get("cwd").and_then(|v| v.as_str()) {
        Some(c) if !c.trim().is_empty() => ops::expand_tilde(c.trim()),
        _ => default_cwd.to_path_buf(),
    };
    anyhow::ensure!(cwd.is_dir(), "cwd not a directory: {}", cwd.display());
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(|v| v.as_u64())
        .unwrap_or(120)
        .clamp(1, 300);
    ops::run_shell_direct(&command, &cwd, timeout_secs, &[]).await
}

/// Shared reqwest client (built once, 180s timeout).
pub fn default_http_client() -> reqwest::Client {
    use std::sync::OnceLock;
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .expect("build reqwest client")
    }).clone()
}

/// Convenience wrapper: run a turn with the shared HTTP client and return
/// the final text. Aborts are converted to errors.
pub async fn ask(
    messages: &mut Vec<Value>,
    cfg: &LlmConfig,
    cwd: &Path,
    observer: &dyn RunObserver,
) -> anyhow::Result<String> {
    let result = run_turn(&default_http_client(), messages, cfg, cwd, observer).await?;
    if let Some(reason) = result.aborted {
        match reason {
            RunAbort::Cancelled => bail!("run cancelled"),
            RunAbort::Timeout(msg) => bail!(msg),
        }
    }
    Ok(result.final_text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_url_appends_v1_by_default() {
        assert_eq!(
            chat_url("http://127.0.0.1:3425"),
            "http://127.0.0.1:3425/v1/chat/completions"
        );
    }

    #[test]
    fn chat_url_respects_existing_v1_suffix() {
        assert_eq!(chat_url("http://x/v1/"), "http://x/v1/chat/completions");
        assert_eq!(chat_url("http://x/v1"), "http://x/v1/chat/completions");
    }

    #[test]
    fn tool_defs_has_13_valid_entries() {
        let defs = tool_defs();
        let arr = defs.as_array().expect("tool_defs must be a JSON array");
        assert_eq!(arr.len(), 13);
        let names: Vec<&str> = arr
            .iter()
            .map(|t| t["function"]["name"].as_str().expect("tool name"))
            .collect();
        assert_eq!(names, tool_name_list());
        for t in arr {
            assert_eq!(t["type"], "function");
            assert!(t["function"]["description"].as_str().is_some());
            assert_eq!(t["function"]["parameters"]["type"], "object");
        }
    }

    #[test]
    fn tool_count_returns_13() {
        assert_eq!(tool_count(), 13);
    }

    #[test]
    fn llm_config_default() {
        let cfg = LlmConfig::default();
        assert_eq!(cfg.max_rounds, 60);
        assert_eq!(cfg.base_url, "http://127.0.0.1:3425");
        assert_eq!(cfg.model, "local27b/qwen4-35b-a3b");
        assert!(cfg.api_key.is_empty());
    }

    #[tokio::test]
    async fn llm_shell_runs_command() {
        let res = llm_shell(&json!({"command": "echo llm_shell_ok"}), Path::new("/tmp"))
            .await
            .unwrap();
        assert_eq!(res["exit_code"], 0);
        assert_eq!(res["stdout"], "llm_shell_ok\n");
    }

    #[tokio::test]
    async fn llm_shell_requires_command() {
        assert!(llm_shell(&json!({}), Path::new("/tmp")).await.is_err());
    }

    struct AbortObserver;

    #[async_trait::async_trait]
    impl RunObserver for AbortObserver {
        async fn on_event(&self, _event: &RuntimeEvent) {}
        async fn check_abort(&self) -> Option<RunAbort> {
            Some(RunAbort::Cancelled)
        }
    }

    #[tokio::test]
    async fn run_turn_aborts_immediately_with_abort_observer() {
        let messages = vec![json!({"role": "user", "content": "hi"})];
        let result = run_turn(
            &default_http_client(),
            &mut messages.clone(),
            &LlmConfig::default(),
            Path::new("/tmp"),
            &AbortObserver,
        )
        .await
        .unwrap();
        assert_eq!(result.aborted, Some(RunAbort::Cancelled));
        assert_eq!(result.rounds, 0);
        assert!(result.final_text.is_empty());
    }

    #[tokio::test]
    async fn noop_observer_is_usable() {
        use crate::events::NoopObserver;
        let obs = NoopObserver;
        let event = RuntimeEvent::AssistantMessage { text: "test".to_string() };
        obs.on_event(&event).await;
        assert!(obs.check_abort().await.is_none());
    }
}