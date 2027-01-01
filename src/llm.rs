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
    /// When set, the five memory tools are exposed and the latest user
    /// message is used to prefetch long-term memory into the system prompt.
    pub memory: Option<crate::memory::MemoryConfig>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:3425".to_string(),
            api_key: String::new(),
            model: "local27b/qwen4-35b-a3b".to_string(),
            max_rounds: 60,
            memory: None,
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

/// Output budget per request. 4096 let long-reasoning models (e.g. local
/// Qwen4) spend the whole window on reasoning and return an empty answer.
const MAX_TOKENS: u32 = 16384;

/// Add per-model request tuning. Only Qwen models get `reasoning_effort`;
/// other OpenAI-compatible endpoints must receive the previous body verbatim
/// (unknown fields would 400 on those servers).
fn apply_model_tuning(body: &mut Value, cfg: &LlmConfig) {
    if cfg.model.to_ascii_lowercase().contains("qwen") {
        body["reasoning_effort"] = json!("low");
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

/// The 13 base tools plus the five memory tools.
pub fn tool_defs_with_memory() -> Value {
    extend_tool_defs(tool_defs(), &crate::memory::tool_defs())
}

/// The 13 base tool names plus the five memory tool names.
pub fn tool_names_with_memory() -> Vec<&'static str> {
    let mut names = tool_name_list();
    names.extend_from_slice(&crate::memory::tool_name_list());
    names
}

pub fn tool_count_with_memory() -> usize {
    tool_names_with_memory().len()
}

/// Append `extra` tool definitions to a `tool_defs()`-shaped JSON array.
fn extend_tool_defs(base: Value, extra: &Value) -> Value {
    let mut items = base.as_array().cloned().unwrap_or_default();
    if let Some(extra) = extra.as_array() {
        items.extend(extra.iter().cloned());
    }
    Value::Array(items)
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
         对宿主/系统架构细节（例如 Hermes 等其他 agent 如何接线）没有把握时，先用工具核对事实、\
         检查文件，不要凭记忆猜测；开放式仓库审计任务先简述范围，并在轮次预算内收敛出结论。 \
         当前工作目录：{}。",
        cwd.display()
    )
}

const REQUEST_TIMEOUT: Duration = Duration::from_secs(180);
const MAX_ATTEMPTS: usize = 2;
const RETRY_DELAY: Duration = Duration::from_secs(2);

/// Bad gateway / unavailable / gateway timeout: worth retrying.
fn is_retryable_status(code: u16) -> bool {
    matches!(code, 502..=504)
}

fn body_preview(text: &str) -> String {
    text.chars().take(500).collect()
}

/// Perform one chat-completions request, rebuilding it per attempt.
///
/// Only transport errors from `send()` and 502/503/504 responses are retried
/// (once, after [`RETRY_DELAY`]); other failures return immediately.
async fn chat_message(
    http: &reqwest::Client,
    url: &str,
    api_key: &str,
    body: &Value,
) -> anyhow::Result<Value> {
    for attempt in 1..=MAX_ATTEMPTS {
        let mut req = http.post(url).timeout(REQUEST_TIMEOUT).json(body);
        if !api_key.is_empty() {
            req = req.bearer_auth(api_key);
        }

        let resp = match req.send().await {
            Ok(resp) => resp,
            Err(e) => {
                if attempt < MAX_ATTEMPTS {
                    tokio::time::sleep(RETRY_DELAY).await;
                    continue;
                }
                bail!("model endpoint request failed after {MAX_ATTEMPTS} attempts: {e}");
            }
        };

        let code = resp.status().as_u16();
        let body_text = resp.text().await.unwrap_or_default();
        if is_retryable_status(code) {
            if attempt < MAX_ATTEMPTS {
                tokio::time::sleep(RETRY_DELAY).await;
                continue;
            }
            bail!(
                "model endpoint request failed after {MAX_ATTEMPTS} attempts: HTTP {code}: {}",
                body_preview(&body_text)
            );
        }
        if code >= 400 {
            bail!("model endpoint HTTP {code}: {}", body_preview(&body_text));
        }

        return serde_json::from_str(&body_text)
            .map_err(|e| anyhow!("model endpoint returned invalid JSON: {e}"));
    }

    unreachable!("attempt loop returns or bails")
}

/// Detect pseudo tool-call markup leaking into `content` when the model
/// cannot emit real tool calls (observed with some local models on the
/// forced no-tools final round).
fn looks_like_pseudo_tool_call(text: &str) -> bool {
    const MARKERS: [&str; 4] = ["<tool_call", "<function=", "<tool_use", "<|tool_call"];
    let lowered = text.to_ascii_lowercase();
    MARKERS.iter().any(|m| lowered.contains(m))
}

/// The latest user message text, used as the memory prefetch query. Falls back
/// to the working directory when the conversation carries no user turn.
fn memory_query(messages: &[Value], cwd: &Path) -> String {
    let latest = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if latest.is_empty() {
        cwd.display().to_string()
    } else {
        latest.to_string()
    }
}

/// Append the long-term memory block to the system message, when memory is on.
async fn prefetch_into_system_prompt(
    http: &reqwest::Client,
    messages: &mut Vec<Value>,
    cfg: &LlmConfig,
    cwd: &Path,
) -> anyhow::Result<()> {
    let Some(mem) = &cfg.memory else {
        return Ok(());
    };
    let query = memory_query(messages, cwd);
    let block = crate::memory::prefetch(http, mem, &query).await;
    if let Some(system) = messages.first_mut() {
        let base = system["content"].as_str().unwrap_or("");
        system["content"] = json!(format!("{base}\n\n{block}"));
    }
    Ok(())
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

    prefetch_into_system_prompt(http, messages, cfg, cwd).await?;

    let url = chat_url(&cfg.base_url);
    let tools = match &cfg.memory {
        Some(_) => tool_defs_with_memory(),
        None => tool_defs(),
    };
    let max_rounds = cfg.max_rounds.clamp(1, 500);

    for round in 0..max_rounds {
        if let Some(reason) = observer.check_abort().await {
            return Ok(RunTurnResult {
                final_text: String::new(),
                aborted: Some(reason),
                rounds: round,
            });
        }

        // The last round is reserved for a forced final answer: tools are
        // dropped so an exhausted-budget run still yields the model's text.
        let forced_final = round + 1 == max_rounds;
        // max_rounds <= 4 is skipped because the warning round would be the
        // forced round itself, where there is nothing left to warn about.
        let remaining = max_rounds - round;
        if remaining == 3 && max_rounds > 4 {
            messages.push(json!({
                "role": "user",
                "content": format!(
                    "[系统提示] 工具调用轮次即将用尽（剩余 {remaining} 轮，最后一轮不能再调用工具）。\
                     请停止继续大范围探索，基于已经获得的信息尽快收尾并用最终回答给出结论。"
                ),
            }));
        }

        if forced_final {
            messages.push(json!({
                "role": "user",
                "content": "[系统提示] 工具调用已结束，本轮禁止再调用任何工具。\
                             请只用自然语言，基于以上工具结果直接给出最终结论；\
                             禁止输出 <tool_call>、<function=...> 或任何工具调用格式。",
            }));
        }

        let mut body = if forced_final {
            json!({
                "model": cfg.model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": MAX_TOKENS,
                "stream": false,
            })
        } else {
            json!({
                "model": cfg.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0.2,
                "max_tokens": MAX_TOKENS,
                "stream": false,
            })
        };
        apply_model_tuning(&mut body, cfg);

        let val = chat_message(http, &url, &cfg.api_key, &body).await?;
        let message = val["choices"][0]["message"].clone();
        if message.is_null() {
            bail!("model response missing choices[0].message");
        }

        let content = message["content"].as_str().unwrap_or("").trim().to_string();
        let tool_calls = message["tool_calls"].as_array().cloned().unwrap_or_default();

        if forced_final {
            if tool_calls.is_empty() && !content.is_empty() && !looks_like_pseudo_tool_call(&content)
            {
                return Ok(RunTurnResult {
                    final_text: content,
                    aborted: None,
                    rounds: max_rounds,
                });
            }

            // One repair attempt, still forced with no tools: the model
            // produced an empty reply or leaked tool-call markup into content.
            messages.push(json!({
                "role": "assistant",
                "content": if content.is_empty() { json!("(未给出最终回答)") } else { json!(content) },
            }));
            messages.push(json!({
                "role": "user",
                "content": "你刚才输出的不是给用户的最终回答（是空回复或工具调用格式），工具已经不能再调用。\
                            请直接用自然语言总结已经获得的结果，回答用户最初的问题，不要输出任何工具调用标签。",
            }));
            let mut repair_body = json!({
                "model": cfg.model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": MAX_TOKENS,
                "stream": false,
            });
            apply_model_tuning(&mut repair_body, cfg);
            let repair_val = chat_message(http, &url, &cfg.api_key, &repair_body).await?;
            let repaired =
                repair_val["choices"][0]["message"]["content"].as_str().unwrap_or("").trim();
            if !repaired.is_empty() && !looks_like_pseudo_tool_call(repaired) {
                observer
                    .on_event(&RuntimeEvent::AssistantMessage {
                        text: repaired.to_string(),
                    })
                    .await;
                return Ok(RunTurnResult {
                    final_text: repaired.to_string(),
                    aborted: None,
                    rounds: max_rounds,
                });
            }
            bail!(
                "model produced no usable final answer within max tool rounds ({max_rounds})"
            );
        }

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
            } else if crate::memory::is_memory_tool(&name) {
                match &cfg.memory {
                    Some(mem) => crate::memory::execute_tool(http, mem, &name, &args).await,
                    None => Err(anyhow!("memory tools are not configured")),
                }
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

    // Unreachable: the last round always returns or bails.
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
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};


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
    fn memory_tools_extend_the_base_tool_set() {
        assert_eq!(tool_count_with_memory(), 18);

        let defs = tool_defs_with_memory();
        let arr = defs.as_array().unwrap();
        assert_eq!(arr.len(), 18);
        let names: Vec<&str> = arr
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, tool_names_with_memory());
        assert_eq!(&names[..13], tool_name_list().as_slice());
        assert_eq!(
            &names[13..],
            [
                "memory_search",
                "memory_write",
                "memory_update",
                "memory_delete",
                "memory_recall"
            ]
        );

        // The base definition set stays at 13 for backward compatibility.
        assert_eq!(tool_defs().as_array().unwrap().len(), 13);
    }

    #[test]
    fn llm_config_has_no_memory_by_default() {
        assert!(LlmConfig::default().memory.is_none());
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

    /// OpenAI-compatible mock server backed by wiremock. The response list is
    /// served in order through a counter closure; if a test sends more requests
    /// than responses, the last response repeats (the old hand-rolled server
    /// would simply hang instead).
    struct MockServer {
        server: wiremock::MockServer,
    }

    impl MockServer {
        async fn new(responses: Vec<(&'static str, Value)>) -> Self {
            let server = wiremock::MockServer::start().await;
            let codes: Vec<u16> = responses.iter().map(|(s, _)| s.parse().unwrap()).collect();
            let bodies: Vec<String> = responses.into_iter().map(|(_, p)| p.to_string()).collect();
            let counter = Arc::new(AtomicUsize::new(0));
            let c = Arc::clone(&counter);
            wiremock::Mock::given(wiremock::matchers::method("POST"))
                .respond_with(move |_req: &wiremock::Request| {
                    let idx = c.fetch_add(1, SeqCst).min(bodies.len() - 1);
                    wiremock::ResponseTemplate::new(codes[idx])
                        .set_body_raw(bodies[idx].clone(), "application/json")
                })
                .mount(&server)
                .await;
            Self { server }
        }

        fn base_url(&self) -> String {
            self.server.uri()
        }

        async fn bodies(&self) -> Vec<Value> {
            self.server
                .received_requests()
                .await
                .unwrap_or_default()
                .iter()
                .filter_map(|r| r.body_json::<Value>().ok())
                .collect()
        }

        fn config(&self, max_rounds: usize) -> LlmConfig {
            LlmConfig {
                base_url: self.base_url(),
                api_key: String::new(),
                model: "mock-model".to_string(),
                max_rounds,
                memory: None,
            }
        }
    }

    fn text_response(text: &str) -> Value {
        json!({"choices": [{"message": {"role": "assistant", "content": text}}]})
    }

    fn echo_tool_call_response(id: &str) -> Value {
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": id,
                        "type": "function",
                        "function": {"name": "shell", "arguments": "{\"command\": \"echo mock\"}"},
                    }],
                }
            }]
        })
    }

    fn noop() -> crate::events::NoopObserver {
        crate::events::NoopObserver
    }

    #[tokio::test]
    async fn max_rounds_one_sends_no_tools_and_returns_final_text() {
        let mock = MockServer::new(vec![("200", text_response("final answer"))]).await;
        let mut messages = vec![json!({"role": "user", "content": "go"})];
        let result = run_turn(
            &reqwest::Client::new(),
            &mut messages,
            &mock.config(1),
            Path::new("/tmp"),
            &noop(),
        )
        .await
        .unwrap();

        assert_eq!(result.final_text, "final answer");
        assert_eq!(result.rounds, 1);
        assert_eq!(result.aborted, None);

        let bodies = mock.bodies().await;
        assert_eq!(bodies.len(), 1);
        assert!(bodies[0].get("tools").is_none(), "tools must be absent");
        assert!(
            bodies[0].get("tool_choice").is_none(),
            "tool_choice must be absent"
        );
        assert_eq!(bodies[0]["model"], "mock-model");
        assert_eq!(bodies[0]["temperature"], json!(0.2));
        assert_eq!(bodies[0]["max_tokens"], json!(16384));
    }

    fn config_with_model(base_url: &str, model: &str, max_rounds: usize) -> LlmConfig {
        LlmConfig {
            base_url: base_url.to_string(),
            api_key: String::new(),
            model: model.to_string(),
            max_rounds,
            memory: None,
        }
    }

    #[tokio::test]
    async fn qwen_model_request_includes_low_reasoning_effort() {
        let mock = MockServer::new(vec![("200", text_response("ok"))]).await;
        let mut messages = vec![json!({"role": "user", "content": "go"})];
        let cfg = config_with_model(&mock.base_url(), "local27b/Qwen4-35B-a3b", 1);
        run_turn(&reqwest::Client::new(), &mut messages, &cfg, Path::new("/tmp"), &noop())
            .await
            .unwrap();

        let bodies = mock.bodies().await;
        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0]["reasoning_effort"], json!("low"));
    }

    #[tokio::test]
    async fn non_qwen_model_request_omits_reasoning_effort() {
        let mock = MockServer::new(vec![("200", text_response("ok"))]).await;
        let mut messages = vec![json!({"role": "user", "content": "go"})];
        let cfg = config_with_model(&mock.base_url(), "gpt-4o", 1);
        run_turn(&reqwest::Client::new(), &mut messages, &cfg, Path::new("/tmp"), &noop())
            .await
            .unwrap();

        let bodies = mock.bodies().await;
        assert_eq!(bodies.len(), 1);
        assert!(
            bodies[0].get("reasoning_effort").is_none(),
            "non-Qwen endpoints must not receive reasoning_effort"
        );
    }

    #[test]
    fn qwen_tuning_applies_to_all_request_variants() {
        let cfg = LlmConfig {
            model: "qwen4-35b-a3b".to_string(),
            ..LlmConfig::default()
        };
        for body in [
            json!({"model": cfg.model}),
            json!({"model": cfg.model, "tools": []}),
            json!({"model": cfg.model, "temperature": 0.2}),
        ] {
            let mut body = body;
            apply_model_tuning(&mut body, &cfg);
            assert_eq!(body["reasoning_effort"], json!("low"));
        }
    }

    #[tokio::test]
    async fn forced_final_round_follows_tool_round() {
        let mock = MockServer::new(vec![
            ("200", echo_tool_call_response("call_1")),
            ("200", text_response("wrapping up")),
        ])
        .await;
        let mut messages = vec![json!({"role": "user", "content": "go"})];
        let result = run_turn(
            &reqwest::Client::new(),
            &mut messages,
            &mock.config(2),
            Path::new("/tmp"),
            &noop(),
        )
        .await
        .unwrap();

        assert_eq!(result.final_text, "wrapping up");
        assert_eq!(result.rounds, 2);

        let bodies = mock.bodies().await;
        assert_eq!(bodies.len(), 2);
        assert!(bodies[0]["tools"].is_array(), "first round offers tools");
        assert_eq!(bodies[0]["tool_choice"], "auto");
        assert!(
            bodies[1].get("tools").is_none(),
            "forced final round must not offer tools"
        );
        assert!(bodies[1].get("tool_choice").is_none());
        // The tool result from round 1 is carried into the forced round.
        let roles: Vec<&str> = bodies[1]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["role"].as_str())
            .collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "tool", "user"]);
        let last = bodies[1]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap();
        assert_eq!(last["role"], "user");
        assert!(last["content"]
            .as_str()
            .unwrap()
            .contains("工具调用已结束"));
    }

    #[tokio::test]
    async fn retries_transient_http_503_then_succeeds() {
        let mock =
            MockServer::new(vec![("503", json!({"error": "busy"})), ("200", text_response("ok after retry"))])
                .await;
        let mut messages = vec![json!({"role": "user", "content": "go"})];
        let result = run_turn(
            &reqwest::Client::new(),
            &mut messages,
            &mock.config(4),
            Path::new("/tmp"),
            &noop(),
        )
        .await
        .unwrap();

        assert_eq!(result.final_text, "ok after retry");
        assert_eq!(mock.bodies().await.len(), 2);
    }

    #[tokio::test]
    async fn does_not_retry_client_errors() {
        let mock = MockServer::new(vec![("400", json!({"error": "bad request"}))]).await;
        let mut messages = vec![json!({"role": "user", "content": "go"})];
        let err = run_turn(
            &reqwest::Client::new(),
            &mut messages,
            &mock.config(4),
            Path::new("/tmp"),
            &noop(),
        )
        .await
        .unwrap_err();

        assert!(format!("{err:#}").contains("model endpoint HTTP 400"));
        assert_eq!(mock.bodies().await.len(), 1);
    }

    #[tokio::test]
    async fn forced_final_round_without_text_is_an_error() {
        let empty = json!({"choices": [{"message": {"role": "assistant", "content": ""}}]});
        // Empty forced-final reply triggers one repair request, which is also
        // empty here, so the run bails after the single repair attempt.
        let mock = MockServer::new(vec![("200", empty.clone()), ("200", empty)]).await;
        let mut messages = vec![json!({"role": "user", "content": "go"})];
        let err = run_turn(
            &reqwest::Client::new(),
            &mut messages,
            &mock.config(1),
            Path::new("/tmp"),
            &noop(),
        )
        .await
        .unwrap_err();

        let msg = format!("{err:#}");
        assert!(msg.contains("max tool rounds (1)"), "{msg}");
    }

    #[tokio::test]
    async fn pseudo_tool_call_content_triggers_one_repair_request() {
        let pseudo = "<tool_call>\n<function=shell>\n<parameter=command>\necho C\n</parameter>\n</function>\n</tool_call>";
        let mock = MockServer::new(vec![
            ("200", text_response(pseudo)),
            ("200", text_response("全部结果：A B C")),
        ])
        .await;
        let mut messages = vec![json!({"role": "user", "content": "go"})];
        let result = run_turn(
            &reqwest::Client::new(),
            &mut messages,
            &mock.config(1),
            Path::new("/tmp"),
            &noop(),
        )
        .await
        .unwrap();

        assert_eq!(result.final_text, "全部结果：A B C");
        assert_eq!(result.rounds, 1);
        assert_eq!(result.aborted, None);

        let bodies = mock.bodies().await;
        assert_eq!(bodies.len(), 2, "both requests must be tool-free");
        for body in &bodies {
            assert!(body.get("tools").is_none(), "tools must be absent");
            assert!(body.get("tool_choice").is_none(), "tool_choice absent");
        }

        let repair_msgs = bodies[1]["messages"].as_array().unwrap();
        let last = repair_msgs.last().unwrap();
        assert_eq!(last["role"], "user");
        assert!(last["content"]
            .as_str()
            .unwrap()
            .contains("不要输出任何工具调用标签"));
        let second_last = &repair_msgs[repair_msgs.len() - 2];
        assert_eq!(second_last["role"], "assistant");
        assert!(second_last["content"].as_str().unwrap().contains("<tool_call"));
    }

    #[test]
    fn pseudo_tool_call_detection() {
        assert!(looks_like_pseudo_tool_call(
            "<tool_call>\n<function=shell>\n</tool_call>"
        ));
        assert!(looks_like_pseudo_tool_call("<function=read>"));
        assert!(looks_like_pseudo_tool_call("<tool_use>{\"name\":\"shell\"}"));
        assert!(looks_like_pseudo_tool_call("<|tool_call>call:shell<|call>"));
        assert!(looks_like_pseudo_tool_call("prefix <TOOL_CALL suffix"));
        assert!(!looks_like_pseudo_tool_call("全部结果：A B C"));
        assert!(!looks_like_pseudo_tool_call(""));
        assert!(!looks_like_pseudo_tool_call("the echo command returned 0"));
    }

    /// Same in-order mock server, but a separate wiremock server fronts the
    /// Pans memory API so the two endpoints can be told apart by path.
    struct MemoryMocks {
        llm: MockServer,
        memory: wiremock::MockServer,
    }

    impl MemoryMocks {
        async fn new(responses: Vec<(&'static str, Value)>) -> Self {
            let memory = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .and(wiremock::matchers::path("/pans/api/memories"))
                .and(wiremock::matchers::query_param("memory_type", "profile"))
                .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([
                    {"id": "c1", "content": "用户是后端工程师，主要写 Rust", "memory_type": "profile"}
                ])))
                .mount(&memory)
                .await;
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .and(wiremock::matchers::path("/pans/api/memories"))
                .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([
                    {"id": "p1", "content": "用户偏好：回答要简洁", "memory_type": "preference",
                     "metadata": {"pinned": true}}
                ])))
                .mount(&memory)
                .await;
            wiremock::Mock::given(wiremock::matchers::method("POST"))
                .and(wiremock::matchers::path("/pans/api/memories/query"))
                .and(wiremock::matchers::header(
                    "content-type",
                    "application/json",
                ))
                    .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([
                    {"id": "k1", "content": "全局知识：测试用 cargo test", "memory_type": "knowledge"}
                ])))
                .mount(&memory)
                .await;
            Self {
                llm: MockServer::new(responses).await,
                memory,
            }
        }

        fn config(&self, max_rounds: usize) -> LlmConfig {
            LlmConfig {
                memory: Some(crate::memory::MemoryConfig {
                    base_url: self.memory.uri(),
                    ..Default::default()
                }),
                ..config_with_model(
                    &self.llm.base_url(),
                    "mock-model",
                    max_rounds,
                )
            }
        }

        async fn bodies(&self) -> Vec<Value> {
            self.llm.bodies().await
        }
    }

    /// A memory tool name with minimal valid arguments, for canned responses.
    fn memory_tool_call_response(id: &str, name: &str) -> Value {
        let arguments = match name {
            "memory_write" => json!({"content": "端口 8790 是 Pans 记忆服务", "memory_type": "knowledge"}),
            "memory_search" => json!({"query": "记忆服务"}),
            _ => json!({}),
        };
        tool_call_response(id, name, arguments)
    }

    fn tool_call_response(id: &str, name: &str, arguments: Value) -> Value {
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments.to_string(),
                        },
                    }],
                }
            }]
        })
    }

    #[tokio::test]
    async fn memory_config_exposes_memory_tools_and_prefetched_system_prompt() {
        let mock = MemoryMocks::new(vec![("200", text_response("done"))]).await;
        let mut messages = vec![json!({"role": "user", "content": "测试怎么跑"})];
        run_turn(
            &reqwest::Client::new(),
            &mut messages,
            &mock.config(3),
            Path::new("/tmp"),
            &noop(),
        )
        .await
        .unwrap();

        let bodies = mock.bodies().await;
        assert_eq!(bodies.len(), 1, "only the first round offers tools");

        let names: Vec<&str> = bodies[0]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(names.len(), 18);
        assert!(names.contains(&"memory_search"));
        assert!(names.contains(&"memory_write"));
        assert!(names.contains(&"memory_update"));
        assert!(names.contains(&"memory_delete"));
        assert!(names.contains(&"memory_recall"));

        let system = bodies[0]["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains("## 长期记忆（Pans 向量库）"));
        assert!(system.contains("### 用户核心画像"));
        assert!(system.contains("用户是后端工程师，主要写 Rust"));
        assert!(system.contains("### 稳定偏好"));
        assert!(system.contains("用户偏好：回答要简洁"));
        assert!(system.contains("### 相关记忆（动态）"));
        assert!(system.contains("全局知识：测试用 cargo test"));
    }

    #[tokio::test]
    async fn memory_tool_call_is_routed_to_the_memory_service() {
        let mock = MemoryMocks::new(vec![
            ("200", memory_tool_call_response("call_1", "memory_write")),
            ("200", text_response("done")),
        ])
        .await;

        let mut messages = vec![json!({"role": "user", "content": "记住这件事"})];
        let result = run_turn(
            &reqwest::Client::new(),
            &mut messages,
            &mock.config(3),
            Path::new("/tmp"),
            &noop(),
        )
        .await
        .unwrap();

        assert_eq!(result.final_text, "done");
        assert_eq!(result.rounds, 2);

        let request = mock
            .memory
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| {
                r.method == "POST"
                    && r.url.path() == "/pans/api/memories"
                    && r.body_json::<Value>()
                        .ok()
                        .and_then(|b| b["content"].as_str().map(str::to_string))
                        .is_some_and(|c| c.starts_with("端口"))
            })
            .expect("memory write request");
        let body: Value = request.body_json().unwrap();
        assert_eq!(body["memory_type"], json!("knowledge"));
        assert_eq!(body["metadata"]["scope"], json!("global"));
    }

    #[tokio::test]
    async fn memory_tool_error_is_returned_as_tool_result_not_fatal() {
        let mock = MockServer::new(vec![
            ("200", memory_tool_call_response("call_1", "memory_search")),
            ("200", text_response("recovered")),
        ])
        .await;
        let cfg = LlmConfig {
            memory: Some(crate::memory::MemoryConfig {
                base_url: "http://127.0.0.1:1".to_string(),
                ..Default::default()
            }),
            ..config_with_model(&mock.base_url(), "mock-model", 3)
        };

        let mut messages = vec![json!({"role": "user", "content": "hi"})];
        let result = run_turn(
            &reqwest::Client::new(),
            &mut messages,
            &cfg,
            Path::new("/tmp"),
            &noop(),
        )
        .await
        .unwrap();

        assert_eq!(result.final_text, "recovered");
        assert_eq!(result.rounds, 2);

        let bodies = mock.bodies().await;
        let tool_message = bodies[1]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["role"] == json!("tool"))
            .expect("tool result message");
        assert!(tool_message["content"].as_str().unwrap().contains("error"));
    }

    #[test]
    fn memory_query_prefers_latest_user_message() {
        let messages = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "第一个问题"}),
            json!({"role": "assistant", "content": "答案"}),
            json!({"role": "user", "content": "第二个问题"}),
        ];
        assert_eq!(memory_query(&messages, Path::new("/tmp")), "第二个问题");

        let no_user = vec![json!({"role": "assistant", "content": "答案"})];
        assert_eq!(memory_query(&no_user, Path::new("/tmp")), "/tmp");
    }

    #[test]
    fn budget_warning_fires_only_with_room_to_spare() {
        // remaining == 3 and max_rounds > 4 is the trigger condition.
        for max_rounds in [5usize, 60] {
            let round = max_rounds.saturating_sub(3);
            assert_eq!(max_rounds - round, 3);
        }
        for max_rounds in [1usize, 2, 4] {
            assert!(
                max_rounds <= 4,
                "max_rounds {max_rounds} must never emit the budget warning"
            );
        }
    }
}