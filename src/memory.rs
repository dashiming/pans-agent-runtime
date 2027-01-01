// Pans vector-memory support: five tools (`memory_search`, `memory_write`,
// `memory_update`, `memory_delete`, `memory_recall`) plus a best-effort
// per-turn prefetch of pinned user preferences and globally relevant knowledge.
// All storage lives in the Pans `pans_memories` table behind its REST API.

use std::time::Duration;

use anyhow::{bail, Context as _, Result};
use serde_json::{json, Value};

/// Pans memory service connection + identity used for the memory tools.
#[derive(Clone, Debug)]
pub struct MemoryConfig {
    pub base_url: String,
    pub api_token: String,
    pub user_id: String,
    pub session_id: String,
    pub source: String,
    /// Fetch preferences + relevant global knowledge before each turn.
    pub prefetch: bool,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8790".to_string(),
            api_token: String::new(),
            user_id: "default".to_string(),
            session_id: "default".to_string(),
            source: "white".to_string(),
            prefetch: true,
        }
    }
}

const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
const PREFETCH_PREFERENCE_LIMIT: u64 = 8;
const PREFETCH_KNOWLEDGE_LIMIT: u64 = 5;
/// How many candidates to inspect when looking for a duplicate to merge into.
const DEDUPE_QUERY_LIMIT: u64 = 3;
/// Hybrid-search score at or above which two memories count as the same one.
const DEDUPE_SIMILARITY_MIN: f64 = 0.95;
/// Cap on a single prefetched memory item, so a long memory cannot consume the
/// whole prefetch budget.
const ITEM_MAX_CHARS: usize = 600;
/// Budget for the rendered preference + knowledge bullets, leaving room for the
/// header and the usage rules inside the ~5000-char block.
const PREFETCH_BODY_MAX_CHARS: usize = 4000;

fn api_url(cfg: &MemoryConfig, path: &str) -> String {
    format!("{}/pans/api{}", cfg.base_url.trim_end_matches('/'), path)
}

async fn send_json(builder: reqwest::RequestBuilder) -> Result<Value> {
    let resp = builder
        .timeout(REQUEST_TIMEOUT)
        .send()
        .await
        .context("pans memory request failed")?;
    let code = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if code >= 400 {
        let preview: String = text.chars().take(300).collect();
        bail!("pans memory HTTP {code}: {preview}");
    }
    serde_json::from_str(&text).context("pans memory returned invalid JSON")
}

/// Attach the bearer token when one is configured.
fn with_auth(builder: reqwest::RequestBuilder, cfg: &MemoryConfig) -> reqwest::RequestBuilder {
    if cfg.api_token.is_empty() {
        builder
    } else {
        builder.bearer_auth(&cfg.api_token)
    }
}

/// Build a GET request, attaching the bearer token when one is configured.
fn get(http: &reqwest::Client, cfg: &MemoryConfig, url: String) -> reqwest::RequestBuilder {
    with_auth(http.get(url), cfg)
}

/// Build a JSON-body request for the given method, attaching the bearer token
/// when configured.
fn json_request(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    method: reqwest::Method,
    url: String,
    body: Value,
) -> reqwest::RequestBuilder {
    with_auth(http.request(method, url).json(&body), cfg)
}

/// Build a JSON-body PATCH request for updating one memory.
fn json_patch(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    url: String,
    body: Value,
) -> reqwest::RequestBuilder {
    json_request(http, cfg, reqwest::Method::PATCH, url, body)
}

/// Pinned user preferences (`memory_type=preference`, `scope=user`, `pinned=true`).
/// Only these reach the system prompt, so the injected prefix stays stable no
/// matter which preferences were written most recently.
async fn list_pinned_preferences(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
) -> Result<Vec<Value>> {
    let url = format!(
        "{}/pans/api/memories?memory_type=preference&scope=user&user_id={}&pinned=true&limit={PREFETCH_PREFERENCE_LIMIT}",
        cfg.base_url.trim_end_matches('/'),
        urlencode(&cfg.user_id)
    );
    let val = send_json(get(http, cfg, url)).await?;
    Ok(json_array(val))
}

/// Hybrid vector + keyword search over stored memories.
async fn query_memories(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    body: Value,
) -> Result<Vec<Value>> {
    let url = api_url(cfg, "/memories/query");
    let val = send_json(json_request(http, cfg, reqwest::Method::POST, url, body)).await?;
    Ok(json_array(val))
}

/// Accept both a bare array and the `{memories: [...]}` / `{data: [...]}`
/// shapes so the prefetch keeps working if the server response is wrapped.
fn json_array(val: Value) -> Vec<Value> {
    if let Some(arr) = val.as_array() {
        return arr.clone();
    }
    for key in ["memories", "data", "results", "items"] {
        if let Some(arr) = val.get(key).and_then(Value::as_array) {
            return arr.clone();
        }
    }
    Vec::new()
}

fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn arg_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// A non-empty string already present in a memory's metadata, if any.
fn meta_str(metadata: &Value, key: &str) -> Option<String> {
    arg_str(metadata, key).map(str::to_string)
}

fn item_content(item: &Value) -> String {
    item.get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_string()
}

fn item_memory_type(item: &Value) -> Option<String> {
    item.get("memory_type")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn bullet(text: &str) -> String {
    let flat = text.replace('\n', " ");
    let (short, _) = crate::ops::truncate_chars(&flat, ITEM_MAX_CHARS);
    format!("- {short}\n")
}

/// Bullet list for one section, capped so the trailing usage rules survive.
fn section_bullets(items: &[Value], empty: &str, budget: usize) -> String {
    let mut out = String::new();
    let mut used = 0usize;
    let mut listed = 0usize;

    for item in items {
        let content = item_content(item);
        if content.is_empty() {
            continue;
        }
        let line = bullet(&content);
        if used + line.chars().count() > budget {
            break;
        }
        used += line.chars().count();
        listed += 1;
        out.push_str(&line);
    }

    if listed == 0 {
        out.push_str(empty);
        out.push('\n');
    }
    out
}

/// Always-present usage rules for the memory tools.
fn usage_rules() -> &'static str {
    "### 记忆使用规则\n\
     - 需要更多记忆时先调用 memory_search，不要凭空编造。\n\
     - 个人偏好写入：memory_write(memory_type=\"preference\", metadata={\"scope\":\"user\"})；明确要求长期固定记住的偏好再加 metadata={\"pinned\":true}（只有置顶偏好会自动注入）。\n\
     - 全局知识写入：memory_write(memory_type=\"knowledge\", metadata={\"scope\":\"global\"})。\n\
     - 记忆过期或写错：先用 memory_search 找到 id，再用 memory_update 修正或 memory_delete 删除。\n\
     - 会话上下文恢复使用 memory_recall。\n\
     - 不要编造记忆内容；引用记忆时说明它来自长期记忆。"
}

fn header() -> String {
    "## 长期记忆（Pans 向量库）".to_string()
}

fn prefs_section() -> &'static str {
    "\n\n### 用户偏好（已置顶）\n"
}

fn knowledge_section() -> &'static str {
    "\n\n### 全局知识（与当前请求相关）\n"
}

/// Assemble the bounded memory block from fetched preference / knowledge items.
/// The 用户偏好 section only appears when pinned preferences exist.
fn render_block(preferences: &[Value], knowledge: &[Value], note: Option<&str>) -> String {
    let prefs_fixed = if preferences.is_empty() {
        0
    } else {
        prefs_section().chars().count()
    };
    let fixed = header().chars().count()
        + usage_rules().chars().count()
        + prefs_fixed
        + knowledge_section().chars().count()
        + 2
        + note.map(|n| format!("（{n}）").chars().count()).unwrap_or(0);
    let budget = PREFETCH_BODY_MAX_CHARS.saturating_sub(fixed);

    let mut out = header();
    if let Some(note) = note {
        out.push_str(&format!("\n\n（{note}）"));
    }

    if !preferences.is_empty() {
        out.push_str(prefs_section());
        out.push_str(&section_bullets(preferences, "", budget));
    }

    out.push_str(knowledge_section());
    let tagged: Vec<Value> = knowledge
        .iter()
        .map(|item| {
            let content = item_content(item);
            if content.is_empty() {
                return json!({"content": ""});
            }
            match item_memory_type(item) {
                Some(kind) => json!({"content": format!("[{kind}] {content}")}),
                None => json!({"content": content}),
            }
        })
        .collect();
    out.push_str(&section_bullets(
        &tagged,
        "- （暂无相关全局知识）",
        budget,
    ));

    out.push('\n');
    out.push_str(usage_rules());
    out
}

fn instructions_block() -> String {
    format!("{}\n\n{}", header(), usage_rules())
}

/// Build the memory block appended to the system prompt for one turn.
///
/// Best-effort: a memory-service failure degrades to instructions-only (with a
/// short note) so the turn never fails because of memory.
pub(crate) async fn prefetch(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    query: &str,
) -> String {
    if !cfg.prefetch {
        return instructions_block();
    }

    let preferences = list_pinned_preferences(http, cfg).await;
    let knowledge = query_memories(
        http,
        cfg,
        json!({"query": query, "scope": "global", "limit": PREFETCH_KNOWLEDGE_LIMIT}),
    )
    .await;

    match (preferences, knowledge) {
        (Ok(prefs), Ok(knowledge)) => render_block(&prefs, &knowledge, None),
        (Ok(prefs), Err(err)) => render_block(
            &prefs,
            &[],
            Some(&format!("记忆服务暂不可用: {err:#}")),
        ),
        (Err(err), Ok(knowledge)) => render_block(
            &[],
            &knowledge,
            Some(&format!("记忆服务暂不可用: {err:#}")),
        ),
        (Err(perr), Err(kerr)) => format!(
            "{}\n\n（记忆服务暂不可用: {:#} / {:#}）\n\n{}",
            header(),
            perr,
            kerr,
            usage_rules()
        ),
    }
}

/// OpenAI function definitions for the five memory tools.
pub fn tool_defs() -> Value {
    Value::Array(vec![
        json!({
            "type": "function",
            "function": {
                "name": "memory_search",
                "description": "在 Pans 长期记忆向量库中检索（向量 + 关键词混合搜索）。返回 JSON 数组，每项含 id、content、memory_type、metadata、created_at。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "检索文本"},
                        "memory_type": {"type": "string", "description": "按类型过滤：knowledge / fact / preference 等；不填则不过滤"},
                        "scope": {"type": "string", "description": "按范围过滤：global 或 user；不填则检索全部记忆"},
                        "limit": {"type": "integer", "description": "返回条数，默认 5，范围 1..20"},
                    },
                    "required": ["query"],
                },
            },
        }),
        json!({
            "type": "function",
            "function": {
                "name": "memory_write",
                "description": "保存长期记忆。个人偏好用 memory_type=\"preference\" 且 metadata.scope=\"user\"；
                 全局知识用 memory_type=\"knowledge\" 或 \"fact\" 且 metadata.scope=\"global\"。写入前会自动查重，
                 命中几乎相同的记忆时合并到已有 id。返回 JSON 含 id、embedded、deduped、merged、memory_type、metadata。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "记忆正文"},
                        "memory_type": {"type": "string", "description": "记忆类型，默认 fact（可选 knowledge / fact / preference）"},
                        "metadata": {"type": "object", "description": "元数据，如 {\"scope\":\"user\"}、{\"scope\":\"global\"}；其余字段原样保留"},
                    },
                    "required": ["content"],
                },
            },
        }),
        json!({
            "type": "function",
            "function": {
                "name": "memory_update",
                "description": "修改已有长期记忆：更新正文、类型或元数据（例如置顶或取消置顶）。先用 memory_search 找到 id，只传需要修改的字段。返回更新后的 JSON。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "memory_id": {"type": "string", "description": "记忆 id，来自 memory_search 结果的 id 字段"},
                        "content": {"type": "string", "description": "新的记忆正文"},
                        "memory_type": {"type": "string", "description": "新的记忆类型：knowledge / fact / preference"},
                        "metadata": {"type": "object", "description": "新的元数据（整体替换旧元数据，需要保留的字段请一并传入）"},
                        "pinned": {"type": "boolean", "description": "是否置顶：置顶后的偏好会自动注入系统提示"},
                    },
                    "required": ["memory_id"],
                },
            },
        }),
        json!({
            "type": "function",
            "function": {
                "name": "memory_delete",
                "description": "删除错误或过期的长期记忆。先用 memory_search 找到 id。返回删除结果 JSON。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "memory_id": {"type": "string", "description": "记忆 id，来自 memory_search 结果的 id 字段"},
                    },
                    "required": ["memory_id"],
                },
            },
        }),
        json!({
            "type": "function",
            "function": {
                "name": "memory_recall",
                "description": "恢复会话上下文摘要与相关记忆，返回 JSON 含 digest 与 memories。用于接续之前的会话。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "session_id": {"type": "string", "description": "会话 ID，默认使用当前配置的会话"},
                        "query": {"type": "string", "description": "可选的检索文本，用于挑选相关记忆"},
                    },
                    "required": [],
                },
            },
        }),
    ])
}

/// The five memory tool names.
pub fn tool_name_list() -> [&'static str; 5] {
    [
        "memory_search",
        "memory_write",
        "memory_update",
        "memory_delete",
        "memory_recall",
    ]
}

pub fn is_memory_tool(name: &str) -> bool {
    tool_name_list().contains(&name)
}

/// `memory_search`: hybrid search over `pans_memories`.
async fn tool_search(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    args: &Value,
) -> Result<Value> {
    let query = arg_str(args, "query").context("memory_search requires \"query\"")?;
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .unwrap_or(5)
        .clamp(1, 20);
    let scope = arg_str(args, "scope");

    let mut body = json!({"query": query, "limit": limit});
    if let Some(kind) = arg_str(args, "memory_type") {
        body["memory_type"] = json!(kind);
    }
    if let Some(scope) = scope {
        body["scope"] = json!(scope);
        if body.get("user_id").is_none() && scope == "user" {
            body["user_id"] = json!(cfg.user_id);
        }
    }

    Ok(json!(query_memories(http, cfg, body).await?))
}

/// Fill in the scope / user_id / source defaults for an incoming write.
fn resolved_metadata(cfg: &MemoryConfig, memory_type: &str, args: &Value) -> Value {
    let mut metadata = args
        .get("metadata")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));

    let scope = meta_str(&metadata, "scope").unwrap_or_else(|| {
        if memory_type == "preference" {
            "user".to_string()
        } else {
            "global".to_string()
        }
    });
    metadata["scope"] = json!(scope);
    if scope == "user" {
        let user_id = meta_str(&metadata, "user_id").unwrap_or_else(|| cfg.user_id.clone());
        metadata["user_id"] = json!(user_id);
    }
    if meta_str(&metadata, "source").is_none() {
        metadata["source"] = json!(cfg.source);
    }

    metadata
}

/// Trim, collapse whitespace runs and lowercase, so `Foo  bar` and `foo bar`
/// count as the same content.
fn normalize_for_dedupe(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pending_space = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        if pending_space {
            out.push(' ');
            pending_space = false;
        }
        out.extend(ch.to_lowercase());
    }
    out
}

/// True when a memory item is pinned, whether the flag sits at top level or in
/// its metadata.
fn is_pinned(item: &Value) -> bool {
    [item.get("pinned"), item.get("metadata").and_then(|m| m.get("pinned"))]
        .iter()
        .any(|v| v.and_then(Value::as_bool) == Some(true))
}

/// Best-effort lookup of a stored memory that already carries `content`. The
/// search is deliberately unscoped: one duplicate anywhere is enough to merge
/// instead of creating a second copy.
async fn find_duplicate(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    content: &str,
    memory_type: &str,
) -> Option<Value> {
    let body = json!({
        "query": content,
        "memory_type": memory_type,
        "limit": DEDUPE_QUERY_LIMIT,
    });

    // A failing pre-query must never block the write; the caller just inserts.
    let items = query_memories(http, cfg, body).await.ok()?;
    let normalized = normalize_for_dedupe(content);
    if normalized.is_empty() {
        return None;
    }

    items.into_iter().find(|item| {
        normalize_for_dedupe(&item_content(item)) == normalized
            || item
                .get("similarity")
                .and_then(Value::as_f64)
                .is_some_and(|sim| sim >= DEDUPE_SIMILARITY_MIN)
    })
}

/// Merge an incoming write into the duplicate that was found: keep the longer
/// content, let the incoming metadata win, but never drop a stored pin.
fn merge_duplicate(existing: &Value, content: &str, metadata: &Value) -> (String, Value) {
    let stored = item_content(existing);
    let merged_content = if content.chars().count() > stored.chars().count() {
        content.to_string()
    } else {
        stored
    };

    let mut merged = existing
        .get("metadata")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    for (key, value) in metadata.as_object().into_iter().flatten() {
        let pinned_stored = merged.get("pinned").and_then(Value::as_bool) == Some(true);
        if key == "pinned" && pinned_stored {
            continue;
        }
        merged[key.clone()] = value.clone();
    }
    if is_pinned(existing) {
        merged["pinned"] = json!(true);
    }

    (merged_content, merged)
}

/// One memory addressed by id, escaped into a single path segment.
fn memory_path(memory_id: &str) -> String {
    format!("/memories/{}", urlencode(memory_id))
}

async fn update_memory(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    memory_id: &str,
    body: Value,
) -> Result<Value> {
    let url = api_url(cfg, &memory_path(memory_id));
    send_json(json_patch(http, cfg, url, body)).await
}

/// `memory_write`: store a memory, merging into an existing one when the same
/// content is already stored.
async fn tool_write(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    args: &Value,
) -> Result<Value> {
    let content =
        arg_str(args, "content").context("memory_write requires \"content\"")?;
    let memory_type = arg_str(args, "memory_type").unwrap_or("fact").to_string();
    let metadata = resolved_metadata(cfg, &memory_type, args);

    // A duplicate without an id cannot be patched, so fall through and insert.
    let duplicate = find_duplicate(http, cfg, content, &memory_type)
        .await
        .filter(|item| {
            item.get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| !id.is_empty())
        });
    if let Some(existing) = duplicate {
        let id = existing["id"].as_str().unwrap_or_default().to_string();
        let (merged_content, merged_metadata) = merge_duplicate(&existing, content, &metadata);
        let resp = update_memory(
            http,
            cfg,
            &id,
            json!({
                "content": merged_content,
                "memory_type": memory_type,
                "metadata": merged_metadata,
            }),
        )
        .await?;
        return Ok(json!({
            "id": id,
            "embedded": true,
            "deduped": true,
            "merged": true,
            "memory_type": memory_type,
            "metadata": resp.get("metadata").cloned().unwrap_or(merged_metadata),
        }));
    }

    let url = api_url(cfg, "/memories");
    let resp = send_json(json_request(
        http,
        cfg,
        reqwest::Method::POST,
        url,
        json!({
            "content": content,
            "memory_type": memory_type,
            "metadata": metadata.clone(),
        }),
    ))
    .await?;

    Ok(json!({
        "id": resp.get("id").cloned().unwrap_or(Value::Null),
        "embedded": resp.get("embedded").cloned().unwrap_or(Value::Null),
        "deduped": false,
        "memory_type": memory_type,
        "metadata": metadata,
    }))
}

/// Collect the updatable fields, keeping only the ones the caller provided, so a
/// partial update never blanks out a stored field.
fn patch_body(args: &Value) -> Value {
    let mut body = json!({});
    if let Some(content) = arg_str(args, "content") {
        body["content"] = json!(content);
    }
    if let Some(kind) = arg_str(args, "memory_type") {
        body["memory_type"] = json!(kind);
    }
    if let Some(metadata) = args.get("metadata").filter(|v| v.is_object()) {
        body["metadata"] = metadata.clone();
    }
    if let Some(pinned) = args.get("pinned").and_then(Value::as_bool) {
        body["pinned"] = json!(pinned);
    }
    body
}

/// `memory_update`: patch an existing memory with only the given fields.
async fn tool_update(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    args: &Value,
) -> Result<Value> {
    let memory_id =
        arg_str(args, "memory_id").context("memory_update requires \"memory_id\"")?;
    let body = patch_body(args);
    if body.as_object().map(|o| o.is_empty()).unwrap_or(true) {
        bail!("memory_update requires at least one field to change");
    }
    update_memory(http, cfg, memory_id, body).await
}

/// `memory_delete`: remove a memory by id.
async fn tool_delete(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    args: &Value,
) -> Result<Value> {
    let memory_id =
        arg_str(args, "memory_id").context("memory_delete requires \"memory_id\"")?;
    let url = api_url(cfg, &memory_path(memory_id));
    send_json(with_auth(http.delete(url), cfg)).await
}

/// `memory_recall`: session digest + related memories.
async fn tool_recall(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    args: &Value,
) -> Result<Value> {
    let session_id = arg_str(args, "session_id").unwrap_or(&cfg.session_id).to_string();
    let query = arg_str(args, "query").unwrap_or("").to_string();

    let url = api_url(cfg, "/memories/recall");
    let mut params = vec![("session_id", session_id)];
    if !query.is_empty() {
        params.push(("q", query));
    }
    send_json(get(http, cfg, url).query(&params)).await
}

/// Dispatch one memory tool call.
pub(crate) async fn execute_tool(
    http: &reqwest::Client,
    cfg: &MemoryConfig,
    name: &str,
    args: &Value,
) -> Result<Value> {
    match name {
        "memory_search" => tool_search(http, cfg, args).await,
        "memory_write" => tool_write(http, cfg, args).await,
        "memory_update" => tool_update(http, cfg, args).await,
        "memory_delete" => tool_delete(http, cfg, args).await,
        "memory_recall" => tool_recall(http, cfg, args).await,
        other => bail!("unknown memory tool: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_for(server: &wiremock::MockServer) -> MemoryConfig {
        MemoryConfig {
            base_url: server.uri(),
            ..MemoryConfig::default()
        }
    }

    /// Mock a JSON response for `method` + exact `path`.
    async fn mock_json(server: &wiremock::MockServer, method: &str, path: &str, body: Value) {
        wiremock::Mock::given(wiremock::matchers::method(method))
            .and(wiremock::matchers::path(path))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(body))
            .mount(server)
            .await;
    }

    /// Mock a JSON response for any path under `prefix` (the exact-path matcher
    /// is a literal match, so `/memories/dup1` needs its own prefix mock).
    async fn mock_json_prefix(
        server: &wiremock::MockServer,
        method: &str,
        prefix: &str,
        body: Value,
    ) {
        wiremock::Mock::given(wiremock::matchers::method(method))
            .and(wiremock::matchers::path_regex(&format!("{prefix}.*")))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(body))
            .mount(server)
            .await;
    }

    #[test]
    fn tool_defs_expose_five_tools() {
        let defs = tool_defs();
        let arr = defs.as_array().expect("array");
        assert_eq!(arr.len(), 5);
        let names: Vec<&str> = arr
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "memory_search",
                "memory_write",
                "memory_update",
                "memory_delete",
                "memory_recall"
            ]
        );
        for t in arr {
            assert_eq!(t["type"], "function");
            assert!(t["function"]["description"].as_str().is_some());
            assert_eq!(t["function"]["parameters"]["type"], "object");
        }
        for name in tool_name_list() {
            assert!(is_memory_tool(name));
        }
        assert!(!is_memory_tool("memory_remem"));
        assert!(!is_memory_tool("shell"));
    }

    #[test]
    fn normalize_for_dedupe_folds_case_and_whitespace() {
        assert_eq!(normalize_for_dedupe("  Foo   Bar "), "foo bar");
        assert_eq!(normalize_for_dedupe("A\tB\nC"), "a b c");
        assert_eq!(normalize_for_dedupe("用户不喜欢  表格  输出"), "用户不喜欢 表格 输出");
        assert_eq!(normalize_for_dedupe("   "), "");
    }

    #[test]
    fn is_pinned_reads_top_level_and_metadata_flags() {
        assert!(is_pinned(&json!({"pinned": true})));
        assert!(is_pinned(&json!({"metadata": {"pinned": true}})));
        assert!(!is_pinned(&json!({"pinned": false})));
        assert!(!is_pinned(&json!({"metadata": {"pinned": "yes"}})));
        assert!(!is_pinned(&json!({"content": "x"})));
    }

    #[test]
    fn default_config_is_local_pans() {
        let cfg = MemoryConfig::default();
        assert_eq!(cfg.base_url, "http://127.0.0.1:8790");
        assert_eq!(cfg.user_id, "default");
        assert_eq!(cfg.session_id, "default");
        assert_eq!(cfg.source, "white");
        assert!(cfg.prefetch);
        assert!(cfg.api_token.is_empty());
    }

    #[test]
    fn urlencode_escapes_reserved_characters() {
        assert_eq!(urlencode("plain"), "plain");
        assert_eq!(urlencode("a b&c=1"), "a%20b%26c%3D1");
        assert_eq!(urlencode("中文"), "%E4%B8%AD%E6%96%87");
    }

    #[test]
    fn json_array_accepts_wrapped_shapes() {
        assert_eq!(json_array(json!([{"content": "a"}])).len(), 1);
        assert_eq!(json_array(json!({"memories": [{"content": "a"}]})).len(), 1);
        assert_eq!(json_array(json!({"data": []})).len(), 0);
        assert_eq!(json_array(json!({"error": "x"})).len(), 0);
    }

    #[test]
    fn render_block_is_bounded_and_includes_rules() {
        let prefs: Vec<Value> = (0..200)
            .map(|i| json!({"content": format!("偏好 {i} {}", "x".repeat(200))}))
            .collect();
        // A flood of long preferences must not push the usage rules out.
        let block = render_block(&prefs, &[], None);
        assert!(block.chars().count() <= PREFETCH_BODY_MAX_CHARS + 1200);
        assert!(block.contains("## 长期记忆（Pans 向量库）"));
        assert!(block.contains("### 用户偏好（已置顶）"));
        assert!(block.contains("偏好 0"));
        assert!(block.contains("memory_search"));
        assert!(block.contains("memory_recall"));

        let block = render_block(&[], &[], None);
        assert!(!block.contains("### 用户偏好"));
        assert!(block.contains("### 全局知识（与当前请求相关）"));
        assert!(block.contains("（暂无相关全局知识）"));
    }

    #[test]
    fn render_block_drops_empty_items_and_tags_memory_type() {
        let block = render_block(
            &[json!({"content": "  "}), json!({"content": "偏好 A"})],
            &[json!({"content": "", "memory_type": "fact"}), json!({"content": "知识 B"})],
            Some("记忆服务部分可用"),
        );
        assert!(block.contains("记忆服务部分可用"));
        assert!(block.contains("偏好 A"));
        assert!(block.contains("- 知识 B"));
        assert!(!block.contains("[fact]"));
        assert!(!block.contains("（暂无相关全局知识）"));
    }

    #[tokio::test]
    async fn prefetch_tolerates_wrapped_server_responses() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/pans/api/memories"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(
                json!({"memories": [{"content": "包装后的偏好"}]}),
            ))
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/pans/api/memories/query"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(
                json!({"data": [{"content": "包装后的知识"}]}),
            ))
            .mount(&server)
            .await;

        let block = prefetch(&reqwest::Client::new(), &cfg_for(&server), "q").await;
        assert!(block.contains("包装后的偏好"));
        assert!(block.contains("包装后的知识"));
        assert!(!block.contains("记忆服务暂不可用"));
    }

    #[tokio::test]
    async fn prefetch_includes_preferences_and_global_knowledge() {
        let server = wiremock::MockServer::start().await;

        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/pans/api/memories"))
            .and(wiremock::matchers::query_param("memory_type", "preference"))
            .and(wiremock::matchers::query_param("scope", "user"))
            .and(wiremock::matchers::query_param("user_id", "u42"))
            .and(wiremock::matchers::query_param("pinned", "true"))
            .and(wiremock::matchers::query_param("limit", "8"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([
                {"id": "p1", "content": "用户喜欢简洁的中文回答", "memory_type": "preference"}
            ])))
            .mount(&server)
            .await;

        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/pans/api/memories/query"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([
                {"id": "k1", "content": "Rust 项目使用 cargo test 运行测试", "memory_type": "knowledge"}
            ])))
            .mount(&server)
            .await;

        let cfg = MemoryConfig {
            user_id: "u42".to_string(),
            ..cfg_for(&server)
        };
        let block = prefetch(&reqwest::Client::new(), &cfg, "测试怎么跑").await;

        assert!(block.contains("## 长期记忆（Pans 向量库）"));
        assert!(block.contains("### 用户偏好（已置顶）"));
        assert!(block.contains("用户喜欢简洁的中文回答"));
        assert!(block.contains("Rust 项目使用 cargo test 运行测试"));
        assert!(block.contains("[knowledge]"));
        assert!(block.contains("memory_search"));
        assert!(block.contains("不要编造记忆内容"));

        let requests = server.received_requests().await.unwrap();
        let query_body: Value = requests
            .iter()
            .find(|r| r.url.path() == "/pans/api/memories/query")
            .and_then(|r| r.body_json().ok())
            .expect("query request");
        assert_eq!(query_body["query"], json!("测试怎么跑"));
        assert_eq!(query_body["scope"], json!("global"));
        assert_eq!(query_body["limit"], json!(5));
    }

    #[tokio::test]
    async fn prefetch_sends_bearer_token_when_configured() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/pans/api/memories"))
            .and(wiremock::matchers::header("authorization", "Bearer secret-token"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/pans/api/memories/query"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&server)
            .await;

        let cfg = MemoryConfig {
            api_token: "secret-token".to_string(),
            ..cfg_for(&server)
        };
        let block = prefetch(&reqwest::Client::new(), &cfg, "hi").await;
        assert!(block.contains("### 记忆使用规则"));
        assert!(!block.contains("### 用户偏好"));
    }

    #[tokio::test]
    async fn prefetch_degrades_to_instructions_when_service_is_down() {
        let server = wiremock::MockServer::start().await;
        for method in ["GET", "POST"] {
            wiremock::Mock::given(wiremock::matchers::method(method))
                .respond_with(wiremock::ResponseTemplate::new(500).set_body_string("boom"))
                .mount(&server)
                .await;
        }

        let block = prefetch(&reqwest::Client::new(), &cfg_for(&server), "hi").await;
        assert!(block.contains("## 长期记忆（Pans 向量库）"));
        assert!(block.contains("记忆服务暂不可用"));
        assert!(block.contains("memory_search"));
    }

    #[tokio::test]
    async fn prefetch_skips_calls_when_disabled() {
        let server = wiremock::MockServer::start().await;
        let cfg = MemoryConfig {
            prefetch: false,
            ..cfg_for(&server)
        };
        let block = prefetch(&reqwest::Client::new(), &cfg, "hi").await;
        assert!(block.contains("## 长期记忆（Pans 向量库）"));
        assert!(block.contains("memory_search"));
        assert!(!block.contains("### 用户偏好"));
        assert_eq!(server.received_requests().await.unwrap().len(), 0);
    }

    #[tokio::test]
    async fn memory_write_merges_preference_metadata_for_user_scope() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/pans/api/memories"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(
                json!({"id": "m1", "embedded": true}),
            ))
            .mount(&server)
            .await;

        let cfg = MemoryConfig {
            user_id: "u7".to_string(),
            source: "pans-os".to_string(),
            ..cfg_for(&server)
        };
        let out = execute_tool(
            &reqwest::Client::new(),
            &cfg,
            "memory_write",
            &json!({"content": "用户不喜欢表格输出", "memory_type": "preference"}),
        )
        .await
        .unwrap();

        assert_eq!(out["id"], json!("m1"));
        assert_eq!(out["embedded"], json!(true));
        assert_eq!(out["memory_type"], json!("preference"));
        assert_eq!(out["metadata"]["scope"], json!("user"));
        assert_eq!(out["metadata"]["user_id"], json!("u7"));
        assert_eq!(out["metadata"]["source"], json!("pans-os"));

        let request = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.url.path() == "/pans/api/memories")
            .expect("write request");
        let body: Value = request.body_json().unwrap();
        assert_eq!(body["content"], json!("用户不喜欢表格输出"));
        assert_eq!(body["memory_type"], json!("preference"));
        assert_eq!(body["metadata"]["scope"], json!("user"));
        assert_eq!(body["metadata"]["user_id"], json!("u7"));
        assert_eq!(body["metadata"]["source"], json!("pans-os"));
    }

    #[tokio::test]
    async fn memory_write_defaults_knowledge_to_global_scope() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/pans/api/memories"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(
                json!({"id": "m2", "embedded": true}),
            ))
            .mount(&server)
            .await;

        execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_write",
            &json!({
                "content": "  端口 8790 是 Pans 记忆服务  ",
                "memory_type": "knowledge",
                "metadata": {"pinned": true, "extra": "keep-me"},
            }),
        )
        .await
        .unwrap();

        let request = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.url.path() == "/pans/api/memories")
            .expect("write request");
        let body: Value = request.body_json().unwrap();
        assert_eq!(body["content"], json!("端口 8790 是 Pans 记忆服务"));
        assert_eq!(body["metadata"]["scope"], json!("global"));
        assert_eq!(body["metadata"]["source"], json!("white"));
        assert_eq!(body["metadata"]["pinned"], json!(true));
        assert_eq!(body["metadata"]["extra"], json!("keep-me"));
        assert!(body["metadata"].get("user_id").is_none());
    }

    #[tokio::test]
    async fn memory_write_keeps_explicit_metadata() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/pans/api/memories"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(
                json!({"id": "m3", "embedded": false}),
            ))
            .mount(&server)
            .await;

        let out = execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_write",
            &json!({
                "content": "跨用户共享的事实",
                "metadata": {"scope": "global", "source": "manual"},
            }),
        )
        .await
        .unwrap();

        assert_eq!(out["memory_type"], json!("fact"));
        assert_eq!(out["metadata"]["source"], json!("manual"));
        assert_eq!(out["embedded"], json!(false));
    }

    #[tokio::test]
    async fn memory_write_requires_content() {
        let err = execute_tool(
            &reqwest::Client::new(),
            &MemoryConfig::default(),
            "memory_write",
            &json!({"content": "   "}),
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("requires \"content\""));
    }

    #[tokio::test]
    async fn memory_search_scopes_user_queries_to_configured_user() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/pans/api/memories/query"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([
                {"id": "s1", "content": "命中一条偏好", "memory_type": "preference"}
            ])))
            .mount(&server)
            .await;

        let cfg = MemoryConfig {
            user_id: "u9".to_string(),
            ..cfg_for(&server)
        };
        let out = execute_tool(
            &reqwest::Client::new(),
            &cfg,
            "memory_search",
            &json!({"query": "偏好", "memory_type": "preference", "scope": "user", "limit": 99}),
        )
        .await
        .unwrap();

        assert_eq!(out.as_array().unwrap().len(), 1);
        assert_eq!(out[0]["content"], json!("命中一条偏好"));

        let request = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.url.path() == "/pans/api/memories/query")
            .expect("query request");
        let body: Value = request.body_json().unwrap();
        assert_eq!(body["query"], json!("偏好"));
        assert_eq!(body["memory_type"], json!("preference"));
        assert_eq!(body["scope"], json!("user"));
        assert_eq!(body["user_id"], json!("u9"));
        assert_eq!(body["limit"], json!(20), "limit clamps to 20");
    }

    #[tokio::test]
    async fn memory_search_without_scope_leaves_query_unfiltered() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/pans/api/memories/query"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(&server)
            .await;

        execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_search",
            &json!({"query": "anything"}),
        )
        .await
        .unwrap();

        let request = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.url.path() == "/pans/api/memories/query")
            .expect("query request");
        let body: Value = request.body_json().unwrap();
        assert_eq!(body, json!({"query": "anything", "limit": 5}));
    }

    #[tokio::test]
    async fn memory_search_requires_query() {
        let err = execute_tool(
            &reqwest::Client::new(),
            &MemoryConfig::default(),
            "memory_search",
            &json!({}),
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("requires \"query\""));
    }

    #[tokio::test]
    async fn memory_recall_uses_configured_session_and_query() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/pans/api/memories/recall"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(
                json!({"digest": "会话摘要", "memories": [{"content": "旧决定"}]}),
            ))
            .mount(&server)
            .await;

        let cfg = MemoryConfig {
            session_id: "sess-1".to_string(),
            ..cfg_for(&server)
        };
        let out = execute_tool(
            &reqwest::Client::new(),
            &cfg,
            "memory_recall",
            &json!({"query": "上次的决定"}),
        )
        .await
        .unwrap();

        assert_eq!(out["digest"], json!("会话摘要"));
        assert_eq!(out["memories"][0]["content"], json!("旧决定"));

        let request = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.url.path() == "/pans/api/memories/recall")
            .expect("recall request");
        let query = request.url.query().expect("query string").to_string();
        assert!(query.contains("session_id=sess-1"), "{query}");
        assert!(query.contains(&format!("q={}", urlencode("上次的决定"))), "{query}");
    }

    #[tokio::test]
    async fn memory_recall_accepts_explicit_session_id() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/pans/api/memories/recall"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(
                json!({"digest": "", "memories": []}),
            ))
            .mount(&server)
            .await;

        execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_recall",
            &json!({"session_id": "other-session"}),
        )
        .await
        .unwrap();

        let request = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.url.path() == "/pans/api/memories/recall")
            .expect("recall request");
        let query = request.url.query().expect("query string").to_string();
        assert!(query.contains("session_id=other-session"), "{query}");
        assert!(!query.contains("q="), "{query}");
    }

    #[tokio::test]
    async fn memory_write_merges_into_exact_duplicate_without_creating_new() {
        let server = wiremock::MockServer::start().await;
        // No POST /memories mock on purpose: the dedupe path must not insert.
        mock_json(
            &server,
            "POST",
            "/pans/api/memories/query",
            json!([{
                "id": "dup1",
                "content": "用户不喜欢  表格  输出",
                "memory_type": "preference",
                "similarity": 0.91,
                "metadata": {"scope": "user", "user_id": "default", "source": "white"},
            }]),
        )
        .await;
        mock_json_prefix(
            &server,
            "PATCH",
            "/pans/api/memories/",
            json!({"id": "dup1"}),
        )
        .await;

        let out = execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_write",
            &json!({"content": "用户不喜欢 表格 输出", "memory_type": "preference"}),
        )
        .await;
        let out = out.unwrap();

        assert_eq!(out["id"], json!("dup1"));
        assert_eq!(out["deduped"], json!(true));
        assert_eq!(out["merged"], json!(true));

        let requests = server.received_requests().await.unwrap();
        assert!(
            !requests
                .iter()
                .any(|r| r.method == "POST" && r.url.path() == "/pans/api/memories"),
            "the duplicate path must not insert"
        );
        let body: Value = requests
            .iter()
            .find(|r| r.method == "PATCH")
            .expect("patch request")
            .body_json()
            .unwrap();
        assert_eq!(body["memory_type"], json!("preference"));
        assert_eq!(body["metadata"]["scope"], json!("user"));
    }

    #[tokio::test]
    async fn memory_write_merges_near_duplicate_keeping_longer_content() {
        let server = wiremock::MockServer::start().await;
        mock_json(
            &server,
            "POST",
            "/pans/api/memories/query",
            json!([{"id": "dup2", "content": "短内容", "similarity": 0.97}]),
        )
        .await;
        mock_json_prefix(
            &server,
            "PATCH",
            "/pans/api/memories/",
            json!({"id": "dup2"}),
        )
        .await;

        execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_write",
            &json!({"content": "这段内容比已有的一条长得多，应当保留", "memory_type": "knowledge"}),
        )
        .await
        .unwrap();

        let requests = server.received_requests().await.unwrap();
        assert!(!requests
            .iter()
            .any(|r| r.method == "POST" && r.url.path() == "/pans/api/memories"));
        let body: Value = requests
            .iter()
            .find(|r| r.method == "PATCH")
            .expect("patch request")
            .body_json()
            .unwrap();
        assert_eq!(
            body["content"],
            json!("这段内容比已有的一条长得多，应当保留")
        );
    }

    #[tokio::test]
    async fn memory_write_merge_keeps_longer_stored_content_and_stored_pin() {
        let server = wiremock::MockServer::start().await;
        mock_json(
            &server,
            "POST",
            "/pans/api/memories/query",
            json!([{
                "id": "dup3",
                "content": "这条已存的记忆比新写入的内容长很多很多",
                "similarity": 0.97,
                "metadata": {"pinned": true},
            }]),
        )
        .await;
        mock_json_prefix(
            &server,
            "PATCH",
            "/pans/api/memories/",
            json!({"id": "dup3"}),
        )
        .await;

        let out = execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_write",
            &json!({"content": "短", "memory_type": "preference", "metadata": {"pinned": false, "extra": "new"}}),
        )
        .await
        .unwrap();

        assert_eq!(out["merged"], json!(true));
        let body: Value = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.method == "PATCH")
            .expect("patch request")
            .body_json()
            .unwrap();
        assert_eq!(
            body["content"],
            json!("这条已存的记忆比新写入的内容长很多很多")
        );
        assert_eq!(body["metadata"]["pinned"], json!(true), "a stored pin survives");
        assert_eq!(body["metadata"]["extra"], json!("new"));
    }

    #[tokio::test]
    async fn memory_write_inserts_when_no_duplicate_is_close_enough() {
        let server = wiremock::MockServer::start().await;
        mock_json(
            &server,
            "POST",
            "/pans/api/memories/query",
            json!([{"id": "far", "content": "完全无关的内容", "similarity": 0.42}]),
        )
        .await;
        mock_json(
            &server,
            "POST",
            "/pans/api/memories",
            json!({"id": "new1", "embedded": true}),
        )
        .await;

        let out = execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_write",
            &json!({"content": "全新的一条记忆", "memory_type": "knowledge"}),
        )
        .await
        .unwrap();

        assert_eq!(out["id"], json!("new1"));
        assert_eq!(out["deduped"], json!(false));
        assert!(out.get("merged").is_none());

        let requests = server.received_requests().await.unwrap();
        assert!(requests
            .iter()
            .any(|r| r.method == "POST" && r.url.path() == "/pans/api/memories"));
        assert!(!requests.iter().any(|r| r.url.path() == "/pans/api/memories/far"));
    }

    #[tokio::test]
    async fn memory_write_falls_back_to_insert_when_dedupe_query_fails() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/pans/api/memories/query"))
            .respond_with(wiremock::ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;
        mock_json(
            &server,
            "POST",
            "/pans/api/memories",
            json!({"id": "m9", "embedded": true}),
        )
        .await;

        let out = execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_write",
            &json!({"content": "仍然要写入的记忆"}),
        )
        .await
        .unwrap();

        assert_eq!(out["id"], json!("m9"));
        assert_eq!(out["deduped"], json!(false));
    }

    #[tokio::test]
    async fn memory_update_sends_only_provided_fields() {
        let server = wiremock::MockServer::start().await;
        mock_json(
            &server,
            "PATCH",
            "/pans/api/memories/m5",
            json!({"id": "m5", "content": "新内容"}),
        )
        .await;

        let out = execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_update",
            &json!({"memory_id": "m5", "content": "新内容"}),
        )
        .await
        .unwrap();

        assert_eq!(out["content"], json!("新内容"));
        let body: Value = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.method == "PATCH")
            .expect("patch request")
            .body_json()
            .unwrap();
        assert_eq!(body, json!({"content": "新内容"}));
    }

    #[tokio::test]
    async fn memory_update_sends_metadata_and_pinned() {
        let server = wiremock::MockServer::start().await;
        mock_json(&server, "PATCH", "/pans/api/memories/m6", json!({"id": "m6"})).await;

        execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_update",
            &json!({"memory_id": "m6", "metadata": {"scope": "user"}, "pinned": true}),
        )
        .await
        .unwrap();

        let body: Value = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.method == "PATCH")
            .expect("patch request")
            .body_json()
            .unwrap();
        assert_eq!(body, json!({"metadata": {"scope": "user"}, "pinned": true}));
    }

    #[tokio::test]
    async fn memory_update_requires_id_and_at_least_one_field() {
        let cfg = MemoryConfig::default();
        let err = execute_tool(
            &reqwest::Client::new(),
            &cfg,
            "memory_update",
            &json!({"content": "x"}),
        )
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("requires \"memory_id\""),
            "{err:#}"
        );

        let err = execute_tool(
            &reqwest::Client::new(),
            &cfg,
            "memory_update",
            &json!({"memory_id": "m1"}),
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("at least one field"), "{err:#}");
    }

    #[tokio::test]
    async fn memory_update_surfaces_http_error_body() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("PATCH"))
            .and(wiremock::matchers::path("/pans/api/memories/missing"))
            .respond_with(wiremock::ResponseTemplate::new(404).set_body_string("not found"))
            .mount(&server)
            .await;

        let err = execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_update",
            &json!({"memory_id": "missing", "content": "x"}),
        )
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("HTTP 404"), "{msg}");
        assert!(msg.contains("not found"), "{msg}");
    }

    #[tokio::test]
    async fn memory_delete_removes_memory_by_id() {
        let server = wiremock::MockServer::start().await;
        mock_json(
            &server,
            "DELETE",
            "/pans/api/memories/m7",
            json!({"deleted": true, "id": "m7"}),
        )
        .await;

        let out = execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_delete",
            &json!({"memory_id": "m7"}),
        )
        .await
        .unwrap();

        assert_eq!(out["deleted"], json!(true));
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].method, "DELETE");
    }

    #[tokio::test]
    async fn memory_delete_escapes_id_into_one_path_segment() {
        let server = wiremock::MockServer::start().await;
        mock_json(
            &server,
            "DELETE",
            "/pans/api/memories/a%2Fb%2Fc",
            json!({"deleted": true}),
        )
        .await;

        execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_delete",
            &json!({"memory_id": "a/b/c"}),
        )
        .await
        .unwrap();

        let request = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .next()
            .expect("delete request");
        assert!(request.url.path().ends_with("/a%2Fb%2Fc"));
    }

    #[tokio::test]
    async fn memory_delete_requires_id() {
        let err = execute_tool(
            &reqwest::Client::new(),
            &MemoryConfig::default(),
            "memory_delete",
            &json!({}),
        )
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("requires \"memory_id\""),
            "{err:#}"
        );
    }

    #[tokio::test]
    async fn unknown_memory_tool_is_rejected() {
        let err = execute_tool(
            &reqwest::Client::new(),
            &MemoryConfig::default(),
            "memory_frobnicate",
            &json!({}),
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("unknown memory tool"));
    }

    #[tokio::test]
    async fn tool_errors_surface_http_status() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path("/pans/api/memories/query"))
            .respond_with(wiremock::ResponseTemplate::new(500).set_body_string("nope"))
            .mount(&server)
            .await;

        let err = execute_tool(
            &reqwest::Client::new(),
            &cfg_for(&server),
            "memory_search",
            &json!({"query": "x"}),
        )
        .await
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("HTTP 500"), "{msg}");
    }
}