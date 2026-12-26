// Deterministic shell/JSON operations and direct shell execution for the White
// agent. Adapted from the Pans Agent OS root agent: every path is unrestricted
// (`~/` is expanded, absolute paths allowed), commands run via `/bin/sh -lc`
// with the full host OS user permissions — no approval, no sandbox.

use std::io::Write as _;
use std::os::unix::fs::{MetadataExt, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, UNIX_EPOCH};

use anyhow::{anyhow, bail};
use serde_json::{json, Value};
use sha2::{Digest as _, Sha256};

/// A direct `/bin/sh -lc` execution request.
#[derive(Debug)]
pub struct ExecRequest {
    pub command: String,
    pub cwd: PathBuf,
    /// Requested timeout in seconds; clamped to [1, 300] at execution time.
    pub timeout_secs: u64,
    pub env: Vec<(String, String)>,
}

/// A parsed prompt: either a direct shell command or a JSON op request.
#[derive(Debug)]
pub enum RootRequest {
    Exec(ExecRequest),
    Op(String, Value),
}

/// Parse a raw prompt into an exec request. Strips an optional `$ `, `! `, or
/// case-insensitive `shell:` prefix; the remainder runs with default timeout.
pub fn parse_raw_shell(prompt: &str, default_cwd: &Path) -> anyhow::Result<ExecRequest> {
    let body = prompt
        .strip_prefix("$ ")
        .or_else(|| prompt.strip_prefix("! "))
        .map(str::to_string)
        .unwrap_or_else(|| {
            if prompt.len() > 6 && prompt[..6].eq_ignore_ascii_case("shell:") {
                prompt[6..].to_string()
            } else {
                prompt.to_string()
            }
        });
    let body = body.trim();
    if body.is_empty() {
        bail!("raw shell prompt is empty");
    }
    Ok(ExecRequest {
        command: body.to_string(),
        cwd: default_cwd.to_path_buf(),
        timeout_secs: 300,
        env: Vec::new(),
    })
}

/// Parse a prompt: JSON objects become op requests (`command` without `op`
/// means exec); anything else is a raw shell command.
pub fn parse_request(prompt: &str, default_cwd: &Path) -> anyhow::Result<RootRequest> {
    let prompt = prompt.trim();
    if prompt.starts_with('{') {
        let value: Value = serde_json::from_str(prompt)?;
        anyhow::ensure!(value.is_object(), "request must be a JSON object");
        let op = match value.get("op").and_then(|v| v.as_str()) {
            Some(op) => op.trim().to_ascii_lowercase(),
            None if value.get("command").is_some() => "exec".to_string(),
            None => bail!("request JSON requires \"op\" (or \"command\" for exec)"),
        };
        if matches!(op.as_str(), "exec" | "shell") {
            return Ok(RootRequest::Exec(parse_exec_request(&value, default_cwd)?));
        }
        // Unknown ops are rejected at execution time ("unknown op: ...").
        Ok(RootRequest::Op(op, value))
    } else {
        Ok(RootRequest::Exec(parse_raw_shell(prompt, default_cwd)?))
    }
}

fn parse_exec_request(value: &Value, default_cwd: &Path) -> anyhow::Result<ExecRequest> {
    let command = value
        .get("command")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("exec requires \"command\""))?;
    let cwd = match value.get("cwd").and_then(|v| v.as_str()) {
        Some(c) if !c.trim().is_empty() => expand_tilde(c.trim()),
        _ => default_cwd.to_path_buf(),
    };
    let mut env = Vec::new();
    if let Some(obj) = value.get("env").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(v) = v.as_str() {
                env.push((k.clone(), v.to_string()));
            }
        }
    }
    Ok(ExecRequest {
        command: command.to_string(),
        cwd,
        timeout_secs: value
            .get("timeout_secs")
            .and_then(|v| v.as_i64())
            .unwrap_or(300)
            .clamp(1, 300) as u64,
        env,
    })
}

/// Expand a leading `~/` (or bare `~`) against HOME; other paths pass through.
pub fn expand_tilde(s: &str) -> PathBuf {
    if s == "~" {
        return std::env::var("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(s));
    }
    if let Some(rest) = s.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(s)
}

/// Parse a chmod mode: plain number, or octal string like "755".
pub fn parse_mode(value: &Value) -> anyhow::Result<u64> {
    match value {
        Value::Number(n) => n
            .as_u64()
            .ok_or_else(|| anyhow!("invalid mode: {n}")),
        Value::String(s) => u32::from_str_radix(s.trim(), 8)
            .map(|m| m as u64)
            .map_err(|_| anyhow!("invalid octal mode string: {s:?}")),
        other => bail!("invalid mode: {other}"),
    }
}

/// Truncate to at most `max` chars; returns (result, was_truncated).
pub fn truncate_chars(s: &str, max: usize) -> (String, bool) {
    if s.chars().count() <= max {
        (s.to_string(), false)
    } else {
        (s.chars().take(max).collect(), true)
    }
}

fn req_str<'a>(value: &'a Value, key: &str) -> anyhow::Result<&'a str> {
    value
        .get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("{key} op requires \"{key}\""))
}

fn req_path(value: &Value, key: &str) -> anyhow::Result<PathBuf> {
    Ok(expand_tilde(req_str(value, key)?))
}

// ---------------------------------------------------------------------------
// Op execution
// ---------------------------------------------------------------------------

/// Execute a deterministic op. `exec`/`shell` delegate to direct execution;
/// other ops do plain filesystem/env/HTTP work. All paths unrestricted.
pub async fn execute_op(op: &str, value: &Value) -> anyhow::Result<Value> {
    match op {
        "read" => op_read(value),
        "write" => op_write(value),
        "append" => op_append(value),
        "delete" => op_delete(value),
        "list" => op_list(value),
        "stat" => op_stat(value),
        "mkdir" => op_mkdir(value),
        "copy" => op_copy(value),
        "move" => op_move(value),
        "chmod" => op_chmod(value),
        "env" => Ok(op_env()),
        "http" => op_http(value).await,
        "exec" | "shell" => {
            let req = parse_exec_request(value, &PathBuf::from("."))?;
            let result = run_shell_direct(
                &req.command,
                &req.cwd,
                req.timeout_secs,
                &req.env,
            )
            .await?;
            Ok(result)
        }
        other => bail!("unknown op: {other}"),
    }
}

fn op_read(value: &Value) -> anyhow::Result<Value> {
    let path = req_path(value, "path")?;
    let max_bytes = value
        .get("max_bytes")
        .and_then(|v| v.as_u64())
        .unwrap_or(10_000_000) as usize;
    let bytes =
        std::fs::read(&path).map_err(|e| anyhow!("read {}: {e}", path.display()))?;
    let truncated = bytes.len() > max_bytes;
    let slice = if truncated { &bytes[..max_bytes] } else { &bytes[..] };
    Ok(json!({
        "path": path.to_string_lossy(),
        "bytes": bytes.len(),
        "content": String::from_utf8_lossy(slice),
        "truncated": truncated,
    }))
}

fn op_write(value: &Value) -> anyhow::Result<Value> {
    let path = req_path(value, "path")?;
    let content = value
        .get("content")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("write op requires \"content\" (string)"))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| anyhow!("create dir {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(&path, content)
        .map_err(|e| anyhow!("write {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    Ok(json!({
        "path": path.to_string_lossy(),
        "bytes": content.len(),
        "sha256": hex::encode(hasher.finalize()),
    }))
}

fn op_append(value: &Value) -> anyhow::Result<Value> {
    let path = req_path(value, "path")?;
    let content = value
        .get("content")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("append op requires \"content\" (string)"))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| anyhow!("create dir {}: {e}", parent.display()))?;
        }
    }
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&path)
        .map_err(|e| anyhow!("open {}: {e}", path.display()))?;
    file.write_all(content.as_bytes())
        .map_err(|e| anyhow!("append {}: {e}", path.display()))?;
    Ok(json!({
        "path": path.to_string_lossy(),
        "bytes_appended": content.len(),
    }))
}

fn op_delete(value: &Value) -> anyhow::Result<Value> {
    let path = req_path(value, "path")?;
    let meta = std::fs::symlink_metadata(&path)
        .map_err(|_| anyhow!("not found: {}", path.display()))?;
    if meta.is_dir() {
        std::fs::remove_dir_all(&path)
            .map_err(|e| anyhow!("remove dir {}: {e}", path.display()))?;
    } else {
        std::fs::remove_file(&path)
            .map_err(|e| anyhow!("remove {}: {e}", path.display()))?;
    }
    Ok(json!({"path": path.to_string_lossy(), "deleted": true}))
}

fn entry_kind(meta: &std::fs::Metadata, ft: std::fs::FileType) -> &'static str {
    if ft.is_symlink() {
        "symlink"
    } else if meta.is_dir() {
        "dir"
    } else if meta.is_file() {
        "file"
    } else {
        "other"
    }
}

fn op_list(value: &Value) -> anyhow::Result<Value> {
    let root = req_path(value, "path").unwrap_or_else(|_| PathBuf::from("."));
    let recursive = value
        .get("recursive")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut entries: Vec<Value> = Vec::new();
    let mut truncated = false;
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            if entries.len() >= 5000 {
                truncated = true;
                break;
            }
            let path = entry.path();
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            let ft = meta.file_type();
            entries.push(json!({
                "name": entry.file_name().to_string_lossy(),
                "path": path.to_string_lossy(),
                "kind": entry_kind(&meta, ft),
                "size": meta.len(),
            }));
            if recursive && ft.is_dir() {
                stack.push(path);
            }
        }
        if truncated {
            break;
        }
    }
    entries.sort_by(|a, b| {
        a.get("path")
            .and_then(|v| v.as_str())
            .cmp(&b.get("path").and_then(|v| v.as_str()))
    });
    Ok(json!({
        "path": root.to_string_lossy(),
        "entries": entries,
        "truncated": truncated,
    }))
}

fn op_stat(value: &Value) -> anyhow::Result<Value> {
    let path = req_path(value, "path")?;
    let meta = match std::fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(_) => return Ok(json!({"path": path.to_string_lossy(), "exists": false})),
    };
    let ft = meta.file_type();
    let mut out = json!({
        "path": path.to_string_lossy(),
        "exists": true,
        "kind": entry_kind(&meta, ft),
        "size": meta.len(),
        "mode": format!("{:o}", meta.mode() & 0o7777),
        "readonly": meta.permissions().readonly(),
        "modified": meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64),
        "uid": meta.uid(),
        "gid": meta.gid(),
    });
    if ft.is_symlink() {
        let target = std::fs::read_link(&path).ok();
        out["symlink_target"] = json!(target.map(|t| t.to_string_lossy().into_owned()));
    }
    Ok(out)
}

fn op_mkdir(value: &Value) -> anyhow::Result<Value> {
    let path = req_path(value, "path")?;
    let recursive = value
        .get("recursive")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    if recursive {
        std::fs::create_dir_all(&path)
            .map_err(|e| anyhow!("mkdir {}: {e}", path.display()))?;
    } else {
        std::fs::create_dir(&path)
            .map_err(|e| anyhow!("mkdir {}: {e}", path.display()))?;
    }
    Ok(json!({"path": path.to_string_lossy(), "created": true}))
}

fn op_copy(value: &Value) -> anyhow::Result<Value> {
    let from = req_path(value, "from")?;
    let to = req_path(value, "to")?;
    if from.is_dir() {
        copy_dir_recursive(&from, &to)?;
    } else {
        if let Some(parent) = to.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| anyhow!("create dir {}: {e}", parent.display()))?;
            }
        }
        std::fs::copy(&from, &to)
            .map_err(|e| anyhow!("copy {}: {e}", from.display()))?;
    }
    Ok(json!({
        "from": from.to_string_lossy(),
        "to": to.to_string_lossy(),
        "copied": true,
    }))
}

fn copy_dir_recursive(from: &Path, to: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(to)
        .map_err(|e| anyhow!("create dir {}: {e}", to.display()))?;
    for entry in
        std::fs::read_dir(from).map_err(|e| anyhow!("read dir {}: {e}", from.display()))?
    {
        let entry = entry?;
        let src = entry.path();
        let dst = to.join(entry.file_name());
        if src.is_dir() {
            copy_dir_recursive(&src, &dst)?;
        } else {
            std::fs::copy(&src, &dst)
                .map_err(|e| anyhow!("copy {}: {e}", src.display()))?;
        }
    }
    Ok(())
}

fn op_move(value: &Value) -> anyhow::Result<Value> {
    let from = req_path(value, "from")?;
    let to = req_path(value, "to")?;
    if let Some(parent) = to.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| anyhow!("create dir {}: {e}", parent.display()))?;
        }
    }
    std::fs::rename(&from, &to)
        .map_err(|e| anyhow!("move {} -> {}: {e}", from.display(), to.display()))?;
    Ok(json!({
        "from": from.to_string_lossy(),
        "to": to.to_string_lossy(),
        "moved": true,
    }))
}

fn op_chmod(value: &Value) -> anyhow::Result<Value> {
    let path = req_path(value, "path")?;
    let mode = value
        .get("mode")
        .ok_or_else(|| anyhow!("chmod op requires \"mode\" (number or octal string like \"755\")"))?;
    let mode = parse_mode(mode)? & 0o7777;
    let mode32 = mode as u32; // mode is masked to 0o7777, so the cast is lossless
    let recursive = value
        .get("recursive")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    apply_mode(&path, mode32, recursive)?;
    Ok(json!({
        "path": path.to_string_lossy(),
        "mode": format!("{mode:o}"),
        "updated": true,
    }))
}

fn apply_mode(path: &Path, mode: u32, recursive: bool) -> anyhow::Result<()> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| anyhow!("stat {}: {e}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
        .map_err(|e| anyhow!("chmod {}: {e}", path.display()))?;
    if recursive && meta.is_dir() {
        for entry in
            std::fs::read_dir(path).map_err(|e| anyhow!("read dir {}: {e}", path.display()))?
        {
            let entry = entry?;
            if entry.path().is_dir() {
                apply_mode(&entry.path(), mode, true)?;
            } else {
                std::fs::set_permissions(entry.path(), std::fs::Permissions::from_mode(mode))
                    .map_err(|e| anyhow!("chmod {}: {e}", entry.path().display()))?;
            }
        }
    }
    Ok(())
}

fn op_env() -> Value {
    let mut vars: Vec<(String, String)> = std::env::vars().collect();
    vars.sort_by(|a, b| a.0.cmp(&b.0));
    json!({"vars": vars.into_iter().map(|(k, v)| json!({"key": k, "value": v})).collect::<Vec<_>>()})
}

async fn op_http(value: &Value) -> anyhow::Result<Value> {
    let method = value
        .get("method")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_uppercase)
        .unwrap_or_else(|| "GET".to_string());
    if !matches!(
        method.as_str(),
        "GET" | "POST" | "PUT" | "PATCH" | "DELETE" | "HEAD"
    ) {
        bail!("unsupported http method: {method}");
    }
    let url = req_str(value, "url")?;
    let client = reqwest::Client::new();
    let mut req = match method.as_str() {
        "GET" => client.get(url),
        "POST" => client.post(url),
        "PUT" => client.put(url),
        "PATCH" => client.patch(url),
        "DELETE" => client.delete(url),
        "HEAD" => client.head(url),
        _ => unreachable!(),
    };
    if let Some(obj) = value.get("headers").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(v) = v.as_str() {
                req = req.header(k.as_str(), v);
            }
        }
    }
    if let Some(body) = value.get("body").and_then(|v| v.as_str()) {
        req = req.body(body.to_string());
    }
    let resp = req
        .timeout(Duration::from_secs(60))
        .send()
        .await
        .map_err(|e| anyhow!("http {method} {url}: {e}"))?;
    let status = resp.status();
    let headers: serde_json::Map<String, Value> = resp
        .headers()
        .iter()
        .map(|(k, v)| (k.as_str().to_string(), json!(v.to_str().unwrap_or(""))))
        .collect();
    const CAP: usize = 200_000;
    let mut bytes = resp.bytes().await.unwrap_or_default();
    let body_truncated = bytes.len() > CAP;
    if body_truncated {
        bytes.truncate(CAP);
    }
    Ok(json!({
        "status": status.as_u16(),
        "ok": status.is_success(),
        "headers": headers,
        "body": String::from_utf8_lossy(&bytes),
        "body_truncated": body_truncated,
    }))
}

// ---------------------------------------------------------------------------
// Direct shell execution
// ---------------------------------------------------------------------------

/// Run a command via `/bin/sh -lc` with the full host OS user permissions.
/// Output is capped at 100k chars per stream.
pub async fn run_shell_direct(
    command: &str,
    cwd: &Path,
    timeout_secs: u64,
    env: &[(String, String)],
) -> anyhow::Result<Value> {
    anyhow::ensure!(cwd.is_dir(), "cwd not a directory: {}", cwd.display());
    let mut cmd = tokio::process::Command::new("/bin/sh");
    cmd.arg("-lc")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let timeout_secs = timeout_secs.clamp(1, 300);
    let output = tokio::time::timeout(Duration::from_secs(timeout_secs), cmd.output())
        .await
        .map_err(|_| anyhow!("shell command timed out after {timeout_secs}s"))?
        .map_err(|e| anyhow!("shell command failed: {e}"))?;
    const OUT_CAP: usize = 100_000;
    let (stdout, stdout_truncated) =
        truncate_chars(&String::from_utf8_lossy(&output.stdout), OUT_CAP);
    let (stderr, stderr_truncated) =
        truncate_chars(&String::from_utf8_lossy(&output.stderr), OUT_CAP);
    Ok(json!({
        "exit_code": output.status.code(),
        "stdout": stdout,
        "stderr": stderr,
        "stdout_truncated": stdout_truncated,
        "stderr_truncated": stderr_truncated,
    }))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_cwd() -> PathBuf {
        PathBuf::from(".")
    }

    #[test]
    fn parse_raw_shell_plain() {
        let req = parse_raw_shell("ls -la", &tmp_cwd()).unwrap();
        assert_eq!(req.command, "ls -la");
        assert_eq!(req.timeout_secs, 300);
        assert!(req.env.is_empty());
    }

    #[test]
    fn parse_raw_shell_strips_prefixes() {
        assert_eq!(parse_raw_shell("$ echo hi", &tmp_cwd()).unwrap().command, "echo hi");
        assert_eq!(parse_raw_shell("! echo hi", &tmp_cwd()).unwrap().command, "echo hi");
        assert_eq!(parse_raw_shell("shell: pwd", &tmp_cwd()).unwrap().command, "pwd");
        assert_eq!(parse_raw_shell("SHELL: pwd", &tmp_cwd()).unwrap().command, "pwd");
    }

    #[test]
    fn parse_raw_shell_empty_rejected() {
        assert!(parse_raw_shell("$ ", &tmp_cwd()).is_err());
        assert!(parse_raw_shell("   ", &tmp_cwd()).is_err());
    }

    #[test]
    fn parse_request_uses_default_cwd() {
        let req = parse_raw_shell("pwd", &PathBuf::from("/tmp")).unwrap();
        assert_eq!(req.cwd, PathBuf::from("/tmp"));
    }

    #[test]
    fn parse_json_exec() {
        let req = parse_request(
            r#"{"op":"exec","command":"ls -la","cwd":"/tmp","timeout_secs":10,"env":{"A":"1"}}"#,
            &PathBuf::from("."),
        )
        .unwrap();
        match req {
            RootRequest::Exec(e) => {
                assert_eq!(e.command, "ls -la");
                assert_eq!(e.cwd, PathBuf::from("/tmp"));
                assert_eq!(e.timeout_secs, 10);
                assert_eq!(e.env, vec![("A".to_string(), "1".to_string())]);
            }
            other => panic!("expected exec, got {other:?}"),
        }
    }

    #[test]
    fn parse_json_command_without_op_is_exec() {
        let req = parse_request(r#"{"command":"pwd"}"#, &PathBuf::from("."))
            .unwrap();
        assert!(matches!(req, RootRequest::Exec(e) if e.command == "pwd"));
    }

    #[test]
    fn parse_json_ops() {
        assert!(matches!(
            parse_request(r#"{"op":"read","path":"/etc/hosts"}"#, &PathBuf::from(".")).unwrap(),
            RootRequest::Op(op, _) if op == "read"
        ));
        assert!(matches!(
            parse_request(r#"{"op":"WRITE","path":"/tmp/x","content":"hi"}"#, &PathBuf::from(".")).unwrap(),
            RootRequest::Op(op, _) if op == "write"
        ));
        assert!(matches!(
            parse_request(r#"{"op":"list","path":"/tmp","recursive":true}"#, &PathBuf::from(".")).unwrap(),
            RootRequest::Op(op, _) if op == "list"
        ));
        assert!(matches!(
            parse_request(r#"{"op":"Env"}"#, &PathBuf::from(".")).unwrap(),
            RootRequest::Op(op, _) if op == "env"
        ));
    }

    #[test]
    fn parse_json_missing_op_without_command_rejected() {
        assert!(parse_request(r#"{"path":"/tmp"}"#, &PathBuf::from(".")).is_err());
    }

    #[test]
    fn parse_json_unknown_op_deferred_to_execution() {
        let req = parse_request(r#"{"op":"destroy","path":"/"}"#, &PathBuf::from(".")).unwrap();
        match req {
            RootRequest::Op(op, _) => assert_eq!(op, "destroy"),
            other => panic!("expected op request, got {other:?}"),
        }
    }

    #[test]
    fn chmod_mode_parsing() {
        assert_eq!(parse_mode(&json!("755")).unwrap(), 0o755);
        assert_eq!(parse_mode(&json!("644")).unwrap(), 0o644);
        // Numeric mode is a plain integer: 493 == 0o755.
        assert_eq!(parse_mode(&json!(493)).unwrap(), 493);
        assert!(parse_mode(&json!("abc")).is_err());
        assert!(parse_mode(&json!(true)).is_err());
    }

    #[test]
    fn expand_tilde_uses_home() {
        let home = std::env::var("HOME").unwrap();
        let p = expand_tilde("~/x");
        assert_eq!(p, PathBuf::from(&home).join("x"));
        assert_eq!(expand_tilde("~"), PathBuf::from(home));
    }

    #[test]
    fn expand_tilde_passes_other_paths_through() {
        assert_eq!(expand_tilde("a/b"), PathBuf::from("a/b"));
        assert_eq!(expand_tilde("/tmp/x"), PathBuf::from("/tmp/x"));
    }

    #[test]
    fn truncate_chars_caps_by_chars() {
        let (s, t) = truncate_chars("héllo", 3);
        assert_eq!(s, "hél");
        assert!(t);
        let (s, t) = truncate_chars("abc", 3);
        assert_eq!(s, "abc");
        assert!(!t);
    }

    #[tokio::test]
    async fn file_roundtrip_write_read_list_delete() {
        let dir = std::env::temp_dir().join(format!(
            "white-ops-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = dir.join("sub").join("note.txt");
        let content = "hello white";

        let res = op_write(&json!({"path": path.to_str().unwrap(), "content": content})).unwrap();
        assert_eq!(res["bytes"], content.len());

        let res = op_read(&json!({"path": path.to_str().unwrap()})).unwrap();
        assert_eq!(res["content"], content);
        assert_eq!(res["truncated"], false);

        let res = op_append(&json!({"path": path.to_str().unwrap(), "content": "!"})).unwrap();
        assert_eq!(res["bytes_appended"], 1);

        let res = op_stat(&json!({"path": path.to_str().unwrap()})).unwrap();
        assert_eq!(res["exists"], true);
        assert_eq!(res["size"], content.len() + 1);

        let res = op_list(&json!({"path": dir.to_str().unwrap(), "recursive": true})).unwrap();
        assert!(res["entries"].as_array().unwrap().iter().any(|e| e["name"] == "note.txt"));

        let res = op_chmod(&json!({"path": path.to_str().unwrap(), "mode": "600"})).unwrap();
        assert_eq!(res["mode"], "600");
        let res = op_stat(&json!({"path": path.to_str().unwrap()})).unwrap();
        assert_eq!(res["mode"], "600");

        let res = op_delete(&json!({"path": dir.to_str().unwrap()})).unwrap();
        assert_eq!(res["deleted"], true);
        assert!(!dir.exists());
    }

    #[tokio::test]
    async fn execute_op_unknown_rejected() {
        let err = execute_op("destroy", &json!({})).await.unwrap_err();
        assert!(err.to_string().contains("unknown op"), "got: {err}");
    }

    #[tokio::test]
    async fn run_shell_direct_captures_streams() {
        let res = run_shell_direct("echo out; echo err >&2; exit 3", &PathBuf::from("."), 30, &[])
            .await
            .unwrap();
        assert_eq!(res["exit_code"], 3);
        assert_eq!(res["stdout"], "out\n");
        assert_eq!(res["stderr"], "err\n");
        assert_eq!(res["stdout_truncated"], false);
    }

    #[tokio::test]
    async fn run_shell_direct_env_and_cwd() {
        let res = run_shell_direct(
            "pwd; echo $WHITE_TEST_VAR",
            &PathBuf::from("/tmp"),
            30,
            &[("WHITE_TEST_VAR".to_string(), "42".to_string())],
        )
        .await
        .unwrap();
        assert_eq!(res["exit_code"], 0);
        let stdout = res["stdout"].as_str().unwrap();
        assert!(stdout.contains("/tmp"), "stdout: {stdout}");
        assert!(stdout.contains("42"), "stdout: {stdout}");
    }

    #[tokio::test]
    async fn run_shell_direct_timeout() {
        let res = run_shell_direct("sleep 5", &PathBuf::from("."), 1, &[]).await;
        assert!(res.is_err());
        assert!(res.unwrap_err().to_string().contains("timed out"));
    }
}