# pans-agent-runtime

Pans Agent Runtime — 共享 Rust 库，为 white-agent CLI 和 Pans Agent OS 提供统一的 agent 执行引擎。

## 核心模块

- **`ops`** — 13 个全权限操作（文件/目录/shell/HTTP/env），所有路径无限制，以宿主 OS 用户身份直接执行
- **`llm`** — OpenAI 兼容的 tool-calling 循环，支持任意 `/v1/chat/completions` 端点
- **`events`** — `RunObserver` trait 与 `RuntimeEvent` 枚举，供宿主集成事件监听与中止控制

## API 概览

### 配置与调用

| 类型/函数 | 说明 |
|-----------|------|
| `LlmConfig` | 端点配置：`base_url`、`api_key`、`model`、`max_rounds`（默认 60） |
| `run_turn(http, messages, cfg, cwd, observer)` | 核心 tool-calling 循环，返回 `RunTurnResult`（含 `final_text`、`aborted`、`rounds`） |
| `ask(messages, cfg, cwd, observer)` | 便捷封装，使用共享 HTTP 客户端，直接返回 `String`；中止转为错误 |
| `default_http_client()` | 共享 reqwest 客户端（180s 超时） |
| `llm_shell(args, cwd)` | 执行 shell 工具调用 |
| `chat_url(base)` | 规范化 OpenAI 兼容端点 URL |
| `system_prompt(cwd)` | 生成系统提示词 |
| `tool_defs()` / `tool_name_list()` / `tool_count()` | 13 个工具定义 |

### 观察者接口

```rust
#[async_trait]
pub trait RunObserver: Send + Sync {
    async fn on_event(&self, event: &RuntimeEvent);
    async fn check_abort(&self) -> Option<RunAbort> { None }
}
```

- `RuntimeEvent::AssistantMessage { text }` — 工具调用中间的助手文本
- `RuntimeEvent::ToolStart { tool, args }` — 工具即将执行
- `RuntimeEvent::ToolCall { tool, args, result }` — 工具执行完成
- `RunAbort::Cancelled` / `RunAbort::Timeout(String)` — 中止原因
- `NoopObserver` — 空实现，忽略所有事件

### ops 模块公开函数

`ExecRequest`、`RootRequest`、`parse_raw_shell`、`parse_request`、`execute_op`、`run_shell_direct`、`expand_tilde`、`parse_mode`、`truncate_chars`

## 快速示例

```rust
use pans_agent_runtime::{LlmConfig, NoopObserver, RunObserver, RuntimeEvent, RunAbort};
use serde_json::{json, Value};
use std::path::Path;

// 实现自定义观察者（可选）
struct MyObserver;

#[async_trait::async_trait]
impl RunObserver for MyObserver {
    async fn on_event(&self, event: &RuntimeEvent) {
        match event {
            RuntimeEvent::ToolStart { tool, args } => {
                eprintln!("[tool] {tool} {args}");
            }
            RuntimeEvent::ToolCall { tool, result, .. } => {
                eprintln!("[result] {tool}: {result}");
            }
            _ => {}
        }
    }
    async fn check_abort(&self) -> Option<RunAbort> {
        None // 不中止
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cfg = LlmConfig {
        base_url: "http://127.0.0.1:3425".to_string(),
        api_key: String::new(),
        model: "local27b/qwen4-35b-a3b".to_string(),
        max_rounds: 60,
    };

    let mut messages = vec![
        json!({"role": "user", "content": "列出当前目录的文件"})
    ];

    let answer = pans_agent_runtime::llm::ask(
        &mut messages,
        &cfg,
        Path::new("/tmp"),
        &NoopObserver, // 或 &MyObserver
    ).await?;

    println!("{answer}");
    Ok(())
}
```

## 工具列表（13 个）

| 工具 | 说明 |
|------|------|
| `shell` | 执行 `/bin/sh -lc` 命令 |
| `read` | 读取文件 |
| `write` | 写入文件（自动创建父目录） |
| `append` | 追加文件内容 |
| `delete` | 删除文件/目录（递归） |
| `list` | 列出目录条目 |
| `stat` | 获取文件元数据 |
| `mkdir` | 创建目录 |
| `copy` | 复制文件/目录树 |
| `move` | 移动/重命名 |
| `chmod` | 修改文件权限 |
| `http` | 发送 HTTP 请求 |
| `env` | 列出环境变量 |

## 安全警告

所有工具以**宿主 OS 用户身份**直接执行，无沙箱、无审批、无路径白名单。宿主应用通过 `RunObserver` 控制执行流程，可监听事件、中止运行；未来可在观察者层之上实现更安全的工具层（路径限制、命令过滤等）。

## 消费方

- **white-agent CLI** — 命令行 agent，使用完整 tool-calling 循环
- **Pans Agent OS** — root/White 适配器，集成到多 agent 系统

## License

MIT — Copyright (c) 2026 dashiming