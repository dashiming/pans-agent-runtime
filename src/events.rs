use async_trait::async_trait;
use serde_json::Value;

/// Why a run was aborted externally (OS cancellation / deadline).
#[derive(Clone, Debug, PartialEq)]
pub enum RunAbort {
    Cancelled,
    Timeout(String),
}

/// Events emitted by the runtime during an LLM tool loop.
#[derive(Clone, Debug)]
pub enum RuntimeEvent {
    /// Intermediate assistant text accompanying tool calls (non-empty content).
    AssistantMessage { text: String },
    /// A tool call is about to execute.
    ToolStart { tool: String, args: Value },
    /// A tool call finished; `result` is the JSON value returned (or {"error": ...}).
    ToolCall { tool: String, args: Value, result: Value },
}

/// Host integration hook: receives runtime events and can abort a run.
#[async_trait]
pub trait RunObserver: Send + Sync {
    async fn on_event(&self, event: &RuntimeEvent);
    /// Called before each model round; Some(reason) stops the loop.
    async fn check_abort(&self) -> Option<RunAbort> { None }
}

/// Observer that ignores all events and never aborts.
pub struct NoopObserver;

#[async_trait]
impl RunObserver for NoopObserver {
    async fn on_event(&self, _event: &RuntimeEvent) {}
}