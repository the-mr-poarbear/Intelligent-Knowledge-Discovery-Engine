//! JSON-RPC 2.0 wire types and codec helpers for stdio IPC.

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const JSONRPC_VERSION: &str = "2.0";
pub const PROTOCOL_VERSION: &str = "1.0";

#[derive(Debug, Clone, Serialize)]
pub struct RpcRequest {
    pub jsonrpc: &'static str,
    pub id: u64,
    pub method: String,
    pub params: Value,
}

impl RpcRequest {
    pub fn new(id: u64, method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            id,
            method: method.into(),
            params,
        }
    }

    pub fn encode_line(&self) -> Result<String, serde_json::Error> {
        let mut line = serde_json::to_string(self)?;
        line.push('\n');
        Ok(line)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RpcErrorObject {
    pub code: i64,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// Incoming line from Python engine: either a response (has `id`) or a notification.
#[derive(Debug, Clone, Deserialize)]
pub struct IncomingMessage {
    #[allow(dead_code)]
    pub jsonrpc: Option<String>,
    pub id: Option<u64>,
    pub method: Option<String>,
    pub params: Option<Value>,
    pub result: Option<Value>,
    pub error: Option<RpcErrorObject>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineEventPayload {
    pub method: String,
    pub params: Value,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn encodes_request_as_single_line() {
        let req = RpcRequest::new(1, "system.ping", json!({}));
        let line = req.encode_line().unwrap();
        assert!(line.ends_with('\n'));
        assert_eq!(line.trim().matches('\n').count(), 0);
        let parsed: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(parsed["jsonrpc"], "2.0");
        assert_eq!(parsed["id"], 1);
        assert_eq!(parsed["method"], "system.ping");
    }

    #[test]
    fn parses_response_and_notification() {
        let resp: IncomingMessage =
            serde_json::from_str(r#"{"jsonrpc":"2.0","id":9,"result":{"ok":true}}"#).unwrap();
        assert_eq!(resp.id, Some(9));
        assert_eq!(resp.result.unwrap()["ok"], true);
        assert!(resp.method.is_none());

        let note: IncomingMessage = serde_json::from_str(
            r#"{"jsonrpc":"2.0","method":"system.status","params":{"state":"ready"}}"#,
        )
        .unwrap();
        assert!(note.id.is_none());
        assert_eq!(note.method.as_deref(), Some("system.status"));
        assert_eq!(note.params.unwrap()["state"], "ready");
    }
}
