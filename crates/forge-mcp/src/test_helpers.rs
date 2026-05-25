//! Test helpers: a tiny MCP echo server script for integration tests.

use std::path::PathBuf;

/// Write a small Python MCP echo server that implements the minimal
/// protocol (initialize, tools/list, tools/call) over stdio.
/// Returns the path to the script.
pub fn write_echo_server(dir: &std::path::Path) -> PathBuf {
    let path = dir.join("echo_mcp.py");
    std::fs::write(
        &path,
        r#"#!/usr/bin/env python3
"""Tiny MCP echo server over stdio for testing."""
import json, sys

def respond(id, result):
    msg = json.dumps({"jsonrpc": "2.0", "id": id, "result": result})
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the input back",
        "inputSchema": {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        },
    }
]

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
    except json.JSONDecodeError:
        continue

    method = req.get("method", "")
    id_ = req.get("id")

    if method == "initialize":
        respond(id_, {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "echo-test", "version": "0.1"},
        })
    elif method == "notifications/initialized":
        pass  # notification, no response
    elif method == "tools/list":
        respond(id_, {"tools": TOOLS})
    elif method == "tools/call":
        params = req.get("params", {})
        name = params.get("name", "")
        args = params.get("arguments", {})
        if name == "echo":
            respond(id_, {
                "content": [{"type": "text", "text": json.dumps(args)}],
                "isError": False,
            })
        else:
            respond(id_, {
                "content": [{"type": "text", "text": f"unknown tool: {name}"}],
                "isError": True,
            })
    elif method == "shutdown":
        respond(id_, {})
    elif method == "exit":
        sys.exit(0)
"#,
    )
    .expect("writing echo server script");
    path
}
