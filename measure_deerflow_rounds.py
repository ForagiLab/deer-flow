"""Offline embedded-client measurements for bytedance/deer-flow#2820.

From the checkout root: uv run --project backend python measure_deerflow_rounds.py
Compares two recursion budgets on identical synthetic tool workloads.
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import yaml
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError


class ScriptedChat(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def measure(config_path, rounds, limit):
    from deerflow.client import DeerFlowClient

    receipts = []

    @tool
    def read_item(index: int) -> str:
        """Read one synthetic record by its index."""
        receipts.append(index)
        return f"item {index}"

    responses = [
        AIMessage(content="", tool_calls=[{"name": "read_item", "args": {"index": i}, "id": f"call_{i}"}])
        for i in range(rounds)
    ]
    responses.append(AIMessage(content="inventory complete"))
    model = ScriptedChat(responses=responses)
    client = DeerFlowClient(config_path=str(config_path), subagent_enabled=True, thinking_enabled=False)
    with patch("deerflow.client.create_chat_model", return_value=model), patch.object(client, "_get_tools", return_value=[read_item]):
        try:
            answer = client.chat("Read each requested record in order.", recursion_limit=limit)
        except GraphRecursionError:
            status = "GraphRecursionError"
        else:
            if answer != "inventory complete" or receipts != list(range(rounds)):
                raise RuntimeError(f"Unexpected terminal outcome: {answer!r}, receipts={receipts}")
            status = "completed"
    return {"limit": limit, "requested_rounds": rounds, "executed_tools": len(receipts), "status": status}


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent
    config = yaml.safe_load((repo / "config.example.yaml").read_text(encoding="utf-8"))
    config.update(
        models=[{"name": "probe", "model": "probe", "use": "langchain_openai:ChatOpenAI"}],
        tools=[], plugins=[], title={"enabled": False}, memory={"enabled": False},
        summarization={"enabled": False},
    )
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DEER_FLOW_HOME"] = tmp
        os.environ["LANGSMITH_TRACING"] = "false"
        config_path = Path(tmp) / "config.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        os.environ["DEER_FLOW_CONFIG_PATH"] = str(config_path)
        for rounds in (1, 5, 9, 16):
            for limit in (100, 250):
                print(json.dumps(measure(config_path, rounds, limit)), flush=True)
