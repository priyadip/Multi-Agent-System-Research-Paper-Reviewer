"""
MCP Server implementation for the multi-agent paper reviewer.

Works with both MCP Python SDK lines:
  - mcp 1.x: high-level server is `mcp.server.fastmcp.FastMCP`
  - mcp 2.x: FastMCP was renamed `mcp.server.mcpserver.MCPServer`, and the old
    low-level decorators (`@Server.list_tools()` / `@Server.call_tool()`) were
    removed, which made the previous version of this file crash on startup.
Both expose the same `@server.tool()` decorator and `server.run("stdio")`.
"""

import json
import os
import sys
import threading
from typing import Annotated, Any, Callable, Dict, Optional, Tuple

import anyio
from dotenv import load_dotenv
from pydantic import Field

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _HighLevelServer
    _MCP_V1 = False
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _HighLevelServer
    _MCP_V1 = True


class _PrintsToStderr:
    """sys.stdout stand-in for mcp 1.x.

    Over stdio, stdout must carry ONLY the MCP JSON-RPC stream, but the agents
    report progress with print() (~50 lines per review), which clients reject as
    "Failed to parse JSONRPC message from server". Text writes (print) go to
    stderr, where MCP clients collect server logs, while `.buffer` stays the real
    stdout because that is what the 1.x stdio transport writes the protocol to.
    (mcp 2.x already diverts stray stdout writes itself, so it is not needed there.)
    """

    def __init__(self, real_stdout):
        self._real_stdout = real_stdout

    @property
    def buffer(self):
        return self._real_stdout.buffer

    def write(self, text):
        return sys.stderr.write(text)

    def flush(self):
        sys.stderr.flush()

    def __getattr__(self, name):  # encoding, isatty, reconfigure, ...
        return getattr(sys.stderr, name)


if _MCP_V1:
    sys.stdout = _PrintsToStderr(sys.stdout)

# Load .env from the project root so the server works regardless of the working
# directory the MCP client launches it from.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))
sys.path.append(_PROJECT_ROOT)

from agents.orchestrator import PaperReviewOrchestrator  # noqa: E402

# FastMCP (1.x) reports the SDK version and has no `version` argument.
mcp = _HighLevelServer("paper-reviewer-mcp", **({} if _MCP_V1 else {"version": "1.0.0"}))
_orchestrator: Optional[PaperReviewOrchestrator] = None
_orchestrator_lock = threading.Lock()

ArxivId = Annotated[str, Field(description="The arXiv paper ID (e.g., '2301.12345')")]


def _build_orchestrator() -> Tuple[Optional[PaperReviewOrchestrator], Optional[str]]:
    """Construct the orchestrator from environment credentials.

    GROQ_API_KEY (required) drives the review pipeline. If NVIDIA_API_KEY is also
    present, calls route through the multi-provider pool (Groq primary, NVIDIA
    fallback, with retry) for resilience. Returns (orchestrator, error_message).
    """
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        return None, ("GROQ_API_KEY is not set. Add it to the project .env file or "
                      "to the MCP server config's 'env' block.")

    nvidia_key = os.getenv("NVIDIA_API_KEY")
    if nvidia_key:
        try:
            from agents.llm_pool import LLMPool
            groq_model = os.getenv("MODEL_NAME")
            pool = LLMPool([("groq", groq_key), ("nvidia", nvidia_key)],
                           model_overrides={"groq": groq_model} if groq_model else None,
                           rotate=False, attempts_per_provider=2)
            return PaperReviewOrchestrator(llm_pool=pool), None
        except Exception as e:  # fall back to plain Groq if the pool can't build
            print(f"[mcp] pool init failed ({e}); using Groq only", file=sys.stderr)

    # model=None -> base_agent falls back to MODEL_NAME env, then a sane default.
    return PaperReviewOrchestrator(api_key=groq_key), None


def _get_orchestrator() -> Tuple[Optional[PaperReviewOrchestrator], Optional[str]]:
    global _orchestrator
    with _orchestrator_lock:
        if _orchestrator is None:
            _orchestrator, err = _build_orchestrator()
            if err or _orchestrator is None:
                _orchestrator = None
                return None, err or "orchestrator unavailable"
        return _orchestrator, None


def _review(arxiv_id: str) -> Dict[str, Any]:
    orchestrator, err = _get_orchestrator()
    if err:
        return {"error": err}
    return orchestrator.review_paper(arxiv_id)


def _metadata(arxiv_id: str) -> Dict[str, Any]:
    _, err = _get_orchestrator()  # same credential check as review_paper
    if err:
        return {"error": err}
    from agents.reader_agent import ReaderAgent
    return ReaderAgent().fetch_paper_metadata(arxiv_id)  # reads GROQ_API_KEY from env


async def _run_tool(fn: Callable[[str], Dict[str, Any]], arxiv_id: str) -> str:
    """Validate, run the (blocking) agent code in a worker thread so the server
    keeps answering pings during a long review, and return JSON text."""
    if not arxiv_id:
        return json.dumps({"error": "arxiv_id is required"})
    try:
        result = await anyio.to_thread.run_sync(fn, arxiv_id)
    except Exception as e:
        result = {"error": str(e)}
    return json.dumps(result, indent=2)


@mcp.tool(description="Review an academic paper from arXiv using multi-agent system",
          structured_output=False)
async def review_paper(arxiv_id: ArxivId) -> str:
    return await _run_tool(_review, arxiv_id)


@mcp.tool(description="Get metadata for an arXiv paper", structured_output=False)
async def get_paper_metadata(arxiv_id: Annotated[str, Field(description="The arXiv paper ID")]) -> str:
    return await _run_tool(_metadata, arxiv_id)


if __name__ == "__main__":
    mcp.run("stdio")
