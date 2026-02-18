"""
Tool calling utilities for kernel generation agents.

Implements a minimal Hermes-style tool calling loop:
- docs_search
- kernel_compile
- kernel_run_tests
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Awaitable


TOOL_POLICY_PROMPT = """Tool use policy:
- Use tools when you need documentation or verification.
- To call a tool, respond with one or more <tool_call>...</tool_call> blocks only.
- Do not include extra text when calling tools.
- After tool responses, continue and provide the final kernel in the required format.

Example tool call:
<tool_call>{"name":"docs_search","arguments":{"query":"ct.load usage"}}</tool_call>
"""

TOOL_CALL_PATTERN = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    raw: str


@dataclass(frozen=True)
class ToolContext:
    problem: Any
    num_correct_trials: int
    measure_performance: bool
    use_modal: bool
    modal_timeout: float


@dataclass(frozen=True)
class ToolDefinition:
    schema: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], Awaitable[dict[str, Any]]]


def extract_tool_calls(text: str) -> tuple[list[ToolCall], list[str], str]:
    """Extract tool calls from a response text."""
    calls: list[ToolCall] = []
    errors: list[str] = []

    for match in TOOL_CALL_PATTERN.finditer(text):
        raw = match.group(1).strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in tool_call: {exc}")
            continue

        name = payload.get("name")
        arguments = payload.get("arguments")

        if not isinstance(name, str):
            errors.append("Tool call missing string 'name'.")
            continue
        if not isinstance(arguments, dict):
            errors.append(f"Tool call '{name}' has non-object 'arguments'.")
            continue

        calls.append(ToolCall(name=name, arguments=arguments, raw=raw))

    # Remove tool_call blocks to see if extra text remains
    remainder = TOOL_CALL_PATTERN.sub("", text).strip()
    return calls, errors, remainder


def format_tool_responses(responses: list[dict[str, Any]]) -> str:
    """Format tool responses into <tool_response> blocks."""
    blocks = []
    for payload in responses:
        blocks.append(
            "<tool_response>"
            + json.dumps(payload, ensure_ascii=True)
            + "</tool_response>"
        )
    return "\n".join(blocks)


def build_tools_section(tool_schemas: list[dict[str, Any]]) -> str:
    """Build the <tools>...</tools> section."""
    return "<tools>\n" + json.dumps(tool_schemas, indent=2, ensure_ascii=True) + "\n</tools>"


def build_system_prompt_with_tools(system_prompt: str, tool_schemas: list[dict[str, Any]]) -> str:
    """Attach tool policy and schema to a system prompt if not already present."""
    if "<tools>" in system_prompt:
        return system_prompt
    parts = [system_prompt.strip(), TOOL_POLICY_PROMPT.strip(), build_tools_section(tool_schemas)]
    return "\n\n".join([p for p in parts if p])


class DocsSearcher:
    """Simple local docs searcher (line-based substring match)."""

    def __init__(self, roots: list[Path]):
        self.roots = roots
        self._files: list[Path] | None = None

    def _collect_files(self) -> list[Path]:
        files: list[Path] = []
        for root in self.roots:
            if root.is_dir():
                files.extend(root.rglob("*.md"))
                files.extend(root.rglob("*.txt"))
            elif root.is_file():
                files.append(root)
        return files

    def _ensure_files(self) -> list[Path]:
        if self._files is None:
            self._files = self._collect_files()
        return self._files

    def search(
        self,
        query: str,
        k: int = 5,
        regex: bool = False,
        case_sensitive: bool = False,
    ) -> list[dict[str, Any]]:
        if not query:
            return []
        if regex:
            results = self._search_rg(query, k, regex=True, case_sensitive=case_sensitive)
            if results:
                return results
            return self._search_python_regex(query, k, case_sensitive=case_sensitive)

        tokens = [t for t in re.split(r"\s+", query) if t]
        if not tokens:
            return []

        results = self._search_rg(query, k, regex=False, case_sensitive=case_sensitive)
        if results:
            return results

        return self._search_python(tokens, k, case_sensitive=case_sensitive)

    def _search_rg(
        self,
        query: str,
        k: int,
        regex: bool,
        case_sensitive: bool,
    ) -> list[dict[str, Any]]:
        if not shutil.which("rg"):
            return []

        roots = []
        for root in self.roots:
            if root.is_dir() or root.is_file():
                roots.append(str(root))
        if not roots:
            return []

        args = [
            "rg",
            "--no-heading",
            "--color=never",
            "--line-number",
            "--max-columns=300",
            "--glob",
            "*.md",
            "--glob",
            "*.txt",
        ]
        if not case_sensitive:
            args.append("-i")
        if not regex:
            args.append("-F")

        # If we're doing token matching, search any token then filter client-side.
        pattern = query
        token_filter: list[str] | None = None
        if not regex:
            token_filter = [t for t in re.split(r"\s+", query) if t]
            if len(token_filter) > 1:
                escaped = [re.escape(t) for t in token_filter]
                pattern = "|".join(escaped)

        args.append(pattern)
        args.extend(roots)

        try:
            proc = subprocess.run(
                args,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except OSError:
            return []

        results: list[dict[str, Any]] = []
        for line in proc.stdout.splitlines():
            parts = line.split(":", 2)
            if len(parts) < 3:
                continue
            path_str, line_no, content = parts[0], parts[1], parts[2]
            if token_filter:
                haystack = content if case_sensitive else content.lower()
                if not all((t if case_sensitive else t.lower()) in haystack for t in token_filter):
                    continue
            results.append(
                {
                    "path": path_str,
                    "line": int(line_no) if line_no.isdigit() else 0,
                    "snippet": content.strip()[:240],
                }
            )
            if len(results) >= k:
                break

        return results

    def _search_python(
        self,
        tokens: list[str],
        k: int,
        case_sensitive: bool,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for path in self._ensure_files():
            try:
                with path.open("r", encoding="utf-8") as f:
                    for idx, line in enumerate(f, 1):
                        haystack = line if case_sensitive else line.lower()
                        if all((t if case_sensitive else t.lower()) in haystack for t in tokens):
                            results.append(
                                {
                                    "path": str(path),
                                    "line": idx,
                                    "snippet": line.strip()[:240],
                                }
                            )
                            if len(results) >= k:
                                return results
            except OSError:
                continue

        return results

    def _search_python_regex(
        self,
        pattern: str,
        k: int,
        case_sensitive: bool,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            compiled = re.compile(pattern, flags)
        except re.error:
            return []

        for path in self._ensure_files():
            try:
                with path.open("r", encoding="utf-8") as f:
                    for idx, line in enumerate(f, 1):
                        if compiled.search(line):
                            results.append(
                                {
                                    "path": str(path),
                                    "line": idx,
                                    "snippet": line.strip()[:240],
                                }
                            )
                            if len(results) >= k:
                                return results
            except OSError:
                continue

        return results


class DocsOpener:
    """Open a local docs file within an allowed root."""

    def __init__(self, roots: list[Path]):
        self.roots = roots

    def _resolve_allowed(self) -> list[Path]:
        return [root.resolve() for root in self.roots]

    def _is_allowed(self, path: Path) -> bool:
        resolved = path.resolve()
        for root in self._resolve_allowed():
            if root.is_dir():
                try:
                    resolved.relative_to(root)
                    return True
                except ValueError:
                    continue
            if root.is_file() and resolved == root:
                return True
        return False

    def open(
        self,
        path: str,
        start_line: int = 1,
        end_line: int = 200,
        max_chars: int = 6000,
    ) -> dict[str, Any]:
        target = Path(path)
        if not self._is_allowed(target):
            raise ValueError("Path not allowed for docs_open.")

        if start_line < 1:
            start_line = 1
        if end_line < start_line:
            end_line = start_line

        lines: list[str] = []
        with target.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, 1):
                if idx < start_line:
                    continue
                if idx > end_line:
                    break
                lines.append(line.rstrip("\n"))

        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[:max_chars]

        return {
            "path": str(target),
            "start_line": start_line,
            "end_line": end_line,
            "text": text,
        }


class ToolRegistry:
    """Registry of tool definitions and execution helpers."""

    def __init__(self, tools: dict[str, ToolDefinition]):
        self._tools = tools

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema for tool in self._tools.values()]

    async def run(self, call: ToolCall, context: ToolContext) -> dict[str, Any]:
        if call.name not in self._tools:
            return {"name": call.name, "error": f"Unknown tool '{call.name}'."}
        tool = self._tools[call.name]
        try:
            result = await tool.handler(call.arguments, context)
            return {"name": call.name, "result": result}
        except Exception as exc:
            return {"name": call.name, "error": str(exc)}


def _default_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "docs_search",
                "description": "Search local documentation files for relevant information.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "regex": {
                            "type": "boolean",
                            "description": "Treat query as a regex pattern.",
                            "default": False,
                        },
                        "case_sensitive": {
                            "type": "boolean",
                            "description": "Case-sensitive match when true.",
                            "default": False,
                        },
                        "k": {
                            "type": "integer",
                            "description": "Number of results to return.",
                            "default": 5,
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "docs_open",
                "description": "Open a local documentation file by line range.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to the doc file."},
                        "start_line": {"type": "integer", "default": 1},
                        "end_line": {"type": "integer", "default": 200},
                        "max_chars": {"type": "integer", "default": 6000},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "kernel_compile",
                "description": "Compile a kernel for the current problem (minimal checks).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kernel_code": {
                            "type": "string",
                            "description": "Kernel code to compile.",
                        }
                    },
                    "required": ["kernel_code"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "kernel_run_tests",
                "description": "Run correctness tests for the current problem.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kernel_code": {
                            "type": "string",
                            "description": "Kernel code to test.",
                        },
                        "trials": {
                            "type": "integer",
                            "description": "Number of correctness trials.",
                            "default": 5,
                        },
                    },
                    "required": ["kernel_code"],
                },
            },
        },
    ]


def build_default_tool_registry(docs_roots: list[str] | None = None) -> ToolRegistry:
    docs_roots = docs_roots or ["docs", "README.md"]
    searcher = DocsSearcher([Path(p) for p in docs_roots])
    opener = DocsOpener([Path(p) for p in docs_roots])

    async def docs_search_handler(args: dict[str, Any], _ctx: ToolContext) -> dict[str, Any]:
        query = args.get("query", "")
        k = int(args.get("k", 5))
        regex = bool(args.get("regex", False))
        case_sensitive = bool(args.get("case_sensitive", False))
        return {"results": searcher.search(query, k=k, regex=regex, case_sensitive=case_sensitive)}

    async def docs_open_handler(args: dict[str, Any], _ctx: ToolContext) -> dict[str, Any]:
        path = args.get("path", "")
        start_line = int(args.get("start_line", 1))
        end_line = int(args.get("end_line", 200))
        max_chars = int(args.get("max_chars", 6000))
        if not path:
            raise ValueError("path is required.")
        return opener.open(path, start_line=start_line, end_line=end_line, max_chars=max_chars)

    async def kernel_compile_handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        kernel_code = args.get("kernel_code", "")
        if not isinstance(kernel_code, str) or not kernel_code.strip():
            raise ValueError("kernel_code must be a non-empty string.")

        from kernel_rl.envs.kernelbench_client import evaluate_kernel, evaluate_kernel_async

        trials = 1
        if ctx.use_modal:
            result = await evaluate_kernel_async(
                level=ctx.problem.level,
                problem_id=ctx.problem.problem_id,
                backend=ctx.problem.backend,
                kernel_code=kernel_code,
                dataset_src=ctx.problem.dataset_src,
                num_correct_trials=trials,
                measure_performance=False,
                timeout=ctx.modal_timeout,
            )
        else:
            result = evaluate_kernel(
                level=ctx.problem.level,
                problem_id=ctx.problem.problem_id,
                backend=ctx.problem.backend,
                kernel_code=kernel_code,
                dataset_src=ctx.problem.dataset_src,
                num_correct_trials=trials,
                measure_performance=False,
            )

        return {
            "format_ok": result.get("format_ok", False),
            "compiled": result.get("compiled", False),
            "error_message": result.get("error_message"),
        }

    async def kernel_run_tests_handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        kernel_code = args.get("kernel_code", "")
        if not isinstance(kernel_code, str) or not kernel_code.strip():
            raise ValueError("kernel_code must be a non-empty string.")

        trials = int(args.get("trials", ctx.num_correct_trials))
        if trials < 1:
            trials = 1

        from kernel_rl.envs.kernelbench_client import evaluate_kernel, evaluate_kernel_async

        if ctx.use_modal:
            result = await evaluate_kernel_async(
                level=ctx.problem.level,
                problem_id=ctx.problem.problem_id,
                backend=ctx.problem.backend,
                kernel_code=kernel_code,
                dataset_src=ctx.problem.dataset_src,
                num_correct_trials=trials,
                measure_performance=False,
                timeout=ctx.modal_timeout,
            )
        else:
            result = evaluate_kernel(
                level=ctx.problem.level,
                problem_id=ctx.problem.problem_id,
                backend=ctx.problem.backend,
                kernel_code=kernel_code,
                dataset_src=ctx.problem.dataset_src,
                num_correct_trials=trials,
                measure_performance=False,
            )

        return {
            "format_ok": result.get("format_ok", False),
            "compiled": result.get("compiled", False),
            "correctness": result.get("correctness", False),
            "tests_passed": result.get("tests_passed", 0),
            "tests_total": result.get("tests_total", trials),
            "error_message": result.get("error_message"),
        }

    schemas = _default_tool_schemas()
    tools = {
        "docs_search": ToolDefinition(schema=schemas[0], handler=docs_search_handler),
        "docs_open": ToolDefinition(schema=schemas[1], handler=docs_open_handler),
        "kernel_compile": ToolDefinition(schema=schemas[2], handler=kernel_compile_handler),
        "kernel_run_tests": ToolDefinition(schema=schemas[3], handler=kernel_run_tests_handler),
    }
    return ToolRegistry(tools)
