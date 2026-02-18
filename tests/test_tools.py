from kernel_rl.tools import (
    DocsOpener,
    DocsSearcher,
    build_system_prompt_with_tools,
    extract_tool_calls,
    format_tool_responses,
)


def test_extract_tool_calls_multiple():
    text = (
        "<tool_call>{\"name\":\"docs_search\",\"arguments\":{\"query\":\"ct.load\"}}</tool_call>\n"
        "<tool_call>{\"name\":\"kernel_compile\",\"arguments\":{\"kernel_code\":\"code\"}}</tool_call>"
    )
    calls, errors, remainder = extract_tool_calls(text)
    assert len(calls) == 2
    assert not errors
    assert remainder == ""
    assert calls[0].name == "docs_search"
    assert calls[1].arguments["kernel_code"] == "code"


def test_extract_tool_calls_invalid_json():
    text = "<tool_call>{invalid json}</tool_call>"
    calls, errors, remainder = extract_tool_calls(text)
    assert calls == []
    assert errors
    assert remainder == ""


def test_format_tool_responses():
    payload = [{"name": "docs_search", "result": {"results": []}}]
    formatted = format_tool_responses(payload)
    assert formatted.startswith("<tool_response>")
    assert formatted.endswith("</tool_response>")


def test_build_system_prompt_with_tools():
    prompt = "System"
    tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]
    combined = build_system_prompt_with_tools(prompt, tools)
    assert "<tools>" in combined


def test_docs_open_allowed(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("line1\nline2\nline3\n", encoding="utf-8")
    opener = DocsOpener([tmp_path])
    result = opener.open(str(doc), start_line=2, end_line=3)
    assert result["text"] == "line2\nline3"


def test_docs_open_disallowed(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("line1\n", encoding="utf-8")
    opener = DocsOpener([tmp_path / "allowed"])
    try:
        opener.open(str(doc))
    except ValueError:
        assert True
        return
    assert False, "docs_open should reject paths outside allowed roots"


def test_docs_search_regex(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("alpha 123\nbeta\n", encoding="utf-8")
    searcher = DocsSearcher([tmp_path])
    results = searcher.search(r"alpha\s+\d+", regex=True)
    assert results


def test_docs_search_case_sensitive(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("Alpha\nalpha\n", encoding="utf-8")
    searcher = DocsSearcher([tmp_path])
    results = searcher.search("Alpha", case_sensitive=True)
    assert results
    assert results[0]["snippet"] == "Alpha"
