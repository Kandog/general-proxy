from govai_proxy.tools import ToolStreamFilter, parse_tool_calls


def test_plain_text_has_no_calls():
    assert parse_tool_calls("just an answer") == ("just an answer", [])


def test_single_call_with_preamble_and_trailing_junk_dropped():
    text = 'Let me read it.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>\nThe file says...'
    visible, calls = parse_tool_calls(text)
    assert visible == "Let me read it."
    assert [(c.name, c.arguments) for c in calls] == [("read_file", {"path": "a.py"})]
    assert calls[0].id.startswith("call_")


def test_multiple_calls_and_aliases():
    text = (
        '<tool_call>{"name": "a", "parameters": {"x": 1}}</tool_call>\n'
        '<tool_call>```json\n{"tool": "b", "arguments": "{\\"y\\": 2}"}\n```</tool_call>'
    )
    _, calls = parse_tool_calls(text)
    assert [(c.name, c.arguments) for c in calls] == [("a", {"x": 1}), ("b", {"y": 2})]


def test_missing_close_tag_and_fenced_wrapper():
    text = 'Sure.\n```xml\n<tool_call>\n{"name": "ls", "arguments": {}}'
    visible, calls = parse_tool_calls(text)
    assert visible == "Sure."
    assert calls[0].name == "ls"


def test_unparseable_call_is_left_as_text():
    text = "<tool_call>not json</tool_call>"
    assert parse_tool_calls(text) == (text, [])


def run_filter(chunks):
    f = ToolStreamFilter()
    shown = "".join(f.feed(c) for c in chunks)
    rest, calls = f.finish()
    return shown + rest, calls


def test_stream_filter_splits_tag_across_chunks():
    full = 'Checking.<tool_call>{"name": "x", "arguments": {"a": 1}}</tool_call>'
    for size in (1, 2, 3, 5, 11):
        chunks = [full[i : i + size] for i in range(0, len(full), size)]
        shown, calls = run_filter(chunks)
        assert shown == "Checking."
        assert calls[0].arguments == {"a": 1}


def test_stream_filter_passes_text_and_lookalikes():
    shown, calls = run_filter(["a < b and <tool", "s> are fine"])
    assert shown == "a < b and <tools> are fine"
    assert calls == []


def test_stream_filter_keeps_code_fences():
    shown, calls = run_filter(["Here:\n```py", "thon\nprint(1)\n```\n"])
    assert shown == "Here:\n```python\nprint(1)\n```\n"
    assert calls == []
