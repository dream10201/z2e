"""OpenAI tools 协议的文本层实现。

ov_genai 的 apply_chat_template 不收 tools 参数，所以函数签名以 Hermes/Qwen 风格
注入 system prompt，模型输出里的 <tool_call>{...}</tool_call> 解析回标准
tool_calls。这要求模型本身按这个格式训练过（Qwen / Hermes 系都是）。
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Iterator

_OPEN, _CLOSE = "<tool_call>", "</tool_call>"
_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def system_text(tools: list[dict[str, Any]], tool_choice: str | dict[str, Any] | None) -> str:
    sigs = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    txt = (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{sigs}\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n"
        '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    )
    if tool_choice == "required":
        txt += "\n\nYou must call at least one function before responding."
    elif isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name")
        if name:
            txt += f"\n\nYou must call the function {name!r}."
    return txt


def render_calls(tool_calls: list[dict[str, Any]]) -> list[str]:
    """assistant 历史里的 tool_calls -> <tool_call> 块，和注入 prompt 的格式对齐。"""
    blocks = []
    for c in tool_calls:
        fn = c.get("function", {})
        args = fn.get("arguments", "{}")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        body = json.dumps({"name": fn.get("name"), "arguments": args}, ensure_ascii=False)
        blocks.append(f"{_OPEN}\n{body}\n{_CLOSE}")
    return blocks


def render_response(content: str) -> str:
    return f"<tool_response>\n{content}\n</tool_response>"


def _make_call(raw: str) -> dict[str, Any] | None:
    try:
        d = json.loads(raw)
        name = d["name"]
    except Exception:
        return None
    args = d.get("arguments", {})
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False)
    return {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
            "function": {"name": name, "arguments": args}}


def parse(text: str) -> tuple[str, list[dict[str, Any]]]:
    """把正文里的 <tool_call> 块摘出来。解析不了的块原样留在正文里。"""
    calls: list[dict[str, Any]] = []

    def repl(m: re.Match) -> str:
        c = _make_call(m.group(1))
        if c is None:
            return m.group(0)
        calls.append(c)
        return ""

    return _BLOCK_RE.sub(repl, text).strip(), calls


def stream_events(pieces: Iterator[str]) -> Iterator[tuple[str, Any]]:
    """把原始分片流变成 ("content", str) 事件流，结尾一条 ("tool_calls", list)。

    要缓冲可能是 <tool_call> 标签开头的尾巴，避免把半个标签当正文吐给客户端；
    标签内的内容攒完整了再解析。
    """
    buf, in_call = "", False
    calls: list[dict[str, Any]] = []
    for p in pieces:
        buf += p
        while True:
            if in_call:
                i = buf.find(_CLOSE)
                if i < 0:
                    break
                c = _make_call(buf[:i].strip())
                if c:
                    calls.append(c)
                buf = buf[i + len(_CLOSE):]
                in_call = False
            else:
                i = buf.find(_OPEN)
                if i >= 0:
                    if buf[:i]:
                        yield "content", buf[:i]
                    buf = buf[i + len(_OPEN):]
                    in_call = True
                    continue
                # 留下可能是标签前缀的尾巴，其余的放行
                keep = next((k for k in range(min(len(buf), len(_OPEN) - 1), 0, -1)
                             if buf.endswith(_OPEN[:k])), 0)
                if keep < len(buf):
                    yield "content", buf[:len(buf) - keep]
                buf = buf[len(buf) - keep:]
                break
    if in_call:
        # 没闭合就到头了（多半是打满 max_tokens），能解析就收下
        c = _make_call(buf.strip())
        if c:
            calls.append(c)
    elif buf:
        yield "content", buf
    yield "tool_calls", calls
