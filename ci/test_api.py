#!/usr/bin/env python
"""不需要真模型的 API 冒烟测试：造三个假模型目录（含一个 VLM 布局的）+ stub 掉
pipeline，起真 uvicorn 打真 HTTP。

验证路由、OpenAPI schema、模型注册表扫描、运行时切换、SSE 分片格式这些
容易写错又不依赖模型权重的部分。真实生成质量和 tok/s 要在有 GPU 的真机上验。
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), os.getcwd()]

import openvino_genai as ov_genai  # noqa: E402

FAKE_OUT = "边缘推理降低了时延。"

# 造两个假模型，验证注册表和运行时切换
ROOT = Path(tempfile.mkdtemp(prefix="z2e-models-"))


def fake_model(name, src, weight_format="int4"):
    d = ROOT / name
    d.mkdir()
    (d / "openvino_model.xml").write_text("<net/>")
    (d / "openvino_model.bin").write_bytes(b"\0" * 16)
    (d / ".z2e.json").write_text(json.dumps({"model_id": src, "weight_format": weight_format}))
    return d


fake_model("Hy-MT2-7B-int4-ov", "tencent/Hy-MT2-7B")
fake_model("Qwen3-8B-int4-ov", "Qwen/Qwen3-8B")
# 假 VLM：多模态导出产物没有 openvino_model.xml，语言塔叫 openvino_language_model.xml
_vlm = ROOT / "FakeVLM-int4-ov"
_vlm.mkdir()
(_vlm / "openvino_language_model.xml").write_text("<net/>")
(_vlm / ".z2e.json").write_text(json.dumps({"model_id": "fake/FakeVLM", "weight_format": "int4"}))
(ROOT / "half-baked.tmp").mkdir()          # 半成品目录，不该被列出来
(ROOT / "not-a-model").mkdir()             # 没有 xml，不该被列出来

os.environ["MODELS_ROOT"] = str(ROOT)
os.environ["OV_DEVICE"] = "CPU"
os.environ["QUANTIZE"] = "1"               # 假模型都是 int4 的
os.environ.setdefault("MODEL_ID", "tencent/Hy-MT2-7B")


class _Tok:
    def apply_chat_template(self, messages, add_generation_prompt):
        return "|".join(m["content"] for m in messages)


class _Res:
    def __init__(self, text):
        self.texts = [text]

    class perf_metrics:
        get_num_generated_tokens = staticmethod(lambda: 7)
        get_num_input_tokens = staticmethod(lambda: 3)


# 模拟 Qwen/Hermes 风格的工具调用输出；流式分片故意切在标签中间，
# 验证服务端不会把半个 <tool_call> 标签当正文吐出去
TOOL_TEXT = ('好的<tool_call>\n{"name": "get_weather", "arguments": {"city": "北京"}}'
             '\n</tool_call>')
TOOL_CHUNKS = ('好的<tool_', 'call>{"name": "get_weather", "arg',
               'uments": {"city": "北京"}}</tool', '_call>')


class StubPipe:
    def __init__(self, path):
        if config.runtime.device == "BAD":
            raise RuntimeError("没有这个设备")
        if (Path(path) / "broken").exists():
            raise RuntimeError("权重坏了")
        self.path = path

    def get_tokenizer(self):
        return _Tok()

    def generate(self, inputs, images=None, generation_config=None, streamer=None):
        # 和真 pipeline 一样：VLMPipeline 收 str；LLMPipeline 收 list 才回带 token
        # 统计的结果，收 str 只回裸字符串
        if "VLM" in self.path:
            prompt = inputs
        elif isinstance(inputs, str):
            return FAKE_OUT
        else:
            (prompt,) = inputs
        if "触发GPU_OOM" in prompt:
            raise RuntimeError("[GPU] clFlush, error code: -5 CL_OUT_OF_RESOURCES")
        text, chunks = FAKE_OUT, (FAKE_OUT[:4], FAKE_OUT[4:])
        if "帮我查天气" in prompt:
            text, chunks = TOOL_TEXT, TOOL_CHUNKS
        if images:
            # 回显收到几张图、prompt 里注入了几个通用标签，测试据此断言
            text = f"images={len(images)} tags={prompt.count('<ov_genai_image_')}"
            chunks = (text,)
        if streamer is None:
            return _Res(text)
        for ch in chunks:
            if streamer(ch) == ov_genai.StreamingStatus.STOP:
                break
        return _Res(text)


import config  # noqa: E402
import modelmgr  # noqa: E402

modelmgr.make_pipe = StubPipe

import server  # noqa: E402

PORT = int(os.environ.get("TEST_PORT", "8931"))
BASE = f"http://127.0.0.1:{PORT}"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return r.status, json.load(r)


def post(path, body, raw=False, method="POST", headers=None):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(), method=method,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return (r.status, r.read().decode()) if raw else (r.status, json.load(r))


def expect_error(fn, code):
    try:
        fn()
    except urllib.error.HTTPError as e:
        assert e.code == code, f"期望 {code}，实际 {e.code}"
        return json.loads(e.read().decode())
    raise AssertionError(f"期望 HTTP {code}，但请求成功了")


def wait_status(want):
    for _ in range(50):
        if get("/health")[1]["status"] == want:
            return
        time.sleep(0.1)
    raise AssertionError(f"/health 没等到 {want}: {get('/health')[1]}")


def running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


def main():
    import uvicorn

    cfg = uvicorn.Config(server.app, host="127.0.0.1", port=PORT, log_level="warning")
    srv = uvicorn.Server(cfg)
    threading.Thread(target=srv.run, daemon=True).start()

    for _ in range(100):
        try:
            if get("/health")[1]["status"] == "ok":
                break
        except Exception:
            pass
        time.sleep(0.2)
    else:
        raise SystemExit("服务没起来")

    # 启动时按 MODEL_ID 预热
    st, body = get("/health")
    assert body["model"] == "Hy-MT2-7B-int4-ov", body
    assert body["available"] == ["FakeVLM-int4-ov", "Hy-MT2-7B-int4-ov", "Qwen3-8B-int4-ov"], body
    print("health ok:", body["model"], body["available"])

    # 注册表只列真模型，.tmp 和没 xml 的目录要被跳过
    st, body = get("/v1/models")
    ids = [m["id"] for m in body["data"]]
    assert ids == ["FakeVLM-int4-ov", "Hy-MT2-7B-int4-ov", "Qwen3-8B-int4-ov"], ids
    assert body["data"][2]["owned_by"] == "Qwen", body["data"][2]
    print("v1/models ok:", ids)

    st, body = get("/openapi.json")
    paths = set(body["paths"])
    assert {"/health", "/v1/models", "/v1/chat/completions",
            "/admin/load", "/admin/pull"} <= paths, paths
    assert "/translate" not in paths, paths
    print("openapi ok:", sorted(paths))

    # 运行时切换：按目录名、HF repo id、裸名字三种写法都要认
    for ref, want in [("Qwen3-8B-int4-ov", "Qwen3-8B-int4-ov"),
                      ("tencent/Hy-MT2-7B", "Hy-MT2-7B-int4-ov"),
                      ("Qwen3-8B", "Qwen3-8B-int4-ov")]:
        st, body = post("/v1/chat/completions",
                        {"model": ref, "messages": [{"role": "user", "content": "x"}]})
        assert body["model"] == want, (ref, body["model"])
        assert get("/health")[1]["model"] == want
    print("运行时切换 ok（目录名 / repo id / 裸名字都认）")

    # 认不出的模型要 404 并列出可用的
    err = expect_error(lambda: post("/v1/chat/completions",
                                    {"model": "不存在的模型",
                                     "messages": [{"role": "user", "content": "x"}]}), 404)
    assert "Hy-MT2-7B-int4-ov" in err["detail"], err
    print("未知模型 404 ok")

    st, body = post("/admin/load", {"model": "tencent/Hy-MT2-7B"})
    assert body["loaded"] == "Hy-MT2-7B-int4-ov", body
    print("admin/load ok")

    st, body = get("/admin/pull")
    assert body["status"] == "idle", body
    print("admin/pull 状态 ok:", body)

    st, body = post("/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "翻译"}], "max_tokens": 64})
    assert body["choices"][0]["message"]["content"] == FAKE_OUT, body
    assert body["usage"]["completion_tokens"] == 7, body
    print("chat/completions ok")

    st, text = post("/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "x"}], "stream": True}, raw=True)
    lines = [l[6:] for l in text.splitlines() if l.startswith("data: ")]
    assert lines[-1] == "[DONE]", lines[-3:]
    chunks = [json.loads(l) for l in lines[:-1]]
    joined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert joined == FAKE_OUT, joined
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop", chunks[-1]
    print(f"SSE ok: {len(chunks)} 个 chunk, 拼回 {joined!r}")

    expect_error(lambda: post("/v1/chat/completions", {"messages": []}), 400)
    print("入参校验 ok")

    # OpenAI 多模态格式的 content 分段数组和 tool 角色都要能收
    st, body = post("/v1/chat/completions", {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "分段"},
                                     {"type": "image_url", "image_url": {"url": "data:x"}}]},
        {"role": "tool", "content": "工具结果"},
    ]})
    assert body["choices"][0]["message"]["content"] == FAKE_OUT, body
    assert body["choices"][0]["finish_reason"] == "stop", body
    print("Cline 风格入参 ok（文本模型丢弃图片段）")

    # VLM 模型：图片段解码成张量、prompt 里按位置注入 <ov_genai_image_i> 标签
    png = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
           "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
    st, body = post("/v1/chat/completions", {"model": "FakeVLM-int4-ov", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "这是什么"},
                                     {"type": "image_url", "image_url": {"url": png}}]},
    ]})
    assert body["choices"][0]["message"]["content"] == "images=1 tags=1", body
    st, h = get("/health")
    assert h["multimodal"] is True, h
    # 图片解码失败要给 400，不能 500
    expect_error(lambda: post("/v1/chat/completions", {"model": "FakeVLM-int4-ov", "messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]},
    ]}), 400)
    # 切回文本模型，multimodal 要跟着变回去
    st, body = post("/v1/chat/completions", {
        "model": "Hy-MT2-7B-int4-ov", "messages": [{"role": "user", "content": "你好"}]})
    assert get("/health")[1]["multimodal"] is False
    print("VLM 图片入参 ok（标签注入 / 解码失败 400 / multimodal 上报）")

    # tools：非流式，模型输出 <tool_call> 要解析成标准 tool_calls
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "查天气",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    st, body = post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": "帮我查天气"}], "tools": tools})
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls", choice
    assert choice["message"]["content"] == "好的", choice
    tc = choice["message"]["tool_calls"]
    assert tc[0]["function"]["name"] == "get_weather", tc
    assert json.loads(tc[0]["function"]["arguments"]) == {"city": "北京"}, tc
    assert tc[0]["id"].startswith("call_") and tc[0]["type"] == "function", tc
    print("tools 非流式 ok:", tc[0]["function"])

    # tools：流式，分片切在标签中间也要能拼出 tool_calls delta
    st, text = post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": "帮我查天气"}],
        "tools": tools, "stream": True}, raw=True)
    lines = [l[6:] for l in text.splitlines() if l.startswith("data: ") and l[6:] != "[DONE]"]
    chunks = [json.loads(l) for l in lines]
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert content == "好的", content
    tc_deltas = [c for c in chunks if c["choices"][0]["delta"].get("tool_calls")]
    assert len(tc_deltas) == 1, chunks
    d = tc_deltas[0]["choices"][0]["delta"]["tool_calls"][0]
    assert d["function"]["name"] == "get_weather", d
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls", chunks[-1]
    print("tools 流式 ok（标签跨分片）")

    # 给了 tools 但模型没调用 -> 正常 stop；历史里的 tool_calls / tool 轮也要能收
    st, body = post("/v1/chat/completions", {
        "messages": [
            {"role": "user", "content": "北京天气如何"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {
                    "name": "get_weather", "arguments": "{\"city\": \"北京\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "晴 30 度"},
        ], "tools": tools})
    assert body["choices"][0]["finish_reason"] == "stop", body
    assert body["choices"][0]["message"]["content"] == FAKE_OUT, body
    print("tools 多轮轨迹 + 未调用时正常 stop ok")

    # max_completion_tokens 优先于 max_tokens：stub 生成 7 个 token，
    # 上限给到 7 应该报 length，同时给的 max_tokens=64 要被忽略
    st, body = post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": "x"}],
        "max_tokens": 64, "max_completion_tokens": 7})
    assert body["choices"][0]["finish_reason"] == "length", body
    print("max_completion_tokens 优先 ok")

    # stop 收字符串和数组两种写法
    for stop in ("###", ["###", "\n\n"]):
        st, body = post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "x"}], "stop": stop})
        assert body["choices"][0]["message"]["content"] == FAKE_OUT, body
    print("stop 入参 ok")

    # stream_options.include_usage：结尾多一个 choices 为空、usage 有值的 chunk
    st, text = post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": "x"}], "stream": True,
        "stream_options": {"include_usage": True}}, raw=True)
    lines = [l[6:] for l in text.splitlines() if l.startswith("data: ") and l[6:] != "[DONE]"]
    chunks = [json.loads(l) for l in lines]
    assert all("usage" in c for c in chunks), chunks[0]
    last = chunks[-1]
    assert last["choices"] == [] and last["usage"]["completion_tokens"] == 7, last
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop", chunks[-2]
    print("stream_options.include_usage ok")

    # 自动导出：请求 N305 白名单里但没导出的模型 -> 触发后台导出并回 503
    import types

    class FakeExporter:
        def __init__(self):
            self.started = []

        def start(self, mid):
            self.started.append(mid)
            return types.SimpleNamespace(status="running", model_id=mid, target="/tmp/x")

    fake, real = FakeExporter(), server._exporter
    server._exporter = fake
    try:
        err = expect_error(lambda: post("/v1/chat/completions", {
            "model": "tencent/Hy-MT2-1.8B", "messages": [{"role": "user", "content": "x"}]}), 503)
        assert "导出" in err["detail"], err
        assert fake.started == ["tencent/Hy-MT2-1.8B"], fake.started
    finally:
        server._exporter = real
    print("请求未导出模型自动触发导出 ok")

    # MODEL_ALLOWLIST：设了就只能切列表里的
    os.environ["MODEL_ALLOWLIST"] = "Qwen/Qwen3-8B"
    try:
        expect_error(lambda: post("/v1/chat/completions", {
            "model": "Hy-MT2-7B-int4-ov",
            "messages": [{"role": "user", "content": "x"}]}), 403)
        st, body = post("/v1/chat/completions", {
            "model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "x"}]})
        assert body["model"] == "Qwen3-8B-int4-ov", body
    finally:
        del os.environ["MODEL_ALLOWLIST"]
    print("MODEL_ALLOWLIST 限制切换 ok")

    # GPU 异常自愈：生成抛 CL_OUT_OF_RESOURCES -> 500，pipeline 被重建，下一个请求正常
    old_pipe = server._mgr.pipe()
    try:
        post("/v1/chat/completions", {"messages": [{"role": "user", "content": "触发GPU_OOM"}]})
        raise AssertionError("期望 HTTP 500，但请求成功了")
    except urllib.error.HTTPError as e:
        assert e.code == 500, e.code
    assert server._mgr.pipe() is not old_pipe, "pipeline 没有被重建"
    st, body = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})
    assert body["choices"][0]["message"]["content"] == FAKE_OUT, body
    assert get("/health")[1]["status"] == "ok"
    print("GPU 异常自愈 ok")

    # Web 页面
    with urllib.request.urlopen(BASE + "/", timeout=30) as r:
        assert "text/html" in r.headers["Content-Type"], r.headers
        assert b"<title>z2e</title>" in r.read()
    print("Web 页面 ok")

    # 请求里的 model 不收绝对路径（否则能绕过 MODEL_ALLOWLIST 加载任意目录）
    expect_error(lambda: post("/v1/chat/completions", {
        "model": str(ROOT / "Qwen3-8B-int4-ov"),
        "messages": [{"role": "user", "content": "x"}]}), 404)
    # 导出只收长得像 HF repo id 的，放开允许列表也一样
    os.environ["MODEL_ALLOWLIST"] = "*"
    try:
        for bad in ("../escape", "/etc/passwd", "--help", "a/b/c"):
            expect_error(lambda: post("/admin/pull", {"model": bad}), 403)
    finally:
        del os.environ["MODEL_ALLOWLIST"]
    print("绝对路径 / 非法 repo id 拒绝 ok")

    # ADMIN_TOKEN
    config.ADMIN_TOKEN = "s3cret"
    try:
        expect_error(lambda: get("/admin/settings"), 401)
        expect_error(lambda: post("/admin/load", {"model": "Qwen3-8B"},
                                  headers={"Authorization": "Bearer wrong"}), 401)
        st, body = post("/admin/load", {"model": "Hy-MT2-7B"},
                        headers={"Authorization": "Bearer s3cret"})
        assert body["loaded"] == "Hy-MT2-7B-int4-ov", body
        assert get("/health")[1]["admin_auth"] is True
    finally:
        config.ADMIN_TOKEN = ""
    print("ADMIN_TOKEN 鉴权 ok")

    # 设置热改：落盘、标记覆盖项、改线程数要重建 pipeline
    def put(body):
        return post("/admin/settings", body, method="PUT")[1]

    s = get("/admin/settings")[1]
    assert s["values"]["device"] == "CPU" and s["overridden"] == [], s
    old_pipe = server._mgr.pipe()
    s = put({"gen_wait_seconds": 5, "threads": 2})
    assert s["values"]["threads"] == 2 and s["values"]["gen_wait_seconds"] == 5, s
    assert s["overridden"] == ["gen_wait_seconds", "threads"], s
    assert json.loads((ROOT / ".z2e-settings.json").read_text()) == {
        "gen_wait_seconds": 5, "threads": 2}
    assert server._mgr.pipe() is not old_pipe, "改线程数后 pipeline 没有重建"
    expect_error(lambda: put({"serve_hours": "25:00-26:00"}), 422)
    expect_error(lambda: put({"threads": 0}), 422)
    expect_error(lambda: put({"no_such_key": 1}), 422)
    # 新设置下模型装不上 -> 回滚，模型还在
    err = expect_error(lambda: put({"device": "BAD"}), 400)
    assert "回滚" in err["detail"], err
    assert get("/admin/settings")[1]["values"]["device"] == "CPU"
    assert get("/health")[1]["model"] == "Hy-MT2-7B-int4-ov"
    print("设置热改 ok（落盘 / 校验 / 重建 pipeline / 失败回滚）")

    # 服务时段：改成不含当前时刻的窗口 -> 卸载并回 503；恢复后装回
    h = (time.localtime().tm_hour + 2) % 24
    put({"serve_hours": f"{h:02d}:00-{(h + 1) % 24:02d}:00"})
    wait_status("sleeping")
    expect_error(lambda: post("/v1/chat/completions",
                              {"messages": [{"role": "user", "content": "x"}]}), 503)
    s = put({"serve_hours": None, "gen_wait_seconds": None, "threads": None})
    assert s["overridden"] == [] and s["values"]["serve_hours"] == "", s
    wait_status("ok")
    assert get("/health")[1]["model"] == "Hy-MT2-7B-int4-ov"
    print("服务时段热改 ok（卸载 / 503 / 装回）")

    # 量化开关：对应格式的那份导出过就直接换；repo id / 裸名字跟着开关走，目录名固定
    def chat_model(ref):
        return post("/v1/chat/completions",
                    {"model": ref, "messages": [{"role": "user", "content": "x"}]})[1]["model"]

    fake_model("Hy-MT2-7B-fp16-ov", "tencent/Hy-MT2-7B", "fp16")
    modelmgr._scan_cache = None
    s = put({"quantize": False})
    assert s["values"]["quantize"] is False and "notice" not in s, s
    assert get("/health")[1]["model"] == "Hy-MT2-7B-fp16-ov"
    assert chat_model("tencent/Hy-MT2-7B") == "Hy-MT2-7B-fp16-ov"
    assert chat_model("Hy-MT2-7B") == "Hy-MT2-7B-fp16-ov"
    assert chat_model("Hy-MT2-7B-int4-ov") == "Hy-MT2-7B-int4-ov"
    assert post("/admin/pull", {"model": "tencent/Hy-MT2-7B"})[1]["status"] == "done"
    # 另一档没导出过：只有它时照样能用；手动导出认格式，只有另一档不算导出过
    assert chat_model("Qwen/Qwen3-8B") == "Qwen3-8B-int4-ov"
    fake = FakeExporter()
    server._exporter = fake
    os.environ["MODEL_ALLOWLIST"] = "*"
    try:
        assert post("/admin/pull", {"model": "Qwen/Qwen3-8B"})[1]["status"] == "running"
        assert fake.started == ["Qwen/Qwen3-8B"], fake.started
    finally:
        server._exporter = real
        del os.environ["MODEL_ALLOWLIST"]
    put({"quantize": None})
    # 拨开关时那一档没导出过（导出脚本换成假的）：起后台导出，期间原模型继续服务、
    # 开关来回拨不重复起导出，导完自动换过去
    script = ROOT / "fake-export.sh"
    script.write_text('sleep 2\nmkdir "$OUT"\necho "<net/>" > "$OUT/openvino_model.xml"\n'
                      'echo "$QUANTIZE" > "$OUT/quantize-env"\n'
                      'echo "{\\"model_id\\": \\"$MODEL_ID\\", \\"weight_format\\": \\"fp16\\"}"'
                      ' > "$OUT/.z2e.json"\n')
    real_script, modelmgr._EXPORT_SCRIPT = modelmgr._EXPORT_SCRIPT, script
    try:
        assert "fp16" in put({"quantize": False})["notice"]
        put({"quantize": True})
        assert "fp16" in put({"quantize": False})["notice"]
        assert get("/health")[1]["model"] == "Qwen3-8B-int4-ov"
        for _ in range(100):
            if get("/health")[1]["model"] == "Qwen3-8B-fp16-ov":
                break
            time.sleep(0.1)
        else:
            raise AssertionError(f"导完没有自动换过去: {get('/admin/pull')[1]}")
    finally:
        modelmgr._EXPORT_SCRIPT = real_script
    assert (ROOT / "Qwen3-8B-fp16-ov" / "quantize-env").read_text().strip() == "0"
    # 换过去装不上：设置回滚，原来的模型还在
    (ROOT / "Qwen3-8B-int4-ov" / "broken").touch()
    err = expect_error(lambda: put({"quantize": True}), 400)
    assert "回滚" in err["detail"], err
    assert get("/admin/settings")[1]["values"]["quantize"] is False
    assert get("/health")[1]["model"] == "Qwen3-8B-fp16-ov"
    (ROOT / "Qwen3-8B-int4-ov" / "broken").unlink()
    s = put({"quantize": None})
    assert s["overridden"] == [] and get("/health")[1]["model"] == "Qwen3-8B-int4-ov", s
    print("量化开关 ok（直接切换 / 后台导出后切换 / 装不上回滚）")

    # 导出超时：连导出脚本的子进程一起杀掉，任务转 failed
    script = ROOT / "slow-export.sh"
    script.write_text('sleep 300 &\necho $! > "$OUT.pid"\necho started\nwait\n')
    real_script, real_timeout = modelmgr._EXPORT_SCRIPT, config.EXPORT_TIMEOUT
    modelmgr._EXPORT_SCRIPT, config.EXPORT_TIMEOUT = script, 1
    try:
        job = modelmgr.Exporter().start("org/slow")
        for _ in range(100):
            if job.status == "failed":
                break
            time.sleep(0.1)
        assert job.status == "failed" and "超过" in job.message, (job.status, job.message)
        pid = int(Path(job.target + ".pid").read_text())
        time.sleep(0.2)
        assert not running(pid), "导出超时后子进程还活着"
    finally:
        modelmgr._EXPORT_SCRIPT, config.EXPORT_TIMEOUT = real_script, real_timeout
    print("导出超时清理子进程 ok")

    print("--- API 冒烟通过 ---")


if __name__ == "__main__":
    try:
        main()
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
