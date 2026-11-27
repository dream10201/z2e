#!/usr/bin/env python
"""并发下的模型一致性：两个请求指定不同 model 同时打进来，
每个响应上报的 model 必须和实际生成用的模型一致。

stub 的 generate 会返回当前加载模型的名字，所以只要有交错就能抓到。
"""
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), os.getcwd()]

import openvino_genai as ov_genai  # noqa: E402

ROOT = Path(tempfile.mkdtemp(prefix="z2e-conc-"))
NAMES = ["A-int4-ov", "B-int4-ov"]
for n in NAMES:
    d = ROOT / n
    d.mkdir()
    (d / "openvino_model.xml").write_text("<net/>")

os.environ["MODELS_ROOT"] = str(ROOT)
os.environ["OV_DEVICE"] = "CPU"
os.environ["MODEL_ID"] = "A"


class _Tok:
    def apply_chat_template(self, messages, add_generation_prompt):
        return "x"


class _Res:
    def __init__(self, text):
        self.texts = [text]

    class perf_metrics:
        get_num_generated_tokens = staticmethod(lambda: 1)
        get_num_input_tokens = staticmethod(lambda: 3)


SLOW = threading.Event()   # 置位后 generate 变成一个要吐 20 秒的长流


class StubPipe:
    """generate 返回自己所属模型的名字，并故意慢一点放大交错窗口。"""

    def __init__(self, path):
        self.name = Path(path).name

    def get_tokenizer(self):
        return _Tok()

    def generate(self, inputs, generation_config=None, streamer=None):
        time.sleep(0.05)
        if SLOW.is_set():
            for _ in range(400):
                time.sleep(0.05)
                if streamer("慢") != ov_genai.StreamingStatus.RUNNING:
                    break
            return _Res(self.name)
        if streamer is not None:
            for ch in self.name:
                streamer(ch)
            time.sleep(0.05)
        return _Res(self.name)


import modelmgr  # noqa: E402

modelmgr.make_pipe = StubPipe

import server  # noqa: E402

PORT = int(os.environ.get("TEST_PORT", "8932"))
BASE = f"http://127.0.0.1:{PORT}"


def chat(model, stream=False):
    body = {"model": model, "messages": [{"role": "user", "content": "x"}], "stream": stream}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read().decode()
    if not stream:
        d = json.loads(raw)
        return d["model"], d["choices"][0]["message"]["content"]
    lines = [l[6:] for l in raw.splitlines() if l.startswith("data: ") and l[6:] != "[DONE]"]
    chunks = [json.loads(l) for l in lines]
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    return chunks[0]["model"], content


def main():
    import uvicorn

    cfg = uvicorn.Config(server.app, host="127.0.0.1", port=PORT, log_level="warning")
    srv = uvicorn.Server(cfg)
    threading.Thread(target=srv.run, daemon=True).start()
    for _ in range(100):
        try:
            urllib.request.urlopen(BASE + "/health", timeout=5)
            break
        except Exception:
            time.sleep(0.2)
    else:
        raise SystemExit("服务没起来")

    for label, stream in [("非流式", False), ("流式", True)]:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(chat, NAMES[i % 2], stream) for i in range(16)]
            results = [f.result() for f in futs]
        bad = [(rep, got) for rep, got in results if rep != got]
        assert not bad, f"{label} 上报模型与实际生成不一致: {bad[:3]}"
        print(f"{label} 16 并发请求交替切换模型: 全部一致（{len(results)} 条）")

    # 流式响应中途客户端断连：生成要被叫停、锁要还回来，下一个请求不能被堵住
    body = json.dumps({"model": NAMES[0], "stream": True,
                       "messages": [{"role": "user", "content": "x"}]}).encode()
    SLOW.set()
    try:
        with socket.create_connection(("127.0.0.1", PORT)) as sock:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                         b"Content-Type: application/json\r\n"
                         b"Content-Length: %d\r\n\r\n" % len(body) + body)
            got = b""
            while got.count(b"data: ") < 3:
                got += sock.recv(4096)
    finally:
        SLOW.clear()
    t0 = time.time()
    assert chat(NAMES[0]) == (NAMES[0], NAMES[0])
    assert time.time() - t0 < 5, f"断连后下一个请求等了 {time.time() - t0:.1f}s"
    print(f"流式中途断连后锁已释放（下一个请求 {time.time() - t0:.2f}s 完成）")

    # 排队封顶：锁被占住时最多 _MAX_QUEUED 个请求等着，多出来的立刻 503，
    # /health 不受影响；放锁后排着的全部成功
    def status(_):
        try:
            chat(NAMES[0])
            return 200
        except urllib.error.HTTPError as e:
            return e.code

    extra = 8
    server._mgr.gen_lock.acquire()
    try:
        with ThreadPoolExecutor(max_workers=server._MAX_QUEUED + extra) as ex:
            futs = [ex.submit(status, i) for i in range(server._MAX_QUEUED + extra)]
            time.sleep(2)
            t0 = time.time()
            urllib.request.urlopen(BASE + "/health", timeout=10)
            assert time.time() - t0 < 1, "排队占满时 /health 被拖慢"
            rejected = [f.result() for f in futs if f.done()]
            assert rejected == [503] * extra, rejected
            server._mgr.gen_lock.release()
            results = [f.result() for f in futs]
    except BaseException:
        if server._mgr.gen_lock.locked():
            server._mgr.gen_lock.release()
        raise
    assert results.count(200) == server._MAX_QUEUED, results
    print(f"排队封顶 ok（{server._MAX_QUEUED} 个排队成功，{extra} 个立刻 503）")

    print("--- 并发一致性通过 ---")


if __name__ == "__main__":
    try:
        main()
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
