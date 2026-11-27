#!/usr/bin/env python
"""OpenVINO GenAI 的 OpenAI 兼容 HTTP 服务。

decoder-only 因果语言模型（LLMPipeline）和多模态 VLM（VLMPipeline，如
Qwen-VL / Qwen3.5 系）都能跑。VLM 模型支持 OpenAI 多模态消息格式：content
分段数组里的 image_url（data: base64 或 http/https）会解码成图片喂给模型。
请求里的 model 字段可以触发运行时切换——一次只驻留一个模型。
消息原样过 chat template，怎么用模型由客户端决定；唯一的例外是 tools，
见 toolcall.py。

  GET  /                      Web 页面：翻译、模型管理、设置
  POST /v1/chat/completions   OpenAI 兼容，支持 stream=true（SSE）和 tools
  GET  /v1/models             列出 /models 下已导出的模型
  POST /admin/load            显式预热某个模型
  POST /admin/pull            后台导出一个 HF 模型
  GET  /admin/pull            查导出进度
  GET  /admin/settings        查看可热改的设置
  PUT  /admin/settings        热改设置
  GET  /health                当前加载的模型、设备
  GET  /docs, /openapi.json   自动生成的 OpenAPI 文档

环境变量见 config.py 和 README。
"""
from __future__ import annotations

import asyncio
import base64
import hmac
import io
import json
import os
import queue
import sys
import threading
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal

import openvino_genai as ov_genai
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

import config
import modelmgr
import toolcall

_mgr = modelmgr.PipelineManager()
_exporter = modelmgr.Exporter()

# 旧版 openvino_genai 没有 CANCEL（丢弃已生成内容），退回 STOP
_CANCEL = getattr(ov_genai.StreamingStatus, "CANCEL", ov_genai.StreamingStatus.STOP)


# 等生成锁的请求各占一个线程池线程（anyio 默认 40 个）；占满之后连正在生成的
# 流式响应都拿不到线程往外吐分片。排队数封顶，多出来的直接 503
_MAX_QUEUED = 32
_queue_slots = threading.BoundedSemaphore(_MAX_QUEUED)

_WEB_INDEX = Path(__file__).with_name("web") / "index.html"


def _log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", file=sys.stderr)


def _now_minutes() -> int:
    t = time.localtime()
    return t.tm_hour * 60 + t.tm_min


def _serving_now() -> bool:
    window = config.runtime.serve_window
    if window is None:
        return True
    start, end = window
    cur = _now_minutes()
    if start < end:
        return start <= cur < end
    return cur >= start or cur < end  # 跨零点


def _seconds_until_open() -> int:
    window = config.runtime.serve_window
    if window is None:
        return 60
    return max(((window[0] - _now_minutes()) % (24 * 60)) * 60, 60)


# 时段外被卸载的模型，等窗口再开时装回这一个
_resume_entry: modelmgr.ModelEntry | None = None
# 设置改了之后叫醒 watcher 立刻对一次时段，不用等下一分钟
_wake = asyncio.Event()


def _apply_serve_hours() -> None:
    """时段外卸载模型，回到时段内装回。拿着生成锁做：等正在跑的请求结束，
    也不和请求触发的模型切换交错。"""
    global _resume_entry
    with _mgr.gen_lock:
        if not _serving_now():
            if _mgr.current is not None:
                _resume_entry = _mgr.current
                _mgr.unload()
                _log("serve-hours", f"时段外（{config.runtime.serve_hours}），"
                                    f"已卸载 {_resume_entry.name}")
        elif _mgr.current is None and _resume_entry is not None:
            _log("serve-hours", f"进入服务时段，装回 {_resume_entry.name}")
            _mgr.load(_resume_entry)
            _align_logged(config.AUTO_EXPORT)


async def _serve_hours_watcher() -> None:
    while True:
        try:
            await asyncio.wait_for(_wake.wait(), 60)
        except TimeoutError:
            pass
        _wake.clear()
        serving = _serving_now()
        if serving == (_mgr.current is not None) or (serving and _resume_entry is None):
            continue
        try:
            await asyncio.to_thread(_apply_serve_hours)
        except Exception as e:
            _log("serve-hours", f"出错: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _resume_entry
    # 启动时预热：上次用的 -> MODEL_DIR/MODEL_ID -> MODEL_ALLOWLIST 第一个 ->
    # N305_SAFE_MODELS 第一个 -> 随便一个已导出的；都没有就先不加载
    entry = next(
        (e for ref in modelmgr.default_candidates()
         if (e := modelmgr.resolve(ref, allow_path=True)) is not None),
        None,
    ) or next(iter(modelmgr.scan().values()), None)
    _resume_entry = entry
    if entry is not None and _serving_now():
        try:
            await asyncio.to_thread(_mgr.load, entry)
        except Exception as e:
            # 不带模型也要起来：换设备、换模型都得靠 API / Web 页面
            _resume_entry = None
            _log("startup", f"加载 {entry.name} 失败，先不带模型启动: {e}")
        else:
            await asyncio.to_thread(_realign, config.AUTO_EXPORT)
    watcher = asyncio.create_task(_serve_hours_watcher())
    yield
    watcher.cancel()
    _mgr.unload()


app = FastAPI(
    title="z2e — Zero to Endpoint",
    version="2.2.0",
    description="decoder-only 因果语言模型 / 多模态 VLM 服务，FP16 或量化权重，跑在 Intel iGPU / CPU 上。",
    lifespan=lifespan,
)


# ---------- 模型定义 ----------

# content 分段数组里图片段的占位符，_render_messages 会按全局顺序替换成
# openvino_genai 认识的 <ov_genai_image_i> 通用标签
_IMG_MARK = "\x00z2e_image\x00"


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    images: list[str] = Field(default_factory=list)  # 本消息里图片段的 url/data URI，按出现顺序
    tool_calls: list[dict[str, Any]] | None = None   # assistant 历史里的工具调用
    tool_call_id: str | None = None                  # tool 消息对应哪次调用

    @model_validator(mode="before")
    @classmethod
    def split_content(cls, data: Any) -> Any:
        # OpenAI 多模态格式：content 可以是分段数组。文本段拼接；图片段收进
        # images，并在文本里留占位符记住位置
        if not isinstance(data, dict) or not isinstance(data.get("content"), list):
            return data
        texts: list[str] = []
        images: list[str] = []
        for p in data["content"]:
            if not isinstance(p, dict):
                continue
            if p.get("type") == "text":
                texts.append(p.get("text", ""))
            elif p.get("type") in ("image_url", "input_image"):
                url = p.get("image_url") or p.get("url") or ""
                if isinstance(url, dict):
                    url = url.get("url", "")
                if url:
                    texts.append(_IMG_MARK)
                    images.append(url)
        return {**data, "content": "\n".join(texts), "images": images}

    @field_validator("content", mode="before")
    @classmethod
    def none_to_empty(cls, v: Any) -> Any:
        return "" if v is None else v


class ToolFunctionDef(BaseModel):
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None


class ToolDef(BaseModel):
    type: str = "function"
    function: ToolFunctionDef


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: str | None = Field(default=None, description="留空用当前模型；给了就切过去")
    messages: list[ChatMessage]
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    max_completion_tokens: int | None = Field(
        default=None, ge=1, le=32768, description="新版字段，优先于 max_tokens")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="0 走贪心")
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, description="不设=不限制；仅采样时生效")
    stop: str | list[str] | None = Field(default=None, description="停止序列，命中即停且不进输出")
    stream: bool = False
    stream_options: StreamOptions | None = None
    repetition_penalty: float = Field(default=1.05, gt=0.0)
    tools: list[ToolDef] | None = None
    tool_choice: str | dict[str, Any] | None = Field(
        default=None, description='"auto"（默认）/ "none" / "required" / {"function":{"name":...}}')

    @property
    def effective_max_tokens(self) -> int:
        return self.max_completion_tokens or self.max_tokens or 2048

    @property
    def tools_enabled(self) -> bool:
        return bool(self.tools) and self.tool_choice != "none"


class HealthResponse(BaseModel):
    status: str
    model: str | None
    multimodal: bool = False   # 当前模型是不是 VLM（能吃图片）
    device: str
    models_root: str
    available: list[str]
    load_seconds: float
    serve_hours: str = ""      # SERVE_HOURS 原样；空 = 全天服务
    serving: bool = True       # 当前是否在服务时段内
    admin_auth: bool = False   # /admin/* 是否要带 token


class LoadRequest(BaseModel):
    model: str = Field(description="目录名 / HF repo id")


class PullRequest(BaseModel):
    model: str = Field(description="HF repo id，例如 Qwen/Qwen3-8B")


# ---------- 内部工具 ----------

def _require_admin(authorization: str | None = Header(default=None)):
    if config.ADMIN_TOKEN and not hmac.compare_digest(
            (authorization or "").encode(), f"Bearer {config.ADMIN_TOKEN}".encode()):
        raise HTTPException(401, "需要 Authorization: Bearer $ADMIN_TOKEN")


def _acquire_gen_lock() -> None:
    """拿生成锁。排队满了或等超时给 503，不无限悬着。"""
    busy = HTTPException(503, "服务正忙，稍后重试", headers={"Retry-After": "5"})
    if not _queue_slots.acquire(blocking=False):
        raise busy
    try:
        if not _mgr.gen_lock.acquire(timeout=config.runtime.gen_wait_seconds):
            raise busy
    finally:
        _queue_slots.release()


@contextmanager
def _gen_slot() -> Iterator[None]:
    _acquire_gen_lock()
    try:
        yield
    finally:
        _mgr.gen_lock.release()


def _load(entry: modelmgr.ModelEntry) -> None:
    """调用方必须已持有 _mgr.gen_lock。已经是当前模型时是空操作。"""
    try:
        _mgr.load(entry)
    except Exception as e:
        _log("load", f"{entry.name} 加载失败: {e}")
        raise HTTPException(500, f"模型 {entry.name!r} 加载失败: {e}")


def _align(export: bool) -> str | None:
    """让当前模型和量化开关对齐，调用方必须已持有 _mgr.gen_lock。开关对应格式的
    那份导出过就换过去，装不上则装回原来的并抛出；没导出过且 export 为真就启动
    后台导出，导完由 _exporter.on_done 换，此时返回给用户看的说明。"""
    cur = _mgr.current
    if cur is None:
        return None
    want = modelmgr.preferred(cur)
    if want.path != cur.path:
        try:
            _mgr.load(want)
        except Exception:
            _mgr.load(cur)
            raise
        return None
    fmt = config.weight_format()
    if not export or not cur.source or cur.weight_format == fmt:
        return None
    if not modelmgr.Exporter.available():
        raise RuntimeError(f"{cur.name} 没有 {fmt} 版本，当前环境也没有导出依赖")
    # 这一档已经在导了就不用再起
    job = _exporter.job
    if not (_exporter.busy and job.target == str(modelmgr.dir_for(cur.source))):
        _exporter.start(cur.source)
    return f"正在导出 {cur.source} 的 {fmt} 版本，导完自动切换"


def _align_logged(export: bool) -> None:
    """没有用户在等结果的场合（启动、时段恢复、导出完成）用：对齐不了只记日志。"""
    try:
        if msg := _align(export):
            _log("quantize", msg)
    except Exception as e:
        _log("quantize", f"当前模型没法对齐量化开关: {e}")


def _realign(export: bool) -> None:
    with _mgr.gen_lock:
        _align_logged(export)


_exporter.on_done = lambda: _realign(False)


def _need(model_ref: str | None) -> modelmgr.ModelEntry:
    """解析并（必要时）切换到目标模型，返回当前条目。

    没导出但在允许列表里的模型，自动触发后台导出并回 503 + Retry-After——
    导出要几十分钟，不能让这个 HTTP 请求挂着等。
    """
    if not _serving_now():
        raise HTTPException(
            503, f"当前不在服务时段（{config.runtime.serve_hours}），模型已卸载",
            headers={"Retry-After": str(_seconds_until_open())},
        )
    if model_ref:
        entry = modelmgr.resolve(model_ref)
        if entry is None:
            _auto_pull_or_raise(model_ref)
        if not modelmgr.serve_allowed(entry):
            raise HTTPException(403, f"模型 {entry.name!r} 不在 MODEL_ALLOWLIST 里")
        _load(entry)
        return entry
    if _mgr.current is None:
        raise HTTPException(503, "还没有加载任何模型，先调 POST /admin/load 或在请求里给 model")
    return _mgr.current


def _auto_pull_or_raise(model_ref: str) -> None:
    """请求了一个没导出的模型：能自动导就启动后台导出，不能就说清楚为什么。"""
    avail = sorted(modelmgr.scan())
    if not modelmgr.pull_allowed(model_ref):
        raise HTTPException(
            404,
            f"模型 {model_ref!r} 没导出，也不在允许自动导出的列表里。已有: {avail or '无'}。"
            f"允许列表用 MODEL_ALLOWLIST 配置（逗号分隔，* 放开）",
        )
    if not modelmgr.Exporter.available():
        raise HTTPException(
            404,
            f"模型 {model_ref!r} 没导出，且当前镜像没有导出依赖（torch/optimum/nncf）。"
            f"已有: {avail or '无'}",
        )
    try:
        _exporter.start(model_ref)
    except RuntimeError as e:
        raise HTTPException(503, f"导出队列忙：{e}。进度 GET /admin/pull",
                            headers={"Retry-After": "120"})
    raise HTTPException(
        503,
        f"模型 {model_ref!r} 已开始后台导出（7B 约 30-60 分钟），"
        f"进度 GET /admin/pull，导完重试本请求即可",
        headers={"Retry-After": "120"},
    )


def _gen_config(req: ChatCompletionRequest):
    cfg = ov_genai.GenerationConfig()
    # prompt 在 _apply_template 里已经过了 chat template，别让 pipeline 再包一层
    # （新版 GenerationConfig 默认 apply_chat_template=True，VLMPipeline 尤其会踩）
    if hasattr(cfg, "apply_chat_template"):
        cfg.apply_chat_template = False
    cfg.max_new_tokens = req.effective_max_tokens
    cfg.repetition_penalty = req.repetition_penalty
    if req.stop:
        cfg.stop_strings = {req.stop} if isinstance(req.stop, str) else set(req.stop)
        cfg.include_stop_str_in_output = False
    cfg.do_sample = req.temperature > 0
    if cfg.do_sample:
        cfg.temperature = req.temperature
        cfg.top_p = req.top_p
        if req.top_k is not None:
            cfg.top_k = req.top_k
    return cfg


def _render_messages(req: ChatCompletionRequest) -> tuple[list[dict[str, str]], list[str]]:
    """OpenAI 消息 -> (chat template 能吃的纯文本消息, 全部图片 url 按出现顺序)。

    当前模型是 VLM 时，图片占位符替换成 <ov_genai_image_i> 通用标签（i 是整个
    请求里的全局序号，和返回的 url 列表一一对应），VLMPipeline 生成时会把标签
    换成对应图片的嵌入。纯文本模型则把图片段丢弃（Cline 这类客户端会给文本模型
    发截图，硬拒会把它们打断）。

    assistant 的 tool_calls 渲染回 <tool_call> 块，tool 结果包成 <tool_response>
    塞进 user 轮（多数 chat template 不认识 tool 角色），和注入 prompt 的格式对齐，
    模型看到的多轮工具轨迹才是自洽的。
    """
    vlm = _mgr.is_vlm
    msgs: list[dict[str, str]] = []
    image_urls: list[str] = []
    for m in req.messages:
        content = m.content
        if vlm:
            for url in m.images:
                content = content.replace(_IMG_MARK, f"<ov_genai_image_{len(image_urls)}>", 1)
                image_urls.append(url)
        else:
            content = content.replace(_IMG_MARK, "")
        if m.role == "assistant" and m.tool_calls:
            blocks = ([content] if content else []) + toolcall.render_calls(m.tool_calls)
            msgs.append({"role": "assistant", "content": "\n".join(blocks)})
        elif m.role == "tool":
            msgs.append({"role": "user", "content": toolcall.render_response(content)})
        else:
            msgs.append({"role": m.role, "content": content})
    if req.tools_enabled:
        sys_txt = toolcall.system_text(
            [t.model_dump(exclude_none=True) for t in req.tools or []], req.tool_choice)
        if msgs and msgs[0]["role"] == "system":
            msgs[0]["content"] += "\n\n" + sys_txt
        else:
            msgs.insert(0, {"role": "system", "content": sys_txt})
    return msgs, image_urls


# ---------- 图片输入 ----------

def _decode_image(url: str):
    """data: base64 或 http/https 的图片 -> ov.Tensor（HWC uint8 RGB）。

    pillow/numpy 只在真用到图片时才 import：纯文本路径不背这个依赖。
    """
    if url.startswith("data:"):
        try:
            raw = base64.b64decode(url.split(",", 1)[1], validate=False)
        except Exception:
            raise HTTPException(400, "图片 data URI 不是合法的 base64")
    elif url.startswith(("http://", "https://")):
        try:
            r = urllib.request.Request(url, headers={"User-Agent": "z2e"})
            with urllib.request.urlopen(r, timeout=config.IMAGE_FETCH_TIMEOUT) as resp:
                raw = resp.read(config.IMAGE_MAX_BYTES + 1)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(400, f"图片下载失败 {url!r}: {e}")
    else:
        raise HTTPException(400, f"不支持的图片来源 {url[:64]!r}，只认 data: base64 和 http/https")
    if len(raw) > config.IMAGE_MAX_BYTES:
        raise HTTPException(400, f"图片超过 {config.IMAGE_MAX_BYTES} 字节上限")
    try:
        import numpy as np
        import openvino as ov
        from PIL import Image
        pic = Image.open(io.BytesIO(raw)).convert("RGB")
        return ov.Tensor(np.array(pic))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"图片解码失败: {e}")


def _apply_template(messages: list[dict[str, str]]) -> str:
    try:
        return _mgr.pipe().get_tokenizer().apply_chat_template(messages, True)
    except Exception as e:
        _log("template", f"chat template 用不了（{e}），退化成拼接")
        return "\n".join(m["content"] for m in messages)


def _token_counts(res) -> tuple[int, int]:
    """(completion_tokens, prompt_tokens)"""
    pm = res.perf_metrics
    return pm.get_num_generated_tokens(), pm.get_num_input_tokens()


def _usage(n_out: int, n_in: int) -> dict[str, int]:
    return {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}


def _recover_gpu(e: BaseException) -> None:
    """GPU 层异常（CL_OUT_OF_RESOURCES 等）后 pipeline 处于坏状态，不重建的话
    后续请求会一直 500。调用方必须已持有 _mgr.gen_lock。"""
    if not (isinstance(e, RuntimeError) and ("[GPU]" in str(e) or "CL_" in str(e))):
        return
    _log("recover", f"GPU 异常，重建 pipeline: {e}")
    try:
        _mgr.reload()
    except Exception as le:
        _log("recover", f"重建失败，模型已卸载: {le}")


def _run_pipe(prompt: str, cfg, images: list, streamer=None):
    """返回 DecodedResults / VLMDecodedResults（都有 texts 和 perf_metrics）。"""
    kwargs: dict[str, Any] = {"generation_config": cfg}
    if images:
        kwargs["images"] = images
    if streamer is not None:
        kwargs["streamer"] = streamer
    # LLMPipeline 收 str 只回裸字符串，拿不到 token 统计；收 list 才回 DecodedResults
    return _mgr.pipe().generate(prompt if _mgr.is_vlm else [prompt], **kwargs)


def _generate(prompt: str, cfg, images: list) -> tuple[str, int, int]:
    """调用方必须已持有 _mgr.gen_lock。返回 (文本, completion_tokens, prompt_tokens)。"""
    try:
        res = _run_pipe(prompt, cfg, images)
    except RuntimeError as e:
        _recover_gpu(e)
        raise
    return res.texts[0], *_token_counts(res)


class _Stream:
    """在工作线程里跑流式 generate，分片经队列交给响应生成器。

    调用方必须已持有 _mgr.gen_lock，构造成功后锁归工作线程，generate 一结束
    （正常、出错、被 cancel() 叫停）就由它释放。锁不能挂在响应生成器的 finally 上：
    客户端断连后 Starlette 只是不再迭代它，并不会关它。
    """

    def __init__(self, prompt: str, cfg, images: list):
        self.completion_tokens = self.prompt_tokens = 0
        self._q: queue.Queue[str | None | BaseException] = queue.Queue()
        self._cancelled = threading.Event()
        threading.Thread(target=self._work, args=(prompt, cfg, images), daemon=True).start()

    def cancel(self) -> None:
        """叫停生成，在下一个 token 生效。"""
        self._cancelled.set()

    def _on_chunk(self, chunk: str):
        if self._cancelled.is_set():
            return _CANCEL
        self._q.put(chunk)
        return ov_genai.StreamingStatus.RUNNING

    def _work(self, prompt: str, cfg, images: list) -> None:
        try:
            res = _run_pipe(prompt, cfg, images, self._on_chunk)
            self.completion_tokens, self.prompt_tokens = _token_counts(res)
        except BaseException as e:
            _recover_gpu(e)
            self._q.put(e)
        finally:
            _mgr.gen_lock.release()
            self._q.put(None)

    def __iter__(self) -> Iterator[str]:
        while (item := self._q.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            yield item


class _StreamResponse(StreamingResponse):
    """响应结束时叫停生成——不管是发完了、客户端断连还是任务被取消。"""

    def __init__(self, content: Iterator[str], stream: _Stream):
        super().__init__(content, media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        self._stream = stream

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._stream.cancel()


# ---------- 端点 ----------

@app.get("/", include_in_schema=False)
async def web_index():
    return FileResponse(_WEB_INDEX, headers={"Cache-Control": "no-cache"})


# 不等生成锁的轻量端点都是 async：直接在事件循环里答，线程池被排队的生成请求
# 占满时探活也不受影响

@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    cur = _mgr.current
    serving = _serving_now()
    if cur is not None:
        status = "ok"
    elif not serving:
        status = "sleeping"    # 时段外主动卸载，不是故障
    else:
        status = "no-model"
    return HealthResponse(
        status=status,
        model=cur.name if cur else None,
        multimodal=_mgr.is_vlm,
        device=config.runtime.device,
        models_root=str(config.MODELS_ROOT),
        available=sorted(modelmgr.scan()),
        load_seconds=round(_mgr.load_seconds, 2),
        serve_hours=config.runtime.serve_hours,
        serving=serving,
        admin_auth=bool(config.ADMIN_TOKEN),
    )


@app.get("/v1/models", tags=["openai"])
async def list_models():
    return {"object": "list", "data": [e.as_openai() for e in modelmgr.scan().values()]}


@app.post("/admin/load", tags=["admin"], dependencies=[Depends(_require_admin)])
def load_model(req: LoadRequest):
    with _gen_slot():
        entry = _need(req.model)
    return {"loaded": entry.name, "device": config.runtime.device,
            "load_seconds": round(_mgr.load_seconds, 2)}


@app.post("/admin/pull", tags=["admin"], dependencies=[Depends(_require_admin)])
def pull_model(req: PullRequest):
    if not modelmgr.Exporter.available():
        raise HTTPException(501, "当前环境没有导出依赖（torch/optimum/nncf）")
    if not modelmgr.pull_allowed(req.model):
        raise HTTPException(
            403, f"模型 {req.model!r} 不在允许导出的列表里，用 MODEL_ALLOWLIST 配置")
    entry = modelmgr.resolve(req.model)
    if entry is not None and entry.weight_format in (None, config.weight_format()):
        return {"status": "done", "message": "已经导出过了"}
    try:
        job = _exporter.start(req.model)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"status": job.status, "model": job.model_id, "target": job.target,
            "hint": "7B 大约 30-60 分钟，GET /admin/pull 查进度"}


@app.get("/admin/pull", tags=["admin"], dependencies=[Depends(_require_admin)])
async def pull_status():
    job = _exporter.job
    if job is None:
        return {"status": "idle", "export_available": modelmgr.Exporter.available()}
    return {
        "status": job.status,
        "model": job.model_id,
        "target": job.target,
        "elapsed_seconds": round((job.finished or time.time()) - job.started, 1),
        # 只报结果（失败原因）；进度是运维信息，看容器日志（docker/podman logs）
        "message": job.message,
    }


def _settings_view() -> dict[str, Any]:
    return {
        "values": config.runtime.model_dump(),
        "overridden": sorted(config.overrides),
        "readonly": {
            "models_root": str(config.MODELS_ROOT),
            "weight_format": config.WEIGHT_FORMAT,
            "model_allowlist": os.environ.get("MODEL_ALLOWLIST", ""),
            "pullable": modelmgr.N305_SAFE_MODELS,
            "export_available": modelmgr.Exporter.available(),
        },
    }


@app.get("/admin/settings", tags=["admin"], dependencies=[Depends(_require_admin)])
async def get_settings():
    return _settings_view()


def _apply_settings(patch: dict[str, Any]) -> str | None:
    """返回要提示给用户的话（量化开关触发了后台导出时）。"""
    restore = {k: config.overrides.get(k) for k in patch}
    try:
        changed = config.update(patch)
    except ValidationError as e:
        raise HTTPException(422, "；".join(
            f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()))
    except OSError as e:
        raise HTTPException(500, f"设置写不进 {config.MODELS_ROOT}: {e}")
    if not changed & (config.PIPELINE_KEYS | {"quantize"}):
        return None
    with _gen_slot():
        entry = _mgr.current
        if entry is None:
            return None
        try:
            notice = _align(export=True) if "quantize" in changed else None
            # _align 换了模型的话，新 pipeline 已经是按新设置建的
            if changed & config.PIPELINE_KEYS and _mgr.current is entry:
                _mgr.reload()
        except Exception as e:
            _log("settings", f"新设置下 {entry.name} 没法生效，回滚: {e}")
            config.update(restore)
            try:
                _mgr.load(entry)
            except Exception as le:
                _log("settings", f"回滚后 {entry.name} 仍加载失败: {le}")
            raise HTTPException(400, f"新设置没法生效，已回滚: {e}")
    return notice


@app.put("/admin/settings", tags=["admin"], dependencies=[Depends(_require_admin)])
async def put_settings(patch: dict[str, Any]):
    """只传要改的项；值给 null 恢复成环境变量的值。改设备、线程数、前缀缓存
    会立刻重建当前模型的 pipeline；改量化开关会把当前模型换成对应权重格式的那份，
    没导出过就先在后台导出，此时返回里带 notice。"""
    notice = await asyncio.to_thread(_apply_settings, patch)
    _wake.set()
    return _settings_view() | ({"notice": notice} if notice else {})


def _prepare(req: ChatCompletionRequest) -> tuple[modelmgr.ModelEntry, str, list]:
    """调用方必须已持有 _mgr.gen_lock。返回 (模型, prompt, 图片张量)。"""
    entry = _need(req.model)
    msgs, image_urls = _render_messages(req)
    return entry, _apply_template(msgs), [_decode_image(u) for u in image_urls]


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/v1/chat/completions", tags=["openai"])
def chat_completions(req: ChatCompletionRequest):
    if not req.messages:
        raise HTTPException(400, "messages 不能为空")

    max_tokens = req.effective_max_tokens
    cfg = _gen_config(req)
    base = {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "created": int(time.time())}

    def finish_reason(tool_calls: list, n_out: int) -> str:
        if tool_calls:
            return "tool_calls"
        return "length" if n_out >= max_tokens else "stop"

    if not req.stream:
        with _gen_slot():
            entry, prompt, images = _prepare(req)
            out, n_out, n_in = _generate(prompt, cfg, images)
        tool_calls: list[dict[str, Any]] = []
        if req.tools_enabled:
            out, tool_calls = toolcall.parse(out)
        message: dict[str, Any] = {"role": "assistant", "content": out}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {
            **base,
            "object": "chat.completion",
            "model": entry.name,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": finish_reason(tool_calls, n_out)}],
            "usage": _usage(n_out, n_in),
        }

    # 流式：锁在这里拿，交给 _Stream 的工作线程去还
    _acquire_gen_lock()
    try:
        entry, prompt, images = _prepare(req)
        stream = _Stream(prompt, cfg, images)
    except BaseException:
        _mgr.gen_lock.release()
        raise

    include_usage = bool(req.stream_options and req.stream_options.include_usage)
    base |= {"object": "chat.completion.chunk", "model": entry.name}
    if include_usage:
        # 按 OpenAI 规范：开了 include_usage 后每个 chunk 带 usage: null，
        # 最后单发一个 choices 为空、usage 有值的 chunk
        base["usage"] = None

    def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
        return _sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    def sse() -> Iterator[str]:
        events = (toolcall.stream_events(iter(stream)) if req.tools_enabled
                  else (("content", p) for p in stream))
        yield chunk({"role": "assistant", "content": ""})
        tool_calls: list[dict[str, Any]] = []
        try:
            for kind, data in events:
                if kind == "content":
                    yield chunk({"content": data})
                else:
                    tool_calls = data
        except Exception as e:
            yield _sse({"error": {"message": str(e)}})
            yield "data: [DONE]\n\n"
            return
        if tool_calls:
            yield chunk({"tool_calls": [
                {"index": i, "id": c["id"], "type": "function", "function": c["function"]}
                for i, c in enumerate(tool_calls)
            ]})
        yield chunk({}, finish_reason(tool_calls, stream.completion_tokens))
        if include_usage:
            yield _sse({**base, "choices": [],
                        "usage": _usage(stream.completion_tokens, stream.prompt_tokens)})
        yield "data: [DONE]\n\n"

    return _StreamResponse(sse(), stream)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"),
                port=int(os.environ.get("PORT", "8000")))
