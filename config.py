"""配置。环境变量给初值；RuntimeSettings 里的项可以经 /admin/settings 热改，
改过的项存在 $MODELS_ROOT/.z2e-settings.json，优先于环境变量。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", "/models"))
# 量化开关打开时用的权重格式
WEIGHT_FORMAT = os.environ.get("WEIGHT_FORMAT", "int4")
AUTO_EXPORT = os.environ.get("AUTO_EXPORT", "1") == "1"
DEFAULT_MODEL = os.environ.get("MODEL_DIR") or os.environ.get("MODEL_ID") or ""
OV_CACHE = os.environ.get("OV_CACHE") or None
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
IMAGE_MAX_BYTES = int(os.environ.get("IMAGE_MAX_BYTES", str(20 * 1024 * 1024)))
IMAGE_FETCH_TIMEOUT = float(os.environ.get("IMAGE_FETCH_TIMEOUT", "15"))
EXPORT_TIMEOUT = int(os.environ.get("EXPORT_TIMEOUT", "21600"))

_SETTINGS_FILE = MODELS_ROOT / ".z2e-settings.json"


def parse_serve_hours(spec: str) -> tuple[int, int] | None:
    """"HH:MM-HH:MM" -> (起, 止) 分钟数，支持跨零点；空返回 None（全天服务）。"""
    if not spec.strip():
        return None

    def minutes(s: str) -> int:
        h, _, m = s.strip().partition(":")
        v = int(h) * 60 + int(m or 0)
        if not 0 <= v < 24 * 60:
            raise ValueError
        return v

    try:
        a, _, b = spec.partition("-")
        start, end = minutes(a), minutes(b)
    except ValueError:
        raise ValueError(f"时段格式不对: {spec!r}，应为 HH:MM-HH:MM") from None
    if start == end:
        raise ValueError(f"时段起止相同: {spec!r}；全天服务请留空")
    return start, end


class RuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: str = Field(default="GPU", pattern=r"^[A-Za-z0-9][A-Za-z0-9.:,_-]*$",
                        description="推理设备：GPU / CPU / AUTO")
    threads: int = Field(default=4, ge=1, le=512, description="CPU 推理线程数")
    prefix_caching: bool = Field(default=False, description="前缀缓存（KV cache 常驻内存）")
    quantize: bool = Field(default=False, description="权重量化成 WEIGHT_FORMAT；关 = FP16")
    gen_wait_seconds: float = Field(default=300, gt=0, le=86400, description="排队上限（秒）")
    serve_hours: str = Field(default="", description="服务时段 HH:MM-HH:MM，空 = 全天")

    @field_validator("serve_hours")
    @classmethod
    def _check_serve_hours(cls, v: str) -> str:
        parse_serve_hours(v)
        return v.strip()

    @property
    def serve_window(self) -> tuple[int, int] | None:
        return parse_serve_hours(self.serve_hours)


_ENV_NAMES = {
    "device": "OV_DEVICE",
    "threads": "OV_THREADS",
    "prefix_caching": "OV_PREFIX_CACHING",
    "quantize": "QUANTIZE",
    "gen_wait_seconds": "GEN_WAIT_SECONDS",
    "serve_hours": "SERVE_HOURS",
}
# 改了要重建 pipeline 才生效的项
PIPELINE_KEYS = frozenset({"device", "threads", "prefix_caching"})


def _from_env() -> RuntimeSettings:
    raw = {k: os.environ[env] for k, env in _ENV_NAMES.items() if os.environ.get(env)}
    try:
        return RuntimeSettings(**raw)
    except ValidationError as e:
        bad = ", ".join(f"{_ENV_NAMES[str(err['loc'][0])]}: {err['msg']}" for err in e.errors())
        raise SystemExit(f"环境变量不合法 —— {bad}") from None


def _merge(overrides: dict[str, Any]) -> RuntimeSettings:
    return RuntimeSettings(**{**_defaults.model_dump(), **overrides})


def _load_overrides() -> dict[str, Any]:
    try:
        overrides = json.loads(_SETTINGS_FILE.read_text())
        _merge(overrides)
        return overrides
    except FileNotFoundError:
        return {}
    except Exception as e:
        print(f"[config] 忽略损坏的 {_SETTINGS_FILE}: {e}", file=sys.stderr)
        return {}


_defaults = _from_env()
overrides: dict[str, Any] = _load_overrides()
runtime: RuntimeSettings = _merge(overrides)


def weight_format() -> str:
    """量化开关当前对应的权重格式。export_int4.sh 里有同一条规则。"""
    return WEIGHT_FORMAT if runtime.quantize else "fp16"


def update(patch: dict[str, Any]) -> set[str]:
    """按 patch 改设置并落盘，值为 None 表示恢复成环境变量的值。
    返回实际变了的键；不合法抛 ValidationError，此时什么都不改。"""
    global overrides, runtime
    merged = {k: v for k, v in {**overrides, **patch}.items() if v is not None}
    new = _merge(merged)
    tmp = _SETTINGS_FILE.with_name(_SETTINGS_FILE.name + ".tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2))
    tmp.replace(_SETTINGS_FILE)
    old = runtime
    overrides, runtime = merged, new
    return {k for k in RuntimeSettings.model_fields if getattr(old, k) != getattr(new, k)}
