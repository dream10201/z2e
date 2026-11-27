# Zero to Endpoint

一条命令，从零到一个能调的 OpenAI 兼容端点：自动下载模型、转成 OpenVINO IR
（可选量化成 INT4）、起好 HTTP 服务。基于 OpenVINO GenAI，面向 Intel iGPU / CPU 的边缘小机器
（主力目标是 i3-N305）。
启动时按「上次使用的模型 → `MODEL_DIR`/`MODEL_ID` → `MODEL_ALLOWLIST` 第一个 →
内置清单」的顺序选模型。

**支持范围**：
- decoder-only 因果语言模型（`LLMPipeline`）——Qwen / Llama / Mistral / Hunyuan / Seed-X 等
- 多模态 VLM（`VLMPipeline`）——Qwen-VL / Qwen3.5 这类按 image-text-to-text
  导出的架构，支持 OpenAI 多模态消息格式发图

**不支持 seq2seq 翻译模型**（NLLB、M2M100、Opus-MT、T5），导出阶段会直接失败。

镜像：`ghcr.io/dream10201/z2e:latest`，含 Intel iGPU 驱动、OpenVINO GenAI
运行时和模型导出工具链。

## 快速开始

```bash
git clone https://github.com/dream10201/z2e && cd z2e

# render 组 id 要和宿主机一致，否则容器里打不开 /dev/dri/renderD128
echo "RENDER_GID=$(stat -c %g /dev/dri/renderD128)" > .env

docker compose up -d api
docker compose logs -f            # 看导出进度
```

不用 compose：

```bash
docker run -d --name z2e --device /dev/dri \
  -p 8000:8000 -v /your/path/models:/models \
  -e MODEL_ID=Qwen/Qwen3-8B -e QUANTIZE=1 \
  ghcr.io/dream10201/z2e
```

`AUTO_EXPORT=0` 关闭自动导出，此时模型缺失会拒绝启动。

## Web 页面

浏览器打开 `http://localhost:8000/`：

- **翻译**：选语言和模型，流式出译文，`Ctrl + Enter` 提交。提示词模板、温度、
  最大输出 token 在「设置」里改，保存在浏览器本地。
- **模型**：查看状态、切换已导出的模型、导出新模型。
- **设置**：热改服务设置（见下文 `/admin/settings`）。设了 `ADMIN_TOKEN` 时在这里填令牌。

## 换模型

`MODEL_ID` 收 HF repo id，目录名由它和权重格式派生（`Qwen/Qwen3-8B` →
`Qwen3-8B-fp16-ov`，打开[量化](#量化)后是 `Qwen3-8B-int4-ov`）：

```bash
printf 'MODEL_ID=Qwen/Qwen3-8B\nQUANTIZE=1\n' >> .env
docker compose up -d api
```

多个模型共存在 `./models` 下，API 里按需切换（一次只驻留一个模型）：

```bash
curl localhost:8000/v1/models                      # 列出已导出的
curl localhost:8000/admin/load -H 'Content-Type: application/json' \
     -d '{"model": "Qwen/Qwen3-8B"}'               # 显式预热

# 或者直接在请求里指定，服务会自动切过去
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model": "Qwen3-8B-int4-ov", "messages": [{"role":"user","content":"你好"}]}'
```

`model` 字段认三种写法：目录名 `Qwen3-8B-int4-ov`、HF repo id `Qwen/Qwen3-8B`、裸名字 `Qwen3-8B`。
目录名固定指那一份导出物；后两种指量化开关对应的那一档，那一档没导出过就用已有的另一档。

**请求没导出的模型会自动触发导出**：只要它在允许列表里，服务就启动后台导出并回
503 + `Retry-After`，进度看 `GET /admin/pull`，导完重发请求即可。也可以显式触发：

```bash
curl localhost:8000/admin/pull -H 'Content-Type: application/json' \
     -d '{"model": "Qwen/Qwen3-8B"}'
curl localhost:8000/admin/pull                     # 查状态；进度在容器日志
```

**允许列表**：`MODEL_ALLOWLIST` 不设时，本地已导出的模型随便切，API 触发导出
只放行内置清单（见 `modelmgr.N305_SAFE_MODELS`）。设了就严格按列表来——切换和
导出都只认列表里的（逗号分隔 repo id，`*` 完全放开）。

## HTTP API

OpenAPI 文档在 `/docs`，schema 在 `/openapi.json`。

| 端点 | 作用 |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI 兼容对话，`stream=true` 走 SSE |
| `GET /v1/models` | 列出已导出的模型 |
| `GET /health` | 当前模型、设备、可用模型列表、加载耗时 |
| `POST /admin/load` | 显式预热/切换模型 |
| `POST /admin/pull` | 后台导出一个 HF 模型 |
| `GET /admin/pull` | 查导出状态 |
| `GET /admin/settings` | 查看可热改的设置 |
| `PUT /admin/settings` | 热改设置 |
| `GET /` | Web 页面 |

`/v1/chat/completions` 参数：`model`（可空，给了就运行时切换）、`messages`、
`max_completion_tokens` / `max_tokens`（前者优先，默认 2048、上限 32768）、
`temperature`（默认 0，走贪心）、`top_p`、`top_k`、`stop`（字符串或数组）、
`repetition_penalty`（默认 1.05）、`stream`、`stream_options.include_usage`、
`tools` / `tool_choice`。`finish_reason` 报 `length` / `stop` / `tool_calls`，
`usage` 带真实 token 数。`n>1`、`logprobs`、`response_format`、
`presence/frequency_penalty` 不支持，传了会被忽略。

```python
from openai import OpenAI
c = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
r = c.chat.completions.create(
    model="Qwen3-8B-int4-ov",
    messages=[{"role": "user", "content": "你好"}],
    stream=True,
)
for chunk in r:
    print(chunk.choices[0].delta.content or "", end="")
```

消息原样过模型自带的 chat template，服务不做 prompt 包装。content 分段数组和
`tool` 角色都能收。

**发图（VLM 模型）**：content 分段数组里的 `image_url` 按标准 OpenAI 格式收，
`data:` base64 和 `http/https` 都认，图片位置保留。当前模型是纯文本模型时图片段
丢弃、只留文本；当前模型是不是 VLM 看 `GET /health` 的 `multimodal` 字段。

```bash
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "这张图里有什么？"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,...."}}
  ]}]
}'
```

**工具调用（tools）**：标准 OpenAI 协议，`tool_choice` 支持 `"auto"` / `"none"` /
`"required"` / 指定函数。实现是文本层的：函数签名以 Hermes/Qwen 风格注入
system prompt，模型输出的 `<tool_call>{...}</tool_call>` 解析回标准格式。
前提是模型按这个格式训练过（Qwen、Hermes 系都是）。

**并发是串行的**：全局锁排队处理，排队超过 `GEN_WAIT_SECONDS`（默认 300）或
排队数超过 32 回 503 + `Retry-After`。流式请求的客户端中途断连会叫停生成、释放锁。

**热改设置**：`PUT /admin/settings` 只传要改的项，立即生效并存到
`$MODELS_ROOT/.z2e-settings.json`，优先于环境变量；值给 `null` 恢复成环境变量的值。
可改的项：`device`、`threads`、`prefix_caching`、`quantize`、`gen_wait_seconds`、`serve_hours`
（对应下表的 `OV_DEVICE`、`OV_THREADS`、`OV_PREFIX_CACHING`、`QUANTIZE`、`GEN_WAIT_SECONDS`、
`SERVE_HOURS`）。改前三项会重新加载当前模型，改 `quantize` 见[量化](#量化)；
新设置下模型装不上则回滚。

```bash
curl -X PUT localhost:8000/admin/settings -H 'Content-Type: application/json' \
     -d '{"serve_hours": "09:00-18:00", "threads": 6}'
```

**鉴权**：`/v1/*` 无鉴权；设了 `ADMIN_TOKEN` 后 `/admin/*` 要带
`Authorization: Bearer <token>`。不要直接暴露到公网。

## 环境变量

服务运行时：

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `MODEL_ID` | 空 | 固定启动时加载（缺失则先导出）的 HF repo id；不设则按上次使用的模型 → `MODEL_ALLOWLIST` 第一个 → 内置清单 |
| `MODEL_DIR` | 由 `MODEL_ID` 派生 | 直接指定模型目录，优先于 `MODEL_ID` |
| `MODELS_ROOT` | `/models` | 模型仓库根目录 |
| `OV_DEVICE` | `GPU` | 推理设备：`GPU` / `CPU` / `AUTO` |
| `OV_CACHE` | 空（compose 里是 `/models/.ovcache`） | GPU kernel 编译缓存目录 |
| `OV_THREADS` | `4` | CPU 推理线程数（只在 `OV_DEVICE=CPU` 时生效） |
| `OV_PREFIX_CACHING` | `0` | `1` 开前缀缓存（continuous-batching 后端，KV cache 常驻内存） |
| `QUANTIZE` | `0` | 量化开关：`1` 用量化成 `WEIGHT_FORMAT` 的权重，`0` 用 FP16，见[量化](#量化) |
| `GEN_WAIT_SECONDS` | `300` | 生成锁排队上限，超时回 503 + `Retry-After` |
| `SERVE_HOURS` | 空（全天服务） | 只在这个时段驻留模型（本地时间，`HH:MM-HH:MM`，支持跨零点）。时段外卸载模型，请求回 503，`/health` 返回 `sleeping` |
| `IMAGE_MAX_BYTES` | `20971520` | VLM 图片输入的单张大小上限（字节） |
| `IMAGE_FETCH_TIMEOUT` | `15` | 图片 URL 下载超时（秒） |
| `ADMIN_TOKEN` | 空（不鉴权） | 设置后 `/admin/*` 需要 `Authorization: Bearer <token>` |
| `MODEL_ALLOWLIST` | 空 | 限制能切换/自动导出的模型，逗号分隔 repo id，`*` 放开 |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | 直接 `python server.py` 时的监听地址 |

导出（entrypoint 自动导出、`/admin/pull`、手动 `export_int4.sh` 都认）：

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `AUTO_EXPORT` | `1` | 容器启动发现模型缺失时自动导出；`0` 则拒绝启动，启动时也不补导出量化开关对应的那一档 |
| `WEIGHT_FORMAT` | `int4` | 量化开关打开时的权重格式：`int4` / `int8` |
| `GROUP_SIZE` | `128` | INT4 量化分组大小 |
| `RATIO` | `1.0` | INT4 层占比，`0.8` 表示 20% 层留 INT8 |
| `EXPORT_TASK` | `auto` | optimum-cli 的导出 task，按模型架构自动推断 |
| `EXPORT_TIMEOUT` | `21600` | `/admin/pull` 后台导出的超时秒数 |
| `HF_HOME` | `$MODELS_ROOT/.hf` | HF 原始权重缓存目录 |
| `HF_ENDPOINT` | 空 | HF 镜像地址，如 `https://hf-mirror.com` |

compose 专用：`RENDER_GID`（宿主机 `stat -c %g /dev/dri/renderD128`）、
`API_PORT`（宿主机端口，默认 8000）。

## 量化

权重格式由量化开关决定，默认关。同一个模型的两档各占一个目录，可以并存：

| 开关 | 权重 | 目录名 |
| --- | --- | --- |
| 关 | FP16 | `<模型>-fp16-ov` |
| 开 | `WEIGHT_FORMAT`，默认 INT4 | `<模型>-<WEIGHT_FORMAT>-ov` |

开关用 `QUANTIZE` 给初值，在 Web「设置」页或 `PUT /admin/settings` 的 `quantize` 热改。
改开关时当前模型换成对应的那一档：导出过就直接换；没导出过就在后台导出（`GET /admin/pull`
查状态），期间原来那档继续服务，导完自动换。启动时也会这样对齐，`AUTO_EXPORT=0` 时
只换不导。只有 `export_int4.sh` 导出的模型能这样换。

打开时 `export_int4.sh` 用 data-free 的 INT4 对称量化：

```
--weight-format int4 --group-size 128 --ratio 1.0 --sym
```

输出质量不够时按此顺序放宽：`--ratio 0.8` → `--group-size 64` →
`--weight-format int8`。

## 验证 iGPU

```bash
docker run --rm --device /dev/dri --entrypoint clinfo \
  ghcr.io/dream10201/z2e -l
# Platform #0: Intel(R) OpenCL Graphics
#  `-- Device #0: Intel(R) UHD Graphics
```

## CI

`.github/workflows/build.yml` 在 push 到 `main` 或打 `v*` tag 时构建镜像并推到
GHCR，然后跑 `ci/smoke.sh`：驱动与运行时可用性检查、`ci/test_concurrency.py`
（并发切换模型时响应上报与实际一致、流式断连后释放锁、排队封顶）、`ci/test_api.py`
（假模型 + stub pipeline 的 API 冒烟）、`AUTO_EXPORT=0` 拒绝启动。

runner 上没有 iGPU，GPU 路径和实际 tok/s 要在真机上验证。
