#!/usr/bin/env bash
# 把一个 HF 模型导出成 OpenVINO IR：QUANTIZE 关（默认）权重是 FP16，开则量化成
# WEIGHT_FORMAT（默认 INT4）。task 默认 auto，由 optimum 推断：decoder-only 出
# openvino_model.xml，多模态（qwen3_5 / qwen3_vl 这类 model_type 只注册了
# image-text-to-text 的）出 openvino_language_model.xml。
# 产物目录由 MODEL_ID 和权重格式派生：tencent/Hy-MT2-7B -> $MODELS_ROOT/Hy-MT2-7B-fp16-ov
# 一般不用手动调，容器 entrypoint 发现模型缺失会自动跑。
#
#   MODEL_ID=Qwen/Qwen3-8B QUANTIZE=1 bash export_int4.sh
set -euo pipefail

MODEL_ID="${MODEL_ID:-tencent/Hy-MT2-7B}"
MODELS_ROOT="${MODELS_ROOT:-/models}"
# 规则要和 config.weight_format() 保持一致，真值写法同 pydantic 的 bool
QUANTIZE="${QUANTIZE:-}"
case "${QUANTIZE,,}" in
  1|true|t|yes|y|on) WEIGHT_FORMAT="${WEIGHT_FORMAT:-int4}" ;;
  *) WEIGHT_FORMAT=fp16 ;;
esac
export HF_HOME="${HF_HOME:-$MODELS_ROOT/.hf}"
# 国内可以设 HF_ENDPOINT=https://hf-mirror.com
[ -n "${HF_ENDPOINT:-}" ] && echo "[export] 走镜像站 $HF_ENDPOINT"

# 目录名派生规则要和 modelmgr.dir_name_for() 保持一致
derive_out() {
  local base="${MODEL_ID%/}"
  base="${base##*/}"
  base="$(printf '%s' "$base" | tr -c 'A-Za-z0-9._-' '-')"
  printf '%s/%s-%s-ov' "$MODELS_ROOT" "$base" "$WEIGHT_FORMAT"
}
OUT="${OUT:-$(derive_out)}"

if [ -f "$OUT/openvino_model.xml" ] || [ -f "$OUT/openvino_language_model.xml" ]; then
  echo "[skip] $OUT 已存在"
  exit 0
fi

# 先导到临时目录再整体挪过去：中途被 kill 不会留下一个看着像成功的半成品
TMP="${OUT}.tmp"
rm -rf "$TMP"
mkdir -p "$(dirname "$OUT")"

QUANT_ARGS=(--weight-format "$WEIGHT_FORMAT")
if [ "$WEIGHT_FORMAT" = "int4" ]; then
  QUANT_ARGS+=(--group-size "${GROUP_SIZE:-128}" --ratio "${RATIO:-1.0}" --sym)
fi

# auto 按 HF 模型页的 pipeline 标签推断任务。标签和架构对不上时（decoder-only 的
# 翻译模型标成 translation）导出器会直接拒绝，这种情况改用 text-generation-with-past
TASK="${EXPORT_TASK:-}"
if [ -z "$TASK" ]; then
  TASK=auto
  if MODEL_ID="$MODEL_ID" python - >/dev/null 2>&1 <<'PY'
import json, os, sys
from huggingface_hub import hf_hub_download, model_info
import optimum.exporters.openvino  # noqa: F401  注册 OpenVINO 的导出配置
from optimum.exporters.tasks import TasksManager

mid = os.environ["MODEL_ID"]
with open(hf_hub_download(mid, "config.json")) as f:
    model_type = json.load(f)["model_type"]
tasks = TasksManager.get_supported_tasks_for_model_type(
    model_type, exporter="openvino", library_name="transformers")
tag = model_info(mid).pipeline_tag
sys.exit(0 if tag and "text-generation-with-past" in tasks
         and TasksManager.map_from_synonym(tag) not in tasks else 1)
PY
  then
    TASK=text-generation-with-past
  fi
fi

echo "[export] $MODEL_ID -> $OUT (--task $TASK ${QUANT_ARGS[*]})"
optimum-cli export openvino \
  --model "$MODEL_ID" \
  --task "$TASK" \
  "${QUANT_ARGS[@]}" \
  --trust-remote-code \
  "$TMP"

if [ ! -f "$TMP/openvino_model.xml" ] && [ ! -f "$TMP/openvino_language_model.xml" ]; then
  echo "[export] 产物里既没有 openvino_model.xml 也没有 openvino_language_model.xml" >&2
  exit 1
fi

# optimum-cli 导 VLM 时可能漏拷图像预处理配置（optimum-intel#1786 提到过），
# VLMPipeline 加载要用；缺了就从 HF 仓库补一份，补不到也不挡导出
if [ -f "$TMP/openvino_language_model.xml" ]; then
  MODEL_ID="$MODEL_ID" TMP="$TMP" python - <<'PY' || echo "[export] 预处理配置补拷失败（不致命）" >&2
import os, shutil
from huggingface_hub import hf_hub_download
for name in ("preprocessor_config.json", "processor_config.json", "chat_template.json"):
    dst = os.path.join(os.environ["TMP"], name)
    if os.path.exists(dst):
        continue
    try:
        shutil.copy(hf_hub_download(os.environ["MODEL_ID"], name), dst)
        print(f"[export] 补拷 {name}")
    except Exception:
        pass
PY
fi
printf '{"model_id": "%s", "weight_format": "%s"}\n' "$MODEL_ID" "$WEIGHT_FORMAT" > "$TMP/.z2e.json"
mv "$TMP" "$OUT"

echo "[done] -> $OUT"
du -sh "$OUT"
echo "[hint] HF 原始权重缓存在 $HF_HOME，确认没问题后可以删掉腾空间"
