#!/usr/bin/env bash
# 设了 MODEL_ID 时启动前确保模型就位：不在就自动导出（关掉用 AUTO_EXPORT=0）。
# 不设 MODEL_ID 则直接启动，模型由服务端按上次使用记录等规则选择。
set -euo pipefail

MODEL_ID="${MODEL_ID:-}"
MODELS_ROOT="${MODELS_ROOT:-/models}"
AUTO_EXPORT="${AUTO_EXPORT:-1}"

if [ -z "$MODEL_ID" ]; then
  exec "$@"
fi

exported() {
  [ -f "$1/openvino_model.xml" ] || [ -f "$1/openvino_language_model.xml" ]
}

if [ -n "${MODEL_DIR:-}" ]; then
  if exported "$MODEL_DIR"; then
    exec "$@"
  fi
else
  # 量化开关的两档各占一个目录，有任何一档就启动：用哪一档、缺的那档要不要补，
  # 由服务端按开关决定。目录名派生规则要和 modelmgr.dir_name_for() 保持一致
  _base="${MODEL_ID%/}"; _base="${_base##*/}"
  _base="$(printf '%s' "$_base" | tr -c 'A-Za-z0-9._-' '-')"
  for _fmt in fp16 "${WEIGHT_FORMAT:-int4}"; do
    if exported "$MODELS_ROOT/${_base}-${_fmt}-ov"; then
      exec "$@"
    fi
  done
fi

if [ "$AUTO_EXPORT" != "1" ]; then
  cat >&2 <<EOF
[entrypoint] 找不到模型: ${MODEL_DIR:-$MODELS_ROOT 下没有 $MODEL_ID 的导出物}
AUTO_EXPORT=0，不会自动导出。去掉这个变量，或手动跑:
    MODEL_ID=$MODEL_ID bash /app/export_int4.sh
EOF
  exit 1
fi
echo "[entrypoint] 模型不存在，开始导出 $MODEL_ID"
echo "[entrypoint] 7B 首次要下 ~15 GB 权重再导出，N305 上约 30-60 分钟；导完会自动继续启动"
OUT="${MODEL_DIR:-}" bash /app/export_int4.sh

exec "$@"
