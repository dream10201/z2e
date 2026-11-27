#!/usr/bin/env bash
# 装 Intel iGPU 用户态运行时（NEO OpenCL + Level Zero + IGC），构建镜像时跑。
# 默认跟 intel/compute-runtime 的最新 release；新驱动出问题时用
#   docker build --build-arg NEO_VER=26.27.39122.11 .
# 退回指定版本。
#
# IGC 不能单独取"最新"：intel-opencl-icd 的 Depends 把 IGC 锁死在某一个版本，
# 所以 IGC 版本从 NEO 的 deb 里读出来，GMM 则直接随 NEO release 附带。
set -euo pipefail

NEO_VER="${NEO_VER:-latest}"
GH=https://github.com
NEO_REPO=intel/compute-runtime
IGC_REPO=intel/intel-graphics-compiler

fetch() { curl -fsSL --retry 5 --retry-delay 3 --retry-all-errors "$@"; }

# 列出某个 release 的资产下载路径。特意不走 api.github.com：匿名限流 60 次/小时，
# CI runner 共享出口 IP，很容易撞上
assets() {
  fetch "$GH/$1/releases/expanded_assets/$2" \
    | grep -oE "/$1/releases/download/[^\"]+" | sort -u
}

download() {
  local path
  while read -r path; do
    echo "[gpu]   ${path##*/}"
    # 文件名里的 + 在 URL 里要转义；-O 落盘的名字跟着 URL，所以统一用 -o 写原名
    fetch -o "${path##*/}" "$GH${path//+/%2B}"
  done
}

if [ "$NEO_VER" = "latest" ]; then
  url="$(curl -fsSLI --retry 5 --retry-all-errors -o /dev/null -w '%{url_effective}' \
         "$GH/$NEO_REPO/releases/latest")"
  NEO_VER="${url##*/}"
fi
case "$NEO_VER" in
  [0-9]*.[0-9]*) ;;
  *) echo "[gpu] 解析不出 compute-runtime 版本：'$NEO_VER'" >&2; exit 1 ;;
esac

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"

echo "[gpu] compute-runtime $NEO_VER"
neo_assets="$(assets "$NEO_REPO" "$NEO_VER")"
grep -E '_amd64\.deb$|\.sum$' <<<"$neo_assets" | download
ls ./intel-opencl-icd_*.deb ./libze-intel-gpu1_*.deb ./libigdgmm*.deb >/dev/null \
  || { echo "[gpu] release $NEO_VER 的资产不齐（上游改包名了？）" >&2; exit 1; }
if ls ./*.sum >/dev/null 2>&1; then
  sha256sum -c --ignore-missing ./*.sum
else
  echo "[gpu] 这个 release 没带校验文件，跳过 sha256 校验" >&2
fi

# 形如 "intel-igc-opencl-2 (>= 2.43.9), intel-igc-opencl-2 (<< 2.43.9+~)"
IGC_VER="$(dpkg-deb -f ./intel-opencl-icd_*.deb Depends \
           | grep -oE 'intel-igc-opencl[-0-9]* \(>= [^)]+' | head -1 | awk '{print $NF}')"
[ -n "$IGC_VER" ] || { echo "[gpu] 从 intel-opencl-icd 的 Depends 里读不出 IGC 版本" >&2; exit 1; }

echo "[gpu] intel-graphics-compiler $IGC_VER"
igc_assets="$(assets "$IGC_REPO" "v$IGC_VER")"
# 只要 core / opencl 两个运行时包，-devel 不要
grep -E '/intel-igc-(core|opencl)(-[0-9]+)?_[^/]*_amd64\.deb$' <<<"$igc_assets" | download
ls ./intel-igc-core*.deb ./intel-igc-opencl*.deb >/dev/null \
  || { echo "[gpu] IGC v$IGC_VER 的资产不齐" >&2; exit 1; }

dpkg -i ./*.deb

# 不固定版本以后，构建日志是"这个镜像到底装了什么"的唯一记录
echo "[gpu] 已安装："
dpkg-query -W -f='[gpu]   ${Package} ${Version}\n' \
  'intel-igc-*' intel-opencl-icd intel-ocloc 'libze-intel-gpu*' 'libigdgmm*'
