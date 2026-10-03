#!/usr/bin/env bash
# 只在调用者明确指定 GPU 后启动；此脚本不会自动选择正在运行几何任务的 GPU 0。
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CAPTION_GPU:?先显式设置 CAPTION_GPU 为准备使用的单个 GPU 编号}"
if [[ ! "$CAPTION_GPU" =~ ^[0-7]$ ]]; then
  echo "CAPTION_GPU 必须是 0 到 7 的单个 GPU 编号" >&2
  exit 2
fi
# vLLM 0.11.2 的缓存淘汰可能使图片收发缓存失步；默认禁用，不改变图像输入。
caption_mm_cache_gb="${CAPTION_MM_PROCESSOR_CACHE_GB-0}"
if [[ ! "$caption_mm_cache_gb" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "CAPTION_MM_PROCESSOR_CACHE_GB 必须是非负十进制数，默认 0 表示关闭" >&2
  exit 2
fi
weights="${CAPTION_WEIGHTS:-$project/weights/Qwen3-VL-8B-Instruct/1610d9f98460d59272cd9963efdf92f0cd3c8dc9}"
caption_env="${CAPTION_ENV:-$project/.caption-venv}"
caption_cache="${CAPTION_CACHE_ROOT:-$project/.cache/caption}"
caption_tmp="${CAPTION_TMPDIR:-$caption_cache/tmp}"
# 新版部署可强制所有大文件与可写缓存都在节点本地盘；默认保持原启动行为。
if [[ "${CAPTION_LOCAL_ONLY:-0}" == "1" ]]; then
  "$caption_env/bin/python" - "${CAPTION_LOCAL_ROOT:-/mnt/data}" "$caption_env" "$weights" "$caption_cache" "$caption_tmp" <<'LOCALPY'
import re,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
for raw in sys.argv[2:]:
    path=Path(raw).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError('CAPTION_LOCAL_ONLY 要求环境、权重、缓存和临时目录都位于本地数据盘子目录')
    mounts=Path('/proc/self/mountinfo')
    if mounts.exists():
        matches=[]
        for line in mounts.read_text().splitlines():
            before,sep,after=line.partition(' - ')
            if not sep:
                continue
            point=Path(re.sub(r'\\([0-7]{3})',lambda m:chr(int(m.group(1),8)),before.split()[4]))
            if path == point or path.is_relative_to(point):
                matches.append((len(str(point)),after.split()[0]))
        fs=max(matches)[1] if matches else 'unknown'
        if fs in {'nfs','nfs4','cifs','smbfs','ceph','lustre','fuse.sshfs'}:
            raise ValueError('CAPTION_LOCAL_ONLY 拒绝网络文件系统')
LOCALPY
fi
"$caption_env/bin/python" - "$weights/download-manifest.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
manifest_path=Path(sys.argv[1]).resolve()
manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
assert manifest['status']=='verified', '模型下载尚未通过完整校验'
assert manifest['revision']=='1610d9f98460d59272cd9963efdf92f0cd3c8dc9'
files=manifest.get('verified_files')
assert files, '离线启动要求逐文件大小与SHA256清单'
for row in files:
    path=(manifest_path.parent/row['path']).resolve()
    assert path.is_relative_to(manifest_path.parent), '非法权重路径'
    assert path.is_file() and path.stat().st_size==row['size_bytes'], '权重文件缺失或大小错误'
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):
            digest.update(block)
    assert digest.hexdigest()==row['sha256'], '权重SHA256不匹配'
PY
export CUDA_VISIBLE_DEVICES="$CAPTION_GPU"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="$caption_cache/hf"
export XDG_CACHE_HOME="$caption_cache/xdg"
export XDG_CONFIG_HOME="$caption_cache/config"
export VLLM_CACHE_ROOT="$caption_cache/vllm"
export VLLM_CONFIG_ROOT="$caption_cache/vllm-config"
export TRITON_CACHE_DIR="$caption_cache/triton"
export TORCH_HOME="$caption_cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$caption_cache/torchinductor"
export TORCH_EXTENSIONS_DIR="$caption_cache/torch-extensions"
export CUDA_CACHE_PATH="$caption_cache/cuda"
export TMPDIR="$caption_tmp"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT" \
  "$TRITON_CACHE_DIR" "$TORCH_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
set -- serve "$weights" \
  --served-model-name Qwen/Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port "${CAPTION_PORT:-8000}" \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --gpu-memory-utilization "${CAPTION_GPU_MEMORY_UTILIZATION:-0.80}" \
  --max-model-len 32768 --max-num-seqs "${CAPTION_MAX_NUM_SEQS:-1}" \
  --limit-mm-per-prompt '{"image":64,"video":0}' \
  --mm-processor-kwargs '{"max_pixels":589824}'
# 旧环境变量会覆盖新参数；始终以本脚本的配置为准。
set -- "$@" --mm-processor-cache-gb "$caption_mm_cache_gb"
unset VLLM_MM_INPUT_CACHE_GIB
exec "$caption_env/bin/vllm" "$@"
