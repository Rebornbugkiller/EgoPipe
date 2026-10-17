#!/usr/bin/env bash
# 启动项目自己的 Ray。不会停止任何已有 Ray 集群或 GPU 进程。
set -euo pipefail
mode="${1:-head}"
: "${EGO_RAY_BIN:?请设置已核实的 Ray 可执行文件绝对路径}"
ray_bin="$EGO_RAY_BIN"
[[ "$ray_bin" == /* && -x "$ray_bin" ]] || { echo 'EGO_RAY_BIN 必须是可执行文件的绝对路径' >&2; exit 2; }
: "${EGO_NODE_IP:?请设置内网 EGO_NODE_IP}"
: "${EGO_GPU_IDS:?显式设置允许使用的物理 GPU 编号；CPU 测试设为 none}"
export CUDA_VISIBLE_DEVICES="$EGO_GPU_IDS"
if [[ "$EGO_GPU_IDS" == none ]]; then
  export CUDA_VISIBLE_DEVICES=""
  gpu_count=0
else
  IFS=',' read -r -a gpu_ids <<< "$EGO_GPU_IDS"
  gpu_count="${#gpu_ids[@]}"
fi
common=(--node-ip-address="$EGO_NODE_IP" --num-cpus="${EGO_CPUS:-8}" --num-gpus="$gpu_count" --object-store-memory="${EGO_OBJECT_STORE_BYTES:-2147483648}")
if [[ "$mode" == head ]]; then
  exec "$ray_bin" start --head --port="${EGO_RAY_PORT:-16379}" --include-dashboard=false \
    --temp-dir="${EGO_RAY_TMP:-/tmp/ego-ray}" "${common[@]}"
elif [[ "$mode" == worker ]]; then
  : "${EGO_RAY_ADDRESS:?设置 head 的内网 IP:端口}"
  exec "$ray_bin" start --address="$EGO_RAY_ADDRESS" "${common[@]}"
else
  echo '用法: start_ray.sh head|worker' >&2
  exit 2
fi
