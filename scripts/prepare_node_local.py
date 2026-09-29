#!/usr/bin/env python3
"""复用节点本地资产，CPU 核验后冻结 WiLoR 单上下文配置；不调用 GPU。"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def below(path, root):
    path, root = Path(path), Path(root).resolve()
    if not path.resolve().is_relative_to(root):
        raise ValueError('运行路径不在指定节点本地目录')
    return path


def tree_digest(root):
    """代码内容身份不包含部署绝对路径、mtime 和解释器缓存。"""
    rows = [(str(p.relative_to(root)), digest(p)) for p in sorted(root.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'
            and p.name != 'CODE-MANIFEST.json']
    if not rows:
        raise ValueError('代码目录为空')
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def cpu_environment(assets, runtime, code=None):
    cache = runtime / 'cache'
    values = {'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': '-1',
              'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
              'NUMEXPR_NUM_THREADS': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
              'YOLO_AUTOINSTALL': 'False', 'VLLM_NO_USAGE_STATS': '1', 'DO_NOT_TRACK': '1', 'TMPDIR': str(runtime / 'tmp'),
              'YOLO_CONFIG_DIR': str(runtime / 'yolo'), 'MPLCONFIGDIR': str(runtime / 'mpl'),
              'TORCH_HOME': str(cache / 'torch'), 'TORCH_EXTENSIONS_DIR': str(cache / 'torch-extensions'),
              'TORCHINDUCTOR_CACHE_DIR': str(cache / 'torchinductor'), 'TRITON_CACHE_DIR': str(cache / 'triton'),
              'CUDA_CACHE_PATH': str(cache / 'cuda'), 'XDG_CACHE_HOME': str(cache / 'xdg'),
              'HF_HOME': str(cache / 'hf'), 'PIP_CACHE_DIR': str(cache / 'pip')}
    if code:
        values['PYTHONPATH'] = str(code / 'src')
    for key, value in values.items():
        if key.endswith(('_DIR', '_HOME', '_PATH')) or key in {'TMPDIR', 'HF_HOME'}:
            if key != 'PYTHONPATH':
                Path(value).mkdir(parents=True, exist_ok=True)
    return values


APPEND_LOG_IDENTITIES = {
    '786a49e32ce4c8f9eae53ebdd6c976dc58c6ec9348cef09fb2f5e0f506502cef':
        'f85f631dc18d59e8a130a706bdba1a9cd39b9b2747baffa883ce78a269f9a3eb',
}


def verify_assets(assets):
    """清单只在服务器内读；调用方仅得到无源路径的聚合。"""
    manifest = json.loads((assets / 'source-manifest.json').read_text())
    count = size = 0
    mutable_logs = []
    for spec in manifest['assets']:
        target = below(assets / spec['target'], assets)
        for item in spec['files']:
            path = below(target / item['path'] if target.is_dir() else target, assets)
            if path.is_symlink() or not path.is_file():
                raise ValueError('本地资产类型不匹配')
            if path.stat().st_size != item['size_bytes']:
                # 上次 vLLM 运行只会向其使用日志追加记录；不放宽权重/源码/二进制。
                payload = path.read_bytes() if path.suffix == '.json' and path.stat().st_size < 1 << 20 else b''
                original_prefix_matches = hashlib.sha256(payload[:item['size_bytes']]).hexdigest() == item['sha256']
                try:
                    rows = [json.loads(line) for line in payload[item['size_bytes']:].splitlines()]
                except (ValueError, UnicodeError):
                    rows = []
                usage_log = bool(rows) and all(isinstance(row, dict) and
                    {'vllm_version', 'log_time', 'context', 'model_architecture', 'gpu_count'} <= set(row) for row in rows)
                record_id = hashlib.sha256((spec['target'] + item['path']).encode()).hexdigest()
                if not (APPEND_LOG_IDENTITIES.get(record_id) == item['sha256']
                        and spec.get('kind') == 'compiled-cache' and Path(spec['target']).parts[0] == 'cache'
                        and original_prefix_matches and usage_log):
                    raise ValueError('本地资产大小改变且不是审核过的追加运行日志')
                mutable_logs.append({'kind': 'vllm_usage_json_lines', 'appended_record_count': len(rows),
                    'frozen_bytes': item['size_bytes'], 'actual_bytes': len(payload),
                    'frozen_prefix_sha256': item['sha256'], 'actual_sha256': hashlib.sha256(payload).hexdigest(),
                    'original_prefix_matches': True, 'reused_in_new_runtime': False})
                continue
            if digest(path) != item['sha256']:
                raise ValueError('本地资产 SHA256 不匹配')
            count += 1
            size += item['size_bytes']
    return manifest, {'asset_manifest_sha256': digest(assets / 'source-manifest.json'),
                      'asset_files_verified': count, 'asset_bytes_verified': size,
                      'mutable_runtime_logs': mutable_logs}


def verify_installed(assets, manifest):
    """重新检查安装文件对冻结 wheel 的内容和执行位；不修补旧环境。"""
    results = []
    for spec in manifest['environments']:
        prefix = assets / 'envs' / spec['name']
        sites = list(prefix.glob('lib/python*/site-packages'))
        if len(sites) != 1:
            raise ValueError('site-packages 不唯一')
        count = scripts = executable = 0
        for wheel in sorted((assets / spec['wheelhouse']).glob('*.whl')):
            with zipfile.ZipFile(wheel) as archive:
                records = [x for x in archive.namelist() if x.count('/') == 1 and x.endswith('.dist-info/RECORD')]
                if len(records) != 1:
                    raise ValueError('wheel RECORD 不唯一')
                for name, encoded, size in csv.reader(io.StringIO(archive.read(records[0]).decode())):
                    if name == records[0]:
                        continue
                    rel = Path(name)
                    if rel.is_absolute() or '..' in rel.parts:
                        raise ValueError('wheel 路径越界')
                    if rel.parts[0].endswith('.data'):
                        if rel.parts[1] == 'scripts':
                            scripts += 1
                            # pip 重写脚本 shebang，内容已在部署审计中分列。
                            target = prefix / 'bin' / Path(*rel.parts[2:])
                            declared_executable = bool((archive.getinfo(name).external_attr >> 16) & 0o111)
                            if not target.is_file() or (declared_executable and not os.access(target, os.X_OK)):
                                raise ValueError('环境脚本不存在或缺少wheel声明的执行权限')
                            continue
                        if rel.parts[1] != 'data':
                            raise ValueError('不支持的 wheel 安装布局')
                        target = prefix / Path(*rel.parts[2:])
                    else:
                        target = sites[0] / rel
                    below(target, prefix)
                    if not target.is_file() or target.stat().st_size != int(size):
                        raise ValueError('安装文件大小与 wheel 不符')
                    algorithm, encoded_hash = encoded.split('=', 1)
                    if algorithm != 'sha256':
                        raise ValueError('只支持 SHA256 RECORD')
                    actual = base64.urlsafe_b64encode(bytes.fromhex(digest(target))).decode().rstrip('=')
                    if actual != encoded_hash:
                        raise ValueError('安装文件与冻结 wheel 内容不符')
                    member = archive.getinfo(name)
                    if (member.external_attr >> 16) & 0o111:
                        executable += 1
                        if not os.access(target, os.X_OK):
                            raise ValueError('已安装原生文件缺少冻结 wheel 声明的执行权限')
                    count += 1
        results.append({'name': spec['name'], 'installed_files_verified': count,
                        'script_files_checked': scripts, 'executable_files_checked': executable})
    return results


IMPORT_PROBE = '''import importlib,json,sys,pathlib
root=pathlib.Path(sys.argv[1]); name=sys.argv[2]; code=sys.argv[3]
sys.path[:0]=[code]+[str(root/'third_party'/r) for r in ('WiLoR','GeoCalib','DROID-SLAM','DROID-SLAM/droid_slam')]
modules=json.loads(sys.argv[4]); found={}
for module in modules:
    loaded=importlib.import_module(module)
    path=getattr(loaded,'__file__',None)
    if path is None or not pathlib.Path(path).resolve().is_relative_to(root):
        if not (module=='ego_pipeline' and path and pathlib.Path(path).resolve().is_relative_to(pathlib.Path(code))):
            raise RuntimeError('import 路径不是节点本地环境或代码')
    found[module]=str(pathlib.Path(path).resolve())
if pathlib.Path(sys.prefix).resolve()!=root/'envs'/name:
    raise RuntimeError('Python prefix 没有指向节点本地环境')
print('NODE_LOCAL_PROBE='+json.dumps({'prefix':sys.prefix,'executable':sys.executable,'imports':found}))
'''


def audit(assets, local_root, code=None, runner=subprocess.run):
    started = time.monotonic()
    manifest, report = verify_assets(assets)
    report['environments'] = verify_installed(assets, manifest)
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env.pop('VIRTUAL_ENV', None)
    env.update(cpu_environment(assets, local_root / 'cpu-preflight', code))
    probes = []
    for spec in manifest['environments']:
        modules = list(spec['smoke_imports'])
        if spec['name'] == 'wilor':
            modules += ['wilor.configs', 'wilor.datasets.vitdet_dataset', 'geocalib']
        if spec['name'] == 'droid':
            modules += ['droid_net']
        if code:
            modules += ['ego_pipeline']
        result = runner([str(assets / 'envs' / spec['name'] / 'bin/python'), '-c', IMPORT_PROBE,
                         str(assets), spec['name'], str(code / 'src') if code else '', json.dumps(modules)],
                        cwd=str(assets), env=env, capture_output=True, text=True, timeout=120, check=True)
        lines = [line for line in result.stdout.splitlines() if line.startswith('NODE_LOCAL_PROBE=')]
        if len(lines) != 1:
            raise ValueError('CPU import 核验返回格式不正确')
        probe = json.loads(lines[0].split('=', 1)[1])
        probes.append({'name': spec['name'], **probe})
    report.update(status='verified', gpu_inference_calls=0, environment_probes=probes,
                  wall_seconds=time.monotonic() - started, free_bytes=shutil.disk_usage(local_root).free)
    if Path('/proc/mounts').is_file():
        mounts = [line.split() for line in Path('/proc/mounts').read_text().splitlines()]
        matches = [row for row in mounts if str(local_root.resolve()).startswith(row[1].rstrip('/') + '/')]
        mount = max(matches, key=lambda row: len(row[1]))
        if mount[2] in {'nfs', 'nfs4', 'cifs', 'smb3', 'fuse.s3fs', 'fuse.efs'}:
            raise ValueError('本地运行根目录实际位于网络文件系统')
        report['mount'] = {'mountpoint': mount[1], 'fstype': mount[2]}
    return report


def prepare(base_model, assets, code, request_path, local_root, destination, audit_report=None, *,
            numpy_madvise_hugepage=None):
    # NumPy 在新进程导入时读取该变量；这里仅冻结环境，不改当前解释器或模型数值配置。
    if numpy_madvise_hugepage is not None and (type(numpy_madvise_hugepage) is not int
                                              or numpy_madvise_hugepage not in (0, 1)):
        raise ValueError('numpy_madvise_hugepage 必须是整数 0 或 1，或省略')
    began = time.monotonic()
    assets, code, local_root, destination = map(lambda p: Path(p).resolve(), (assets, code, local_root, destination))
    below(code, local_root)
    below(destination, local_root)
    model = json.loads(Path(base_model).read_text())
    if model.get('batch_size', 32) != 32 or model.get('detector_batch_size', 1) != 1:
        raise ValueError('基线必须使用手重建 batch32 和逐帧检测')
    if model.get('detector_fixed_size') is not None:
        raise ValueError('不沿用检测固定尺寸实验配置')
    for key in ('weights', 'detector_weights', 'model_config', 'mano_dir', 'mano_mean_params', 'repo_path'):
        if key in model:
            path = below(model[key], assets)
            if not path.exists():
                raise ValueError('模型本地路径不存在')
    for key in ('gpu_lock_path', 'load_gate_dir'):
        if key in model:
            model[key] = str(local_root / 'runtime-env-v1' / key)
    model.update(cooperative_feed=False, max_concurrent_requests=1, crop_workers=4, prefetch_frames=2,
                 double_buffer=True, batch_size=32, detector_batch_size=1)
    request = json.loads(Path(request_path).read_text())
    if not isinstance(request, dict) or 'feed_mode' in request:
        raise ValueError('本轮请求必须是对象且禁止 feed_mode 覆盖配置')
    times = request.get('timestamps_s', [])
    if len(times) != 600 or request.get('frame_end') != request.get('frame_start', 0) + 600:
        raise ValueError('本轮请求必须恰好 600 帧')
    if not all(isinstance(t, (int, float)) and abs(t) < float('inf') for t in times) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('必须保留有限严格递增的原始 PTS')
    camera = request.get('calibration', {}).get('camera', {})
    if camera.get('width') != 1920 or camera.get('height') != 1080 or not {'fx','fy','cx','cy'} <= set(camera):
        raise ValueError('必须使用 1080p 和审核固定内参')
    video = Path(request['video_path']).resolve()
    # 复用上一轮本地内容寻址 MP4 缓存，不能指向 EFS。
    below(video, assets.parent / 'mp4-v1')
    input_hash = digest(video)
    if input_hash != request.get('video_sha256'):
        raise ValueError('固定 MP4 内容 SHA256 不一致')
    runtime = local_root / 'run-v1' / 'benchmark' / 'runtime'
    env = cpu_environment(assets, local_root / 'runtime-env-v1', code)
    env['CUDA_VISIBLE_DEVICES'] = '0'
    if numpy_madvise_hugepage is not None:
        env['NUMPY_MADVISE_HUGEPAGE'] = str(numpy_madvise_hugepage)
    bridge = {**model, 'argv': [str(assets / 'envs/wilor/bin/python'), '-m', 'ego_pipeline.backends.bridge',
              '--backend', 'wilor', '--config', str(destination / 'wilor.json'),
              '--request', '{request}', '--response', '{response}'], 'cwd': str(assets), 'env': env,
              'runtime_dir': str(runtime), 'startup_timeout_s': 180, 'timeout_s': 180,
              'max_concurrent_requests': 1, 'cooperative_feed': False}
    if destination.exists():
        raise FileExistsError('配置目录已存在，禁止覆盖冻结配置')
    destination.mkdir(parents=True)
    write_json(destination / 'wilor.json', model)
    write_json(destination / 'bridge.json', bridge)
    write_json(destination / 'request.json', request)
    report = {'status': 'verified' if audit_report and audit_report.get('status') == 'verified' else 'prepared',
              'gpu_inference_calls': 0, 'code_manifest_sha256': tree_digest(code),
              'model_config_sha256': digest(destination / 'wilor.json'),
              'bridge_config_sha256': digest(destination / 'bridge.json'), 'input_sha256': input_hash,
              'asset_manifest_sha256': digest(assets / 'source-manifest.json'),
              'request_sha256': digest(destination / 'request.json'), 'frames': 600,
              'cpu_budget': 64, 'cooperative_feed': False, 'max_concurrent_requests': 1,
              'wall_seconds': time.monotonic() - began}
    if numpy_madvise_hugepage is not None:
        report['numpy_madvise_hugepage'] = str(numpy_madvise_hugepage)
    if audit_report:
        if report['asset_manifest_sha256'] != audit_report['asset_manifest_sha256']:
            raise ValueError('核验后资产清单发生变化')
        report['asset_audit'] = audit_report
    write_json(destination / 'preflight.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--local-root', type=Path, required=True)
    parser.add_argument('--code-root', type=Path)
    parser.add_argument('--audit-assets', action='store_true')
    parser.add_argument('--audit-output', type=Path)
    parser.add_argument('--audit-report', type=Path)
    parser.add_argument('--base-model', type=Path)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--numpy-madvise-hugepage', type=int, choices=(0, 1),
                        help='仅冻结新模型进程的 NumPy 大页建议；必须在 NumPy 导入前生效，默认不设置')
    args = parser.parse_args()
    args.local_root.mkdir(parents=True, exist_ok=True)
    if args.audit_assets:
        if args.numpy_madvise_hugepage is not None:
            parser.error('--numpy-madvise-hugepage 仅用于准备配置，不能与 --audit-assets 同用')
        report = audit(args.assets, args.local_root, args.code_root)
        if not args.audit_output:
            parser.error('--audit-assets 需要 --audit-output')
        write_json(args.audit_output, report)
    else:
        if not all((args.base_model, args.code_root, args.request, args.destination)):
            parser.error('准备配置需要 --base-model/--code-root/--request/--destination')
        prior = json.loads(args.audit_report.read_text()) if args.audit_report else None
        report = prepare(args.base_model, args.assets, args.code_root, args.request, args.local_root, args.destination, prior,
                         numpy_madvise_hugepage=args.numpy_madvise_hugepage)
    # 私有配置、原请求和逐路径报告只保存在服务器。
    safe = {key: value for key, value in report.items() if key not in {'asset_audit', 'environment_probes'}}
    print(json.dumps(safe, sort_keys=True))


if __name__ == '__main__':
    main()
