from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('prepare_node_local', Path(__file__).parents[1] / 'scripts/prepare_node_local.py')
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def fixture(tmp_path):
    old = tmp_path / 'old'
    assets = old / 'assets-v1'
    assets.mkdir(parents=True)
    (assets / 'source-manifest.json').write_text('{}')
    model = {'batch_size': 32, 'detector_batch_size': 1, 'cooperative_feed': True,
             'prefetch_frames': 1, 'max_concurrent_requests': 2, 'detection_threshold': .3,
             'rescale_factor': 2.0, 'max_projection_rmse_px': 25., 'model_revision': 'fixed'}
    for key in ('weights', 'detector_weights', 'model_config', 'mano_mean_params'):
        p = assets / key
        p.write_bytes(b'model')
        model[key] = str(p)
    for key in ('repo_path', 'mano_dir'):
        p = assets / key
        p.mkdir()
        model[key] = str(p)
    base = tmp_path / 'model.json'
    base.write_text(json.dumps(model))
    mp4 = old / 'mp4-v1/video.mp4'
    mp4.parent.mkdir()
    mp4.write_bytes(b'original video')
    request = {'video_path': str(mp4), 'video_sha256': module.digest(mp4), 'frame_start': 0, 'frame_end': 600,
               'timestamps_s': [i * 1001 / 60000 for i in range(600)],
               'calibration': {'camera': {'width': 1920, 'height': 1080, 'fx': 1600, 'fy': 1600, 'cx': 960, 'cy': 540}}}
    rp = tmp_path / 'request.json'
    rp.write_text(json.dumps(request))
    local = tmp_path / 'new'
    code = local / 'code-simple-local-v1'
    (code / 'src').mkdir(parents=True)
    (code / 'src/x.py').write_text('a=1\n')
    return base, assets, code, rp, local, local / 'config-simple-local-v1'


def test_prepare_freezes_both_concurrency_levels_and_local_environment(tmp_path):
    args = fixture(tmp_path)
    audit = {'status': 'verified', 'asset_manifest_sha256': module.digest(args[1] / 'source-manifest.json')}
    result = module.prepare(*args, audit)
    model = json.loads((args[-1] / 'wilor.json').read_text())
    bridge = json.loads((args[-1] / 'bridge.json').read_text())
    request = json.loads((args[-1] / 'request.json').read_text())
    assert result['status'] == 'verified' and result['gpu_inference_calls'] == 0
    assert model['prefetch_frames'] == 2 and model['double_buffer'] is True
    assert model['cooperative_feed'] is False and bridge['cooperative_feed'] is False
    assert model['max_concurrent_requests'] == bridge['max_concurrent_requests'] == 1
    assert model['crop_workers'] == 4 and model['detection_threshold'] == .3
    assert model['batch_size'] == 32 and model['detector_batch_size'] == 1
    assert bridge['argv'][bridge['argv'].index('--config') + 1] == str(args[-1] / 'wilor.json')
    assert bridge['runtime_dir'] == str(args[-2] / 'run-v1/benchmark/runtime')
    assert not (args[-2] / 'run-v1/benchmark').exists()
    for key in ('TMPDIR','XDG_CACHE_HOME','HF_HOME','TORCH_HOME','TORCH_EXTENSIONS_DIR','PYTHONPATH'):
        assert Path(bridge['env'][key]).is_dir()
    assert bridge['env']['CUDA_VISIBLE_DEVICES'] == '0'
    assert request == json.loads(args[3].read_text())
    with pytest.raises(FileExistsError):
        module.prepare(*args)


@pytest.mark.parametrize('change', ['feed_mode','bad_hash','few_frames','efs_weight','wrong_size'])
def test_prepare_rejects_override_or_wrong_input(tmp_path, change):
    args = fixture(tmp_path)
    model, request = json.loads(args[0].read_text()), json.loads(args[3].read_text())
    if change == 'feed_mode':
        request['feed_mode'] = 'candidate'
    elif change == 'bad_hash':
        request['video_sha256'] = 'bad'
    elif change == 'few_frames':
        request['timestamps_s'] = request['timestamps_s'][:599]
    elif change == 'efs_weight':
        model['weights'] = '/srv/shared/weights/x.pt'
    elif change == 'wrong_size':
        model['detector_fixed_size'] = 640
    args[0].write_text(json.dumps(model))
    args[3].write_text(json.dumps(request))
    with pytest.raises(ValueError):
        module.prepare(*args)
    assert not args[-1].exists()


def test_asset_verification_checks_bytes_without_copying_or_paths_in_result(tmp_path):
    asset = tmp_path / 'assets'
    asset.mkdir()
    (asset / 'weights').mkdir()
    file = asset / 'weights/model.pt'
    file.write_bytes(b'weight')
    manifest = {'assets': [{'target': 'weights','files':[{'path':'model.pt','size_bytes':6,'sha256':module.digest(file)}]}]}
    (asset / 'source-manifest.json').write_text(json.dumps(manifest))
    _, result = module.verify_assets(asset)
    assert result['asset_files_verified'] == 1 and result['asset_bytes_verified'] == 6
    assert str(tmp_path) not in json.dumps(result)
    file.write_bytes(b'alter!')
    with pytest.raises(ValueError, match='SHA256'):
        module.verify_assets(asset)


def test_prepared_config_is_accepted_by_actual_benchmark_validator(tmp_path, monkeypatch):
    import sys
    args = fixture(tmp_path)
    interpreter = args[1] / 'envs/wilor/bin/python'
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text('#!/usr/bin/python3\n')
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'scripts'))
    name = 'benchmark_node_local'
    sys.modules.pop(name, None)
    benchmark = __import__(name)
    module.prepare(*args)
    cfg = json.loads((args[-1] / 'bridge.json').read_text())

    def validator(path, *, resolve=True, must_exist=True):
        value = Path(path)
        value = value.resolve() if resolve else value.absolute()
        assert value.is_relative_to(tmp_path)
        if must_exist:
            assert value.exists()
        return value

    bridge, model = benchmark.validate_config(cfg, path_validator=validator)
    request = benchmark.validate_request(json.loads((args[-1] / 'request.json').read_text()), path_validator=validator)
    assert bridge['max_concurrent_requests'] == model['max_concurrent_requests'] == 1
    assert len(request['timestamps_s']) == 600
    assert not (args[-2] / 'run-v1/benchmark').exists()


def test_only_unchanged_original_prefix_of_vllm_runtime_log_can_be_excluded(tmp_path, monkeypatch):
    asset = tmp_path / 'assets'
    cache = asset / 'cache/vllm'
    cache.mkdir(parents=True)
    p = cache / 'usage.json'
    row = dict(vllm_version='1', log_time=1, context='test', model_architecture='model', gpu_count=1)
    content = (json.dumps({'uuid': 'old-heartbeat', 'log_time': 0}) + '\n' + json.dumps(row) + '\n').encode()
    p.write_bytes(content)
    manifest = {'assets': [{'target': 'cache/vllm', 'kind':'compiled-cache',
                           'files':[{'path':'usage.json','size_bytes':len(content),'sha256':module.digest(p)}]}]}
    (asset / 'source-manifest.json').write_text(json.dumps(manifest))
    identity = module.hashlib.sha256(b'cache/vllmusage.json').hexdigest()
    monkeypatch.setattr(module, 'APPEND_LOG_IDENTITIES', {identity: module.digest(p)})
    p.write_bytes(content + (json.dumps(row) + '\n').encode())
    _, report = module.verify_assets(asset)
    assert report['asset_files_verified'] == 0
    assert report['mutable_runtime_logs'][0]['original_prefix_matches']
    assert report['mutable_runtime_logs'][0]['reused_in_new_runtime'] is False
    p.write_bytes(content.replace(b'"log_time": 1', b'"log_time": 2') + content)
    with pytest.raises(ValueError):
        module.verify_assets(asset)


def test_script_permission_matches_wheel_declaration(tmp_path):
    import zipfile
    root = tmp_path / 'assets'
    (root / 'wheelhouses/core').mkdir(parents=True)
    (root / 'envs/core/lib/python3.10/site-packages').mkdir(parents=True)
    bindir = root / 'envs/core/bin'
    bindir.mkdir()
    script = bindir / 'helper'
    script.write_text('pass\n')
    script.chmod(0o644)
    wheel = root / 'wheelhouses/core/helper.whl'
    manifest = {'environments': [{'name':'core','wheelhouse':'wheelhouses/core'}]}
    for mode in (0o644, 0o755):
        with zipfile.ZipFile(wheel, 'w') as archive:
            item = zipfile.ZipInfo('helper.data/scripts/helper')
            item.external_attr = mode << 16
            archive.writestr(item, b'pass\n')
            archive.writestr('helper.dist-info/RECORD', 'helper.data/scripts/helper,sha256=unused,5\nhelper.dist-info/RECORD,,\n')
        if mode == 0o644:
            assert module.verify_installed(root, manifest)[0]['script_files_checked'] == 1
        else:
            with pytest.raises(ValueError, match='wheel'):
                module.verify_installed(root, manifest)


def test_numpy_hugepage_option_omitted_keeps_default_environment(tmp_path):
    args = fixture(tmp_path)
    report = module.prepare(*args)
    bridge = json.loads((args[-1] / 'bridge.json').read_text())
    assert 'NUMPY_MADVISE_HUGEPAGE' not in bridge['env']
    assert 'numpy_madvise_hugepage' not in report


@pytest.mark.parametrize('value', [0, 1])
def test_numpy_hugepage_option_only_changes_new_process_environment(tmp_path, value):
    args = fixture(tmp_path)
    module.prepare(*args)
    baseline_model = json.loads((args[-1] / 'wilor.json').read_text())
    baseline_request = json.loads((args[-1] / 'request.json').read_text())
    selected = (*args[:-1], args[-1].with_name(f'config-hugepage-{value}'))
    report = module.prepare(*selected, numpy_madvise_hugepage=value)
    bridge = json.loads((selected[-1] / 'bridge.json').read_text())
    preflight = json.loads((selected[-1] / 'preflight.json').read_text())
    assert bridge['env']['NUMPY_MADVISE_HUGEPAGE'] == str(value)
    assert preflight['numpy_madvise_hugepage'] == report['numpy_madvise_hugepage'] == str(value)
    assert json.loads((selected[-1] / 'wilor.json').read_text()) == baseline_model
    assert json.loads((selected[-1] / 'request.json').read_text()) == baseline_request
    assert 'NUMPY_MADVISE_HUGEPAGE' not in baseline_model
    assert 'numpy_madvise_hugepage' not in baseline_model


@pytest.mark.parametrize('value', [-1, 2, True, False, '0', '1', 0.0, 1.0])
def test_numpy_hugepage_option_rejects_invalid_type_before_creating_config(tmp_path, value):
    args = fixture(tmp_path)
    with pytest.raises(ValueError, match='numpy_madvise_hugepage'):
        module.prepare(*args, numpy_madvise_hugepage=value)
    assert not args[-1].exists()
