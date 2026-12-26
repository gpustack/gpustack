import asyncio
import shlex
from functools import lru_cache
from types import SimpleNamespace

import pytest
import yaml

from gpustack.policies.worker_filters.label_matching_filter import LabelMatchingFilter
from gpustack.schemas.model_sets import Catalog
from gpustack.schemas.models import ModelCreate
from gpustack.schemas.workers import GPUDeviceStatus
from gpustack.utils.compat_importlib import pkg_resources
from gpustack.utils.model_catalog import filter_specs_by_gpu


@lru_cache(maxsize=1)
def _specs():
    path = pkg_resources.files('gpustack.assets').joinpath(
        'model-catalog-modelscope.yaml'
    )
    catalog = Catalog.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')))
    return next(m.specs for m in catalog.model_sets if m.name == 'Qwen3.8-27B')


def _spec():
    return next(s for s in _specs() if s.mode == 'Hygon-BW1100-TP1')


@pytest.mark.parametrize('vendor', ['hygon', 'nvidia', 'amd', 'ascend'])
def test_bw1100_catalog_vendor_selection(vendor):
    matches = filter_specs_by_gpu([GPUDeviceStatus(vendor=vendor)], _specs())
    assert sum(s.mode == 'Hygon-BW1100-TP1' for s in matches) == (
        1 if vendor == 'hygon' else 0
    )


def test_bw1100_worker_selector_survives_model_creation_and_filters_workers():
    payload = _spec().model_dump(exclude={'mode', 'quantization', 'gpu_filters'})
    payload['name'] = 'qwen-bw1100'
    model = ModelCreate.model_validate(payload)
    assert model.worker_selector == {'accelerator': 'hygon-bw1100'}
    workers = [
        SimpleNamespace(labels={'accelerator': 'hygon-bw1100'}),
        SimpleNamespace(labels={'accelerator': 'hygon-bw1000'}),
        SimpleNamespace(labels={'accelerator': 'nvidia'}),
        SimpleNamespace(labels={}),
    ]
    matched, _ = asyncio.run(LabelMatchingFilter(model).filter(workers))
    assert matched == [workers[0]]


def test_bw1100_managed_command_and_single_device():
    spec = _spec()
    assert spec.backend == 'Custom'
    assert spec.source == 'model_scope'
    assert spec.model_scope_model_id == 'Qwen/Qwen3.8-27B'
    assert spec.quantization == 'BF16'
    assert spec.gpu_selector.gpus_per_replica == 1
    assert spec.distributed_inference_across_workers is False
    assert spec.image_name == (
        'nas.lvjianjin.cn:8500/yangkun/qwen38-27b@sha256:'
        'd0787ed0dd3502cc71c6a25f28d58742810a2b0a7c25b548357a88bbcde55615'
    )
    command = shlex.split(spec.run_command)
    assert command[:5] == [
        'numactl',
        '--cpunodebind=0',
        '--interleave=0,1,2,3,4,5,6,7',
        'sglang',
        'serve',
    ]
    assert command[command.index('--port') + 1] == '{{port}}'
    assert command[command.index('--model-path') + 1] == '{{model_path}}'
    assert command[command.index('--served-model-name') + 1] == '{{model_name}}'
    args = spec.backend_parameters
    assert args[args.index('--tp-size') + 1] == '1'
    assert args[args.index('--pp-size') + 1] == '1'
    assert args[
        args.index('--cuda-graph-bs') + 1 : args.index('--cuda-graph-bs') + 6
    ] == [
        '1',
        '2',
        '3',
        '4',
        '5',
    ]
    assert not any(
        a.startswith(('--port', '--model-path', '--served-model-name')) for a in args
    )
    assert 'HIP_VISIBLE_DEVICES' not in spec.env
    assert spec.env['PYTORCH_TUNABLEOP_FILENAME'] == (
        '/home/qwen38_27b/tuning/final_results.csv'
    )
    assert any(s.mode == 'Hygon-BW1000-TP2' for s in _specs())
