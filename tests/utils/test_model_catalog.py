import pytest

from gpustack.schemas.gpu_filters import GPUFilters
from gpustack.schemas.model_sets import ModelSpec
from gpustack.schemas.workers import GPUDeviceStatus
from gpustack.utils.model_catalog import filter_specs_by_gpu


@pytest.mark.parametrize(
    'capability,variants,expected',
    [
        ('gfx928', 'gfx928', True),
        ('gfx936', ['gfx928', 'gfx936', 'gfx938'], True),
        ('gfx938', ['gfx928', 'gfx936', 'gfx938'], True),
        ('GFX936', 'gfx936', True),
        ('gfx936', 'GFX936', True),
        (' gfx936 ', 'gfx936', True),
        ('gfx936', ' GFX936 ', True),
        ('gfx936', 'gfx928', False),
        (None, 'gfx936', False),
        ('', 'gfx936', False),
        ('   ', 'gfx936', False),
    ],
)
def test_hygon_catalog_variants(capability, variants, expected):
    gpu = GPUDeviceStatus(vendor='hygon', compute_capability=capability)
    spec = ModelSpec(
        source='model_scope',
        model_scope_model_id='Qwen/Qwen3-0.6B',
        gpu_filters=GPUFilters(vendor='hygon', vendor_variant=variants),
    )

    assert filter_specs_by_gpu([gpu], [spec]) == ([spec] if expected else [])


@pytest.mark.parametrize(
    'gpus,filters',
    [
        (
            [
                GPUDeviceStatus(vendor='hygon', compute_capability='gfx928'),
                GPUDeviceStatus(vendor='amd', compute_capability='gfx936'),
            ],
            GPUFilters(vendor='hygon', vendor_variant='gfx936'),
        ),
        (
            [
                GPUDeviceStatus(vendor='nvidia', compute_capability='7.0'),
                GPUDeviceStatus(vendor='amd', compute_capability='9.0'),
            ],
            GPUFilters(vendor='nvidia', compute_capability='>=8.0'),
        ),
        (
            [
                GPUDeviceStatus(vendor='nvidia', compute_capability='9.0'),
                GPUDeviceStatus(vendor='ascend', arch_family='Ascend910B2'),
            ],
            GPUFilters(vendor='nvidia', vendor_variant='910b'),
        ),
    ],
)
def test_catalog_filter_requires_one_matching_gpu(gpus, filters):
    spec = ModelSpec(
        source='model_scope',
        model_scope_model_id='Qwen/Qwen3-0.6B',
        gpu_filters=filters,
    )

    assert filter_specs_by_gpu(gpus, [spec]) == []


@pytest.mark.parametrize('filters', [None, GPUFilters()])
def test_unfiltered_catalog_spec_needs_no_gpu(filters):
    spec = ModelSpec(
        source='model_scope',
        model_scope_model_id='Qwen/Qwen3-0.6B',
        gpu_filters=filters,
    )

    assert filter_specs_by_gpu([], [spec]) == [spec]


def test_hygon_catalog_uses_first_matching_spec_for_each_mode():
    gpus = [GPUDeviceStatus(vendor='hygon', compute_capability='gfx936')]
    specs = [
        ModelSpec(
            source='model_scope',
            model_scope_model_id='Qwen/Qwen3-0.6B',
            mode='standard',
            gpu_filters=GPUFilters(vendor='hygon', vendor_variant=variant),
        )
        for variant in ['gfx928', 'gfx936', ['gfx936', 'gfx938']]
    ]

    assert filter_specs_by_gpu(gpus, specs) == [specs[1]]


@pytest.mark.parametrize(
    'vendor,architecture,variants,expected',
    [
        ('ascend', 'Ascend910B2', '910b', True),
        ('ASCEND', 'Ascend910B2', ['910b', '310p'], True),
        ('ascend', 'Ascend910B2', '310p', False),
        ('ascend', None, '910b', False),
        ('nvidia', 'Ascend910B2', '910b', False),
    ],
)
def test_catalog_preserves_ascend_variant_matching(
    vendor, architecture, variants, expected
):
    gpu = GPUDeviceStatus(vendor=vendor, arch_family=architecture)
    spec = ModelSpec(
        source='model_scope',
        model_scope_model_id='Qwen/Qwen3-0.6B',
        gpu_filters=GPUFilters(vendor_variant=variants),
    )

    assert filter_specs_by_gpu([gpu], [spec]) == ([spec] if expected else [])


@pytest.mark.parametrize('name', ['BW100', 'BW150', '0x6320'])
def test_hygon_variant_is_architecture_not_product_name(name):
    gpu = GPUDeviceStatus(vendor='hygon', name=name, compute_capability='gfx936')
    spec = ModelSpec(
        source='model_scope',
        model_scope_model_id='Qwen/Qwen3-0.6B',
        gpu_filters=GPUFilters(vendor='hygon', vendor_variant='gfx936'),
    )

    assert filter_specs_by_gpu([gpu], [spec]) == [spec]
    spec.gpu_filters.vendor_variant = ['gfx938']
    assert filter_specs_by_gpu([gpu], [spec]) == []


def test_catalog_mode_priority_and_vendor_only_fallback():
    gpu = GPUDeviceStatus(vendor='hygon', compute_capability='gfx936')
    specs = [
        ModelSpec(
            source='model_scope',
            model_scope_model_id='Qwen/Qwen3-0.6B',
            mode=mode,
            gpu_filters=GPUFilters(vendor='hygon'),
        )
        for mode in ['Hygon-BW1000-TP2', 'standard', 'latency', 'throughput']
    ]

    assert filter_specs_by_gpu([gpu], specs) == [specs[3], specs[2], specs[1], specs[0]]


@pytest.mark.parametrize(
    'gpu,filters,expected',
    [
        (
            GPUDeviceStatus(vendor=' HYGON ', compute_capability=' gfx936 '),
            GPUFilters(vendor=' hygon ', vendor_variant=' GFX936 '),
            True,
        ),
        (
            GPUDeviceStatus(vendor=None),
            GPUFilters(vendor=''),
            False,
        ),
        (
            GPUDeviceStatus(vendor=''),
            GPUFilters(vendor=''),
            False,
        ),
        (
            GPUDeviceStatus(vendor='   '),
            GPUFilters(vendor='   '),
            False,
        ),
        (
            GPUDeviceStatus(vendor='hygon', compute_capability='   '),
            GPUFilters(vendor='hygon', vendor_variant='   '),
            False,
        ),
    ],
)
def test_catalog_filter_normalizes_and_rejects_blank_values(gpu, filters, expected):
    spec = ModelSpec(
        source='model_scope',
        model_scope_model_id='Qwen/Qwen3-0.6B',
        gpu_filters=filters,
    )

    assert filter_specs_by_gpu([gpu], [spec]) == ([spec] if expected else [])


@pytest.mark.parametrize(
    'gpus,filters',
    [
        (
            [
                GPUDeviceStatus(vendor='hygon', compute_capability='gfx928'),
                GPUDeviceStatus(vendor='hygon', compute_capability='gfx936'),
            ],
            GPUFilters(vendor='hygon', vendor_variant='gfx936'),
        ),
        (
            [
                GPUDeviceStatus(vendor='nvidia', compute_capability='7.0'),
                GPUDeviceStatus(vendor='nvidia', compute_capability='9.0'),
            ],
            GPUFilters(vendor='nvidia', compute_capability='>=8.0'),
        ),
    ],
)
def test_catalog_filter_matches_when_any_single_gpu_satisfies_all_fields(gpus, filters):
    spec = ModelSpec(
        source='model_scope',
        model_scope_model_id='Qwen/Qwen3-0.6B',
        gpu_filters=filters,
    )

    assert filter_specs_by_gpu(gpus, [spec]) == [spec]


def test_filter_specs_by_gpu_deduplicates_identical_gpu_profiles(monkeypatch):
    calls = 0

    def fake_cann_variant(arch_family):
        nonlocal calls
        calls += 1
        return '910b' if arch_family == 'Ascend910B2' else None

    monkeypatch.setattr(
        'gpustack.utils.model_catalog.get_ascend_cann_variant', fake_cann_variant
    )

    gpus = [GPUDeviceStatus(vendor='ascend', arch_family='Ascend910B2')] * 16
    specs = [
        ModelSpec(
            source='model_scope',
            model_scope_model_id='Qwen/Qwen3-0.6B',
            mode=f'mode-{i}',
            gpu_filters=GPUFilters(vendor='ascend', vendor_variant='910b'),
        )
        for i in range(4)
    ]

    assert filter_specs_by_gpu(gpus, specs) == specs
    assert calls == 1
