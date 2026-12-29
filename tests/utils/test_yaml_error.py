import pytest

from gpustack.schemas.cache_provider_source import normalize_cache_provider_yaml
from gpustack.schemas.catalog_source import normalize_catalog_yaml
from gpustack.schemas.deployment_document import load_deployments
from gpustack.schemas.inference_backend_source import normalize_backend_yaml


@pytest.mark.parametrize(
    'load',
    [
        load_deployments,
        normalize_catalog_yaml,
        normalize_backend_yaml,
        normalize_cache_provider_yaml,
    ],
)
@pytest.mark.parametrize(
    'broken, reason',
    [
        (
            '- env:\n    TOKEN: "QAMARKER',
            'while scanning a quoted scalar at line 2, column 12: '
            'found unexpected end of stream at line 2, column 21',
        ),
        ('- env: *QAMARKER', 'found undefined alias at line 1, column 8'),
        ('- env: !!int QAMARKER', 'Put it in quotes'),
        ('- env: !!bool QAMARKER', 'Put it in quotes'),
        pytest.param('- env: ' + '[' * 5000, 'nested too deeply', id='deep-nesting'),
    ],
)
def test_yaml_import_error_does_not_echo_the_content(load, broken, reason):
    with pytest.raises(ValueError) as error:
        load(broken)

    message = str(error.value)
    assert 'is not valid YAML: ' in message
    assert 'QAMARKER' not in message
    assert reason in message
