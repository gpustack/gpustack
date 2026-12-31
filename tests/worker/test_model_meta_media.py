import json

import pytest

from gpustack.worker.model_meta import takes_media


@pytest.mark.parametrize(
    "config, takes",
    [
        ({"vision_config": {"depth": 32}}, True),
        ({"audio_config": {"d_model": 8}}, True),
        ({"thinker_config": {}}, False),
        ({"model_type": "qwen3"}, False),
        ([], False),
        (None, False),
    ],
)
def test_a_model_s_configuration_tells_what_it_reads(tmp_path, config, takes):
    if config is not None:
        (tmp_path / "config.json").write_text(json.dumps(config))
    assert takes_media(str(tmp_path)) is takes


def test_a_model_without_a_directory_is_taken_for_one_of_text():
    assert takes_media(None) is False
