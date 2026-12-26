"""What a benchmark records about the instance it was run on."""

from gpustack.schemas.benchmark import ModelInstanceSnapshot
from gpustack.schemas.models import Model, ModelInstance
from gpustack.utils.snapshot import create_model_instance_snapshot

WEIGHTS = {"source": "huggingface", "huggingface_repo_id": "org/m"}


def test_a_snapshot_tells_which_weights_were_launched():
    instance = ModelInstance(id=1, name="m-1", model_id=1, model_name="m", **WEIGHTS)
    # The deployment was edited after the launch.
    edited = Model(id=1, name="m", source="huggingface", huggingface_repo_id="org/n")
    snapshot = create_model_instance_snapshot(instance, edited)
    launched = Model(name="m", **WEIGHTS)
    assert snapshot.model_source_index == launched.model_source_index
    assert snapshot.model_source_index != edited.model_source_index
    stored = ModelInstanceSnapshot.model_validate_json(snapshot.model_dump_json())
    assert stored.model_source_index == snapshot.model_source_index

    # Reports from before the weights were recorded still read back.
    older = snapshot.model_dump(mode="json", exclude={"model_source_index"})
    assert ModelInstanceSnapshot.model_validate(older).model_source_index is None
