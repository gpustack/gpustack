import pytest
from pydantic import ValidationError

from gpustack.schemas.model_routes import ModelRouteTargetCreate


def _target(**kwargs):
    return ModelRouteTargetCreate(model_id=1, **kwargs)


class TestModelRouteTargetGroups:
    """``groups`` is a routing identity the gateway plugin matches by
    exact string, so shape is enforced where the data enters: a list of
    unique, lowercase DNS-label style names. Whether a name is actually
    defined on the route is a render-time question (the two are edited
    independently), not a column one."""

    def test_absent_and_none_and_empty_mean_no_group(self):
        assert _target().groups is None
        assert _target(groups=None).groups is None
        assert _target(groups=[]).groups == []

    @pytest.mark.parametrize(
        "bad",
        ["vip", {"vip": True}, 1, ("a", 1), [True], [""], [None]],
    )
    def test_must_be_a_list_of_strings(self, bad):
        with pytest.raises(ValidationError):
            _target(groups=bad)

    @pytest.mark.parametrize(
        "bad", ["Vip", "1vip", "-vip", "vip_", "vi p", "vip/x", "a" * 64, "vip\n"]
    )
    def test_name_shape_enforced(self, bad):
        with pytest.raises(ValidationError):
            _target(groups=[bad])

    def test_duplicates_dropped_and_order_kept(self):
        # The plugin treats a duplicate membership as a config error; the
        # API dedupes instead so a repeated name is harmless.
        assert _target(groups=["vip", "long", "vip"]).groups == ["vip", "long"]

    def test_valid_names(self):
        names = ["vip", "long-context", "g1", "a" * 63]
        assert _target(groups=names).groups == names
