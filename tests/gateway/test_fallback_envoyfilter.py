from unittest.mock import AsyncMock, MagicMock

import pytest

from gpustack.gateway import transformer_plugin
from gpustack.gateway.client.networking_istio_io_v1alpha3_api import (
    DEFAULT_MAX_INTERNAL_REDIRECTS,
    LB_REJECTION_HEADER,
    LB_REJECTION_REASONS,
    get_4xx_5xx_fallback_value,
    get_ingress_fallback_envoyfilter,
)
from gpustack.gateway.utils import (
    ensure_fallback_filter,
    gpustack_fallback_path_header,
    gpustack_original_path_header,
)
from gpustack.schemas.model_routes import FallbackStatusEnum
from gpustack.server.bus import EventType

FALLBACK_PATH_VALUE_EXPR = f"%REQ({gpustack_original_path_header.upper()})%"


def _redirect_policy(typed_per_filter_config):
    return typed_per_filter_config["typed_per_filter_config"][
        "envoy.filters.http.custom_response"
    ]["value"]["custom_response_matcher"]["matcher_list"]["matchers"][0]["on_match"][
        "action"
    ][
        "typed_config"
    ][
        "value"
    ]


def test_get_4xx_5xx_fallback_value_default():
    value = get_4xx_5xx_fallback_value("ai-route-route-41.internal")
    policy = _redirect_policy(value)

    # Baseline redirect policy: keep the original request for re-entry so the
    # wasm transformer can see the same :path / body on the second pass.
    assert policy["use_original_request_uri"] is True
    assert policy["use_original_request_body"] is True
    assert policy["keep_original_response_code"] is False
    # Connection failures (UC/UF) and timeouts (UT) are Envoy-synthesised
    # 503/504 too and must still re-select; the plugin's own rejection is
    # singled out by header in the predicate, not by this switch.
    assert policy["only_redirect_upstream_code"] is False
    assert policy["max_internal_redirects"] == 10

    # Without extras, only the standard fallback-from marker is injected, and
    # it is mirrored on both request and response sides.
    expected_header = {
        "append": False,
        "header": {
            "key": "x-higress-fallback-from",
            "value": "ai-route-route-41.internal",
        },
    }
    assert policy["request_headers_to_add"] == [expected_header]
    assert policy["response_headers_to_add"] == [expected_header]

    # Trigger condition: any 4xx / 5xx response, AND not the LB plugin's own
    # rejection. The reasons are enumerated with exact matches: a presence
    # regex needs an empty google_re2 message that the TypedStruct path
    # drops, and the gateway NACKs it.
    matcher = value["typed_per_filter_config"]["envoy.filters.http.custom_response"][
        "value"
    ]["custom_response_matcher"]["matcher_list"]["matchers"][0]
    status_or, not_lb = matcher["predicate"]["and_matcher"]["predicate"]
    classes = sorted(
        p["single_predicate"]["value_match"]["exact"]
        for p in status_or["or_matcher"]["predicate"]
    )
    assert classes == ["4xx", "5xx"]
    assert set(not_lb) == {"not_matcher"}
    rejection_values = sorted(
        p["single_predicate"]["value_match"]["exact"]
        for p in not_lb["not_matcher"]["or_matcher"]["predicate"]
    )
    assert rejection_values == sorted(LB_REJECTION_REASONS)
    # A video follow-up whose pinned instance is gone is final too: model
    # routes of the video category carry such pins, and re-entering would
    # only miss the pin again.
    assert "pin_miss" in rejection_values
    for p in not_lb["not_matcher"]["or_matcher"]["predicate"]:
        typed = p["single_predicate"]["input"]["typed_config"]
        assert typed == {
            "@type": "type.googleapis.com/envoy.type.matcher.v3.HttpResponseHeaderMatchInput",
            "header_name": LB_REJECTION_HEADER,
        }
        assert typed["header_name"] == "x-gpustack-lb-reject"


def test_get_4xx_5xx_fallback_value_max_internal_redirects():
    # The budget is the deployment default unless the route says otherwise,
    # and it threads through the EnvoyFilter builder unchanged.
    default_policy = _redirect_policy(
        get_4xx_5xx_fallback_value("ai-route-route-41.internal")
    )
    assert default_policy["max_internal_redirects"] == DEFAULT_MAX_INTERNAL_REDIRECTS

    value = get_4xx_5xx_fallback_value(
        "ai-route-route-41.internal", max_internal_redirects=3
    )
    assert _redirect_policy(value)["max_internal_redirects"] == 3

    filter = get_ingress_fallback_envoyfilter(
        ingress_name="ai-route-route-41.internal",
        namespace="higress-system",
        max_internal_redirects=3,
    )
    policy = _redirect_policy(filter.spec.configPatches[0].patch.value)
    assert policy["max_internal_redirects"] == 3
    assert policy["only_redirect_upstream_code"] is False


def test_get_4xx_5xx_fallback_value_with_extra_req_headers():
    policy = _redirect_policy(
        get_4xx_5xx_fallback_value(
            "ingress-x",
            fallback_header="x-custom-from",
            extra_req_headers={gpustack_fallback_path_header: FALLBACK_PATH_VALUE_EXPR},
        )
    )

    # Extras must be appended to request_headers_to_add so the redirected
    # request carries them back into the filter chain.
    assert policy["request_headers_to_add"] == [
        {
            "append": False,
            "header": {"key": "x-custom-from", "value": "ingress-x"},
        },
        {
            "append": False,
            "header": {
                "key": gpustack_fallback_path_header,
                "value": FALLBACK_PATH_VALUE_EXPR,
            },
        },
    ]

    # Guard against leaking the internal x-gpustack-fallback-path header back
    # to the downstream client via the response.
    assert policy["response_headers_to_add"] == [
        {
            "append": False,
            "header": {"key": "x-custom-from", "value": "ingress-x"},
        },
    ]


def test_get_ingress_fallback_envoyfilter_shape():
    ef = get_ingress_fallback_envoyfilter(
        ingress_name="ai-route-route-41.internal",
        namespace="higress-system",
        labels={"gpustack.ai/managed": "true"},
        extra_req_headers={gpustack_fallback_path_header: FALLBACK_PATH_VALUE_EXPR},
    )

    assert ef.metadata["name"] == "ai-route-route-41.internal"
    assert ef.metadata["namespace"] == "higress-system"
    assert ef.metadata["labels"] == {"gpustack.ai/managed": "true"}

    patch = ef.spec.configPatches[0]
    # The patch must target the exact route by name so fallback only fires
    # for the intended ingress.
    assert (
        patch.match.routeConfiguration.vhost.route.name == "ai-route-route-41.internal"
    )

    # extra_req_headers must flow through to the nested redirect policy.
    policy = _redirect_policy(patch.patch.value)
    req_keys = [h["header"]["key"] for h in policy["request_headers_to_add"]]
    assert gpustack_fallback_path_header in req_keys


@pytest.mark.parametrize(
    ("codes", "expected_class"),
    [
        (["5xx"], "5xx"),
        (["4xx"], "4xx"),
        ([FallbackStatusEnum.ERROR_500], "5xx"),
    ],
)
def test_get_4xx_5xx_fallback_value_single_status_class(codes, expected_class):
    value = get_4xx_5xx_fallback_value(
        "ai-route-route-41.internal",
        fallback_status_codes=codes,
    )
    matcher = value["typed_per_filter_config"]["envoy.filters.http.custom_response"][
        "value"
    ]["custom_response_matcher"]["matcher_list"]["matchers"][0]

    # Envoy PredicateList (or_matcher) requires min_items: 2, so a single status
    # class must emit single_predicate directly rather than wrapping in or_matcher.
    status_pred, _not_lb = matcher["predicate"]["and_matcher"]["predicate"]
    assert "or_matcher" not in status_pred
    assert status_pred["single_predicate"]["value_match"] == {"exact": expected_class}
    assert (
        status_pred["single_predicate"]["input"]["name"] == f"{expected_class}_response"
    )


def test_get_4xx_5xx_fallback_value_both_classes_sorted_and_deduped():
    value = get_4xx_5xx_fallback_value(
        "ai-route-route-41.internal",
        fallback_status_codes=["5xx", "4xx", "5xx"],
    )
    matcher = value["typed_per_filter_config"]["envoy.filters.http.custom_response"][
        "value"
    ]["custom_response_matcher"]["matcher_list"]["matchers"][0]
    status_or, _not_lb = matcher["predicate"]["and_matcher"]["predicate"]
    classes = [
        p["single_predicate"]["value_match"]["exact"]
        for p in status_or["or_matcher"]["predicate"]
    ]
    assert classes == ["4xx", "5xx"]


def test_get_4xx_5xx_fallback_value_single_exact_code():
    # An exact code re-enters on that code alone AND only for local
    # replies: the LB drain triggers on what Envoy synthesises for a
    # never-delivered request, while an upstream 503 -- a provider's
    # load-shed with Retry-After -- is an application answer the client
    # must receive verbatim.
    value = get_4xx_5xx_fallback_value(
        "ai-route-route-41.internal",
        fallback_status_codes=["503"],
    )
    matcher = value["typed_per_filter_config"]["envoy.filters.http.custom_response"][
        "value"
    ]["custom_response_matcher"]["matcher_list"]["matchers"][0]
    status_pred, _not_lb = matcher["predicate"]["and_matcher"]["predicate"]
    code_pred, local_pred = status_pred["and_matcher"]["predicate"]
    assert code_pred["single_predicate"]["value_match"] == {"exact": "503"}
    assert code_pred["single_predicate"]["input"]["typed_config"]["@type"].endswith(
        "HttpResponseStatusCodeMatchInput"
    )
    assert local_pred["single_predicate"]["value_match"] == {"exact": "true"}
    assert local_pred["single_predicate"]["input"]["typed_config"]["@type"].endswith(
        "HttpResponseLocalReplyMatchInput"
    )


def test_get_4xx_5xx_fallback_value_class_and_exact_mixed():
    # A class stays ungated -- the tier-wide trigger catches upstream
    # errors on purpose -- and only the exact-code branch carries the
    # local-reply gate; the two join through an or.
    value = get_4xx_5xx_fallback_value(
        "ai-route-route-41.internal",
        fallback_status_codes=["5xx", "404"],
    )
    matcher = value["typed_per_filter_config"]["envoy.filters.http.custom_response"][
        "value"
    ]["custom_response_matcher"]["matcher_list"]["matchers"][0]
    status_or, _not_lb = matcher["predicate"]["and_matcher"]["predicate"]
    class_pred, exact_group = status_or["or_matcher"]["predicate"]
    assert class_pred["single_predicate"]["value_match"] == {"exact": "5xx"}
    assert class_pred["single_predicate"]["input"]["typed_config"]["@type"].endswith(
        "HttpResponseStatusCodeClassMatchInput"
    )
    code_pred, local_pred = exact_group["and_matcher"]["predicate"]
    assert code_pred["single_predicate"]["value_match"] == {"exact": "404"}
    assert local_pred["single_predicate"]["value_match"] == {"exact": "true"}


@pytest.mark.parametrize(
    "bad_codes",
    [[], ["999"], ["600"], ["4x"], ["5xx", "invalid"], ["5033"], ["0xx"]],
)
def test_get_4xx_5xx_fallback_value_rejects_empty_or_invalid_codes(bad_codes):
    with pytest.raises(ValueError):
        get_4xx_5xx_fallback_value(
            "ai-route-route-41.internal",
            fallback_status_codes=bad_codes,
        )


@pytest.mark.asyncio
async def test_ensure_fallback_filter_updates_existing_filter_on_status_code_change():
    existing = get_ingress_fallback_envoyfilter(
        ingress_name="ai-route-route-4.internal",
        namespace="gpustack",
        extra_req_headers={gpustack_fallback_path_header: FALLBACK_PATH_VALUE_EXPR},
        fallback_status_codes=["4xx", "5xx"],
    )
    api = MagicMock()
    api.get_envoyfilter = AsyncMock(return_value=existing.model_dump())
    api.edit_envoyfilter = AsyncMock()
    api.create_envoyfilter = AsyncMock()

    await ensure_fallback_filter(
        event_type=EventType.UPDATED,
        ingress_name="ai-route-route-4.internal",
        namespace="gpustack",
        networking_istio_api=api,
        fallback_status_codes=["5xx"],
    )

    api.create_envoyfilter.assert_not_awaited()
    api.edit_envoyfilter.assert_awaited_once()
    updated = api.edit_envoyfilter.call_args.kwargs["body"]
    matcher = updated.spec.configPatches[0].patch.value["typed_per_filter_config"][
        "envoy.filters.http.custom_response"
    ]["value"]["custom_response_matcher"]["matcher_list"]["matchers"][0]
    status_pred, _not_lb = matcher["predicate"]["and_matcher"]["predicate"]
    assert "or_matcher" not in status_pred
    assert status_pred["single_predicate"]["value_match"] == {"exact": "5xx"}


def test_transformer_plugin_fallback_path_req_rules():
    # fix-4890: ai-proxy rewrites :path before upstream, so `use_original_request_uri`
    # is not enough. We snapshot :path into x-gpustack-original-path first, then on
    # redirect the EnvoyFilter injects x-gpustack-fallback-path=%REQ(...)% which this
    # plugin renames back to :path — so the ordering below is load-bearing.
    cfg = MagicMock()
    cfg.gateway_plugin = {}
    cfg.gateway_plugin_server_url = "http://127.0.0.1"
    _, spec = transformer_plugin(cfg)
    rules = spec.defaultConfig["reqRules"]

    rename_idx = next(
        i
        for i, r in enumerate(rules)
        if r["operate"] == "rename"
        and {"oldKey": gpustack_fallback_path_header, "newKey": ":path"} in r["headers"]
    )
    map_idx = next(
        i
        for i, r in enumerate(rules)
        if r["operate"] == "map"
        and r["headers"]
        == [{"fromKey": ":path", "toKey": gpustack_original_path_header}]
    )
    remove_idx = next(
        i
        for i, r in enumerate(rules)
        if r["operate"] == "remove"
        and any(h.get("key") == gpustack_fallback_path_header for h in r["headers"])
    )

    # rename must run before map so the redirect's fallback-path value lands in
    # :path before we snapshot; the final remove purges the helper header so it
    # is not visible to ai-proxy / upstream.
    assert rename_idx < map_idx < remove_idx
