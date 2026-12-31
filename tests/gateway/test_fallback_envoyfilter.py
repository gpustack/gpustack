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
    cleanup_orphaned_fallback_filters,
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
    # ai-proxy's model deny is final as well: the name the request carried is
    # not one the delivered entry declares, and re-entering would only
    # re-select and be denied again. Listed before the plugin that emits it is
    # pinned, so the predicate already excludes it when that plugin ships.
    assert "model_denied" in rejection_values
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
    # An exact code re-enters on that code alone, as a plain
    # single_predicate: the LB drain triggers on the one connectivity
    # code (NC/UF/UH synthesise under 503) without pulling deterministic
    # application errors into a class. The local-reply discriminator is
    # deliberately NOT used here -- it needs Envoy 1.38 and the bundled
    # gateway ships 1.36, and an unknown typed_config NACKs the whole
    # route patch; the drain default is scoped by pool composition instead
    # (see sync_model_route_lb).
    value = get_4xx_5xx_fallback_value(
        "ai-route-route-41.internal",
        fallback_status_codes=["503"],
    )
    matcher = value["typed_per_filter_config"]["envoy.filters.http.custom_response"][
        "value"
    ]["custom_response_matcher"]["matcher_list"]["matchers"][0]
    status_pred, _not_lb = matcher["predicate"]["and_matcher"]["predicate"]
    assert "or_matcher" not in status_pred
    assert status_pred["single_predicate"]["value_match"] == {"exact": "503"}
    assert status_pred["single_predicate"]["input"]["typed_config"]["@type"].endswith(
        "HttpResponseStatusCodeMatchInput"
    )


@pytest.mark.parametrize(
    ("codes", "expected_status_exacts"),
    [
        (["5xx"], ["5xx"]),
        (["4xx", "5xx"], ["4xx", "5xx"]),
        (["503"], ["503"]),
    ],
)
def test_lb_reentry_predicate_triggers_on_503_and_excludes_max_inflight_reject(
    codes, expected_status_exacts
):
    # The LB redirect variant omits response headers, intercepts upstream and
    # Envoy-synthesised 503s via the configured predicate, and excludes
    # x-gpustack-lb-reject (including max_inflight) so a 429 cap rejection on
    # the fallback tier never loops back into the route.
    value = get_4xx_5xx_fallback_value(
        "ai-route-route-41.internal",
        extra_req_headers=None,
        include_response_headers=False,
        max_internal_redirects=2,
        fallback_status_codes=codes,
    )
    policy = _redirect_policy(value)
    assert policy["max_internal_redirects"] == 2
    assert policy["only_redirect_upstream_code"] is False
    assert "response_headers_to_add" not in policy
    assert policy["request_headers_to_add"] == [
        {
            "append": False,
            "header": {
                "key": "x-higress-fallback-from",
                "value": "ai-route-route-41.internal",
            },
        }
    ]

    matcher = value["typed_per_filter_config"]["envoy.filters.http.custom_response"][
        "value"
    ]["custom_response_matcher"]["matcher_list"]["matchers"][0]
    status_pred, not_lb = matcher["predicate"]["and_matcher"]["predicate"]
    status_items = status_pred.get("or_matcher", {}).get("predicate") or [status_pred]
    assert [
        p["single_predicate"]["value_match"]["exact"] for p in status_items
    ] == expected_status_exacts

    excluded = sorted(
        p["single_predicate"]["value_match"]["exact"]
        for p in not_lb["not_matcher"]["or_matcher"]["predicate"]
    )
    assert excluded == sorted(LB_REJECTION_REASONS)
    assert "max_inflight" in excluded
    for p in not_lb["not_matcher"]["or_matcher"]["predicate"]:
        assert p["single_predicate"]["input"]["typed_config"] == {
            "@type": "type.googleapis.com/envoy.type.matcher.v3.HttpResponseHeaderMatchInput",
            "header_name": LB_REJECTION_HEADER,
        }


def test_get_4xx_5xx_fallback_value_class_and_exact_mixed():
    value = get_4xx_5xx_fallback_value(
        "ai-route-route-41.internal",
        fallback_status_codes=["5xx", "404"],
    )
    matcher = value["typed_per_filter_config"]["envoy.filters.http.custom_response"][
        "value"
    ]["custom_response_matcher"]["matcher_list"]["matchers"][0]
    status_or, _not_lb = matcher["predicate"]["and_matcher"]["predicate"]
    # sorted: "404" before "5xx"; each keeps its own input kind
    by_type = [
        p["single_predicate"]["input"]["typed_config"]["@type"].rsplit(".", 1)[1]
        for p in status_or["or_matcher"]["predicate"]
    ]
    assert by_type == [
        "HttpResponseStatusCodeMatchInput",
        "HttpResponseStatusCodeClassMatchInput",
    ]
    exacts = [
        p["single_predicate"]["value_match"]["exact"]
        for p in status_or["or_matcher"]["predicate"]
    ]
    assert exacts == ["404", "5xx"]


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


@pytest.mark.asyncio
async def test_orphan_cleanup_prunes_lb_filters_of_removed_routes():
    api = MagicMock()
    names = [
        "ai-route-route-1.internal",
        "ai-route-route-9.internal",
        "gpustack-lb-ai-route-route-1.internal",
        "gpustack-lb-ai-route-route-9.internal",
        "gpustack-lb-unrelated",
    ]

    async def list_envoyfilters(namespace, label_selector):
        if namespace != "higress-system":
            return {"items": []}
        return {"items": [{"metadata": {"name": name}} for name in names]}

    api.list_envoyfilters = list_envoyfilters
    api.delete_envoyfilter = AsyncMock()

    await cleanup_orphaned_fallback_filters(
        resource_namespace="gpustack",
        gateway_namespace="higress-system",
        expected_names=["ai-route-route-1.internal"],
        networking_istio_api=api,
    )

    assert sorted(
        call.kwargs["name"] for call in api.delete_envoyfilter.await_args_list
    ) == ["ai-route-route-9.internal", "gpustack-lb-ai-route-route-9.internal"]


def test_transformer_plugin_fallback_path_req_rules():
    # fix-4890: ai-proxy rewrites :path before upstream, so `use_original_request_uri`
    # is not enough. We snapshot :path into x-gpustack-original-path first, then on
    # redirect the EnvoyFilter injects x-gpustack-fallback-path=%REQ(...)% which this
    # plugin renames back to :path — so the ordering below is load-bearing.
    cfg = MagicMock()
    cfg.gateway_plugin = {}
    cfg.gateway_plugin_server_url = "http://127.0.0.1"
    cfg.get_namespace.return_value = "higress-system"
    cfg.gateway_namespace = "higress-system"
    cfg.get_derived_gateway_hop_marker.return_value = "gateway-hop-marker"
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
