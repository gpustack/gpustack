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
    assert patch.patch.value["response_headers_to_remove"] == ["x-envoy-ratelimited"]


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


def _apply_transformer_req_rules(
    headers: dict[str, str], rules: list[dict]
) -> dict[str, str]:
    """Execute transformer reqRules in order on a request header map."""
    pairs = [(k, v) for k, v in headers.items()]
    for rule in rules:
        op = rule["operate"]
        if op == "remove":
            drop = {h["key"] for h in rule["headers"]}
            pairs = [(k, v) for k, v in pairs if k not in drop]
        elif op == "rename":
            rename_map = {h["oldKey"]: h["newKey"] for h in rule["headers"]}
            pairs = [(rename_map.get(k, k), v) for k, v in pairs]
        elif op == "dedupe":
            for h in rule["headers"]:
                key = h["key"]
                strategy = h["strategy"]
                matching = [v for k, v in pairs if k == key]
                if len(matching) <= 1:
                    continue
                kept = matching[0] if strategy == "RETAIN_FIRST" else matching[-1]
                new_pairs = []
                inserted = False
                for k, v in pairs:
                    if k != key:
                        new_pairs.append((k, v))
                    elif not inserted:
                        new_pairs.append((key, kept))
                        inserted = True
                pairs = new_pairs
        elif op == "map":
            for h in rule["headers"]:
                src, dst = h["fromKey"], h["toKey"]
                val = next((v for k, v in pairs if k == src), None)
                if val is not None:
                    pairs = [(k, v) for k, v in pairs if k != dst]
                    pairs.append((dst, val))
    return dict(pairs)


def _apply_redirect_headers(
    headers: dict[str, str], request_headers_to_add: list[dict]
) -> dict[str, str]:
    """Apply Envoy RedirectPolicy request_headers_to_add with %REQ(...)% expansion."""
    import re

    out = dict(headers)
    for item in request_headers_to_add:
        key = item["header"]["key"]
        raw = item["header"]["value"]
        val = re.sub(
            r"%REQ\(([^)]+)\)%",
            lambda m: out.get(m.group(1).lower(), ""),
            raw,
        )
        out[key] = val
    return out


def _rewrite_upstream_path(path_with_query: str, target_base_path: str) -> str:
    """Apply an upstream provider's base path (or leave /v1 untouched for own models)."""
    path, sep, query = path_with_query.partition("?")
    if path.startswith("/model/proxy/"):
        parts = path.split("/", 4)
        # /model/proxy/<id>/<rest> -> /<rest>
        path = "/" + parts[4] if len(parts) >= 5 else "/"
    if target_base_path != "/v1":
        if path.startswith("/v1/"):
            suffix = path[len("/v1") :]
        else:
            suffix = path
        path = f"{target_base_path.rstrip('/')}{suffix}"
    return f"{path}{sep}{query}"


def _ingress_matches_path(
    path_with_query: str, included_proxy_route: bool = False
) -> bool:
    import re
    from gpustack.gateway.utils import generate_model_ingress

    path_only = path_with_query.split("?", 1)[0]
    ingress = generate_model_ingress(
        ingress_name="ai-route-route-159.internal",
        namespace="higress-system",
        route_name="demo-route",
        destinations="100% provider-1.static:80",
        included_proxy_route=included_proxy_route,
    )
    patterns = [p.path for p in ingress.spec.rules[0].http.paths]
    return any(re.fullmatch(pat, path_only, re.IGNORECASE) for pat in patterns)


@pytest.mark.parametrize(
    ("mode", "method", "client_path", "target_bases", "expected_upstream_paths"),
    [
        # LB on: differing provider base paths (non-/v1 -> /v1 and reverse)
        (
            "lb_on",
            "POST",
            "/v1/chat/completions",
            ["/compatible-mode/v1", "/v1"],
            ["/compatible-mode/v1/chat/completions", "/v1/chat/completions"],
        ),
        (
            "lb_on",
            "POST",
            "/v1/chat/completions",
            ["/bad/v1", "/v1"],
            ["/bad/v1/chat/completions", "/v1/chat/completions"],
        ),
        (
            "lb_on",
            "POST",
            "/v1/chat/completions",
            ["/v1", "/compatible-mode/v1"],
            ["/v1/chat/completions", "/compatible-mode/v1/chat/completions"],
        ),
        # LB on: same-path control
        (
            "lb_on",
            "POST",
            "/v1/chat/completions",
            ["/v1", "/v1"],
            ["/v1/chat/completions", "/v1/chat/completions"],
        ),
        # LB on: 3-target chain with 3 distinct base paths
        (
            "lb_on",
            "POST",
            "/v1/chat/completions",
            ["/p1/v1", "/p2/v1", "/p3/v1"],
            [
                "/p1/v1/chat/completions",
                "/p2/v1/chat/completions",
                "/p3/v1/chat/completions",
            ],
        ),
        (
            "lb_on",
            "POST",
            "/v1/chat/completions",
            ["/compatible-mode/v1", "/openai/v1", "/v1"],
            [
                "/compatible-mode/v1/chat/completions",
                "/openai/v1/chat/completions",
                "/v1/chat/completions",
            ],
        ),
        # LB on: non-/v1 provider path -> /v1
        (
            "lb_on",
            "POST",
            "/v1/chat/completions",
            ["/api/paas/v4", "/v1"],
            ["/api/paas/v4/chat/completions", "/v1/chat/completions"],
        ),
        # LB on: query string and HTTP method preservation (POST and GET)
        (
            "lb_on",
            "POST",
            "/v1/chat/completions?api-version=2024-06-01&foo=bar",
            ["/compatible-mode/v1", "/v1"],
            [
                "/compatible-mode/v1/chat/completions?api-version=2024-06-01&foo=bar",
                "/v1/chat/completions?api-version=2024-06-01&foo=bar",
            ],
        ),
        (
            "lb_on",
            "GET",
            "/model/proxy/159/v1/models?foo=bar",
            ["/compatible-mode/v1", "/v1"],
            [
                "/compatible-mode/v1/models?foo=bar",
                "/v1/models?foo=bar",
            ],
        ),
        # LB on: mixed fallback (own GPUStack deployment <-> external provider)
        (
            "lb_on",
            "POST",
            "/v1/chat/completions?m=d2p",
            ["/v1", "/compatible-mode/v1"],
            [
                "/v1/chat/completions?m=d2p",
                "/compatible-mode/v1/chat/completions?m=d2p",
            ],
        ),
        (
            "lb_on",
            "POST",
            "/v1/chat/completions?m=p2d",
            ["/compatible-mode/v1", "/v1"],
            [
                "/compatible-mode/v1/chat/completions?m=p2d",
                "/v1/chat/completions?m=p2d",
            ],
        ),
        # LB off: legacy fallback filter preserves the same path restoration contract
        (
            "lb_off",
            "POST",
            "/v1/chat/completions?api-version=2024-06-01&foo=bar",
            ["/compatible-mode/v1", "/v1"],
            [
                "/compatible-mode/v1/chat/completions?api-version=2024-06-01&foo=bar",
                "/v1/chat/completions?api-version=2024-06-01&foo=bar",
            ],
        ),
    ],
)
def test_fallback_path_restoration_across_targets(
    mode, method, client_path, target_bases, expected_upstream_paths
):
    """RedirectPolicy + transformer restore the client's original :path on every pass."""
    from gpustack.routes.plugins.lb.reconciler import lb_route_envoy_filter

    cfg = MagicMock()
    cfg.gateway_plugin = {}
    cfg.gateway_plugin_server_url = "http://127.0.0.1"
    cfg.get_namespace.return_value = "higress-system"
    cfg.gateway_namespace = "higress-system"
    cfg.get_derived_gateway_hop_marker.return_value = "gateway-hop-marker"
    _, tf_spec = transformer_plugin(cfg)
    req_rules = tf_spec.defaultConfig["reqRules"]

    if mode == "lb_on":
        ef = lb_route_envoy_filter(
            "gpustack-lb-ai-route-route-159.internal",
            "higress-system",
            "ai-route-route-159.internal",
        )
        policy = _redirect_policy(ef.spec.configPatches[1].patch.value)
        assert "response_headers_to_add" not in policy
    else:
        ef = get_ingress_fallback_envoyfilter(
            ingress_name="ai-route-route-159.internal",
            namespace="higress-system",
            extra_req_headers={gpustack_fallback_path_header: FALLBACK_PATH_VALUE_EXPR},
        )
        policy = _redirect_policy(ef.spec.configPatches[0].patch.value)

    redirect_headers = policy["request_headers_to_add"]
    headers = {":method": method, ":path": client_path}
    observed_paths = []
    proxy_route = client_path.startswith("/model/proxy/")

    for idx, target_base in enumerate(target_bases):
        # 1. transformer runs on every pass and must restore the original client :path
        headers = _apply_transformer_req_rules(headers, req_rules)
        assert headers[":path"] == client_path
        assert headers[":method"] == method
        assert headers[gpustack_original_path_header] == client_path
        assert gpustack_fallback_path_header not in headers

        # 2. The restored :path must match the model Ingress routes
        assert _ingress_matches_path(headers[":path"], included_proxy_route=proxy_route)

        # 3. ai-proxy rewrites :path for this target before forwarding upstream
        headers[":path"] = _rewrite_upstream_path(headers[":path"], target_base)
        observed_paths.append(headers[":path"])

        # 4. On a failing pass, Envoy RedirectPolicy injects fallback headers from the
        #    current request state (including the rewritten :path) and re-enters
        if idx < len(target_bases) - 1:
            headers = _apply_redirect_headers(headers, redirect_headers)
            assert headers[gpustack_fallback_path_header] == client_path
            assert headers["x-higress-fallback-from"] == "ai-route-route-159.internal"

    assert observed_paths == expected_upstream_paths


def _simulate_ai_proxy_protocol_hop(
    incoming_path: str,
    original_body: dict,
    target_kind: str,
    target_base_path: str,
) -> tuple[str, dict, str]:
    """Model ai-proxy's path-keyed Claude /v1/messages <-> OpenAI translation.

    ai-proxy decides whether the client spoke Anthropic Messages vs OpenAI Chat
    from the incoming :path on each hop. When :path is restored to /v1/messages
    before the second hop, OpenAI-compatible and engine targets translate the
    original Claude body (system field + input_schema tools) to OpenAI Chat
    (/chat/completions) and translate the response back to Claude; a native
    Claude target keeps /v1/messages, the top-level system field, and
    input_schema tools untouched. If :path had remained mutated as
    /v1/chat/completions on re-entry, OpenAI targets would skip translation and
    a Claude target would mis-convert an already-Claude body.
    """
    client_is_claude = incoming_path.split("?", 1)[0] == "/v1/messages"
    if target_kind == "claude":
        upstream_path = _rewrite_upstream_path("/v1/messages", target_base_path)
        if client_is_claude:
            return upstream_path, dict(original_body), "claude"
        # Wrongly treating an already-Claude body as OpenAI drops top-level
        # system and mangles input_schema tools into empty names.
        return (
            upstream_path,
            {
                "model": original_body["model"],
                "messages": list(original_body["messages"]),
                "tools": [{"name": ""}],
            },
            "openai",
        )

    # target_kind in ("openai", "engine")
    upstream_path = _rewrite_upstream_path("/v1/chat/completions", target_base_path)
    if client_is_claude:
        messages = []
        if "system" in original_body:
            messages.append({"role": "system", "content": original_body["system"]})
        messages.extend(original_body["messages"])
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t["input_schema"],
                },
            }
            for t in original_body.get("tools", [])
        ]
        return (
            upstream_path,
            {
                "model": original_body["model"],
                "messages": messages,
                "tools": tools,
            },
            "claude",
        )
    # Without /v1/messages restored, ai-proxy passes the Claude body through as
    # if it were already OpenAI and returns a raw OpenAI response.
    return upstream_path, dict(original_body), "openai"


@pytest.mark.parametrize(
    ("targets", "expected_hops"),
    [
        # openai -> openai
        (
            [("openai", "/v1"), ("openai", "/v1")],
            [
                ("/v1/chat/completions", "message", "openai"),
                ("/v1/chat/completions", "message", "openai"),
            ],
        ),
        # deep base-path openai -> openai
        (
            [("openai", "/compatible-mode/v1"), ("openai", "/v1")],
            [
                ("/compatible-mode/v1/chat/completions", "message", "openai"),
                ("/v1/chat/completions", "message", "openai"),
            ],
        ),
        # openai -> native claude
        (
            [("openai", "/v1"), ("claude", "/v1")],
            [
                ("/v1/chat/completions", "message", "openai"),
                ("/v1/messages", "field", "claude"),
            ],
        ),
        # native claude -> openai
        (
            [("claude", "/v1"), ("openai", "/v1")],
            [
                ("/v1/messages", "field", "claude"),
                ("/v1/chat/completions", "message", "openai"),
            ],
        ),
        # openai -> own engine deployment
        (
            [("openai", "/v1"), ("engine", "/v1")],
            [
                ("/v1/chat/completions", "message", "openai"),
                ("/v1/chat/completions", "message", "openai"),
            ],
        ),
        # own engine deployment -> openai
        (
            [("engine", "/v1"), ("openai", "/v1")],
            [
                ("/v1/chat/completions", "message", "openai"),
                ("/v1/chat/completions", "message", "openai"),
            ],
        ),
    ],
    ids=[
        "openai-to-openai",
        "deep-openai-to-openai",
        "openai-to-claude",
        "claude-to-openai",
        "openai-to-engine",
        "engine-to-openai",
    ],
)
def test_claude_messages_fallback_restores_path_system_prompt_and_tools(
    targets, expected_hops
):
    """Restoring /v1/messages on LB fallback preserves Claude format, system
    prompt, and tool schemas across OpenAI, deep-path, Claude, and engine targets."""
    from gpustack.routes.plugins.lb.reconciler import lb_route_envoy_filter

    cfg = MagicMock()
    cfg.gateway_plugin = {}
    cfg.gateway_plugin_server_url = "http://127.0.0.1"
    cfg.get_namespace.return_value = "higress-system"
    cfg.gateway_namespace = "higress-system"
    cfg.get_derived_gateway_hop_marker.return_value = "gateway-hop-marker"
    _, tf_spec = transformer_plugin(cfg)
    req_rules = tf_spec.defaultConfig["reqRules"]

    ef = lb_route_envoy_filter(
        "gpustack-lb-ai-route-route-159.internal",
        "higress-system",
        "ai-route-route-159.internal",
    )
    policy = _redirect_policy(ef.spec.configPatches[1].patch.value)
    redirect_headers = policy["request_headers_to_add"]

    claude_request = {
        "model": "demo-route",
        "max_tokens": 9,
        "system": "SYS",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "tools": [
            {
                "name": "get",
                "description": "d",
                "input_schema": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                },
            }
        ],
    }

    headers = {":method": "POST", ":path": "/v1/messages"}
    observed = []
    final_response_format = None

    for idx, (target_kind, target_base) in enumerate(targets):
        headers = _apply_transformer_req_rules(headers, req_rules)
        assert headers[":path"] == "/v1/messages"
        assert headers[gpustack_original_path_header] == "/v1/messages"
        assert gpustack_fallback_path_header not in headers
        assert _ingress_matches_path(headers[":path"])

        upstream_path, upstream_body, resp_format = _simulate_ai_proxy_protocol_hop(
            headers[":path"], claude_request, target_kind, target_base
        )
        headers[":path"] = upstream_path
        final_response_format = resp_format

        roles = [m["role"] for m in upstream_body["messages"]]
        system_shape = (
            "field"
            if "system" in upstream_body
            else "message" if "system" in roles else "lost"
        )
        tool = upstream_body["tools"][0]
        tool_shape = (
            "claude"
            if tool.get("input_schema")
            else (
                "openai"
                if (tool.get("function") or {}).get("name") == "get"
                and tool["function"].get("parameters")
                else "broken"
            )
        )
        observed.append((upstream_path, system_shape, tool_shape))

        if idx < len(targets) - 1:
            headers = _apply_redirect_headers(headers, redirect_headers)
            assert headers[gpustack_fallback_path_header] == "/v1/messages"

    assert observed == expected_hops
    assert final_response_format == "claude"
