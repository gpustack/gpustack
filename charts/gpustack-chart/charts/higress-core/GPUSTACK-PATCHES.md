# GPUStack changes to the vendored Higress chart

This directory is the official `higress-core` chart from
<https://higress.io/helm-charts>, unpacked, with the edits listed below.
`README.md`, `Chart.yaml`, `values.yaml`, `templates/`, `crds/` and `charts/`
are otherwise upstream content.

| Upstream version | Archive | SHA-256 |
|---|---|---|
| 2.2.8 | `higress-core-2.2.8.tgz` | `a2d50c4e317f5c0033aeb49875e6b512fbde0c1f6fac889fc61d1a896a6b393d` |

## Why it is unpacked instead of the archive

GPUStack serves the gateway, controller and pilot images from its own
repositories (`gpustack/mirrored-higress-gateway`, `gpustack/mirrored-higress-higress`,
`gpustack/mirrored-higress-pilot`), selected through `gateway.image`,
`controller.image` and `pilot.image`. From 2.2.3 on the upstream templates
insert a hard-coded `/higress/` segment between the hub and the image name, so
those values render as `<hub>/higress/gpustack/mirrored-higress-*`, which does
not exist. The archive cannot carry a reviewable fix, so the chart is checked in
as source.

## Edits relative to upstream

Each edit removes the `/higress/` segment from an image reference so the image
is `<hub>/<image>` again:

- `templates/_pod.tpl`: the gateway container image.
- `templates/controller-deployment.yaml`: the controller and the pilot images.
- `templates/gateway-api-injector-configmap.yaml`: `gatewayImage` in the
  sidecar injector values.

One additional edit exposes graceful-shutdown fields on the gateway pod:

- `values.yaml` and `templates/_pod.tpl`: optional `gateway.lifecycle` and
  `gateway.terminationGracePeriodSeconds` values rendered into the gateway
  PodSpec. Upstream leaves both unset; GPUStack uses them for connection
  draining during rollouts.

`tests/charts/test_chart_render.py` asserts that the rendered gateway,
controller and pilot images use the mirror repositories and that the injector
image equals the gateway workload's image.

Everything else is upstream. In particular `plugin-server-deployment.yaml` and
the promtail container in `templates/_pod.tpl` keep their `/higress/` segment;
both components are disabled by default and `docs/installation/air-gapped.md`
explains how to mirror them. The only other differences are whitespace and
final-newline normalization.

## Upgrading

1. Download the new archive. It unpacks into a top-level `higress-core/`
   directory; copy its contents over this directory:
   `curl -sSL https://higress.io/helm-charts/higress-core-<version>.tgz | tar xz`.
2. Record the version, archive name and SHA-256 in the table above
   (`shasum -a 256` on the downloaded file).
3. Re-apply the listed edits and check the result against a pristine copy of the
   archive: `diff -rq -w higress-core <pristine>/higress-core` should list only
   the files above.
4. Bump `version` for `higress-core` in `../Chart.yaml`, and `HIGRESS_VERSION`
   in `pack/Dockerfile` and `higress_version` in `gpustack/cmd/images.py`.
   `HIGRESS_APISERVER_VERSION` in `pack/Dockerfile` is versioned separately:
   take it from `APISERVER_VERSION` in the `all-in-one/Dockerfile` of the
   matching tag in <https://github.com/higress-group/higress-standalone>.
5. Run `uv run pytest tests/charts`.

If a later release makes the `/higress/` prefix configurable or drops it, the
archive can be vendored as-is again and this file can go.
