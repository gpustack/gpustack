"""The registration manifest, and the mechanism that makes re-applying it work.

`kubectl apply` neither prunes nor re-runs a Completed Job. So the manifest has
to name a Job that does not exist yet — every time — and the question of whether
that Job has anything to do is answered in the cluster, not here. These tests pin
both halves: the name is unique per rendering, and the revision that decides the
answer reaches both the Job and the release.
"""

import json
import os
import pathlib
import re
import shutil
import subprocess
from typing import Dict

import pytest
import yaml

from gpustack.k8s import bootstrap
from gpustack.k8s.bootstrap import BOOTSTRAP_NAME, RELEASE_NAME, render_bootstrap
from gpustack.k8s.manifest_template import TemplateConfig
from gpustack.schemas.clusters import ImageCredential, K8sOptions
from gpustack.k8s.pod_security import NAMESPACE_LABELS
from gpustack_runtime.detector import ManufacturerEnum


def config(**kwargs) -> TemplateConfig:
    defaults = {
        "token": "tok",
        "server_url": "http://gpustack.example.com:30080",
        "image": "gpustack/gpustack:dev",
        "env": {"GPUSTACK_TOKEN": "tok"},
        "args": [],
        "cluster_owner_principal_identifier": "1",
    }
    defaults.update(kwargs)
    return TemplateConfig(**defaults)


def objects(**kwargs) -> Dict[str, dict]:
    docs = [d for d in yaml.safe_load_all(render_bootstrap(config(**kwargs))) if d]
    return {f"{d['kind']}/{d['metadata']['name']}": d for d in docs}


def named(rendered: Dict[str, dict], kind: str) -> str:
    for doc in rendered.values():
        if doc["kind"] == kind:
            return doc["metadata"]["name"]
    pytest.fail(f"no {kind} was rendered")


def job_env(rendered: Dict[str, dict]) -> Dict[str, str]:
    job = rendered[f"Job/{named(rendered, 'Job')}"]
    container = job["spec"]["template"]["spec"]["containers"][0]
    return {e["name"]: e["value"] for e in container["env"]}


def chart_values(rendered: Dict[str, dict]) -> dict:
    return yaml.safe_load(
        rendered[f"ConfigMap/{BOOTSTRAP_NAME}"]["data"]["values.yaml"]
    )


SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2] / "gpustack" / "k8s" / "bootstrap.sh"
).read_text()


def unrendered_workers_body() -> str:
    """The text of remove_unrendered_workers, whose behaviour has no cluster to
    be exercised in — the assertions about it read the script the Job runs."""
    start = SCRIPT.index("remove_unrendered_workers() {")
    return SCRIPT[start : SCRIPT.index("\n}\n", start)]


def unrendered_workers_jq() -> str:
    """The jq program the script feeds rendered objects to, lifted verbatim so
    the test exercises the shipped filter rather than a copy of it."""
    # Skipped at call time: a marker on a helper pytest never collects is
    # silently inert, and the tests calling this would fail rather than skip
    # on a machine without jq.
    if shutil.which("jq") is None:
        pytest.skip("jq is not installed")
    match = re.search(
        r"jq -r '(?P<program>if \.items.*?)'", unrendered_workers_body(), re.DOTALL
    )
    assert match, "the rendered-set pipeline must still filter through jq"
    return match.group("program")


class TestJobNaming:
    def test_every_rendering_names_a_new_job(self):
        # The only way an apply can make something happen. A name derived from
        # the configuration would skip a revert to an earlier one, whose Job is
        # already Completed: A -> B -> A would leave the cluster on B.
        names = {named(objects(), "Job") for _ in range(5)}
        assert len(names) == 5, names

    def test_nothing_else_is_named_per_rendering(self):
        # `kubectl apply` does not prune and only a Job has a TTL, so a name
        # that moved would leave an orphan behind on every fetch.
        one, two = objects(), objects()
        for kind in ("ConfigMap", "ServiceAccount", "ClusterRoleBinding"):
            assert named(one, kind) == named(two, kind) == BOOTSTRAP_NAME

    def test_the_job_reads_the_configmap_rather_than_a_baked_copy(self):
        rendered = objects()
        pod = rendered[f"Job/{named(rendered, 'Job')}"]["spec"]["template"]["spec"]
        assert pod["volumes"][0]["configMap"]["name"] == BOOTSTRAP_NAME
        env = job_env(rendered)
        assert env["VALUES_FILE"].startswith("/bootstrap/")
        assert env["RELEASE"] == RELEASE_NAME


class TestAppliedRevision:
    def test_the_job_and_the_values_agree(self):
        # The Job compares one against the other in the cluster; if they were
        # computed differently it would either reinstall forever or never.
        rendered = objects()
        assert (
            job_env(rendered)["DESIRED_REVISION"]
            == chart_values(rendered)["appliedRevision"]
        )

    def test_the_revision_tracks_the_configuration(self):
        one = chart_values(objects(runtimes=[ManufacturerEnum.NVIDIA]))
        two = chart_values(objects(runtimes=[ManufacturerEnum.ASCEND]))
        assert one["appliedRevision"] != two["appliedRevision"]

    def test_the_revision_is_stable_for_the_same_configuration(self):
        # Unlike the Job name. A revision that moved per rendering would make
        # every apply a real `helm upgrade` and fill `helm history` with no-ops.
        one = chart_values(objects(k8s_options=K8sOptions(node_selector={"a": "b"})))
        two = chart_values(objects(k8s_options=K8sOptions(node_selector={"a": "b"})))
        assert one["appliedRevision"] == two["appliedRevision"]

    def test_a_reverted_configuration_returns_to_its_revision(self):
        # A -> B -> A. The Job names differ, so all three apply; the revision
        # returning to A's value is what tells the third Job it has work to do,
        # because the release still records B's.
        a_first = chart_values(objects(runtimes=[ManufacturerEnum.NVIDIA]))
        b = chart_values(objects(runtimes=[ManufacturerEnum.ASCEND]))
        a_again = chart_values(objects(runtimes=[ManufacturerEnum.NVIDIA]))
        assert a_first["appliedRevision"] == a_again["appliedRevision"]
        assert b["appliedRevision"] != a_first["appliedRevision"]

    def test_a_new_chart_is_a_new_revision(self, monkeypatch):
        # The one input that changes without the cluster changing: a server
        # upgrade shipping a bumped operator pin serves different chart bytes at
        # the same, version-free URL. Derived from the URL, the revision would
        # match and the Job would report the cluster already up to date.
        before = chart_values(objects())["appliedRevision"]
        monkeypatch.setattr(bootstrap, "chart_digest", lambda: "a-different-chart")
        assert chart_values(objects())["appliedRevision"] != before


class TestScalarTypes:
    """Every interpolated scalar is quoted, because YAML types a scalar by its
    shape and kubectl rejects a manifest whose string field parsed as something
    else. These are the values whose shape is not ours to choose."""

    @pytest.mark.parametrize("namespace", ["123", "no", "y", "true", "0755"])
    def test_a_namespace_that_looks_like_something_else_stays_a_string(self, namespace):
        # All legal DNS-1123 label names, and every one of them a bool, an int or
        # an octal to a YAML parser.
        rendered = objects(k8s_options=K8sOptions(namespace=namespace))
        for doc in rendered.values():
            assert doc["metadata"].get("namespace", namespace) == namespace
        assert job_env(rendered)["NAMESPACE"] == namespace

    def test_an_all_digit_revision_stays_a_string(self, monkeypatch):
        # 16 hex digits are all decimal about once in four thousand, so this is
        # rare rather than impossible — and it would take down every apply for
        # that one configuration.
        monkeypatch.setattr(bootstrap, "applied_revision", lambda *a, **k: "1" * 16)
        assert job_env(objects())["DESIRED_REVISION"] == "1" * 16


class TestOwnership:
    def test_the_token_secret_survives_a_helm_prune(self):
        # A cluster whose chart used to create this Secret has it in the previous
        # release manifest and not in the new one, which is what Helm prunes.
        # Losing it leaves running workers alive and every new pod unable to
        # start: it is mounted with `optional: false`.
        secret = objects()["Secret/registration-token"]
        assert secret["metadata"]["annotations"]["helm.sh/resource-policy"] == "keep"

    def test_both_namespaces_are_created(self):
        rendered = objects()
        namespaces = {
            doc["metadata"]["name"]
            for doc in rendered.values()
            if doc["kind"] == "Namespace"
        }
        assert namespaces == {"gpustack-system", "gpustack-1"}

    def test_pull_credentials_reach_the_namespace_the_job_pulls_from(self):
        # A Job's own imagePullSecrets resolve in the namespace it runs in, so
        # this is what a private registry needs to get the operator image the
        # Job runs — separately from the credentials the release itself uses.
        docs = [
            doc
            for doc in yaml.safe_load_all(
                render_bootstrap(
                    config(
                        k8s_options=K8sOptions(
                            image_credentials=[
                                ImageCredential(
                                    registry="r.io", username="u", password="p"
                                )
                            ]
                        )
                    )
                )
            )
            if doc
        ]
        job = next(doc for doc in docs if doc["kind"] == "Job")
        referenced = {
            entry["name"]
            for entry in job["spec"]["template"]["spec"]["imagePullSecrets"]
        }
        assert referenced, "the Job pulls with the cluster's credentials"

        for name in referenced:
            namespaces = {
                doc["metadata"]["namespace"]
                for doc in docs
                if doc["kind"] == "Secret" and doc["metadata"]["name"] == name
            }
            assert (
                job["metadata"]["namespace"] in namespaces
            ), f"{name} is missing from the namespace the Job pulls from"

    def test_the_job_is_not_confined_by_the_cluster_node_selector(self):
        # It installs the release, so it runs before anything the release
        # deploys exists. A selector naming a label the release produces — an
        # NFD one being the obvious way to write "only GPU nodes" — would leave
        # this Job Pending on the labeller it is about to install.
        rendered = objects(
            k8s_options=K8sOptions(
                node_selector={"feature.node.kubernetes.io/pci-10de.present": "true"}
            )
        )
        job = rendered[f"Job/{named(rendered, 'Job')}"]
        assert "nodeSelector" not in job["spec"]["template"]["spec"]

    def test_the_grant_is_shared_and_therefore_not_revoked(self):
        # cluster-admin, and one binding per release rather than per rendering —
        # so a Job that deleted it on the way out could strip a concurrent newer
        # Job of the permissions it is installing with, and nothing would
        # recreate it. Revoking would not be worth that even if it were free:
        # the release namespace holds three permanent cluster-admin
        # ServiceAccounts the chart creates (the operator, its device managers,
        # its migration hook) alongside a worker that may create Pods there, so
        # the reachable privilege there is the chart's to narrow, not this Job's.
        rendered = objects()
        binding = rendered[f"ClusterRoleBinding/{BOOTSTRAP_NAME}"]
        assert binding["roleRef"]["name"] == "cluster-admin"
        assert binding["metadata"]["name"] == BOOTSTRAP_NAME

        script = (
            pathlib.Path(__file__).resolve().parents[2]
            / "gpustack"
            / "k8s"
            / "bootstrap.sh"
        ).read_text()
        assert "clusterrolebinding/${BINDING}" not in script


class TestBootstrapWait:
    def test_wait_precedes_release_status_and_ownership_checks(self):
        wait = SCRIPT.index("\nwait_for_previous_bootstrap\n")
        assert wait < SCRIPT.index("helm status ")
        render = SCRIPT.index("helm template ")
        assert wait < render
        # Hook RBAC from an interrupted install has no release ownership.
        # Helm recreates it at hook time, so it must not enter the preflight.
        assert "--no-hooks" in SCRIPT[render : SCRIPT.index('>"${rendered}"', render)]

    @staticmethod
    def _run(scenario):
        bash = shutil.which("bash")
        if bash is None or shutil.which("jq") is None:
            pytest.skip("bash and jq are required")

        def pod(job, state):
            return {
                "metadata": {
                    "ownerReferences": [
                        {"name": job, "kind": "Job", "controller": True}
                    ]
                },
                "status": {"containerStatuses": [{"name": "install", "state": state}]},
            }

        previous = named(objects(), "Job")
        current = objects()
        running = {"running": {}}
        others = [
            pod(named(current, "Job"), running),
            pod(f"{BOOTSTRAP_NAME}-custom", running),
            pod(bootstrap._job_name(bootstrap._rendering_stamp()), {"terminated": {}}),
        ]
        # Exercise both shipped helpers, including the stamp check on each poll.
        start = SCRIPT.index("exit_if_overtaken() {")
        end = SCRIPT.index("\nwait_for_previous_bootstrap\n", start)
        commands = r"""
set -euo pipefail
waits=0
log() { echo "$*"; }
sleep() {
  echo "sleep $1"
  (( waits += 1 ))
  (( waits <= 3 )) || exit 1
}
kubectl() {
  case "$1 $2" in
    "get configmap/$BOOTSTRAP_CONFIGMAP")
      if [[ "$scenario" == overtaken && $waits -gt 0 ]]; then
        echo "$new_stamp"
      else
        echo "$RENDERED_AT"
      fi ;;
    "get pods")
      echo "$*" >&2
      if [[ "$scenario" == transient && $waits -eq 0 ]]; then
        return 1
      elif (( waits < 2 )); then
        echo "$busy"
      else
        echo "$idle"
      fi ;;
    *) exit 1 ;;
  esac
}
"""
        result = subprocess.run(
            [bash, "-s"],
            input=commands
            + SCRIPT[start:end]
            + "\nwait_for_previous_bootstrap\necho ready\n",
            env={
                **os.environ,
                **job_env(current),
                "scenario": scenario,
                "new_stamp": bootstrap._rendering_stamp(),
                "busy": json.dumps({"items": [pod(previous, running), *others]}),
                "idle": json.dumps({"items": others}),
            },
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        )
        assert "--selector batch.kubernetes.io/job-name" in result.stderr
        assert "--field-selector=status.phase=Running" in result.stderr
        return result.stdout.splitlines(), previous

    def test_waits_only_for_another_running_installer(self):
        lines, previous = self._run("running")
        assert lines == [
            f"waiting for previous bootstrap Job(s) to exit: {previous}",
            "sleep 5",
            "sleep 5",
            "ready",
        ]

    def test_failed_pod_listing_retries_before_proceeding(self):
        lines, previous = self._run("transient")
        assert "retrying" in lines[0]
        assert lines[1:] == [
            "sleep 5",
            f"waiting for previous bootstrap Job(s) to exit: {previous}",
            "sleep 5",
            "ready",
        ]

    def test_newer_manifest_ends_the_wait_without_installing(self):
        lines, _ = self._run("overtaken")
        assert lines.count("sleep 5") == 1
        assert "a later manifest" in lines[-1]
        assert "ready" not in lines


class TestUnrenderedWorkerCleanup:
    """`remove_unrendered_workers` decides, from the release's rendered
    manifest, which worker DaemonSets to delete. Both invariants here guard
    the same failure: a worker the chart *does* render being deleted because
    the rendered set understated it."""

    def test_a_failed_read_skips_the_cleanup_rather_than_acting_on_partial_output(self):
        # `kubectl create --dry-run=client` can emit objects before failing,
        # so an `|| true` would hand the delete below a truncated set — the
        # workers missing from it read as stale. The pipeline must carry its
        # failure out (pipefail inside the substitution, nothing swallowing
        # the status) and the caller must treat it as "read nothing".
        body = unrendered_workers_body()
        pipeline = body[body.index("if ! rendered=$(") : body.index("); then")]
        assert "set -o pipefail" in pipeline
        assert "|| true" not in pipeline

    def test_the_rendered_set_collects_daemonsets_only(self):
        # The chart keeps rendering same-named objects of other kinds — the
        # `gpustack-worker` ServiceAccount survives `worker.cpuEnabled=false` —
        # so a name collected from any kind would mark the retired CPU worker
        # rendered and spare the legacy DaemonSet.
        body = unrendered_workers_body()
        pipeline = body[body.index("if ! rendered=$(") : body.index("); then")]
        assert '"DaemonSet"' in pipeline

    def test_an_empty_but_successful_read_is_a_valid_empty_set(self):
        # A release with every worker switched off renders no DaemonSet at all;
        # conflating that with an unreadable manifest would keep the legacy
        # worker DaemonSets running unmanaged forever. Only a failed read
        # skips, so no `-z "${rendered}"` guard may return before the delete.
        assert '[[ -z "${rendered}" ]]' not in unrendered_workers_body()

    def test_the_already_deployed_path_guards_the_cleanup_with_the_stamp(self):
        # The no-op path lists DaemonSets against the deployed release's
        # manifest, so an overtaken Job on it can delete a worker a newer
        # manifest has just re-enabled — the same race the post-install
        # cleanup's guard closes.
        start = SCRIPT.index('"release is already at revision')
        block = SCRIPT[start : SCRIPT.index("exit 0", start)]
        assert "exit_if_overtaken" in block

    def test_the_jq_filter_answers_daemonset_names_only(self):
        # Fed the shipped program, a List mixing a same-named ServiceAccount
        # with a worker DaemonSet yields the DaemonSet alone.
        listing = {
            "kind": "List",
            "items": [
                {
                    "kind": "ServiceAccount",
                    "metadata": {"name": "gpustack-worker"},
                },
                {
                    "kind": "DaemonSet",
                    "metadata": {"name": "gpustack-worker"},
                },
                {
                    "kind": "DaemonSet",
                    "metadata": {"name": "gpustack-worker-nvidia"},
                },
            ],
        }
        out = subprocess.run(
            ["jq", "-r", unrendered_workers_jq()],
            input=json.dumps(listing),
            capture_output=True,
            text=True,
            check=True,
        )
        # One name per line, ServiceAccount name absent: with it present the
        # legacy CPU worker DaemonSet would never be cleaned up.
        assert out.stdout.split() == ["gpustack-worker", "gpustack-worker-nvidia"]

    def test_the_jq_filter_drops_a_single_non_daemonset_document(self):
        # `kubectl create -o json` emits a bare object, not a List, when the
        # manifest holds one document; the else-branch must filter by kind
        # too, or a lone ServiceAccount would count as a rendered worker.
        out = subprocess.run(
            ["jq", "-r", unrendered_workers_jq()],
            input=json.dumps(
                {"kind": "ServiceAccount", "metadata": {"name": "gpustack-worker"}}
            ),
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout == ""


class TestPodSecurityAdmission:
    """PSA is enforced by the API server at Pod *creation*: a Pod that does not
    fit its namespace's level is rejected outright, not left Pending. So an
    unlabelled namespace does not degrade GPUStack — it stops the install at the
    first Pod, with an error that reads like a bug.

    Both namespaces need `privileged`, for different reasons. The system one
    holds the worker DaemonSet, which mounts host paths, shares host namespaces
    and runs privileged containers. The cluster owner's is a workload namespace:
    model, cache service and benchmark Pods land there, and they need host
    networking, hostPort, host IPC and device mounts — the KV transfer plane of
    a disaggregated deployment needs all four at once.
    """

    # The shipped constant, not a copy of it. A test that restates the labels
    # passes whatever the manifest and `cluster_apis` happen to agree on, which
    # is the one thing it is here to check.
    LABELS = NAMESPACE_LABELS

    @staticmethod
    def namespaces(rendered: Dict[str, dict]) -> Dict[str, dict]:
        return {
            k.split("/", 1)[1]: v
            for k, v in rendered.items()
            if k.startswith("Namespace/")
        }

    def test_every_namespace_the_manifest_creates_is_labelled(self):
        """Asserted over *every* Namespace rather than the two by name, so a
        namespace added later cannot quietly skip it."""
        namespaces = self.namespaces(objects())
        assert namespaces, "the manifest must still create its namespaces"
        for name, doc in namespaces.items():
            labels = doc["metadata"].get("labels") or {}
            missing = {k: v for k, v in self.LABELS.items() if labels.get(k) != v}
            assert not missing, f"namespace {name} is missing {sorted(missing)}"

    def test_all_three_keys_are_set_not_just_enforce(self):
        """`enforce` alone leaves `warn`/`audit` on the cluster default, so every
        Pod creation still returns a warning and writes an audit annotation —
        noise that hides the real ones."""
        for name, doc in self.namespaces(objects()).items():
            labels = doc["metadata"].get("labels") or {}
            keys = [k for k in labels if k.startswith("pod-security.kubernetes.io/")]
            assert len(keys) == 3, f"namespace {name} sets {sorted(keys)}"

    def test_the_cluster_owner_namespace_is_among_them(self):
        """The workload namespace is the one a disaggregated group's Pods land
        in, and it is the one `ClusterOps.create_namespace` does not cover —
        nothing routes the manifest's namespaces through it."""
        rendered = objects(cluster_owner_principal_identifier="42")
        owner = [n for n in self.namespaces(rendered) if n != config().namespace]
        assert owner, "the cluster owner's namespace must still be rendered"
        for name in owner:
            labels = rendered[f"Namespace/{name}"]["metadata"]["labels"]
            assert labels["pod-security.kubernetes.io/enforce"] == "privileged"


def test_the_manifest_and_the_api_apply_the_same_labels():
    """Two places create namespaces — this manifest for the system and
    cluster-owner ones, and `ClusterOps.create_namespace` for every
    `gpustack-<org>` beyond them. A label in one and not the other leaves a
    whole family of namespaces rejecting the Pods GPUStack puts in them, and
    the template used to carry its own copy with a comment asking that they be
    kept in step by hand."""
    from gpustack.gpu_instances.cluster_apis import _NAMESPACE_LABELS

    assert _NAMESPACE_LABELS is NAMESPACE_LABELS

    for name, doc in TestPodSecurityAdmission.namespaces(objects()).items():
        labels = doc["metadata"].get("labels") or {}
        assert {
            k: v for k, v in labels.items() if k.startswith("pod-security.")
        } == NAMESPACE_LABELS, name
