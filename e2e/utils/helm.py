"""k3s provisioning and Helm operations for the Helm e2e suites."""

import hashlib
import json
import logging
import re
import shlex
import time
from typing import Dict, List, Optional, Tuple

from e2e.utils.config import HelmConfig
from e2e.utils.ssh import SSHExecutor

logger = logging.getLogger(__name__)

# Root-owned kubeconfig of a script-installed k3s; commands run with sudo,
# and the explicit KUBECONFIG covers hosts where kubectl is not the k3s
# wrapper binary
KUBECONFIG = "/etc/rancher/k3s/k3s.yaml"

K3S_INSTALL_URL = "https://get.k3s.io"
HELM_INSTALL_URL = "https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3"

# The Register Cluster bootstrap installs its worker-only release under
# this fixed name, in the server's namespace (docs/installation/helm.md);
# cleanup has to clear its leftovers alongside the suite's own release
BOOTSTRAP_RELEASE = "gpustack"

# Created at runtime by the operator rather than by the chart, so both the
# pre-install cleanup and the teardown delete them explicitly — otherwise a
# rerun collides with the leftovers of an aborted run. The operator creates
# the whole worker.gpustack.ai family dynamically (devices, instances,
# instancetypes, model*, kvcache*, topology...), so the CRDs are enumerated
# by group suffix rather than named
OPERATOR_CRD_SUFFIX = ".worker.gpustack.ai"
OPERATOR_APISERVICES = ("v1.gpustack.ai", "v1.worker.gpustack.ai")


def chart_version_for(version: str) -> str:
    """Chart version published for a GPUStack release version.

    Pack CI tags chart X.Y.Z for image tag vX.Y.Z, so the mapping strips
    the leading "v". Dev builds (0.0.0-dev.<sha>) publish no chart.

    Args:
        version: GPUStack release version, e.g. "v2.3.0".

    Returns:
        The chart version, e.g. "2.3.0".

    Raises:
        ValueError: The version has no published chart.
    """
    chart = version[1:] if version.startswith("v") else version
    if chart.startswith("0.0.0-dev") or not re.match(r"\d+\.\d+\.\d+", chart):
        raise ValueError(
            f"No published chart for version {version!r}; pin a release version"
        )
    return chart


class HelmClusterError(Exception):
    """Helm/k3s cluster operation error."""

    pass


def worker_sets(config: HelmConfig, enable_worker: bool) -> Dict[str, str]:
    """--set overrides enabling workers and the configured GPU vendors."""
    sets = {}
    if enable_worker:
        sets["worker.enabled"] = "true"
        if config.gpu_vendors:
            sets["worker.gpuVendors"] = "{%s}" % config.gpu_vendors
    # Port overrides apply to the server-only shape too: an upgrade that
    # later turns the worker on must not move its ports mid-stream
    if config.worker_port:
        sets["worker.port"] = str(config.worker_port)
    if config.worker_metrics_port:
        sets["worker.metricsPort"] = str(config.worker_metrics_port)
    return sets


class HelmCluster:
    """A k3s cluster plus GPUStack chart releases, driven over SSH.

    All helm/kubectl commands run on the provisioning host (over SSH when
    helm.host is configured, locally otherwise), with sudo whenever the k3s
    kubeconfig requires it (root-owned on script-installed clusters; hosts
    exposing a readable kubeconfig run them directly).
    """

    def __init__(self, config: HelmConfig):
        self.config = config
        self.executor = SSHExecutor(config.host, config.port)
        # Whether this session installed k3s itself and therefore owns its
        # removal; an "existing" cluster is never uninstalled
        self.installed_k3s = False
        # Whether cluster commands need sudo; decided in ensure_ready once
        # the cluster is reachable. Provisioning steps (k3s install, helm
        # binary install, k3s removal) always run with sudo regardless
        self.ops_sudo = True

    # ---------- command helpers ----------

    def kubectl(
        self,
        args: List[str],
        timeout: int = 180,
        check: bool = True,
        input: str = None,
    ):
        """Run kubectl against the k3s kubeconfig on the cluster host."""
        command = ["env", f"KUBECONFIG={KUBECONFIG}", "kubectl", *args]
        return self.executor.run(
            command, timeout=timeout, check=check, sudo=self.ops_sudo, input=input
        )

    def helm(self, args: List[str], timeout: int = 900, check: bool = True):
        """Run helm against the k3s kubeconfig on the cluster host."""
        command = ["env", f"KUBECONFIG={KUBECONFIG}", "helm", *args]
        return self.executor.run(
            command, timeout=timeout, check=check, sudo=self.ops_sudo
        )

    # ---------- provisioning ----------

    def ensure_ready(self) -> None:
        """Make the cluster and the helm binary usable.

        k3s provisioning installs the pinned version with traefik disabled
        (its LoadBalancer competes with the bundled Higress gateway for the
        host's 80/443); the existing mode only verifies connectivity.
        """
        if self.config.provision == "k3s":
            if self._command_missing("k3s"):
                self._install_k3s()
                self.installed_k3s = True
            else:
                self._detect_ops_sudo()
            self._wait_nodes_ready()
        else:
            self._detect_ops_sudo()
            result = self.kubectl(["get", "nodes"], timeout=60, check=False)
            if result.returncode != 0:
                raise HelmClusterError(
                    f"No usable k3s on {self.config.host or 'localhost'}: "
                    f"{result.stderr.strip()}"
                )
        self._ensure_helm()

    def _detect_ops_sudo(self) -> None:
        """Pick the sudo mode for cluster commands on a pre-existing k3s.

        A script-installed k3s keeps its kubeconfig root-only, so its
        commands run with sudo; a host that exposes a readable kubeconfig
        lets the SSH user drive kubectl directly, which is the only
        workable mode where that user has no passwordless sudo. The probe
        runs without sudo, so a root-only kubeconfig keeps the default.
        """
        probe = self.executor.run(
            ["env", f"KUBECONFIG={KUBECONFIG}", "kubectl", "get", "nodes"],
            timeout=60,
            check=False,
        )
        self.ops_sudo = probe.returncode != 0
        mode = "sudo" if self.ops_sudo else "direct (readable kubeconfig)"
        logger.info(f"Cluster commands on {self.config.host or 'localhost'} run {mode}")

    def _command_missing(self, name: str) -> bool:
        result = self.executor.run(["bash", "-c", f"command -v {name}"], check=False)
        return result.returncode != 0

    def _install_k3s(self) -> None:
        version = self.config.k3s_version
        extra = "--disable=traefik" if self.config.disable_traefik else ""
        logger.info(f"Installing k3s {version} on {self.config.host or 'localhost'}")
        script = (
            f"curl -sfL {K3S_INSTALL_URL} | sudo env "
            f"INSTALL_K3S_VERSION={shlex.quote(version)} "
            f"INSTALL_K3S_EXEC={shlex.quote(extra)} sh -"
        )
        result = self.executor.run(
            ["bash", "-c", script],
            timeout=900,
            check=False,
            on_line=lambda line: logger.info(f"k3s install: {line}"),
        )
        if result.returncode != 0:
            raise HelmClusterError(
                f"k3s installation failed ({result.returncode}): "
                f"{result.stdout}\n{result.stderr}"
            )

    def _wait_nodes_ready(self, timeout: int = 300) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = self.kubectl(
                [
                    "get",
                    "nodes",
                    "-o",
                    "jsonpath={range .items[*]}"
                    '{.status.conditions[?(@.type=="Ready")].status}{"\\n"}{end}',
                ],
                timeout=60,
                check=False,
            )
            statuses = [
                line.strip() for line in result.stdout.splitlines() if line.strip()
            ]
            if statuses and all(status == "True" for status in statuses):
                return
            time.sleep(10)
        raise HelmClusterError(
            f"k3s nodes not Ready within {timeout}s on {self.config.host}"
        )

    def _ensure_helm(self) -> None:
        if not self._command_missing("helm"):
            return
        logger.info(
            f"Installing helm {self.config.helm_version} "
            f"on {self.config.host or 'localhost'}"
        )
        script = (
            f"curl -fsSL {HELM_INSTALL_URL} | sudo env "
            f"DESIRED_VERSION={shlex.quote(self.config.helm_version)} sh"
        )
        result = self.executor.run(
            ["bash", "-c", script],
            timeout=600,
            check=False,
            on_line=lambda line: logger.info(f"helm install: {line}"),
        )
        if result.returncode != 0:
            raise HelmClusterError(
                f"helm installation failed ({result.returncode}): "
                f"{result.stdout}\n{result.stderr}"
            )

    # ---------- chart release lifecycle ----------

    def app_version(self, chart_version: str) -> str:
        """appVersion a published chart carries (the server version it pins).

        For release charts this equals the chart version without the "v";
        dev charts diverge (chart 2.3.0-dev.<sha> carries appVersion
        v2.3-dev), so version assertions use this value, not the chart
        version string.
        """
        result = self.helm(
            [
                "show",
                "chart",
                self.config.chart,
                "--version",
                chart_version,
            ],
            timeout=120,
        )
        for line in result.stdout.splitlines():
            if line.startswith("appVersion:"):
                return line.split(":", 1)[1].strip()
        raise HelmClusterError(f"No appVersion in chart metadata for {chart_version}")

    def install_release(
        self,
        chart_version: str,
        sets: Optional[Dict[str, str]] = None,
    ) -> None:
        """Install the GPUStack chart release on a clean slate.

        Leftovers of an aborted previous run (the release, its namespace,
        the operator's runtime-created CRDs and APIServices) are removed
        first so reruns cannot collide with them.
        """
        self.cleanup_release()
        args = [
            "upgrade",
            "--install",
            self.config.release,
            self.config.chart,
            "--version",
            chart_version,
            "-n",
            self.config.namespace,
            "--create-namespace",
            # Marks the release as suite-owned so cleanup can refuse a
            # deployment it did not make (the defaults match the product
            # install, so name alone proves nothing).
            "--labels",
            f"{self.OWNERSHIP_LABEL}=true",
            "--timeout",
            f"{self.config.install_timeout}s",
        ]
        for key, value in (sets or {}).items():
            args += ["--set", f"{key}={value}"]
        if self.config.values_file:
            args += ["-f", self.config.values_file]
        logger.info(
            f"helm install {self.config.release} chart {self.config.chart} "
            f"version {chart_version}"
        )
        self.helm(args, timeout=self.config.install_timeout + 300)
        self.kubectl(
            [
                "label",
                "namespace",
                self.config.namespace,
                f"{self.OWNERSHIP_LABEL}=true",
                "--overwrite",
            ],
            timeout=60,
            check=False,
        )

    def upgrade_release(
        self,
        chart_version: str,
        sets: Optional[Dict[str, str]] = None,
    ) -> None:
        """Upgrade the installed release to another chart version.

        Unlike install_release this starts from the existing release (no
        cleanup pass, no --install fallback), so a missing release fails
        instead of silently reinstalling.
        """
        args = [
            "upgrade",
            self.config.release,
            self.config.chart,
            "--version",
            chart_version,
            "-n",
            self.config.namespace,
            "--labels",
            f"{self.OWNERSHIP_LABEL}=true",
            "--timeout",
            f"{self.config.install_timeout}s",
        ]
        for key, value in (sets or {}).items():
            args += ["--set", f"{key}={value}"]
        if self.config.values_file:
            args += ["-f", self.config.values_file]
        logger.info(f"helm upgrade {self.config.release} to {chart_version}")
        self.helm(args, timeout=self.config.install_timeout + 300)

    # Cluster-scoped kinds the operator stack creates outside helm's
    # tracked manifest (applied by its migrate hook and crds/ machinery);
    # they carry the release annotation but uninstall never deletes them,
    # and their webhooks can intercept other deletions, so they go first
    STALE_CLUSTER_KINDS = (
        "validatingwebhookconfiguration",
        "mutatingwebhookconfiguration",
        "clusterrole",
        "clusterrolebinding",
        "runtimeclass",
        "csidriver",
    )

    OWNERSHIP_LABEL = "gpustack.io/e2e-owned"

    def cleanup_release(self) -> None:
        """Remove the chart release and every cluster object it left behind.

        A release or namespace the suite cannot be attributed to is refused
        instead of removed: the default release and namespace match the
        documented product install, so an unconditional cleanup would
        delete a real deployment. Suite installs label both the release and
        the namespace; leftovers of an aborted suite run keep those labels,
        and foreign labels or failed listings refuse cleanup.

        Best-effort on every object, and non-blocking wherever Kubernetes
        would wait out a finalizer. Survivors of a plain ``helm uninstall``
        that have to be removed explicitly:

        - Objects the operator created at runtime (worker.gpustack.ai CRDs,
          aggregated APIServices); their custom resources carry finalizers
          only it clears, so the CRDs are deleted with ``--wait=false`` and
          their finalizers patched away.
        - Cluster-scoped objects applied by the operator stack's crds/
          directories and migrate hook (Kueue/NFD/Higress CRDs, csi/kueue
          ClusterRoles, webhook configurations, RuntimeClasses): they carry
          the helm ownership annotation but no release manifest tracks
          them, so uninstall keeps them — and the Register-Cluster
          bootstrap then refuses to render objects another release
          "owns".

        The namespace deletion is given a bounded window to finish on its
        own; force-finalization — which can drop the namespace object
        before its contents are gone — only runs once that window shows
        the namespace stuck in Terminating. The cleanup returns only once
        the namespace is actually gone, so the next install never lands
        in a terminating namespace.
        """
        namespace = self.config.namespace
        if not self._release_is_ours(namespace):
            raise HelmClusterError(
                f"Release {self.config.release} in namespace {namespace} was "
                "not installed by this suite (no "
                f"{self.OWNERSHIP_LABEL} label); refusing to clean it up"
            )
        self.helm(
            ["uninstall", self.config.release, "-n", namespace],
            timeout=300,
            check=False,
        )
        for apiservice in OPERATOR_APISERVICES:
            self.kubectl(
                ["delete", "apiservice", apiservice, "--ignore-not-found"],
                timeout=60,
                check=False,
            )
        for kind in self.STALE_CLUSTER_KINDS:
            for name in self._release_annotated_names(kind):
                self.kubectl(
                    ["delete", kind, name, "--ignore-not-found"],
                    timeout=60,
                    check=False,
                )
        # Namespaced leftovers outside the release namespace: kueue's
        # visibility-server auth reader RoleBinding lands in kube-system
        # via the crds/ machinery, so the namespace teardown below never
        # reaches it, and its helm ownership annotation then makes the
        # next Register-Cluster bootstrap refuse to render
        for kind in ("role", "rolebinding"):
            for item_namespace, name in self._release_annotated_namespaced(kind):
                self.kubectl(
                    ["delete", kind, name, "-n", item_namespace, "--ignore-not-found"],
                    timeout=60,
                    check=False,
                )
        for crd in self._stale_crd_names():
            self.kubectl(
                ["delete", "crd", crd, "--ignore-not-found", "--wait=false"],
                timeout=60,
                check=False,
            )
            # CRs whose finalizer waited on the now-gone operator block the
            # CRD deletion; patching the CRD's own finalizer empties it out
            self.kubectl(
                [
                    "patch",
                    f"crd/{crd}",
                    "--type=merge",
                    "-p",
                    '{"metadata":{"finalizers":[]}}',
                ],
                timeout=60,
                check=False,
            )
        self.kubectl(
            ["delete", "namespace", namespace, "--ignore-not-found", "--wait=false"],
            timeout=60,
            check=False,
        )
        try:
            # A delete with --wait=false normally completes on its own once
            # its contents finish; finalization can drop the namespace
            # object before its contents are gone, so it is reserved for a
            # namespace stuck past this bounded window.
            self._wait_namespace_gone(namespace, timeout=45)
            return
        except HelmClusterError:
            pass
        self._force_finalize_namespace(namespace)
        self._wait_namespace_gone(namespace)

    def _release_is_ours(self, namespace: str) -> bool:
        """Whether the releases and namespace here belong to this suite.

        Cleanup touches namespace-wide and cluster-wide operator objects,
        so both the configured release and the fixed-name Register Cluster
        bootstrap release (``gpustack``) are attributed with ``--all``
        (which includes pending releases). Every ``helm list`` must
        succeed and parse: a failed or unreadable listing refuses cleanup
        rather than risking a foreign deployment.

        A release without our ownership label is attributable only when it
        is the bootstrap release inside a namespace the suite already owns
        (our server created it via Register Cluster). The namespace itself
        must either be absent (explicit NotFound), carry our ownership
        label, or contain a suite-owned release.

        Operator CRDs and APIServices are cluster-scoped and shared: refuse
        when another namespace holds a GPUStack release, or when such CRDs /
        APIServices exist with no suite-owned release or suite label here.
        """
        base_args = ["list", "-A", "--all"]
        listing = self.helm(base_args + ["-o", "json"], timeout=60, check=False)
        owned = self.helm(
            base_args + ["--selector", f"{self.OWNERSHIP_LABEL}=true", "-o", "json"],
            timeout=60,
            check=False,
        )
        all_refs = self._listed_release_refs(listing, namespace)
        owned_refs = self._listed_release_refs(owned, namespace)
        if all_refs is None or owned_refs is None:
            logger.warning(
                "Could not attribute helm releases across namespaces from "
                "list output; refusing cleanup"
            )
            return False

        ns_state = self._namespace_state(namespace)
        if ns_state is None:
            return False
        namespace_exists, namespace_labeled = ns_state
        local_owned_refs = {(ns, name) for ns, name, _ in owned_refs if ns == namespace}
        namespace_owned = namespace_labeled or bool(local_owned_refs)
        if namespace_exists and not namespace_owned:
            logger.warning(
                f"Namespace {namespace} exists without suite ownership; "
                "refusing cleanup"
            )
            return False

        for ref_ns, name, chart in all_refs:
            if ref_ns != namespace:
                if self._is_gpu_release(name, chart):
                    logger.warning(
                        f"Release {name} in namespace {ref_ns} shares cluster "
                        "operator CRDs/APIServices; refusing cleanup"
                    )
                    return False
                continue
            if name not in (self.config.release, BOOTSTRAP_RELEASE):
                continue
            if (ref_ns, name) in local_owned_refs:
                continue
            if name == BOOTSTRAP_RELEASE and namespace_owned:
                continue
            logger.warning(f"Release {name} in {namespace} is not suite-owned")
            return False

        if not namespace_owned and self._unowned_operator_objects_present():
            logger.warning(
                "Operator CRDs/APIServices exist with no suite-owned release "
                f"or suite label in {namespace}; refusing cleanup"
            )
            return False
        return True

    def _namespace_state(self, namespace: str) -> Optional[Tuple[bool, bool]]:
        """(exists, suite_labeled), or None when cleanup must refuse."""
        ns_result = self.kubectl(
            ["get", "namespace", namespace, "-o", "json"],
            timeout=60,
            check=False,
        )
        if ns_result.returncode != 0:
            err = f"{ns_result.stderr}\n{ns_result.stdout}".lower()
            if "not found" in err or "notfound" in err:
                return False, False
            logger.warning(
                f"Namespace {namespace} lookup failed: {ns_result.stderr.strip()}"
            )
            return None
        try:
            labels = (json.loads(ns_result.stdout) or {}).get("metadata", {}).get(
                "labels"
            ) or {}
        except ValueError:
            logger.warning(f"Unreadable namespace {namespace} metadata")
            return None
        return True, labels.get(self.OWNERSHIP_LABEL) == "true"

    def _unowned_operator_objects_present(self) -> bool:
        """True when operator CRDs/APIServices exist or cannot be ruled out."""
        crds = self.kubectl(["get", "crd", "-o", "name"], timeout=60, check=False)
        if crds.returncode != 0:
            logger.warning("Could not list CRDs; refusing cleanup")
            return True
        if any(
            line.strip().endswith(OPERATOR_CRD_SUFFIX)
            for line in crds.stdout.splitlines()
        ):
            return True
        apiservices = self.kubectl(
            ["get", "apiservice", "-o", "name"], timeout=60, check=False
        )
        if apiservices.returncode != 0:
            logger.warning("Could not list APIServices; refusing cleanup")
            return True
        return any(
            line.strip().split("/", 1)[-1] in OPERATOR_APISERVICES
            for line in apiservices.stdout.splitlines()
        )

    def _is_gpu_release(self, name: str, chart: str) -> bool:
        return name in (
            self.config.release,
            BOOTSTRAP_RELEASE,
        ) or chart.startswith("gpustack")

    @staticmethod
    def _listed_release_refs(
        result, default_namespace: str
    ) -> Optional[List[Tuple[str, str, str]]]:
        if result.returncode != 0:
            return None
        try:
            entries = json.loads(result.stdout)
        except ValueError:
            return None
        if entries is None:
            return []
        if not isinstance(entries, list):
            return None
        refs = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                return None
            ns = entry.get("namespace") or default_namespace
            if not isinstance(ns, str):
                return None
            chart = entry.get("chart") or ""
            if not isinstance(chart, str):
                return None
            refs.append((ns, entry["name"], chart))
        return refs

    def _is_our_release_annotation(self, annotations: dict) -> bool:
        ours = {self.config.release, BOOTSTRAP_RELEASE}
        return (
            annotations.get("meta.helm.sh/release-name") in ours
            and annotations.get("meta.helm.sh/release-namespace")
            == self.config.namespace
        )

    def _release_annotated_names(self, kind: str) -> List[str]:
        """Names of ``kind`` objects carrying this suite's helm ownership."""
        result = self.kubectl(["get", kind, "-o", "json"], timeout=60, check=False)
        if result.returncode != 0:
            return []
        try:
            items = json.loads(result.stdout).get("items") or []
        except ValueError:
            return []
        names = []
        for item in items:
            metadata = item.get("metadata", {})
            annotations = metadata.get("annotations") or {}
            if self._is_our_release_annotation(annotations):
                name = metadata.get("name", "")
                if name:
                    names.append(name)
        return names

    def _release_annotated_namespaced(self, kind: str) -> List[tuple]:
        """(namespace, name) pairs of ``kind`` carrying our helm ownership."""
        result = self.kubectl(
            ["get", kind, "-A", "-o", "json"], timeout=60, check=False
        )
        if result.returncode != 0:
            return []
        try:
            items = json.loads(result.stdout).get("items") or []
        except ValueError:
            return []
        pairs = []
        for item in items:
            metadata = item.get("metadata", {})
            annotations = metadata.get("annotations") or {}
            if self._is_our_release_annotation(annotations):
                name, namespace = metadata.get("name", ""), metadata.get(
                    "namespace", ""
                )
                if name and namespace:
                    pairs.append((namespace, name))
        return pairs

    def _stale_crd_names(self) -> List[str]:
        """CRDs this run must remove: the operator group, plus helm-owned.

        The operator's worker.gpustack.ai family is enumerated by suffix;
        everything else is matched by the helm ownership annotation of the
        releases this suite manages, which covers the crds/-directory
        leftovers (Kueue, NFD, Higress) that uninstall keeps.
        """
        result = self.kubectl(["get", "crd", "-o", "name"], timeout=60, check=False)
        suffix_names = []
        if result.returncode == 0:
            # kubectl prints "<resource>.<group>/<name>"; the resource part
            # is the long form for CRDs on current kubectl versions
            suffix_names = [
                line.strip().split("/", 1)[-1]
                for line in result.stdout.splitlines()
                if line.strip().endswith(OPERATOR_CRD_SUFFIX)
            ]
        return sorted(set(suffix_names) | set(self._release_annotated_names("crd")))

    def _wait_namespace_gone(self, namespace: str, timeout: int = 90) -> None:
        """Block until the namespace object is gone after force-finalizing.

        A terminating namespace rejects new content, so installing into it
        fails fast with "unable to create new content ... because it is
        being terminated"; the object disappears shortly after its
        finalizers are cleared, and this wait covers exactly that window.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = self.kubectl(
                ["get", "namespace", namespace], timeout=30, check=False
            )
            if result.returncode != 0:
                return
            time.sleep(5)
        raise HelmClusterError(
            f"Namespace {namespace} still present after {timeout}s of cleanup; "
            "not installing into a possibly terminating namespace"
        )

    def _force_finalize_namespace(self, namespace: str) -> None:
        """Clear a stuck namespace's finalizers through the finalize API.

        A namespace whose content is gone but whose finalizers reference
        deleted APIs stays Terminating; replacing the finalize subresource
        with an empty list removes it immediately. Harmless on a namespace
        that is already gone.
        """
        exists = self.kubectl(["get", "namespace", namespace], timeout=60, check=False)
        if exists.returncode != 0:
            return
        # A shell pipeline, not a kubectl subcommand: run it through the
        # executor with the same KUBECONFIG the kubectl/helm helpers use.
        script = (
            "kubectl get namespace " + shlex.quote(namespace) + " -o json "
            "| python3 -c \"import json,sys; d=json.load(sys.stdin); "
            "d['spec']['finalizers']=[]; json.dump(d,sys.stdout)\" "
            "| kubectl replace --raw "
            "/api/v1/namespaces/" + shlex.quote(namespace) + "/finalize -f -"
        )
        self.executor.run(
            ["env", f"KUBECONFIG={KUBECONFIG}", "bash", "-c", script],
            timeout=120,
            check=False,
            sudo=self.ops_sudo,
        )

    def rollout(self, resource: str, timeout: Optional[int] = None) -> None:
        """Wait for a workload's rollout to complete."""
        timeout = timeout or self.config.install_timeout
        self.kubectl(
            [
                "rollout",
                "status",
                resource,
                "-n",
                self.config.namespace,
                f"--timeout={timeout}s",
            ],
            timeout=timeout + 60,
        )

    # ---------- cluster state readers ----------

    def server_pod(self) -> str:
        """Pod name of the chart's single server replica."""
        return f"{self.config.release}-server-0"

    def initial_admin_password(self) -> str:
        """The bootstrap admin password the chart wrote into the server pod."""
        result = self.kubectl(
            [
                "exec",
                self.server_pod(),
                "-n",
                self.config.namespace,
                "--",
                "cat",
                "/var/lib/gpustack/initial_admin_password",
            ]
        )
        return result.stdout.strip()

    def server_url(self) -> str:
        """UI/API base URL through the gateway (Ingress on host port 80)."""
        host = self.executor.host
        return f"http://{host}"

    def node_ip(self) -> str:
        """Internal IP of the first cluster node."""
        result = self.kubectl(
            [
                "get",
                "nodes",
                "-o",
                "jsonpath="
                '{.items[0].status.addresses[?(@.type=="InternalIP")].address}',
            ]
        )
        return result.stdout.strip()

    def secret_digest(self, name: str) -> Optional[str]:
        """Stable digest of a Secret's data, or None when it is absent.

        The digest covers the sorted key=value data map, so it changes with
        any key or value change and survives nothing else.
        """
        result = self.kubectl(
            ["get", "secret", name, "-n", self.config.namespace, "-o", "json"],
            check=False,
        )
        if result.returncode != 0:
            return None
        import json

        data = json.loads(result.stdout).get("data") or {}
        encoded = "\n".join(f"{key}={value}" for key, value in sorted(data.items()))
        return hashlib.sha256(encoded.encode()).hexdigest()

    def pvc_creation_timestamp(self) -> Optional[str]:
        """creationTimestamp of the server data PVC, None when absent."""
        result = self.kubectl(
            [
                "get",
                "pvc",
                f"gpustack-data-dir-{self.config.release}-server-0",
                "-n",
                self.config.namespace,
                "-o",
                "jsonpath={.metadata.creationTimestamp}",
            ],
            check=False,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None
        return result.stdout.strip()

    def wait_crds_established(self, timeout: Optional[int] = None) -> None:
        """Wait for the operator's core CRDs to be registered and established."""
        timeout = timeout or self.config.install_timeout
        core_crds = (
            f"devices{OPERATOR_CRD_SUFFIX}",
            f"instances{OPERATOR_CRD_SUFFIX}",
            f"instancetypes{OPERATOR_CRD_SUFFIX}",
        )
        args = ["wait", "--for=condition=Established"]
        for crd in core_crds:
            args.append(f"crd/{crd}")
        args += [f"--timeout={timeout}s"]
        self.kubectl(args, timeout=timeout + 60)

    def wait_apiservices_available(self, timeout: Optional[int] = None) -> None:
        """Wait for the operator's aggregated APIServices to be Available."""
        timeout = timeout or self.config.install_timeout
        deadline = time.monotonic() + timeout
        for apiservice in OPERATOR_APISERVICES:
            while True:
                result = self.kubectl(
                    [
                        "get",
                        "apiservice",
                        apiservice,
                        "-o",
                        "jsonpath="
                        '{.status.conditions[?(@.type=="Available")].status}',
                    ],
                    check=False,
                )
                if result.stdout.strip() == "True":
                    break
                if time.monotonic() >= deadline:
                    raise HelmClusterError(
                        f"APIService {apiservice} not Available within {timeout}s"
                    )
                time.sleep(10)

    def restart_count(self) -> int:
        """Restart count of the server pod."""
        result = self.kubectl(
            [
                "get",
                "pod",
                self.server_pod(),
                "-n",
                self.config.namespace,
                "-o",
                "jsonpath={.status.containerStatuses[0].restartCount}",
            ],
            check=False,
        )
        try:
            return int(result.stdout.strip() or "0")
        except ValueError:
            return 0

    def get_instance_env(self, instance: str, namespace: str) -> str:
        """Rendered env list of a GPU instance CR, for edit-verification."""
        result = self.kubectl(
            [
                "get",
                "instance",
                instance,
                "-n",
                namespace,
                "-o",
                "jsonpath={.spec.env}",
            ],
            check=False,
        )
        return result.stdout.strip()

    # ---------- evidence and disposal ----------

    def failure_evidence(self) -> str:
        """Cluster-side state snapshot for the Allure report on failure."""
        sections = []
        commands = [
            ["get", "pods", "-n", self.config.namespace, "-o", "wide"],
            [
                "get",
                "events",
                "-n",
                self.config.namespace,
                "--sort-by=.lastTimestamp",
            ],
            ["get", "pvc", "-n", self.config.namespace],
            ["get", "nodes", "-o", "wide"],
            [
                "logs",
                self.server_pod(),
                "-n",
                self.config.namespace,
                "--tail=200",
            ],
        ]
        for args in commands:
            result = self.kubectl(args, timeout=60, check=False)
            sections.append(f"$ kubectl {' '.join(args)}\n{result.stdout}")
        sections.append(self._worker_pod_logs())
        return "\n\n".join(sections)

    def _worker_pod_logs(self) -> str:
        """Logs of the worker DaemonSet pods (not the operator's).

        A worker pod can sit Ready in Kubernetes while never registering
        with the server, and only its own logs say why; the operator
        deployment also matches a naive name grep, so it is excluded.
        """
        pods = self.kubectl(
            ["get", "pods", "-n", self.config.namespace, "-o", "name"],
            timeout=60,
            check=False,
        )
        sections = []
        for name in pods.stdout.split():
            pod = name.removeprefix("pod/")
            if "worker" not in pod or "operator" in pod:
                continue
            result = self.kubectl(
                ["logs", pod, "-n", self.config.namespace, "--tail=200"],
                timeout=60,
                check=False,
            )
            sections.append(
                f"$ kubectl logs {pod} -n {self.config.namespace} --tail=200\n"
                f"{result.stdout}"
            )
        return "\n\n".join(sections)

    def dispose(self, cleanup: bool) -> None:
        """Tear the cluster down, or leave it with removal instructions."""
        if not cleanup:
            logger.warning(
                "Cleanup disabled; leaving k3s and any release on %s in place "
                "(remove with: helm uninstall %s -n %s && sudo k3s-uninstall.sh)",
                self.config.host or "localhost",
                self.config.release,
                self.config.namespace,
            )
            return
        try:
            self.cleanup_release()
        except Exception as e:  # noqa: BLE001 - k3s removal must still happen
            logger.warning(f"Release cleanup failed (continuing to k3s): {e}")
        if self.installed_k3s:
            logger.info(f"Uninstalling k3s from {self.config.host}")
            self.executor.run(["k3s-killall.sh"], timeout=300, check=False, sudo=True)
            self.executor.run(["k3s-uninstall.sh"], timeout=600, check=False, sudo=True)
