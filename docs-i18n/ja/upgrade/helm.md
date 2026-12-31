---
translation_status: translated
---

# Helm によるアップグレード { #upgrade-via-helm }

Kubernetes ベースの GPUStack は、`helm upgrade` でアップグレードできます。

以下の手順は、Helm によるデプロイに初めて対応した GPUStack v2.2.0 以降にのみ適用されます。

!!! note

    Higress を使用した Kubernetes 上での GPUStack のデプロイとアップグレードは、現在**実験的機能**とされています。

!!! warning

    **最初にバックアップ：** アップグレードを始める前に、データベースのバックアップを強く推奨します。

    同梱の組み込み PostgreSQL を使用する場合、データはサーバーの PVC（`gpustack-data-dir-<release-name>-server-0`。デフォルトの `gpustack-server` リリースでは `gpustack-data-dir-gpustack-server-server-0`）に保存されます。これはサーバー Pod 内の `/var/lib/gpustack` にマウントされ、PostgreSQL のデータディレクトリはその下の `postgresql/data` です。アップグレード前にバックアップしてください。

    外部データベース（`server.externalDatabaseURL`）を使用する場合は、そのデータベースプロバイダーのバックアップ手順に従ってください。

!!! note

    Helm の values と `GPUSTACK_SYSTEM_SETTINGS_KEY` を含む Secret は、データベースとは別にバックアップしてください。

    現在のバージョンが設定画面に対応している場合は、まず現在のチャートバージョンと既存の設定で `helm upgrade` を実行し、[`--set-string server.environmentConfig.GPUSTACK_SYSTEM_SETTINGS_READ_ONLY=true`](../environment-variables.md#authentication-security) を指定します。すべてのサーバー Pod が読み取り専用モードで再起動してからバージョンを更新してください。

    全レプリカで同じキーとデプロイ設定を維持してください。デプロイ設定が停止されていないオンライン設定グループを上書きする場合、新しいレプリカは準備完了になる前に起動を中止します。競合する設定を元に戻して再試行してください。アップグレード中は読み取り専用を維持します。全サーバーの更新後に UI を更新し、上記のフラグを `false` に設定して、サーバー Pod のローリング更新が完了するまで待ちます。

    Loki のクエリ URL だけに対応するバージョンに戻す場合、書き込み可能な状態で現行バージョンの設定画面からクエリ用の認証情報を削除してください。設定画面に対応しないバージョンに戻す場合は、ロールバック前に必要な連携をデプロイ設定に戻してください。

!!! note "外部の Higress をアップグレードした後にゲートウェイプラグインを確認する"

    外部の Higress ゲートウェイが HTTP 経由で GPUStack サーバーからプラグインモジュールを取得する場合に該当します。ローリングアップグレード中に古いサーバーがまだ動作している状態で取得が失敗すると、新しい `WasmPlugin` spec の更新がプッシュされるまで、ゲートウェイは以前のプラグインを保持します。アップグレード後のサーバーは、ロールアウトが安定すると HTTP エンドポイントを自動的に検証し、管理対象の `WasmPlugin` に `spec.sha256` を書き込みます。

    ゲートウェイ名前空間内で取得できない `WasmPlugin` が 1 つでもあると（サードパーティ製またはカスタムの `WasmPlugin` を含む）、Higress のすべてのプラグインの更新が保留されます。ゲートウェイ名前空間内のすべての `WasmPlugin` が取得可能であることを確認してください。

    Envoy に現在読み込まれているプラグインのダイジェスト（`15000/config_dump`、`EcdsConfigDump`）を、アップグレード後のサーバーに同梱されているダイジェストと比較するには、`python3` が利用可能なワークステーションから 1 つ目のコマンドを実行し（ゲートウェイイメージには `python3` が含まれておらず、`127.0.0.1:15000` はゲートウェイ Pod 内でのみ到達可能です）、2 つ目のコマンドをアップグレード後のサーバー Pod に対して実行します。リソース名とマニフェスト名は異なる場合があるため（例：`gpustack-llm-ext-auth` と `gpustack-ext-auth`、`gpustack-model-mapper` と `gpustack-lb`）、SHA-256 ダイジェストを比較してください。

    ```bash
    kubectl exec -n higress-system <gateway-pod> -- curl -sS http://127.0.0.1:15000/config_dump | python3 -c '
    import json, os, sys
    doc = json.load(sys.stdin)
    for cfg in doc.get("configs", []):
        if cfg.get("@type", "").endswith("EcdsConfigDump"):
            for item in cfg.get("ecds_filters", []):
                ec = item.get("ecds_filter", {})
                name = ec.get("name", "")
                fn = ec.get("typed_config", {}).get("config", {}).get("vm_config", {}).get("code", {}).get("local", {}).get("filename", "")
                if "gpustack" in name and fn:
                    print(name, os.path.basename(fn).removesuffix(".wasm"))
    '
    ```

    ```bash
    kubectl exec -n gpustack-system <gpustack-server-pod> -- python3 -c '
    from gpustack.gateway.plugins import supported_plugins
    for p in supported_plugins:
        print(p.name, p.version, p.get_local_sha256())
    '
    ```

    すべての古いサーバーが停止した後もゲートウェイが以前のプラグインを保持している場合は、古いサーバーが動作していないことと、ゲートウェイ名前空間内のすべての `WasmPlugin` が取得可能であることを確認してから、対象の `WasmPlugin` の `spec.sha256` をサーバー同梱のダイジェストにパッチする（またはゲートウェイ Pod を再起動する）ことで解消できます。

## Helm アップグレード時のトレースストレージ { #trace-storage-on-helm-upgrades }

組み込み Tempo を使用する場合は、各サーバー Pod 内で Worker のトレース受信用に TCP ポート `30082` を確保してください。ポートが競合するとサーバーは起動できません。内部ポートを変更するには、アップグレード前に values ファイルで `server.environmentConfig.GPUSTACK_TRACE_INGEST_PORT` を設定します。トレースを無効にするには `tracing.enabled=false` を設定します。

組み込み Tempo は独立したワークロードで実行されます。サーバー Pod 内で Tempo が稼働していたリリースをアップグレードすると、新しい Tempo ワークロードは独自のボリュームを使用します。Helm は、サーバーのデータボリュームにある既存の `<data_dir>/tempo` ファイルをそのまま残します。過去のトレースを保持する必要がある場合は、そのファイルを別途バックアップしてください。

新しい Tempo Pod はデフォルトで `emptyDir` を使い、Pod の置き換えごとに空のトレースストレージで起動します。以降の Pod の置き換えでトレースを保持するには、アップグレード前に `tracing.tempo.existingClaim` に既存の PVC を指定します。[Helm の設定](../user-guide/observability.md#configure-helm)を参照してください。

## リリースのアップグレード { #upgrade-the-release }

組み込み Tempo に `tracing.tempo.queryTLSSecretName` を設定している場合は、アップグレード前にその Secret を更新してください。`tls.crt` と `tls.key` に、それぞれ `client.crt` と `client.key` と同じ値を設定します。組み込み Higress は、Tempo への認証にこれらのキーを使用します。

既知の再現可能なリリースにアップグレードするため、必ず `--version <chart-version>` で対象バージョンを固定します（チャートのバージョンは GPUStack のリリースに対応し、例として `2.2.0` があります）。また、インストール時と同じ `-f values.yaml` や `--set` フラグを指定するか、`--reuse-values` で以前の設定値を再利用します。リリース名はインストール時に従ったドキュメントによって異なります（旧ドキュメントでは `gpustack`、現在のドキュメントでは `gpustack-server`）。そのため、下記のコマンドは名前空間内の StatefulSet の `meta.helm.sh/release-name` アノテーションから自動的に導出し（GPUStack クラスター経由で登録されたワーカー専用リリースは StatefulSet を所有しないためパターンで除外されます）、一致するリリースがちょうど 1 つである場合にのみアップグレードを実行します。

```bash
RELEASE_NAME=$(kubectl get statefulset -n gpustack-system \
  -o jsonpath='{range .items[*]}{.metadata.annotations.meta\.helm\.sh/release-name}{"\n"}{end}' \
  | grep -E '^gpustack(-server)?$' | sort -u)
[ "$(printf '%s\n' "$RELEASE_NAME" | grep -c .)" -eq 1 ] \
  || { echo "expected one GPUStack server release in gpustack-system, got: '$RELEASE_NAME'" >&2; false; } \
  && helm upgrade "$RELEASE_NAME" oci://registry-1.docker.io/gpustack/gpustack-chart \
    --namespace gpustack-system \
    --version <chart-version> \
    -f values.yaml
```

!!! warning

    `--version` を省略すると、Helm は最新の安定版チャートを自動選択します。アップグレード先を制御できなくなるため、アップグレードでは避けてください。必ず `--version` で特定のリリースを指定します。

## サーバーとワーカーの更新順序 { #server-and-worker-ordering }

GPUStack サーバーは `StatefulSet`、チャート管理下のワーカーは `DaemonSet` としてデプロイされ、リリースのアップグレード時に両方が新しいイメージへ更新されます。両者は**同じリリース**に属するため、1 回の `helm upgrade` で「サーバーを先に、次にワーカー」という順序を強制することはできません。厳密な順序が必要な環境では、ワーカー Pod の更新を許可する前に、サーバー Pod が Ready になるまで待ってください。

```bash
kubectl rollout status statefulset/${RELEASE_NAME}-server -n gpustack-system
```

チャート外で GPUStack クラスター経由で登録したワーカー（UI から追加した Docker や Kubernetes クラスターなど）は、この Helm リリースの管理対象ではありません。[クラスターのデプロイメントのアップグレード](cluster.md)の手順に従って更新してください。
