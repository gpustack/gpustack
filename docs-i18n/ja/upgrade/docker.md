---
translation_status: translated
---

# Docker によるアップグレード { #upgrade-via-docker }

Docker ベースの GPUStack は、新しいイメージを取得してコンテナーを再作成することでアップグレードできます。

以下のアップグレード手順は、GPUStack v2.0 以降にのみ適用されます。

v0.7 より前のインストールについては、[移行ガイド](../migration.md)をご覧ください。

!!! note

    1. アップグレード時は、最初に GPUStack サーバー、次にワーカーをアップグレードします。

    2. main（開発版）またはリリース候補（rc）版には破壊的変更が含まれる場合があるため、これらのバージョンから、またはこれらへのアップグレードは**行わないでください**。main 版や rc 版を試す場合は、新規にインストールしてください。

!!! warning

    **最初にバックアップ：** アップグレードを始める前に、データベースのバックアップを強く推奨します。

    組み込み PostgreSQL を使用するデフォルトの構成では、GPUStack サーバーを停止し、コンテナー内の次の PostgreSQL データベースディレクトリをバックアップします。

    ```
    /var/lib/gpustack/postgresql/data
    ```

    外部データベースを使用する場合は、そのデータベースプロバイダーのバックアップ手順に従ってください。

!!! note "外部の Higress をアップグレードした後にゲートウェイプラグインを確認する"

    外部の Higress ゲートウェイが HTTP 経由で GPUStack サーバーからプラグインモジュールを取得する場合に該当します。ローリングアップグレード中に古いサーバーがまだ動作している状態で取得が失敗すると、新しい `WasmPlugin` spec の更新がプッシュされるまで、ゲートウェイは以前のプラグインを保持します。アップグレード後のサーバーは、ロールアウトが安定すると HTTP エンドポイントを自動的に検証し、管理対象の `WasmPlugin` に `spec.sha256` を書き込みます。

    ゲートウェイ名前空間内で取得できない `WasmPlugin` が 1 つでもあると（サードパーティ製またはカスタムの `WasmPlugin` を含む）、Higress のすべてのプラグインの更新が保留されます。ゲートウェイ名前空間内のすべての `WasmPlugin` が取得可能であることを確認してください。

    Envoy に現在読み込まれているプラグインのダイジェスト（`15000/config_dump`、`EcdsConfigDump`）を、アップグレード後のサーバーに同梱されているダイジェストと比較するには、`python3` が利用可能なホストから 1 つ目のコマンドを実行し（ゲートウェイイメージには `python3` が含まれておらず、`127.0.0.1:15000` はゲートウェイコンテナー内でのみ到達可能です）、2 つ目のコマンドをアップグレード後のサーバーコンテナーに対して実行します。リソース名とマニフェスト名は異なる場合があるため（例：`gpustack-llm-ext-auth` と `gpustack-ext-auth`、`gpustack-model-mapper` と `gpustack-lb`）、SHA-256 ダイジェストを比較してください。

    ```bash
    docker exec <gateway-container> curl -sS http://127.0.0.1:15000/config_dump | python3 -c '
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
    docker exec <gpustack-server-container> python3 -c '
    from gpustack.gateway.plugins import supported_plugins
    for p in supported_plugins:
        print(p.name, p.version, p.get_local_sha256())
    '
    ```

    すべての古いサーバーが停止した後もゲートウェイが以前のプラグインを保持している場合は、古いサーバーが動作していないことと、ゲートウェイ名前空間内のすべての `WasmPlugin` が取得可能であることを確認してから、対象の `WasmPlugin` の `spec.sha256` をサーバー同梱のダイジェストにパッチする（またはゲートウェイコンテナーを再起動する）ことで解消できます。

最初に**サーバー**、次に**ワーカー**をアップグレードします。サーバーは、新しいイメージ（特定のバージョンタグまたは `latest` タグ）を取得し、古いコンテナーを削除して、以前と**同じ引数とボリューム**で新しいイメージのコンテナーを起動することでアップグレードします。

!!! note

    デプロイ設定と `GPUSTACK_SYSTEM_SETTINGS_KEY` はデータベースとは別にバックアップしてください。Docker が生成したキーを使う場合は、データボリュームの `<data_dir>/system_settings_key` を保持します。

    ローリングアップグレード中は、設定画面に対応するすべてのサーバーで [`GPUSTACK_SYSTEM_SETTINGS_READ_ONLY=true`](../environment-variables.md#authentication-security) を指定し、全レプリカで同じキーとデプロイ設定を維持してください。デプロイ設定が停止されていないオンライン設定グループを上書きする場合、新しいレプリカは準備完了になる前に起動を中止します。競合する設定を元に戻して再試行してください。全サーバーの更新後に UI を更新し、読み取り専用を解除します。

    Loki のクエリ URL だけに対応するバージョンに戻す場合、書き込み可能な状態で現行バージョンの設定画面からクエリ用の認証情報を削除してください。設定画面に対応しないバージョンに戻す場合は、ロールバック前に必要な連携をデプロイ設定に戻してください。

## サーバーのアップグレード { #upgrade-the-server }

組み込みゲートウェイと組み込み Tempo を併用する場合、サーバーはループバックアドレスの TCP ポート `30082` で Worker からトレースを受信します。別のプロセスが使用中の場合は、Worker の認証情報を保護するためサーバーの起動を中止します。アップグレード前に `GPUSTACK_TRACE_INGEST_PORT` に空きポートを指定するか、`GPUSTACK_DISABLE_TRACING=true` で GPUStack が管理するトレースを無効にしてください。受信ポートは外部に公開しないでください。

```bash
docker pull gpustack/gpustack:latest  # or: docker pull gpustack/gpustack:vx.y.z

docker stop -t 60 gpustack
docker rm gpustack

docker run -d --name gpustack \
  --stop-timeout 60 \
  ... \
  gpustack/gpustack:latest
  ...
```

`--stop-timeout 60` を付けずに作成した既存のコンテナーは、60 秒の停止タイムアウトを自動的に引き継ぎません。既存コンテナーの停止時には `docker stop -t 60` を指定し、コンテナーを再作成する際に `--stop-timeout 60` を追加してください。

## ワーカーのアップグレード { #upgrade-the-workers }

新しいバージョンのサーバーが起動したら、各クラスターのワーカーをアップグレードします。Docker、Kubernetes、クラウドクラスターの手順は、[クラスターのデプロイメントのアップグレード](cluster.md)をご覧ください。

DP Attention を使用する SGLang のデプロイメントでは、以前のバージョンのポート予約が不完全な場合があります。参加するすべてのワーカーをアップグレードした後、デプロイメントで **Restart Model** を実行するか、再デプロイして、必要なポートがすべて予約された新しいインスタンスを作成してください。エンジンプロセスまたはワーカーの再起動だけでは、既存のインスタンスのポートが維持されます。

カスタム `run_command` テンプレートを使用する場合は、モデルまたはロールの `backend_parameters` に DP Attention のオプションを指定し、起動前のポート計画で必要な範囲を予約できるようにしてください。ワーカーはテンプレートの変数を展開した後のコマンドを確認し、公開済みのポートを変更せずに予約の不足を報告します。

## Docker Compose によるアップグレード { #upgrade-via-docker-compose }

クローンしたリポジトリから Docker Compose でデプロイした場合は、新しいリリースタグをチェックアウトし、更新したイメージでコンテナーを再作成します。

```bash
cd gpustack

# Fetch the tags and check out the target stable release
git fetch --tags
git checkout <new-tag>   # e.g. vx.y.z

cd docker-compose

# Pull the new image and recreate the containers
sudo docker compose -f docker-compose.server.yaml pull
sudo docker compose -f docker-compose.server.yaml up -d
```

!!! note

    同梱の `docker-compose.server.yaml` では、組み込みサービスが正常に終了できるよう GPUStack サーバーサービスに `stop_grace_period: 60s` を設定しています。カスタムの Docker Compose ファイルでも同様に `stop_grace_period: 60s` を設定し、単独の `docker run` デプロイメントでは `--stop-timeout 60` を指定してください。コンテナー内では組み込み PostgreSQL サービスに s6 の `timeout-kill` 上限（`40s`）が設定されているため、`--stop-timeout`、`docker stop -t`、または `stop_grace_period` を引き上げるだけではこの 40 秒の上限は延長されません。
