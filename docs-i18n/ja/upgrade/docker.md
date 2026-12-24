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

最初に**サーバー**、次に**ワーカー**をアップグレードします。サーバーは、新しいイメージ（特定のバージョンタグまたは `latest` タグ）を取得し、古いコンテナーを削除して、以前と**同じ引数とボリューム**で新しいイメージのコンテナーを起動することでアップグレードします。

## サーバーのアップグレード { #upgrade-the-server }

```bash
docker pull gpustack/gpustack:latest  # or: docker pull gpustack/gpustack:vx.y.z

docker stop -t 60 gpustack
docker rm gpustack

docker run -d --name gpustack \
  ... \
  gpustack/gpustack:latest
  ...
```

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

    同梱の `docker-compose.server.yaml` では、組み込みサービスが正常に終了できるよう GPUStack サーバーサービスに `stop_grace_period: 60s` を設定しています。カスタムの Docker Compose ファイルでも同様に `stop_grace_period: 60s` を設定してください。組み込み PostgreSQL のチェックポイント負荷が大きい大規模なデプロイメントでは、より長い猶予期間（`stop_grace_period` および `docker stop -t` の両方）が必要になる場合があります。
