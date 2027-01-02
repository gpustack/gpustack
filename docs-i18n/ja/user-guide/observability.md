# 可観測性 { #observability }

Prometheus と Grafana で GPUStack のメトリクスを監視し、推論ログとトレースで個々のリクエストを調べる方法を説明します。

## 概要 { #overview }

GPUStack は、モデル提供と GPU リソース管理に関する幅広いメトリクスを提供します。Prometheus と Grafana を連携させることで、メトリクスをリアルタイムに収集、保存、可視化し、効率的な監視とトラブルシューティングを行えます。

## モデルのネイティブ監視 { #native-model-monitoring }

**Model Service → Deployments** でデプロイ名を開くと、Overview、Monitoring、Instances、GPU Resources、Configuration を表示できます。監視グループは個別に展開でき、時間範囲、インスタンス、PD ロールのフィルターを共有します。

- ランタイムのグラフは推論エンジンのメトリクスを使用します。欠けたエンジンサンプルをゲートウェイの値で置き換えません。PD のレイテンシーには観測元のロールを表示し、ローカルのサブリクエストとして扱います。
- 対応するレイテンシー統計は Avg、P50、P95、P99 です。統計行は選択期間全体、曲線の各点はページに表示される短いレート期間を対象とします。欠測をゼロにせず、未対応、対象外、取得失敗、古いデータを区別します。
- GPU とホストの履歴には所有者付きの安定した識別子を使用します。新しい履歴系列を収集するには Worker を更新してください。古い Worker の最新報告値は表示できますが、GPU インデックスから未検証の過去データを推測しません。物理値には共有ワークロードの使用量も含まれます。
- ランタイム履歴は現在のインスタンスと観測済みの実行世代、ハードウェア履歴は現在関連付けられたデバイスと記録された所有者が対象です。完全な過去の配置監査ではありません。

モデルの監視とダッシュボードへのリダイレクト、ベンチマークの監視には、組織の Owner ロールまたはプラットフォーム管理者権限が必要です。GPUStack は、要求されたデプロイまたはベンチマークと、関連リソースの閲覧権限も確認します。

Worker と GPU の監視およびダッシュボードへのリダイレクトには、対象リソースの閲覧権限を使用します。組織のメンバーも、閲覧できるリソースについてはこれらの API を利用できます。Grafana と Prometheus のプロキシ API はそれぞれ独自の権限を確認します。

意味付け済みの API は `GET /v2/models/{id}/metrics` と `GET /v2/models/{id}/resource-metrics` です。制御されたフィルターのみ受け付け、クライアントの PromQL は受け付けません。グラフ、表、CSV は同じ認可済み結果を使用します。

## 組み込みの可観測性（既定） { #built-in-observability-default }

GPUStack は、既定で組み込みの Prometheus と Grafana を起動します。次のアドレスからアクセスできます。

- **Prometheus**：`http://your_gpustack_server_host_ip/prometheus`
- **Grafana**：`http://your_gpustack_server_host_ip/grafana`

組み込み Grafana は匿名の Viewer アクセスを許可し、ログインフォームは無効です。管理者の認証情報の既定値は、引き続き `admin` / `grafana` です。

## 外部の可観測性基盤（任意） { #external-observability-optional }

外部の Prometheus/Grafana スタックを使用する場合は、付属の Docker Compose ファイルを推奨します。

次のコマンドで、最新の安定版リリースをクローンします。

```bash
LATEST_TAG=$(
    curl -s "https://api.github.com/repos/gpustack/gpustack/releases" \
    | grep '"tag_name"' \
    | sed -E 's/.*"tag_name": "([^"]+)".*/\1/' \
    | grep -Ev 'rc|beta|alpha|preview' \
    | head -1
)
echo "Latest stable release: $LATEST_TAG"
git clone -b "$LATEST_TAG" https://github.com/gpustack/gpustack.git
cd gpustack/docker-compose
```

起動前に、`GPUSTACK_GRAFANA_URL` をブラウザーからアクセスできる Grafana URL に設定します。`grafana` のようなコンテナ内だけで使えるホスト名ではありません。Compose ファイルは既定で `GPUSTACK_PROMETHEUS_URL` を Compose ネットワーク上の `http://prometheus:9090` に設定し、GPUStack のネイティブ監視チャートが直接メトリクスを照会できるようにします。

外部 Prometheus/Grafana を起動します（組み込みスタックは無効になります）。

```bash
sudo docker compose -f docker-compose.external-observability.yaml up -d
```

既存の外部 Prometheus/Grafana スタックがある場合は、代わりに手動で構成できます。

1. **GPUStack メトリクスを収集するように Prometheus を構成する**  
   GPUStack のメトリクスエンドポイント（既定 `:10161`）と Worker 検出エンドポイントをターゲットに追加します。例：

   ```yaml
   scrape_configs:
     - job_name: gpustack-worker-discovery
       scrape_interval: 5s
       http_sd_configs:
         - url: "http://<gpustack_server_host>:10161/metrics/targets"
           refresh_interval: 1m
     - job_name: gpustack-server
       scrape_interval: 10s
       static_configs:
         - targets: ["<gpustack_server_host>:10161"]
   ```

   `tunnel` プロキシモードの Worker は、サーバーのフォワードプロキシ（既定ポート `30079`）を経由してのみアクセスできます。このプロキシは中継するすべてのリクエストを認証します。これらの Worker のメトリクスをスクレイプするには、プロキシホップの資格情報としてクラスターの登録トークンを提示するジョブを追加します。このトークンは、UI で Worker を追加するときに表示されるコマンドに含まれています。このトークンで Worker をクラスターに参加させることもできるため、外部に漏らさないでください。UI で作成した API キーは 401 で拒否されます。既定の組み込みゲートウェイでは、このポートはサーバーコンテナ内からの接続のみを受け付けます：

   ```yaml
     - job_name: gpustack-proxy-worker-discovery
       scrape_interval: 5s
       proxy_url: "http://<gpustack_server_host>:30079"
       authorization:
         credentials: "<cluster_registration_token>"
       http_sd_configs:
         - url: "http://<gpustack_server_host>:10161/metrics/proxy-targets"
           refresh_interval: 1m
   ```
2. **GPUStack ダッシュボードを Grafana にインポートする**  
   `docker-compose/grafana/grafana_dashboards/` ディレクトリのダッシュボードを出発点として使用します。
3. **GPUStack の参照先を自分の Grafana と Prometheus に設定する**  
   ダッシュボードへのリダイレクトが機能するように `GPUSTACK_GRAFANA_URL` をブラウザーからアクセスできる Grafana URL に設定し、ネイティブ監視チャートがメトリクスを照会できるように `GPUSTACK_PROMETHEUS_URL` を GPUStack Server から到達可能な Prometheus のベース URL に設定します。

## メトリクスへのアクセス { #accessing-metrics }

- **GPUStack メトリクスエンドポイント**：  
  `http://<gpustack_server_host>:10161/metrics` でアクセスします。
- **GPUStack Worker メトリクスのターゲット**：  
  `http://<gpustack_server_host>:10161/metrics/targets` でアクセスします。
- **Prometheus UI**：  
  既定では `http://<host>:19090`、または `--builtin-prometheus-port` / `GPUSTACK_BUILTIN_PROMETHEUS_PORT` で設定したポートにアクセスします。
- **Grafana UI**：  
  既定では `http://<host>:13000`、または `--builtin-grafana-port` / `GPUSTACK_BUILTIN_GRAFANA_PORT` で設定したポートにアクセスします。組み込み Grafana は匿名の Viewer アクセスを許可し、ログインフォームは無効です。管理者の認証情報の既定値は、引き続き `admin` / `grafana` です。

## 推論ログとトレース { #inference-logs-and-traces }

レスポンスヘッダーの `X-GPUStack-Request-Id` を使って、推論ログ、トレース、使用量レコードを検索できます。組み込みゲートウェイは常にこのヘッダーを追加します。Docker のサーバーは、デフォルトで組み込み Tempo にトレースをエクスポートします。Helm のサーバーリリースでは、デフォルトで専用の Tempo ワークロードがデプロイされます。ログは別途設定し、ログ用エンドポイントを指定します。

ネイティブモード（ゲートウェイ無効）では、GPUStack は常に各推論リクエストにプラットフォーム UUID を生成し、レスポンスヘッダー `X-GPUStack-Request-Id` で返して使用量レコードに記録します。トレースまたはログのエクスポートが有効な場合は、下流へ転送するリクエストのクライアント指定 `X-Request-Id` も置き換え、Worker とエンジンのログ、トレース、使用量レコードで同じ ID を共有します。クライアント側では、返されたプラットフォーム ID と独自の業務リクエスト ID を対応付けてください。両方のエクスポートが無効の場合、GPUStack は下流へ転送するクライアントの `X-Request-Id` を保持しつつ、`X-GPUStack-Request-Id` レスポンスヘッダーを引き続き返します。

| トレースの送信先・設定 | Docker | Helm |
| --- | --- | --- |
| 組み込み Tempo | サーバーでデフォルト | サーバーリリースでデフォルト |
| 外部の OTLP/gRPC レシーバー | `GPUSTACK_TRACE_OTLP_ENDPOINT` を設定 | `tracing.endpoint` を設定 |
| 組み込み Tempo のブロック保持期間（デフォルトは `168h`） | `GPUSTACK_BUILTIN_TEMPO_RETENTION` を設定 | `tracing.tempo.retention` を設定 |
| 無効 | `GPUSTACK_DISABLE_TRACING=true` を設定 | `tracing.enabled=false` を設定 |

Tempo は定期クリーンアップで保持期間を過ぎたブロックを削除します。保持期間はブロックの経過時間を基準にします。ディスクの使用量は、取り込まれるトレースの量や、書き込み先行ログ（WAL）、コンパクション、削除待ちのブロックに必要な容量によって変わります。

保持ブロックの必要容量は、1 秒あたりに取り込むトレース件数に、トレース 1 件あたりのディスク上の平均ブロックサイズ（バイト単位）と保持秒数を掛けて見積もります。計算例として、毎秒 10 リクエスト、サンプリング率 100%、サンプリングしたリクエストあたりトレース 1 件、トレース 1 件あたりのブロックサイズを 1,000 バイトと仮定します。ブロックの容量は 1 日あたり約 864 MB、7 日間で約 6.05 GB です。仮に 50% の余裕を加えると約 9.1 GB です。実際の利用を代表するワークロードで、トレース 1 件あたりのブロックサイズと WAL、コンパクション、削除待ちのブロックのピーク使用量を計測し、必要容量と余裕を決めてください。

デプロイの詳細画面の `Request Tracing` タブには、初回は既定で直近 24 時間に条件に一致したプラットフォームリクエストが最大 20 件表示されます。組織のオーナーとプラットフォーム管理者は、アクセス権のあるモデルのトレースを表示できます。時間範囲を指定し、インスタンス、HTTP ステータス、最小所要時間で絞り込めます。特定のリクエストを探すには、`X-GPUStack-Request-Id` の値をそのまま貼り付けます。外部 Tempo の場合は、`GPUSTACK_TRACE_QUERY_URL` または `tracing.queryURL` でクエリエンドポイントを設定します。

`GET /v2/models/{id}/request-traces/capabilities` で `tracing_enabled` と `trace_query_configured` が両方とも `true` であることを確認します。前者が偽ならトレースのエクスポートを、後者だけが偽なら Server の Tempo クエリークライアントと HTTP エンドポイント（`GPUSTACK_TRACE_QUERY_URL` または Helm の `tracing.queryURL`）を確認します。OTLP 受信先だけでは検索できません。

[Enterprise のリソースプール](https://docs.gpustack-enterprise.ai/enterprise/resource-pools/#investigate-a-slow-request-with-request-traces)では、`pool.queue_wait`（GPU 待ち）、`pool.drain_previous`（前のモデルの処理完了待ち）、`pool.model_switch`（次のモデルの起動）を確認します。切り替えに時間がかかる場合はインスタンスの起動ログとプールの切り替え履歴を照合します。検索が未設定でも権限があれば履歴を確認できます。

**さらに読み込む**を押すと、同じ条件で 1 回検索して結果を追加します。結果はサンプルのため、リクエストが集中した時間帯は一部が表示されないことがあります。フォールバックが発生すると、両方のモデルに記録が表示されることがあります。HTTP 200 を受信した後に切断されたストリームは、**2xx** と **切断** の両方に一致します。リクエストの詳細を開くと、最終結果、再試行、および記録された Router、Prefill、Decode の各スパンを確認できます。インスタンスへの直接呼び出しは一覧に表示されません。

API `GET /v2/models/{id}/request-traces` では、`q`（プラットフォームリクエスト ID の完全一致）、`window` または `start` と `end`（Unix 秒）、`instance_id`（プラットフォームの入口インスタンス）、`http_status`、`min_duration_ms`、`page_size`（1～200）を指定できます。続きはフィルターを保ち、`window` の代わりに `next_query` の各項目を指定します。`trace_id` と `entry_span_id` の組み合わせで重複を除きます。`truncated` が真の場合、混雑した時間帯の一部が省略されたか、Tempo の検索ジョブの一部が未完了です。Tempo が検索未完了を報告し、一致する結果がない場合、API は再試行できるように HTTP 503 を返します。

外部 Tempo を使用する場合、各 GPUStack 環境には専用の Tempo テナントまたは専用の Tempo インスタンスが必要です。その環境のトレースの書き込みとクエリはすべて同じテナントに転送してください。モデル ID は各 GPUStack 環境内で採番されるため、テナントを共有すると、別の環境で同じモデル ID を持つリクエストが表示されるおそれがあります。

ログのエクスポートを有効にすると、サーバーとワーカーは JSON 形式のログをコンテナーのコンソールに出力します。Alloy はこのログと、対応する形式のエンジンログを読み取ります。破棄されたレコードを確認するには、Alloy の `otelcol_processor_filter_logs_filtered_total` メトリクスを `engine_format` または `higress_format` コンポーネントで確認します。エンジンのフィルターは、認識できるログプレフィックスを持たない単独のプレーンテキスト行を除外します。

標準の vLLM および SGLang の起動では、GPUStack が有効なログのエクスポート（`vLLM >= 0.10.1`、`SGLang >= 0.5.9`）および管理対象ランナーイメージでのトレースのエクスポート（`vLLM >= 0.17.0`、`SGLang >= 0.5.12`）を自動設定します。管理対象の PD Router レシピは、それぞれがサポートする可観測性のデフォルト設定を適用します。旧バージョンやカスタムイメージは既存の起動動作を維持し、明示的なテレメトリー設定が常に優先されます。

特定のデプロイのエンジンとマネージド PD Router の自動トレースを無効にするには、そのデプロイの詳細設定の環境変数に `GPUSTACK_DISABLE_ENGINE_TRACING=1` を設定し、インスタンスを再起動します。ゲートウェイと Worker のトレースは引き続きグローバル設定に従います。変数を削除すると次回の起動時に自動トレースが復元されます。

管理対象エンジンは、インスタンス専用の認証情報で Worker のローカルトレースプロキシに接続します。組み込み Tempo を使う場合、組み込みゲートウェイと Helm Ingress は `POST /v2/traces/otlp` を専用プロセス `trace-ingest` に転送します。このプロセスはデータベースで Worker の認証情報とインスタンスの割り当てを確認し、許可されたスパンを Tempo に転送します。Higress 自身のスパンは Tempo に直接送信されます。Tempo への書き込みには相互 TLS が必要で、クライアント認証情報はプラットフォーム専用です。外部推論リクエストの入口では新しい trace ID を生成し、呼び出し元のトレースコンテキストを継承しません。

受信プロセスは最大 16 件の送信を同時に処理し、データベース接続を最大 4 本使用します。受信プロセスとメイン API は、同時処理の上限に達した場合や送信処理が 4 秒を超えた場合に HTTP 503 を返します。受信プロセスでは、複数のリクエストが共有する Worker 認証情報の検索にも 2 秒の制限があります。Server API とは別に、内部受信ポート（既定は `30082`）の `GET /healthz` でプロセスの状態を確認できます。Tempo への配信は確認しません。

Worker が登録時に新しい API キーを受け取った場合は、その Worker のローカルプロキシ経由でトレースを送信する稼働中のモデルインスタンスを再起動して、新しいトレース認証情報を取得してください。同じ API キーを使用する通常の Worker の再起動では、既存のトレース認証情報は引き続き有効です。

外部レシーバーの認証とネットワーク分離は運用者の責任です。ワークロードコンテナーが認証入口を迂回して共有レシーバーへ直接書き込めないようにしてください。認証なしで到達できるレシーバーはテナントを分離しません。プラットフォームの認証情報と Worker のデータディレクトリーをコンテナーに公開しないでください。ホスト権限を持つコンテナーには専用の信頼できる Worker が必要です。デプロイ時にトレースの直接送信先として外部レシーバーを指定するか、トレースを無効にすると、組み込み Tempo は停止します。

プラットフォーム管理者は **設定 > オブザーバビリティ** でトレースとログのエクスポートを個別に有効にできます。どちらも**実験的機能**です。初回は Docker で `GPUSTACK_MANAGED_TRACE_EXPORT=true` または `GPUSTACK_MANAGED_LOG_EXPORT=true` を設定し、サーバーコンテナーを再作成します。Helm では `tracing.managedExport` または `logging.managedExport` を有効にしてサーバーのリリースをアップグレードします。管理対象のトレースでは組み込み Tempo を維持し、外部レシーバーにコピーを送信します。同じ信号に直接の送信先を指定しないでください。ログ収集には対象ログの読み取り権限が必要です。

個別の Docker ワーカーからログを収集するには、そのワーカーにも `GPUSTACK_MANAGED_LOG_EXPORT=true` を設定します。接続先サーバーの URL は検証可能な証明書を使用する HTTPS にしてください。外部コレクターの認証情報はサーバーのみに設定します。ワーカー専用の Helm リリースでは独自のログ送信先を使用します。

OTLP/gRPC トレースのアドレス（`host:port`）と OTLP/HTTP ログの完全な URL は個別に設定します。`Authorization` の保存には[設定の暗号化キー（自動生成または `GPUSTACK_SYSTEM_SETTINGS_KEY` で指定）](../environment-variables.md#authentication-security)が必要です。トレースには TLS、ログには HTTPS を使用してください。任意のテストでは設定を保存せずにサーバーからサンプルを 1 件送信します。成功はコレクターがサンプルを受け付けたことを示します。サーバーは保存後数秒で設定を読み込みます。エクスポートは全組織が対象です。過負荷や受信側の障害でデータが欠落する場合があるため、実際の配信状況は受信側で確認してください。

### Docker の設定 { #configure-docker }

1. ログのエクスポートを有効にするには、サーバーとログをエクスポートする各ワーカーに `GPUSTACK_LOG_OTLP_ENDPOINT=http://<collector-host>:4318/v1/logs` を設定します。`/var/run/docker.sock:/var/run/docker.sock` をマウントし、`docker logs` に対応するロギングドライバーを使用します。
2. 外部レシーバーにトレースを送る場合は、サーバーと個別に起動する各ワーカーに `GPUSTACK_TRACE_OTLP_ENDPOINT=<collector-host>:4317` を設定します。リモートワーカーで組み込み Tempo を使う場合は、[既存の Docker ワーカーでトレースを有効にする](../upgrade/cluster.md#enable-tracing-on-existing-docker-workers)を参照してください。
3. `<collector-host>` をコンテナーから到達できる名前またはアドレスに置き換えます。`docker run -e` または Compose ファイルの `environment` で変数を渡し、コンテナーを再作成します。

Docker は GPUStack コンテナー内で Tempo と Alloy を実行します。Tempo は WAL とブロックを `<data_dir>/tempo` 配下に保存し、クエリーと OTLP 取り込みの両方をデフォルトでループバック（`127.0.0.1`）のみで待ち受けます。個別に実行する Docker ワーカーは、ポート `4317` を公開せずに、認証済みのサーバーのトレース取り込み API を経由してワーカーとエンジンのスパンを自動転送します。トレースファイルは、サーバーのデータボリュームのライフサイクルに従います。ブロックの保持期間を変更するには、サーバーに `GPUSTACK_BUILTIN_TEMPO_RETENTION` を設定し、コンテナーを再作成します。

単一の GPUStack 環境で Docker の複数のサーバーレプリカに負荷を分散する場合は、各レプリカの `GPUSTACK_TRACE_OTLP_ENDPOINT` と `GPUSTACK_TRACE_QUERY_URL` に同じ外部 Tempo インスタンスまたはテナントのエンドポイントを設定してください。各レプリカが個別の組み込み Tempo を使うと、レプリカによってトレース一覧が異なったり、一覧に表示されたトレースの詳細を取得できなかったりする場合があります。

`GPUSTACK_BUILTIN_TEMPO_OTLP_LISTEN_ADDRESS` を変更しても相互 TLS は無効になりません。Worker は Server API を使用し、Tempo のクライアント証明書は受け取りません。Tempo の設定準備に失敗した場合、コンテナーの起動はエラーで停止します。

### Helm の設定 { #configure-helm }

1. 各 GPUStack リリースの Helm values にエンドポイントを設定します。`logging.endpoint` はログのエクスポートを有効にし、`tracing.endpoint` は外部のトレースレシーバーを指定します。ワーカー専用リリースでは、`tracing.endpoint` にサーバーのレシーバーを指定できます。

   ```yaml
   logging:
     endpoint: "http://<collector-host>:4318/v1/logs"
   tracing:
     endpoint: "<collector-host>:4317"
   ```

2. `<collector-host>` をレシーバーのアドレスに置き換え、Helm リリースをアップグレードします。別の名前空間にある Collector には、名前空間を含む Service の DNS 名を使います。

組み込み Higress ゲートウェイは、デフォルトで JSON 形式のアクセスログを書き込みます。形式を変えるには、Helm values の `higress-core.meshConfig.accessLogEncoding` と `higress-core.meshConfig.accessLogFormat` を設定します。

Tempo と Alloy のイメージは `global.hub` を使用します。デフォルトは `docker.io` です。プライベートレジストリーへミラーリングする場合は、`gpustack/mirrored-tempo` と `gpustack/mirrored-alloy` のリポジトリーパスを維持してください。

チャートはサーバー Pod から独立して Tempo を実行し、デフォルトで `/var/tempo` に `emptyDir` をマウントします。Tempo Pod を置き換えると、このボリュームに保存したトレースは失われます。Pod の置き換え後もトレースを保持するには、リリースと同じ名前空間にある既存の PVC を `tracing.tempo.existingClaim` に指定します。ボリュームへの書き込みを UID またはグループ `10001` に許可してください。ブロックの保持期間を変更するには、`tracing.tempo.retention` を設定してリリースをアップグレードします。 保持期間が空または無効な場合は `168h` が使われます。

同じリリースの Worker は既定で Server の内部サービスの専用ポートに送信します。Ingress の URL を使うリモート Worker は、そのホストの `POST /v2/traces/otlp` に送信します。Ingress はこのパスを同じ受信プロセスに転送します。受信プロセスは Worker の認証情報と認証ポリシーを確認してから、送信の処理枠を確保します。受信ポート（既定は `30082`）は内部ネットワークにのみ公開してください。API ポートへの直接送信はメインプロセスが処理します。Server と組み込み Higress は相互 TLS で Tempo に書き込み、推論コンテナーには Tempo のクライアント認証情報を渡しません。

GitOps デプロイでは、サーバーリリースの名前空間に Secret を作成し、その名前を `tracing.tempo.queryTLSSecretName` に設定します。Secret には `ca.crt`、`server.crt`、`server.key`、`client.crt`、`client.key` を含めます。サーバー証明書は `<release>-tempo.<namespace>.svc.<cluster-domain>` をカバーする必要があります。サーバー証明書とクライアント証明書の更新には同じ CA を使います。新しい Secret を作成して Helm values の名前を更新すると、Tempo とサーバーの Pod が新しい証明書で更新されます。 SDS 経由で Higress が取得できるよう、`client.crt` と `client.key` と同じ内容をそれぞれ `tls.crt` と `tls.key` にも設定してください。アップグレード後は既存のモデルインスタンスを再起動してトレース認証情報を設定してください。

トレースのエクスポート先を変更した後は、稼働中のモデルインスタンスを再起動するか、再デプロイします。

### エクスポートするログのマスキング { #redact-exported-logs }

Alloy は、エクスポート前にログ本文、例外のスタックトレース、`path` の一致箇所を `***` に置き換えられます。空でない RE2 正規表現のリストを指定します。空のリストではマスキングを行いません。リクエスト、トレース、スパンの ID は相互参照に使えます。

Docker では、ログをエクスポートする各コンテナーに `GPUSTACK_LOG_REDACT_PATTERNS` を JSON の文字列配列として渡します。次の例は、メールアドレスと中国本土の携帯電話番号をマスクします。

```bash
GPUSTACK_LOG_REDACT_PATTERNS='["(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+[.][A-Z]{2,}","\\b1[3-9][0-9]{9}\\b"]'
```

Helm では、ログをエクスポートする各リリースに同等の YAML リストを設定します。

```yaml
logging:
  redactPatterns:
    - '(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+[.][A-Z]{2,}'
    - '\b1[3-9][0-9]{9}\b'
```

ルールを適用するには、Docker コンテナーを再作成するか Helm リリースをアップグレードします。ログ基盤で `request_id` を使い、エクスポートされたレコードを確認してください。ルールは、GPUStack が管理する Alloy が新たにエクスポートするログに適用されます。元のレコードは `docker logs`、`kubectl logs`、またはランタイムのログファイルで参照できます。すでにエクスポートされたレコードやトレースはルールの対象外です。

Docker のログエクスポートでは、不正な形式の `GPUSTACK_LOG_REDACT_PATTERNS` があると、GPUStack のサービスが起動する前にプリラン処理が終了するため、コンテナーは起動を完了できません。値は有効な JSON 配列で、各要素は空でない文字列である必要があります。コンテナーログには `Failed to pre-check the configuration: GPUSTACK_LOG_REDACT_PATTERNS must be a JSON array of strings` と表示されるか、問題のある要素が `GPUSTACK_LOG_REDACT_PATTERNS[<index>] must be a non-empty RE2 expression` と示されます。JSON または示された要素を修正してから、コンテナーを再作成してください。このプリランチェックでは空でない RE2 式のコンパイルまでは行いません。そのため、Alloy がコンパイルできない式では、GPUStack がリクエストの処理を続けていてもログのエクスポートが停止する場合があります。

### リクエストの検索 { #look-up-a-request }

1. 稼働中のチャットモデルにリクエストを送り、レスポンスヘッダーを保存します。`<gpustack-host>`、`<api-key>`、`<model-name>` を実際のデプロイの値に置き換えてください。推論の権限については、[API キー管理](api-key-management.md)を参照してください。

   ```bash
   curl --silent --show-error --no-buffer \
     --dump-header response-headers.txt \
     'http://<gpustack-host>/v1/chat/completions' \
     --header 'Authorization: Bearer <api-key>' \
     --header 'Content-Type: application/json' \
     --data '{"model":"<model-name>","messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":8,"stream":true}'

   grep -i '^X-GPUStack-Request-Id:' response-headers.txt
   ```

2. ログ基盤でリクエスト前後の時間範囲を指定し、ログ属性 `request_id` で絞り込みます。OTLP リソース属性 `service.name` では、`higress`、`gpustack.server`、`gpustack.engine` などの送信元を選べます。レコードに `worker_id`、`model_instance_id`、`role` がある場合は、これらでも絞り込めます。
3. ログレコードに OTLP の Trace ID がある場合は、その ID をトレース基盤で検索します。トレースが有効なら、ログのエクスポートを無効にしていても、スパン属性 `gpustack.request_id` でプラットフォームの Request ID を検索できます。

### Loki と Grafana の例 { #example-with-loki-and-grafana }

1. [OTLP の取り込みと構造化メタデータを有効にした](https://grafana.com/docs/loki/latest/send-data/otel/) Loki では、`GPUSTACK_LOG_OTLP_ENDPOINT` または `logging.endpoint` に、`http://<loki-host>:3100/otlp/v1/logs` のような取り込み先の完全な URL を指定します。トレース用の `GPUSTACK_TRACE_OTLP_ENDPOINT` または `tracing.endpoint` には、スパンを送信するコンポーネントが到達できる Tempo の OTLP/gRPC アドレスを指定します。Grafana のデータソースには、Loki と Tempo の HTTP クエリー URL を設定します。
2. Grafana の `Explore` で Loki を選択し、リクエストの時間範囲を指定します。`<request-id>` をレスポンスヘッダー `X-GPUStack-Request-Id` の値に置き換えてください。Loki のデフォルトの OTLP マッピングでは、`service.name` はストリームラベル `service_name` に変換され、`request_id` は構造化メタデータになります。

   ```logql
   {service_name=~"higress|gpustack[.](server|worker|engine)"} | request_id="<request-id>"
   ```

   レコードに該当するフィールドがある場合は、`| worker_id="<worker-id>"` または `| model_instance_id="<instance-id>"` を追加して絞り込めます。
3. 結果に `trace_id` がある場合は、その値を Tempo データソースの `TraceQL` クエリー欄に貼り付けます。ログからトレースを直接開くには、Loki の [派生フィールド](https://grafana.com/docs/grafana/latest/datasources/loki/configure/#derived-fields)をタイプ `Label`、マッチ条件 `^trace_id$` で設定します。Tempo データソースへの内部リンクを選び、クエリーに `${__value.raw}` を指定します。

保持期間とアクセス権は外部基盤で管理します。テナントユーザーに検索を許可する場合は、その基盤でテナント間を分離してください。

!!! tip "PD のエンジンログを探す"

    SGLang Mooncake では、`request_id` で両方のエンジンログを検索し、`pd_attempt_id` でディスパッチ試行を区別します。vLLM NIXL では、`request_id` で入口のログを見つけ、その `pd_coordinator_id` で両方のエンジンログを検索します。入口のログにこのフィールドがない場合は、リクエスト時刻とインスタンスで Prefill のログを絞り込み、該当するレコードの `pd_coordinator_id` をコピーします。

### システムヘルスとエクスポートログの検索 { #system-health-and-exported-log-queries }

プラットフォーム管理者は、GPUStack の REST API、組み込みの[アシスタント](assistant.md)、または [MCP サーバー](../integrations/mcp-server.md)を通じて、コントロールプレーンの健全性確認およびエクスポート済み Loki ログの検索を直接実行できます。

- **コントロールプレーンの健全性**（`GET /v2/system/health`、`inspect_system_health` ツール）：データベースプローブのレイテンシー、Event Bus サブスクライバーキューの飽和度、異常なワーカーとモデルインスタンス、およびログエクスポート・ログ検索・トレース・トレース検索の設定状態を返します。ログ検索バックエンドがなくても動作します。
- **エクスポート済みシステムログ**（`GET /v2/system/logs`、`query_system_logs` ツール）：範囲制限付きの構造化フィルター（`service`：`all`、`gpustack.server`、`gpustack.worker`、`higress`、または `gpustack.engine`、最小重大度 `severity`（`ERROR`、`WARNING` または `INFO`）、`request_id`、`trace_id`、`worker_id`、`model_id`、`model_instance_id`、`keyword`、時間範囲は最大 24 時間・デフォルト `15m`、`limit` は最大 100）を使用して Loki からエクスポート済みログを検索します。返される診断テキスト内に認証情報が含まれる場合はマスクされます。

`/v2/system/logs` と `query_system_logs` で既存のログを検索するには、ログのエクスポートとは別に **設定 > オブザーバビリティ > Loki クエリ** で Loki のベース URL を指定します。任意の `Authorization` ヘッダーには HTTPS が必要で、エクスポート用の認証情報とは別に設定します。URL を変更する際はクエリ用の認証情報を再入力するか、削除してください。テストでは設定は保存されず、該当ログがなくても成功します。設定画面ではプライベートネットワークの宛先を使用できますが、ループバックアドレスとメタデータサービスのアドレスはブロックされます。

デプロイ時にもクエリを設定できます。次のいずれかを指定すると、設定画面の Loki クエリグループ全体が読み取り専用になります。

- `--log-query-url` / `GPUSTACK_LOG_QUERY_URL`：Loki の HTTP(S) ベース URL（例：`https://loki.example.com:3100`）。
- `GPUSTACK_LOG_QUERY_AUTHORIZATION`：認証が必要な HTTPS Loki エンドポイント用の任意の `Authorization` ヘッダー値。
- `--log-query-ca-file` / `GPUSTACK_LOG_QUERY_CA_FILE`：HTTPS Loki エンドポイント用の任意のカスタム CA バンドルのパス。

`GPUSTACK_LOG_QUERY_AUTHORIZATION` および `--log-query-ca-file` / `GPUSTACK_LOG_QUERY_CA_FILE` は、いずれも `https://` の `GPUSTACK_LOG_QUERY_URL` を必要とします。

CLI フラグは環境変数よりも優先され、環境変数は YAML よりも優先されます。上書きで Loki のスキーム、ホスト、ポートのいずれかが変わる場合は、引き継いだ認証ヘッダーと CA ファイルのパスを同じ設定元で再指定するか、明示的に空にしてください。そうしないとサーバーは起動しません。認証が必要な接続先に切り替える場合は、URL と認証情報を環境変数で一緒に指定してください。

## 以前の Compose 構成からの移行 { #migration-from-older-compose-setups }

以前、Docker Compose で GPUStack とともに Prometheus/Grafana を実行していた場合：

- **外部の可観測性基盤を維持する（継続性を重視する場合に推奨）**：  
  既存の Prometheus/Grafana コンテナを実行したままにします。Prometheus の収集ターゲットを新しい GPUStack メトリクスエンドポイントに更新し、`GPUSTACK_GRAFANA_URL` をブラウザーから到達可能な Grafana URL に、`GPUSTACK_PROMETHEUS_URL` を GPUStack Server から到達可能な Prometheus のベース URL に設定します。

- **組み込みの可観測性基盤に切り替える**：  
  古い Prometheus/Grafana コンテナを停止し、最新の `docker-compose.server.yaml`（GPUStack のみ）を使用します。組み込みの Grafana/Prometheus が引き継ぎます。古いスタックを読み取り専用で保持しない限り、古い Prometheus の過去のメトリクスは移行されません。

## メトリクスマッピングのカスタマイズ { #customizing-metrics-mapping }

GPUStack は、構成 API によるメトリクスマッピングの動的なカスタマイズに対応しています。ランタイムエンジンのメトリクスを GPUStack のメトリクスへマッピングする方法を、サービスを再起動せずに更新できます。構成は Server で一元管理され、HTTP API から取得または変更できます。

### API エンドポイント { #api-endpoints }

- **現在のメトリクス構成の取得**

  - GET `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config`
  - 現在のメトリクスマッピング構成を JSON 形式で返します。

- **メトリクス構成の更新**

  - POST `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config`
  - メトリクスマッピング構成を更新する JSON ペイロードを受け入れます。変更はすべての Worker ですぐに有効になります。

- **既定のメトリクス構成の取得**
  - GET `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/default-config`
  - 参照やリセットに使える、既定のメトリクスマッピング構成を JSON 形式で返します。

### 使用例 { #example-usage }

**現在の構成の取得：**

```bash
curl http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config
```

**構成の更新：**

```bash
curl -X POST http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config \
     -H "Content-Type: application/json" \
     -d @custom_metrics_config.json
```

*（`custom_metrics_config.json` は、新しい構成ファイルです）*

**既定の構成の取得：**

```bash
curl http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/default-config
```

> **注意**：構成は有効な JSON 形式で指定してください。

## GPUStack が公開するメトリクス { #metrics-exposed-by-gpustack }

次のメトリクスを GPUStack が公開し、Prometheus で収集できます。各メトリクスには、クラスター、Worker、モデル、インスタンスを識別する階層的なラベルが含まれます。

### LLM 提供ランタイムのメトリクス { #llm-serving-runtime-metrics }

| メトリクス名 | 型 | 説明 |
| --- | --- | --- |
| gpustack:num_requests_running | Gauge | 現在処理中のリクエスト数。 |
| gpustack:num_requests_waiting | Gauge | キューで待機中のリクエスト数。 |
| gpustack:num_requests_swapped | Gauge | CPU にスワップアウトされたリクエスト数。 |
| gpustack:prefix_cache_hit_rate | Gauge | プレフィックスキャッシュのヒット率。 |
| gpustack:kv_cache_usage_ratio | Gauge | KV キャッシュ使用率。1.0 は全使用を意味します。 |
| gpustack:prefix_cache_queries | Counter | プレフィックスキャッシュの問い合わせ数（合計トークン数）。 |
| gpustack:prefix_cache_hits | Counter | プレフィックスキャッシュのヒット数（合計トークン数）。 |
| gpustack:prompt_tokens | Counter | 処理したプリフィルトークンの合計数。 |
| gpustack:generation_tokens | Counter | 生成したトークンの合計数。 |
| gpustack:request_prompt_tokens | Histogram | リクエストごとに処理したプリフィルトークン数。 |
| gpustack:request_generation_tokens | Histogram | リクエストごとに処理した生成トークン数。 |
| gpustack:time_to_first_token_seconds | Histogram | 最初のトークンを生成するまでの時間。 |
| gpustack:inter_token_latency_seconds | Histogram | 前のトークンを生成してから、次のトークンを生成するまでの時間。 |
| gpustack:time_per_output_token_seconds | Histogram | 生成トークンあたりの時間。 |
| gpustack:e2e_request_latency_seconds | Histogram | エンドツーエンドのリクエストレイテンシー。 |
| gpustack:request_success | Counter | 成功したリクエストの合計数。 |
| gpustack:request_preemptions | Counter | エンジンによるプリエンプションの合計数。 |

これらのメトリクスは、metrics_config.yaml の定義に従って、vLLM、SGLang、MindIE などの各ランタイムエンジンからマッピングされます。

### Worker のメトリクス { #worker-metrics }

| メトリクス名 | 型 | 説明 |
| --- | --- | --- |
| gpustack:worker_status | Gauge | Worker の状態（state ラベル付き）。 |
| gpustack:worker_node_os | Info | Worker ノードの OS 情報。 |
| gpustack:worker_node_kernel | Info | Worker ノードのカーネル情報。 |
| gpustack:worker_node_uptime_seconds | Gauge | Worker ノードの稼働時間（秒）。 |
| gpustack:worker_node_cpu_cores | Gauge | Worker ノードの CPU コア総数。 |
| gpustack:worker_node_cpu_utilization_rate | Gauge | Worker ノードの CPU 利用率。 |
| gpustack:worker_node_memory_total_bytes | Gauge | Worker ノードの総メモリ（バイト）。 |
| gpustack:worker_node_memory_used_bytes | Gauge | Worker ノードの使用中メモリ（バイト）。 |
| gpustack:worker_node_memory_utilization_rate | Gauge | Worker ノードのメモリ使用率。 |
| gpustack:worker_node_gpu | Info | Worker ノードの GPU 情報。 |
| gpustack:worker_node_gpu_cores | Gauge | Worker ノードの GPU コア総数。 |
| gpustack:worker_node_gpu_utilization_rate | Gauge | Worker ノードの GPU 利用率。 |
| gpustack:worker_node_gpu_temperature_celsius | Gauge | GPU 温度（摂氏）。 |
| gpustack:worker_node_gpu_power_limit_watts | Gauge | GPU の電力管理上限（ワット）。 |
| gpustack:worker_node_gpu_power_used_watts | Gauge | GPU の消費電力（ワット）。 |
| gpustack:worker_node_gram_total_bytes | Gauge | GPU RAM の総量（バイト）。 |
| gpustack:worker_node_gram_allocated_bytes | Gauge | 割り当て済み GPU RAM（バイト）。 |
| gpustack:worker_node_gram_used_bytes | Gauge | 使用中の GPU RAM（バイト）。 |
| gpustack:worker_node_gram_utilization_rate | Gauge | GPU RAM の使用率。 |
| gpustack:worker_node_filesystem_total_bytes | Gauge | ファイルシステムの総容量（バイト）。 |
| gpustack:worker_node_filesystem_used_bytes | Gauge | ファイルシステムの使用量（バイト）。 |
| gpustack:worker_node_filesystem_utilization_rate | Gauge | ファイルシステムの使用率。 |

### Server のメトリクス { #server-metrics }

| メトリクス名 | 型 | 説明 |
| --- | --- | --- |
| gpustack:cluster | Info | クラスター情報（ID、名前、プロバイダー）。 |
| gpustack:cluster_status | Gauge | クラスターの状態（state ラベル付き）。 |
| gpustack:model | Info | モデル情報（ID、名前、ランタイム、ソース、カテゴリー）。 |
| gpustack:model_desired_instances | Gauge | 全ロールの目標インスタンス数の合計。停止時は 0。 |
| gpustack:model_running_instances | Gauge | ルーターとドレイン中のインスタンスを含む実行中のインスタンス数。 |
| gpustack:model_unready_instances | Gauge | ロールごとに算出した準備完了インスタンスの不足数の合計。 |
| gpustack:model_instance_status | Gauge | 各モデルインスタンスの状態（state ラベル付き）。 |
| gpustack:model_instance_restart_count | Gauge | モデルインスタンスの再起動回数。 |
| gpustack:model_instance_latest_restart_time | Gauge | モデルインスタンスの最終再起動時刻（Unix タイムスタンプ、秒）。 |
| gpustack:server_gc_full_duration_seconds    | Histogram | サーバーでのフル GC（第 2 世代）の所要時間（秒）。 |

大規模なクラスターでは、フル GC の頻発により API リクエストが遅延することがあります。サーバーのメトリクスを有効にすると、`100 * rate(gpustack:server_gc_full_duration_seconds_sum[15m])` で各サーバーがフル GC に費やす時間の割合（%）を推定できます。リクエストの遅延やプロセスの常駐メモリ使用量（RSS）と比較してください。

デフォルトでは、サーバーは Python の GC しきい値を維持します。フル GC の頻度を下げた場合の効果を確認するには、サーバーで [`GPUSTACK_SERVER_GC_THRESHOLD2=500`](../environment-variables.md#server-garbage-collection) を設定し、再起動します。`threshold2` の末尾の `2` は Python で最も古い世代を示します。しきい値の単位は第 1 世代の GC の回数です。フル GC を実行するかどうかは、[Python の他の条件](https://docs.python.org/3.11/library/gc.html#gc.set_threshold)にも左右されます。ワーカーの設定は変わりません。しきい値を高くすると、到達不能なオブジェクトが長く残り、メモリ使用量が増えることがあります。1 回の GC の所要時間に上限は設けられません。元に戻すには環境変数を削除し、サーバーを再起動します。

### イベントバスのメトリクス { #event-bus-metrics }

| メトリクス名 | 型 | 説明 |
| --- | --- | --- |
| gpustack:bus_subscribers | Gauge | `topic` + `source` ごとのアクティブなバス購読者数（`source=streaming` を共有する場合があり、開いている watch ストリームごとに 1 つ）。 |
| gpustack:bus_queue_depth | Gauge | `topic`+`source` を共有する購読者間の最大キュー深度。 |
| gpustack:bus_queue_capacity | Gauge | 購読者ごとのキューの最大サイズ（後述の環境設定を参照）。 |
| gpustack:bus_queue_full | Gauge | `topic`+`source` を共有する購読者に満杯のキューがあれば 1。 |
| gpustack:bus_queue_saturation_ratio | Gauge | `[0, 1]` 内の `qsize / maxsize` の最大値。0.8 を継続して超える場合は、消費が遅いことを示します。 |
| gpustack:bus_subscriber_latest_keys | Gauge | 集約された UPDATED 配信を待つ ID の最大数（`latest_by_key` のサイズ）。 |
| gpustack:bus_events_total | Counter | `topic`+`source` を共有する購読者全体の累積イベント数の合計。追加ラベルは `kind`、`event_type`。 |

> **注意**：すべてのメトリクスには、詳細な監視と絞り込みのために、クラスター、Worker、モデル、インスタンス、ユーザーなどの関連識別子のラベルが付いています。

## 高速ネットワーク（InfiniBand / RoCE）リンクヘルス { #high-speed-network-infiniband-roce-link-health }

Linux の GPUStack Worker は、ポート `10151` の組み込み Worker `MetricExporter` を通じて、アダプターごと・ポートごとの InfiniBand および RoCE リンクヘルステレメトリを収集します。組み込みの Prometheus スタックと外部の Prometheus スクレイパー（`tunnel` プロキシモードの Worker を含む）の双方が、外部の `node_exporter` なしでこれらのメトリクスを自動収集します。

### RDMA リンクヘルスメトリクス { #rdma-link-health-metrics }

#### ポートメタデータと動作状態 { #port-metadata-and-operational-state }

| メトリクス名 | 種別 | 説明 |
| --- | --- | --- |
| `gpustack:worker_rdma_port_info` | Gauge (`1.0`) | 物理 RDMA ポートごとのメタデータ系列。不変ラベル（`worker_id`、`worker_uuid`、`owner_principal_id`、`adapter`、`port`、`link_layer`）と可変メタデータラベル（`netdev`、`pci_bdf`、`rate_gbps`、`worker_name`）を持ちます。 |
| `gpustack:worker_rdma_port_state` | Gauge | 各物理 RDMA ポートの動作状態コード：`0=UNKNOWN`、`1=DOWN`、`2=INIT`、`3=ARMED`、`4=ACTIVE`、`5=ACTIVE_DEFER`。不変ラベル（`worker_id`、`worker_uuid`、`owner_principal_id`、`adapter`、`port`、`link_layer`）のみでキー付けされます。 |

累積 RDMA カウンターと `gpustack:worker_rdma_port_state` には、6 つの不変ポート識別ラベル（`worker_id`、`worker_uuid`、`owner_principal_id`、`adapter`、`port`、`link_layer`）のみを付与します。可変フィールド（`netdev`、`pci_bdf`、`rate_gbps`、`worker_name`）は `gpustack:worker_rdma_port_info` にのみ保持します。カウンター系列から可変属性を分離することで、ネットワークインターフェース名の変更、リンク速度の再ネゴシエーション、Worker 名の変更によって累積 `_total` 時系列が分断されるのを防ぎます。

#### 累積リンクヘルスおよびスループットカウンター { #cumulative-link-health-and-throughput-counters }

以下のすべてのカウンターは `(worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)` のみでキー付けされます。

| メトリクス名 | 種別 | 単位 | 説明 |
| --- | --- | --- | --- |
| `gpustack:worker_rdma_link_down_total` | Counter | `events` | RDMA ポートのリンクダウン遷移回数の累積値。 |
| `gpustack:worker_rdma_pcs_symbol_errors_total` | Counter | `errors` | RDMA ポートの PCS シンボルエラー数の累積値。 |
| `gpustack:worker_rdma_fec_corrected_bits_total` | Counter | `bits` | RDMA ポートの FEC 訂正ビット数の累積値。 |
| `gpustack:worker_rdma_fec_corrected_blocks_total` | Counter | `blocks` | RDMA ポートの FEC 訂正ブロック数の累積値。 |
| `gpustack:worker_rdma_fec_uncorrectable_blocks_total` | Counter | `blocks` | RDMA ポートの FEC 訂正不能ブロック数の累積値。 |
| `gpustack:worker_rdma_port_rcv_errors_total` | Counter | `errors` | RDMA ポートの受信エラー数の累積値。 |
| `gpustack:worker_rdma_port_xmit_discards_total` | Counter | `packets` | RDMA ポートの送信破棄パケット数の累積値。 |
| `gpustack:worker_rdma_excessive_buffer_overrun_errors_total` | Counter | `errors` | RDMA ポートの過度なバッファオーバーランエラー数の累積値。 |
| `gpustack:worker_rdma_np_cnp_sent_total` | Counter | `packets` | RoCE 通知ポイントで送信された CNP 数の累積値。 |
| `gpustack:worker_rdma_rp_cnp_handled_total` | Counter | `packets` | RoCE 反応ポイントで処理された CNP 数の累積値。 |
| `gpustack:worker_rdma_out_of_buffer_total` | Counter | `packets` | RDMA ポートのバッファ不足イベント数の累積値。 |
| `gpustack:worker_rdma_rx_bytes_total` | Counter | `bytes`（レートクエリでは `bytes_per_second`） | RDMA ポートの受信バイト数の累積値。 |
| `gpustack:worker_rdma_tx_bytes_total` | Counter | `bytes`（レートクエリでは `bytes_per_second`） | RDMA ポートの送信バイト数の累積値。 |

カウンター収集は次のルールに従います。

- **64 ビットカウンター優先**：GPUStack は、狭い InfiniBand PMA `counters/`（`255` や `65535` で飽和する 8 ビットの `link_downed` や 16 ビットの `symbol_error` など）よりも、64 ビットのベンダー `hw_counters/`、拡張カウンター（`counters_ext/`）、netdev カウンター、および Linux Generic Netlink `ethtool` 統計を優先します。
- **FEC 系列の分離**：`gpustack:worker_rdma_fec_corrected_bits_total`、`gpustack:worker_rdma_fec_corrected_blocks_total`、`gpustack:worker_rdma_fec_uncorrectable_blocks_total` は別々のメトリクスとして維持されます。GPUStack が訂正ビット数を訂正ブロック数に合算することはありません。
- **バイト換算**：InfiniBand および RoCE の `port_rcv_data` と `port_xmit_data` カウンターは 4 バイトワード単位で報告されるため、4 倍してバイト単位で公開します。Ethernet の `netdev` フォールバックカウンター（`statistics/rx_bytes`、`statistics/tx_bytes`）はそのままバイト単位で公開します。
- **`Unavailable` と `0` の区別**：ドライバー、NIC、またはカーネルがカウンターを公開していない場合や `UINT64_MAX` センチネル値を返す場合、GPUStack は `0` を出力せず `/metrics` からそのサンプルを省略し、UI 上で `Unavailable` と表示します。

### 収集要件、コンテナに関する注意事項、および適用範囲 { #collection-requirements-container-notes-and-scope-boundaries }

- **Worker からの自動公開**：Worker `MetricExporter`（`:10151`）は、組み込み Prometheus と外部 Prometheus（`tunnel` フォワードプロキシ経由でスクレイプされる Worker を含む）の両方に対してすべての RDMA ポートメトリクスを直接公開します。`node_exporter` を追加展開したり、ホストから Worker へのリラベルルールを設定したりする必要はありません。
- **物理 PCIe アダプターのみ対象**：GPUStack は `/sys/class/infiniband` を検査し、障害中やフラッピング中のポートも可視化できるよう、すべての動作状態（`DOWN`、`INIT`、`ARMED`、`ACTIVE`、`ACTIVE_DEFER`、`UNKNOWN`）にある物理ホスト PCIe InfiniBand および RoCE ポートを保持します。SR-IOV 仮想機能（`device/physfn`）および仮想ソフトウェア RDMA デバイス（PCI `device` シンボリックリンクを持たない `rxe` や `siw`）は除外されます。
- **コンテナ化された Worker**：ホストネットワーク（Docker の `--network=host` または Kubernetes の `hostNetwork: true`）で動作する Linux Worker は、アクティブなネットワーク名前空間で一致する `ifindex` を検証したうえで、sysfs カウンターを読み取り、Linux `>= 5.13` の Generic Netlink `ethtool`（`ETHTOOL_MSG_FEC_GET`、`ETHTOOL_MSG_STATS_GET`）をプロセス内で直接問い合わせます。`ethtool` CLI バイナリも `CAP_NET_ADMIN` も不要です。分離されたネットワーク名前空間や Generic Netlink 統計にアクセスできない古いカーネルで Worker が動作している場合、GPUStack は未対応カウンターを省略し、UI では `0` ではなく `Unavailable` と表示します。

!!! note "適用範囲"

    Ascend NPU オンボードのファームウェア RoCE ポート（Linux `/sys/class/infiniband` 外で管理されるもの）および Windows / macOS ホストは、Linux ホスト HCA リンクヘルス収集の対象外です。

### Prometheus アラートルール { #prometheus-alerting-rules }

繰り返される RDMA リンクドロップや新たに観測された訂正不能 FEC ブロックを検知するには、以下のそのままコピーして使える `groups:` ルールファイルを Prometheus 設定に追加します。

両方の式は、6 つの不変ポート識別ラベルすべて（`worker_id`、`worker_uuid`、`owner_principal_id`、`adapter`、`port`、`link_layer`）で `gpustack:worker_rdma_port_info` と結合し、`group_left(worker_name, netdev)` を使用します。6 ラベルの完全なポートキーで結合することで物理ポートごとに厳密な 1 対 1 一致が保証され、マルチポートまたはマルチアダプター構成の Worker における Prometheus の多対多結合エラーを防ぎます。

```yaml
groups:
  - name: gpustack-rdma-link-health
    rules:
      - alert: GPUStackWorkerRDMALinkFlapping
        expr: |
          (increase(gpustack:worker_rdma_link_down_total[15m]) >= 2)
            * on (worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)
            group_left(worker_name, netdev)
            gpustack:worker_rdma_port_info
        for: 0m
        labels:
          severity: warning
        annotations:
          summary: "Repeated RDMA link drops on worker {{ $labels.worker_name }} ({{ $labels.adapter }} port {{ $labels.port }})"
          description: >-
            Worker {{ $labels.worker_name }} (worker_id={{ $labels.worker_id }})
            recorded {{ $value }} link-down transitions in the last 15 minutes on
            {{ $labels.link_layer }} adapter {{ $labels.adapter }} port {{ $labels.port }}
            (netdev={{ $labels.netdev }}).

      - alert: GPUStackWorkerRDMAUncorrectableFEC
        expr: |
          (increase(gpustack:worker_rdma_fec_uncorrectable_blocks_total[5m]) > 0)
            * on (worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)
            group_left(worker_name, netdev)
            gpustack:worker_rdma_port_info
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "Uncorrectable FEC blocks on worker {{ $labels.worker_name }} ({{ $labels.adapter }} port {{ $labels.port }})"
          description: >-
            Worker {{ $labels.worker_name }} (worker_id={{ $labels.worker_id }})
            observed {{ $value }} uncorrectable FEC blocks in the last 5 minutes on
            {{ $labels.link_layer }} adapter {{ $labels.adapter }} port {{ $labels.port }}
            (netdev={{ $labels.netdev }}).
```
