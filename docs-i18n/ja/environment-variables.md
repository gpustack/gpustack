---
translation_status: translated
---

# 環境変数 { #environment-variables }

GPUStack は、設定用のさまざまな環境変数をサポートします。

ほとんどのコマンドラインパラメーターは、`GPUSTACK_` 接頭辞を付けた大文字の環境変数でも設定できます（例：`--data-dir` は `GPUSTACK_DATA_DIR` で設定可能）。

環境変数で設定できるコマンドラインパラメーターの全一覧は、[CLI リファレンス](cli-reference/start.md#available-environment-variables)をご覧ください。ここでは扱いません。

### 優先順位 { #priority-order }

設定値は、次の優先順位で適用されます（高い順）。

1. コマンドライン引数
2. 環境変数
3. 設定ファイル
4. 設定画面で保存した有効な値（対応する項目のみ）
5. デフォルト値

コマンドライン引数は常に環境変数を上書きし、環境変数は設定ファイルの値を上書きします。

### 一般設定とトラブルシューティング { #general-and-troubleshooting }

プラットフォーム管理者として **設定 → 一般設定とトラブルシューティング** を開きます。デプロイ時に明示した値が優先され、該当する項目は画面上で読み取り専用になります。指定を解除した後、停止中の設定を再適用するには、内容を確認して保存し直してください。

- **Server の外部 URL**（`GPUSTACK_SERVER_EXTERNAL_URL`）。ログインのコールバックとクラスターへのアクセスに使う HTTPS ベース URL を入力します。URL を保存または削除した後は、**すべてのサーバー**を再起動してください。
- **システムのデフォルトレジストリ**（`GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY`）。`registry.example.com:5000/team` のようにスキームなしで入力します。Worker は登録時にデフォルトのレジストリを取得します。変更を今後のデプロイに反映するには、既存の Worker を再起動してください。クラスターで指定したレジストリが優先されます。
- **Server のログレベル**（デプロイ時は `GPUSTACK_DEBUG` でデバッグモードを制御）。各サーバーは 5 秒ごとに GPUStack アプリケーションのログレベルの変更を確認します。`DEBUG` と `TRACE` ではデバッグモードがオンになり、オフにすると `INFO` に戻ります。ワーカーのログには影響しません。

**更新を確認** を選ぶと、GPUStack のバージョンを手動で確認できます。同じ画面でモデルカタログ、内蔵バックエンド、コミュニティバックエンド、内蔵 Router、KV キャッシュプロバイダーの更新元も管理できます。

## GPUStack コアの環境変数 { #gpustack-core-environment-variables }

これらの環境変数は、主に外部サービスとの連携に使用します。

**適用先**列は、環境変数を設定する場所を示します。

- **サーバー**：GPUStack サーバーに適用。
- **ワーカー**：GPUStack ワーカーに適用。
- **モデル**：モデルのデプロイ設定に適用。

### プロキシ設定 { #proxy-configuration }

| <div style="width:100px">変数</div> | 説明 | デフォルト | 適用先 |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------- | --------------- |
| `HTTP_PROXY`                            | HTTP プロキシの URL。例：`http://proxy-server:port` | （空） | サーバーとワーカー |
| `HTTPS_PROXY`                           | HTTPS プロキシの URL。例：`https://proxy-server:port` | （空） | サーバーとワーカー |
| `NO_PROXY`                              | 対象外とするホストのコンマ区切り一覧。例：`127.0.0.1,10.0.0.0/8,192.168.0.0/16,172.16.0.0/16,localhost,cluster.local` | （空） | サーバーとワーカー |

### Hugging Face Hub { #hugging-face-hub }

| <div style="width:100px">変数</div> | 説明 | デフォルト | 適用先 |
| --------------------------------------- | -------------------------------------------------------- | ------- | --------------- |
| `HF_ENDPOINT`                           | Hugging Face Hub のエンドポイント。例：`https://hf-mirror.com` | （空） | サーバーとワーカー |
| `HF_TOKEN`                              | Hugging Face Hub のアクセストークン。 | （空） | サーバーとワーカー |

### デバッグ { #debugging }

| 変数 | 説明 | 既定値 | 適用対象 |
| --- | --- | --- | --- |
| `GPUSTACK_DEBUG_ENABLE_TRACEMALLOC` | 起動時に Python のメモリ割り当て追跡を有効にします。`--debug` とは独立しています。追跡には CPU とメモリの追加負荷がかかります。変更後は GPUStack の再起動が必要です。 | `false` | Server と Worker |

### サーバーのガベージコレクション { #server-garbage-collection }

| 変数 | 説明 | 既定値 | 適用対象 |
| --- | --- | --- | --- |
| `GPUSTACK_SERVER_GC_THRESHOLD2` | サーバーは `gc.set_threshold()` で Python の第 2 世代のガベージコレクションのしきい値を設定します。正の整数を指定してください。値が無効な場合、サーバーは警告を記録し、現在のしきい値を維持します。 | 未設定（Python の現在のしきい値） | サーバー |

しきい値を高くすると（例 `500`）、フル GC の頻度が下がる一方で、メモリ使用量が増えることがあります。変数の設定または削除後にサーバーを再起動し、[サーバーのメトリクス](user-guide/observability.md#server-metrics)でフル GC の停止時間とメモリ使用量を確認してください。

### 組み込み Prometheus { #built-in-prometheus }

| 変数 | 説明 | デフォルト | 適用先 |
| --- | --- | --- | --- |
| `GPUSTACK_BUILTIN_PROMETHEUS_RETENTION_TIME` | メトリクスの最大保持期間。例：`90d`（`--storage.tsdb.retention.time`）。 | （空） | サーバー |
| `GPUSTACK_BUILTIN_PROMETHEUS_RETENTION_SIZE` | メトリクスの保存容量の上限。例：`80GB`（`--storage.tsdb.retention.size`）。 | （空） | サーバー |

サーバーコンテナに設定して再起動します。空の場合、対応するフラグは渡されません。両方を設定した場合、Prometheus は先に達した上限を適用します。先行書き込みログと一時ファイル用のディスク容量も確保してください。

### データベース設定 { #database-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
| -------------------------- | -------------------------------------------- | ------- | ---------- |
| `GPUSTACK_DB_ECHO`         | データベースのクエリーログを有効化。 | `false` | サーバー |
| `GPUSTACK_DB_POOL_SIZE`    | データベース接続プールのサイズ。 | `30`    | サーバー |
| `GPUSTACK_DB_MAX_OVERFLOW` | データベース接続プールの最大オーバーフロー数。 | `20`    | サーバー |
| `GPUSTACK_DB_POOL_TIMEOUT` | データベース接続プールのタイムアウト（秒）。 | `30`    | サーバー |
| `GPUSTACK_DB_POOL_RECYCLE` | データベース接続の再利用時間（秒）。 | `1800`  | サーバー |
| `GPUSTACK_DB_IDLE_IN_TRANSACTION_SESSION_TIMEOUT_SECONDS` | PostgreSQL の `idle_in_transaction_session_timeout`（秒）。トランザクションを開いたままアイドル状態のセッションを終了し、リークしたセッションによるプール枯渇を防ぎます。実行中のクエリには影響しません。`0` で無効化。PostgreSQL 以外では無視されます。 | `28800` | サーバー |
| `GPUSTACK_DATA_MIGRATION` | `true` にすると、起動時にデータディレクトリ内の旧組み込み SQLite データベースを移行します。[移行](migration.md)を参照してください。 | `false` | サーバー |

### ネットワーク設定 { #network-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------- | --------------- |
| `GPUSTACK_PROXY_TIMEOUT_SECONDS`               | プロキシする推論リクエストの絶対的な時間上限（秒）。 | `1800`  | サーバーとワーカー |
| `GPUSTACK_LOG_STREAM_TIMEOUT_SECONDS` | Worker へのリアルタイムログリクエストの合計時間上限（秒）。モデルインスタンス、ベンチマーク、KV Cache に適用されます。`0` を指定すると合計時間の上限が無効になりますが、出力のないアイドルストリームは引き続き `GPUSTACK_PROXY_TIMEOUT_SECONDS`（デフォルトは `1800`）でタイムアウトします。 | `GPUSTACK_PROXY_TIMEOUT_SECONDS` (デフォルトは `1800`) | サーバー |
| `GPUSTACK_PROXY_TTFT_TIMEOUT_SECONDS`          | ストリーミング応答の最初のチャンクを待つ時間の上限（秒）。キュー待ちとプリフィルを含むため、余裕のある値にします。 | `300`   | サーバーとワーカー |
| `GPUSTACK_PROXY_STREAM_IDLE_TIMEOUT_SECONDS`   | ストリーミング応答開始後のチャンク間の最大間隔（秒）。本文が最後にまとめて届く非ストリーミング応答には適用しません。長いツール呼び出しの引数を生成している間は何も送信しないバックエンドがあるため、小さすぎない値にしてください。`0` にするとこのチェックを無効化し、`GPUSTACK_PROXY_TIMEOUT_SECONDS` のみが適用されます。 | `300`    | サーバーとワーカー |
| `GPUSTACK_PROXY_UPSTREAM_IDLE_TIMEOUT_SECONDS` | Higress のアップストリーム接続プールのアイドルタイムアウト（秒）。アイドル接続を回収する設定で、リクエストの継続時間を制限するものではありません。 | `3`     | サーバー |
| `GPUSTACK_TUNNEL_COALESCE_MS` | ワーカーがトンネルセッションの応答を転送してから次のチャンクを読み取るまでの待機時間（ミリ秒）。連続して届くチャンクを 1 つのトンネルメッセージにまとめます。ストリーミング応答にはバッチごとに最大でこの時間の遅延が加わりますが、無通信の後の最初のチャンクは遅延しません。トンネルプロキシモードのワーカーにのみ適用されます。`0` で無効になります。 | `5` | ワーカー |
| `GPUSTACK_TCP_CONNECTOR_LIMIT`                 | HTTP クライアントの TCP コネクター上限。 | `1000`  | サーバーとワーカー |
| `GPUSTACK_SKIP_RESERVE_EPHEMERAL_PORTS` | 起動時に GPUStack の設定済みポート範囲を `/proc/sys/net/ipv4/ip_local_reserved_ports` に書き込む処理をスキップします。ホスト側で予約を管理している場合や、予約によりエフェメラルポートが不足する場合に使用します。 | `false` | ワーカー |

### サーバーキャッシュ設定 { #server-cache-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
| ----------------------------------- | ---------------------------- | ------- | ---------- |
| `GPUSTACK_SERVER_CACHE_TTL_SECONDS` | サーバーキャッシュの TTL（秒）。 | `600`   | サーバー |
| `GPUSTACK_AUTH_CACHE_TTL_SECONDS`   | シングルノードサーバーでコミット後に無効化される認証キャッシュ（`UserService.get_by_id`、`APIKeyService.get_by_access_key`）の TTL（秒）。マルチレプリカ構成では引き続き `GPUSTACK_SERVER_CACHE_TTL_SECONDS` を使用します。ORM フックを経由せずにデータベースの認証情報を直接編集した場合、シングルノードではこの TTL（デフォルト 1 時間）まで反映が遅れることがあります。 | `3600`  | サーバー |

### 認証とセキュリティ { #authentication-security }

| 変数 | 説明 | デフォルト | 適用先 |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | --------------- |
| `GPUSTACK_JWT_TOKEN_EXPIRE_MINUTES` | Web UI の各セッショントークンとその Cookie の有効期間（分、1〜525600）。使用中のセッションは有効期限前に更新できます。 | `120` | サーバー |
| `GPUSTACK_SYSTEM_SETTINGS_KEY` | 設定画面で保存する認証情報の暗号化に使う Fernet キーです。明示した値がローカルキーより優先されます。JWT 署名キーとは別のキーを使ってください。 | （未設定） | サーバー |
| `GPUSTACK_SYSTEM_SETTINGS_READ_ONLY` | サーバーのバージョンが混在する間、管理者によるシステム設定の変更とテストを禁止します。適用済みの設定は引き続き有効です。 | `false` | サーバー |
| `GPUSTACK_PROVIDER_TEST_EGRESS_ALLOWLIST` | 呼び出し元が指定するベース URL に接続するプロバイダーエンドポイント（`/get-models`、`/test-model`、`/test-decision-model`）の接続先を許可する CIDR、IP アドレス、DNS 名の一覧。ホスト名が指定名と一致またはドット境界で終わる場合、あるいは名前解決された全アドレスが指定 CIDR 内にある場合にのみ許可します。それ以外（http(s) 以外のベース URL を含む）は拒否します。空の場合は制限なし。例：`api.openai.com,10.0.1.0/24,vllm.internal.corp` | （空） | サーバー |
| `GPUSTACK_WORKER_ALLOWED_MODEL_PATHS` | ワーカーの `/files/*` エンドポイントが `cache_dir` と併せて参照できる絶対ディレクトリパスのカンマ区切り一覧。空でない場合、すべての `/files/*` リクエストはシンボリックリンク解決後に一覧内のディレクトリまたは `cache_dir` 配下に収まる必要があります。一覧内の相対パス、`..` セグメント、ルートディレクトリは無視されます。空の場合は `cache_dir` 外の既存 `local_path` デプロイとの互換性を維持しつつ、`data_dir` 配下の `cache_dir` 以外のワーカー状態ファイルへのアクセスを拒否します。例：`/models,/mnt/nfs/models` | （空） | ワーカー |

内蔵データベースを使う単体の Docker サーバーでは、キーを指定しない場合、初回起動時に `<data_dir>/system_settings_key` が作成され、再起動後も使われます。このファイルはデータベースとは別にバックアップしてください。暗号化済みの設定がある場合、キーの紛失や破損時に新しいキーは生成されません。元のキーを復元してください。

Helm または外部データベースを使う場合、認証情報を読み書きするすべてのサーバーに同じ永続キーを `GPUSTACK_SYSTEM_SETTINGS_KEY` で指定します。Helm では、この項目を含む Secret の名前を `server.settingsKeySecretName` に指定します。

キーをローテーションするには、まず全サーバーを `old,new` に更新し、その後すべてを `new,old` に更新します。実際のキーを半角コンマで区切ってください。書き込みには先頭のキーだけが使われます。停止中のグループも含め、暗号化した認証情報を持つすべてのグループを新しいキーで書き直し、新しいキーだけで復号できることを確認してから古いキーを削除してください。キーの更新だけを目的に停止中のグループを有効にしないでください。

### ゲートウェイ設定 { #gateway-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ---------- |
| `GPUSTACK_GATEWAY_UPSTREAM_SERVER_ADDRESS` | 外部ゲートウェイが GPUStack サーバーへの接続に使うアドレス。[`--gateway-upstream-server-address`](cli-reference/start.md) と同じです。`--gateway-mode=external` で複数のサーバーを実行する場合に設定します。 | （空） | サーバー |
| `GPUSTACK_GATEWAY_PORT_CHECK_INTERVAL`             | GPUStack サーバーが組み込みゲートウェイの待受ポートを確認する間隔（秒）。 | `2`       | サーバー |
| `GPUSTACK_GATEWAY_PORT_CHECK_RETRY_COUNT`          | GPUStack サーバーが組み込みゲートウェイの待受ポートを確認する再試行回数。 | `300`     | サーバー |
| `GPUSTACK_GATEWAY_AUTH_RECONCILE_INTERVAL_SECONDS` | ゲートウェイがローカル認証する API キーを、サーバーがデータベースから再計算する間隔。ORM を介さない削除はイベントを発行しないため、公開ルートでは削除後もキーが有効であり続ける最悪時の時間を示します。 | `30`      | サーバー |
| `GPUSTACK_GATEWAY_AUTH_ALLOW_CUSTOM_KEYS`          | カスタム API キー（ユーザーがシークレットを指定したキー）をゲートウェイで認証できるか。無効でもキーは使用できますが、リクエストごとにサーバーへ問い合わせます。有効にすると、シークレット自体のソルトなし高速ハッシュを索引としてゲートウェイ設定に公開します。ハッシュはデプロイ間で同一なので、弱いシークレットは事前計算テーブルで破られます。`custom` にエントロピー要件はないため、ユーザーが独自のキーを選ぶ環境では無効にしてください。調整のたびに再読込され、新しいキーだけでなく、有効時に公開したカスタムキーも撤回されます。 | `true`    | サーバー |
| `GPUSTACK_GATEWAY_AUTH_MAX_CR_BYTES`               | サーバーがゲートウェイ認証プラグインに書き込むキーテーブルと公開ルートルールのバイト上限。etcd のオブジェクト上限約 1.5 MiB より小さく設定します。上限を超えたキーは、リクエストごとにサーバー経由で認証します。 | `1100000` | サーバー |
| `GPUSTACK_GATEWAY_TLS_MIN_PROTOCOL_VERSION`        | ゲートウェイの HTTPS リスナーが受け付ける最小 TLS バージョン。`TLSv1.0`、`TLSv1.1`、`TLSv1.2`、`TLSv1.3` のいずれかで、ほかは起動時に拒否します。空の場合、TLS 1.0 と 1.1 を受け付ける Higress のデフォルトを維持します。`incluster` モードでは無視します。下記を参照。 | （空） | サーバー |
| `GPUSTACK_GATEWAY_TLS_MAX_PROTOCOL_VERSION`        | リスナーが受け付ける最大 TLS バージョン。値と適用範囲は同じで、通常は不要です。 | （空） | サーバー |
| `GPUSTACK_GATEWAY_UPSTREAM_CONCURRENCY_THRESHOLD`  | 組み込み Higress Pilot に `DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD` として渡されるデフォルトの上流サーキットブレーカー上限（`max_connections`、`max_pending_requests`、`max_requests`）。Higress のデフォルト `10000` から引き上げられており、2,000 台超のワーカー（各 5 本の永続 watch ストリーム）で `503 upstream_cx_overflow` が発生するのを防ぎます。値は `>= 1024` に制限されます。`incluster` モードでは Helm の `higress-core.global.defaultUpstreamConcurrencyThreshold` を使用してください。 | `100000` | サーバー |

TLS バージョンの設定は `GPUSTACK_GATEWAY_MIRROR_INGRESS_NAME` で
指定した Ingress に書き込まれ、GPUStack が生成する
各 LLM ルートの Ingress は、その上下限をコピーします。
`incluster` モードではその Ingress は Helm チャートに属するため、
代わりに `server.ingress.tls.minProtocolVersion` / `maxProtocolVersion` を設定します。
環境変数は無視され、指定すると警告を記録します。変更は対象の Ingress に即時適用され、
既存の LLM ルートには次回の調整時に反映されます。
即時反映するにはサーバーを再起動します。

ゲートウェイプラグインの設定**内部**に反映する項目は、
ここではなく設定ファイルの `gateway_plugin` に指定します。
これにより、設定ファイルの値は次回の調整時、
ここの環境変数は再起動時という適用時点が明確になります。以下の 2 項目は移動済みで非推奨です。
設定ファイルで上書き可能なデフォルト値としては引き続き有効なため、
更新時に既存のデプロイ設定が意図せず元に戻ることはありません。
どちらかを設定すると警告を記録します。

| 非推奨の変数 | 説明 | 置き換え先 | デフォルト | 適用先 |
| ----------------------------------------------------- | -------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------ | ---------- |
| `GPUSTACK_HIGRESS_EXT_AUTH_TIMEOUT_MS`                | ゲートウェイの認証呼び出しタイムアウト（ミリ秒）。 | `gateway_plugin.gpustack-ext-auth.config.authz.timeout`    | `30000`                              | サーバー |
| `GPUSTACK_GATEWAY_AI_STATISTICS_PLUGIN_CONTENT_TYPES` | トークン使用量を計測するコンテンツタイプのコンマ区切り一覧。 | `gateway_plugin.ai-statistics.config.enable_content_types` | `application/json,text/event-stream` | サーバー |

### 推論の可観測性の設定 { #inference-observability-configuration }

| 変数 | 説明 | デフォルト | 対象 |
| --- | --- | --- | --- |
| `GPUSTACK_MANAGED_TRACE_EXPORT` | 組み込み Tempo を維持し、設定画面で管理するトレース経路を有効にします。 | `false` | Server |
| `GPUSTACK_MANAGED_LOG_EXPORT` | 設定画面で管理するログ経路用に構造化ログを有効にします。 | `false` | Server & Worker |
| `GPUSTACK_DISABLE_TRACING` | GPUStack が管理するトレースのエクスポートと組み込み Tempo を無効にします。 | `false` | サーバー & ワーカー |
| `GPUSTACK_TRACE_OTLP_ENDPOINT` | トレースのエクスポート先となる外部の OTLP/gRPC `host:port`。設定すると、デフォルトの組み込み Tempo レシーバーに代わって使用されます。 | — | サーバー & ワーカー |
| `GPUSTACK_TRACE_ADVERTISE_ENDPOINT` | 新しく生成するワーカー登録コマンドに含める外部 OTLP/gRPC レシーバーの `host:port`。組み込み Tempo を使用する場合など、サーバーのトレース取り込み API が有効なときは、GPUStack はこの設定を無視します。 | — | サーバー |
| `GPUSTACK_TRACE_QUERY_URL` | デプロイの詳細画面でトレースを検索するための Tempo の HTTP(S) ベース URL。 | — | サーバー |
| `GPUSTACK_TRACE_INGEST_PORT` | 認証済み Worker のトレースを受け取る trace-ingest の内部 HTTP ポート。外部への公開は不要です。 | `30082` | サーバー |
| `GPUSTACK_WORKER_TRACE_INGEST_PORT` | Worker のトレース送信先の Server ポート。同じリリースで組み込み Tempo と既定の Server URL を使う場合、Helm が設定します。 この設定は HTTP にのみ適用されます。HTTPS では設定されたゲートウェイ URL を使います。 | — | Worker |
| `GPUSTACK_LOG_OTLP_ENDPOINT` | OTLP/HTTP の完全なログ取り込み URL。例は `http://<collector-host>:4318/v1/logs` です。設定すると構造化ログのエクスポートが有効になります。 | — | サーバー & ワーカー |
| `GPUSTACK_LOG_QUERY_URL` | `GET /v2/system/logs` およびアシスタント/MCP の `query_system_logs` ツールでエクスポート済みプラットフォームログを検索するための Loki の HTTP(S) ベース URL。[システムヘルスとエクスポートログの検索](user-guide/observability.md#system-health-and-exported-log-queries)を参照してください。 | — | サーバー |
| `GPUSTACK_LOG_QUERY_AUTHORIZATION` | HTTPS の Loki ログ検索に使用する `Authorization` ヘッダー値。`GPUSTACK_LOG_QUERY_URL` に `https://` を使用している必要があります。 | — | サーバー |
| `GPUSTACK_LOG_QUERY_CA_FILE` | HTTPS の Loki ログ検索を検証するためのカスタム CA バンドルのパス。`GPUSTACK_LOG_QUERY_URL` に `https://` を使用している必要があります。 | — | サーバー |
| `GPUSTACK_LOG_REDACT_PATTERNS` | エクスポートするログの一致箇所をマスクするための、空でない RE2 正規表現の JSON 配列です。[エクスポートするログのマスキング](user-guide/observability.md#redact-exported-logs)を参照してください。 | `[]` | サーバー & ワーカー |

### トレースストレージの設定 { #trace-storage-configuration }

| 変数 | 説明 | デフォルト | 対象 |
| --- | --- | --- | --- |
| `GPUSTACK_BUILTIN_TEMPO_OTLP_LISTEN_ADDRESS` | Docker 組み込み Tempo の OTLP/gRPC レシーバーが待ち受ける IP アドレスです（デフォルトのポートは `4317`）。リモートワーカーを使用する場合は、デフォルトのループバックアドレスを使用します。ワーカーのローカルトレースプロキシは認証が必要なサーバー API を経由してスパンを送信し、Tempo のクライアント証明書はサーバーに保持されます。 | `127.0.0.1` | サーバー |
| `GPUSTACK_BUILTIN_TEMPO_RETENTION` | Docker に組み込まれた Tempo のブロック保持期間です。`72h` のように正の Go の期間を指定します。無効な値の場合は警告が記録され、`168h` が使われます。[推論ログとトレース](user-guide/observability.md#inference-logs-and-traces)を参照してください。 | `168h` | サーバー |

### 使用量追跡の設定 { #usage-tracking-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ | ---------- |
| `GPUSTACK_TIMEZONE`                                | すべての使用量ビューのバケット分けと Last Active・イベント時刻の表示に使用する、プラットフォーム共通の IANA タイムゾーン（例：`Asia/Shanghai`。下記注記を参照）。空の場合は OS のローカルタイムゾーン（`TZ` / `/etc/localtime`）。非推奨の `GPUSTACK_USAGE_ROLLUP_TIMEZONE` を置き換えます（別名としては引き続き有効）。 | （空） | サーバー |
| `GPUSTACK_USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN`   | ゲートウェイレポートが `completed=false` かつ `input_token` が空の場合、プロンプトトークン数の推定に使う 1 トークンあたりのバイト数の除数。デフォルトは英語中心の GPT 系トークナイザー向けです。CJK 中心の処理では小さく（例：`2`）します。 | `4`          | サーバー |
| `GPUSTACK_USAGE_ESTIMATED_TOKENS_PER_OUTPUT_CHUNK` | 不完全なストリームで `output_token` が空の場合、完了トークン数の推定に使うチャンクあたりのトークン数の乗数。 | `1`          | サーバー |
| `GPUSTACK_USAGE_DETAILS_RETENTION_MONTHS`          | `model_usage_details`（リクエスト単位の監査テーブル）の保持期間。`COALESCE(completed_at, created_at)` を基準として、この期間より古い行をリーダー専用のアーカイバーが `model_usage_details_archive` に移動します。 | `13`         | サーバー |
| `GPUSTACK_USAGE_DETAILS_ARCHIVE_CRON`              | 使用量明細の定期アーカイブの Cron 式（UTC）。このスケジュールに関係なく、サーバー起動時にも 1 回実行します。 | `0 3 * * *`  | サーバー |
| `GPUSTACK_USAGE_DETAILS_ARCHIVE_BATCH_SIZE`        | アーカイブ移動のバッチあたりの行数。小さくすると複製遅延に敏感な環境でトランザクションを短く保ち、大きくすると往復のオーバーヘッドを減らします。 | `1000`       | サーバー |
| `GPUSTACK_USAGE_DETAILS_BUFFER_MAX_SIZE`           | フラッシュ間にメモリーに保持するリクエスト明細バッファーの上限。DB 停止やスキーマ差異によってフラッシュが失敗し続けても、メモリー増加を制限します。超過時は最も古いレポートを破棄し（監査行とその使用量への寄与を一緒に破棄）、スロットルされた `WARNING` ログを記録します。 | `100000`     | サーバー |
| `GPUSTACK_RESOURCE_USAGE_TICK_SECONDS`             | インスタンス使用量コレクターの定期処理間隔（秒）。前回以降にライフサイクルイベントがなかった長時間実行中の GPU/CPU インスタンスについて、累積稼働時間をフラッシュします。 | `300`        | サーバー |
| `GPUSTACK_STORAGE_USAGE_TICK_SECONDS`              | 永続ボリューム（ストレージ）の使用量コレクターの定期処理間隔（秒）。 | `300`        | サーバー |
| `GPUSTACK_METERED_USAGE_SEAL_GRACE_SECONDS`        | 時間バケット終了から確定までの猶予（秒）。`now >= bucket_end + grace` で確定し、遅延イベントや時刻のずれを吸収します。定期処理間隔より大きくしてください。確定済みバケットは変更不可です。 | `900`        | サーバー |
| `GPUSTACK_METERED_USAGE_RETENTION_MONTHS`          | `metered_usage`（時間単位のリソース使用量集計）の保持期間。古い確定済み行をリーダー専用アーカイバーが `metered_usage_archive` に移動します。コレクターの精算対象期間（時間）より十分長くしてください。 | `13`         | サーバー |
| `GPUSTACK_METERED_USAGE_ARCHIVE_CRON`              | 計測使用量の定期アーカイブの Cron 式（UTC）。このスケジュールに関係なく、サーバー起動時にも 1 回実行します。 | `0 4 * * *`  | サーバー |
| `GPUSTACK_METERED_USAGE_ARCHIVE_BATCH_SIZE`        | 計測使用量のアーカイブ移動のバッチあたりの行数。小さくするとトランザクションを短く保ち、大きくすると往復のオーバーヘッドを減らします。 | `5000`       | サーバー |
| `GPUSTACK_USAGE_EVENTS_RETENTION_MONTHS`           | `resource_events`（リソースのライフサイクル・監査ログ）の保持期間。古い行をリーダー専用アーカイバーが `resource_events_archive` に移動します。 | `13`         | サーバー |
| `GPUSTACK_USAGE_EVENTS_ARCHIVE_CRON`               | リソースイベントの定期アーカイブの Cron 式（UTC）。このスケジュールに関係なく、サーバー起動時にも 1 回実行します。 | `30 3 * * *` | サーバー |
| `GPUSTACK_USAGE_EVENTS_ARCHIVE_BATCH_SIZE`         | リソースイベントのアーカイブ移動のバッチあたりの行数。 | `5000`       | サーバー |
| `GPUSTACK_USAGE_BREAKDOWN_MAX_NO_PAGINATION_ROWS`  | ページ分割しない（`page=-1`）内訳が返せる最大バケット数。傾向グラフとエクスポートは全系列を一度に取得します。超過リクエストは黙って切り詰めず、HTTP 400 で拒否します。大規模なダッシュボードでは増やし、メモリーを制限するには減らします。 | `50000`      | サーバー |
| `GPUSTACK_USAGE_EXPORT_MAX_ROWS` | 使用量エクスポートの 1 シートあたりの最大行数。シートごとに個別に数えます。超過するとエクスポートは拒否されますが、リクエストで `split: auto` を指定した場合は複数ファイルに分割して 1 つのアーカイブで返し、合計行数はこの値を超えることがあります。データベースは各結果全体を先に計算するため、引き上げる際は注意してください。 | `100000` | サーバー |
| `GPUSTACK_USAGE_EXPORT_SOFT_ROWS` | 最大シートの行数がこの値を超えると、UI は使用量エクスポートに時間がかかる可能性を警告します。エクスポート自体は実行されます。 | `10000` | サーバー |

!!! note "`GPUSTACK_TIMEZONE` の範囲と夏時間"

    この 1 つのタイムゾーンが、毎日の `model_usages` トークン集計、
    GPU・ストレージの時間バケット、表示する Last Active と
    リソースイベントの時刻など、すべての使用量ビューを制御します。**夏時間（DST）**を使う地域には、
    次の 2 つの影響があります。

    - DST の切り替え付近では、イベントの表示時刻が
      集計対象のバケットと異なる日になる場合があります。
    - DST 切り替え後に同じ過去のクエリーを再実行すると、
      古い行が 1 時間ずれたバケットに再分類され、結果が変化する場合があります。

    DST がない地域（UTC、`Asia/Shanghai` など）では正確で、影響を受けません。

### クラスター設定 { #cluster-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_DEFAULT_CLUSTER_KUBERNETES` | デフォルトクラスターを自動作成する場合、この変数が設定されていれば `Kubernetes` プロバイダーを使用します。 | `false` | サーバー |

### コンテンツソース設定 { #content-source-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_MODEL_CATALOG_SOURCE` | 同梱カタログと公式 OTA カタログのモデル取得元を指定します。`modelscope` または `huggingface` を指定すると接続確認を省略します。`auto` では、サーバーから ModelScope に接続でき、Hugging Face に接続できない場合のみ ModelScope を使用します。`--model-catalog-file` の指定は同梱カタログより優先されます。 | `auto` | サーバー |
| `GPUSTACK_BOOTSTRAP_WITH_EMBEDDED_SOURCES` | すべての種類のコンテンツ（モデルカタログ、コミュニティバックエンド、組み込みバックエンドバージョン、キャッシュプロバイダー）を、公開ドキュメントではなく組み込みコンテンツで開始し、OTA サーバーから取得しないようにします。開始時点だけを決める設定で、後から有効にしたソースは維持されます。OTA サーバーに接続できない場合や、インストールしたバージョンにコンテンツを固定する場合に便利です。 | `false`（開発ビルドは `true`。空の値は未設定として扱う） | サーバー |

### スケジューラー設定 { #scheduler-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
| --------------------------------------------------- | --------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_SCHEDULER_VALIDATION` | すべてのデプロイでエンジンの互換性チェックに `strict` または `warn` を適用します。モデルやロールの設定を使用する場合は未設定にします。 | （未設定） | サーバー |
| `GPUSTACK_SCHEDULER_SCALE_UP_PLACEMENT_MAX_SCORE`   | スケジューラーの配置スコアラーが使用する最大配置スコア。 | `100`   | サーバー |
| `GPUSTACK_SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE`    | モデルファイルが存在する場合、配置スコアに加える最大ローカリティスコア。 | `5`     | サーバー |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_STATUS_MAX_SCORE`    | スケールダウン時の状態スコアラーの最大寄与（正規化済み）。 | `100`   | サーバー |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_OFFLOAD_MAX_SCORE`   | スケールダウン時のオフロードスコアラーの最大寄与（正規化済み）。 | `10`    | サーバー |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_PLACEMENT_MAX_SCORE` | スケールダウン時の配置スコアラーの最大寄与（正規化済み）。 | `1`     | サーバー |
| `GPUSTACK_SCALING_SCHEDULER_INTERVAL`               | スケジュールされたスケーリングが各モデルのレプリカ数をウィンドウから再計算する間隔（秒）。調整はレベル駆動で、正確性ではなく、境界の検出までの遅延だけを制限します。最小 `1` 秒に制限されます。 | `30`    | サーバー |

#### エンジンの互換性チェック { #engine-compatibility-checks }

推論エンジンがサポートしている構成を試すには、モデルまたは `roles` の各エントリで `scheduler_validation` を `warn` に設定します。たとえば、ビジョンモデルのアテンションヘッド数をパディングできるエンジンなら、ヘッド数が 16 でも `--tensor-parallel-size=3` を受け付ける場合があります。GPUStack は指定された並列度を維持し、不一致を警告します。GPU 数を自動で決める場合は、引き続き互換性のある並列度を探します。

サーバーの `--scheduler-validation` オプションは、モデルとロールの両方の設定より優先されます。環境変数が空または空白のみの場合は YAML の値を使用します。YAML の値も空の場合、サーバーのポリシーは未設定になります。サーバーのポリシーが有効な間は、デプロイを更新しても既存の設定が保持され、新規デプロイには個別の設定が保存されません。サーバーのポリシーを解除すると、独自の設定がないロールはモデルの設定を継承します。設定を解除するには `null` を指定します。ロール間の互換性チェックでは、両方のロールで警告による続行が許可されている場合に限り、不一致があっても処理を続行します。

サーバー、モデル、ロールのいずれにも適用されるポリシーがない場合、GPUStack は既定の `strict` を使用し、後方互換性のために以下の動作を維持します。

- プレビューでアーキテクチャが不明または未対応と判定されても、スケジューラーはモデルをキューに追加できます。`strict` を明示すると、キューへの追加時に拒否されます。
- `GPUSTACK_SKIP_MODEL_EVALUATION=1` を設定すると、アーキテクチャのチェックと Prefill/Decode 間の互換性チェックを省略できます。ポリシーを明示した場合は、この変数を設定していてもポリシーに従ってチェックします。
- GPU を手動で選択する場合、`GPUSTACK_SKIP_GPU_COUNT_CHECK=1` または vLLM の `GPUSTACK_MANUAL_DP=1` により、テンソル並列数（TP）で割り切れるかどうかの最終チェックも省略できます。ポリシーを明示した場合も GPU 数のチェックは免除されますが、並列構成が判明している場合は TP で割り切れるかをチェックします。

`strict` モードでは、GPU を手動で選択すると、レプリカが 1 つの場合に推定容量を超える配置が許可されることがあります。`warn` モードでは、エンジンに関する警告がまだ出ていなくても、スケジューラーは容量を超える配置を拒否します。

評価結果の `results[].validation_warnings` に、警告として扱われたルールが表示されます。続行する前に `compatible` と `error` を確認してください。自動配置では引き続き GPU 容量をチェックします。どちらのモードでも、予約済みポート、ワーカーの適格性、権限、ランクの割り当て、必須の設定構造に関する制約が適用されます。エンジンは起動時やロール間で初めてデータを交換するときに引数を拒否する場合があります。配置時のモードと警告はインスタンスの `scheduler_validation_result` で、起動エラーはエンジンログで確認してください。

#### 複数ロールのグループスケジューリング { #multi-role-group-scheduling }

これらの重みと時間は、プリフィル・デコード分離グループやそのルーターのように、ロールを宣言するデプロイメントに適用します。通常の単一ロールのデプロイメントには影響しません。以下の各スコアはスコアチェーンへの最大寄与で、`0` にすると該当条件を完全に考慮しなくなります。

| 変数 | 説明 | デフォルト | 適用先 |
| ---------------------------------------------------- | --------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_SCHEDULER_TOPOLOGY_PROXIMITY_MAX_SCORE`    | ロールのスケールアウトやルーター配置で、候補ワーカーが配置済みメンバーと共有するトポロジー階層あたりの最大スコア。配置スコアラーの 100 点の幅より大きくし、余剰容量だけで宣言されたトポロジーの 1 階層全体を覆さないようにします。`0` はリソース適合性だけで後続メンバーを配置します。 | `150`   | サーバー |
| `GPUSTACK_SCHEDULER_PAIRING_AFFINITY_MAX_SCORE`      | 分離グループの片方のロールをスケールアウトする際、候補ワーカー上の反対ロールのメンバーあたりの最大スコア。KV 転送を同一ホスト内に保つための値です。実際の重みではなく**下限**で、スケジューラーはこの値と「チェーン内のほかのスコアラーの合計上限 +1」の大きい方を使います。どのスコアラーが有効でも「反対ロールのメンバー数が多い方を優先し、同数なら容量で判定」を保証します。`0` は無効指定で、下限へ引き上げません。 | `200`   | サーバー |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_PAIRING_MAX_SCORE`    | グループの片方のロールをスケールインする際、同じワーカーにいる反対ロールのメンバーが保持スコアに与える最大寄与。余剰メンバーがすべて正常で状態・オフロードスコアが同じ場合、削除対象を決めます。**50 未満**にしてください。状態スコアラーの「starting」と「running」の差が 50 のため、それ以上では仲間の多い起動中メンバーが単独の正常メンバーを上回り、異常メンバーを先に削除できなくなります。`0` は状態と配置だけで削除対象を決めます。 | `20`    | サーバー |
| `GPUSTACK_SCHEDULER_DRAIN_WINDOW_SECONDS`            | 縮小対象のグループメンバーがルーターの登録から外れた後も実行を続ける時間。プロセスの終了猶予ではなく、そのメンバーから KV キャッシュを取得中のデコードが完了するための時間で、エンジン自身では待機できません。`0` は即時削除し、ロールのないデプロイメントでは設定によらず即時削除です。 | `60`    | サーバー |
| `GPUSTACK_PD_ROUTER_START_TIMEOUT_SECONDS`           | 静的 PD ルーターの後継が起動するまで待つ時間。過ぎると中止し、後で再試行します（最小 `30`）。オートスケーリングによるルーターの置き換えを許可したデプロイメントに適用されます。それまでは元のルーターがサービスを続け、離脱する Prefill や Decode のメンバーも後継を待ちます。デフォルト値は初回のイメージ取得を見込んでいます。ほかのデプロイメントのために予約された GPU は数分間しか保持されないため、ルーターのイメージがないノードでは予約が先に失効することがあり、その場合メンバーはサービスを続けます。 | `600`   | サーバー       |
| `GPUSTACK_SCHEDULER_GATHER_BLOCKED_DWELL_SECONDS`    | `MustGather` グループのメンバーが未配置のまま待機し、デプロイメントが `gather_blocked_scale_out` を報告するまでの時間。時間が過ぎても何も失効しません。「スケジューラー未実行」と「実行したが gather ドメイン内に配置場所がない」を区別するだけです。すべてのスケールアップは最初の状態を通るため、待機なしではすべてにマーカーが付きます。`0` は未配置メンバーがあると直ちに拒否を報告します。 | `120`   | サーバー |

### GPU インスタンス設定 { #gpu-instance-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_GPU_INSTANCE_TRANSITIONING_REQUEUE_INTERVAL`      | まだ状態遷移中（未確定）の GPU インスタンスを、コントローラーがメモリー内の再キューで再確認する間隔（秒）。PV / PVT の終了コントローラーも、終了処理中のインスタンスの再確認に使用します。Ready 行のずれは下流の watch が検出します。最小 `1` 秒に制限されます。 | `15`    | サーバー |
| `GPUSTACK_GPU_INSTANCE_READY_SWEEP_INTERVAL`                | 確定済みの Ready GPU インスタンスを再確認する、任意の低頻度スイープの間隔（秒）。再接続の空白期間に下流 watch が見逃すワーカー側のずれへの補完です。デフォルトの `0` は無効です。そのような検出漏れが観測された場合のみ低頻度で設定します。 | `0`     | サーバー |
| `GPUSTACK_GPU_INSTANCE_PV_FINALIZING_UNREACHABLE_TOLERANCE` | 永続ボリューム (PV / PVT) のファイナライザーが、すべての Worker が停止している Kubernetes クラスタを待機する秒数です。この期間を超えると、そのクラスタを諦めて該当の行を解放します。Worker がまったくないクラスタは直ちにスキップされます（そのボリュームを保持したことはありません）。到達できないままのクラスタは待機された後解放され、そのボリュームはクラスタ内に残る場合があります。`0` は直ちに諦めることを意味します。`GPUSTACK_GPU_INSTANCE_UNREADABLE_CR_TOLERANCE` の `0` とは逆の意味（上限なし）です。 | `1800` | サーバー |
| `GPUSTACK_GPU_INSTANCE_FINALIZING_UNREACHABLE_TOLERANCE` | GPU インスタンスの削除が、到達できないクラスタ（すべての Worker が停止している、ネットワークが切断されている、またはクラスタが削除済み）を捨てる前に待機する秒数です。待機中はクラスタ名を含むメッセージが記録され、その後で行は解放されます。インスタンスのカスタムリソースがそのクラスタに残る可能性があります。`0` は直ちに諦めることを意味します（`GPUSTACK_GPU_INSTANCE_PV_FINALIZING_UNREACHABLE_TOLERANCE` と同じ意味。`GPUSTACK_GPU_INSTANCE_UNREADABLE_CR_TOLERANCE` の `0` とは逆の意味（上限なし）です）。 | `1800` | サーバー |

### ワーカーとモデルの設定 { #worker-and-model-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
|------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|---------|----------------|
| `GPUSTACK_WORKER_HEARTBEAT_INTERVAL`                             | ワーカーのハートビート間隔（秒）。 | `30`    | ワーカー |
| `GPUSTACK_WORKER_STATUS_SYNC_INTERVAL`                           | ワーカーの状態同期間隔（秒）。 | `30`    | ワーカー |
| `GPUSTACK_KV_TRANSFER_IFNAME`                                    | ワーカーの起動時に読み込まれ、組み込みの vLLM NIXL と SGLang NIXL のデプロイで KV 転送に使用するインターフェースを指定します。設定例には、Linux インターフェース `ens5f0`、RDMA HCA ポート `mlx5_2:1`、カンマ区切りのデバイス一覧 `ens5f0,ens6f0` があります。[KV 転送のインターフェース](user-guide/pd-disaggregation.md#the-kv-transfer-interface)を参照してください。 | （空）     | ワーカー |
| `GPUSTACK_WORKER_UNREACHABLE_CHECK_MODE`                         | ワーカー到達不能チェックのモード。選択肢：`auto`、`enabled`、`disabled`。`auto` はワーカー数が 50 を超えるとチェックを停止しますが、到達不能と判定済みのワーカーは復旧できるよう引き続きチェックします。 | `auto`  | サーバー |
| `GPUSTACK_WORKER_HEARTBEAT_GRACE_PERIOD`                         | ワーカーハートビートの猶予時間（秒）。 | `150`   | サーバー |
| `GPUSTACK_MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD`                | モデルインスタンスの再スケジュールの猶予時間（秒）。 | `300`   | サーバー |
| `GPUSTACK_SLEEP_HOLD_DELAY_SECONDS`                              | リソースプールでスリープに入るエンジンが、切り離された後もリクエストに応答し続ける時間（秒）。ゲートウェイは約 1 秒以内に切り離しを反映し、それまではエンジンにリクエストを送ります。モデルの切り替えはその分長くなります。`0` にすると待機しません。切り替えは速くなりますが、リクエストが HTTP 503 を受け取ることがあります。秒単位で保存する MySQL と OceanBase では、待機が最大 1 秒長くなることがあります。 | `1.5`   | サーバー         |
| `GPUSTACK_MODEL_EVALUATION_CACHE_MAX_SIZE`                       | モデル評価キャッシュの最大サイズ。 | `1000`  | サーバー |
| `GPUSTACK_MODEL_EVALUATION_CACHE_TTL`                            | モデル評価キャッシュの TTL（秒）。 | `3600`  | サーバー |
| `GPUSTACK_WORKER_ORPHAN_WORKLOAD_CLEANUP_GRACE_PERIOD`           | ワーカーの孤立ワークロードを削除するまでの猶予時間（秒）。 | `300`   | ワーカー |
| `GPUSTACK_WORKER_ORPHAN_BENCHMARK_WORKLOAD_CLEANUP_GRACE_PERIOD` | ワーカーの孤立ベンチマークワークロードを削除するまでの猶予時間（秒）。 | `300`   | ワーカー |
| `GPUSTACK_WORKER_STATUS_COLLECTION_LOG_SLOW_SECONDS`             | ワーカーの状態収集がこの秒数を超えた場合、遅い処理としてデバッグログを追加します。 | `180`   | ワーカー |
| `GPUSTACK_MODEL_INSTANCE_HEALTH_CHECK_INTERVAL`                  | モデルインスタンスのヘルスチェック間隔（秒）。 | `3`     | ワーカー |
| `GPUSTACK_DISABLE_OS_FILELOCK`                                   | OS のファイルロックを無効化。 | `false` | ワーカー |
| `GPUSTACK_ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY`               | CUDA のマイナーバージョンが低いデバイスで、より高いマイナーバージョンのイメージを実行できるようにします。ワーカー全体またはモデルごとに設定でき、モデル側が優先されます。 | `false` | ワーカーとモデル |
| `GPUSTACK_HOST_IPC` | 推論コンテナがホストの IPC 名前空間に参加するかどうか。未設定の場合、[キャッシュサービス](user-guide/cache-service-management.md)に接続されたデプロイのみが host IPC を使用します（CUDA-IPC ゼロコピー転送に必要）。ワーカー全体またはモデル単位で `true`/`false` を設定して上書きできます（モデル単位が優先）。例：PodSecurity ポリシーで `hostIPC` Pod が拒否される Kubernetes クラスターでは `false` に設定し、キャッシュはホストコピーにフォールバックします。host IPC 下では Docker は `shm_size` を無視します。キャッシュサービスの env を通じてキャッシュサービスコンテナにも適用できます。 | （空） | ワーカーとモデル |
| `GPUSTACK_RESTART_IN_FLIGHT_LAPSE_SECONDS`                       | 最初の再起動が再構築中に、`POST /models/{id}/restart` が 2 回目の要求を HTTP 409 で拒否する期間。この保護がないと、2 回目の解体処理が最初に作った置換リソースを削除します。`running` に到達しないデプロイメントも再起動できるよう、自動失効します。イメージ取得とディスクからの重み読込を伴うコールドスタートより長く設定します。 | `900`   | サーバー |
| `GPUSTACK_SERVE_LOG_MAX_BYTES`                                   | 1 つのサービングログの 1 回の再起動あたりのバイト上限。超過後は先頭を保持し、末尾をローテーションし、間にマーカーを表示します。`0` は上限なし。 | `67108864` | ワーカー |
| `GPUSTACK_SERVE_LOG_HEAD_BYTES`                                  | 一度だけ書き込み、その後は書き換えず保持する先頭部分の容量。全体上限の半分以下に制限され、`0` は最初の 1 行だけ保持します。 | `8388608` | ワーカー |

### ベンチマーク設定 { #benchmark-configuration }

| 変数 | 説明 | デフォルト | 適用先 |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- | ---------- |
| `GPUSTACK_BENCHMARK_DATASET_SHAREGPT_PATH` | `dataset_name` が `ShareGPT` の場合、ベンチマークコンテナーが使用する ShareGPT データセットのパス。デフォルトのイメージに同梱されています。 | `/workspace/benchmark-runner/sharegpt_data/ShareGPT_V3_unfiltered_cleaned_split.json` | ワーカー |
| `GPUSTACK_BENCHMARK_REQUEST_TIMEOUT`       | 各ベンチマークリクエストのタイムアウト（秒）。 | `3600`                                                                                | ワーカー |

### モデルデプロイ設定 { #model-deployment-configuration }

!!! note

    これらの環境変数は GPUStack の起動時には**設定しません**。モデルのデプロイ時に **Advanced Options > Environment Variables** で設定し、モデルの提供動作をカスタマイズします。

| <div style="width:180px">変数</div>                   | 説明 | デフォルト | 適用先 |
|-----------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------|----------------|
| `GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED`          | サービングコマンドスクリプトの自動実行を無効化。`1` または `true` にすると、パッケージのインストールなどの準備を行うスクリプトを実行しません。 | `0`     | モデル |
| `PYPI_PACKAGES_INSTALL`                                   | モデル提供環境またはベンチマークコンテナーの起動前に追加でインストールする PyPI パッケージ。複数は空白区切りで指定します。利用可能なら `uv pip install`、なければ `pip install` を使用します。ベンチマークで使用する場合は、ベンチマークの `env` フィールドで設定します（例：`transformers` のアップグレードやトークナイザー依存パッケージのインストール）。 | （空） | モデル & ベンチマーク |
| `GPUSTACK_NON_MODEL_WORKLOAD`                           | モデルの重みをロードしない独立サービスに対して、アクセラレーターを割り当てないスケジューリングを有効にします（`true`、`1`、`yes`、`on`、大文字・小文字を区別しない）。[モデルをロードしないワークロード](#non-model-workloads)を参照してください。 | `false` | モデル |
| `GPUSTACK_MODEL_CPU_CLAIM`                              | モデルをロードしないワークロードの任意の CPU コア数。有限の正数である必要があります。コンテナのリソースに使用し、GPUStack のスケジューリング容量には使用しません。 | （空） | モデル |
| `GPUSTACK_MODEL_RAM_CLAIM`                              | スケジューラーの容量計画に使用する、ユーザーが申告した RAM 要件（バイト）。`GPUSTACK_NON_MODEL_WORKLOAD=true` の場合、既定の 2 GiB の予約量とコンテナのメモリ上限を上書きします。64 MiB（67108864 バイト）以上の整数である必要があります。 | （空） | モデル |
| `GPUSTACK_MODEL_VRAM_CLAIM`                               | ユーザーが申告するモデルの VRAM 要件（バイト）。スケジューラーの容量計画に使用します。 | （空） | モデル |
| `GPUSTACK_SKIP_MODEL_EVALUATION`                          | デプロイのトップレベルの `env` に `1` などの空でない値を設定すると、モデルのメタデータ評価でエラーが発生してもプレビューを続行します。カタログのモデル仕様でこの値を既定値として指定できます。プレビューでは引き続き入力を検証し、可能な場合はリソースを見積もります。PD ではアクセラレータ種別の事前確認を省略し、検証ポリシーが未設定の場合に限り P/D ペアのチェックも省略します。実際のスケジューリングと起動時のチェックは引き続き行います。 | （空） | モデル |
| `GPUSTACK_MANUAL_DP` | GPUStack 2.3.1 より後に追加。`1` に設定すると、新しい vLLM MP バージョンでも複数の独立したデプロイメントで DP を手動構成できます。 | `0` | モデル |
| `GPUSTACK_SKIP_GPU_COUNT_CHECK`                           | 手動選択した GPU 数と並列処理の world size（tp×pp×dp）の一致チェックを省略します。GPU を手動選択した場合のみ有効で、自動スケジューリングには影響しません。並列パラメーターと選択 GPU 数を意図的に変える単一ノードの手動デプロイに使用します。 | （空） | モデル |
| `GPUSTACK_DISABLE_METRICS`                                | モデルのメトリクス公開と収集を無効化。 | （空） | モデル |
| `GPUSTACK_MODEL_HEALTH_CHECK_PATH`                        | モデルが公開する HTTP ヘルスチェックパスを指定。 | （空） | モデル |
| `GPUSTACK_MODEL_RUNTIME_UID`                              | コンテナー内で動くプロセスのユーザー権限を制御。 | （空） | モデル |
| `GPUSTACK_MODEL_RUNTIME_GID`                              | コンテナー内で動くプロセスのグループ権限を制御。 | （空） | モデル |
| `GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB`                     | コンテナーの共有メモリー（`/dev/shm`）サイズ（GiB）。デフォルトはワーカーの割り当て可能 RAM の 50% です（コンテナーにメモリー制限がある場合はその 50% を上限とし、ワーカーのメモリー情報を取得できない場合は `10.0` GiB にフォールバックします）。host IPC が有効な場合（`GPUSTACK_HOST_IPC=true` またはキャッシュサービスに接続されている場合）は無視されます。 | `50% RAM` | モデル |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED`           | このモデルの推論ヘルスチェックを有効化。有効時は、GPUStack が最小限の推論要求を定期的に送り、正常な応答を確認します。 | `false` | モデル |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_INTERVAL`          | 推論ヘルスチェック間隔（秒、最小 `60`）。この期間内に成功した推論トラフィックがあれば、能動的なチェックを省略します。 | `300`   | モデル |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_TIMEOUT`           | 各定期推論ヘルスチェック要求のタイムアウト（秒）。デフォルトは SGLang PD エンジンロールで 25、それ以外で 15 です。明示した値を優先します。 | `15/25` | モデル |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD` | インスタンスを異常と判定するまでの推論ヘルスチェックの連続失敗回数。 | `3`     | モデル |
| `GPUSTACK_ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY`        | CUDA のマイナーバージョンが低いデバイスで、より高いマイナーバージョンのイメージを実行できるようにします。ワーカー全体またはモデルごとに設定でき、モデル側が優先されます。 | `false` | ワーカーとモデル |

#### 使用例 { #usage-example }

モデルのデプロイ時に **Advanced Options > Environment Variables** に移動し、次を追加します。

```bash
# Install additional packages before model serving starts
PYPI_PACKAGES_INSTALL=torch-audio==2.0.0 transformers==4.30.0

# Disable the serving command script entirely
GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED=1
```

サービングコマンドスクリプトは、次を自動処理します。

- `PYPI_PACKAGES_INSTALL` に指定した追加の PyPI パッケージのインストール。
- パッケージインストールでの `uv pip` と `pip` の両方のサポート。
- `PIP_INDEX_URL` と `PIP_EXTRA_INDEX_URL` によるカスタム PyPI インデックスの処理。

#### モデルをロードしないワークロード { #non-model-workloads }

Dynamo frontend など、モデルの重みをロードしない独立サービスでは、デプロイの
環境変数に `GPUSTACK_NON_MODEL_WORKLOAD=true` を設定します。

```yaml
env:
  GPUSTACK_NON_MODEL_WORKLOAD: "true"
  GPUSTACK_MODEL_RAM_CLAIM: "4294967296"  # Optional: 4 GiB
  GPUSTACK_MODEL_CPU_CLAIM: "1.5"  # Optional: 1.5 CPU cores
```

このモードでは、モデルアーキテクチャと重みに基づくリソース評価をスキップします。
GPUStack は GPU を割り当てず、VRAM を予約しません。ソースファイルの確認、
ダウンロード、マウントは引き続き行われるため、tokenizer ファイルを利用できます。
このフラグはバックエンドバージョンのフレームワークとは独立しており、
通常の CPU モデル推論の動作は変わりません。

ローリングアップグレード中、スケジューラーは非モデルワークロードの CPU とメモリの設定に対応していると報告したワーカーにのみ、そのワークロードを割り当てます。
該当するワーカーがない場合、対応するワーカーが利用可能になるまでインスタンスは保留状態になります。

スケジューラーは、Custom 以外のバックエンドも含むすべての独立したデプロイについて、GPU タイプの選択を含むリソース要件を記録します。
各インスタンスは以後の起動で、記録された割り当てを使用します。
このフラグ、CPU/RAM の宣言、GPU タイプの選択を変更しても、既存の割り当ては変わりません。
Custom 以外のバックエンドを Custom に変更し、同じインスタンスをその場で再起動した場合も同様です。
新しいリソース設定は、インスタンスの再スケジューリング時または新規作成時に適用されます。
非モデルワークロードのコンテナのメモリ上限には、記録された RAM 割り当てを使用します。
これはリソース設定の整合性のみを保証し、イメージ、コマンド、その他のバックエンド設定を固定するものではありません。
記録のない既存インスタンスは互換動作を維持します。GPUStack は現在のデプロイ設定から記録を補完しません。
同じリソース保証を得るには再スケジューリングが必要です。

非モデルワークロードでは、スケジューラーは既定で 2 GiB の RAM を予約し、コンテナのメモリ上限も 2 GiB です。
`GPUSTACK_MODEL_RAM_CLAIM` を明示すると、この両方の値が上書きされます。
CPU リソースは `GPUSTACK_MODEL_CPU_CLAIM` を設定した場合にのみ宣言されます。不正なリソース宣言は
デプロイの作成時または更新時に拒否されます。

CPU が明示された場合、Docker は CPU shares（相対的な重み）を使用し、Kubernetes は CPU の
requests と limits を同じ値に設定して上限を適用します。どちらのランタイムもメモリ上限を
適用します。Docker はさらにメモリ上限とメモリ＋swap 上限を同じ値に設定し、追加の swap 使用を
無効にします。Kubernetes のメモリ requests と limits は同じ値で、既定では 2 GiB です。
CPU を宣言しない場合、Pod の QoS クラスは Burstable です。CPU を宣言した場合、Pod の
QoS クラスは他のコンテナのリソース設定にも依存します。
[Kubernetes Pod QoS](https://kubernetes.io/docs/concepts/workloads/pods/pod-qos/) を参照してください。

非モデルモードは、カスタムバックエンドバージョン、またはイメージとコマンドを明示した **Custom**
バックエンドを使用する独立したデプロイのみが対象です。手動の `gpu_selector.gpu_ids`、
明示的な `gpu_selector.gpus_per_replica`、`gpu_type_selector`、
`GPUSTACK_MODEL_VRAM_CLAIM`、`distributed_inference_across_workers=true`、
ネイティブのマルチロール/PD デプロイは拒否されます。これらを
使用する場合はフラグを無効にしてください。コンテナの権限と環境変数は Custom
バックエンドの通常の動作に従います。イメージとアプリケーションを CPU 実行用に
設定してください。コンテナは引き続き GPU デバイスにアクセスできる場合があり、
Docker のミラーデプロイでは worker のデバイス要求を継承する場合もあります。

## GPUStack Runtime の環境変数 { #gpustack-runtime-environment-variables }

これらの環境変数は GPUStack Runtime が使用し、主に Docker/Kubernetes 内の推論バックエンドの動作を調整します。

ワーカー内でのみ利用できます。適切に反映されるよう、ワーカーのコンテナーに環境変数を設定してください。

### グローバル変数 { #global-variables }

| 変数 | 説明 | デフォルト |
| -------------------------------- | -------------------------- | ------- |
| `GPUSTACK_RUNTIME_LOG_LEVEL`     | ログレベル。 | `INFO`  |
| `GPUSTACK_RUNTIME_LOG_WARNING`   | 警告のログ記録を有効化。 | `0`     |
| `GPUSTACK_RUNTIME_LOG_EXCEPTION` | 例外のログ記録を有効化。 | `0`     |

### 検出器の変数 { #detector-variables }

| 変数 | 説明 | デフォルト |
| -------------------------------------------------- |--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------| --------------------------------------- |
| `GPUSTACK_RUNTIME_DETECT`                          | 使用する検出器。選択肢：Auto、AMD、ASCEND、CAMBRICON、DENGLIN、HYGON、ILUVATAR、INTEL、METAX、MTHREADS、NVIDIA。 | `Auto`                                  |
| `GPUSTACK_RUNTIME_DETECT_NO_PCI_CHECK`             | 検出時の PCI チェックを省略します。WSL 環境で便利です。 | （空） |
| `GPUSTACK_RUNTIME_DETECT_PCI_CLASS_PREFIXES`       | 検出時にチェックする PCI クラスの接頭辞。`GPUSTACK_RUNTIME_DETECT_NO_PCI_CHECK` が false の場合、デバイスの PCI クラスが指定したいずれかの接頭辞で始まるかを確認します。 | 02,03,0b,12                             |
| `GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY` | 検出バックエンドからリソースキーへのマッピング。例：`{"cuda": "nvidia.com/devices", "rocm": "amd.com/devices"}`。gpustack-runner のバックエンド名を対応リソースキーに対応付けます。 | 各ベンダーが定義するデフォルト値 |
| `GPUSTACK_RUNTIME_DETECT_DENGLIN_METRICS`          | DLML を通じて Denglin GPU のオプションの温度および消費電力指標を照会します。 | `0`                                     |
| `GPUSTACK_RUNTIME_DETECT_PHYSICAL_INDEX_PRIORITY`  | デバイス検出時に物理インデックスを優先。 | `1`                                     |

#### ROCm 検出器固有の変数 { #rocm-detector-specific-variables }

!!! note

    Hygon など ROCm ベースのバックエンドにも適用します。

| 変数 | 説明 | デフォルト |
| -------------------- | ----------------------- | ----------- |
| `ROCM_SMI_LIB_PATH`  | ROCm SMI ライブラリのパス。 | （空） |
| `ROCM_HOME`          | ROCm のホームディレクトリ。 | （空） |
| `ROCM_PATH`          | ROCm のパス。 | `/opt/rocm` |
| `ROCM_CORE_LIB_PATH` | ROCm コアライブラリのパス。 | （空） |

### デプロイヤーの変数 { #deployer-variables }

| 変数 | 説明 | デフォルト |
| ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `GPUSTACK_RUNTIME_DEPLOY`                                          | 使用するデプロイヤー。選択肢：Auto、Docker、Kubernetes、Podman（実験的）。 | `Auto`                                          |
| `GPUSTACK_RUNTIME_DEPLOY_API_CALL_ERROR_DETAIL`                    | デプロイ時の API 呼び出しエラーの詳細表示を有効化。 | `1`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_PRINT_CONVERSION`                         | デプロイ時の変換結果の出力を有効化。GPUStack Runtime の統一 Workload 定義 API は、個別のコンテナーランタイム API 呼び出し（Docker SDK、Kubernetes API、Podman SDK など）へ変換されます。有効にすると最終的な呼び出しを INFO ログに出力し、デバッグに使用できます。 | `0`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_ASYNC`                                    | 非同期デプロイを有効化。 | `1`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_ASYNC_THREADS`                            | スレッドプールのスレッド数。 | （空） |
| `GPUSTACK_RUNTIME_DEPLOY_MIRRORED_NAME`                            | デプロイヤーの名前。 | （空） |
| `GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT_IGNORE_ENVIRONMENTS`  | ミラーデプロイ時に無視する環境変数名。 | （空） |
| `GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT_IGNORE_VOLUMES`       | ミラーデプロイ時に無視するボリュームマウント先。 | （空） |
| `GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_REGISTRY_USERNAME`      | デフォルトのコンテナーレジストリのユーザー名。GPUStack ランナーイメージが認証の必要なレジストリにある場合、すべての GPUStack ワーカー（またはオールインワンの GPUStack サーバー）の起動時に設定します。実際には、コンテナーランタイム自体に認証ユーザー名を設定することを推奨します。 | （空） |
| `GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_REGISTRY_PASSWORD`      | デフォルトのコンテナーレジストリのパスワード。GPUStack ランナーイメージが認証の必要なレジストリにある場合、すべての GPUStack ワーカー（またはオールインワンの GPUStack サーバー）の起動時に設定します。実際には、コンテナーランタイム自体に認証パスワードを設定することを推奨します。 | （空） |
| `GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_NAMESPACE`              | デフォルトのランナーイメージの名前空間。`gpustack` 以外（例：`gpustack-ai`）にイメージがある場合、この変数を `gpustack-ai` に設定します。`awesome.com/amazing-group/amazing-subgroup/gpustack-ai` のような多階層の場合は、`--system-default-container-registry`（ワーカー設定の `system_default_container_registry` キー、または `GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY` 環境変数でも可）に親名前空間を含めて指定します。例：`--system-default-container-registry=awesome.com/amazing-group/amazing-subgroup`。 | `gpustack` |
| `GPUSTACK_RUNTIME_DEPLOY_IMAGE_PULL_POLICY`                        | デプロイヤーのイメージ取得ポリシー（Always、IfNotPresent、Never など）。 | `IfNotPresent`                                  |
| `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY`                      | デプロイ時に Container Device Interface（CDI）仕様を読み込むディレクトリ、または CDI 仕様を生成する先のディレクトリのパス。 | `/var/run/cdi`                                  |
| `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_CDI`                     | コンテナーランタイムに注入するデバイスを伝える、CDI の手動マッピング。例：`nvidia.com/devices=nvidia.com/gpu;amd.com/devices=amd.com/gpu`。キーはリソースキー、値は CDI キーです。 | 各ベンダーが定義するデフォルト値 |
| `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES` | コンテナーランタイムに注入するデバイスを伝える、ランタイム可視デバイス環境変数の手動マッピング。例：`nvidia.com/devices=NVIDIA_VISIBLE_DEVICES;amd.com/devices=AMD_VISIBLE_DEVICES`。キーはリソースキー、値は環境変数名です。 | 各ベンダーが定義するデフォルト値 |
| `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_BACKEND_VISIBLE_DEVICES` | コンテナー内で使うデバイスをデバイスランタイム（ROCm、CUDA、OneAPI など）に伝える、バックエンド可視デバイス環境変数の手動マッピング。例：`nvidia.com/devices=CUDA_VISIBLE_DEVICES;amd.com/devices=ROCR_VISIBLE_DEVICES`。キーはリソースキー、値は環境変数名の一覧です。 | 各ベンダーが定義するデフォルト値 |
| `GPUSTACK_RUNTIME_DEPLOY_RUNTIME_VISIBLE_DEVICES_VALUE_UUID`       | 指定したランタイム可視デバイス環境変数に UUID を使用。 | （空） |
| `GPUSTACK_RUNTIME_DEPLOY_BACKEND_VISIBLE_DEVICES_VALUE_ALIGNMENT`  | 指定したバックエンド可視デバイス環境変数の値の整列を有効化。 | `ASCEND_RT_VISIBLE_DEVICES,NPU_VISIBLE_DEVICES` |
| `GPUSTACK_RUNTIME_DEPLOY_CPU_AFFINITY`                             | デプロイしたワークロードの CPU アフィニティを有効化。 | `0`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_NUMA_AFFINITY`                            | デプロイしたワークロードの NUMA アフィニティを有効化。`GPUSTACK_RUNTIME_DEPLOY_CPU_AFFINITY` も暗黙に有効になります。 | `0`                                             |

#### Docker デプロイヤー固有の変数 { #docker-deployer-specific-variables }

| 変数 | 説明 | デフォルト |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| `GPUSTACK_RUNTIME_DOCKER_HOST`                      | Docker 接続先ホスト。デフォルトの Docker ホストを上書きします。 | `http+unix:///var/run/docker.sock` |
| `GPUSTACK_RUNTIME_DOCKER_PAUSE_IMAGE`               | Docker の pause コンテナーに使用するイメージ。 | `gpustack/runtime:pause`           |
| `GPUSTACK_RUNTIME_DOCKER_UNHEALTHY_RESTART_IMAGE`   | Docker の異常時再起動コンテナーに使用するイメージ。 | `gpustack/runtime:health`          |
| `GPUSTACK_RUNTIME_DOCKER_RESOURCE_INJECTION_POLICY` | Docker デプロイヤーのリソース注入ポリシー（Env、CDI など）。<br/>`Env`：`GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES` に基づき、標準の環境変数で注入します。<br/>`CDI`：`GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_CDI` に基づき、CDI で注入します。 | `Env`                              |
| `GPUSTACK_RUNTIME_DOCKER_CDI_SPECS_GENERATE`        | CDI リソース注入ポリシーでデプロイする際、CDI 仕様を生成します。`GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY` が存在する必要があります。`GPUSTACK_RUNTIME_DOCKER_RESOURCE_INJECTION_POLICY` が `CDI` の場合のみ有効です。内部知識に基づいてデプロイヤー用の仕様を生成するため、NVIDIA Container Toolkit などほかのツールの生成ファイルと競合する場合は、無効にして出力ファイルを手動削除してください。 | `1`                                |

#### Kubernetes デプロイヤー固有の変数 { #kubernetes-deployer-specific-variables }

| 変数 | 説明 | デフォルト |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| `GPUSTACK_RUNTIME_KUBERNETES_NODE_NAME`                      | ワークロードを配置する Kubernetes ノード名。 | （空） |
| `GPUSTACK_RUNTIME_KUBERNETES_NAMESPACE`                      | ワークロードを配置する Kubernetes 名前空間。 | `default`       |
| `GPUSTACK_RUNTIME_KUBERNETES_DOMAIN_SUFFIX`                  | Kubernetes サービスのドメイン接尾辞。 | `cluster.local` |
| `GPUSTACK_RUNTIME_KUBERNETES_SERVICE_TYPE`                   | Kubernetes サービスの種類。選択肢：ClusterIP、NodePort、LoadBalancer。 | `ClusterIP`     |
| `GPUSTACK_RUNTIME_KUBERNETES_QUORUM_READ`                    | Kubernetes サービスに quorum read を使用するか。 | `0`             |
| `GPUSTACK_RUNTIME_KUBERNETES_DELETE_PROPAGATION_POLICY`      | Kubernetes リソースの削除伝播ポリシー。選択肢：Foreground、Background、Orphan。 | `Foreground`    |
| `GPUSTACK_RUNTIME_KUBERNETES_RESOURCE_INJECTION_POLICY`      | Kubernetes デプロイヤーのリソース注入ポリシー。選択肢：Auto、Env、KDP。<br/>`Auto`：環境に応じて自動選択。<br/>`Env`：`GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES` に基づき標準の環境変数で注入。基盤の Container Toolkit に依存します。<br/>`KDP`：Kubernetes Device Plugin で注入。 | `Auto`          |
| `GPUSTACK_RUNTIME_KUBERNETES_KDP_PER_DEVICE_MAX_ALLOCATIONS` | Kubernetes Device Plugin の 1 デバイスあたりの最大割り当て数。 | `10`            |
| `GPUSTACK_RUNTIME_KUBERNETES_KDP_DEVICE_ALLOCATION_POLICY`   | Kubernetes Device Plugin のデバイス割り当てポリシー。選択肢：Auto、CDI、Env、Opaque。<br/>`Auto`：環境に応じて自動選択。<br/>`Env`：`GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES` に基づきランタイム可視環境変数で割り当て。Container Toolkit の対応が必要です。<br/>`CDI`：`GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_CDI` に基づいて生成した CDI 仕様で割り当て。デバッグや診断が容易ですが、`GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY` が必要です。<br/>`Opaque`：内部ロジックで割り当て。デプロイは容易ですが、診断は難しくなります。 | `Auto`          |
| `GPUSTACK_RUNTIME_KUBERNETES_KDP_CDI_SPECS_GENERATE`         | デプロイ時に CDI 仕様を生成。`GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY` が必要です。`GPUSTACK_RUNTIME_KUBERNETES_KDP_DEVICE_ALLOCATION_POLICY` が `CDI` の場合のみ有効です。内部知識に基づいて生成するため、NVIDIA Container Toolkit などほかのツールの生成ファイルと競合する場合は、無効にして出力ファイルを手動削除してください。 | `1`             |

#### Podman デプロイヤー固有の変数 { #podman-deployer-specific-variables }

!!! note

    Podman デプロイヤーは実験的機能で、バージョン 4.9 以降が必要です。

| 変数 | 説明 | デフォルト |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| `GPUSTACK_RUNTIME_PODMAN_HOST`                    | Podman 接続先ホスト。デフォルトの Podman ホストを上書きします。 | `http+unix:///run/podman/podman.sock` |
| `GPUSTACK_RUNTIME_PODMAN_PAUSE_IMAGE`             | Podman の pause コンテナーに使用するイメージ。デフォルトは `GPUSTACK_RUNTIME_DOCKER_PAUSE_IMAGE` と同じです。 | `gpustack/runtime:pause`              |
| `GPUSTACK_RUNTIME_PODMAN_UNHEALTHY_RESTART_IMAGE` | Podman の異常時再起動コンテナーに使用するイメージ。デフォルトは `GPUSTACK_RUNTIME_DOCKER_UNHEALTHY_RESTART_IMAGE` と同じです。 | `gpustack/runtime:health`             |
| `GPUSTACK_RUNTIME_PODMAN_CDI_SPECS_GENERATE`      | デプロイ時に CDI 仕様を生成。`GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY` が必要です。内部知識に基づいて生成するため、NVIDIA Container Toolkit などほかのツールの生成ファイルと競合する場合は、無効にして出力ファイルを手動削除してください。デフォルトは `GPUSTACK_RUNTIME_DOCKER_CDI_SPECS_GENERATE` と同じです。 | `1`                                   |
