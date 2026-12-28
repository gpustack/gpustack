---
translation_status: translated
---

# トラブルシューティング { #troubleshooting }

## GPUStack ログの表示 { #view-gpustack-logs }

デフォルトの構成では、次のコマンドで GPUStack のログを確認できます。

```bash
docker logs -f gpustack
```

## デバッグモードの有効化 { #enable-debug-mode }

GPUStack の実行時に `--debug` フラグを指定すると、`DEBUG` モードを有効にできます。

```diff
sudo docker run -d --name gpustack \
    ...
    gpustack/gpustack \
+    --debug
    ...
```

**サーバーコンテナー**内で次のコマンドを実行すると、実行中の GPUStack でもデバッグモードを有効にできます。

```bash
gpustack reload-config --set debug=true
```

`--debug` は詳細ログを有効にしますが、Python のメモリ割り当て追跡は開始しません。メモリプロファイリングを有効にするには、GPUStack の起動前に `GPUSTACK_DEBUG_ENABLE_TRACEMALLOC=true` を設定してください。既定値は `false` で、`--debug` とは独立しており、変更後は再起動が必要です。追跡には CPU とメモリの追加負荷がかかるため、メモリ使用量を調査するときに有効にしてください。

## ログレベルの設定 { #configure-log-level }

ログレベルのエンドポイントには認証が必要です。

**サーバーコンテナー**内で次のコマンドを実行すると、GPUStack サーバーのログレベルを実行時に変更できます。管理者 API キーで認証してください。

```bash
curl -X PUT http://localhost/debug/log_level \
    -H "Authorization: Bearer <YOUR_API_KEY>" \
    -d "debug"
```

GPUStack ワーカーでも同様です。ローカルのワーカートークン（デフォルトは `/var/lib/gpustack/worker_token`）で認証してください。

```bash
curl -X PUT http://localhost:10150/debug/log_level \
    -H "Authorization: Bearer $(cat /var/lib/gpustack/worker_token)" \
    -d "debug"
```

使用可能なログレベルは `trace`、`debug`、`info`、`warning`、`error`、`critical` です。

## 管理者パスワードのリセット { #reset-admin-password }

管理者パスワードを忘れた場合は、**サーバーコンテナー**内で次のコマンドを実行してリセットできます。

```bash
gpustack reset-admin-password
```

GPUStack の起動時に `--port` でデフォルトのポートを変更した場合は、`--server-url` パラメーターで GPUStack の URL を指定します。サーバー上でローカルに実行し、`localhost` 経由でアクセスする必要があります。

```bash
gpustack reset-admin-password --server-url http://localhost:9090
```

## アクセラレーター検出の診断への協力 { #assist-in-accelerators-detection-diagnosis }

[インストールガイド](./installation/requirements.md)に従って GPUStack ワーカーを正常にデプロイした後、  
ワーカーがデバイスを検出できない場合は、  
該当するワーカーコンテナーに入り、次のコマンドを実行して結果を [GPUStack](https://github.com/gpustack/gpustack/issues) に報告してください。

```bash
time GPUSTACK_RUNTIME_LOG_LEVEL=debug GPUSTACK_RUNTIME_LOG_EXCEPTION=1 gpustack-runtime detect --format json
```

## モデルデプロイの診断への協力 { #assist-in-model-deployment-diagnosis }

モデルのデプロイ後に問題が発生した場合は、
該当するワーカーコンテナーに入り、次のコマンドを実行して結果を [GPUStack](https://github.com/gpustack/gpustack/issues) に報告してください。

```bash
gpustack-runtime inspect <model instance name>
```

## トンネル Worker が同じアドレスで再登録後に到達不能のままになる { #tunnel-worker-stays-unreachable-after-re-registering-on-the-same-address }

[トンネルプロキシモード](user-guide/cluster-management.md#tunnel-mode-worker-behind-a-firewall-or-nat)の Worker が、同じマシンで同じ `--worker-ip` を使って削除・再登録された後、次のメッセージとともに `Not Ready` と表示されます：

```text
Server cannot access the worker's health check endpoint at http://<advertise_address>:<port>/healthz.
Please verify the port requirements in the documentation
```

ハートビートは正常で、Worker は server が再起動するまでこの状態のままになります。

server のログには、数秒ごとに `gpustack.websocket_proxy.message_server` ロガー上で原因が出力されます：

```text
[Server] Rejecting client <worker-uuid> claiming CIDRs owned by another client: <ip>/32 (owner <other-worker-uuid>)
```

各アドレスを同時に提供できるトンネルは 1 つです。前の Worker がまだ `<ip>` のクレームを保持しています。原因はどちらかです。レコードが削除されたときにプロセスが動き続けていたか、トンネルが半開状態（NAT の背後で切断されたのに server が気づかなかった）で切断が一度も報告されなかったかです。`owner` id はそのクレームを保持する Worker の `worker_uuid` です。server が複数あるクラスターでは、その Worker が接続している server で次の手順を実行してください。

1. `worker_uuid` で所有者を特定します。まだ一覧にあれば UI で削除します。Worker を削除するとすべての server でトンネルが解放され、プロセスがまだ動いていればそのトンネルも閉じられます。
2. 所有者が一覧になければ、そのトンネルは半開状態です。トンネルの生存チェックを持つ server は、トンネルが読み取りタイムアウトを超えて無音になると回収します。そうでない場合は server を再起動してください。
3. 拒否されていた Worker は自力で再接続し `Ready` になります。Worker の再起動は不要です。

他の理由による拒否は別の文言で記録され、意味も異なります：

```text
[Server] Rejecting client <worker-uuid> with invalid claims: [...]
[Server] Rejecting client <worker-uuid> claiming CIDRs outside its addresses: [...]
[Server] Rejecting client <worker-uuid>: its worker is no longer registered
```

前の 2 つは、Worker が提供を許可されていないアドレスやソケットパスを通知しているもので、誤った `--worker-ip` や改変されたクライアントを示します。3 つ目はレコードが削除された Worker です。そのプロセスは再登録されるまで再接続を繰り返し、拒否され続けます。

これらのメッセージより前のリリースでは、上記すべてが `Rejecting client <worker-uuid> with out-of-policy claims: [...]` として記録され、所有者は示されません。その場合は server を再起動して古いクレームを消去するか、別の `--worker-ip` で Worker を再登録してください。

## Kubernetes クラスターの設定を保存できない { #kubernetes-cluster-settings-cannot-be-saved }

`Kubernetes` クラスターのいずれかの項目を編集すると、次のエラーで失敗します：

```text
The first k8s_options.volumeMounts entry is reserved for the gpustack data dir (/var/lib/gpustack) and is required. Send back the entry the cluster already carries, or omit k8s_options entirely to leave the stored options unchanged.
```

Kubernetes クラスターの最初の `volumeMounts` エントリーは予約された gpustack データディレクトリであり、送信されるすべての `k8s_options` がこれを含める必要があります — [Volume Mounts](user-guide/cluster-management.md#kubernetes-cluster-options) を参照してください。このクラスターにはそのエントリーが保存されていないため、送り返すものがありません。`GET /v2/clusters/<id>` は応答から `k8s_options` を省くか、`volumeMounts` を含まない `k8s_options` を返します。設定フォームは保存のたびに `k8s_options` オブジェクトを付加するため、どの編集も拒否されます。受け入れられるのは `k8s_options` をまったく含まない `PUT` だけです。

この問題は、既定クラスターがサーバー自身によって Kubernetes クラスターとして作成され（Helm チャートは `GPUSTACK_DEFAULT_CLUSTER_KUBERNETES=true` を設定します）、そのエントリーを起動時に作成するリリースより前のインストールで発生します。古いクラスターを修復するバックフィルは既定クラスターの作成前に実行されるため、この行を見ることはなく、一度スタンプされると再実行されません。空のオプションはアップグレード後も残ります。サービングには影響しません。ワーカーのマニフェストは引き続きデータディレクトリ付きで生成され、チャートが管理するワーカーはボリュームをチャートから取得します。ブロックされるのは設定の保存だけです。

保存済みの行を API で修復します。まずクラスターを読み取ってください。`PUT` は `k8s_options` を丸ごと置き換えるため、保持している他のキー（`namespace`、`gpuInstanceOptions` など）はペイロードにマージする必要があり、`name` はクラスターの現在の名前と一致する必要があります。

```bash
# Read the cluster.
curl -s http://<server>/v2/clusters/<id> \
  -H "Authorization: Bearer <YOUR_API_KEY>"

# Send it back with the reserved entry in the first slot.
curl -X PUT http://<server>/v2/clusters/<id> \
  -H "Authorization: Bearer <YOUR_API_KEY>" -H "Content-Type: application/json" \
  -d '{
    "name": "<current cluster name>",
    "k8s_options": {
      "volumeMounts": [{
        "name": "gpustack-data-dir",
        "mountPath": "/var/lib/gpustack",
        "readOnly": false,
        "volumeSource": {"hostPath": {"path": "/var/lib/gpustack", "type": "DirectoryOrCreate"}}
      }]
    }
  }'
```

検証が拒否するのは*空の* `volumeMounts` です。エントリーがストレージに既に存在することを要求するわけではないため、このリクエストで書き込まれます。その後 `GET` はエントリーを返し、設定フォームの往復は検証を通過し、保存が再びできるようになります。再起動は不要です。このエントリーを作成するリリースで作成されたクラスターが、この状態になることはありません。
