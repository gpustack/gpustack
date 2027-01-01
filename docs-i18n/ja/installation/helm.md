---
translation_status: translated
---

# Helm によるインストール { #installation-via-helm }

v2.2.0 以降、公式 Helm チャートを使用し、クラスター内の [Higress](https://higress.io/) API ゲートウェイとともに Kubernetes 上へ GPUStack をデプロイできます。

!!! note

    Higress を使用した Kubernetes 上での GPUStack のデプロイは、現在**実験的機能**です。実行前に[制限事項](#limitations)を確認してください。

## 前提条件 { #prerequisites }

| コンポーネント | バージョン |
| ---------- | ---------- |
| Helm       | >= v3.18.4 |
| Kubernetes | >= v1.30.0 |
| GPUStack   | >= v2.2.0  |

さらに、次の条件が必要です。

- サーバーのデータボリューム用に、クラスターでデフォルトの `StorageClass` を設定します（k3s のデフォルトは `local-path`）。または、`server.dataVolume.hostPath` を指定し、PVC の代わりにホストパスボリュームを使用します。
- GPU ワーカー用のノードに、適切な GPU ドライバーとコンテナーツールキットがあることを確認します（[インストール要件](./requirements.md)を参照）。GPU ノードにラベルを付けるため、[Node Feature Discovery（NFD）](https://kubernetes-sigs.github.io/node-feature-discovery/) も必要です。

## 制限事項 { #limitations }

- GPUStack サーバーは `StatefulSet` としてデプロイされ、現在は複数のレプリカに**対応していません**。
- デフォルトでは、同梱の組み込み `PostgreSQL` データベースを使用します。本番環境では、`server.externalDatabaseURL` で外部データベースを指定することを推奨します。
- Higress プラグインは、GPUStack とともにインストールされる専用 Deployment から配信されます。デフォルトでは GPUStack サーバーイメージ上で動作し、プラグインモジュールのバージョンはサーバーと一致します。Higress ゲートウェイは再起動時にこのサービスからプラグインを取得します。サービスを利用できない場合は、取得できるまでゲートウェイの起動がブロックされます。各ゲートウェイレプリカは起動時に、参照する各プラグインモジュールをこのサービスから同時にダウンロードします。そのためこのサービスのリソース（`higressPlugins.resources`）はこの突発負荷に耐えられる必要があります。ゲートウェイエージェントのタイムアウト内にダウンロードを完了できないと、そのゲートウェイ Pod は再起動されるまで Ready になりません。
- 同梱の `higress-core` サブチャートは、Higress をクラスターの Ingress コントローラーとしてデプロイします。別の Ingress コントローラーが稼働している場合は、`higress-core.enabled=false` とし、`gateway.ingressClassname` に既存の Higress インスタンスを指定します。

## k3s のインストール（任意） { #install-k3s-optional }

以下では Kubernetes ディストリビューションとして k3s を例に使用します。上記のバージョン要件を満たすほかの CNCF 準拠ディストリビューション（RKE2、kubeadm ベースのクラスター、マネージドクラウド Kubernetes）でも動作します。

Higress を Ingress コントローラーとして使うため、Traefik を無効にして k3s をインストールします。k3s の高可用性構成は、[k3s ドキュメント](https://docs.k3s.io/datastore/ha)をご覧ください。

```bash
curl -sfL https://get.k3s.io | INSTALL_K3S_VERSION=v1.30.11+k3s1 INSTALL_K3S_EXEC="--disable=traefik" sh -
```

セットアップを確認します。

```bash
kubectl version
```

## Helm による GPUStack のインストール { #install-gpustack-with-helm }

チャートは Docker Hub 上の `oci://registry-1.docker.io/gpustack/gpustack-chart` に OCI アーティファクトとして公開されています。チャートのバージョンは GPUStack のリリースに対応します（例：チャート `2.2.0` は GPUStack `v2.2.0` を含みます）。

最新の安定版をインストールします。`--version` を省略すると、Helm は開発版やプレリリースを除く最新の安定版チャートを自動的に選択します。

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace
```

!!! note

    リリース名は意図的に `gpustack` ではなく `gpustack-server` としています。**Register Cluster** でサーバー自身のクラスターをワーカーとして登録すると、同じ `gpustack-system` 名前空間に `gpustack` という固定名のワーカー専用 Helm リリースがインストールされます。サーバーリリースに別の名前を使うことでこの競合を回避でき、同一名前空間へのクラスター登録やワーカーのアップグレードにリリース名の競合リスクはありません。既存の `gpustack` という名前のリリースはそのまま動作します。上記の名前でインストールした場合のみ `helm upgrade gpustack-server …` を実行してください。

    これはデフォルトの `worker.enabled=false` を前提とします。サーバーリリースでチャート管理のワーカーを有効にした場合（`worker.enabled=true`）、サーバーリリースも固定名のオブジェクト（`worker-config` ConfigMap、`worker` Service、`registration-token` Secret）をレンダリングし、同じ名前空間への登録は bootstrap の事前チェックで拒否されます（その前に登録 manifest が、サーバー Pod が読み取る `registration-token` Secret を置き換えてしまいます）。この場合は、クラスターを別の名前空間に登録してください。

バージョンを固定するには、`--version <chart-version>` を追加します（チャートのバージョンは GPUStack のリリースに対応し、例として `2.2.0` があります）。

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --version <chart-version>
```

デフォルトでは `higress-core` サブチャートが有効で、GPUStack とともにデプロイされます。既存の Higress を使用する場合は、同梱の Higress を無効にし、既存インスタンスを GPUStack に指定します。

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set higress-core.enabled=false \
  --set gateway.ingressClassname=<your-higress-ingressclass>
```

パラメーターの変更には、インストール時に `--set key=value` または `-f your-values.yaml` を使用します。下の[チャートパラメーター](#chart-parameters)をご覧ください。

### クローンしたリポジトリからのインストール { #installing-from-a-cloned-repository }

リポジトリをクローンしてローカルのチャートディレクトリからインストールすることもできます（エアギャップ環境やチャートを変更する場合に便利です）。

```bash
git clone https://github.com/gpustack/gpustack.git
cd gpustack/charts
helm dependency update ./gpustack-chart
helm install gpustack-server ./gpustack-chart \
  --namespace gpustack-system --create-namespace
```

### Higress の個別インストール { #installing-higress-separately }

`higress-core.enabled=false` にする場合は、GPUStack のデプロイ前に互換性のある Higress をインストールします。

```bash
# Add the Higress Helm repository
helm repo add higress.io https://higress.io/helm-charts

# Install higress-core (match the version pinned by the GPUStack chart)
helm install higress higress.io/higress-core \
  --namespace higress-system --create-namespace \
  --version 2.2.8
```

IngressClass が使用可能で、名前が `gateway.ingressClassname` と一致することを確認します。

```bash
kubectl get ingressclass higress
# NAME      CONTROLLER                      PARAMETERS   AGE
# higress   higress.io/higress-controller   <none>       3m46s
```

Higress のカスタマイズについては、[Higress ドキュメント](https://higress.cn/en/docs/latest/ops/deploy-by-helm)をご覧ください。

## GPUStack へのアクセス { #accessing-gpustack }

サーバー Pod が Ready になるまで待ちます。

```bash
kubectl get pods -n gpustack-system -w
```

初期管理者パスワードを取得します。サーバー Pod の名前は `<release-name>-server-0` で、デフォルトの `gpustack-server` リリースでは `gpustack-server-server-0` です。

```bash
kubectl exec -it -n gpustack-system gpustack-server-server-0 -- \
  cat /var/lib/gpustack/initial_admin_password
```

`server.ingress.hostname` を設定していない場合は、Ingress から GPUStack UI のアドレスを取得します。Ingress 名はリリース名と同じです（デフォルトは `gpustack-server`）。

```bash
kubectl get ingress -n gpustack-system gpustack-server \
  -o jsonpath="{.status.loadBalancer.ingress[0].ip}"
```

ブラウザーでアドレスを開き、ユーザー名 `admin` と取得したパスワードでログインします。

## よく使う設定 { #common-configuration }

### ワーカー DaemonSet の有効化 { #enabling-worker-daemonsets }

ワーカー DaemonSet はデフォルトで無効です（`worker.enabled=false`）。有効にすると、CPU ワーカーの DaemonSet（`<release>-worker`）と、`worker.gpuVendors` に指定した各 GPU ベンダーの DaemonSet（`<release>-worker-<vendor>`）が生成されます。

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set worker.enabled=true \
  --set 'worker.gpuVendors={nvidia}'
```

`worker.gpuVendors` の対応値：`nvidia`、`mthreads`、`amd`、`ascend`、`hygon`、`metax`、`iluvatar`、`cambricon`、`denglin`、`thead`、`intel`。それ以外の名前（スペルミスなど）を指定するとレンダリングが失敗し、対応値が表示されます。

!!! note

    各 GPU DaemonSet には、Node Feature Discovery が通知する PCI デバイス存在確認用の `nodeSelector` ラベル（NVIDIA では `feature.node.kubernetes.io/pci-10de.present: "true"` など）が自動付与されます。クラスターに **NFD が必要です**。ない場合は必要なラベルを持つノードがなく、すべてのワーカー Pod が `Pending` のままになります。

    `intel` ベンダーは例外です。Intel の PCI ベンダー ID（`8086`）は NIC や統合 GPU と共有されているため、チャートは Intel のディスプレイクラス（`03xx`）デバイス向けに `feature.node.kubernetes.io/pci-03_8086.present` を公開する NFD `NodeFeatureRule` をインストールし、`feature.gpustack.ai/acceleratable=true` と合わせて選択します。これには NFD の `NodeFeatureRule` CRD が必要です。代わりに独自のラベルを使用する場合（同梱のルールもスキップされます）は、`worker.intel.nodeSelector` を設定します（例：`--set-string 'worker.intel.nodeSelector.intel\.feature\.node\.kubernetes\.io/gpu=true'`）。統合 GPU のみを搭載したノードはオペレーターにより `acceleratable=false` とマークされ、代わりに CPU ワーカーが動作します。ただし、Intel 統合 GPU と他ベンダーのディスクリート GPU（例：NVIDIA）を併載するワークステーションノードは他ベンダー側で `acceleratable=true` となるため、複数ベンダー有効時（例：`worker.gpuVendors={nvidia,intel}`）に両方の DaemonSet に一致しホスト名アンチアフィニティで競合します。`worker.intel.nodeSelector` で Intel ディスクリート GPU ノードに固定してください。モデル Pod は `worker.intel.injectionPolicy`（デフォルトは空で、ランタイムの `Auto` に委任：オペレーターが Intel カードを管理している場合は KDP、それ以外は `Env` にフォールバック）を通じて Intel カードを取得します。詳細は [Intel GPU 要件](requirements.md#intel-gpu) を参照してください。

GPU ベンダーを 1 つ以上指定すると（`worker.gpuVendors` が空でない場合）、すべてのワーカー Pod に必須の `podAntiAffinity`（topologyKey=hostname）が追加されます。2 つのワーカーが同じノードを共有しないため、`hostNetwork: true` のポート競合を防止できます。

CPU ワーカーの DaemonSet は、`nodeSelector` の `feature.gpustack.ai/acceleratable: "false"` により、どの GPU ベンダーにも選択されないノードを対象にします。これらのノードにワーカーを配置しない場合は `worker.cpuEnabled=false` にします。たとえば、GPU ノードと同じクラスターのコントロールプレーンにワーカーを追加したくない場合です。

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set worker.enabled=true \
  --set worker.cpuEnabled=false \
  --set 'worker.gpuVendors={nvidia}'
```

この場合、`worker.gpuVendors` には対応ベンダーを 1 つ以上指定する必要があります。指定がないとワーカー DaemonSet が 1 つも生成されないため、インストールは拒否されます。GPU DaemonSet には常に `-<vendor>` 接尾辞が付き、CPU ワーカーを無効にしても `<release>-worker` に改名されることはありません。

または、インストール後に UI の **Clusters** と **Workers** ページから GPU クラスターとワーカーノードを追加できます。

### 外部データベースの使用 { #using-an-external-database }

GPUStack はデフォルトで組み込み PostgreSQL を使用します。外部 PostgreSQL または MySQL を使用するには、`server.externalDatabaseURL` を設定します。

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set server.externalDatabaseURL="postgresql://user:password@host:port/dbname"
```

!!! note

    空の OceanBase データベースへ初めてインストールする場合、初期スキーママイグレーションがデフォルトの 300 秒のサーバー起動プローブ上限（`server.startupProbe.failureThreshold=30`、`periodSeconds=10`）を超えることがあります。初回インストール時は `server.startupProbe.failureThreshold` を引き上げてください（例：`90` で 15 分）：

    ```bash
    helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
      --namespace gpustack-system --create-namespace \
      --set server.externalDatabaseURL="mysql://user:password@host:port/dbname" \
      --set server.startupProbe.failureThreshold=90
    ```

### カスタム証明書による HTTPS の有効化 { #enabling-https-with-a-custom-certificate }

`server.ingress.tls` で PEM 形式の証明書と秘密鍵の内容を指定します。両方を指定すると、Ingress のスキームが HTTPS になります。

```yaml
# values.yaml
server:
  ingress:
    hostname: gpustack.example.com
    tls:
      cert: |-
        -----BEGIN CERTIFICATE-----
        MIID...
        -----END CERTIFICATE-----
      key: |-
        -----BEGIN PRIVATE KEY-----
        MIIE...
        -----END PRIVATE KEY-----
```

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  -f values.yaml
```

### Higress ゲートウェイのリソースサイジング { #sizing-the-higress-gateway }

Higress ゲートウェイ（Envoy）はすべてのクライアント推論トラフィックを処理します。そのメモリ使用量はルート/設定の変更頻度と同時接続数に比例して増加し、LLM ワークロードはストリーミング応答のため接続を長時間維持するので、継続的な負荷の下でメモリは上昇し続けます。同梱の `higress-core` サブチャートのデフォルトは requests・limits ともに `2` CPU / `2Gi` で、継続運用には不十分です。そのため GPUStack チャートはゲートウェイの **limits** を `4` CPU / `4096Mi` に引き上げています（requests はサブチャートのデフォルト `2` CPU / `2048Mi` のまま）。

!!! warning

    ゲートウェイの OOMKill は推論の中断だけにとどまりません。ゲートウェイ経由の処理中のリクエストはすべて切断され、さらにワーカーがゲートウェイのアドレス経由でサーバーに接続している場合、すべてのワーカー接続も同時に切断され、クラスター全体の一斉再接続が発生してモデルサービスが利用不能になることがあります。下記の[ワーカーをサーバーに直接接続する](#connecting-workers-directly-to-the-server)を参照してください。

チューニングのルール:

- **上限に達する前にメモリを監視する。** 同梱の Prometheus はゲートウェイの Envoy 統計を収集するため、`envoy_server_memory_allocated` と `envoy_server_memory_heap_size` にアラートを設定してください（Higress が別の名前空間にある場合は `gateway.namespace` を参照）。`container_memory_working_set_bytes` は kubelet/cAdvisor の指標で、クラスター単位の Prometheus でのみ取得できます。通常運用でメモリが limit に近づき続けるなら、`higress-core.gateway.resources.limits.memory` を引き上げてください。最初の OOMKill を待ってはいけません。
- **可用性のために最低 2 レプリカを維持する。** ゲートウェイ Deployment のデフォルトは `2` レプリカ（`higress-core.gateway.replicas`）で、ローリング再起動や単一 Pod の障害で全トラフィックが止まりません。レプリカを増やしても、設定と接続の負荷に対する Pod あたりのメモリは減りません（各レプリカがルート全体を保持するため）。ただしリクエストは分散されるので、各 Pod で処理中の大きなリクエストは減ります（下記参照）。`higress-core.gateway.service.externalTrafficPolicy` は `Local` である点に注意: LoadBalancer/NodePort サービスでは、外部 LB が `healthCheckNodePort` に対してヘルスチェックを行う必要があります。さもないとゲートウェイ Pod のいないノードがトラフィックを破棄します。
- **シャットダウン前に長時間ストリームをドレインする。** 同梱ゲートウェイのデフォルトは `higress-core.gateway.env.EXIT_ON_ZERO_ACTIVE_CONNECTIONS=true`、`MINIMUM_DRAIN_DURATION=15s`、15 秒の `preStop` スリープ、および `terminationGracePeriodSeconds=600` です。`preStop` の遅延により、SIGTERM の前に Service/EndpointSlice の更新が伝播します。その後、プロキシエージェントはグレースピリオド内でアクティブ接続のドレインを待ちます。グレースピリオドには `preStop` の遅延とプロキシのドレイン時間の両方が含まれるため、より長い SSE ストリームを処理する場合は増やし、より速いロールアウトが必要な場合は減らしてください。接続ベースのドレインではなく固定時間でシャットダウンする場合は、`EXIT_ON_ZERO_ACTIVE_CONNECTIONS=false` を設定し、`terminationGracePeriodSeconds` を最長リクエストをカバーするように調整してください。外部の Higress インストール（`higress-core.enabled=false`）にも同等の値を適用してください。
- **OOM 対策の手段はメモリ limit です。** サブチャートには CPU 使用率ベースの HPA が付属しています。リクエスト負荷の平滑化には役立ちますが、OOM は**防げません**。ゲートウェイのメモリは CPU ではなく接続数とリクエストサイズに依存するためです。オートスケーリングを有効にしても、メモリ limits には必ず余裕を持たせてください。
- **HPA は `replicas` を上書きします。** `higress-core.gateway.autoscaling.enabled=true` にすると Deployment は `replicas` を使わなくなり、サブチャートの `autoscaling.minReplicas` のデフォルトは `1` なので、HPA を有効にするだけではゲートウェイが 1 Pod まで縮小されます。HPA を有効にするなら `autoscaling.minReplicas` を必ず `2` 以上に設定してください。

```yaml
# values.yaml
higress-core:
  gateway:
    replicas: 2
    resources:
      requests:
        cpu: 2000m
        memory: 4096Mi
      limits:
        cpu: 4000m
        memory: 8192Mi   # raise further if memory keeps climbing
    autoscaling:
      enabled: true
      minReplicas: 2    # the HPA ignores `replicas`; keep this >= 2
      maxReplicas: 5
      targetCPUUtilizationPercentage: 80
```

#### 画像リクエストのサイジング { #sizing-for-image-requests }

ルートと接続の負荷はメモリ使用量の安定した部分です。スパイクの原因はリクエストサイズです。リクエストを検査・書き換えるゲートウェイプラグインはそれぞれリクエストボディ全体をバッファするため、メモリは処理中のリクエストバイト（同時リクエスト数 × ボディサイズ）に比例して増えます。base64 エンコードされた画像を含むリクエストが、最もよくある到達経路です。JSON 内では画像 1 枚がファイルサイズの 1.33 倍を占めます。

下表は、GPUStack のデフォルト プラグイン チェーンと mock アップストリームを使い、1 つのゲートウェイ Pod（2 CPU / 4Gi）で各ケース 60 秒間のストリーミング負荷を、それぞれ新しい Pod から開始して測定したものです。容量の計算式ではなく、桁を判断するための参考値です:

| 画像数 | リクエストボディ | 同時数 | 処理中 | アイドル時からの増分 |
|---|---|---|---|---|
| 1 | 1.3 MB | 64 | 85 MB | 約 0.1 GiB |
| 8 | 10.7 MB | 4 | 43 MB | 約 0.2 GiB |
| 32 | 42.7 MB | 4 | 171 MB | 約 1.8 GiB |
| 32 | 42.7 MB | 16 | 683 MB | **OOMKilled** |

リクエストあたりのコストはボディサイズより速く増加し、負荷が終わってもメモリはすぐには戻りません。そのためリクエスト数ではなく処理中のバイト数で予算を立ててください。4Gi の Pod では処理中のリクエストボディを合計 200 MB 程度に抑えるか、`higress-core.gateway.resources.limits.memory` を引き上げてください（複数画像のトラフィックでは 8Gi が出発点として妥当です）。レプリカを増やすことも有効です。リクエストが分散されるためです。

その他の Higress カスタマイズについては、[Higress Helm ドキュメント](https://higress.cn/en/docs/latest/ops/deploy-by-helm)を参照してください。

### ワーカーをサーバーに直接接続する { #connecting-workers-directly-to-the-server }

ワーカーとサーバー間の登録、ハートビート、モデル/インスタンスの watch（および `tunnel` プロキシモードの常設 WebSocket）は制御プレーン トラフィックであり、クライアントの推論トラフィックとは独立しています。Higress ゲートウェイを**経由すべきではありません**。経由すると、ゲートウェイの再起動や OOMKill ですべてのワーカー接続が同時に切断されます。

Chart 管理のワーカーは正しく構成されています。`worker.enabled=true` で `worker.serverURL` が未設定の場合、ワーカーはクラスター内 Service（`http://<release>-server.<namespace>.svc:<server.apiPort>`）に登録し、ゲートウェイを完全にバイパスします。アドレスを自分で指定する場合は、この headless Service ではなく ClusterIP Service（`<release>-server-cluster-ip`）を優先してください。headless 名は Pod IP に解決され、サーバーのフェイルオーバー後に古くなる可能性があります。

確認すべきパスは **Register Cluster** で登録されたクラスター（または `--server-url` で起動したワーカー）です。登録 manifest の `worker.serverURL` はサーバーが生成し、クラスター固有の **Server URL**、`server_external_url`、リクエスト Host の順に解決されます。クラスターに上書きがなければ、サーバーの*外部* URL になります。Helm デプロイでは通常、これが ingress アドレス、つまり Higress ゲートウェイです。この構成では、ゲートウェイ OOM の影響範囲はリクエストの中断にとどまりません:

- すべてのワーカーがサーバーへの接続を同時に失います。`tunnel` モードではトンネル経由で中継される処理中の推論ストリームがすべて切断され、トンネル クライアントは指数バックオフ（1 秒から最大 60 秒、ジッター付き）で再接続します。`direct`/`worker` モードにトンネルはありませんが、モデルとインスタンスの watch は長時間維持される HTTP ストリームであり、同じく切断されて一斉再接続と再取得が発生します。ハートビートは周期的な呼び出しで、失敗しても次の周期で再試行するだけです。

- 障害がハートビートの猶予期間（`GPUSTACK_WORKER_HEARTBEAT_GRACE_PERIOD`、デフォルト 150 秒）を超えると、ワーカーはオフラインと判定されモデルルートが取り下げられます。推論プロセスが動作し続けていても、モデルサービスは利用不能になります。

制御プレーンのパスをゲートウェイから分離するには、ワーカーがサーバーに直接届くアドレスを指すようにします:

- **Register Cluster のクラスター:** クラスターの **Server URL** を直接到達できるアドレス（ワーカーがサーバーと同じクラスターにあればクラスター内 Service、そうでなければサーバー Service 専用の NodePort/LoadBalancer）に設定し、登録 manifest を再取得して再適用します。これはクラスター側で行い、`helm upgrade --set worker.serverURL=…` では行わないでください。次に manifest が適用されるとき、bootstrap Job がサーバー描画の values で worker リリースを再インストールし、ゲートウェイの URL が戻ってきます。manifest 管理のリリースの横に 2 つ目の worker-only リリースを追加しないでください。worker DaemonSet が重複し（その Pod は `hostNetwork` のポート反 affinity で Pending のまま）、2 つ目の operator も立ち上がります。

- **Kubernetes 外のワーカー:** `--server-url` に直接到達できるアドレスを指定して起動します。

- **登録 manifest なしで Helm からインストールしたワーカー:** サーバーのクラスターに worker-only リリースを用意します。サーバー リリースと同じ名前空間に置かれるため、そのリリースが既に所有する Secret を描画してはいけません。`imagePullSecret.create: false` を設定し、`registrationTokenSecretName` をサーバーの `registration-token` Secret に向けてください（`worker.enabled` はデフォルトで `false`、`server` と `higress-core` はデフォルトで有効なため、この 3 つも明示する必要があります）:

```yaml
# values.yaml for a worker-only release in the server's cluster
server:
  enabled: false
higress-core:
  enabled: false
imagePullSecret:
  create: false
registrationTokenSecretName: registration-token
worker:
  enabled: true
  serverURL: http://gpustack-server-server-cluster-ip.gpustack-system.svc:30080
```

これによりゲートウェイはクライアントの推論トラフィックのみを扱い、ゲートウェイの再起動はワーカーの登録、ハートビート、watch に影響しなくなります。プロキシモード自体は [ワーカー接続モード](../user-guide/cluster-management.md#worker-connection-modes) を参照してください。

### Higress で Watch リクエストを分離する { #isolating-watch-requests-in-higress }

サーバーの `/v2` API への長時間接続する Watch ストリームは、これまでゲートウェイの `/` ルートを利用していました。このルートでは、リクエストごとに各推論用 Wasm フィルター内でコンテキストが作成されます。コンテキストは作成された Wasm VM 世代を保持するため、ストリームが開いている間は Higress が古い VM を解放できませんでした。サーバーは既定で `/v2` プレフィックス全体をこれらのフィルターから分離するようになりました。メインの Ingress の隣に `<release>-api` Ingress（`/v2`、`pathType: Prefix`）と、そのルートで推論用 Wasm フィルターを無効化する EnvoyFilter を作成します。認証とリクエストヘッダーのクリーンアップは引き続き有効で、既存のストリームは再接続まで元のルートを使います。

サーバーの `gateway_watch_isolation` 設定（`--gateway-watch-isolation`、`GPUSTACK_GATEWAY_WATCH_ISOLATION`）で制御します。

- `auto`（既定）: ゲートウェイが Higress 2.2.8 以降のときに有効です。バージョンは、ゲートウェイの名前空間にある `higress-config` ConfigMap、次に `higress-gateway` Deployment の `app.kubernetes.io/version` ラベルから読み取ります。組み込みゲートウェイは同梱バージョンを使います。バージョンを判定できない場合は分離は無効になり、サーバーがその理由をログに出力します。
- `on`: ゲートウェイのバージョンにかかわらず有効にします。ルート単位の `FilterConfig.disabled` が機能することが分かっているゲートウェイでのみ使用してください。古い Envoy はルート設定全体を拒否します。
- `off`: リソースを作成せず、以前に作成されたものは削除します。

これより前のバージョンのサーバーでは、サーバーリリースの `gateway.watchIsolation.enabled=true` が手動スイッチとして引き続き使えます。`higress-core.global.enableIstioAPI=true` が必要で、`/v2/models`、`/v2/model-instances`、`/v2/model-files`、`/v2/inference-backends`、`/v2/benchmarks`、`/v2/cache-service-instances` の完全一致パスへの `watch=true` 付きの新しい `GET` リクエストのみに一致する `<release>-watch` Ingress と、10 個の推論用 Wasm フィルターをスキップする `<release>-watch-disable-ai-wasm` EnvoyFilter を作成します。有効にする前に、これらのリソースを手動で作成したことがある場合は Helm の所有権を確認してください。

### プライベートレジストリからのイメージ取得 { #pulling-images-from-a-private-registry }

GPUStack サーバー・ワーカー、higress-plugins、同梱の higress-core の gateway/controller/pilot のイメージをミラーリングされたプライベートレジストリから取得するには、`global.hub` を上書きします。

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set global.hub=myregistry.example.com
```

`global.hub` は `GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY` としてサーバーにも渡され、推論エンジンのイメージ（vLLM、llama.cpp など）も同じレジストリから取得されます。

Promtail または Higress 内蔵の Plugin Server を有効にする場合は、[それらのプライベートイメージリポジトリを個別に設定](./air-gapped.md#optional-higress-images-for-helm)してください。

GPUStack のワークロードの取得用認証情報を指定すると、チャートは `gpustack-image-pull-secret` という `docker-registry` Secret を作成できます。

```bash
helm install gpustack-server oci://registry-1.docker.io/gpustack/gpustack-chart \
  --namespace gpustack-system --create-namespace \
  --set imagePullSecret.credentials.registry=registry.example.com \
  --set imagePullSecret.credentials.username=myuser \
  --set imagePullSecret.credentials.password=mypassword
```

既存の Secret を使用するには、`global.imagePullSecrets` を置き換えます。

```yaml
global:
  imagePullSecrets:
    - name: my-existing-secret
```

## チャートパラメーター { #chart-parameters }

よく使うパラメーターを以下に示します。完全かつ正式な一覧は、チャートの [`values.yaml`](https://github.com/gpustack/gpustack/blob/main/charts/gpustack-chart/values.yaml) と [README](https://github.com/gpustack/gpustack/blob/main/charts/gpustack-chart/README.md) をご覧ください。

| パラメーター | デフォルト | 説明 |
| -------------------------------------- | ------------------------ | -------------------------------------------------------------------------- |
| `debug`                                | `false`                  | デバッグモードを有効化。 |
| `registrationToken`                    | `null`                   | ワーカー登録トークン。`null` の場合はランダムに生成して再利用。 |
| `clusterDomain`                        | `cluster.local`          | Kubernetes クラスターサービスのドメイン接尾辞。 |
| `global.hub`                           | `docker.io`              | コンテナーレジストリのホスト。プライベートレジストリでは上書き。 |
| `global.imagePullSecrets`              | `[gpustack-image-pull-secret]` | 全 Pod に付与しサブチャートにも伝播するイメージ取得用 Secret。 |
| `global.nodeSelector`                  | `{}`                     | 全コンポーネントのデフォルト nodeSelector。コンポーネント側の値で置換。 |
| `image.repository`                     | `gpustack/gpustack`      | 名前空間を含むイメージリポジトリ。最終参照は `{global.hub}/{repository}:{tag}`。 |
| `image.tag`                            | `null`                   | イメージタグ。デフォルトはチャートの `appVersion`。 |
| `image.pullPolicy`                     | `IfNotPresent`           | イメージ取得ポリシー。 |
| `imagePullSecret.credentials.registry` | `docker.io`              | チャートが取得用 Secret を作る際のレジストリホスト。 |
| `imagePullSecret.credentials.username` | `null`                   | レジストリのユーザー名。パスワードとともに指定すると Secret を作成。 |
| `imagePullSecret.credentials.password` | `null`                   | レジストリのパスワード。ユーザー名とともに指定すると Secret を作成。 |
| `server.ingress.hostname`              | `null`                   | サーバーの Ingress ホスト名。 |
| `server.ingress.tls.cert`              | `null`                   | Ingress の TLS 証明書（PEM）。秘密鍵とともに設定すると HTTPS を有効化。 |
| `server.ingress.tls.key`               | `null`                   | Ingress の TLS 秘密鍵（PEM）。 |
| `server.externalDatabaseURL`           | `null`                   | 外部データベースの接続文字列（PostgreSQL または MySQL）。 |
| `server.dataVolume.hostPath`           | `null`                   | サーバーデータボリュームのホストパス。PVC の代わりに hostPath を使用。 |
| `server.dataVolume.size`               | `100Gi`                  | サーバーデータボリュームのサイズ（PVC）。 |
| `server.apiPort`                       | `30080`                  | API サービスポート。 |
| `server.metricsPort`                   | `10161`                  | サーバーメトリクスポート。 |
| `server.environmentConfig`             | `{}`                     | GPUStack サーバーに渡す追加の環境変数。 |
| `server.nodeSelector`                  | `{}`                     | サーバー Pod の nodeSelector。空でなければ `global.nodeSelector` を置換。 |
| `gateway.ingressClassname`             | `higress`                | Higress IngressClass の名前。見つかるとクラスター内ゲートウェイモードを有効化。 |
| `gateway.watchIsolation.enabled`       | `false`                  | `/v2` ルートを自ら分離しない旧バージョンのサーバー向けの手動 Watch 分離。[Higress で Watch リクエストを分離する](#isolating-watch-requests-in-higress) を参照してください。 |
| `higress-core.enabled`                 | `true`                   | 同梱の Higress ゲートウェイをデプロイ。すでに導入済みなら無効化。 |
| `higress-core.gateway.replicas`        | `2`                      | Higress ゲートウェイのレプリカ数。可用性のため 2 以上を維持。 |
| `higress-core.gateway.resources`       | limits `4` CPU / `4096Mi` | ゲートウェイのリソース。limits はサブチャートのデフォルトより引き上げ済み。[Higress ゲートウェイのリソースサイジング](#sizing-the-higress-gateway)を参照。 |
| `higress-core.gateway.autoscaling.enabled` | `false`              | ゲートウェイの CPU ベース HPA。OOM は防げないため、メモリ limits は別途適正に設定すること。 |
| `higress-core.gateway.autoscaling.minReplicas` | `1`                      | HPA 有効時の最小レプリカ数。HPA は `replicas` を上書きするため、2 以上に設定してください。 |
| `higress-core.gateway.env` | `EXIT_ON_ZERO_ACTIVE_CONNECTIONS=true`、`MINIMUM_DRAIN_DURATION=15s` | ゲートウェイプロキシのドレイン設定。[グレースフルシャットダウン](#sizing-the-higress-gateway)を参照。 |
| `higress-core.gateway.lifecycle` | `preStop` 15 秒スリープ | オプションのゲートウェイライフサイクルフック。デフォルトでは SIGTERM を遅延してエンドポイントの更新を伝播させます。 |
| `higress-core.gateway.terminationGracePeriodSeconds` | `600` | ゲートウェイ Pod のグレースピリオド。`preStop` とアクティブ接続のドレインを含みます。 |
| `worker.serverURL`                     | `""`                     | ワーカーが登録するサーバーアドレス。空ならクラスター内サーバー Service を使用。ゲートウェイ経由のルーティングは避ける。 |
| `worker.enabled`                       | `false`                  | ワーカー DaemonSet を生成。 |
| `worker.gpuVendors`                    | `[nvidia]`               | GPU ベンダー。各ベンダーの DaemonSet に加えて CPU DaemonSet を作成。 |
| `worker.cpuEnabled`                    | `true`                   | CPU ワーカー DaemonSet を生成。`false` の場合は GPU ベンダーが必要。 |
| `worker.nodeSelector`                  | `{}`                     | 基本のワーカー nodeSelector。空でなければ `global.nodeSelector` を置換。 |
| `worker.port`                          | `10150`                  | ワーカーのサービスポート。 |
| `worker.metricsPort`                   | `10151`                  | ワーカーメトリクスポート。 |
| `worker.dataDir`                       | `/var/lib/gpustack`      | 各ワーカー Pod の `/var/lib/gpustack` にマウントするホストパス。 |
| `worker.environmentConfig`             | `{}`                     | GPUStack ワーカーに渡す追加の環境変数。 |

## アンインストール { #uninstallation }

このリリースはサーバー以外もデプロイします。`gpustack-operator` サブチャートには Kueue と Node Feature Discovery のコントローラーが含まれ、Operator は finalizer 付きのカスタムリソースを作成します。`helm uninstall` はコントローラーも削除するため、コントローラーが動作しているうちにカスタムリソースを**先に**削除する必要があります。そうしないと、オブジェクトは `Terminating` のまま残り、`gpustack-system` 名前空間も終了しません。次の順序で実行します。

1. **すべての**コントローラーが稼働している間にワークロードを終了します。Operator は自身の `Instance` の finalizer を削除します。Kueue は、受け入れ済みの `Workload` がある `ClusterQueue` を解放しないため、何かを停止する前にこれらを削除します。`Instance` はテナントの名前空間内にあるため、`-A` ですべてを列挙します。サーバーからモデルを削除するか、インスタンスを直接削除します。各インスタンスの Pod は一緒に終了し、Workload も Instance とともに削除されます。名前空間内の Pod を一括削除しないでください。クリーンアップに必要な Operator、Kueue、NFD コントローラーも停止してしまいます。

    ```bash
    kubectl delete instances.worker.gpustack.ai --all -A
    kubectl get instances.worker.gpustack.ai -A; kubectl get workloads.kueue.x-k8s.io -A   # both empty before moving on
    ```

    Kueue をほかのアプリケーションと共有している場合は、ここや手順 3 で `--all` を使わず、GPUStack のオブジェクトだけを削除します。Operator が Kueue に作成するものはすべて `gpustack` 接頭辞を持ちます（`clusterqueue/gpustack--…`、`admissioncheck/gpustack-node-devices`）。クラスター全体のリソースは名前だけで選択できますが、名前空間付きのリソースでは名前空間も保持する必要があります。`-o name` では名前空間が省略されるためです。

    ```bash
    kubectl get clusterqueues.kueue.x-k8s.io -o name | grep '/gpustack' \
      | xargs -I {} kubectl delete {}                # clusterqueues, resourceflavors, admissionchecks
    kubectl get localqueues.kueue.x-k8s.io -A -o jsonpath='{range .items[*]}{.metadata.namespace} {.metadata.name}{"\n"}{end}' \
      | awk '$2 ~ /^gpustack/' | while read ns name; do \
        kubectl -n "$ns" delete localqueues.kueue.x-k8s.io "$name"; done
    ```

2. Operator 自身のコントローラーを停止します。ただし、次の手順の削除を確定する Kueue コントローラーを稼働させるため、リリース自体はインストールしたままにします。`gpustack-operator-worker` と `gpustack-operator-device-manager-*` の DaemonSet が動作している限り、`LocalQueue`、`ClusterQueue`、`gpustack-node-devices` AdmissionCheck を削除してもすぐに再作成され、件数がゼロになりません。

    ```bash
    kubectl -n gpustack-system scale deploy -l app.kubernetes.io/part-of=gpustack-operator,app.kubernetes.io/component=operator --replicas=0
    kubectl -n gpustack-system get ds -l app.kubernetes.io/part-of=gpustack-operator,app.kubernetes.io/component=device-manager -o name | xargs -I {} \
      kubectl -n gpustack-system patch {} -p '{"spec":{"template":{"spec":{"nodeSelector":{"gpustack.ai/uninstall-pause":"true"}}}}}'
    ```

3. Kueue リソースを依存順に削除します。`LocalQueue`、`ClusterQueue`、`AdmissionCheck`、`ResourceFlavor` の順です。Kueue は利用者が残っているオブジェクトの `kueue.x-k8s.io/resource-in-use` finalizer を保持します。`gpustack-node-devices` AdmissionCheck はすべての ClusterQueue、各 ClusterQueue はその LocalQueue と受け入れ済み Workload がなくなるまで削除待ちになります。種類ごとにゼロになったことを確認して次へ進んでください。共有クラスターでは、すべてのコマンドで `--all` の代わりに手順 1 の `gpustack` 接頭辞による絞り込みを適用します。

    ```bash
    kubectl delete localqueues.kueue.x-k8s.io --all -A
    kubectl delete clusterqueues.kueue.x-k8s.io --all
    kubectl delete admissionchecks.kueue.x-k8s.io --all
    kubectl delete resourceflavors.kueue.x-k8s.io --all
    ```

4. 名前空間内の**すべての** GPUStack リリースをアンインストールします。本ページが推奨する構成では、サーバーを `gpustack-server` としてデフォルトの `worker.enabled=false` でインストールし、同じクラスターを **Register Cluster** で登録すると、`gpustack-system` に `gpustack` という名前のワーカー専用リリースがインストールされます。operator、Kueue、Node Feature Discovery はすべてワーカー側のリリースに属し、サーバーリリースには含まれないため、サーバーリリースだけをアンインストールするとワーカーリリースとそのコントローラーが残ります。`helm list -n gpustack-system` で確認し、表示された GPUStack リリースをそれぞれアンインストールしてください。クラスターを別の名前空間に登録した場合（例：サーバーリリースで `worker.enabled=true` を有効にした場合。上記の注記を参照）、その名前空間でも同じアンインストールを実行してください。そこにあるワーカー専用リリースにも独自の operator、Kueue、Node Feature Discovery が含まれます。`--wait` は指定しないでください。Node Feature Discovery の post-delete prune フックが `--timeout` より長く削除の待機をブロックし、抜けるために Helm を強制終了すると prune 用 RBAC が所有者なしで残ります（手順 5 で手動削除します。`--wait` を使わなくても手順 5 を実行してください）。

    ```bash
    helm list -n gpustack-system -q | grep -E '^gpustack(-server)?$' \
      | xargs -r -n 1 helm uninstall -n gpustack-system
    ```

5. `helm uninstall` が削除しないものを削除します。Helm は CRD を削除しません。また、Operator はどのリリースにも所有されない admission webhook と APIService を登録します。いずれも、削除済みの Operator Service に対して fail-closed となります。Webhook を削除しないと、以下の finalizer 除去も拒否されます。

    ```bash
    kubectl delete mutatingwebhookconfiguration gpustack-worker-mutation --ignore-not-found
    kubectl delete validatingwebhookconfiguration gpustack-worker-validation --ignore-not-found
    kubectl delete apiservice v1.gpustack.ai v1.worker.gpustack.ai --ignore-not-found
    kubectl get instances.worker.gpustack.ai -A -o jsonpath='{range .items[*]}{.metadata.namespace} {.metadata.name}{"\n"}{end}' \
      | while read ns name; do [ -n "$name" ] && kubectl -n "$ns" patch instances.worker.gpustack.ai "$name" \
        --type=json -p='[{"op":"remove","path":"/metadata/finalizers"}]' 2>/dev/null; done
    kubectl get instancetypes.worker.gpustack.ai -o name | xargs -I {} \
      kubectl patch {} --type=json -p='[{"op":"remove","path":"/metadata/finalizers"}]' 2>/dev/null
    kubectl delete crd devices.worker.gpustack.ai instances.worker.gpustack.ai \
      instancetypes.worker.gpustack.ai --ignore-not-found
    kubectl delete clusterrole node-feature-discovery-prune --ignore-not-found
    kubectl delete clusterrolebinding node-feature-discovery-prune --ignore-not-found
    ```

    `worker.gpustack.ai` グループは常に GPUStack 専用で、ほかのコンポーネントは使用しません。その CRD は無条件に削除できます。

6. リリースが残した CRD のうち、**このリリースがインストールしたものだけ**を削除します。CRD を削除すると、クラスター全体のその種類のオブジェクトがすべて削除されます。GPUStack 導入前から Kueue、Node Feature Discovery、Higress が動作しており（上記 `higress-core.enabled` を参照）、ほかでも使用中の場合は、それらのグループの CRD を残し、この手順では対象外にしてください。推測せず、このリリースの所有物を確認します。

    ```bash
    kubectl get crd -o json | jq -r '.items[]
      | select(((.metadata.annotations // {})["meta.helm.sh/release-name"] // "") | test("^gpustack(-server)?$"))
      | .metadata.name'
    ```

    標準構成では Kueue の CRD、およびチャートがインストールした場合は NFD と Higress の CRD が表示されます。

    ```bash
    kubectl get crd -o name | grep 'kueue\.x-k8s\.io' | xargs -I {} kubectl delete {} --ignore-not-found
    kubectl delete crd nodefeatures.nfd.k8s-sigs.io nodefeaturerules.nfd.k8s-sigs.io \
      nodefeaturegroups.nfd.k8s-sigs.io --ignore-not-found
    kubectl delete crd envoyfilters.networking.istio.io http2rpcs.networking.higress.io \
      mcpbridges.networking.higress.io wasmplugins.extensions.higress.io --ignore-not-found
    ```

    クラスタープロバイダー自身の CRD は GPUStack が削除すべきものではありません。たとえば k3s クラスターの `*.k3s.cattle.io` や `helm.cattle.io` はクラスターに属します。

7. *（任意）* 名前空間を削除すると、Higress オブジェクト、ブートストラップ ConfigMap、ServiceAccount、登録トークン Secret も削除されます。削除されるデータを把握してください。この名前空間には、ユーザー、モデル、クラスターを格納する組み込み PostgreSQL などのサーバー永続データを持つ PVC（命名規則は `gpustack-data-dir-<release-name>-server-0`、デフォルトの `gpustack-server` リリースでは `gpustack-data-dir-gpustack-server-server-0`）があります。回収ポリシーが `Delete`（`local-path` のデフォルト）の場合、基盤のボリュームも削除されます。再インストール用にデータを残す場合は名前空間を保持し、不要なら名前空間を削除します（回収ポリシーで削除されない場合は、先に PVC も削除します）。

    ```bash
    kubectl get pvc -n gpustack-system -o name | grep -E '^persistentvolumeclaim/gpustack-data-dir-.*-server-0$' \
      | xargs -r -n 1 kubectl delete -n gpustack-system
    kubectl delete namespace gpustack-system
    ```
