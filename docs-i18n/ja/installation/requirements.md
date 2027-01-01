---
translation_status: translated
---

# インストール要件 { #installation-requirements }

このページでは、GPUStack を実行するノードのソフトウェアとネットワークの要件を説明します。

## オペレーティングシステムの要件 { #operating-system-requirements }

GPUStack は、**AMD64** および **ARM64** アーキテクチャの主要な最新 Linux ディストリビューションに対応しています。

!!! note

    - PyPI 経由での直接インストールには対応していません。互換性を確保するため、提供されている Docker イメージを使用してください。
    - ノード間の状態同期を一貫させるため、Network Time Protocol（NTP）パッケージが必要です。

## データベースの要件 { #database-requirements }

GPUStack サーバーは状態を SQL データベースに保存します。サーバーのコンテナーイメージには組み込み PostgreSQL が含まれ、設定なしでそのまま動作します。

`--database-url` 引数（または `GPUSTACK_DATABASE_URL` 環境変数）で外部データベースも使用できます。次のデータベースに対応しています。

| データベース | 検証済みバージョン | データベース URL の形式 |
| ---------- | --------------------- | ------------------------------------------------ |
| PostgreSQL | `13.0+`               | `postgresql://username:password@host:port/dbname` |
| MySQL      | `8.0.36+`             | `mysql://username:password@host:port/dbname`      |
| openGauss  | `v6.0.5`, `v7.0.0-RC3` | `postgresql://username:password@host:port/dbname` |
| OceanBase  | `CE-v4.3.5`           | `mysql://username:password@host:port/dbname`      |

!!! note

    - openGauss は PostgreSQL、OceanBase は MySQL と互換性があるため、URL スキームにはそれぞれ `postgresql://` と `mysql://` を使用します。
    - openGauss を使用する場合、デフォルトの `sha256` 専用パスワード形式（`password_encryption_type = 2`）はサポートされていません。データベースロールを作成または更新する前に、`gs_guc reload` を使用して `password_encryption_type = 1`（推奨）または `0` を設定し（例：`gs_guc reload -D <data_dir> -c "password_encryption_type = 1"`、クラスターの場合は `-N all -I all`。セッション内の `SET` は使用できません）、ロールを作成するか `ALTER USER` で既存ロールのパスワードを再設定してください。
    - Kubernetes（Helm）で空の OceanBase データベースへ初めてインストールする場合、初期マイグレーションがデフォルトの 300 秒のサーバー `startupProbe` 上限を超えることがあります。初回インストール時は `--set server.startupProbe.failureThreshold=90`（15 分）を設定してください。

設定例は、[外部データベースの使用](installation.md#using-an-external-database)をご覧ください。

## アクセラレーターランタイムの要件 { #accelerator-runtime-requirements }

GPUStack は、推論バックエンド用に次の汎用アクセラレーターに対応しています。

- [x] NVIDIA GPU
- [x] AMD GPU
- [x] Ascend NPU
- [x] Hygon DCU
- [x] T-Head PPU
- [x] MetaX GPU
- [x] MThreads GPU（実験的）
- [x] Iluvatar GPU（実験的）
- [x] Cambricon MLU（実験的）
- [x] Intel GPU（実験的）
- [x] Denglin GPU（実験的）

GPUStack を実行する前に、必要なドライバーとツールキットがすべてインストールされていることを確認してください。

### NVIDIA GPU { #nvidia-gpu }

#### 要件 { #requirements }

- NVIDIA CUDA 12.8 以降に対応する [NVIDIA GPU ドライバー](https://www.nvidia.com/en-us/drivers/)。
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit)

!!! note "Kubernetes の GPU ノード"

    Kubernetes ノードの GPU を使用する場合は、上記のとおり各ノードにドライバーとツールキットをインストールするか、[NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html) で管理します。NVIDIA GPU Operator がすでにインストールされている場合は、GPUStack のデバイス管理と競合する device plugin、GPU Feature Discovery、Node Feature Discovery、MIG Manager、CDI コンポーネントを無効にします。詳細は[ベンダー別の前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#nvidia)をご覧ください。

次のコマンドで確認します。

```bash
sudo nvidia-smi

# If using Docker
sudo docker info 2>/dev/null | grep -q "nvidia" \
    && echo "NVIDIA Container Toolkit OK" \
    || (echo "NVIDIA Container Toolkit not configured"; exit 1)
```

#### 対応推論バックエンド { #supported-inference-backends }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] [VoxBox](https://github.com/gpustack/vox-box)
- [x] カスタム

### AMD GPU { #amd-gpu }

#### 要件 { #requirements_1 }

- AMD ROCm 7.0 以降に対応する [AMD GPU ドライバー](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)。
- [AMD Container Runtime](https://instinct.docs.amd.com/projects/container-toolkit/en/latest/container-runtime/overview.html)

!!! note "Kubernetes の GPU ノード"

    Kubernetes ノードの GPU を使用する場合は、上記のとおり各ノードにドライバーをインストールするか、[AMD GPU Operator](https://instinct.docs.amd.com/projects/gpu-operator/en/latest/index.html) で管理します。AMD GPU Operator がすでにインストールされている場合は、GPUStack のデバイス管理と競合する device plugin、node labeller、同梱の Node Feature Discovery、Kernel Module Management コンポーネントを無効にします。詳細は[ベンダー別の前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#amd)をご覧ください。

次のコマンドで確認します。

```bash
sudo amd-smi static

# If using Docker
sudo docker info 2>/dev/null | grep -q "amd" \
    && echo "AMD Container Toolkit OK" \
    || (echo "AMD Container Toolkit not configured"; exit 1)
```

#### 対応推論バックエンド { #supported-inference-backends_1 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)（gfx9 シリーズの GPU が必要）
- [x] カスタム

### Ascend NPU { #ascend-npu }

#### 要件 { #requirements_2 }

- [Ascend NPU ドライバー](https://www.hiascend.com/hardware/firmware-drivers/community)
- [Ascend Docker Runtime](https://www.hiascend.com/document/detail/zh/mindcluster/730/clustersched/dlug/dlug_installation_017.html)

次のコマンドで確認します。

```bash
sudo npu-smi info

# If using Docker
sudo docker info 2>/dev/null | grep -q "ascend" \
    && echo "Ascend Container Toolkit OK" \
    || (echo "Ascend Container Toolkit not configured"; exit 1)
```

!!! note "Ascend ランタイムでワーカーを起動する"

    Docker を使用する場合は、ワーカーの追加画面に表示されるコマンドのとおり、`--runtime ascend` を付けてワーカーを起動してください。推論コンテナはワーカーのランタイムを引き継ぎ、`npu-smi` などのホストのツールはこのランタイムがコンテナに提供します。

#### 対応デバイス { #supported-devices }

- [x] Ascend NPU 910C シリーズ
- [x] Ascend NPU 910B シリーズ（910B1～910B4）
- [x] Ascend NPU 310P3

#### 対応推論バックエンド { #supported-inference-backends_2 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] [MindIE](https://www.hiascend.com/document/detail/zh/mindie/21RC2/index/index.html)
- [x] カスタム

### Hygon DCU { #hygon-dcu }

#### 要件 { #requirements_3 }

- [Hygon DCU ドライバー](https://developer.sourcefind.cn/tool/)
- [Hygon DTK ツールキット](https://developer.sourcefind.cn/tool/)

!!! note "Kubernetes の GPU ノード"

    Kubernetes ノードの DCU を使用する場合は、上記のとおり各ノードにドライバーとツールキットをインストールするか、[Hygon DCU Operator](https://developer.sourcefind.cn/document/7541efc4-54b1-11f1-8265-0242ac150003) で管理します。Hygon DCU Operator がすでにインストールされている場合は、GPUStack のデバイス管理と競合する device plugin と node labeller コンポーネントを無効にします。詳細は[ベンダー別の前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#hygon)をご覧ください。

次のコマンドで確認します。

```bash
sudo hy-smi
```

#### 対応デバイス { #supported-devices_1 }

- [x] Hygon DCU

#### 対応推論バックエンド { #supported-inference-backends_3 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] カスタム

### T-Head PPU { #t-head-ppu }

#### 要件 { #requirements_8 }

- T-Head PPU ドライバー
- T-Head PPU SDK

次のコマンドで確認します。

```bash
sudo ppu-smi
```

#### 対応推論バックエンド { #supported-inference-backends_8 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] カスタム

### MetaX GPU { #metax-gpu }

#### 要件 { #requirements_4 }

- [MetaX GPU ドライバー](https://developer.metax-tech.com/softnova/download?package_kind=Driver)
- [MetaX MACA SDK](https://developer.metax-tech.com/softnova/download?package_kind=SDK)

!!! note "Kubernetes の GPU ノード"

    Kubernetes ノードの GPU を使用する場合は、上記のとおり各ノードにドライバーと SDK をインストールするか、[MetaX GPU Operator](https://developer.metax-tech.com/api/client/document/preview/1411/k8s/00_overview.html) で管理します。MetaX GPU Operator の device plugin は無効化できません。Operator がすでにある場合は、ノード上のドライバーと SDK を残してアンインストールしてから、ノードを GPUStack に追加してください。詳細は[ベンダー別の前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#metax)をご覧ください。

次のコマンドで確認します。

```bash
sudo mx-smi
```

#### 対応推論バックエンド { #supported-inference-backends_4 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] カスタム

### MThreads GPU { #mthreads-gpu }

#### 要件 { #requirements_5 }

- [MThreads GPU ドライバー](https://docs.mthreads.com/)
- [MThreads Container Toolkit](https://developer.mthreads.com/sdk/download/CloudNative)

!!! note "Kubernetes の GPU ノード"

    Kubernetes ノードの GPU を使用する場合は、上記のとおり各ノードにドライバーとツールキットをインストールするか、[MT GPU Operator](https://docs.mthreads.com/cloud-native/cloud-native-doc-online/introduction/) で管理します。MT GPU Operator の device plugin はデフォルトの `full` モードでは無効化できません。すでにインストールされている場合は、device plugin のない `core` モードに切り替えるか、ノード上のドライバーとツールキットを残してアンインストールしてから、ノードを GPUStack に追加してください。詳細は[ベンダー別の前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#moore-threads)をご覧ください。

次のコマンドで確認します。

```bash
sudo mthreads-gmi

# If using Docker
sudo docker info 2>/dev/null | grep -q "mthreads" \
    && echo "MThreads Container Toolkit OK" \
    || (echo "MThreads Container Toolkit not configured"; exit 1)
```

#### 対応推論バックエンド { #supported-inference-backends_5 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] [SGLang](https://github.com/sgl-project/sglang)
- [x] カスタム

### Iluvatar GPU { #iluvatar-gpu }

#### 要件 { #requirements_6 }

- [Iluvatar GPU ドライバー](https://support.iluvatar.com/#/login)
- [Iluvatar Container Toolkit](https://github.com/Deep-Spark/ix-container-toolkit)

!!! note "Kubernetes の GPU ノード"

    Kubernetes ノードの GPU を使用する場合は、上記のとおり各ノードにドライバーとツールキットをインストールするか、[ix-GPU-Operator](https://developer.iluvatar.com/docs/generaldocs_ix_gpu_operator) で管理します。ix-GPU-Operator がすでにインストールされている場合は、GPUStack のデバイス管理と競合する device plugin と feature discovery コンポーネントを無効にします。詳細は[ベンダー別の前提条件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#iluvatar)をご覧ください。

次のコマンドで確認します。

```bash
sudo ixsmi

# If using Docker
sudo docker info 2>/dev/null | grep -q "iluvatar" \
    && echo "Iluvatar Container Toolkit OK" \
    || (echo "Iluvatar Container Toolkit not configured"; exit 1)
```

#### 対応推論バックエンド { #supported-inference-backends_6 }

- [x] [vLLM](https://github.com/vllm-project/vllm)
- [x] カスタム

### Cambricon MLU { #cambricon-mlu }

#### 要件 { #requirements_7 }

- Cambricon MLU ドライバー
- Cambricon NeuWare ツールキット

次のコマンドで確認します。

```bash
sudo cnmon
```

#### 対応推論バックエンド { #supported-inference-backends_7 }

- [x] カスタム

### Intel GPU { #intel-gpu }

Intel Arc Pro B60（Battlemage）上の Docker および Kubernetes デプロイメントで検証済みです。

#### 要件 { #requirements_9 }

- `/dev/dri/card*` と `/dev/dri/renderD*` を公開する [Intel GPU カーネルドライバー](https://dgpu-docs.intel.com/driver/installation.html)（`i915` または `xe`）。
- **Docker**：[CDI](https://docs.docker.com/reference/cli/dockerd/#enable-cdi-devices) が有効な Docker（Docker < 28 では `/etc/docker/daemon.json` に `"features": {"cdi": true}` を設定）。Intel はコンテナランタイムを提供しないため、デバイスは CDI（`intel.com/gpu`）経由で注入されます。`-e GPUSTACK_RUNTIME_DOCKER_RESOURCE_INJECTION_POLICY=CDI` を渡し、CDI 仕様ディレクトリをワーカーコンテナにバインドマウントしてください（デフォルト `/var/run/cdi:/var/run/cdi`）。ワーカーは Intel の `intel-cdi-specs-generator` と同じ命名規則（`0000-2b-00-0-0xe211`）でデバイスを命名し、同じファイル名（`intel.com-gpu.yaml`）を書き出すため、競合せず互いに置き換わります。
- **Kubernetes**：コンテナ `RuntimeClass` は不要です。ワーカーはクラス指定の NFD `NodeFeatureRule`（`feature.node.kubernetes.io/pci-03_8086.present=true`）によって Intel GPU ノードにスケジュールされます。すでに Intel 独自の NFD ラベル（例：`intel.feature.node.kubernetes.io/gpu=true`）を公開しているクラスターでは、`worker.intel.nodeSelector` でワーカーを固定できます。

!!! note "Kubernetes の分離"

    デフォルトでは `worker.intel.injectionPolicy` は空で、ランタイムの `Auto` に委任されます。クラスターのオペレーターが Intel カードを管理している場合（v0.13.0+）はデバイスプラグイン（`KDP`）経由でカードを注入し、それ以外の場合は `Env` にフォールバックします。`Env` モードではモデル Pod は特権モードで動作し、`ZE_AFFINITY_MASK` と `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1` でカードを選択するため、Kubernetes スケジューラーは Pod がどのカードを使用しているかを把握しません。デバイスプラグインや DRA 経由でカードを要求するワークロードと共有しないでください。動作を上書きする場合は `worker.intel.injectionPolicy` を `Auto`、`KDP`、または `Env` に明示的に設定します。

Level Zero ローダーと Intel GPU ユーザーモードドライバーは GPUStack ワーカーイメージに同梱されているため、デバイス検出のためにホストにユーザー空間ドライバーをインストールする必要はありません。推論バックエンドイメージにはそれぞれ独自のコピーが含まれています。

次のコマンドで確認します。

```bash
ls /dev/dri/card* /dev/dri/renderD*
```

!!! note "`--privileged` なしでワーカーを実行する"

    カードの UUID を指定して CDI 経由でデバイスを渡し、ワーカーがメモリ使用量と使用率を読み取れるように `PERFMON` ケイパビリティを追加します。

    ```bash
    docker run ... \
        --device intel.com/gpu=<uuid> \
        --cap-add PERFMON \
        ...
    ```

    `PERFMON`（または `CAP_SYS_ADMIN`）がない場合、Xe ドライバーは使用中 VRAM とエンジン稼働状況を隠すため、すべてのカードが完全に空きとして報告され、使用率は利用不可となり、ワーカーは警告ログを出力します。使用率と消費電力は、プラットフォームがエンジンおよび電力カウンターを公開していることにも依存するため、一部の仮想マシンでは取得できません。ワーカーは割り当てられたカードのみを一覧表示するため、管理対象とするカードをすべて渡してください。

!!! note "代わりにホストの Level Zero ライブラリをマウントする"

    ホストのライブラリをマウントして同梱ライブラリを置き換える場合、動的リンカー（`ldconfig` または `LD_LIBRARY_PATH`）が `libze_loader.so.1` を見つけられる必要があります。古すぎるディストリビューションのパッケージ（例：Ubuntu 24.04 の `libze-intel-gpu1` 23.43）は Battlemage GPU を初期化できません。Intel の [compute-runtime](https://github.com/intel/compute-runtime/releases) リリースのパッケージを使用してください。

#### 対応推論バックエンド { #supported-inference-backends_9 }

- [x] [vLLM](https://github.com/vllm-project/vllm)（カスタムイメージが必要。組み込みランナーイメージは未提供）
- [x] カスタム

### Denglin GPU { #denglin-gpu }

#### 要件 { #requirements_10 }

- DL-SMI（`dlsmi`）と DLML（`libdlml.so`）を含む Denglin ホストドライバースイート。
- Denglin コンテナランタイム（DLRT）。Docker または containerd に OCI ランタイム `dlrt` として登録します。
- **Docker**：`--runtime dlrt` を指定してワーカーを起動します。GPUStack ワーカーイメージは `DENGLIN_DEVICES=all` を宣言しており、DLRT が検出用に DLML とすべてのデバイスを注入できます。モデルコンテナには認可されたデバイスのみが割り当てられます。
- **Kubernetes**：各 Denglin ノードの containerd に `dlrt` ハンドラーを登録します。GPUStack Operator は `dlrt` RuntimeClass を公開し、`worker.gpuVendors` に `denglin` が含まれる場合、ワーカー DaemonSet がそれを使用します。セットアップと競合の確認については、[Denglin ベンダー要件](https://docs.gpustack.ai/gpustack-operator/main/docs/getting-started/vendor-prerequisites/#denglin)を参照してください。

ホストドライバーと DLRT はベンダー提供の前提コンポーネントであり、GPUStack には同梱されていません。

次のコマンドでホストドライバーと Docker ランタイムを確認します。

```bash
sudo dlsmi

sudo docker info 2>/dev/null | grep -q "dlrt" \
    && echo "Denglin Container Runtime OK" \
    || (echo "Denglin Container Runtime not configured"; exit 1)
```

Kubernetes では、RuntimeClass が存在することを確認します。

```bash
kubectl get runtimeclass dlrt
```

#### 対応推論バックエンド { #supported-inference-backends_10 }

- [x] [vLLM](https://github.com/vllm-project/vllm)（Denglin カスタムイメージが必要。組み込みランナーイメージは未提供）
- [x] カスタム

## ネットワークの要件 { #networking-requirements }

### 接続要件 { #connectivity-requirements }

GPUStack が正常に動作するには、次のネットワーク接続が必要です。

**サーバーからワーカー：** 推論リクエストをプロキシするため、サーバーからワーカーへの接続が必要です。

**ワーカーからサーバー：** 登録と状態更新を送信するため、ワーカーからサーバーへの接続が必要です。

**ワーカー間：** 複数ワーカーにまたがる分散推論で必要です。

### ポート要件 { #port-requirements }

GPUStack は通信に次のポートを使用します。

#### サーバーのポート { #server-ports }

| ポート | 説明 |
| --------- | ------------------------------------------------------------ |
| TCP 80    | GPUStack UI と API エンドポイントのデフォルトポート |
| TCP 443   | GPUStack UI と API エンドポイントのデフォルトポート（TLS 有効時） |
| TCP 10161 | サーバーメトリクスのエンドポイントのデフォルトポート |
| TCP 30080 | GPUStack サーバー内部 API のデフォルトポート |
| TCP 30082 | Worker のトレース受信用の内部ポートです。外部には公開しないでください。 |
| TCP 5432  | 組み込み Postgres データベースのデフォルトポート |

#### ワーカーのポート { #worker-ports }

| ポート | 説明 |
| --------------- | -------------------------------------------------------------- |
| TCP 10150       | GPUStack ワーカーのデフォルトポート |
| TCP 10151       | ワーカーメトリクスのエンドポイントのデフォルトポート |
| TCP 40000-40063 | 推論サービスのポート範囲 |
| TCP 41000-41999 | Ray サービスのポート範囲（vLLM 分散デプロイで使用） |

##### Ray を使用した分散 vLLM のポート { #distributed-vllm-with-ray-ports }

分散 vLLM を使用する場合、GPUStack は上記の Ray サービス用ポート範囲を解析し、
次の順序で割り当てます。

1. GCS サーバーポート（範囲の最初のポート）
2. Client Server ポート（互換性のために予約、現在は未使用。https://github.com/gpustack/gpustack/issues/4171 を参照）
3. Dashboard ポート
4. Dashboard gRPC ポート（Ray 2.45.0 以降は未使用、後方互換性のために維持）
5. Dashboard agent gRPC ポート
6. Dashboard agent 待受ポート
7. メトリクスエクスポート用ポート
8. Node Manager ポート
9. Object Manager ポート
10. Raylet runtime env agent ポート
11. ワーカー用の最小ポート番号
12. ワーカー用の最大ポート番号（範囲の最後のポート）

Ray のポートの詳細は、[Ray ドキュメント](https://docs.ray.io/en/latest/ray-core/configure.html#ports-configurations)をご覧ください。

#### 組み込みゲートウェイのポート { #embedded-gateway-ports }

サーバーとワーカーの組み込みゲートウェイは、内部通信に次のポートを使用します。

| ポート | ホスト | 説明 |
| --------- | --------- | ---------------------------------------------------- |
| TCP 18443 | 127.0.0.1 | ファイルベースの APIServer が HTTPS で配信するポート |
| TCP 15000 | 127.0.0.1 | Envoy ゲートウェイの管理ポート |
| TCP 15021 | 0.0.0.0   | Envoy ゲートウェイのヘルスチェックポート |
| TCP 15090 | 0.0.0.0   | Envoy ゲートウェイのメトリクスポート |
| TCP 9876  | 127.0.0.1 | Pilot-discovery のイントロスペクションポート |
| TCP 15010 | 127.0.0.1 | Pilot-discovery が HTTP/gRPC で XDS を配信するポート |
| TCP 15012 | 127.0.0.1 | Pilot-discovery がセキュア gRPC で XDS を配信するポート |
| TCP 15020 | 0.0.0.0   | Pilot-agent のメトリクスポート |
| TCP 8888  | 127.0.0.1 | Controller が HTTP で XDS を配信するポート |
| TCP 15051 | 127.0.0.1 | Controller が gRPC で XDS を配信するポート |
