<br>

<p align="center">
    <img alt="GPUStack" src="https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/gpustack-logo.png" width="300px"/>
</p>
<br>

<p align="center">
    <a href="https://docs.gpustack.ai" target="_blank">
        <img alt="Documentation" src="https://img.shields.io/badge/ドキュメント-GPUStack-blue?logo=readthedocs&logoColor=white"></a>
    <a href="https://github.com/gpustack/gpustack/blob/main/LICENSE" target="_blank">
        <img alt="License" src="https://img.shields.io/github/license/gpustack/gpustack?logo=github&logoColor=white&label=License&color=blue"></a>
    <a href="https://discord.gg/VXYJzuaqwD" target="_blank">
        <img alt="Discord" src="https://img.shields.io/badge/Discord-GPUStack-blue?logo=discord&logoColor=white"></a>
    <a href="https://twitter.com/intent/follow?screen_name=gpustack_ai" target="_blank">
        <img alt="Follow on X(Twitter)" src="https://img.shields.io/twitter/follow/gpustack_ai?logo=X"></a>
</p>
<br>

<p align="center">
  <a href="https://github.com/gpustack/gpustack/blob/main/README.md">English</a> |
  <a href="https://github.com/gpustack/gpustack/blob/main/README_CN.md">简体中文</a> |
  <a href="https://github.com/gpustack/gpustack/blob/main/README_JP.md">日本語</a>
</p>

<br>

## 概要

GPUStackは、AIモデルサービングとGPUインスタンスプロビジョニングのためのオープンソースのGPUクラスタマネージャーです。推論エンジン（vLLM、SGLang、TensorRT-LLM、またはカスタムエンジン）を構成・オーケストレーションし、オンデマンドでSSHアクセス可能なGPUインスタンスを起動できます。主な機能は以下の通りです：

- **マルチクラスタGPU管理。** オンプレミスサーバー、Kubernetesクラスタ、クラウドプロバイダにわたるGPUクラスタを管理します。モデルデプロイメントとGPUインスタンス向けのGPU分割をサポートし、VRAMと計算リソースの配分を設定できます。
- **プラグ可能な推論エンジン。** vLLM、SGLang、TensorRT-LLMなどの高性能推論エンジンを自動的に設定します。必要に応じてカスタム推論エンジンを追加することもできます。
- **Day 0モデルサポート。** GPUStackのプラグ可能なエンジンアーキテクチャにより、新しいモデルがリリースされた当日にデプロイできます。
- **パフォーマンス最適化設定。** 低レイテンシまたは高スループット向けの事前調整済みモードを提供します。Prefill/Decode分離をサポートし、各段階のレプリカとリソースを個別に設定できます。プラットフォームが共有KVキャッシュを一元管理し、互換性のあるデプロイメントやレプリカ間でプレフィックスキャッシュを再利用できます。L2ストレージによる容量拡張とノード間での再利用に加え、EAGLE3、MTP、N-gramなどの投機的デコード手法の組み込みサポートも提供します。
- **組み込みベンチマーク。** Auto Tune が同時実行数やリクエストレートを自動的に変化させ、ピークスループット、またはサービスレベル目標（SLO）を満たす最大同時実行数を探索します。
- **GPUインスタンス。** オンデマンドでSSHアクセス可能なGPUインスタンスを起動し、開発、ファインチューニング、対話的なワークロードに対応します。
- **エンタープライズグレードの運用。** 自動化された障害回復、負荷分散、監視、認証、およびアクセス制御のサポートを提供します。

## アーキテクチャ

GPUStackは、開発チーム、IT組織、およびサービスプロバイダーが大規模なモデルサービスを提供できるようにします。LLM、音声、画像、ビデオモデル向けの業界標準APIをサポートしています。このプラットフォームには、組み込みのユーザー認証とアクセス制御、GPUパフォーマンスと使用率のリアルタイム監視、トークン使用量とAPIリクエストレートの詳細なメータリングが含まれています。

以下の図は、単一のGPUStackサーバーがオンプレミスとクラウド環境の両方にまたがる複数のGPUクラスタをどのように管理できるかを示しています。GPUStackスケジューラは、リソース使用率を最大化するためにGPUを割り当て、最適なパフォーマンスを得るために適切な推論エンジンを選択します。管理者は、統合されたGrafanaおよびPrometheusダッシュボードを通じて、システムの健全性とメトリクスに関する完全な可視性も得ます。

![gpustack-v2-architecture](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/gpustack-v2-architecture.png)

## クラスタの全体像を一目で把握

[GPUStack Enterprise](https://gpustack.ai/enterprise/)のGPUクラスタトポロジービューは、クラスタ全体のライブな鳥瞰図を提供します。すべてのワーカー、GPU、モデルデプロイメントを一箇所で確認でき、使用率、割り当て状況、健全性ステータスをリアルタイムに表示します。

![gpustack-cluster-topology](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/cluster-topology.png)

## 最適化された推論パフォーマンス

GPUStackの自動化されたエンジン選択とパラメータ最適化により、すぐに使える強力な推論パフォーマンスを提供します。以下の図は、デフォルトのvLLM設定と比較したスループットの向上を示しています：

![h200-throughput-comparison](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/h200-throughput-comparison.png)

詳細なベンチマーク方法と結果については、[推論パフォーマンスラボ](https://docs.gpustack.ai/latest/performance-lab/overview/)をご覧ください。

GPUStack の組み込みベンチマークで、デプロイメントが処理できる負荷を把握できます。**Auto Tune** が負荷を適応的に調整し、ピークスループット、またはサービスレベル目標（SLO）を満たす最大同時実行数を自動的に探索します。詳細なスループットとレイテンシのグラフがキャパシティプランニングを支援します。

![gpustack-benchmark](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/benchmark.png)

## サポートされているアクセラレータ

GPUStack は AI 推論用の幅広いアクセラレータをサポートしています：

- **NVIDIA GPU**
- **AMD GPU**
- **Ascend NPU**
- **Hygon DCU**
- **T-Head PPU**
- **MetaX GPU**
- **MThreads GPU**
- **Iluvatar GPU**
- **Cambricon MLU**
- **Intel GPU**
- **Denglin GPU**

詳細な要件とセットアップ手順については、[インストール要件](https://docs.gpustack.ai/latest/installation/requirements/)ドキュメントを参照してください。

## クイックスタート

### 前提条件

1.  少なくとも1つの NVIDIA GPU を搭載したノード。他の GPU タイプについては、GPUStack UI で worker を追加する際のガイドラインを参照するか、詳細については[インストールドキュメント](https://docs.gpustack.ai/latest/installation/requirements/)を参照してください。
2.  worker ノードに NVIDIA ドライバー、[Docker](https://docs.docker.com/engine/install/)、[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) がインストールされていることを確認してください。
3.  （オプション）GPUStack server をホストするための CPU ノード。GPUStack server は GPU を必要とせず、CPU のみのマシンで実行できます。[Docker](https://docs.docker.com/engine/install/) がインストールされている必要があります。Docker Desktop（Windows および macOS 用）もサポートされています。専用の CPU ノードがない場合は、GPU worker ノードと同じマシンに GPUStack server をインストールできます。
4.  GPUStack worker ノードは Linux のみをサポートしています。Windows を使用する場合は、WSL2 の使用を検討し、Docker Desktop の使用は避けてください。macOS は GPUStack worker ノードとしてサポートされていません。

### GPUStack のインストール

以下のコマンドを実行して、Docker を使用して GPUStack server をインストールし起動します：

```bash
sudo docker run -d --name gpustack \
    --restart unless-stopped \
    --stop-timeout 60 \
    -p 80:80 \
    --volume gpustack-data:/var/lib/gpustack \
    gpustack/gpustack
```

<details>
<summary>Quay ミラーからのインストール</summary>

中国本土から Docker Hub に接続できない場合やダウンロードが遅い場合は、[南京大学の Quay ミラー](https://sci.nju.edu.cn/9e/05/c30384a564741/page.htm)からサーバーイメージを取得できます。

```bash
sudo docker run -d --name gpustack \
    --restart unless-stopped \
    --stop-timeout 60 \
    -p 80:80 \
    --volume gpustack-data:/var/lib/gpustack \
    quay.nju.edu.cn/gpustack/gpustack
```

以降、GPUStack はデフォルトのイメージを取得する際に、Docker Hub、`quay.nju.edu.cn`、`quay.io` の順に接続を確認します。最初に接続できたレジストリを 1 時間キャッシュします。イメージのダウンロードに失敗しても、レジストリの再選択は行いません。Quay に直接接続する場合は、コマンドのホスト名を `quay.io` に変更し、イメージ名の後に `--system-default-container-registry quay.io` を追加します。
</details>

GPUStack の起動ログを確認します：

```bash
sudo docker logs -f gpustack
```

GPUStack が起動したら、以下のコマンドを実行してデフォルトの管理者パスワードを取得します：

```bash
sudo docker exec gpustack cat /var/lib/gpustack/initial_admin_password
```

ブラウザを開き、`http://あなたのホストIP` にアクセスして GPUStack UI にアクセスします。デフォルトのユーザー名 `admin` と上記で取得したパスワードを使用してログインします。

### GPU クラスターのセットアップ

1.  GPUStack UI で、`Clusters` ページに移動します。
2.  `Add Cluster` ボタンをクリックします。
3.  クラスタープロバイダーとして `Docker` を選択します。
4.  新しいクラスターの `Name` と `Description` フィールドに入力し、`Save` ボタンをクリックします。
5.  UI のガイドラインに従って新しい worker ノードを設定します。worker ノードを GPUStack server に接続するには、worker ノードで Docker コマンドを実行する必要があります。コマンドは以下のようになります：
    ```bash
    sudo docker run -d --name gpustack-worker \
          --restart=unless-stopped \
          --privileged \
          --network=host \
          --volume /var/run/docker.sock:/var/run/docker.sock \
          --volume gpustack-data:/var/lib/gpustack \
          --runtime nvidia \
          gpustack/gpustack \
          --server-url http://your_gpustack_server_url \
          --token your_worker_token \
          --advertise-address 192.168.1.2
    ```
6.  worker ノードでこのコマンドを実行して GPUStack server に接続します。
7.  worker ノードが正常に接続されると、GPUStack UI の `Workers` ページに表示されます。

### モデルのデプロイ

1. GPUStack UIの`Catalog`ページに移動します。

2. 利用可能なモデルのリストから`Qwen3.5-0.8B`モデルを選択します。

![カタログからqwen3をデプロイ](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/quick-start/quick-start-qwen3.png)

3. デプロイ互換性チェックが通過した後、`Save`ボタンをクリックしてモデルをデプロイします。

4. GPUStackはモデルファイルのダウンロードとモデルのデプロイを開始します。デプロイステータスが`Running`と表示されたら、モデルは正常にデプロイされています。

![モデルが実行中](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/quick-start/model-running.png)

5. ナビゲーションメニューで`Playground - Chat`をクリックし、右上の`Model`ドロップダウンからモデル`qwen3.5-0.8b`が選択されていることを確認します。これでUIプレイグラウンドでモデルとチャットできるようになります。

![クイックチャット](https://raw.githubusercontent.com/gpustack/gpustack/main/docs/assets/quick-start/quick-chat.png)

### API経由でモデルを使用

1. `Access Control` > `API Keys`ページに移動し、`New API Key`ボタンをクリックします。

2. `Name`を入力し、`Save`ボタンをクリックします。

3. 生成されたAPIキーをコピーし、安全な場所に保存します。このキーは作成時に一度しか確認できないことに注意してください。

4. これで、このAPIキーを使用して、GPUStackが提供するOpenAI互換のAPIエンドポイントにアクセスできます。例えば、以下のようにcurlを使用します：

```bash
# `your_api_key` と `your_gpustack_server_url` を
# 実際のAPIキーとGPUStackサーバーのURLに置き換えてください。
export GPUSTACK_API_KEY=your_api_key
curl http://your_gpustack_server_url/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -d '{
    "model": "qwen3.5-0.8b",
    "messages": [
      {
        "role": "system",
        "content": "あなたは役立つアシスタントです。"
      },
      {
        "role": "user",
        "content": "ジョークを教えてください。"
      }
    ],
    "stream": true
  }'
```

## ドキュメント

完全なドキュメントについては、[公式ドキュメントサイト](https://docs.gpustack.ai)を参照してください。

## ビルド

1. [Docker](https://docs.docker.com/engine/install/) をインストールします。

2. `make package` を実行します。

## コミュニティに参加

問題がある場合、または提案がある場合は、お気軽に私たちの[コミュニティ](https://discord.gg/VXYJzuaqwD)に参加してサポートを受けてください。

## 貢献

GPUStackへの貢献に興味がある場合は、[貢献ガイド](https://github.com/gpustack/gpustack/blob/main/docs/contributing.md)をお読みください。

モデルの対応ハードウェアを追加するには、[デプロイレシピの貢献ガイド](https://github.com/gpustack/gpustack/blob/main/recipes/CONTRIBUTING.md)をご覧ください。

GPUStack に貢献してくださったすべての皆様に感謝します！

<a href="https://github.com/gpustack/gpustack/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=gpustack/gpustack" alt="GPUStack の貢献者" />
</a>

## ライセンス

Copyright (c) 2024-2026 The GPUStack authors

Apache License, Version 2.0（「ライセンス」）に基づいてライセンスされます。
ライセンスに準拠しない限り、このファイルを使用することはできません。
ライセンスのコピーは[LICENSE](https://github.com/gpustack/gpustack/blob/main/LICENSE)ファイルで入手できます。

適用される法律で要求されない限り、または書面で合意されない限り、本ライセンスに基づいて配布されるソフトウェアは、明示黙示を問わず、いかなる保証も条件もなしに「現状のまま」配布されます。
ライセンスの権利と制限を規定する特定の言語については、ライセンスを参照してください。
