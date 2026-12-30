---
translation_status: translated
---

# Fluence を使った GPU クラスターの追加 { #adding-a-gpu-cluster-using-fluence }

クラスターの作成時に、GPUStack は [Fluence](https://fluence.ai) GPU クラウドを使ってワーカーを作成し、GPUStack クラスターに追加できます。ワーカーは Fluence の GPU VM で、カタログのオファーから時間単位でレンタルされます。

## 事前準備 { #preparation }

`gpu:read` と `gpu:write` のスコープを持つ Fluence の API キーが必要です。GPUStack はキーを `X-API-KEY` ヘッダーで送信し、ログには記録しません。

GPUStack サーバーを起動するときは、`--server-external-url` パラメーターを指定します。Fluence の VM は、このアドレスを通じてサーバーに登録し、トンネルを維持するため、VM から到達可能である必要があります。サーバーがプロキシの背後で動作している場合は、ここにプロキシのアドレスを設定します。

## Fluence クラスターの作成 { #create-fluence-cluster }

### クラウド認証情報の作成 { #create-cloud-credential }

`Cloud Credentials` ページで `Fluence` のクラウド認証情報を作成します。入力が必要なのは `API Key` だけです。

### クラウド認証情報を使ったクラスターの作成 { #create-cluster-with-cloud-credential }

クラスター作成ページで `Cloud Provider` に `Fluence` を選択し、名前を入力して、作成したクラウド認証情報を選択し、`GPUStack Server URL` を設定します。Fluence にはリージョンの選択がありません。場所は、ワーカープールで選ぶオファーに含まれています。

### ワーカープールの作成 { #create-worker-pool }

必要に応じて `Name`、`Replicas`、`Batch Size` を入力します。

`Instance Type` は Fluence のオファー ID です。オファーは公開カタログのエンドポイントで一覧でき、API キーは不要です。

```bash
curl "https://api.fluence.dev/v3/gpu/offers?workload=vm"
```

各オファーには、GPU モデルと数、場所、時間単価、起動できる OS イメージが表示されます。`capabilities.startupScript` が `true` のオファーを選んでください。GPUStack は起動スクリプトでワーカーを開始するため、起動スクリプトのないオファーは、何かをレンタルする前に拒否されます。

`OS Image` は、そのオファーの `osImages` のいずれかです。空にすると、そのオファーのデフォルトが使われます。GPUStack はこれを、CUDA と Docker を含む Ubuntu イメージとみなします。

ワーカーのセットアップは `apt` でインストールするため、使えるのは Ubuntu と Debian のイメージだけです。それ以外 (たとえば AlmaLinux) は、何かをレンタルする前に GPUStack が拒否します。イメージに最初から含まれているものによって、初回起動の動作が決まります。

| イメージ名に含まれる文字列 | 初回起動 |
| --- | --- |
| `cuda` | イメージに含まれる NVIDIA ドライバーを使い、Docker が NVIDIA ランタイムを使うように設定します。 |
| `cuda` を含まない (たとえば `debian-12`) | NVIDIA ドライバーとツールキットをインストールしてから再起動するため、数分余計にかかります。 |

どのイメージでも、すでに含まれている Docker はそのまま使います。Docker がない場合にのみ、GPUStack は `docker.io` をインストールします。

ラベルはインスタンスごとに最大 16 個まで使えます。ボリュームはまだサポートされていません。

設定が済んだら `Save` をクリックします。

## ワーカーのプロビジョニング待ち { #waiting-for-workers-to-be-provisioned }

クラスターを保存したら、`Workers` ページで Fluence ワーカーのプロビジョニングの進行状況を確認します。処理はいくつかのステップで進みます。

1. SSH キーを生成します。Fluence は作成リクエストで公開鍵をそのまま受け取るため、プロバイダーには何も登録されません。
2. インスタンスを作成します。作成は非同期です。Fluence がリクエストを受け付けると、インスタンスは `pending`、`provisioning` を経て `running` になります。
3. インスタンスの起動を待ちます。
4. 接続情報が割り当てられるのを待ちます。
5. ワーカーは `Initialized` 状態になり、ワーカーコンテナーが起動してサーバーに接続するのを待ちます。

ワーカーが `Ready` 状態になれば、モデルをデプロイできます。

Fluence は初回起動時に、プレーンなスクリプト (`#!` で始まるもの) を root として 1 回だけ実行します。そのため、起動スクリプトはワーカーの cloud-config をシェルスクリプトに変換したものです。その出力は、インスタンス上の `/var/log/gpustack-bootstrap.log` に書き込まれます。

## SSH でワーカーに接続する { #connecting-to-a-worker-over-ssh }

ワーカーの操作メニューにある `View SSH Access` で、インスタンスに接続するための `Host`、`Port`、`Connection Command` を確認できます。表示される IP は、Fluence がそのインスタンスについて報告するホストです。

クラスターはデフォルトで `tunnel` プロキシモードを使用します。ワーカーはサーバーの WebSocket トンネルを通じて推論を提供するため、外部からの着信接続は不要です。ネットワークがインスタンスに直接ルーティングされる場合を除き、このままにしてください。

## 失敗したワーカーの再試行 { #retrying-a-failed-worker }

Fluence は、各べき等キーをインスタンスに恒久的に結び付けます。そのインスタンスが失敗した後も同様です。GPUStack はワーカーの作成を試みるたびに新しいキーを送信するため、失敗したワーカーを再試行するには、そのワーカーを削除して、プールに代わりのワーカーを作成させます。

接続の切断など、Fluence がリクエストを受け付けたかどうか不明な形で作成リクエストが失敗した場合、GPUStack は何かをする前に、べき等キーでインスタンスを検索します。そのため、再試行しても 2 つ目のインスタンスはレンタルされません。この検索は約 20 秒間繰り返され、それでも結論が出ない場合は、べき等キーがサーバーのログに書き込まれます。その場合、このキーでインスタンスが存在している可能性があるため、ワーカーを作り直す前に Fluence のコンソールで確認してください。

## Fluence ワーカーを安全にスケールダウンする { #safely-scale-down-fluence-workers }

Fluence ワーカーが不要になったら、次の手順でインスタンスを終了し、課金を止めます。

- 削除したいワーカーの数に合わせて、ワーカープールのレプリカ数を調整します。この手順では、ワーカーは自動的には削除されません。
- 削除するワーカー上にモデルインスタンスがデプロイされていないことを確認します。
- 必要に応じてワーカーを削除します。対応するインスタンスも終了します。

## トラブルシューティング { #troubleshooting }

**ワーカーが `Initialized` のままで `Ready` にならない。** インスタンスは起動しましたが、ワーカーコンテナーが起動していません。SSH で接続して、次を確認してください。

```bash
sudo tail -n 100 /var/log/gpustack-bootstrap.log
docker ps -a
```

**ワーカーは `Ready` なのに GPU が報告されない。** Docker が NVIDIA ランタイムを使っていません。

```bash
nvidia-smi
which nvidia-ctk
docker info | grep -i runtime
```

**作成リクエストが `no_offer_matches` または `offer_out_of_stock` で拒否される。** そのオファーはもう利用できません。カタログから別のオファーを選び、ワーカープールの `Instance Type` を更新してください。
