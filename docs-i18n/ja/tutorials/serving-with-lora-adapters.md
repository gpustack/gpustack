---
translation_status: translated
---

# LoRA アダプターによるモデル提供 { #serving-models-with-lora-adapters }

LoRA（Low-Rank Adaptation）は、小さなアダプターファイルを読み込むことで、全重みを再学習せずに基盤モデルを特定分野に適応させる、パラメーター効率の高いファインチューニング手法です。

GPUStack は、デプロイ済みの基盤 LLM に複数の LoRA アダプターをマウントし、各アダプターのモデルルートを自動作成できます。呼び出し側は、OpenAI 互換の `model` フィールドを対応するルート名にするだけで、要求ごとに切り替えられます。各調整モデルに別の GPU を割り当てる必要はありません。

このチュートリアルでは、vLLM、SGLang、Ascend MindIE で単一の基盤モデルに複数アダプターを追加し、OpenAI 互換 API から指定して呼び出す方法を説明します。

!!! note

    LoRA は現在、`vLLM`、`SGLang`、`Ascend MindIE` にのみ対応しています。ほかのバックエンドでは `lora_list` を無視します。

## 前提条件 { #prerequisites }

次の条件を満たしていることを確認します。

- GPUStack がインストール済みで稼働していること。
- GPU を搭載した Linux ワーカーノードがあること。基盤モデルは `Qwen3-8B` のため、8B モデルの提供に十分なメモリー（例：24 GB 以上）が必要です。2 つのアダプターは同じインスタンスを共有し、追加メモリーは少量です。
- モデルとアダプターのファイルを取得するために Hugging Face にアクセスできること。

この例では、単一の基盤モデルに **2 つ**の LoRA アダプターをマウントし、要求ごとの切り替えを確認します。設定は次のとおりです。

| 項目 | このチュートリアルの値 |
| --- | --- |
| モデルソース | `Hugging Face` |
| バックエンド | `vLLM` |
| 基盤モデル | `Qwen/Qwen3-8B` |
| LoRA アダプター 1 | `AMaslovskyi/qwen-devops-foundation-lora`（名前は `devops`） |
| LoRA アダプター 2 | `XinyuanWang/qwen3-8b-medical-lora`（名前は `medical`） |

両アダプターは `Qwen/Qwen3-8B` を基盤モデルとして宣言しています。これは必須条件で、1 つのデプロイメントにマウントする全アダプターは同じ基盤モデルを使う必要があります。

!!! tip

    この例を完了した後は、ソースを `ModelScope` や `Local Path`、バックエンドを `SGLang` や `Ascend MindIE` に置き換え、独自の基盤モデルとアダプターを使えます。バックエンドごとの差異は、[バックエンドの互換性と制限](#backend-compatibility-limits)をご覧ください。

## 手順 1：LoRA アダプター付き基盤モデルのデプロイ { #step-1-deploy-the-base-model-with-lora-adapters }

1. `Deployments` ページで `Deploy Model` をクリックし、ソースに `Hugging Face` を選択します。
2. 検索欄に `Qwen/Qwen3-8B` と入力し、結果から選択します。
3. バックエンドを `vLLM` にします。
4. `Advanced` を展開し、`LoRA Adapters` に**最初の**アダプターを追加します。

      - アダプターのドロップダウンで `AMaslovskyi/qwen-devops-foundation-lora` を入力・選択します。
      - `LoRA name` に `devops` を入力します。

5. **2 つ目**のアダプターを追加します。

      - アダプターのドロップダウンで `XinyuanWang/qwen3-8b-medical-lora` を入力・選択します。
      - `LoRA name` に `medical` を入力します。

6. `Save` をクリックしてデプロイを完了します。

![両アダプターを追加したデプロイフォームの LoRA Adapters](../assets/tutorials/serving-with-lora-adapters/1-deployment-lora-form.png)

!!! note

    基盤モデルの接頭辞を付けず、アダプター名（`devops`、`medical`）だけを入力します。GPUStack は完全な識別子（`qwen3-8b:devops`、`qwen3-8b:medical`）を自動生成します。これは各アダプターを呼ぶモデルルート名でもあります（[手順 2](#step-2-invoke-a-lora-adapter)を参照）。

!!! tip

    各アダプターの `LoRA name` は一意にします。追加する場合は同じ手順を繰り返します。目的のアダプターが一覧にない場合は、Hugging Face または ModelScope で実際に LoRA アダプターが含まれることを確認し、完全なリポジトリ ID を検索欄に貼り付けて選択します。

## 手順 2：LoRA アダプターの呼び出し { #step-2-invoke-a-lora-adapter }

デプロイ後、GPUStack は各 LoRA アダプターに `<base-model-name>:<adapter-name>` 形式のモデルルートを作成します。この例では基盤の `qwen3-8b` と、`qwen3-8b:devops`、`qwen3-8b:medical` の 3 ルートになります。`Model Routes` ページでは基盤モデルのルートと並び、識別しやすい `LoRA` バッジが付きます。各 LoRA ルートは基盤モデルと同じ組織に属します。`default` 以外の組織では、その組織の他のモデルルートと同様に組織の接頭辞を付けて呼び出します（例：`team-a/qwen3-8b:devops`）。

![基盤ルートと 2 つの LoRA アダプタールートの一覧](../assets/tutorials/serving-with-lora-adapters/3-model-routes-list.png)

`Playground` のモデル選択には、基盤モデルと各アダプターが表示されます。切り替えると対応するアダプターへ要求を送ります。OpenAI 互換 API でも `model` に基盤モデル名かアダプターのルート名を指定します。すべてが同じ GPU インスタンスを共有するため、モデルの交換よりはるかに低コストで切り替えられます。

![基盤モデルと 2 つのアダプターの選択肢](../assets/tutorials/serving-with-lora-adapters/2-playground-model-list.png)

たとえば、`model` を変えるだけで同じプロンプトを別の調整モデルへ送れます。まず DevOps アダプターに Kubernetes の質問を送ります。

```bash
curl http://<your-gpustack-server>/v1/chat/completions \
  -H "Authorization: Bearer <your-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-8b:devops",
    "messages": [{"role": "user", "content": "How do I debug a CrashLoopBackOff pod?"}]
  }'
```

次に、`model` の値だけを変更して、医療アダプターへ臨床的な質問を送ります。

```bash
curl http://<your-gpustack-server>/v1/chat/completions \
  -H "Authorization: Bearer <your-api-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-8b:medical",
    "messages": [{"role": "user", "content": "What are the first-line treatments for type 2 diabetes?"}]
  }'
```

`<your-gpustack-server>` をサーバーアドレス、`<your-api-key>` を `API Keys` ページで作ったキーに置き換えます。`"model": "qwen3-8b"` を指定すると、アダプターなしの基盤モデルを使います。

!!! note "以前のバージョンからアップグレードする場合"

    アップグレード後、`default` 以外の組織のデプロイにある既存の LoRA ルートは、それぞれそのデプロイの組織に移動し、`<organization-name>/<base-model-name>:<adapter-name>` の形式で呼び出します（例：`team-a/qwen3-8b:devops`）。接頭辞のない `<base-model-name>:<adapter-name>` では、そのルートに到達しなくなります。ルートにそのデプロイ以外のターゲットがある場合や、デプロイの組織に同じ名前のモデルルートがすでにある場合、アップグレードはそのルートを移動せず、接頭辞のない名前で引き続き呼び出せます。後者の場合は警告 `LoRA model route <id> ('<route-name>') keeps its current owner` をログに記録します。クライアントを変更する前に、アップグレード時のログでこの警告を確認し、ルートがデプロイの組織の `Model Routes` ページに表示されていることを確認してください。移動したルートについてのみ、組織の接頭辞付きの名前を送信するようクライアントの設定を更新し、`Allowed models` に制限され、その一覧に接頭辞のない名前を含む API キーを確認してください。アップグレードは API キーを変更しないため、その名前を組織の接頭辞付きの名前に置き換えてください。置き換えないと、それらのキーはアダプターにアクセスできなくなります。

## 手順 3：LoRA アダプターの管理 { #step-3-manage-lora-adapters }

デプロイ後にも LoRA の設定を調整できます。

- **追加**：デプロイ済みモデルを編集・保存します。すでに `Running` のインスタンスでは、再起動後に新しいアダプターがマウント・提供されます。
- **削除**：モデル設定から該当項目を削除します。使用する `Running` インスタンスがなくなったら、対応するモデルルートを自動削除します。
- **名前の競合**：モデルルート名は組織内で一意です。同じ組織の異なる基盤モデルのアダプターが同じモデルルート名になる場合、保存は競合エラーで拒否されます。どちらかのアダプターを改名してください。他の組織では同じ基盤モデル名とアダプター名を使用できます。


## バックエンドの互換性と制限 { #backend-compatibility-limits }

LoRA のサポートにはバックエンドごとの違いがあります。

| バックエンド | LoRA の起動引数・設定 | 主な制限 |
| --- | --- | --- |
| `vLLM` | `--enable-lora`、`--max-loras`、`--lora-modules` | `--max-loras` は `lora_list` の長さから自動設定します。基盤モデルの起動後はアダプター数が固定され、変更にはインスタンスの再起動が必要です。 |
| `SGLang` | `--enable-lora`、`--lora-paths name=path`、`--max-loras-per-batch` | 1 バッチで同時に有効化できる数は `--max-loras-per-batch` で制限されます。 |
| `Ascend MindIE` | 設定ファイル内の `maxLoras` / `maxLoraRank` / `LoraModules` | `maxLoraRank` のデフォルトは 64 で、より高ランクのアダプターは起動できません。`maxLoras=0` はマウント数に自動設定されます。 |

GPUStack が自動注入するため、通常は `Backend Parameters` への再指定は不要です。`maxLoraRank` を増やすなどデフォルトを上書きする場合のみ、`Advanced` → `Backend Parameters` に追加します。

!!! note

    vLLM では、`Backend Parameters` で `--lora-modules` を指定すると、`LoRA Adapters` のリスト全体が置き換わります。提供するアダプターをすべて新しいリストに含めてください。明示的に指定しない限り、GPUStack は `--max-loras` と `--max-lora-rank` を設定しません。[vLLM 0.35.0](https://docs.vllm.ai/en/v0.35.0/configuration/engine_args/#max-lora-rank) のランク上限のデフォルト値は 16 です。ランクが 16 を超えるアダプターがある場合は、`--max-lora-rank` に、すべてのアダプターの最大ランク以上で vLLM がサポートする値を明示的に指定してください。

すべての詳細と制限は、各バックエンドの公式ドキュメントをご覧ください。

- vLLM：[LoRA アダプター](https://docs.vllm.ai/en/stable/features/lora/)
- SGLang：[LoRA の提供](https://docs.sglang.ai/backend/lora.html)
- Ascend MindIE：[Multi-LoRA（中国語のみ）](https://www.hiascend.com/document/detail/zh/mindie/300/mindiellm/llmdev/user_guide/feature/multi_lora.md)
