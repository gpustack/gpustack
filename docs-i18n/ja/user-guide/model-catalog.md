# モデルカタログ { #model-catalog }

モデルカタログは、GPUStack 向けに調整されたモデルの索引です。

## モデルの閲覧 { #browse-models }

`Catalog` ページに移動すると、モデルカタログを閲覧できます。名前とカテゴリーでモデルを絞り込めます。次のスクリーンショットは、モデルカタログページです。

![モデルカタログ](../assets/model-catalog.png)

## カタログからのモデルのデプロイ { #deploy-a-model-from-the-catalog }

モデルカードをクリックすると、カタログからモデルをデプロイできます。モデルデプロイの構成ページが開くので、構成を確認・調整し、`Save` ボタンをクリックしてデプロイします。

## モデルカタログのカスタマイズ { #customize-model-catalog }

GPUStack Server の構成で `--model-catalog-file` フラグに YAML ファイルを指定すると、モデルカタログをカスタマイズできます。ローカルファイルパスまたは URL を指定できます。スキーマは、[組み込みのモデルカタログファイル](https://github.com/gpustack/gpustack/blob/main/gpustack/assets/model-catalog.yaml)を参照してください。

Server を再起動せずにカタログをカスタマイズするには、カタログソースを設定します。独自のドキュメントが同梱カタログを置き換えます。ドロワーから、編集の出発点となるカタログを取得できます。[OTA コンテンツ更新](ota-content-updates.md)を参照してください。

プラットフォームのカタログを置き換えるのではなく追加するには、ドキュメントで `include_platform_entries: true` を設定します。ドキュメントのモデルセット、ドラフトモデル、レシピが名前で公式カタログ（公式カタログをまだ取得していない場合は組み込みカタログ）に統合され、公式のエントリも引き続き更新されます。同じ名前のモデルセットがある場合は仕様が統合され、同じ名前のドラフトモデルやレシピがある場合はあなたのものが使われます。

カスタムモデルカタログの YAML ファイルの例：

```yaml
draft_models:
- name: Qwen3-8B-EAGLE3
  algorithm: eagle3
  source: huggingface
  huggingface_repo_id: Tengyunw/qwen3_8b_eagle3
model_sets:
- name: Deepseek R1 0528
  description: DeepSeek-R1-0528 is a minor version of the DeepSeek R1 model that features enhanced reasoning depth and inference capabilities. These improvements are achieved through increased computational resources and algorithmic optimizations applied during post-training. The model delivers strong performance across a range of benchmark evaluations, including mathematics, programming, and general logic, with overall capabilities approaching those of leading models such as O3 and Gemini 2.5 Pro.
  home: https://www.deepseek.com
  icon: /static/catalog_icons/deepseek.png
  categories:
    - llm
  capabilities:
    - context/128K
  size: 671
  licenses:
    - mit
  release_date: "2025-05-28"
  specs:
    - mode: throughput
      quantization: FP8
      gpu_filters:
        vendor: nvidia
        compute_capability: ">=9.0" # Hopper or later
      source: huggingface
      huggingface_repo_id: deepseek-ai/DeepSeek-R1-0528
      backend: SGLang
      backend_parameters:
        - --enable-dp-attention
        - --context-length=32768
    - mode: standard
      quantization: FP8
      source: huggingface
      huggingface_repo_id: deepseek-ai/DeepSeek-R1-0528
      backend: vLLM
      backend_parameters:
        - --max-model-len=32768
```

### オフライン環境でのモデルカタログの使用 { #using-model-catalog-in-air-gapped-environments }

組み込みのモデルカタログは、Hugging Face または ModelScope からモデルを取得します。インターネットに接続できない隔離環境で GPUStack を使用する場合は、ローカルパスのモデルソースを使用するようにカタログをカスタマイズできます。例：

```yaml
model_sets:
- name: Deepseek R1 0528
  description: DeepSeek-R1-0528 is a minor version of the DeepSeek R1 model that features enhanced reasoning depth and inference capabilities. These improvements are achieved through increased computational resources and algorithmic optimizations applied during post-training. The model delivers strong performance across a range of benchmark evaluations, including mathematics, programming, and general logic, with overall capabilities approaching those of leading models such as O3 and Gemini 2.5 Pro.
  home: https://www.deepseek.com
  icon: /static/catalog_icons/deepseek.png
  categories:
    - llm
  capabilities:
    - context/128K
  size: 671
  licenses:
    - mit
  release_date: "2025-05-28"
  specs:
    - mode: throughput
      quantization: FP8
      gpu_filters:
        vendor: nvidia
        compute_capability: ">=9.0" # Hopper or later
      source: local_path
      local_path: /path/to/DeepSeek-R1-0528
      backend: SGLang
      backend_parameters:
        - --enable-dp-attention
        - --context-length=32768
    - mode: standard
      quantization: FP8
      source: local_path
      # assuming you have /path/to/DeepSeek-R1-0528 directory
      local_path: /path/to/DeepSeek-R1-0528
      backend: vLLM
      backend_parameters:
        - --max-model-len=32768
```

### デプロイレシピ { #deployment-recipes }

デプロイレシピは、カタログ自体の仕様と並んでデプロイフォームがモデルに提示する構成です。各レシピは想定するバックエンド、バージョン、パラメータ、ハードウェアを記述しており、vLLM Recipes と SGLang Cookbook から取り込まれます。レシピはカタログとともに提供されます。組み込みカタログと公式カタログには、それぞれ隣に公開されたレシピドキュメント（[`model-recipes.yaml`](https://github.com/gpustack/gpustack/blob/main/gpustack/assets/model-recipes.yaml)）が付属し、公式のレシピは公式カタログとは別に更新されます。

独自のカタログでは `recipes` にレシピを列挙できます。各レシピはこのドキュメントのスキーマに従います。

```yaml
recipes:
- name: org/My-Model
  title: My-Model
  models:
  - repo_id: org/My-Model
  variants:
  - name: vllm:h200:tp
    backend: vLLM
    backend_version: ">=0.30.0"
    repo_id: org/My-Model
    quantization: bf16
    mode: latency
    strategy: single_node_tp
    strategy_label: Tensor Parallel
    hardware:
      id: h200
      label: H200
      vendor: nvidia
      gpu_names: ["H200*"]
      gpu_count: 8
    backend_parameters:
    - --tensor-parallel-size=8
    origin:
      source: my-team
model_sets:
- name: ...
```

有効になるレシピはカタログと同じ順序に従います。独自のカタログ、次に公式カタログ、最後に組み込みカタログですが、レシピを持つカタログの間でのみ比較されます。レシピを列挙していない独自のカタログは表示されるモデルだけを変え、公式または組み込みのレシピはそのまま有効です。レシピを列挙したカタログはそれらを置き換えますが、`include_platform_entries: true` を設定している場合は、そのレシピが公式または組み込みのレシピに統合されます。

レシピで使えるフィールドは[モデルカタログのスキーマ](#model-catalog-schema)を参照してください。

### モデルカタログのスキーマ { #model-catalog-schema }

モデルカタログの YAML ファイルには次のセクションがあります。

- `draft_models`：投機的デコーディング用のドラフトモデルの一覧。
- `model_sets`：テストおよび最適化済みのモデルセットの一覧。
- `recipes`: 任意。独自のデプロイレシピ。[デプロイレシピ](#deployment-recipes)を参照してください。
- `include_platform_entries`: 任意。`true` にすると、ドキュメントのエントリはプラットフォームのカタログを置き換えずに追加されます。[モデルカタログのカスタマイズ](#customize-model-catalog)を参照してください。

各ドラフトモデルには、次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| name | string | ドラフトモデルの名前。 |
| algorithm | string | モデルの投機的デコーディングのアルゴリズム。現在は eagle3 のみに対応しています。 |
| source | string | モデルのソース（huggingface、model_scope など）。 |
| huggingface_repo_id | string | モデルの Hugging Face リポジトリ ID（source が huggingface の場合）。 |
| model_scope_model_id | string | モデルの ModelScope リポジトリ ID（source が model_scope の場合）。 |

各モデルセットには、次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| name | string | モデルの名前。 |
| description | string | モデルの簡単な説明。 |
| home | string | モデルのホームページ URL。 |
| icon | string | モデルのアイコン URL。 |
| categories | list of str | モデルが属するカテゴリーの一覧。 |
| capabilities | list of str | モデルの能力の一覧。 |
| size | int | 10 億パラメーター単位のモデルサイズ。 |
| licenses | list of str | モデルのライセンスの一覧。 |
| release_date | string | YYYY-MM-DD 形式のモデルのリリース日。 |
| experimental | boolean | 任意。`true` に設定すると、カタログ項目に「実験的」バッジが表示されます。`false`、`null`、またはフィールドを省略した場合は表示されません。このフィールドは表示専用です。 |
| specs | list of spec | モデルのデプロイ仕様の一覧。 |

各デプロイ仕様には、次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| mode | string | GPUStack は、スループット、レイテンシー、標準などの用途に応じて、通常のモードと最適化モードを提供します。必要に応じてカスタムモードも定義できます。 |
| quantization | string | 量子化の種類（FP16、FP8、INT8 など）。 |
| gpu_filters | dict | 互換性のある GPU を指定する GPU フィルター。 |

デプロイ仕様のその他のフィールドは、モデル API のフィールドに準じます。詳細は、[API リファレンス](../api-reference.md)を参照してください。

各レシピには次のフィールドがあります。*Generated* と記されたフィールドはレシピの同期で生成され、手書きのレシピでは省略できます。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| name | string | モデルのリポジトリ。例: `Qwen/Qwen3-8B`。レシピ間で一意です。 |
| title | string | 表示名。 |
| description | string | 任意。短い説明。 |
| categories | list of str | 任意。モデルセットと同じです。例: `llm`。 |
| models | list of model | 構成がデプロイするチェックポイント。デプロイで指定されたモデルはこれらと照合されます。 |
| variants | list of variant | デプロイ可能な構成。 |
| features | list of feature | 任意。デプロイ時にオン・オフできる構成の一部。 |
| strategies | map of str to str | 任意。構成が使う各戦略 ID とその内容。 |
| notes | list of note | 任意。レシピとともに表示される注記: `title`、`body`、および適用される `hardware` の ID と `backend`。 |
| upstream | list of source | 任意。レシピの取得元ページ（`source`、`url`）。帰属表示に使われます。 |
| icon, home, licenses, size, activated_size, size_unit, capabilities |  | 任意。どのモデルセットにも含まれないモデルについてカタログカードに表示する内容。モデルセットと同じです。 |
| modelscope_ids | map of str to str | *Generated.* レシピがデプロイまたはダウンロードする各 Hugging Face リポジトリに対応する ModelScope の ID。ModelScope にしか接続できないクラスターはこちらをデプロイします。 |
| first_synced_at, model_created_at | date | *Generated.* 同期がレシピを最初に取り込んだ日と、リポジトリが作成された日。 |

レシピの各モデルには次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| repo_id | string | チェックポイントのリポジトリ。 |
| fingerprint | string | *Generated.* `config.json` のアーキテクチャとサイズのフィールドから計算したハッシュ。ローカルコピー、ファインチューン、他の公開者による量化版をこのモデルとして識別します。 |
| quantization_key | string | *Generated.* 重みの保存形式。`config.json` から読み取ります。 |

レシピの各構成には次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| name | string | レシピ内で一意です。 |
| backend | string | 推論バックエンド。例: `vLLM`、`SGLang`。 |
| backend_version | string | 任意。`>=0.30.0` のようなバージョン指定。それを満たすクラスター上の最も新しいバージョンが使われます。省略するとどのバージョンでもかまいません。 |
| repo_id | string | デプロイするチェックポイント。 |
| source | string | 任意。`repo_id` があるハブ: `huggingface`（既定）または `model_scope`。 |
| quantization | string | 任意。表示する精度。例: `fp8`。 |
| label, description | string | 任意。精度だけでは表せない場合のチェックポイント名と、その説明。 |
| vram_gb | int | 任意。必要な GPU メモリ。またがるワーカー数と同じ数の最大のワーカーの合計を超える構成はデプロイ不可として表示されます。 |
| mode | string | 任意。最適化の目的: `latency`、`throughput`、`balanced` のいずれか。 |
| strategy, strategy_label | string | 任意。モデルの配置方法（例: `single_node_tp`）と表示名。 |
| hardware | hardware | 任意。想定するカードと 1 レプリカが使う枚数。省略するとどのハードウェアにも提示されます。 |
| backend_parameters | list of str | バックエンドのパラメータ。`--flag=value` の形式です。 |
| env | map of str to str | 任意。環境変数。 |
| disaggregation | disaggregation | 任意。prefill と decode を別々のメンバーで処理します。デプロイに使う GPUStack の PD `mode`（`vllm-nixl` など）と、その `roles`。上記のパラメータと環境変数は両方のロールで使われ、`hardware` は両方のロールを合わせたハードウェアを表します。 |
| features | list of str | 任意。この構成でオンにできるレシピの機能（同じバックエンドのもの）の名前。 |
| default_features | list of str | 任意。既定でオンの機能。 |
| default_modes | map of str to str | 任意。モードを持つ機能について、この構成で最初に使うモード。機能の `default_mode` より優先されます。 |
| verification | string | *Generated.* 記載どおりに誰が実行したか: `upstream-verified`、`upstream-supported`、`upstream-provided` のいずれか。独自のカタログのレシピは、記載にかかわらず `custom-provided` と表示されます。そのカタログのモデルセットの仕様と同じです。 |
| origin | origin | 取得元: `source`（帰属表示に使用）と、任意で `url`、`ref`、上流での `hardware`、`strategy`、`variant` の名前。 |

構成のハードウェアには次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| id, label | string | カードの ID と表示名。 |
| vendor | string | ワーカーが報告する GPU ベンダー: `nvidia`、`amd`、`ascend`、`thead` のいずれか。 |
| vendor_variant | string | 任意。Ascend の CANN バリアント: `910b`、`a3`、`950` のいずれか。 |
| gpu_names | list of str | 任意。デバイス名と照合するパターン（例: `H200*`）。省略するとそのベンダーのどのカードにも一致します。 |
| gpu_count | int | 1 レプリカがまたがる各ワーカーで使うカードの枚数。 |
| worker_count | int | 任意。1 レプリカがまたがるワーカーの数。2 以上の場合は `distributed_inference_across_workers` でデプロイされます。既定値は `1`。 |
| memory_gb | int | 任意。カード 1 枚のメモリ。表示用です。 |

構成の disaggregation の各ロールには次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| name | string | `prefill` または `decode`。PD モードの router は GPUStack が自動で追加します。 |
| gpu_count | int | ロールのメンバーがまたがる各ワーカーで使うカードの枚数。 |
| worker_count | int | 任意。メンバーがまたがるワーカーの数。既定値は `1`。 |
| backend_parameters, env | list / map | 任意。構成自身のパラメータと環境変数に加えてロールが使うもの。 |

レシピの各機能には次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| name | string | バックエンドごとに一意。構成の `features` で指定する名前です。 |
| backend | string | 対象のバックエンド。 |
| description | string | 任意。機能の内容。 |
| default | bool | 任意。構成が独自の既定値を指定しない場合に既定でオンにするかどうか。既定値は `true` です。 |
| args, env | list / map | 任意。機能がオンのときに追加されるパラメータと環境変数。 |
| modes | list of mode | 任意。機能をオンにする別の方法。それぞれ `name`、`label`、`description` と独自の `args`、`env` を持ち、機能がオンの間はいずれか 1 つを選びます。 |
| default_mode | string | 任意。構成がモードを指定しない場合に使うモード。 |
