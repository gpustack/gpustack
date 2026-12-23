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

画像、動画、テキスト読み上げモデルのレシピは、同じサイトの vLLM-Omni レシピから取り込まれます。レシピがレンダリングする各タスク（テキストから動画など）は、レシピが宣言する各ハードウェアでそれぞれ 1 つの構成になり、タスク名が構成のタイトルの末尾に付きます。1 つのコマンドで同じように提供できる複数のタスクは 1 つの構成にまとめられます。ハードウェアを宣言していないレシピは任意のハードウェア向けに提供され、クラスタ内で最大のワーカーに上流が示す GPU メモリがあれば適合します。これらの構成には vLLM-Omni を含む vLLM バージョンが必要です。そのモデル専用にビルドされたイメージを必要とする構成は取り込まれません。`--num-gpus` で指定する GPU 数が並列化フラグの積より多い構成も取り込まれません。GPUStack は並列化フラグの積の数だけ GPU をスケジュールするためです。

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

GPUStack は独自のカタログ、公式カタログ、組み込みカタログの順にレシピを探します。`recipes` を省略すると、公式または組み込みのレシピが引き続き使われます。`include_platform_entries` が無効な場合、`recipes: []` を指定するとこれらのレシピは無効になります。独自のレシピは既定でプラットフォームのレシピを置き換えます。両方を使うには `include_platform_entries: true` を設定します。

レシピで使えるフィールドは[モデルカタログのスキーマ](#model-catalog-schema)を参照してください。

デプロイフォームとモデルカタログのデプロイドロワーでは、**レシピ**フィールドにモデルの構成が名前で一覧表示されます。名前はチェックポイント、構成が想定するハードウェア、バックエンド、最適化の方向性からなり、vLLM の構成には配置戦略も付きます（例: `DeepSeek-R1 · H200×8 · vLLM · スループット重視 · DEP`、`DeepSeek-R1 · H200×8×2 ノード · vLLM · 本番運用向け · PD`）。クラスタに適合する構成が先頭に並び、その他のハードウェア向けの構成は展開すると表示されます。それぞれの中で、モデル自身の構成が任意のモデル向けの構成より先に並びます。新規デプロイで一致するレシピが 1 つだけの場合、GPUStack は既定の構成を自動で適用できます。デプロイの複製時やフォームの編集時には既存の値が保持されます。複数のモデルが一致する場合はレシピを手動で選択してください。構成はクラスターへの適合度順に並びます。適合度が同じ場合、独自の構成がプラットフォームの構成よりも優先され、単一ノードの構成が複数ノードまたは PD 分離の構成よりも優先されます。カタログのカードからデプロイする場合は、そのカードのチェックポイントがレシピ内の他のチェックポイントよりも優先されます。フィールドの右のボタンで開く**レシピビルダー**では、構成を項目ごと（バックエンド、ハードウェア、チェックポイント、戦略）に選び、機能のオン・オフやチューニングを行い、パラメータをプレビューできます。そこで変更した構成はフィールドで「調整済み」と表示されます。構成の投機的デコーディングはパラメータではなくフォームの**投機的デコーディング**設定に適用されるため、ドラフトモデルは GPUStack がモデルとともに（ModelScope からデプロイする場合は ModelScope から）ダウンロードし、他の設定と同様に変更できます。設定に対応するフィールドのないオプション（vLLM の `draft_sample_method` など）は `--speculative-config.<key>=<value>` の形でパラメータに残り、GPUStack が vLLM に渡す一つの構成にまとめます。両方で同じキーを設定した場合は、GPUStack が自ら設定するほかの値と同様にパラメータが優先されます。ローカルパスからデプロイする場合、リポジトリ名で指定されたドラフトモデルはモデルカタログが使うハブからダウンロードされます。サーバーが Hugging Face にアクセスできない場合は ModelScope、それ以外は Hugging Face です。

管理者と組織オーナーは、ドキュメントを書かずに**モデルカタログ**ページでレシピを管理することもできます。**レシピ**に切り替えると、すべての構成が 1 行ずつ、モデルを列として一覧表示されます。構成を直接デプロイしたり、特定のモデルまたは任意のモデル向けに独自の構成を追加したり、任意の構成を複製して出発点にしたり、独自の構成を編集・削除したりできます。任意のモデル向けの構成はチェックポイントを指定しません。構成の**表示名**は、下で選んだモデル、ハードウェア、バックエンドから自動生成される前半と、入力する名前からなります（例: `Qwen3-8B · H200×1 · vLLM · long-context`）。レシピ一覧とデプロイフォームの**レシピ**フィールドはこの名前で表示します。構成を複製すると、元の名前に `-copy` を付けた名前が入力されます。任意のモデル向けの構成は名前が**任意のモデル**で始まり、**レシピ**フィールドではそのモデル自身の構成の後に並び、**レシピビルダー**ではモデルの一覧にモデル自身のレシピと並んで**任意のモデル**として表示されます。選ぶと、バックエンド、バージョン、パラメータ、環境変数のみが設定され、モデルはデプロイ時の選択のままです。デプロイの操作メニューで**レシピとして保存**を選ぶと、バックエンド、バージョン、パラメータ、使用中の GPU の情報が入力されます。指定できるリポジトリがないモデルや、オフライン環境などでクラスターがモデルのハブにアクセスできない場合は、ソースに**ローカルパス**を選び、サーバーまたはワーカー上のモデルがあるディレクトリを指定します。そこにある `config.json` からモデルが識別されるため、ローカルパスからデプロイした場合もこの構成が提示されます。ローカルパスのデプロイから保存した場合もこの形で入力されます。この方法で追加した構成は、すべてのカタログより上位に置かれ、カスタム提供として表示されます。組織オーナーが追加した構成はその組織に属し、その組織のメンバーだけが**レシピ**一覧、デプロイフォーム、カタログのカードで見ることができ、そこでプラットフォームのレシピに加わります。他の組織の構成が表示されることはありません。管理者が組織を選ばずに追加した構成はプラットフォームのもので、すべての組織に表示されます。管理者は**すべて**のビューでプラットフォームの構成を管理します。組織の構成を管理するには、その組織に切り替えてください。保存前にパラメータや環境変数に認証情報が含まれていないか確認してください。環境変数は**デプロイの環境変数を取り込む**を選んだ場合のみ下書きに含まれます。この場合も GPUStack は `HF_TOKEN` など認証情報によく使われる名前の変数を除外します。**モデル名**で新しい構成が属するモデルを指定します。既存のモデル名を入力するとそのモデルのレシピに加わり、新しい名前を入力すると新しいモデルになります。構成がすべて独自のものであるモデルは**レシピ**にのみ表示され、**モデルカタログ**のカードにはなりません。アイコンやリリース日などを指定する場所がないためです。カタログのソースからそのモデルを追加するとカードができ、これらの構成もそこに加わります。チェックポイントをすでに含むレシピのモデルが自動で入力され（例: `Qwen/Qwen3-8B-FP8` なら Qwen3-8B）、なければチェックポイント自身の名前が入力されます。同じ構造のモデル（ファインチューニング元のモデルなど）は候補として示すだけです。`config.json` ではモデルとそれから作られたリランカーを区別できないためです。レシピに含まれるチェックポイントをデプロイすると、そのチェックポイント向けの構成が先に、続いて同じ量子化方式（未量子化など）の他の構成が提示されます。

**レシピ**一覧は任意の列で並べ替えられ、ソース、バックエンド、**GPU ベンダー**で絞り込めます。構成を別の環境にコピーしたりバージョン管理したりするには、構成を選択して **YAML をエクスポート** を選ぶか、個々の構成の操作から選びます。ファイルは上記の形式のレシピドキュメントで、構成が使うチェックポイント、機能、戦略を含みます。管理者と組織オーナーは **YAML をインポート** を選ぶと、ドキュメントの構成を自分の構成として追加できます（組織オーナーの場合はその組織の構成になります）。各構成は `name` が示すカスタムレシピに追加され、既存の構成と同名のものはそれを置き換えます。書き込む前にドキュメント全体が検証されます。組み込みまたは上流の構成はエクスポート時に名前を保つため、そのままインポートするとレシピ内の元の構成に取って代わります。元の構成と並べて追加するには、ファイル内で名前を変更してください。API では `POST /v2/recipes/export` と `POST /v2/custom-recipes/import` で同じ操作ができます。

API クライアントでは、`GET /v2/model-sets` で数値 ID を持つカタログエントリーを取得できます。レシピだけから生成されたカードも取得するには `include_recipes=true` を追加します。モデルの識別、詳細の取得、評価、レンダリングには同じ `cluster_id` を使います。変更を検出するには、レンダリング時に詳細に含まれる `revision` を送信します。構成を 1 件追加するには `POST /v2/custom-recipes/variants` を使います。カスタムドキュメントの更新や削除には整数のクエリパラメータ `revision` が必要です。バージョンが古い場合や同名の構成を追加した場合、サーバーは HTTP 409 を返します。ドキュメントを再取得してからやり直してください。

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
| repo_id | string | チェックポイントのリポジトリ。ローカルのコピーだけで知られるチェックポイントでは、そのディレクトリ。 |
| local_path | string | 任意。カスタムレシピ用。サーバーまたはワーカー上のチェックポイントのコピーがあるディレクトリ。インターネットに接続できないクラスターのために、ハブではなくここから `config.json` を読み取ります。 |
| fingerprint | string | *Generated.* `config.json` のアーキテクチャとサイズのフィールドから計算したハッシュ。ローカルコピー、ファインチューン、他の公開者による量化版をこのモデルとして識別します。 |
| quantization_key | string | *Generated.* 重みの保存形式。`config.json` から読み取ります。ModelSlim で Ascend 向けに量子化され、`config.json` に量子化を記載しないチェックポイントでは `quant_model_description.json` から読み取ります（例: `modelslim:w8a8_dynamic`）。 |

レシピの各構成には次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| name | string | レシピ内で一意です。 |
| backend | string | 推論バックエンド。例: `vLLM`、`SGLang`。カスタムバックエンドの名前（例: `llamacpp-custom`）も指定でき、デプロイ時のイメージと起動コマンドはそのバックエンドの定義から取られます。 |
| backend_version | string | 任意。`>=0.30.0` のようなバージョン指定。それを満たすクラスター上の最も新しいバージョンが使われます。省略するとどのバージョンでもかまいません。PEP 440 の書式ではないバージョン（カスタムバックエンドでよくある `b5000` など）は、完全一致（`==b5000`）で指定するか省略するしかありません。 |
| repo_id | string | デプロイするチェックポイント。 |
| source | string | 任意。`repo_id` があるハブ: `huggingface`（既定）または `model_scope`。カスタムレシピでは `local_path` も指定でき、サーバーまたはワーカー上のディレクトリで知られるチェックポイントを表し、`repo_id` がそのディレクトリになります。 |
| quantization | string | 任意。表示する精度。例: `fp8`。 |
| label, description | string | 任意。精度だけでは表せない場合のチェックポイント名と、その説明。 |
| vram_gb | int | 任意。必要な GPU メモリ。またがるワーカー数と同じ数の最大のワーカーの合計を超える構成はデプロイ不可として表示されます。 |
| mode | string | 任意。最適化の目的: `latency`、`throughput`、`balanced`、`production` のいずれか。 |
| strategy, strategy_label | string | 任意。モデルの配置方法（例: `single_node_tp`）と表示名。 |
| strategy_short | string | 任意。構成名に表示される戦略の略称（例: `DEP`）。省略すると、vLLM Recipes の戦略にはそれぞれの略称（`TP`、`TEP`、`DEP`、`DPA+TP`、`TP+DP`、`TP+PP`、`PD`）が付き、それ以外には付きません。 |
| hardware | hardware | 任意。想定するカードと 1 レプリカが使う枚数。省略するとどのハードウェアにも提示されます。 |
| backend_parameters | list of str | バックエンドのパラメータ。`--flag=value` の形式です。 |
| env | map of str to str | 任意。環境変数。 |
| disaggregation | disaggregation | 任意。`mode`、`roles`、`topology` を指定します。既定は `pd` で、独立したマルチモーダルエンコーダーを使う場合は `epd` です。`GET /v2/pd-recipes` で対応する組み合わせを確認できます。 |
| features | list of str | 任意。この構成でオンにできるレシピの機能（同じバックエンドのもの）の名前。 |
| default_features | list of str | 任意。既定でオンの機能。 |
| default_modes | map of str to str | 任意。モードを持つ機能について、この構成で最初に使うモード。機能の `default_mode` より優先されます。 |
| verification | string | *Generated.* 記載どおりに誰が実行したか: `upstream-verified`、`upstream-supported`、`upstream-provided` のいずれか。独自のカタログのレシピは、記載にかかわらず `custom-provided` と表示されます。そのカタログのモデルセットの仕様と同じです。 |
| origin | origin | 取得元: `source`（帰属表示に使用）と、任意で `url`、`ref`、上流での `hardware`、`strategy`、`variant` の名前。 |
| title | string | *自動生成。* 構成の表示名: チェックポイント、ハードウェア、バックエンド、最適化の目的、`strategy_short` からなります（例: `DeepSeek-R1 · H200×8 · vLLM · Throughput-oriented · DEP`）。同じ名前になる構成があれば、チェックポイントの公開元が異なる場合はチェックポイント名の後に括弧で公開元が付き（例: `Kimi-K2.6-NVFP4 (RedHatAI)`）、そうでなければ末尾に上流での構成名が加わります。ハードウェアを指定しないものは `Any hardware` と示され、カスタムバックエンドは同名の組み込みバックエンドと区別できるよう `-custom` 接尾辞付きで示されます。UI で作成した独自の構成は、最適化の目的と戦略の代わりに `name` で終わります（例: `Any model · Any hardware · vLLM · any-qwen`）。 |

構成のハードウェアには次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| id, label | string | カードの ID と表示名。 |
| vendor | string | ワーカーが報告する GPU ベンダー: `nvidia`、`amd`、`ascend`、`hygon`、`mthreads`、`iluvatar`、`cambricon`、`metax`、`thead` のいずれか。 |
| vendor_variant | string | 任意。Ascend の CANN バリアント: `910b`、`a3`、`950` のいずれか。 |
| gpu_names | list of str | 任意。デバイス名と照合するワイルドカードパターン。大文字と小文字は区別せず、両方の先頭のベンダー名（`NVIDIA`、`GeForce`、`AMD`、`Instinct`、`Ascend`）を除いて照合します。`H200*` は `H200 NVL` や `H200-SXM` にも一致します。短い型番が長い型番に一致しないようにするには、`H20`、`H20 *`、`H20-*` のように型番とそのエディションを並べます。これは `H200` には一致しません。省略するとそのベンダーのどのカードにも一致します。 |
| gpu_count | int | 1 レプリカがまたがる各ワーカーで使うカードの枚数。 |
| worker_count | int | 任意。1 レプリカがまたがるワーカーの数。2 以上の場合は `distributed_inference_across_workers` でデプロイされます。既定値は `1`。 |
| memory_gb | int | 任意。カード 1 枚のメモリ。表示用です。 |

構成の disaggregation の各ロールには次のフィールドがあります。

| フィールド | 型 | 説明 |
| --- | --- | --- |
| name | string | `prefill` と `decode` が各 1 つ必要です。E/P/D の場合のみ `encoder` が 1 つ必要です。`router` は省略できます。Ascend P/D で MindIE-Motor の KV イベントルーティングを使う場合は `kv-conductor` を設定できます。 |
| replicas | int | エンジンごとのレプリカ数。既定は `1` です。Router と KV Conductor は各 1 レプリカで、アクセラレータを使用しません。 |
| gpu_count | int | ロールのメンバーがまたがる各ワーカーで使うカードの枚数。 |
| worker_count | int | 任意。メンバーがまたがるワーカーの数。既定値は `1`。 |
| backend_parameters, env | list / map | エンジンは共有設定に個別設定を追加します。投機的デコードは Prefill と Decode にのみ適用されます。CPU サービスは独自の設定を使用します。 |
| backend, backend_version | string | 管理対象のルーターやロールのバージョンを指定します。エンジンは構成のバックエンドを使用します。 |
| resources | map | CPU サービスのコア数とメモリ容量（バイト）。 |
| extended_kv_cache | map | 対応するエンジンのローカルキャッシュ。共有サービス ID、ワーカーや GPU の割り当て、マウント、カスタムコマンドはデプロイ先で指定します。 |
| default_suppressions | map | 除外する既定の引数名と環境変数名。 |

ルーターとトポロジーが対応している場合は `features: [kv_event_routing]` を指定できます。`vendor`、`readiness`（`any_per_role` または `all`）、`kv_load_failure_policy`（`fail` または対応時の `recompute`）も任意です。対象クラスターでバージョンと構成が検証されます。画像入力に対応するモデルの例です。

```yaml
disaggregation:
  mode: vllm-nixl
  topology: epd
  roles:
    - name: encoder
      replicas: 2
      backend_parameters: ["--tensor-parallel-size=1"]
    - name: prefill
      gpu_count: 4
      backend_parameters: ["--tensor-parallel-size=4"]
    - name: decode
      gpu_count: 4
      backend_parameters: ["--tensor-parallel-size=4"]
    - name: router
      backend: vLLM Router
      resources: {cpu: 2, memory: 2147483648}
```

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
