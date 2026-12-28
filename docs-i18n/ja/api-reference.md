---
translation_status: translated
---

# API リファレンス { #api-reference }

GPUStack は Swagger UI を内蔵しています。ブラウザーで `<gpustack-server-url>/docs` を開くと、API の仕様を確認し、実際に呼び出すことができます。

![Swagger UI](assets/swagger-ui.png)

## デプロイのバックエンド { #deployment-backends }

**API クライアントに影響する破壊的変更です。** `POST /v2/models` では `"backend": "vLLM"` のように `backend` を明示してください。フィールドの省略、`null`、空文字列、空白のみの値は HTTP 422 を返します。モデルの評価とカタログの推奨では引き続き省略できます。

`PUT /v2/models/{id}` では `backend` を省略すると現在のバックエンドが維持されます。設定済みのバックエンドを `null`、空文字列、空白のみの値で消去しようとすると HTTP 400 が返されます。

既存のデプロイや旧形式の YAML のインポートでバックエンドが未指定、`null`、空文字列の場合、GGUF ファイルには `Custom`、それ以外には `vLLM` が適用されます。エクスポートには実際に使用するバックエンドが含まれます。

手動で選択した GPU プールの保存済みの `gpu_selector.gpus_per_replica` がエンジンの並列度と一致しない場合は、値をクリアして再計算するか、明示的に設定してください。例えば、GPU を 4 枚選択し、`--tensor-parallel-size=2` のみを指定した場合は `2` に設定します。
