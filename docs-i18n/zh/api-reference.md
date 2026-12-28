---
translation_status: translated
---

# API 参考 { #api-reference }

GPUStack 内置 Swagger UI。使用浏览器访问 `<gpustack-server-url>/docs`，即可查看 API 并与其交互。

![Swagger UI 界面](assets/swagger-ui.png)

## 部署后端 { #deployment-backends }

**API 兼容性变更。** 调用 `POST /v2/models` 时必须显式指定 `backend`，例如 `"backend": "vLLM"`。缺少该字段或传入 `null`、空字符串、纯空白字符时，接口返回 HTTP 422。模型评估和模型目录推荐仍允许省略后端。

调用 `PUT /v2/models/{id}` 时，省略 `backend` 即可保留当前后端。尝试用 `null`、空字符串或纯空白字符清空已配置的后端时，接口返回 HTTP 400。

对于已有部署和导入的旧版 YAML，如果后端缺失、为 `null` 或为空字符串，GGUF 文件使用 `Custom`，其他模型使用 `vLLM`。导出文件会写明实际使用的后端。

如果手选 GPU 池已保存的 `gpu_selector.gpus_per_replica` 与引擎并行度冲突，请清空该值以重新推断，或手动指定每个副本的 GPU 数。例如，选择四张卡且仅设置 `--tensor-parallel-size=2` 时，应将该值设为 `2`。
