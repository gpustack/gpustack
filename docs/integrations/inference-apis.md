# Inference APIs

!!! note

    For roughly 1 second after a new deployment (or a Prefill/Decode disaggregation group) first transitions to `RUNNING`, the gateway is still propagating the newly created route and upstream cluster. Requests sent during this brief window may receive HTTP `503`; clients should perform standard retries on `503` responses.

## OpenAI-Compatible APIs

GPUStack provides [OpenAI-compatible APIs](https://platform.openai.com/docs/api-reference) at the `/v1` endpoint.

You can integrate and use models deployed on GPUStack with any application or framework that supports the OpenAI-compatible API, simply by pointing it to GPUStack's OpenAI-compatible endpoint.

When the GPUStack Server proxies multipart inference requests, including audio transcriptions and image edits, the shared parser keeps text-only forms as multipart and preserves repeated fields.

### Supported Endpoints

The following API endpoints are supported:

- [x] [List Models](https://platform.openai.com/docs/api-reference/models/list)
- [x] [Retrieve Model](https://platform.openai.com/docs/api-reference/models/retrieve)
- [x] [Create Completion](https://platform.openai.com/docs/api-reference/completions/create)
- [x] [Create Chat Completion](https://platform.openai.com/docs/api-reference/chat/create)
- [x] [Create Response](https://platform.openai.com/docs/api-reference/responses/create)
- [x] [Create Embeddings](https://platform.openai.com/docs/api-reference/embeddings/create)
- [x] [Create Image](https://platform.openai.com/docs/api-reference/images/create)
- [x] [Create Image Edit](https://platform.openai.com/docs/api-reference/images/createEdit)
- [x] [Create Speech](https://platform.openai.com/docs/api-reference/audio/createSpeech)
- [x] [Create Transcription](https://platform.openai.com/docs/api-reference/audio/createTranscription)

### Usage

#### cURL Example

```bash
export GPUSTACK_API_KEY=your_api_key
curl http://your_gpustack_server_url/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -d '{
    "model": "qwen3",
    "messages": [
      {
        "role": "system",
        "content": "You are a helpful assistant."
      },
      {
        "role": "user",
        "content": "Hello!"
      }
    ],
    "stream": true
  }'
```

### Multimodal Embeddings

For text-only requests, `POST /v1/embeddings` uses the standard `input` field. When any entry includes an image, clients and the Embedding Playground send a 2D `messages` batch where each entry is a single-turn conversation containing `text` and/or `image_url` content parts:

```bash
export GPUSTACK_API_KEY=your_api_key
curl http://your_gpustack_server_url/v1/embeddings \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -d '{
    "model": "qwen3-vl-embedding-2b",
    "encoding_format": "float",
    "messages": [
      [
        {
          "role": "user",
          "content": [
            { "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } },
            { "type": "text", "text": "A cat on a sofa" }
          ]
        }
      ],
      [
        {
          "role": "user",
          "content": [
            { "type": "text", "text": "Plain text document" }
          ]
        }
      ]
    ]
  }'
```

| Backend | Requirement and Gateway Behavior |
| --- | --- |
| **vLLM** | Requires vLLM `>= 0.24.0` for batched 2D `messages` payloads; earlier versions only accept a single conversation. |
| **SGLang** | The GPUStack gateway automatically converts batched `messages` (up to one image per entry) into SGLang's `input` object array (`[{ "text": "...", "image": "..." }]`). |

### Video generation

Asynchronous jobs are available on inference engines that implement the OpenAI
video protocol, such as SGLang Diffusion and vLLM-Omni.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | `/v1/videos` | Create an asynchronous job with `application/json` or `multipart/form-data`. Supply the model route in `model` and the text in `prompt`. |
| POST | `/v1/videos/sync` | Multipart compatibility endpoint for engines that implement synchronous generation. Supply the model route in `model` and native parameters supported by the engine to receive the generated video in the same response. |
| GET | `/v1/videos/{video_id}` | Retrieve status and the engine's progress, when available. |
| GET | `/v1/videos/{video_id}/content` | Download the generated video after the job is completed. |
| DELETE | `/v1/videos/{video_id}` | Cancel or delete the task on the creating instance. The engine controls cancellation and file cleanup. |

Video-generation deployments use the `video` model category. Use
`GET /v1/models?categories=video` to list available video routes. Video understanding
models remain in the `llm` category and use the Chat Completions API.

Upgrade the Server and Workers together before using the new category. Auto deployments classify known Diffusers video pipelines from `model_index.json`, independently of the deployment name. Explicit categories, including existing `image` selections, are preserved. Background reconciliation refreshes capabilities for `video` deployments and retries unavailable metadata with backoff. Select `Video` explicitly for an existing deployment or an unknown pipeline when needed.

The category does not declare support for reference images or videos; those inputs
still depend on the selected model.

Asynchronous video endpoints (`/v1/videos`, `/v1/videos/{video_id}`, `/v1/videos/{video_id}/content`) and the synchronous endpoint (`/v1/videos/sync`) are routed through the Higress model ingress. This requires Higress gateway mode to be enabled. Both GPUStack-managed instances and external providers that implement the OpenAI video protocol can be served through model routes.

Use the full video ID returned by GPUStack to check status, download content, or delete a task. When a creation response passes through Higress, the gateway wraps the engine's native task ID as a self-routing ID: `gpustack_<route_id>-<instance_id>_<origin_video_id>` for managed instances or `gpustack_<route_id>-provider-<provider_id>_<origin_video_id>` for external providers. Follow-up requests resolve the route, authenticate and authorize through gateway `ext-auth`, and pin to the creating instance or provider. When the instance is gone or the upstream engine has lost the task, a request can return HTTP 404.

For MiniMax H3 deployments, API callers send the target engine's native request parameters directly: SGLang Diffusion uses `task`, `conditions`, and `target`, while vLLM-Omni uses `extra_params` and engine-specific reference fields (`image_reference`, `video_reference`, `audio_reference`, `frame_indices`). The Video Playground translates its form controls into the selected target's native parameters before sending `POST /v1/videos`.

The Video Playground applies client-side upload limits of 1 MiB for images and 2 MiB for videos. API requests follow the selected inference engine's constraints. HTTP(S) references are fetched and validated by the inference engine, and the engine's network access and policies determine whether it can fetch private addresses.

## Anthropic-Compatible APIs

GPUStack provides the Anthropic-compatible [`/v1/messages` API](https://platform.claude.com/docs/en/api/messages/create).

### Usage

```bash
export GPUSTACK_API_KEY=your_api_key
curl http://your_gpustack_server_url/v1/messages \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -d '{
    "model": "qwen3",
    "messages": [
      {
        "role": "user",
        "content": "Hello!"
      }
    ],
    "max_tokens": 1024
  }'
```

## Jina-Compatible Rerank API

In the context of Retrieval-Augmented Generation (RAG), reranking refers to the process of selecting the most relevant information from retrieved documents or knowledge sources before presenting them to the user or utilizing them for answer generation.

Note that the OpenAI-compatible APIs **do not** provide a `rerank` endpoint. To fill this gap, GPUStack provides a [Jina-compatible Rerank API](https://jina.ai/reranker/) at the `/v1/rerank` path.

### Usage

#### cURL Example

```bash
export GPUSTACK_API_KEY=your_api_key
curl http://your_gpustack_server_url/v1/rerank \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $GPUSTACK_API_KEY" \
    -d '{
        "model": "bge-reranker-v2-m3",
        "query": "What is a panda?",
        "top_n": 3,
        "documents": [
            "hi",
            "it is a bear",
            "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, is a bear species endemic to China."
        ]
    }' | jq
```

Example output:

```json
{
  "model": "bge-reranker-v2-m3",
  "object": "list",
  "results": [
    {
      "document": {
        "text": "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, is a bear species endemic to China."
      },
      "index": 2,
      "relevance_score": 1.951932668685913
    },
    {
      "document": {
        "text": "it is a bear"
      },
      "index": 1,
      "relevance_score": -3.7347371578216553
    },
    {
      "document": {
        "text": "hi"
      },
      "index": 0,
      "relevance_score": -6.157620906829834
    }
  ],
  "usage": {
    "prompt_tokens": 69,
    "total_tokens": 69
  }
}
```

### Multimodal Rerank

For text-only requests, `POST /v1/rerank` takes a string `query` and a string array `documents`. When images are included, `query` can be a string or `{ "content": [...] }`, and `documents` uses an array of `{ "content": [...] }` objects when any document contains an image:

```bash
export GPUSTACK_API_KEY=your_api_key
curl http://your_gpustack_server_url/v1/rerank \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -d '{
    "model": "jina-reranker-m0",
    "top_n": 2,
    "query": {
      "content": [
        { "type": "image_url", "image_url": { "url": "https://example.com/query.png" } },
        { "type": "text", "text": "Find the matching chart" }
      ]
    },
    "documents": [
      {
        "content": [
          { "type": "image_url", "image_url": { "url": "https://example.com/doc-1.png" } }
        ]
      },
      {
        "content": [
          { "type": "text", "text": "Quarterly revenue summary" }
        ]
      }
    ]
  }'
```

| Backend | Requirement and Gateway Behavior |
| --- | --- |
| **vLLM** | Requires vLLM `>= 0.16.0` for multimodal `documents` arrays; earlier versions such as `0.13.0` only accept a single `documents` object or a plain string array. |
| **SGLang** | The GPUStack gateway automatically unwraps each `content` array and sets `return_documents: false` when omitted. |

## System One Decision API

Decision models — deployments in the `decision` category — answer the System One (Jev) decision contract instead of generating text: given a state and a set of questions, they return typed answers rather than completions. GPUStack exposes the contract at the `/v1/systemone` path.

The `model` field is required and takes the model route name, exactly like `/v1/chat/completions`. GPUStack resolves the model and passes the rest of the request body, and the whole response, through to the decision engine untouched.

### Usage

#### cURL Example

```bash
export GPUSTACK_API_KEY=your_api_key
curl http://your_gpustack_server_url/v1/systemone \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -d '{
      "model": "qwen3-decision-8b",
      "state": {
          "messages": [
              { "role": "user", "content": "Write a 200-word poem in Hungarian." }
          ]
      },
      "questions": {
          "model_selection": {
              "type": "choice",
              "instructions": "Pick the model best suited.",
              "criteria": {
                  "qwen3-8b": "Strong multilingual generation.",
                  "llama3-8b": "Faster, weaker multilingual."
              }
          }
      }
  }' | jq
```

Example output:

```json
{
  "model": "qwen3-decision-8b",
  "usage": {
    "input_tokens": 189,
    "output_tokens": 12
  },
  "answers": {
    "model_selection": {
      "type": "choice",
      "choice": "qwen3-8b",
      "confidence": 0.93,
      "probabilities": {
        "qwen3-8b": 0.93,
        "llama3-8b": 0.07
      }
    }
  }
}
```

A `state` is the situation the decision is made against — plain text or structured JSON such as chat messages. Each entry under `questions` maps a question id to a question definition, and three types are conventional:

| Type | Meaning | `criteria` | Answer field |
| --- | --- | --- | --- |
| `choice` | Pick one option | Option name → description | `choice` — the picked option name |
| `score` | Score the state against ordered levels | Ordered list of level descriptions | `score` — the level index |
| `noul` | Binary (yes/no) question | Optional descriptions for the `true` / `false` sides | `noul` — a boolean |

The answer for a question comes back under the same id in `answers`, carrying `confidence` and `probabilities` alongside the verdict. The question set is open in the contract — engines may accept further fields — and GPUStack validates only `model`, forwarding the rest verbatim. For deploying decision models, see [Using Decision Models](../using-models/using-decision-models.md).

## Other APIs

For other API types, GPUStack allows you to enable the **Generic Proxy** feature when deploying a model.

Once enabled, there are two ways to address the target model:

**Path-based form (recommended)** — encode the model route id directly in the URL as `/model/proxy/<model_route_id>/<upstream-path>`. No extra header is required:

```bash
export GPUSTACK_API_KEY=your_api_key
# Assume the model route id is 42.
curl http://your_gpustack_server_url/model/proxy/42/embed \
  -X POST \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -d '{"inputs": ["What is Deep Learning?", "Deep Learning is not..."]}'
```

**Header-based form (deprecated)** — send to `/model/proxy/<upstream-path>` and specify the target model via the `X-GPUStack-Model` header or the `model` field in the JSON body:

```bash
curl http://your_gpustack_server_url/model/proxy/embed \
  -X POST \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -H "X-GPUStack-Model: bge-m3" \
  -d '{"inputs": ["What is Deep Learning?", "Deep Learning is not..."]}'
```

The header-based form is retained for backward compatibility and will be removed in a future release; new integrations should use the path-based form.

For more details, see [Enable Generic Proxy](../user-guide/model-deployment-management.md#enable-generic-proxy).
