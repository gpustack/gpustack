---
translation_status: translated
---

# API вывода { #inference-apis }

!!! note

    Примерно в течение 1 секунды после первого перехода нового развертывания (или группы разделения Prefill/Decode) в состояние `RUNNING` шлюз ещё применяет вновь созданный маршрут и upstream-кластер. Запросы в это короткое окно могут получить HTTP `503`; клиентам следует выполнять стандартные повторные попытки при получении `503`.

## API-интерфейсы, совместимые с OpenAI { #openai-compatible-apis }

GPUStack предоставляет [OpenAI-совместимые API](https://platform.openai.com/docs/api-reference) в конечной точке `/v1`.

Вы можете интегрировать и использовать модели, развернутые на GPUStack, с любым приложением или платформой, поддерживающей OpenAI-совместимый API, просто указав его на OpenAI-совместимую конечную точку GPUStack.

Когда GPUStack Server проксирует multipart-запросы, например для транскрибации аудио или редактирования изображений, общий парсер сохраняет формат multipart даже для форм только с текстом и сохраняет повторяющиеся поля.

### Поддерживаемые конечные точки { #supported-endpoints }

Поддерживаются следующие конечные точки API:

- [x] [Список моделей](https://platform.openai.com/docs/api-reference/models/list)
- [x] [Получить модель](https://platform.openai.com/docs/api-reference/models/retrieve)
- [x] [Создать завершение](https://platform.openai.com/docs/api-reference/completions/create)
- [x] [Завершение создания чата](https://platform.openai.com/docs/api-reference/chat/create)
- [x] [Создать ответ](https://platform.openai.com/docs/api-reference/responses/create)
- [x] [Создать эмбеддинги](https://platform.openai.com/docs/api-reference/embeddings/create)
- [x] [Создать изображение](https://platform.openai.com/docs/api-reference/images/create)
- [x] [Создать редактирование изображения](https://platform.openai.com/docs/api-reference/images/createEdit)
- [x] [Создать речь](https://platform.openai.com/docs/api-reference/audio/createSpeech)
- [x] [Создать транскрипцию](https://platform.openai.com/docs/api-reference/audio/createTranscription)

### Использование { #usage }

#### Пример cURL { #curl-example }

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

### Мультимодальные эмбеддинги { #multimodal-embeddings }

Для текстовых запросов `POST /v1/embeddings` использует стандартное поле `input`. Если хотя бы одна запись содержит изображение, клиенты и Песочница эмбеддингов отправляют двумерный пакет `messages`, где каждая запись представляет собой одноходовой диалог с частями контента `text` и/или `image_url`:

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

| Бэкенд | Требования и поведение шлюза |
| --- | --- |
| **vLLM** | Для пакетного двумерного формата `messages` требуется vLLM `>= 0.24.0`; более ранние версии принимают только один диалог. |
| **SGLang** | Шлюз GPUStack автоматически преобразует пакетный `messages` (не более одного изображения на запись) в массив объектов `input` для SGLang (`[{ "text": "...", "image": "..." }]`). |

### Генерация видео { #video-generation }

Асинхронные задачи генерации видео доступны на движках инференса с поддержкой видеопротокола OpenAI, например SGLang Diffusion и vLLM-Omni.

| Метод | Конечная точка | Назначение |
| --- | --- | --- |
| POST | `/v1/videos` | Создаёт асинхронную задачу с помощью `application/json` или `multipart/form-data`. Укажите маршрут модели в `model`, а текст промпта в `prompt`. |
| POST | `/v1/videos/sync` | Multipart-эндпоинт для совместимости с движками, которые реализуют синхронную генерацию. Укажите маршрут модели в `model` и передайте нативные параметры, которые поддерживает движок, чтобы получить готовое видео в том же ответе. |
| GET | `/v1/videos/{video_id}` | Получение состояния задачи и прогресса, если движок его предоставляет. |
| GET | `/v1/videos/{video_id}/content` | Загрузка видео после завершения генерации. |
| DELETE | `/v1/videos/{video_id}` | Отменяет или удаляет задачу в создавшем её экземпляре. Отмена и очистка файлов зависят от движка. |

Развертывания для генерации видео используют категорию `video`. Запрос `GET /v1/models?categories=video` возвращает доступные видеомаршруты. Модели понимания видео остаются в категории `llm` и используют Chat Completions API.

Перед использованием новой категории обновите Server и Worker вместе. Развертывания Auto определяют известные видеопайплайны Diffusers по `model_index.json`, независимо от имени развертывания. Явно выбранные категории, включая существующую `image`, сохраняются. Фоновое согласование обновляет метаданные возможностей развертываний `video` и повторяет неудачные обращения с задержкой. Для существующего развертывания или неизвестного пайплайна при необходимости явно выберите `Video`.

Категория не означает поддержку референсных изображений или видео: допустимые входные данные зависят от выбранной модели.

Асинхронные конечные точки видео (`/v1/videos`, `/v1/videos/{video_id}`, `/v1/videos/{video_id}/content`) и синхронная конечная точка (`/v1/videos/sync`) маршрутизируются через модельный Ingress Higress. Для их работы должен быть включён шлюз Higress. Через маршруты моделей можно обслуживать как управляемые экземпляры GPUStack, так и внешних провайдеров, поддерживающих видеопротокол OpenAI.

Для проверки статуса, скачивания видео и удаления задачи используйте полный ID видео, возвращённый GPUStack. Когда ответ на создание задачи проходит через Higress, шлюз оборачивает исходный ID движка в самомаршрутизируемый ID: `gpustack_<route_id>-<instance_id>_<origin_video_id>` для управляемых экземпляров или `gpustack_<route_id>-provider-<provider_id>_<origin_video_id>` для внешних провайдеров. Последующие запросы определяют маршрут, проходят аутентификацию и авторизацию через `ext-auth` шлюза и закрепляются за создавшим задачу экземпляром или провайдером. Если экземпляр удалён или движок потерял задачу, запрос может вернуть HTTP 404.

Для развёртываний MiniMax H3 клиенты API передают нативные параметры целевого движка напрямую: SGLang Diffusion использует `task`, `conditions` и `target`, а vLLM-Omni — `extra_params` и собственные поля референсов (`image_reference`, `video_reference`, `audio_reference`, `frame_indices`). Video Playground преобразует параметры формы в нативный формат выбранного движка перед отправкой `POST /v1/videos`.

Video Playground ограничивает размер загрузок на стороне клиента: 1 MiB для изображений и 2 MiB для видео. API-запросы следуют ограничениям выбранного движка инференса. HTTP(S)-референсы получает и проверяет движок инференса; доступ к частным адресам зависит от сетевого доступа и политик движка.

## API, совместимые с Anthropic { #anthropic-compatible-apis }

GPUStack предоставляет Anthropic-совместимый API [`/v1/messages` API](https://platform.claude.com/docs/en/api/messages/create).

### Использование { #usage_1 }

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

## Jina-совместимый API реранга { #jina-compatible-rerank-api }

В контексте поисково-дополненной генерации (RAG) под реранжированием понимается процесс выбора наиболее актуальной информации из извлеченных документов или источников знаний перед ее представлением пользователю или использованием для генерации ответов.

Обратите внимание, что OpenAI-совместимые API **не предоставляют** конечную точку `rerank`. Чтобы восполнить этот пробел, GPUStack предоставляет [Jina-совместимый API Rerank](https://jina.ai/reranker/) по пути `/v1/rerank`.

### Использование { #usage_2 }

#### Пример cURL { #curl-example_1 }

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

Пример вывода:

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

### Мультимодальное переранжирование { #multimodal-rerank }

Для текстовых запросов `POST /v1/rerank` принимает строковый `query` и массив строк `documents`. При наличии изображений `query` может быть строкой или `{ "content": [...] }`, а `documents` использует массив объектов `{ "content": [...] }`, если хотя бы один документ содержит изображение:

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

| Бэкенд | Требования и поведение шлюза |
| --- | --- |
| **vLLM** | Для мультимодального массива `documents` требуется vLLM `>= 0.16.0`; более ранние версии, такие как `0.13.0`, принимают только один объект `documents` или массив обычных строк. |
| **SGLang** | Шлюз GPUStack автоматически разворачивает каждый массив `content` и задаёт `return_documents: false`, если параметр не указан. |

## System One API принятия решений { #system-one-decision-api }

Модели принятия решений — развертывания в категории `decision` — отвечают по контракту System One (Jev), а не генерируют текст: получив state и набор questions, они возвращают типизированные ответы, а не дополнения. GPUStack предоставляет этот контракт по пути `/v1/systemone`.

Поле `model` обязательно и принимает имя маршрута модели, точно как в `/v1/chat/completions`. GPUStack разрешает модель и передает остальную часть тела запроса и весь ответ движку решений без изменений.

### Использование { #usage_3 }

#### Пример cURL { #curl-example_2 }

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

Пример вывода:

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

`state` — ситуация, относительно которой принимается решение: простой текст или структурированный JSON, например сообщения чата. Каждая запись в `questions` сопоставляет идентификатор вопроса с его определением; распространены три типа:

| Тип | Значение | `criteria` | Поле ответа |
| --- | --- | --- | --- |
| `choice` | Выбрать один вариант | Имя варианта → описание | `choice` — имя выбранного варианта |
| `score` | Оценить state по упорядоченным уровням | Упорядоченный список описаний уровней | `score` — индекс уровня |
| `noul` | Бинарный вопрос (да/нет) | Необязательные описания сторон `true` / `false` | `noul` — логическое значение |

Ответ на вопрос возвращается в `answers` под тем же идентификатором, вместе с вердиктом несутся `confidence` и `probabilities`. Набор вопросов в контракте открыт — движки могут принимать дополнительные поля — а GPUStack проверяет только `model`, остальное пересылает без изменений. О развертывании моделей принятия решений см. [Использование моделей принятия решений](../using-models/using-decision-models.md).

## Другие API { #other-apis }

Для других типов API GPUStack позволяет включить функцию **Generic Proxy** при развертывании модели.

После включения существует два способа обращения к целевой модели:

**Форма на основе пути (рекомендуется)** — закодируйте идентификатор маршрута модели непосредственно в URL-адресе как `/model/proxy/<model_route_id>/<upstream-path>`. Дополнительный заголовок не требуется:

```bash
export GPUSTACK_API_KEY=your_api_key
# Assume the model route id is 42.
curl http://your_gpustack_server_url/model/proxy/42/embed \
  -X POST \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -d '{"inputs": ["What is Deep Learning?", "Deep Learning is not..."]}'
```

**Форма на основе заголовка (устарела)** — отправьте на `/model/proxy/<upstream-path>` и укажите целевую модель через заголовок `X-GPUStack-Model` или поле `model` в теле JSON:

```bash
curl http://your_gpustack_server_url/model/proxy/embed \
  -X POST \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -H "X-GPUStack-Model: bge-m3" \
  -d '{"inputs": ["What is Deep Learning?", "Deep Learning is not..."]}'
```

Форма на основе заголовка сохранена для обратной совместимости и будет удалена в будущем выпуске; новые интеграции должны использовать форму на основе пути.

Более подробную информацию см. в разделе [Включить универсальный прокси](../user-guide/model-deployment-management.md#enable-generic-proxy).
