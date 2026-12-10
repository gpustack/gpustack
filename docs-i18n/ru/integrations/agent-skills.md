---
translation_status: translated
---

# Навыки агентов { #agent-skills }

## Подключение одним запросом { #one-prompt-bootstrap }

Замените пример URL адресом своего сервера GPUStack и вставьте запрос в Claude Code, Codex, OpenClaw или Antigravity.

```text
Read https://gpustack.example.com/llms.txt and follow its links on this server.
Help me connect to the read-only /mcp endpoint over Streamable HTTP using GPUSTACK_API_KEY from my environment.
Never ask me to paste a key into chat or print it. Verify access with tools/list.
Ask whether to read the skill online or install all four Markdown files locally, preserving references/.
Confirm the destination before writing files. Show the impact and get my explicit approval before every mutating REST request.
```

## Встроенные навыки { #bundled-skills }

| Навык | Включённые файлы | Описание |
| --- | --- | --- |
| `gpustack-model-management` | `SKILL.md`, `references/api.md`, `references/gotchas.md`, `references/openclaw.md` | Направляет агента при инспекции, развёртывании, масштабировании, перезапуске, настройке маршрутов, бенчмаркинге, откате и диагностике моделей GPUStack (включая разделение Prefill/Decode) с обязательным явным подтверждением пользователя перед каждым изменяющим запросом. |

## Конечные точки обнаружения и загрузки { #discovery-and-download-endpoints }

Для доступа к статической документации ключ API не нужен. Данные кластеров и арендаторов не публикуются.

- `GET /` указывает точку входа в заголовке ответа `Link: </llms.txt>; rel="describedby"`.
- `GET /llms.txt` возвращает руководство в формате [llms.txt v2.1](https://llmstxt.org/). Относительные ссылки отсчитываются от URL полученного файла.
- `GET /skills/<name>/<file_path>` возвращает файл Markdown, например `/skills/gpustack-model-management/SKILL.md`.

## Режимы работы { #operating-modes }

Навык `gpustack-model-management` поддерживает два рабочих процесса, оба независимы от встроенного [Ассистента](../user-guide/assistant.md) GPUStack:

1. **Чистый режим REST**: задайте `GPUSTACK_URL` (без завершающего слэша) и `GPUSTACK_API_KEY` (ключ с областью `management` или `*` для `/v2`). Задайте `GPUSTACK_INFERENCE_KEY`, если используете отдельный ключ с областью `inference` для проверки конечных точек обслуживания `/v1`.
2. **Режим MCP + Skill (рекомендуется)**: подключите агента к [MCP-серверу](mcp-server.md) GPUStack только для чтения по адресу `<gpustack-server-url>/mcp` с тем же ключом API управления и прочитайте навык `gpustack-model-management` онлайн или установите его локально. Агент использует инструменты `/mcp` для инспекции кластера, планирования развёртываний/PD, предварительного просмотра диффов, трассировки запросов, чтения ограниченных журналов, метрик и поиска по офлайн-документации, а к REST API обращается только для подтверждённых пользователем операций записи и проверок инференса.

!!! note

    Операции управления моделями, маршрутами, оценками, ревизиями и бенчмарками требуют ключа API **Владельца организации** или **Администратора платформы** с областью `management` (или `*`). Ключи администратора платформы без фиксированной организации могут передавать заголовок `X-Organization-Id: <org-id>` для выбора конкретной организации.

## Установка навыка { #install-the-skill }

### Прямая загрузка с вашего сервера GPUStack { #direct-download-from-your-gpustack-server }

Для операций чтения можно открыть файлы онлайн. Для ручной установки укажите в `skills_dir` каталог навыков агента. Для Claude Code это `$HOME/.claude/skills`, для OpenClaw — `$HOME/.openclaw/workspace/skills`. Команды перезапишут четыре одноимённых файла.

```bash
export GPUSTACK_URL="https://gpustack.example.com"
skills_dir="./.agents/skills"
name="gpustack-model-management"
(
  set -e
  mkdir -p "$skills_dir/$name/references"
  for file in SKILL.md references/api.md references/gotchas.md references/openclaw.md; do
    curl -fsS "$GPUSTACK_URL/skills/$name/$file" -o "$skills_dir/$name/$file"
  done
)
```

### Настройка переменных среды { #configure-environment-variables }

Экспортируйте учётные данные в оболочке перед запуском агента:

```bash
export GPUSTACK_URL="https://gpustack.example.com"
export GPUSTACK_API_KEY="gpustack_your_management_api_key"
# Optional: separate inference-scoped key for /v1 verification requests
export GPUSTACK_INFERENCE_KEY="gpustack_your_inference_api_key"
```

В OpenClaw вы также можете задать переменные среды в конфигурации OpenClaw в разделе `skills.entries`:

```json5
{
  skills: {
    entries: {
      "gpustack-model-management": {
        enabled: true,
        env: {
          GPUSTACK_URL: "https://gpustack.example.com",
          GPUSTACK_API_KEY: "gpustack_your_management_api_key",
        },
      },
    },
  },
}
```

Чтобы также использовать модель, развёрнутую в GPUStack, в качестве базовой LLM для Claude Code или OpenClaw, см. [Интеграция с Claude Code](integrate-with-claude-code.md) и [Интеграция с OpenClaw](integrate-with-openclaw.md).

## Процесс подтверждения и корреляция аудита { #approval-workflow-and-audit-correlation }

Навык предписывает агенту запрашивать подтверждение. GPUStack проверяет права доступа к REST API, но не может проверить, одобрил ли пользователь запрос в чате. Выдайте ключ API с минимальными правами и настройте подтверждение действий в самом агенте.

- **Операции только для чтения без дополнительного подтверждения**: `GET`-запросы, вызовы инструментов `/mcp` и оценка размещения только для чтения (`POST /v2/model-evaluations`).
- **Явное подтверждение перед каждым изменением**: перед отправкой любого другого запроса `POST`, `PUT`, `DELETE` или остановки бенчмарка (`PATCH /v2/benchmarks/{id}/state`) агент показывает целевую организацию и ресурс, точные параметры или дифф конфигурации, а также ожидаемое влияние (перезапуски, простой, выделение GPU или нагрузку от бенчмарка), после чего ждёт явного подтверждения.
- **Никаких слепых повторов**: при тайм-аутах или неоднозначных ответах агент сначала считывает актуальное состояние ресурса, а не повторяет запросы создания, перезапуска, отката или изменения бенчмарка.
- **Заголовки аудита**: навык предписывает внешним агентам добавлять заголовки:
  - `X-GPUStack-Source: external-agent`
  - `X-GPUStack-Correlation-Id: <uuid>` (необязательно — для связывания нескольких запросов в рамках одного рабочего процесса)

Механизм `ManagementAudit` в GPUStack записывает эти клиентские метаданные корреляции вместе с проверенным на сервере субъектом, организацией, целевым ресурсом и результатом операций изменения (включая создание, обновление, перезапуск, удаление модели, откат ревизии и изменения маршрутов).

Оба заголовка задаёт клиент. Они помогают связать запросы, но не доказывают личность отправителя или наличие согласия пользователя. Повторное использование идентификатора не защищает от повторных записей. В примере ниже предполагается, что вы одобрили обновление модели и сохранили тело запроса в `approved-update.json`. Укажите в `MODEL_ID` идентификатор проверенной модели, а в `REVIEWED_UPDATED_AT` — точное значение `updated_at` из ответа `GET /v2/models/{id}`, на основе которого вы одобрили изменение.

```bash
curl -fsS -X PUT "$GPUSTACK_URL/v2/models/$MODEL_ID" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -H "X-GPUStack-Expected-Updated-At: $REVIEWED_UPDATED_AT" \
  -H "Content-Type: application/json" \
  -H "X-GPUStack-Source: external-agent" \
  -H "X-GPUStack-Correlation-Id: 550e8400-e29b-41d4-a716-446655440000" \
  --data-binary @approved-update.json
```

## Связанная документация { #related-documentation }

- [MCP-сервер](mcp-server.md) — подключите внешние агенты к конечной точке GPUStack `/mcp` по протоколу Streamable HTTP только для чтения.
- [Ассистент](../user-guide/assistant.md) — используйте встроенного Ассистента GPUStack в веб-интерфейсе.
- [Управление ключами API](../user-guide/api-key-management.md) — создайте ключи API с областями `management` и `inference`.
