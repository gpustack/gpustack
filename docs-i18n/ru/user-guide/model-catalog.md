---
translation_status: translated
---

# Каталог моделей { #model-catalog }

Каталог моделей — это указатель моделей, настроенных с помощью GPUStack.

## Обзор моделей { #browse-models }

Вы можете просмотреть каталог моделей, перейдя на страницу `Catalog`. Вы можете фильтровать модели по названию и категории. На следующем снимке экрана показана страница каталога моделей:

![Каталог моделей](../assets/model-catalog.png)

## Развертывание модели из каталога { #deploy-a-model-from-the-catalog }

Вы можете развернуть модель из Каталога моделей, щелкнув карточку модели. Появится страница конфигурации развертывания модели. Вы можете просмотреть и настроить конфигурацию развертывания и нажать кнопку `Save`, чтобы развернуть модель.

## Настройка каталога моделей { #customize-model-catalog }

Вы можете настроить каталог моделей, предоставив файл YAML через конфигурацию сервера GPUStack, используя флаг `--model-catalog-file`. Он принимает либо локальный путь к файлу, либо URL-адрес. Схему можно найти во встроенном файле каталога модели [здесь](https://github.com/gpustack/gpustack/blob/main/gpustack/assets/model-catalog.yaml).

Чтобы настроить каталог без перезапуска сервера, вместо этого настройте источник каталога — ваш документ заменяет упакованный каталог, и ящик передает вам этот каталог, с которого можно начать. См. [Обновления контента OTA](ota-content-updates.md).

Чтобы дополнить каталог платформы, а не заменить его, укажите в документе `include_platform_entries: true`. Тогда его наборы моделей, черновые модели и рецепты объединяются по имени с официальным каталогом (или со встроенным, пока официальный не загружен), а официальные записи продолжают обновляться. Если оба называют один и тот же набор моделей, их спецификации объединяются; если одну и ту же черновую модель или рецепт — используется ваш вариант.

Ниже приведен пример YAML-файла пользовательского каталога моделей:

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

### Использование каталога моделей в средах с воздушным зазором { #using-model-catalog-in-air-gapped-environments }

Встроенный каталог моделей использует модели Hugging Face или ModelScope. Если вы используете GPUStack в изолированной среде без доступа к Интернету, вы можете настроить каталог моделей для использования источника модели с локальным путем. Вот пример:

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

### Рецепты развертывания { #deployment-recipes }

Рецепты развертывания — это конфигурации, которые форма развертывания предлагает для модели наряду со спецификациями самого каталога: для каждой указаны бэкенд, версия, параметры и оборудование, для которых она написана; они импортируются из vLLM Recipes и SGLang Cookbook. Рецепты поставляются вместе с каталогом: встроенный и официальный каталоги приносят документ рецептов, опубликованный рядом с ними ([`model-recipes.yaml`](https://github.com/gpustack/gpustack/blob/main/gpustack/assets/model-recipes.yaml)), а официальные рецепты обновляются отдельно от официального каталога.

Ваш собственный каталог может перечислить рецепты в `recipes`; каждый следует схеме этого документа:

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

Действующие рецепты выбираются в том же порядке, что и каталог: ваш собственный каталог, затем официальный, затем встроенный, — но только среди каталогов, содержащих рецепты. Собственный каталог без рецептов меняет только список моделей, и официальные или встроенные рецепты продолжают действовать. Каталог с рецептами заменяет их, если только в нем не указано `include_platform_entries: true`: тогда его рецепты объединяются с официальными или встроенными.

Поля рецепта перечислены в разделе [Схема каталога моделей](#model-catalog-schema).

### Схема каталога моделей { #model-catalog-schema }

YAML-файл каталога моделей содержит следующие разделы:

- `draft_models`: Список черновых моделей для спекулятивного декодирования.
- `model_sets`: список протестированных и оптимизированных наборов моделей.
- `recipes`: необязательно. Ваши собственные рецепты развертывания; см. [Рецепты развертывания](#deployment-recipes).
- `include_platform_entries`: необязательно. Значение `true` добавляет записи документа к каталогу платформы вместо его замены; см. [Настройка каталога моделей](#customize-model-catalog).

Каждая черновая модель имеет следующие поля:

| Поле | Тип | Описание |
|---------------------|---------------|-------------------------------------------------------------------------------------------------|
| name                | string        | Имя черновой модели.                                                                    |
| algorithm           | string        | Алгоритм спекулятивного декодирования модели. В настоящее время поддерживается только eagle3.                                                    |
| source              | string        | Источник модели (например,huggingface, model_scope).                                               |
| huggingface_repo_id | string        | Идентификатор репозитория Hugging Face модели (если источником является HuggingFace).                            |
| model_scope_model_id  | string        | Идентификатор репозитория ModelScope модели (если источником является model_scope).                              |

Каждый набор моделей имеет следующие поля:

| Поле | Тип | Описание |
|---------------------|---------------|-------------------------------------------------------------------------------------------------|
| name                | string        | Имя модели.                                                                      |
| description         | string        | Краткое описание модели.                                                           |
| home                | string        | URL-адрес домашней страницы модели.                                                              |
| icon                | string        | URL-адрес значка модели.                                                                  |
| categories          | list of str   | Список категорий, к которым принадлежит модель.                                                  |
| capabilities        | list of str   | Список возможностей модели.                                                       |
| size                | int           | Размер модели в миллиардах параметров.                                                                 |
| licenses            | list of str   | список лицензий модели.                                                              |
| release_date        | string        | Дата выпуска модели в формате ГГГГ-ММ-ДД.                                         |
| experimental       | boolean       | Необязательное поле. При значении `true` у записи в каталоге отображается метка «Экспериментальная». При значении `false`, `null` или отсутствии поля метка скрыта. Поле используется только для отображения метки. |
| specs               | list of spec  | Список спецификаций развертывания модели. |


Каждая спецификация развертывания имеет следующие поля:

| Поле | Тип | Описание |
|---------------------|---------------|-------------------------------------------------------------------------------------------------|
| mode                | string        | GPUStack предоставляет как обычный, так и оптимизированный режимы для различных вариантов использования, включая пропускную способность, задержку и стандартные сценарии. Пользователи также могут определять собственные режимы по мере необходимости. |
| quantization        | string        | Тип квантования (например, FP16, FP8, INT8).                                               |
| gpu_filters         | dict          | Фильтры графического процессора для указания совместимых графических процессоров.                                                  |

Другие поля в спецификации развертывания аналогичны полям API модели. Более подробную информацию см. в документации [API Reference](../api-reference.md).

Каждый рецепт содержит следующие поля. Поля с пометкой *Generated* заполняются синхронизацией рецептов, и в рецепте, написанном вручную, их можно опустить.

| Поле | Тип | Описание |
| --- | --- | --- |
| name | string | Репозиторий модели, например `Qwen/Qwen3-8B`. Уникально среди рецептов. |
| title | string | Отображаемое имя. |
| description | string | Необязательно. Краткое описание. |
| categories | list of str | Необязательно. Как в наборе моделей, например `llm`. |
| models | list of model | Чекпоинты, которые развертывают конфигурации. С ними сопоставляется модель, указанная при развертывании. |
| variants | list of variant | Конфигурации, доступные для развертывания. |
| features | list of feature | Необязательно. Части конфигураций, которые можно включить или выключить при развертывании. |
| strategies | map of str to str | Необязательно. Каждый идентификатор стратегии, используемый конфигурациями, и что она делает. |
| notes | list of note | Необязательно. Примечания, показываемые с рецептом: `title`, `body`, а также идентификаторы `hardware` и `backend`, к которым они относятся. |
| upstream | list of source | Необязательно. Страницы, из которых взят рецепт (`source`, `url`), показываются как указание авторства. |
| icon, home, licenses, size, activated_size, size_unit, capabilities |  | Необязательно. Что показывает карточка каталога для модели, не входящей ни в один набор моделей, как в наборе моделей. |
| modelscope_ids | map of str to str | *Generated.* Каждый репозиторий Hugging Face, который рецепт развертывает или загружает, и его идентификатор в ModelScope: его развертывает кластер, которому доступен только ModelScope. |
| first_synced_at, model_created_at | date | *Generated.* Когда синхронизация впервые импортировала рецепт и когда был создан его репозиторий. |

Каждая модель рецепта содержит следующие поля:

| Поле | Тип | Описание |
| --- | --- | --- |
| repo_id | string | Репозиторий чекпоинта. |
| fingerprint | string | *Generated.* Хеш полей архитектуры и размера из его `config.json`, по которому локальная копия, дообученная модель или квантизация другого издателя распознаются как эта модель. |
| quantization_key | string | *Generated.* Способ хранения весов, прочитанный из его `config.json`. |

Каждая конфигурация рецепта содержит следующие поля:

| Поле | Тип | Описание |
| --- | --- | --- |
| name | string | Уникально в пределах рецепта. |
| backend | string | Бэкенд инференса, например `vLLM`, `SGLang`. |
| backend_version | string | Необязательно. Ограничение версии, например `>=0.30.0`. Используется самая новая версия в кластере, удовлетворяющая ему; если не указано, подходит любая версия. |
| repo_id | string | Чекпоинт, который она развертывает. |
| source | string | Необязательно. Хаб, на котором находится `repo_id`: `huggingface` (по умолчанию) или `model_scope`. |
| quantization | string | Необязательно. Отображаемая точность, например `fp8`. |
| label, description | string | Необязательно. Имя чекпоинта, если оно говорит больше, чем точность, и его описание. |
| vram_gb | int | Необязательно. Требуемая память GPU. Конфигурация, которой нужно больше, чем есть вместе у крупнейших воркеров (столько, сколько она занимает), предлагается как недоступная для развертывания. |
| mode | string | Необязательно. Цель оптимизации: `latency`, `throughput` или `balanced`. |
| strategy, strategy_label | string | Необязательно. Способ размещения модели, например `single_node_tp`, и отображаемое имя. |
| hardware | hardware | Необязательно. Карта, для которой она написана, и сколько их занимает одна реплика. Если не указано, предлагается для любого оборудования. |
| backend_parameters | list of str | Параметры бэкенда в виде `--flag=value`. |
| env | map of str to str | Необязательно. Переменные окружения. |
| disaggregation | disaggregation | Необязательно. Prefill и decode обслуживаются отдельными участниками: PD `mode` GPUStack для развертывания, например `vllm-nixl`, и его `roles`. Параметры и переменные окружения выше используются в обеих ролях, а `hardware` описывает обе роли вместе. |
| features | list of str | Необязательно. Имена функций рецепта (этого бэкенда), которые она может включить. |
| default_features | list of str | Необязательно. Функции, включенные по умолчанию. |
| default_modes | map of str to str | Необязательно. Для функции с режимами — режим, с которого она начинается в этой конфигурации, приоритетнее `default_mode` функции. |
| verification | string | *Generated.* Кто запускал ее в таком виде: `upstream-verified`, `upstream-supported` или `upstream-provided`. Рецепт из вашего собственного каталога показывается как `custom-provided`, что бы в нем ни было указано, как и спецификации наборов моделей в нем. |
| origin | origin | Откуда она взята: `source` (показывается как указание авторства) и, необязательно, `url`, `ref`, а также имена `hardware`, `strategy` и `variant` в исходном проекте. |

Оборудование конфигурации содержит следующие поля:

| Поле | Тип | Описание |
| --- | --- | --- |
| id, label | string | Идентификатор карты и отображаемое имя. |
| vendor | string | Производитель GPU, как его сообщают воркеры: `nvidia`, `amd`, `ascend` или `thead`. |
| vendor_variant | string | Необязательно. Для Ascend — вариант CANN: `910b`, `a3` или `950`. |
| gpu_names | list of str | Необязательно. Шаблоны, сопоставляемые с именем устройства, например `H200*`; если не указано, подходит любая карта этого производителя. |
| gpu_count | int | Сколько карт одна реплика занимает на каждом воркере, который она охватывает. |
| worker_count | int | Необязательно. Сколько воркеров охватывает одна реплика; при значении больше одного она развертывается с `distributed_inference_across_workers`. По умолчанию `1`. |
| memory_gb | int | Необязательно. Память одной карты, только для отображения. |

Каждая роль в disaggregation конфигурации имеет следующие поля:

| Поле | Тип | Описание |
| --- | --- | --- |
| name | string | `prefill` или `decode`. Router PD-режима GPUStack добавляет сам. |
| gpu_count | int | Сколько карт участник роли занимает на каждом воркере, который он охватывает. |
| worker_count | int | Необязательно. Сколько воркеров охватывает участник. По умолчанию `1`. |
| backend_parameters, env | list / map | Необязательно. Что роль использует помимо параметров и переменных окружения конфигурации. |

Каждая функция рецепта содержит следующие поля:

| Поле | Тип | Описание |
| --- | --- | --- |
| name | string | Уникально для бэкенда; то, что указывает `features` конфигурации. |
| backend | string | Бэкенд, к которому она относится. |
| description | string | Необязательно. Что она делает. |
| default | bool | Необязательно. Включена ли она по умолчанию, если конфигурация не задает собственных значений по умолчанию. По умолчанию `true`. |
| args, env | list / map | Необязательно. Параметры и переменные окружения, добавляемые, пока она включена. |
| modes | list of mode | Необязательно. Другие способы ее включения, у каждого свои `name`, `label`, `description`, а также `args` и `env`; пока функция включена, выбирается один из них. |
| default_mode | string | Необязательно. Режим, с которого она начинается, если конфигурация не указывает режим. |
