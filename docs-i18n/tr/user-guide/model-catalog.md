---
translation_status: translated
---

# Model Kataloğu { #model-catalog }

Model Kataloğu, GPUStack ayarlı modellerin bir indeksidir.

## Modellere Göz Atın { #browse-models }

`Catalog` sayfasına giderek Model Kataloğuna göz atabilirsiniz. Modelleri ada ve kategoriye göre filtreleyebilirsiniz. Aşağıdaki ekran görüntüsü Model Kataloğu sayfasını göstermektedir:

![Model Kataloğu](../assets/model-catalog.png)

## Katalogdan Bir Model Dağıtın { #deploy-a-model-from-the-catalog }

Model kartına tıklayarak Model Kataloğundan bir modeli dağıtabilirsiniz. Bir model dağıtım yapılandırma sayfası görünecektir. Dağıtım yapılandırmasını inceleyip özelleştirebilir ve modeli dağıtmak için `Save` düğmesine tıklayabilirsiniz.

## Model Kataloğunu Özelleştir { #customize-model-catalog }

`--model-catalog-file` işaretini kullanarak GPUStack sunucu yapılandırması aracılığıyla bir YAML dosyası sağlayarak Model Kataloğunu özelleştirebilirsiniz. Yerel bir dosya yolunu veya bir URL'yi kabul eder. Şema için yerleşik model kataloğu dosyasına [buradan](https://github.com/gpustack/gpustack/blob/main/gpustack/assets/model-catalog.yaml) başvurabilirsiniz.

Sunucuyu yeniden başlatmadan kataloğu özelleştirmek için bunun yerine bir katalog kaynağı yapılandırın; belgeniz paketlenmiş kataloğun yerini alır ve çekmece, başlamanız için size o kataloğu verir. Bkz. [OTA İçerik Güncellemeleri](ota-content-updates.md).

Platformun kataloğunu değiştirmek yerine ona eklemek için belgenizde `include_platform_entries: true` ayarlayın. Belgenin model kümeleri, taslak modelleri ve tarifleri adlarına göre resmi katalogla (resmi katalog henüz alınmadıysa yerleşik katalogla) birleşir ve resmi girdiler güncellenmeye devam eder. İki taraf aynı model kümesini adlandırdığında belirtimleri birleşir; aynı taslak modeli veya tarifi adlandırdığında sizinki kullanılır.

Aşağıda özel bir model kataloğu YAML dosyası örneği verilmiştir:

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

### Model Kataloğunun Hava Boşluklu Ortamlarda Kullanımı { #using-model-catalog-in-air-gapped-environments }

Yerleşik model kataloğu, modelleri Hugging Face veya ModelScope'tan alır. GPUStack'i internet erişimi olmayan, hava boşluklu bir ortamda kullanıyorsanız, model kataloğunu yerel yol model kaynağı kullanacak şekilde özelleştirebilirsiniz. İşte bir örnek:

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

### Dağıtım Tarifleri { #deployment-recipes }

Dağıtım tarifleri, dağıtım formunun bir model için kataloğun kendi belirtimlerinin yanında sunduğu yapılandırmalardır: her biri hangi arka uç, sürüm, parametreler ve donanım için yazıldığını belirtir ve vLLM Recipes ile SGLang Cookbook'tan içe aktarılır. Tarifler katalogla birlikte gelir: yerleşik ve resmi kataloglar, yanlarında yayımlanan tarif belgesini ([`model-recipes.yaml`](https://github.com/gpustack/gpustack/blob/main/gpustack/assets/model-recipes.yaml)) getirir ve resmi tarifler resmi katalogdan ayrı olarak güncellenir.

Kendi kataloğunuz tarifleri `recipes` altında listeleyebilir; her biri bu belgenin şemasına uyar:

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

Hangi tariflerin geçerli olacağı katalogla aynı sırayı izler — kendi kataloğunuz, ardından resmi katalog, ardından yerleşik katalog — ancak yalnızca tarif içeren kataloglar arasında. Tarif listelemeyen kendi kataloğunuz yalnızca listelenen modelleri değiştirir ve resmi ya da yerleşik tarifler geçerli kalır. Tarif listeleyen bir katalog bunların yerini alır; ancak `include_platform_entries: true` ayarlıysa tarifleri resmi ya da yerleşik tariflerle birleşir.

Bir tarifin alabileceği alanlar [Model Katalog Şeması](#model-catalog-schema) bölümünde listelenmiştir.

### Model Katalog Şeması { #model-catalog-schema }

Model Kataloğu YAML dosyası şu bölümleri içerir:

- `draft_models`: Spekülatif kod çözmeye yönelik taslak modellerin listesi.
- `model_sets`: Test edilen ve optimize edilen model setlerinin listesi.
- `recipes`: İsteğe bağlı. Kendi dağıtım tarifleriniz; bkz. [Dağıtım Tarifleri](#deployment-recipes).
- `include_platform_entries`: İsteğe bağlı. `true` olarak ayarlandığında belgenin girdileri platformun kataloğunun yerine geçmek yerine ona eklenir; bkz. [Model Kataloğunu Özelleştir](#customize-model-catalog).

Her taslak modelde aşağıdaki alanlar bulunur:

| Alan | Tür | Açıklama |
|---------------------|---------------|-------------------------------------------------------------------------------------------------|
| name                | string        | Taslak modelin adı.                                                                    |
| algorithm           | string        | Modelin spekülatif kod çözme algoritması. Şu anda yalnızca Eagle3 desteklenmektedir.                                                    |
| source              | string        | Modelin kaynağı (ör. huggingface, model_scope).                                               |
| huggingface_repo_id | string        | Modelin Hugging Face veri deposu kimliği (kaynak huggingface ise).                            |
| model_scope_model_id  | string        | Modelin ModelScope veri havuzu kimliği (kaynak model_scope ise).                              |

Her model seti aşağıdaki alanlara sahiptir:

| Alan | Tür | Açıklama |
|---------------------|---------------|-------------------------------------------------------------------------------------------------|
| name                | string        | Modelin adı.                                                                      |
| description         | string        | Modelin kısa açıklaması.                                                           |
| home                | string        | Modelin ana sayfa URL'si.                                                              |
| icon                | string        | Modelin simge URL'si.                                                                  |
| categories          | list of str   | Modelin ait olduğu kategorilerin listesi.                                                  |
| capabilities        | list of str   | Modelin yeteneklerinin listesi.                                                       |
| size                | int           | Modelin milyarlarca parametre cinsinden boyutu.                                                                 |
| licenses            | list of str   | Modelin lisanslarının listesi.                                                              |
| release_date        | string        | Modelin YYYY-AA-GG formatında çıkış tarihi.                                         |
| experimental       | boolean       | İsteğe bağlıdır. `true` olarak ayarlandığında katalog öğesinde “Deneysel” rozeti gösterilir. Değer `false` veya `null` olduğunda ya da alan belirtilmediğinde rozet gösterilmez. Bu alan yalnızca görüntüleme amaçlıdır. |
| specs               | list of spec  | Model için dağıtım spesifikasyonlarının listesi. |


Her dağıtım özelliği aşağıdaki alanlara sahiptir:

| Alan | Tür | Açıklama |
|---------------------|---------------|-------------------------------------------------------------------------------------------------|
| mode                | string        | GPUStack, üretim, gecikme ve standart senaryolar dahil olmak üzere farklı kullanım durumları için hem geleneksel hem de optimize edilmiş modlar sağlar. Kullanıcılar ayrıca gerektiği gibi özel modları da tanımlayabilir. |
| quantization        | string        | Niceleme türü (örn. FP16, FP8, INT8).                                               |
| gpu_filters         | dict          | Uyumlu GPU'ları belirtmek için GPU filtreleri.                                                  |

Dağıtım spesifikasyonundaki diğer alanlar, model API alanlarına benzer. Daha fazla ayrıntı için [API Referansı](../api-reference.md) belgelerine bakın.

Her tarif şu alanlara sahiptir. *Generated* olarak işaretlenen alanlar tarif eşitlemesi tarafından doldurulur ve elle yazılan bir tarifte atlanabilir.

| Alan | Tür | Açıklama |
| --- | --- | --- |
| name | string | Modelin deposu, örneğin `Qwen/Qwen3-8B`. Tarifler arasında benzersizdir. |
| title | string | Gösterilen ad. |
| description | string | İsteğe bağlı. Kısa bir açıklama. |
| categories | list of str | İsteğe bağlı. Bir model kümesinde olduğu gibi, örneğin `llm`. |
| models | list of model | Yapılandırmaların dağıttığı kontrol noktaları. Bir dağıtımın belirttiği model bunlarla eşleştirilir. |
| variants | list of variant | Dağıtılabilir yapılandırmalar. |
| features | list of feature | İsteğe bağlı. Yapılandırmaların dağıtım sırasında açılıp kapatılabilen kısımları. |
| strategies | map of str to str | İsteğe bağlı. Yapılandırmaların kullandığı her strateji kimliği ve ne yaptığı. |
| notes | list of note | İsteğe bağlı. Tarifle birlikte gösterilen notlar: `title`, `body` ve geçerli oldukları `hardware` kimlikleri ile `backend`. |
| upstream | list of source | İsteğe bağlı. Tarifin alındığı sayfalar (`source`, `url`); kaynak gösterimi olarak gösterilir. |
| icon, home, licenses, size, activated_size, size_unit, capabilities |  | İsteğe bağlı. Hiçbir model kümesinin kapsamadığı bir model için katalog kartının gösterdikleri, bir model kümesinde olduğu gibi. |
| modelscope_ids | map of str to str | *Generated.* Tarifin dağıttığı veya indirdiği her Hugging Face deposunun ModelScope kimliği: yalnızca ModelScope'a erişebilen bir kümenin bunun yerine dağıttığı. |
| first_synced_at, model_created_at | date | *Generated.* Eşitlemenin tarifi ilk kez içe aktardığı ve deposunun oluşturulduğu tarih. |

Bir tarifin her modeli şu alanlara sahiptir:

| Alan | Tür | Açıklama |
| --- | --- | --- |
| repo_id | string | Kontrol noktasının deposu. |
| fingerprint | string | *Generated.* `config.json` dosyasının mimari ve boyut alanlarının özeti; yerel bir kopyayı, ince ayarlı bir modeli veya başka bir yayımcının nicemlemesini bu model olarak tanır. |
| quantization_key | string | *Generated.* Ağırlıklarının nasıl saklandığı, `config.json` dosyasından okunur. |

Bir tarifin her yapılandırması şu alanlara sahiptir:

| Alan | Tür | Açıklama |
| --- | --- | --- |
| name | string | Tarif içinde benzersizdir. |
| backend | string | Çıkarım arka ucu, örneğin `vLLM`, `SGLang`. |
| backend_version | string | İsteğe bağlı. `>=0.30.0` gibi bir sürüm kısıtı. Kümede bunu karşılayan en yüksek sürüm kullanılır; atlanırsa herhangi bir sürüm olur. |
| repo_id | string | Dağıttığı kontrol noktası. |
| source | string | İsteğe bağlı. `repo_id` deposunun bulunduğu merkez: `huggingface` (varsayılan) veya `model_scope`. |
| quantization | string | İsteğe bağlı. Gösterilen hassasiyet, örneğin `fp8`. |
| label, description | string | İsteğe bağlı. Hassasiyetinden fazlasını anlatıyorsa kontrol noktasının adı ve açıklaması. |
| vram_gb | int | İsteğe bağlı. Gereken GPU belleği. Yayıldığı sayıda en büyük worker'ın toplamından fazlasını gerektiren bir yapılandırma dağıtılamaz olarak sunulur. |
| mode | string | İsteğe bağlı. Neye göre ayarlandığı: `latency`, `throughput` veya `balanced`. |
| strategy, strategy_label | string | İsteğe bağlı. Modeli nasıl yerleştirdiği, örneğin `single_node_tp`, ve gösterilen ad. |
| hardware | hardware | İsteğe bağlı. Yazıldığı kart ve bir kopyanın kaç tane aldığı. Atlanırsa her donanım için sunulur. |
| backend_parameters | list of str | Arka ucun parametreleri, `--flag=value` biçiminde. |
| env | map of str to str | İsteğe bağlı. Ortam değişkenleri. |
| disaggregation | disaggregation | İsteğe bağlı. Prefill ve decode ayrı üyelerce sunulur: dağıtımda kullanılan GPUStack PD `mode` değeri (örneğin `vllm-nixl`) ve `roles`. Yukarıdaki parametreler ve ortam değişkenleri iki rolde de kullanılır; `hardware` iki rolü birlikte kapsar. |
| features | list of str | İsteğe bağlı. Açabileceği, tarifin (bu arka uca ait) özelliklerinin adları. |
| default_features | list of str | İsteğe bağlı. Varsayılan olarak açık olanlar. |
| default_modes | map of str to str | İsteğe bağlı. Modları olan bir özellik için bu yapılandırmada başladığı mod; özelliğin `default_mode` değerinden önce gelir. |
| verification | string | *Generated.* Onu yazıldığı gibi kimin çalıştırdığı: `upstream-verified`, `upstream-supported` veya `upstream-provided`. Kendi kataloğunuzdaki bir tarif, ne yazarsa yazsın `custom-provided` olarak gösterilir; oradaki bir model kümesinin belirtimleri gibi. |
| origin | origin | Nereden alındığı: `source` (kaynak gösterimi olarak gösterilir) ve isteğe bağlı olarak `url`, `ref` ile kaynak projedeki `hardware`, `strategy` ve `variant` adları. |

Bir yapılandırmanın donanımı şu alanlara sahiptir:

| Alan | Tür | Açıklama |
| --- | --- | --- |
| id, label | string | Kart için bir kimlik ve gösterilen ad. |
| vendor | string | Worker'ların bildirdiği GPU üreticisi: `nvidia`, `amd`, `ascend` veya `thead`. |
| vendor_variant | string | İsteğe bağlı. Ascend için CANN varyantı: `910b`, `a3` veya `950`. |
| gpu_names | list of str | İsteğe bağlı. Aygıt adıyla eşleştirilen desenler, örneğin `H200*`; atlanırsa üreticinin her kartı eşleşir. |
| gpu_count | int | Bir kopyanın yayıldığı her worker üzerinde kaç kart aldığı. |
| worker_count | int | İsteğe bağlı. Bir kopyanın kaç worker'a yayıldığı; birden fazlaysa `distributed_inference_across_workers` ile dağıtılır. Varsayılanı `1`. |
| memory_gb | int | İsteğe bağlı. Bir kartın belleği, yalnızca gösterim için. |

Bir yapılandırmanın disaggregation alanındaki her rol şu alanlara sahiptir:

| Alan | Tür | Açıklama |
| --- | --- | --- |
| name | string | `prefill` veya `decode`. PD modunun router'ını GPUStack kendisi ekler. |
| gpu_count | int | Rolün üyesinin yayıldığı her worker üzerinde kaç kart aldığı. |
| worker_count | int | İsteğe bağlı. Üyenin kaç worker'a yayıldığı. Varsayılanı `1`. |
| backend_parameters, env | list / map | İsteğe bağlı. Rolün, yapılandırmanın kendi parametreleri ve ortam değişkenlerine ek olarak kullandıkları. |

Bir tarifin her özelliği şu alanlara sahiptir:

| Alan | Tür | Açıklama |
| --- | --- | --- |
| name | string | Arka uç başına benzersizdir; bir yapılandırmanın `features` alanının adlandırdığı. |
| backend | string | Geçerli olduğu arka uç. |
| description | string | İsteğe bağlı. Ne yaptığı. |
| default | bool | İsteğe bağlı. Bir yapılandırma kendi varsayılanlarını belirtmediğinde açık başlayıp başlamadığı. Varsayılanı `true`. |
| args, env | list / map | İsteğe bağlı. Açıkken eklenen parametreler ve ortam değişkenleri. |
| modes | list of mode | İsteğe bağlı. Açık olabileceği başka yollar; her birinin `name`, `label`, `description` ile kendi `args` ve `env` alanları vardır; özellik açıkken bunlardan biri seçilir. |
| default_mode | string | İsteğe bağlı. Bir yapılandırma mod belirtmediğinde başladığı mod. |
