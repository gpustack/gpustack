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

Görüntü, video ve metinden konuşmaya modellerinin tarifleri aynı sitedeki vLLM-Omni tariflerinden gelir. Bir tarifin oluşturduğu her görev, örneğin metinden videoya, tarifin belirttiği her donanımda ayrı bir yapılandırma olur ve görevin adı yapılandırmanın başlığının sonunda yer alır. Tek bir komutun aynı şekilde sunduğu görevler tek bir yapılandırmadır. Donanım belirtmeyen bir tarif herhangi bir donanım için sunulur ve en büyük çalışanında kaynağın belirttiği GPU belleği bulunan bir kümeye uyar. Bu yapılandırmalar vLLM-Omni içeren bir vLLM sürümü gerektirir. Yalnızca o model için oluşturulmuş bir imaj gerektiren yapılandırma içe aktarılmaz; `--num-gpus` içinde paralellik bayraklarının çarpımından fazla GPU belirten yapılandırma da içe aktarılmaz, çünkü GPUStack paralellik bayraklarının çarpımı kadar GPU zamanlar.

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

GPUStack tarifler için önce kendi kataloğunuza, ardından resmi kataloğa, son olarak da yerleşik kataloğa bakar. `recipes` alanını belirtmezseniz resmi veya yerleşik tarifler kullanılmaya devam eder. `include_platform_entries` kapalıysa `recipes: []` bu tarifleri devre dışı bırakır. Kendi tarifleriniz varsayılan olarak platform tariflerinin yerini alır. Bunları birleştirmek için `include_platform_entries: true` ayarını kullanın.

Bir tarifin alabileceği alanlar [Model Katalog Şeması](#model-catalog-schema) bölümünde listelenmiştir.

Dağıtım formunda ve kataloğun dağıtım çekmecesinde **Tarif** alanı, bir modelin yapılandırmalarını adlarıyla listeler: kontrol noktası, yazıldığı donanım, arka uç, neye göre ayarlandığı ve vLLM için modeli nasıl yerleştirdiği; örneğin `DeepSeek-R1 · H200×8 · vLLM · Throughput-oriented · DEP` veya `DeepSeek-R1 · H200×8×2 nodes · vLLM · Production-oriented · PD`. Kümeye uyanlar önce gelir, diğer donanımlar için olanlar istenince gösterilir; her grupta modelin kendi yapılandırmaları herhangi bir model için olanlardan önce gelir. Yeni bir dağıtımda yalnızca bir tarif eşleşirse GPUStack varsayılan yapılandırmayı otomatik olarak uygulayabilir. Kopyalanan dağıtımlarda ve düzenlenen formlarda mevcut değerler korunur. Birden fazla model eşleşirse tarifi elle seçin. Yapılandırmalar kümeye uygunluklarına göre sıralanır. Uygunluk aynıysa kendi yapılandırmalarınız platformunkilerden, tek bir worker üzerinde çalışanlar ise birden fazla worker kullanan veya prefill ile decode aşamalarını ayıranlardan önce gelir. Katalog kartından dağıtım yaparken kartın kendi kontrol noktası tarifteki diğerlerinden önce gelir. Alanın yanındaki düğmeyle açılan **Tarif Oluşturucu**, bir yapılandırmayı seçenek seçenek (arka uç, donanım, kontrol noktası, strateji) seçmenizi, özelliklerini açıp kapatmanızı, ayarlamanızı ve parametrelerini önizlemenizi sağlar. Orada değiştirilen bir yapılandırma alanda “ayarlandı” olarak işaretlenir. Bir yapılandırmanın spekülatif kod çözmesi parametrelerine değil formun **Spekülatif Kod Çözme** ayarlarına uygulanır; böylece taslak modeli GPUStack modelle birlikte indirir (ModelScope'tan dağıtılırken ModelScope'tan) ve diğer ayarlar gibi değiştirilebilir. Ayarlarda alanı olmayan seçenekler, örneğin vLLM'in `draft_sample_method` seçeneği, parametrelerde `--speculative-config.<key>=<value>` olarak kalır; GPUStack bunları vLLM'e verilen tek yapılandırmada birleştirir, aynı anahtar iki yerde de ayarlanmışsa, GPUStack'in kendisinin ayarladığı diğer değerlerde olduğu gibi parametreler geçerli olur. Yerel bir yoldan dağıtılırken depo adıyla belirtilen taslak model, kataloğun dağıttığı merkezden indirilir: sunucu Hugging Face'e erişemiyorsa ModelScope'tan, aksi halde Hugging Face'ten.

Yöneticiler ve kuruluş sahipleri tarifleri belge yazmadan **Model Kataloğu** sayfasında da yönetebilir: sayfayı **Tarifler** görünümüne geçirerek her satırda bir yapılandırma ve modeli bir sütun olarak tüm yapılandırmaları listeleyebilir, birini doğrudan dağıtabilir, bir model ya da herhangi bir model için kendi yapılandırmanızı ekleyebilir, herhangi bir yapılandırmayı başlangıç noktası olarak klonlayabilir, kendi yapılandırmalarınızı düzenleyip silebilirsiniz. Bir yapılandırmanın **Görünen adı**, aşağıda seçtiklerinizden doldurulan model, donanım ve arka uçla başlar ve verdiğiniz bir adla biter, örneğin `Qwen3-8B · H200×1 · vLLM · long-context`; tarif listesi ve dağıtım formunun **Tarif** alanı onu bu adla gösterir. Bir yapılandırma klonlanırken adının sonuna `-copy` eklenmiş hali önerilir. Herhangi bir model için yazılan yapılandırma bir kontrol noktası belirtmez: adı **Herhangi bir model** ile başlar, **Tarif** alanında modelin kendi yapılandırmalarından sonra, **Tarif Oluşturucu**da ise model listesinde modelin kendi tarifinin yanında **Herhangi bir model** olarak listelenir; seçildiğinde arka ucu, sürümü, parametreleri ve ortam değişkenlerini ayarlar; model dağıtımda belirtilen olarak kalır. Dağıtımın işlem menüsündeki **Tarif Olarak Kaydet** seçeneği arka ucu, sürümü, parametreleri ve kullanılan GPU bilgilerini forma aktarır. Modelin belirtilecek bir deposu yoksa veya küme modelin hub'ına erişemiyorsa (örneğin çevrimdışıysa), kaynak olarak **Yerel Yol**'u seçin ve modeli içeren sunucu veya worker dizinini girin: model oradaki `config.json` dosyasından tanınır, böylece modelin yerel yoldan dağıtımlarına da bu yapılandırma sunulur. Yerel yoldan yapılmış bir dağıtım da bu şekilde kaydedilir. Bu şekilde eklenen yapılandırmalar tüm katalogların üstünde yer alır ve özel sağlanan olarak gösterilir. Bir kuruluş sahibinin eklediği yapılandırmalar kuruluşa aittir: yalnızca kuruluşun üyeleri bunları **Tarifler** listesinde, dağıtım formunda ve katalog kartlarında görür; orada platformun tariflerine katılırlar. Başka bir kuruluşun yapılandırmaları asla gösterilmez. Bir yöneticinin herhangi bir kuruluşta işlem yapmadan eklediği yapılandırmalar platformundur ve tüm kuruluşlar tarafından görülür. Yöneticiler **Tümü** görünümünde platform yapılandırmalarını yönetir. Bir kuruluşun yapılandırmalarını yönetmek için o kuruluşa geçin. Kaydetmeden önce parametrelerde ve ortam değişkenlerinde kimlik bilgisi olup olmadığını kontrol edin. Ortam değişkenleri yalnızca **Dağıtım ortam değişkenlerini ekle** seçeneğini işaretlerseniz taslağa aktarılır. GPUStack bu durumda bile `HF_TOKEN` gibi yaygın kimlik bilgisi adlarına sahip değişkenleri filtreler. **Model Adı**, yeni yapılandırmanın hangi modele ait olduğunu belirtir: mevcut bir modelin adını girmek onu o modelin tarifine ekler, yeni bir ad girmek yeni bir model içindir. Tüm yapılandırmaları size ait olan bir model yalnızca **Tarifler** içinde listelenir, **Model Kataloğu** kartı olmaz; çünkü ona simge veya yayın tarihi verecek bir yer yoktur. Modeli bir katalog kaynağı üzerinden eklemek ona bir kart verir ve bu yapılandırmalar o karta katılır. Kontrol noktasını zaten listeleyen tarifin modeli otomatik doldurulur (örneğin `Qwen/Qwen3-8B-FP8` için Qwen3-8B), yoksa kontrol noktasının kendi adı; ince ayarın yapıldığı model gibi aynı yapıdaki modeller yalnızca önerilir, çünkü `config.json` bir modeli ondan türetilen yeniden sıralayıcıdan ayıramaz. Bir tarifin listelediği kontrol noktası dağıtılırken önce onun için yazılan yapılandırmalar, ardından tarifin aynı şekilde saklanan (örneğin nicemlenmemiş) kontrol noktaları için olan diğer yapılandırmaları sunulur.

**Tarifler** listesi herhangi bir sütuna göre sıralanabilir ve kaynağa, arka uca ve **GPU üreticisine** göre filtrelenebilir. Yapılandırmaları başka bir kuruluma kopyalamak veya sürüm denetiminde tutmak için onları seçip **YAML Dışa Aktar**'ı seçin ya da tek bir yapılandırmanın işlemlerinden seçin: dosya, yukarıdaki biçimde bir tarif belgesidir ve yapılandırmaların kullandığı kontrol noktalarını, özellikleri ve stratejileri içerir. Yöneticiler ve kuruluş sahipleri bir belgenin yapılandırmalarını kendi yapılandırmaları olarak eklemek için **YAML İçe Aktar**'ı seçer (kuruluş sahibininkiler kuruluşa eklenir): her biri `name` alanının belirttiği özel tarife eklenir, orada aynı adlı bir yapılandırma varsa onun yerini alır ve hiçbir şey yazılmadan önce belgenin tamamı denetlenir. Yerleşik veya yukarı akış yapılandırmaları dışa aktarılırken adlarını korur; bu nedenle değiştirilmeden içe aktarılan bir yapılandırma, tarifindeki özgün yapılandırmanın yerini alır; özgünün yanına eklemek için dosyada yeniden adlandırın. API'de aynı işlemler `POST /v2/recipes/export` ve `POST /v2/custom-recipes/import` ile yapılır.

API istemcileri için `GET /v2/model-sets` sayısal kimlikleri olan katalog girişlerini döndürür. Yalnızca tariflerden oluşturulan kartları da almak için `include_recipes=true` ekleyin. Modeli tanımlarken, ayrıntıları alırken, değerlendirirken ve yapılandırmayı oluştururken aynı `cluster_id` değerini kullanın. Değişiklikleri algılamak için yapılandırmayı oluştururken tarif ayrıntılarındaki `revision` değerini gönderin. Tek bir yapılandırma eklemek için `POST /v2/custom-recipes/variants` kullanın. Özel bir belgeyi güncellerken veya silerken `revision` sorgu parametresini tam sayı olarak belirtin. Sürüm güncel değilse veya aynı adlı bir yapılandırma eklemeye çalışırsanız sunucu HTTP 409 döndürür. Yeniden denemeden önce belgeyi yenileyin.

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
| repo_id | string | Kontrol noktasının deposu; yalnızca yerel kopyasıyla bilinen bir kontrol noktası için dizini. |
| local_path | string | İsteğe bağlı, özel bir tarifte. Kontrol noktasının bir kopyasını içeren sunucu veya worker dizini: internet erişimi olmayan bir küme için `config.json` hub yerine buradan okunur. |
| fingerprint | string | *Generated.* `config.json` dosyasının mimari ve boyut alanlarının özeti; yerel bir kopyayı, ince ayarlı bir modeli veya başka bir yayımcının nicemlemesini bu model olarak tanır. |
| quantization_key | string | *Generated.* Ağırlıklarının nasıl saklandığı, `config.json` dosyasından okunur; ModelSlim ile Ascend için nicemlenmiş ve `config.json` dosyası nicemleme belirtmeyen bir kontrol noktası için `quant_model_description.json` dosyasından okunur, örneğin `modelslim:w8a8_dynamic`. |

Bir tarifin her yapılandırması şu alanlara sahiptir:

| Alan | Tür | Açıklama |
| --- | --- | --- |
| name | string | Tarif içinde benzersizdir. |
| backend | string | Çıkarım arka ucu, örneğin `vLLM`, `SGLang`; ya da adıyla özel bir arka uç, örneğin `llamacpp-custom`; dağıtım imajı ve başlatma komutunu arka ucun tanımından alır. |
| backend_version | string | İsteğe bağlı. `>=0.30.0` gibi bir sürüm kısıtı. Kümede bunu karşılayan en yüksek sürüm kullanılır; atlanırsa herhangi bir sürüm olur. PEP 440 biçiminde yazılmamış bir sürüm (özel arka uçlarda olabileceği gibi `b5000`) yalnızca tam olarak, `==b5000`, belirtilebilir ya da atlanır. |
| repo_id | string | Dağıttığı kontrol noktası. |
| source | string | İsteğe bağlı. `repo_id` deposunun bulunduğu merkez: `huggingface` (varsayılan) veya `model_scope`; ya da özel bir tarifte, sunucu veya worker üzerindeki diziniyle bilinen bir kontrol noktası için `local_path`, bu durumda `repo_id` o dizindir. |
| quantization | string | İsteğe bağlı. Gösterilen hassasiyet, örneğin `fp8`. |
| label, description | string | İsteğe bağlı. Hassasiyetinden fazlasını anlatıyorsa kontrol noktasının adı ve açıklaması. |
| vram_gb | int | İsteğe bağlı. Gereken GPU belleği. Yayıldığı sayıda en büyük worker'ın toplamından fazlasını gerektiren bir yapılandırma dağıtılamaz olarak sunulur. |
| mode | string | İsteğe bağlı. Neye göre ayarlandığı: `latency`, `throughput`, `balanced` veya `production`. |
| strategy, strategy_label | string | İsteğe bağlı. Modeli nasıl yerleştirdiği, örneğin `single_node_tp`, ve gösterilen ad. |
| strategy_short | string | İsteğe bağlı. Stratejinin yapılandırma adında gösterilen kısa adı, örneğin `DEP`. Belirtilmezse vLLM Recipes stratejileri kendi kısa adlarını (`TP`, `TEP`, `DEP`, `DPA+TP`, `TP+DP`, `TP+PP`, `PD`) alır, diğerleri almaz. |
| hardware | hardware | İsteğe bağlı. Yazıldığı kart ve bir kopyanın kaç tane aldığı. Atlanırsa her donanım için sunulur. |
| backend_parameters | list of str | Arka ucun parametreleri, `--flag=value` biçiminde. |
| env | map of str to str | İsteğe bağlı. Ortam değişkenleri. |
| disaggregation | disaggregation | `mode`, `roles` ve `topology` belirtin. Varsayılan `pd` olup ayrı çok modlu kodlayıcı için `epd` kullanılır. Desteklenen birleşimler için `GET /v2/pd-recipes` kullanın. |
| features | list of str | İsteğe bağlı. Açabileceği, tarifin (bu arka uca ait) özelliklerinin adları. |
| default_features | list of str | İsteğe bağlı. Varsayılan olarak açık olanlar. |
| default_modes | map of str to str | İsteğe bağlı. Modları olan bir özellik için bu yapılandırmada başladığı mod; özelliğin `default_mode` değerinden önce gelir. |
| verification | string | *Generated.* Onu yazıldığı gibi kimin çalıştırdığı: `upstream-verified`, `upstream-supported` veya `upstream-provided`. Kendi kataloğunuzdaki bir tarif, ne yazarsa yazsın `custom-provided` olarak gösterilir; oradaki bir model kümesinin belirtimleri gibi. |
| origin | origin | Nereden alındığı: `source` (kaynak gösterimi olarak gösterilir) ve isteğe bağlı olarak `url`, `ref` ile kaynak projedeki `hardware`, `strategy` ve `variant` adları. |
| title | string | *Oluşturulur.* Gösterildiği ad: kontrol noktası, donanım, arka uç, neye göre ayarlandığı ve `strategy_short`; örneğin `DeepSeek-R1 · H200×8 · vLLM · Throughput-oriented · DEP`. İki yapılandırma aynı adı alacaksa ve kontrol noktaları farklı yayıncılardansa, yayıncı kontrol noktası adından sonra parantez içinde yazılır, örneğin `Kimi-K2.6-NVFP4 (RedHatAI)`; aksi halde sona kaynak projedeki yapılandırma adı eklenir. Varyantın belirtmediği donanım `Any hardware` ile gösterilir; özel bir arka uç, aynı adlı yerleşik arka uçtan ayırt edilmesi için `-custom` sonekini korur. Arayüzde oluşturulan kendi yapılandırmanız, mod ve strateji yerine `name` değeriyle biter, örneğin `Any model · Any hardware · vLLM · any-qwen`. |

Bir yapılandırmanın donanımı şu alanlara sahiptir:

| Alan | Tür | Açıklama |
| --- | --- | --- |
| id, label | string | Kart için bir kimlik ve gösterilen ad. |
| vendor | string | Worker'ların bildirdiği GPU üreticisi: `nvidia`, `amd`, `ascend`, `hygon`, `mthreads`, `iluvatar`, `cambricon`, `metax` veya `thead`. |
| vendor_variant | string | İsteğe bağlı. Ascend için CANN varyantı: `910b`, `a3` veya `950`. |
| gpu_names | list of str | İsteğe bağlı. Aygıt adıyla büyük/küçük harf ayrımı yapılmadan eşleştirilen joker karakterli desenler; baştaki üretici adı (`NVIDIA`, `GeForce`, `AMD`, `Instinct`, `Ascend`) iki taraftan da çıkarılır. `H200*`, `H200 NVL` ve `H200-SXM` ile de eşleşir; kısa bir modelin daha uzun modellerle eşleşmemesi için onu sürümleriyle birlikte listeleyin: `H20`, `H20 *` ve `H20-*`, `H200` ile eşleşmez. Atlanırsa üreticinin her kartı eşleşir. |
| gpu_count | int | Bir kopyanın yayıldığı her worker üzerinde kaç kart aldığı. |
| worker_count | int | İsteğe bağlı. Bir kopyanın kaç worker'a yayıldığı; birden fazlaysa `distributed_inference_across_workers` ile dağıtılır. Varsayılanı `1`. |
| memory_gb | int | İsteğe bağlı. Bir kartın belleği, yalnızca gösterim için. |

Bir yapılandırmanın disaggregation alanındaki her rol şu alanlara sahiptir:

| Alan | Tür | Açıklama |
| --- | --- | --- |
| name | string | Birer `prefill` ve `decode` gerekir. Yalnızca E/P/D için bir `encoder` gerekir. `router` isteğe bağlıdır. Ascend P/D üzerinde MindIE-Motor KV Olay Yönlendirmesi için `kv-conductor` ayarlanabilir. |
| replicas | int | Motor başına replika sayısı, varsayılan `1`. Router ve KV Conductor birer replika çalıştırır ve hızlandırıcı kullanmaz. |
| gpu_count | int | Rolün üyesinin yayıldığı her worker üzerinde kaç kart aldığı. |
| worker_count | int | İsteğe bağlı. Üyenin kaç worker'a yayıldığı. Varsayılanı `1`. |
| backend_parameters, env | list / map | Motor rolleri ortak ayarlara kendi ayarlarını ekler. Spekülatif kod çözme yalnızca Prefill ve Decode için geçerlidir. CPU hizmetleri bağımsız ayarlar kullanır. |
| backend, backend_version | string | Yönetilen yönlendirici veya rol sürümü. Motorlar yapılandırmanın arka ucunu kullanır. |
| resources | map | CPU hizmeti için çekirdek sayısı ve bayt cinsinden bellek. |
| extended_kv_cache | map | Desteklenen motorlar için yerel önbellek. Paylaşılan hizmet kimliği, çalışan ve GPU bağları, bağlamalar ve özel komutlar hedef dağıtımda ayarlanır. |
| default_suppressions | map | Atlanacak varsayılan parametre ve ortam değişkeni adları. |

Yönlendirici ve topoloji destekliyorsa `features: [kv_event_routing]` kullanın. Ayrıca `vendor`, `readiness` (`any_per_role` veya `all`) ve `kv_load_failure_policy` (`fail` veya destekleniyorsa `recompute`) ayarlanabilir. Sürümler ve dağıtım hedef kümede doğrulanır. Görüntü destekleyen bir model örneği.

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
