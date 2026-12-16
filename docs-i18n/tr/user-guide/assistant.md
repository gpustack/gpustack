---
translation_status: translated
---

# Asistan { #assistant }

Kümeyi incelemek, dağıtım planlamak, hataları araştırmak veya çalışan bir modelin performansını ölçmek için web arayüzünün üst çubuğundan **Asistan**'ı açın. Asistan incelemeye hemen başlayabilir. Önerilen değişiklikleri bir onay kartında gözden geçirirsiniz.

## Asistan Modelini Seçme ve Test Etme { #supported-models }

1. **Asistan ayarları** bölümünden sorularınızı yanıtlayacak modeli seçin. Modeli mesaj kutusunun altından da değiştirebilirsiniz.
2. **Araç çağrısını test et** düğmesine tıklayın. GPUStack, modelden bir `get_resources` çağrısı ister ve aracı çalıştırmadan yanıtı doğrular. Test başarısız olursa bağlantıyı ve araç çağrısı desteğini kontrol edin veya başka bir model seçin.
3. Ayarları kaydedin ve “Kuruluşumda hangi GPU'lar kullanılabilir?” diye sorun.

Liste boşsa aşağıdaki seçeneklerden birine erişebildiğinizi kontrol edin.

- En az bir hazır replikası olan, çalışan bir LLM. Dağıtım için oluşturulan özel rota size görünür olmalı, tek bir etkin hedef içermeli ve model adını geçersiz kılmamalıdır.
- Claude, Gemini veya OpenAI gibi desteklenen bir [Model Sağlayıcısında](model-provider-management.md) yapılandırılmış bir LLM. Harici bir hizmet kullanmadan önce [sağlayıcıya hangi verilerin gönderildiğini](#permissions-and-multi-tenancy) inceleyin.

!!! note

    - Yalnızca kuruluş sahipleri ve platform yöneticileri doğrudan bir Model Sağlayıcı seçebilir. Kuruluş üyeleri görüntüleyebildikleri dağıtılmış LLM'leri kullanabilir.
    - Model kısıtlamalı bir API anahtarı (`allowed_model_names` ayarlı) bir Model Sağlayıcıyı doğrudan çağıramaz.
    - Sağlayıcı bağlantıları `GPUSTACK_PROVIDER_TEST_EGRESS_ALLOWLIST` ayarına uyar. Bkz. [Ortam Değişkenleri](../environment-variables.md#authentication-security).

## Dağıtım, Tanılama ve Performans Ölçümü Örnekleri { #capabilities-and-modes }

Varsayılan `auto` modu mesajınıza ve açık sayfaya göre araçları seçer. Aşağıdaki örneklerde kendi küme ve model adlarınızı kullanın. Asistan tercihlerinizi sorarsa seçeneklerden birini seçebilir veya kendi yanıtınızı yazabilirsiniz.

| Görev | Örnek istem |
| --- | --- |
| Dağıtım (`deploy`) | “[Model Kataloğunda](model-catalog.md) Qwen3-8B'yi bul. lab kümesinde tek bir GPU üzerinde bir replika çalıştırabilir miyim? Arka ucu, tahmini bellek kullanımını ve önerilen yerleşimi göster.” |
| Tanılama (`troubleshoot`) | “Bu örnek yeniden başlatıldıktan sonra çalışmadı. Son iki başlatma günlüğünü karşılaştır. Hataya ne yol açtı? Deneyebileceğim en küçük değişiklik nedir?” |
| Performans ölçümü (`optimize`) | “Bu model için 4 eşzamanlı istek, 512 giriş ve 128 çıkış tokeniyle bir temel ölçüm planla. Bittiğinde ilk tokene kadar geçen sürenin p95 değerini ve saniyedeki çıkış tokeni sayısını aynı yükteki önceki çalıştırmayla karşılaştır.” |

Yanıt sırasında art arda yapılan araç çağrıları tek bir ilerleme satırında gruplanır. Her adımın sonucunu ve araç adını görmek için satırı genişletin. Günlükler okunurken varsa örnek ve başlatma denemesi bilgileri de gösterilir. Çözülmemiş hatalar ilerleme satırında görünür. Yeniden deneme başarılı olduktan sonra da satırı genişleterek yeniden deneme sayısını ve ilk hatayı görebilirsiniz.

## Bağlam, Bahsetmeler ve Ekler { #context-mentions-and-attachments }

Sorunuzu sormadan önce ilgili dağıtım, örnek, worker, performans ölçümü veya Playground sayfasını açın. `/` yazarak istek başına en fazla **3** dağıtım, worker veya katalog öğesi seçebilirsiniz. Örnek günlüğünden bir bölüm, metin dosyaları ve bağlantılar da ekleyebilirsiniz.

Görüntü destekli bir modelde her kullanıcı mesajına en fazla **4** görüntü (`png`, `jpeg`, `webp` veya `gif`) eklenebilir. Her base64 veri URI'si en çok **2.800.000 karakter** olabilir. İstekteki tüm görüntü veri URI'lerinin toplam sınırı, etkin bağlam penceresi dışındaki mesajlar da dahil olmak üzere **11.200.000 karakterdir**.

`/v2/assistant/chat` ve `/v2/assistant/chat/stream` isteklerinde en fazla **100 mesaj** gönderilebilir. İstek gövdesinin boyutu **32 MiB** ile sınırlıdır.

## Öneriyi İnceleme ve Uygulama { #confirmation-cards-and-safety }

Dağıtım, güncelleme, ölçekleme, yeniden başlatma, silme, geri alma ve performans ölçümü önerileri bir onay kartında gösterilir. Sohbete “evet” yazmak değişikliği göndermez.

1. **Kartı inceleyin.** Kuruluşu, hedefi, yapılandırma farklarını ve olası kesintileri kontrol edin. Yerleşim önizlemesi bellek kullanımını ve GPU yerleşimini tahmin eder, kaynak ayırmaz. Performans ölçümü gerçek istekler gönderir ve canlı trafiği yavaşlatabilir.
2. **Öneriyi düzenleyin.** Düzenlenebilir kartlarda JSON'u değiştirin ve kaynaklarla uyumluluğu tekrar kontrol etmek için **Uygula ve denetle**'yi seçin. Bu adım yalnızca önizlemeyi günceller. Alan kilitliyse veya model değiştiyse yeni bir öneri isteyin.
3. **Karttan onaylayın.** Son değişiklikleri ve varsa Prefill/Decode (PD) başlatma planını inceleyin. Başlatma ayarlarını kaydettikten sonra mevcut örnekler eski yapılandırmayla çalışmaya devam edebilir. **Kaydet ve yeniden başlat** seçeneğini yalnızca kesintiyi kabul edebiliyorsanız kullanın.
4. **Sonucu doğrulayın.** Başlangıç günlüklerini ve her replikanın veya PD rolünün hazır olduğunu kontrol edin. Ardından Playground'dan küçük bir çıkarım isteği gönderin. Ölçüm bitince eşdeğer yükleri karşılaştırın. Zaman aşımı olursa tekrar denemeden önce kaynağı inceleyin.

## İzinler ve Veri Paylaşımı { #permissions-and-multi-tenancy }

Her Asistan isteği ve araç çağrısı, kimliği doğrulanmış kullanıcı kimliğiniz ve etkin kuruluşunuz (`TenantContext`) altında çalışır. Asistan, GPUStack'in rol tabanlı erişim kontrolünü aşamaz:

| Rol | Asistanın Yapabilecekleri |
| --- | --- |
| **Kuruluş Üyesi** | Çevrimdışı belgelerde arama yapabilir, statik çalışma zamanı yapılandırmasını ve görünür kümeleri, worker'ları, GPU'ları, donanım metriklerini, Model Kataloğu kayıtlarını ve çıkarım arka uçlarını inceleyebilir. Onay kartı hazırlayamaz. |
| **Kuruluş Sahibi** | Kuruluş Üyesinin tüm yetkilerine ek olarak kendi kuruluşundaki dağıtımları, örnekleri ve günlüklerini, model yapılandırmalarını, çalışma zamanı metriklerini, istek izlerini, önbellek hizmetlerini, model dosyalarını ve performans ölçümlerini inceleyebilir. Yerleşimleri değerlendirebilir ve dağıtım, model değişikliği, geri alma ve performans ölçümü için onay kartları hazırlayabilir. |
| **Platform Yöneticisi** | Bir Kuruluş Sahibinin yapabildiği her şeyi kuruluşlar genelinde yapmanın yanı sıra platform düzeyinde tanılamalar: kontrol düzlemi sağlığını inceleme (`GET /v2/system/health`), aktarılan sistem günlüklerini sorgulama (`GPUSTACK_LOG_QUERY_URL` yapılandırıldığında `GET /v2/system/logs`) ve geri izlemeleri yerelleştirmek için izin listesindeki GPUStack kaynak kod parçacıklarını inceleme. |

!!! warning "Seçilen modele gönderilen veriler"

    Harici sağlayıcıya mesajınız, yakın konuşma geçmişiniz, ekleriniz (dosya içerikleri, görüntüler ve günlük alıntıları dahil), sayfa bağlamı, bahsetmeler, araç tanımları ve sonuçları gönderilebilir. İzinlerinize ve göreve bağlı olarak sonuçlar kaynak adları, dağıtım ayarları, günlükler, metrikler, istek izleri veya kaynak kodu parçaları içerebilir. Salt okunur kontroller sırasında da değişiklikleri onaylamadan önce veri gönderilebilir.

    GPUStack, tanılama çıktılarında ve varsayılan yapılandırma değerlerinde algıladığı bazı gizli bilgileri maskeler. Hassas bilgiler yine de kalabilir. Göndermeden önce kimlik bilgilerini ve özel verileri çıkarın, ilgili verileri işlemesine izin verilen bir model seçin.

## Harici Yapay Zekâ Ajanları { #external-ai-agents }

Yerleşik Web Arayüzü Asistanını kullanmadan harici kodlama veya operasyon ajanlarını (örneğin Claude Code, Cursor veya OpenClaw) doğrudan GPUStack'e bağlamak istiyorsanız şu sayfalara bakın:

- GPUStack'in salt okunur Streamable HTTP `/mcp` uç noktası için [MCP Sunucusu](../integrations/mcp-server.md).
- [Ajan Becerileri](../integrations/agent-skills.md#one-prompt-bootstrap) ile harici bir ajanı `/llms.txt` üzerinden bağlayıp `gpustack-model-management` becerisini okuyabilir veya kurabilirsiniz.

## Gelişmiş API Başvurusu { #api-endpoints }

`/v2/assistant` için kimliği doğrulanmış bir oturum veya `management` kapsamlı bir API anahtarı gerekir. Dağıtılmış modelleri listelemek, test etmek ve bu modellerle sohbet etmek için `/v1` de kullanılır. Bu nedenle aynı anahtar `inference` kapsamına da sahip olmalıdır. `*` her iki kapsamı içerir. Yalnızca `management` kapsamlı bir anahtar, yukarıdaki koşullara uyan sağlayıcıları doğrudan kullanabilir.

| Yöntem | Yol | Açıklama |
| --- | --- | --- |
| `GET` | `/v2/assistant/models` | Çağıran için kullanılabilir dağıtılmış LLM'leri ve uygun Model Sağlayıcı LLM'lerini listeler. |
| `GET` | `/v2/assistant/mentions` | Bahsedilebilir dağıtımları, worker'ları ve katalog kayıtlarını arar (isteğe bağlı `q` sorgu parametresi). |
| `POST` | `/v2/assistant/test` | Aracı çalıştırmadan bağlantıyı ve araç çağrısının biçimini doğrular. Başarılı olduğunda `204 No Content` döndürür. |
| `POST` | `/v2/assistant/chat` | Akışsız bir konuşma turu gönderir ve mesajı, kaynakları, soruları ve hazırlanan tüm eylem kartlarını alır. |
| `POST` | `/v2/assistant/chat/stream` | Server-Sent Events (`text/event-stream`) üzerinden akışlı bir konuşma turu gönderir; artımlı `text`, araç ilerlemesi, `done` ve `error` olaylarını yayar. |

`/v2/assistant/chat` ve `/v2/assistant/chat/stream` üzerindeki temel istek kontrolleri:

- `selection`: Hedef model (`{"source": "deployment", "model_id": <id>, "model": "<route-name>"}` veya `{"source": "provider", "provider_id": <id>, "model": "<model-name>"}`).
- `mode`: İsteğe bağlı yönlendirme modu (`auto`, `deploy`, `troubleshoot` veya `optimize`).
- `locale`: İsteğe bağlı yanıt dili ipucu (örneğin `en-US`, `zh-CN`, `ja-JP`, `ru-RU`, `tr-TR`).
- `context_messages`: Konuşma penceresinde tutulan son mesaj sayısı (varsayılan `10`, aralık `1`–`100`).
- `max_tool_rounds`: Tur başına maksimum araç çağırma yinelemesi (varsayılan `30`, aralık `1`–`50`).
