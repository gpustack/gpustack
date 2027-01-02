---
translation_status: translated
---

# Ortam Değişkenleri { #environment-variables }

GPUStack, yapılandırma için çeşitli ortam değişkenlerini destekler.

Çoğu komut satırı parametresi, `GPUSTACK_` öneki ve büyük harf formatındaki ortam değişkenleri aracılığıyla da ayarlanabilir (örneğin, `--data-dir`, `GPUSTACK_DATA_DIR` aracılığıyla ayarlanabilir).

Ortam değişkenleri olarak ayarlanabilen komut satırı parametrelerinin tam listesi için bkz. [CLI Referansı](cli-reference/start.md#available-environment-variables). Bu konu burada tartışılmayacaktır.

### Öncelik Sırası { #priority-order }

Yapılandırma değerleri aşağıdaki öncelik sırasına göre uygulanır (en yüksekten en düşüğe):

1. Komut satırı argümanları
2. Ortam değişkenleri
3. Yapılandırma dosyası
4. Ayarlar sayfasında kaydedilmiş etkin değerler (desteklenen seçenekler için)
5. Varsayılan değerler

Bu, komut satırı argümanlarının her zaman ortam değişkenlerini geçersiz kılacağı ve ortam değişkenlerinin de yapılandırma dosyasındaki değerleri geçersiz kılacağı anlamına gelir.

### Genel ve sorun giderme { #general-and-troubleshooting }

Platform yöneticisi olarak **Ayarlar → Genel ve sorun giderme** bölümünü açın. Dağıtım sırasında açıkça belirtilen değerler önceliklidir ve ilgili seçenekler arayüzde salt okunur olur. Bu değerleri kaldırdıktan sonra askıya alınan ayarları yeniden uygulamak için gözden geçirip kaydedin.

- **Harici sunucu URL’si** (`GPUSTACK_SERVER_EXTERNAL_URL`). Oturum açma geri çağrıları ve küme erişimi için HTTPS temel URL’sini girin. Adresi kaydettikten veya sildikten sonra **tüm sunucuları** yeniden başlatın.
- **Varsayılan imaj kayıt defteri** (`GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY`). Adresi `registry.example.com:5000/team` örneğindeki gibi protokolsüz girin. Worker süreçleri varsayılan kayıt defterini kayıt sırasında alır. Değişikliğin sonraki dağıtımlarda geçerli olması için mevcut Worker süreçlerini yeniden başlatın. Kümede belirtilen kayıt defteri önceliklidir.
- **Sunucu günlük düzeyi** (dağıtım sırasında hata ayıklama modunu `GPUSTACK_DEBUG` belirler). Her sunucu, GPUStack uygulamasının günlük düzeyindeki değişiklikleri 5 saniyede bir kontrol eder. `DEBUG` ve `TRACE` düzeylerinde hata ayıklama modu açıktır. Kapatıldığında `INFO` düzeyine dönülür. Worker günlükleri etkilenmez.

GPUStack sürümünü elle kontrol etmek için **Güncellemeleri denetle** seçeneğine tıklayın. Aynı sayfada model kataloğu, yerleşik altyapılar, topluluk altyapıları, yerleşik yönlendiriciler ve KV önbellek sağlayıcıları için güncelleme kaynaklarını yönetebilirsiniz.

## GPUStack Çekirdek Ortam Değişkenleri { #gpustack-core-environment-variables }

Bu ortam değişkenleri genellikle üçüncü taraf hizmet entegrasyonları için kullanılır.

**Applies to** sütunu, ortam değişkeninin nerede ayarlanması gerektiğini gösterir:

- **Sunucu** - GPUStack sunucusu için geçerlidir.
- **İşçi** - GPUStack çalışanları için geçerlidir.
- **Model** - Model dağıtım yapılandırmaları için geçerlidir.

### Proxy Yapılandırması { #proxy-configuration }

| <div style="width:100px">Değişken</div> | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------- | --------------- |
| `HTTP_PROXY`                            | HTTP proxy URL'si. örneğin, `http://proxy-server:port` | (boş) | Sunucu ve Çalışan |
| `HTTPS_PROXY`                           | HTTPS proxy URL'si. örneğin, `https://proxy-server:port` | (boş) | Sunucu ve Çalışan |
| `NO_PROXY`                              | Hariç tutulacak ana bilgisayarların virgülle ayrılmış listesi. örneğin, `127.0.0.1,10.0.0.0/8,192.168.0.0/16,172.16.0.0/16,localhost,cluster.local` | (boş) | Sunucu ve Çalışan |

### Hugging Face Hub { #hugging-face-hub }

| <div style="width:100px">Değişken</div> | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| --------------------------------------- | -------------------------------------------------------- | ------- | --------------- |
| `HF_ENDPOINT`                           | Hugging Face Hub bitiş noktası. örneğin, `https://hf-mirror.com` | (boş) | Sunucu ve Çalışan |
| `HF_TOKEN`                              | Hugging Face Hub erişim jetonu. | (boş) | Sunucu ve Çalışan |

### Hata Ayıklama { #debugging }

| Değişken | Açıklama | Varsayılan | Geçerli olduğu yer |
| --- | --- | --- | --- |
| `GPUSTACK_DEBUG_ENABLE_TRACEMALLOC` | Başlangıçta Python bellek ayırma izlemeyi etkinleştirir. `--debug` seçeneğinden bağımsızdır; izleme CPU ve bellek yükünü artırır. Değişiklikten sonra GPUStack yeniden başlatılmalıdır. | `false` | Server ve Worker |

### Sunucuda Çöp Toplama { #server-garbage-collection }

| Değişken | Açıklama | Varsayılan | Geçerli olduğu yer |
| --- | --- | --- | --- |
| `GPUSTACK_SERVER_GC_THRESHOLD2` | Sunucu `gc.set_threshold()` ile Python'un 2. nesil çöp toplama eşiğini ayarlar. Pozitif bir tam sayı kullanın. Değer geçersizse sunucu bir uyarı kaydeder ve mevcut eşikleri korur. | Ayarlanmamış (Python'un mevcut eşiği) | Sunucu |

Eşiği yükseltmek (örneğin `500` değerine ayarlamak) tam çöp toplama sıklığını azaltabilir ve bellek kullanımını artırabilir. Değişkeni ayarladıktan veya kaldırdıktan sonra sunucuyu yeniden başlatın. Tam çöp toplama duraklamalarını ve bellek kullanımını [sunucu metriklerinden](user-guide/observability.md#server-metrics) izleyin.

### Yerleşik Prometheus { #built-in-prometheus }

| Değişken | Açıklama | Varsayılan | Uygulandığı yer |
| --- | --- | --- | --- |
| `GPUSTACK_BUILTIN_PROMETHEUS_RETENTION_TIME` | Metriklerin en uzun saklama süresi, örneğin `90d` (`--storage.tsdb.retention.time`). | (boş) | Sunucu |
| `GPUSTACK_BUILTIN_PROMETHEUS_RETENTION_SIZE` | Metrikler için depolama sınırı, örneğin `80GB` (`--storage.tsdb.retention.size`). | (boş) | Sunucu |

Bu değişkenleri sunucu konteynerinde ayarlayıp konteyneri yeniden başlatın. Boş değerler için ilgili bayrak iletilmez. Her iki sınır da ayarlandığında Prometheus ilk ulaşılan sınırı uygular. Ön yazma günlüğü ve geçici dosyalar için diskte yer bırakın.

### Veritabanı Yapılandırması { #database-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| -------------------------- | -------------------------------------------- | ------- | ---------- |
| `GPUSTACK_DB_ECHO`         | Veritabanı sorgu günlüğünü etkinleştirin. | `false` | Sunucu |
| `GPUSTACK_DB_POOL_SIZE`    | Veritabanı bağlantı havuzu boyutu. | `30`    | Sunucu |
| `GPUSTACK_DB_MAX_OVERFLOW` | Veritabanı bağlantı havuzu maksimum taşması. | `20`    | Sunucu |
| `GPUSTACK_DB_POOL_TIMEOUT` | Saniye cinsinden veritabanı bağlantı havuzu zaman aşımı. | `30`    | Sunucu |
| `GPUSTACK_DB_POOL_RECYCLE` | Saniye cinsinden veritabanı bağlantısı geri dönüşüm süresi. | `1800`  | Sunucu |
| `GPUSTACK_DB_IDLE_IN_TRANSACTION_SESSION_TIMEOUT_SECONDS` | Saniye cinsinden PostgreSQL `idle_in_transaction_session_timeout` değeri. Açık bir işlemle boşta bekleyen oturumları sonlandırarak sızan oturumların havuzu tüketmesini önler. Çalışan sorgular etkilenmez. `0` devre dışı bırakır. PostgreSQL dışındaki veritabanlarında yok sayılır. | `28800` | Sunucu |
| `GPUSTACK_DATA_MIGRATION` | `true` olarak ayarlandığında, başlangıçta veri dizinindeki eski gömülü SQLite veritabanını taşır. Bkz. [Taşıma](migration.md). | `false` | Sunucu |

### Ağ Yapılandırması { #network-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------- | --------------- |
| `GPUSTACK_PROXY_TIMEOUT_SECONDS`               | Saniye cinsinden temsili çıkarım isteğinde mutlak tavan. | `1800`  | Sunucu ve Çalışan |
| `GPUSTACK_LOG_STREAM_TIMEOUT_SECONDS` | Çalışana gönderilen canlı günlük isteğinin saniye cinsinden toplam zaman aşımı. Model örnekleri, benchmark'lar ve KV Cache için geçerlidir. `0`, toplam süre sınırını kaldırır; çıktısı olmayan boşta kalmış akışlar yine de `GPUSTACK_PROXY_TIMEOUT_SECONDS` (varsayılan `1800`) sonunda zaman aşımına uğrar. | `GPUSTACK_PROXY_TIMEOUT_SECONDS` (varsayılan `1800`) | Sunucu |
| `GPUSTACK_PROXY_TTFT_TIMEOUT_SECONDS`          | Bir akış yanıtının ilk parçası için saniyeler içinde beklemede geri durdurma. Sıralamayı ve önceden doldurmayı kapsar, böylece cömert kalır. | `300`   | Sunucu ve Çalışan |
| `GPUSTACK_PROXY_STREAM_IDLE_TIMEOUT_SECONDS`   | Bir akış yanıtı başladıktan sonra parçalar arasındaki saniye cinsinden maksimum boşluk. Gövdesi yalnızca sona ulaşan akışsız bir yanıta hiçbir zaman uygulanmaz. Bazı arka uçlar uzun bir araç çağrısı argümanı üretilirken hiçbir veri göndermez; bu yüzden çok küçük olmamalıdır. `0` denetimi kapatır ve yalnızca `GPUSTACK_PROXY_TIMEOUT_SECONDS` geçerli kalır. | `300`  | Sunucu ve Çalışan |
| `GPUSTACK_PROXY_UPSTREAM_IDLE_TIMEOUT_SECONDS` | Higress'in upstream bağlantı havuzundaki boşta kalma zaman aşımı, saniye cinsinden. İstek süresiyle ilgili değildir: boşta kalan bağlantıları kapatır, isteğin süresini sınırlamaz. | `3`     | Sunucu |
| `GPUSTACK_TUNNEL_COALESCE_MS` | Çalışanın, bir tünel oturumunun yanıtında sonraki parçayı okumadan önce milisaniye cinsinden bekleme süresi; art arda gelen parçalar tek bir tünel mesajı olarak gönderilir. Akış yanıtına grup başına en fazla bu kadar gecikme ekler; sessizlikten sonraki ilk parça hiçbir zaman geciktirilmez. Yalnızca tünel proxy modundaki çalışanlar için geçerlidir. `0` devre dışı bırakır. | `5` | Çalışan |
| `GPUSTACK_TCP_CONNECTOR_LIMIT`                 | HTTP istemcisi TCP bağlayıcı sınırı. | `1000`  | Sunucu ve Çalışan |
| `GPUSTACK_SKIP_RESERVE_EPHEMERAL_PORTS` | Başlangıçta GPUStack'in yapılandırılmış port aralıklarını `/proc/sys/net/ipv4/ip_local_reserved_ports` dosyasına yazmayı atlar. Ana makine rezervasyonu zaten yönetiyorsa veya aralıkların ayrılması geçici port havuzunu tüketecekse kullanın. | `false` | İşçi |

### Sunucu Önbellek Yapılandırması { #server-cache-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| ----------------------------------- | ---------------------------- | ------- | ---------- |
| `GPUSTACK_SERVER_CACHE_TTL_SECONDS` | Saniyeler içinde sunucu önbelleği TTL. | `600`   | Sunucu |
| `GPUSTACK_AUTH_CACHE_TTL_SECONDS`   | Tek düğümlü sunucularda commit sonrası geçersiz kılınan kimlik doğrulama önbellekleri (`UserService.get_by_id`, `APIKeyService.get_by_access_key`) için saniye cinsinden TTL. Çoklu replika dağıtımları `GPUSTACK_SERVER_CACHE_TTL_SECONDS` değerini kullanmaya devam eder. Doğrudan veritabanında yapılan (ORM kancalarını atlayan) kimlik bilgisi düzenlemelerinin tek bir düğümde uygulanması bu TTL süresine kadar (varsayılan olarak 1 saat) sürebilir. | `3600`  | Sunucu |

### Kimlik Doğrulama ve Güvenlik { #authentication-security }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | --------------- |
| `GPUSTACK_JWT_TOKEN_EXPIRE_MINUTES` | Her web arayüzü oturum belirtecinin ve çerezinin dakika cinsinden geçerlilik süresi (1 ile 525600 arası). Etkin oturumlar süre dolmadan yenilenebilir. | `120` | Sunucu |
| `GPUSTACK_SYSTEM_SETTINGS_KEY` | Ayarlarda saklanan kimlik bilgilerini şifreleyen Fernet anahtarı. Açıkça belirtilen değer yerel anahtardan önceliklidir. JWT imzalama anahtarından farklı bir anahtar kullanın. | (ayarlanmamış) | Sunucu |
| `GPUSTACK_SYSTEM_SETTINGS_READ_ONLY` | Farklı sunucu sürümleri birlikte çalışırken yöneticilerin sistem ayarlarını değiştirmesini veya test etmesini engeller. Mevcut ayarlar geçerliliğini korur. | `false` | Sunucu |
| `GPUSTACK_PROVIDER_TEST_EGRESS_ALLOWLIST` | Arayan tarafından sağlanan bir temel URL'yi (`/get-models`, `/test-model`, `/test-decision-model`) çevirerek sağlayıcı uç noktalarının ulaşabileceği CIDR'lerin, IP adreslerinin ve DNS adlarının izin verilenler listesi. Bir hedefe yalnızca ana bilgisayar adının adlardan birine eşit olması veya bu adlardan biriyle bitmesi (nokta sınırı) veya çözümlenen her adresin CIDR'lerden birinin içinde olması durumunda izin verilir; http(s) olmayan temel URL dahil olmak üzere diğer her şey reddedilir. Boş, kısıtlama olmadığı anlamına gelir. örneğin, `api.openai.com,10.0.1.0/24,vllm.internal.corp` | (boş) | Sunucu |
| `GPUSTACK_WORKER_ALLOWED_MODEL_PATHS` | İşçi `/files/*` uç noktalarının `cache_dir` ile birlikte inceleyebileceği virgülle ayrılmış mutlak dizin yolları listesi. Boş olmadığında, her `/files/*` isteği sembolik bağlantılar çözümlendikten sonra listedeki dizinlerden birinin veya `cache_dir` dizininin içinde yer almalıdır; listedeki göreli yollar, `..` bölümleri ve kök dizin yok sayılır. Boş bırakıldığında `cache_dir` dışındaki mevcut `local_path` dağıtımları korunur, ancak `data_dir` altında `cache_dir` dışındaki işçi çalışma zamanı dosyalarına erişim yine de engellenir. Örneğin `/models,/mnt/nfs/models` | (boş) | İşçi |

Yerleşik veritabanı kullanan bağımsız bir Docker sunucusunda anahtar belirtilmezse ilk başlatmada `<data_dir>/system_settings_key` oluşturulur ve sonraki başlatmalarda aynı dosya kullanılır. Dosyayı veritabanından ayrı yedekleyin. Şifrelenmiş ayarlar varsa GPUStack kaybolan veya bozulan anahtarı otomatik olarak değiştirmez. Özgün anahtarı yedekten geri yükleyin.

Helm veya harici veritabanı kullanıyorsanız kimlik bilgilerini okuyan veya kaydeden tüm sunucularda aynı kalıcı `GPUSTACK_SYSTEM_SETTINGS_KEY` değerini kullanın. Helm’de `server.settingsKeySecretName` alanına bu anahtarı içeren Secret nesnesinin adını girin.

Anahtarları yenilemek için önce tüm sunuculara `old,new`, ardından tümüne `new,old` değerini uygulayın. Gerçek anahtarları virgülle ayırın. Yazma sırasında yalnızca ilk anahtar kullanılır. Askıya alınanlar dahil, şifrelenmiş kimlik bilgileri içeren tüm grupları yeni anahtarla yeniden kaydedin. Yalnızca yeni anahtarla şifrelerinin çözülebildiğini doğruladıktan sonra eski anahtarı kaldırın. Askıya alınan grupları sırf anahtar yenilemek için etkinleştirmeyin.

### Ağ Geçidi Yapılandırması { #gateway-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ---------- |
| `GPUSTACK_GATEWAY_UPSTREAM_SERVER_ADDRESS` | Harici ağ geçidinin GPUStack sunucularına erişmek için kullandığı adresler. [`--gateway-upstream-server-address`](cli-reference/start.md) ile aynıdır. Birden fazla sunucu `--gateway-mode=external` ile çalışıyorsa ayarlayın. | (boş) | Sunucu |
| `GPUSTACK_GATEWAY_PORT_CHECK_INTERVAL`             | Saniye cinsinden aralık GPUStack Sunucunun yerleşik ağ geçidi dinleme bağlantı noktasını kontrol etmesi | `2`       | Sunucu |
| `GPUSTACK_GATEWAY_PORT_CHECK_RETRY_COUNT`          | Yeniden deneme sayısı GPUStack Sunucu, yerleşik ağ geçidi dinleme bağlantı noktasını kontrol ediyor | `300`     | Sunucu |
| `GPUSTACK_GATEWAY_AUTH_RECONCILE_INTERVAL_SECONDS` | Sunucunun, ağ geçidinin yerel olarak doğruladığı API anahtarlarını veritabanından yeniden hesaplama aralığı. ORM'yi atlayan silmeler olay üretmez; bu nedenle genel bir rotada silinmiş bir anahtarın çalışmaya devam edebileceği en uzun süre budur. | `30`      | Sunucu |
| `GPUSTACK_GATEWAY_AUTH_ALLOW_CUSTOM_KEYS`          | Özel bir API anahtarının (kullanıcının sırrını sağladığı anahtar) ağ geçidinde doğrulanıp doğrulanamayacağı. Kapalı, çalışmaya devam ediyor ancak her istekte sunucuya soruyor. Açık olduğunda, anahtar, sırrın tuzsuz hızlı karması tarafından indekslenen ağ geçidinin yapılandırmasında yayınlanır; dağıtımlar arasında aynıdır, bu nedenle zayıf bir sır, önceden hesaplanmış bir tabloya düşer. `custom` hiçbir entropi gereksinimi getirmez, bu nedenle kullanıcıların kendi anahtarlarını seçmeleri durumunda bunu kapatın; her mutabakat sırasında yeniden okunur, böylece yalnızca yeni anahtarları değil, açıkken yayınlanan özel anahtarları da geri çeker. | `true`    | Sunucu |
| `GPUSTACK_GATEWAY_AUTH_MAX_CR_BYTES`               | Sunucunun ağ geçidinin kimlik doğrulama eklentisine yazdığı anahtar tablolar ve genel rota kuralları için bayt bütçesi. Etcd'nin ~1,5 MiB nesne sınırının altında boyutlandırılmıştır; onu geçen anahtarlar, her istekte sunucu aracılığıyla kimlik doğrulaması yapar. | `1100000` | Sunucu |
| `GPUSTACK_GATEWAY_TLS_MIN_PROTOCOL_VERSION`        | Ağ geçidinin HTTPS dinleyicilerinin kabul ettiği en düşük TLS protokolü sürümü. `TLSv1.0`, `TLSv1.1`, `TLSv1.2`, `TLSv1.3`'den biri; başlangıçta başka herhangi bir şey reddedilir. Boş, TLS 1.0 ve 1.1'i kabul eden varsayılan ayarda Higress bırakır. `incluster` modunda yoksayıldı — aşağıya bakın. | (boş) | Sunucu |
| `GPUSTACK_GATEWAY_TLS_MAX_PROTOCOL_VERSION`        | Dinleyicilerin kabul ettiği en yüksek versiyon. Aynı değerler ve aynı kapsam; nadiren ihtiyaç duyulur. | (boş) | Sunucu |
| `GPUSTACK_GATEWAY_UPSTREAM_CONCURRENCY_THRESHOLD`  | Yerleşik Higress Pilot'a `DEFAULT_UPSTREAM_CONCURRENCY_THRESHOLD` olarak aktarılan varsayılan yukarı akış devre kesici sınırı (`max_connections`, `max_pending_requests`, `max_requests`). 2.000'den fazla çalışan (her biri 5 kalıcı watch akışı) olan kümelerde `503 upstream_cx_overflow` hatasını önlemek için Higress'in `10000` varsayılanından yükseltilmiştir. Değer `>= 1024` olarak sınırlandırılır. `incluster` modunda Helm değerlerindeki `higress-core.global.defaultUpstreamConcurrencyThreshold` ayarını kullanın. | `100000` | Sunucu |

TLS protokolü sürüm yapılandırması, `GPUSTACK_GATEWAY_MIRROR_INGRESS_NAME` ile adlandırılan girişe yazılır ve GPUStack'in bir LLM rotası için oluşturduğu her giriş, sınırları buradan kopyalar. `incluster` modunda, giriş Helm chart'ına aittir, bu nedenle bunun yerine `server.ingress.tls.minProtocolVersion` / `maxProtocolVersion`'i oraya ayarlayın — değişkenler göz ardı edilir ve bir ayarlandığında bir uyarı günlüğe kaydedilir. Bir değişiklik bu girişe hemen ve bir sonraki mutabakat sırasında mevcut LLM rotalarına uygulanır; Bir kerede yayılmak için sunucuyu yeniden başlatın.

Bir ağ geçidi eklentisinin **inside** yapılandırmasıyla sonuçlanan ayarlar, burası yerine `gateway_plugin` altındaki yapılandırma dosyasında ayarlanır, böylece her mekanizmanın bir etkili zaman hikayesi vardır - buradaki bir değer bir sonraki mutabakatta etkili olur, yeniden başlatma sırasında buradaki bir değişken. Aşağıdaki ikisi oraya taşındı ve kullanımdan kaldırıldı. Yapılandırma dosyası varsayılan olarak geçersiz kılabileceğinden, bunlar hâlâ dikkate alınmaktadır; bu nedenle yükseltme, onları ayarlayan dağıtımı sessizce geri döndürmez; her iki ayar da bir uyarı günlüğe kaydeder.

| Kullanımdan kaldırılan değişken | Açıklama | Tarafından değiştirildi | Varsayılan | Şunlar için geçerlidir: |
| ----------------------------------------------------- | -------------------------------------------------------- | ---------------------------------------------------------- | ------------------------------------ | ---------- |
| `GPUSTACK_HIGRESS_EXT_AUTH_TIMEOUT_MS`                | Ağ geçidi kimlik doğrulama çağrısı zaman aşımı, milisaniye cinsinden. | `gateway_plugin.gpustack-ext-auth.config.authz.timeout`    | `30000`                              | Sunucu |
| `GPUSTACK_GATEWAY_AI_STATISTICS_PLUGIN_CONTENT_TYPES` | Belirteç kullanımı için ölçülen virgülle ayrılmış içerik türleri. | `gateway_plugin.ai-statistics.config.enable_content_types` | `application/json,text/event-stream` | Sunucu |

### Çıkarım Gözlemlenebilirliği Yapılandırması { #inference-observability-configuration }

| Değişken | Açıklama | Varsayılan | Kapsam |
| --- | --- | --- | --- |
| `GPUSTACK_MANAGED_TRACE_EXPORT` | Yerleşik Tempo’yu koruyarak yönetilen izleme yolunu etkinleştirir. | `false` | Server |
| `GPUSTACK_MANAGED_LOG_EXPORT` | Yönetilen günlük aktarımı için yapılandırılmış günlükleri etkinleştirir. | `false` | Server & Worker |
| `GPUSTACK_DISABLE_TRACING` | GPUStack tarafından yönetilen iz aktarımını ve yerleşik Tempo'yu devre dışı bırakır. | `false` | Sunucu & Worker |
| `GPUSTACK_TRACE_OTLP_ENDPOINT` | İzleri aktarmak için harici OTLP/gRPC `host:port` adresi. Ayarlandığında varsayılan yerleşik Tempo alıcısının yerine kullanılır. | — | Sunucu & Worker |
| `GPUSTACK_TRACE_ADVERTISE_ENDPOINT` | Yeni Worker kayıt komutlarında duyurulan harici OTLP/gRPC alıcısının `host:port` adresi. Yerleşik Tempo kullanımı da dahil olmak üzere, Sunucunun iz alım API'si etkin olduğunda GPUStack bu ayarı yok sayar. | — | Sunucu |
| `GPUSTACK_TRACE_QUERY_URL` | Dağıtım ayrıntılarından izleri sorgulamak için Tempo'nun HTTP(S) temel URL'si. | — | Sunucu |
| `GPUSTACK_TRACE_INGEST_PORT` | Kimliği doğrulanmış Worker izlerini alan trace-ingest işleminin dahili HTTP bağlantı noktası. İnternete açmayın. | `30082` | Sunucu |
| `GPUSTACK_WORKER_TRACE_INGEST_PORT` | Worker izlerini göndermek için sunucuda kullanılacak bağlantı noktası. Aynı sürümde yerleşik Tempo ve varsayılan sunucu adresi kullanıldığında Helm tarafından ayarlanır. Bu ayar yalnızca HTTP için geçerlidir. HTTPS kullanıldığında yapılandırılan ağ geçidi adresi kullanılır. | — | Worker |
| `GPUSTACK_LOG_OTLP_ENDPOINT` | `http://<collector-host>:4318/v1/logs` gibi tam OTLP/HTTP günlük alım URL'si. Ayarlandığında yapılandırılmış günlük aktarımı etkinleşir. | — | Sunucu & Worker |
| `GPUSTACK_LOG_QUERY_URL` | `GET /v2/system/logs` ve `query_system_logs` Asistan/MCP aracı üzerinden aktarılan platform günlüklerini sorgulamak için Loki HTTP(S) temel URL'si. Bkz. [Sistem Sağlığı ve Aktarılan Günlük Sorguları](user-guide/observability.md#system-health-and-exported-log-queries). | — | Sunucu |
| `GPUSTACK_LOG_QUERY_AUTHORIZATION` | HTTPS Loki günlük sorguları için `Authorization` başlık değeri. `GPUSTACK_LOG_QUERY_URL` değerinin `https://` kullanmasını gerektirir. | — | Sunucu |
| `GPUSTACK_LOG_QUERY_CA_FILE` | HTTPS Loki günlük sorgularını doğrulamak için özel CA paketi yolu. `GPUSTACK_LOG_QUERY_URL` değerinin `https://` kullanmasını gerektirir. | — | Sunucu |
| `GPUSTACK_LOG_REDACT_PATTERNS` | Aktarılan günlüklerde eşleşmeleri maskelemek için boş olmayan RE2 desenlerinden oluşan bir JSON dizisi. Bkz. [Aktarılan Günlükleri Maskeleme](user-guide/observability.md#redact-exported-logs). | `[]` | Sunucu & Worker |

### İz Depolama Yapılandırması { #trace-storage-configuration }

| Değişken | Açıklama | Varsayılan | Kapsam |
| --- | --- | --- | --- |
| `GPUSTACK_BUILTIN_TEMPO_OTLP_LISTEN_ADDRESS` | Docker'daki yerleşik Tempo OTLP/gRPC alıcısının dinlediği IP adresi (varsayılan bağlantı noktası `4317`). Uzak Worker'lar için varsayılan loopback adresini koruyun. Worker'ın yerel iz proxy'si span'leri kimlik doğrulamalı Sunucu API'si üzerinden gönderir. Tempo istemci sertifikaları Sunucuda kalır. | `127.0.0.1` | Sunucu |
| `GPUSTACK_BUILTIN_TEMPO_RETENTION` | Docker'daki yerleşik Tempo için blok saklama süresi. `72h` gibi pozitif bir Go süresi girin. Geçersiz değer bir uyarı kaydeder ve `168h` değerine döner. Bkz. [Çıkarım Günlükleri ve İzleri](user-guide/observability.md#inference-logs-and-traces). | `168h` | Sunucu |

### Kullanım Takibi Yapılandırması { #usage-tracking-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ | ---------- |
| `GPUSTACK_TIMEZONE`                                | Tüm kullanım görünümlerini gruplandırmak ve Son Etkin / olay zamanlarını oluşturmak için platform çapında IANA zaman dilimi (ör. `Asia/Shanghai`) (aşağıdaki nota bakın). Boş ⇒ İşletim sisteminin yerel saat dilimini kullanın (`TZ` / `/etc/localtime`). Kullanımdan kaldırılan `GPUSTACK_USAGE_ROLLUP_TIMEZONE`'in yerine geçer (hala takma ad olarak kabul edilmektedir). | (boş) | Sunucu |
| `GPUSTACK_USAGE_ESTIMATED_BYTES_PER_INPUT_TOKEN`   | Bir ağ geçidi raporu `completed=false` ile geldiğinde ve `input_token` boş olduğunda istem belirteçlerini tahmin etmek için kullanılan belirteç başına bayt böleni. Varsayılanlar, İngilizce eğilimli GPT tarzı belirteçleri hedefler; CJK ağırlıklı iş yükleri için değeri düşürün (ör. `2`). | `4`          | Sunucu |
| `GPUSTACK_USAGE_ESTIMATED_TOKENS_PER_OUTPUT_CHUNK` | Parça başına jeton çarpanı, `output_token` boş olduğunda tamamlanmamış akışlar için tamamlanma jetonlarını tahmin etmek için kullanılır. | `1`          | Sunucu |
| `GPUSTACK_USAGE_DETAILS_RETENTION_MONTHS`          | `model_usage_details` için saklama penceresi (istek başına denetim tablosu). Bundan daha eski satırlar (`COALESCE(completed_at, created_at)`'e sabitlenmiştir) yalnızca lider arşivleyici tarafından `model_usage_details_archive`'e taşınır. | `13`         | Sunucu |
| `GPUSTACK_USAGE_DETAILS_ARCHIVE_CRON`              | Kullanım ayrıntıları arşivleyicisinin yinelenen taraması için Cron ifadesi (UTC). Arşivleyici ayrıca bu programdan bağımsız olarak sunucu başlatıldığında bir kez çalışır. | `0 3 * * *`  | Sunucu |
| `GPUSTACK_USAGE_DETAILS_ARCHIVE_BATCH_SIZE`        | Arşiv hareketleri için parti başına satır sayısı. Daha küçük gruplar, çoğaltma gecikmesine duyarlı ortamlarda işlemlerin kısa kalmasını sağlar; daha büyük gruplar gidiş-dönüş masraflarını azaltır. | `1000`       | Sunucu |
| `GPUSTACK_USAGE_DETAILS_BUFFER_MAX_SIZE`           | Yıkamalar arasında tutulan, istek başına bellek içi ayrıntılar arabelleğindeki sabit sınır. Temizlemeler sürekli olarak başarısız olduğunda (veritabanı çökmesi, şema kayması) bellek büyümesini sınırlar. Taşma durumunda en eski raporlar, denetim satırı ve kullanıma katkılarıyla birlikte atılır ve kısıtlanmış bir `WARNING` günlüğü kaydedilir. | `100000`     | Sunucu |
| `GPUSTACK_RESOURCE_USAGE_TICK_SECONDS`             | Örnek kullanımı toplayıcının, son işaretten bu yana herhangi bir yaşam döngüsü olayı olmayan uzun süredir çalışan GPU/CPU örnekleri için birikmiş çalışma süresini temizleyen periyodik işaret aralığı (saniye). | `300`        | Sunucu |
| `GPUSTACK_STORAGE_USAGE_TICK_SECONDS`              | Kalıcı birim (depolama) kullanımı toplayıcının periyodik tıklama aralığı (saniye). | `300`        | Sunucu |
| `GPUSTACK_METERED_USAGE_SEAL_GRACE_SECONDS`        | Bir saatlik zaman dilimi bittikten sonra kesinleştirilmeden önce beklenecek ek süre (saniye). Dilim, `now >= bucket_end + grace` olduğunda kesinleştirilir; böylece geciken olaylar ve saat farkları hesaba katılır. Bu değeri periyodik veri toplama aralığından büyük tutun. Kesinleştirilen dilimler değiştirilemez. | `900`        | Sunucu |
| `GPUSTACK_METERED_USAGE_RETENTION_MONTHS`          | `metered_usage` (saatlik kaynak kullanımı özeti) için saklama penceresi. Bundan daha eski mühürlü satırlar, yalnızca lider arşivleyici tarafından `metered_usage_archive`'ye taşınır. Koleksiyoncunun yerleşim ufkunun (saat) oldukça üzerinde kalmalıdır. | `13`         | Sunucu |
| `GPUSTACK_METERED_USAGE_ARCHIVE_CRON`              | Ölçülü kullanımlı arşivleyicinin yinelenen taraması için Cron ifadesi (UTC). Arşivleyici ayrıca bu programdan bağımsız olarak sunucu başlatıldığında bir kez çalışır. | `0 4 * * *`  | Sunucu |
| `GPUSTACK_METERED_USAGE_ARCHIVE_BATCH_SIZE`        | Ölçülü kullanımlı arşiv hareketleri için parti başına satır sayısı. Daha küçük gruplar işlemleri kısa tutar; daha büyük gruplar gidiş-dönüş masraflarını azaltır. | `5000`       | Sunucu |
| `GPUSTACK_USAGE_EVENTS_RETENTION_MONTHS`           | `resource_events` (kaynak yaşam döngüsü / denetim günlüğü) için saklama penceresi. Bundan daha eski satırlar, yalnızca lider arşivleyici tarafından `resource_events_archive`'ye taşınır. | `13`         | Sunucu |
| `GPUSTACK_USAGE_EVENTS_ARCHIVE_CRON`               | Kaynak olayları arşivleyicisinin yinelenen taraması için Cron ifadesi (UTC). Arşivleyici ayrıca bu programdan bağımsız olarak sunucu başlatıldığında bir kez çalışır. | `30 3 * * *` | Sunucu |
| `GPUSTACK_USAGE_EVENTS_ARCHIVE_BATCH_SIZE`         | Kaynak olayları arşiv hareketleri için toplu satır sayısı. | `5000`       | Sunucu |
| `GPUSTACK_USAGE_BREAKDOWN_MAX_NO_PAGINATION_ROWS`  | Maksimum paket sayfalandırılmamış (`page=-1`) bir döküm geri dönebilir; trend grafikleri ve ihracatlar tüm seriyi aynı anda getirir. Bunu aşan bir istek reddedilir (HTTP 400), sessizce kesilmez. Geniş gösterge panelleri için yükseltin, belleğin üst sınırına kadar indirin. | `50000`      | Sunucu |
| `GPUSTACK_USAGE_EXPORT_MAX_ROWS` | Kullanım dışa aktarımında tek bir sayfanın en fazla satır sayısı; sayfalar ayrı ayrı sayılır. Aşıldığında dışa aktarım reddedilir; istek `split: auto` ayarlarsa satırlar birden fazla dosyaya bölünüp tek bir arşivde döndürülür ve toplam satır bu değeri aşabilir. Veritabanı yine de önce her sonucun tamamını hesaplar; artırırken dikkatli olun. | `100000` | Sunucu |
| `GPUSTACK_USAGE_EXPORT_SOFT_ROWS` | En büyük sayfadaki satır sayısı bu değeri aştığında UI, kullanım dışa aktarımının uzun sürebileceği konusunda uyarır. Dışa aktarım yine de çalışır. | `10000` | Sunucu |

!!! note "`GPUSTACK_TIMEZONE` kapsam ve DST"

    Bu tek zaman dilimi her kullanım görünümünü yönetir: günlük `model_usages` belirteç toplaması, GPU/depolama zaman dilimleri ve görüntülenen Son Aktif ve kaynak olayı süreleri. **DST** gözlemleyen bir bölge için bunun bilmeye değer iki sonucu vardır:

    - DST geçişi yakınında, bir etkinliğin görüntülenen saat zamanı, sayıldığı gruptan farklı bir takvim gününe denk gelebilir.
    - Aynı geçmiş sorgunun bir DST anahtarından sonra yeniden çalıştırılması, eski satırların bir saatliğine yeniden gruplandırılmasına neden olabilir, bu nedenle sonuç zaman içinde kayar.

    DST dışı bölgeler (UTC, `Asia/Shanghai`, …) kesindir ve etkilenmez.

### Küme Yapılandırması { #cluster-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_DEFAULT_CLUSTER_KUBERNETES` | Otomatik olarak varsayılan bir küme oluşturulursa, bu değişken ayarlandığında `Kubernetes` sağlayıcısını kullanacaktır. | `false` | Sunucu |

### İçerik Kaynağı Yapılandırması { #content-source-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_MODEL_CATALOG_SOURCE` | Yerleşik katalog ve resmî OTA kataloğu için model kaynağını seçer. Bağlantı denetimlerini atlamak için `modelscope` veya `huggingface` değerini kullanın. `auto` modunda sunucu yalnızca ModelScope’a erişebildiğinde ve Hugging Face’e erişemediğinde ModelScope’u seçer. `--model-catalog-file` ile belirtilen dosya yerleşik katalogdan önceliklidir. | `auto` | Sunucu |
| `GPUSTACK_BOOTSTRAP_WITH_EMBEDDED_SOURCES` | Her içerik türünü (model kataloğu, topluluk arka uçları, yerleşik arka uç sürümleri, önbellek sağlayıcıları) yayınlanan belgeler yerine gömülü içeriğine getirin, böylece OTA sunucusundan hiçbir şey alınmaz. Bu sadece başlangıç ​​noktasını belirler: Daha sonra hizmete sunulan bir tür orada kalır. OTA sunucusuna ulaşılamadığında veya içeriğin kurulu sürüme sabitlenmesinde kullanışlıdır. | `false` (`true` geliştirme yapısında; boş bir değer ayarlanmamış olarak sayılır) | Sunucu |

### Zamanlayıcı Yapılandırması { #scheduler-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| --------------------------------------------------- | --------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_SCHEDULER_VALIDATION` | Tüm dağıtımlarda motor uyumluluk kontrolleri için `strict` veya `warn` modunu zorunlu kılar. Model ve rol ayarlarını kullanmak için bu değişkeni ayarlamayın. | (ayarlanmamış) | Sunucu |
| `GPUSTACK_SCHEDULER_SCALE_UP_PLACEMENT_MAX_SCORE`   | Zamanlayıcı yerleştirme puanlayıcısı tarafından kullanılan maksimum yerleştirme puanı. | `100`   | Sunucu |
| `GPUSTACK_SCHEDULER_SCALE_UP_LOCALITY_MAX_SCORE`    | Model dosyaları zaten mevcut olduğunda yerleştirme puanına maksimum yerellik puanı eklenir. | `5`     | Sunucu |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_STATUS_MAX_SCORE`    | Durum puanlayıcı için maksimum katkının ölçeği azaltıldı (normalleştirilmiş). | `100`   | Sunucu |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_OFFLOAD_MAX_SCORE`   | Yük boşaltma skorlayıcısı için ölçek küçültülmüş maksimum katkı (normalleştirilmiş). | `10`    | Sunucu |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_PLACEMENT_MAX_SCORE` | Yerleştirme puanlayıcısı için ölçek küçültülmüş maksimum katkı (normalleştirilmiş). | `1`     | Sunucu |
| `GPUSTACK_SCALING_SCHEDULER_INTERVAL`               | Zamanlanmış ölçeklendirmenin her modelin kopya sayısını pencerelerinden yeniden hesapladığı saniye cinsinden aralık. Mutabakat seviye tetiklemelidir, dolayısıyla bu yalnızca bir pencere sınırının ne kadar süreyle fark edilmeden kalabileceğini sınırlar, doğruluk asla. Minimum `1` saniyeye sabitlendi. | `30`    | Sunucu |

#### Motor Uyumluluk Kontrolleri { #engine-compatibility-checks }

Çıkarım motorunuzun desteklediği bir yapılandırmayı denemek için modelde veya `roles` listesindeki bir rolde `scheduler_validation` değerini `warn` olarak ayarlayın. Örneğin, görsel dikkat başlıklarının sayısını dolgu ile tamamlayabilen bir motor, 16 görsel dikkat başlığı için `--tensor-parallel-size=3` ayarını kabul edebilir. GPUStack istenen paralellik derecesini korur ve uyumsuzluğu bildirir. GPU sayısı otomatik belirlenirken sistem yine uyumlu bir paralellik derecesi arar.

Sunucudaki `--scheduler-validation` seçeneği hem model hem de rol ayarlarından önceliklidir. Ortam değişkeni boşsa veya yalnızca boşluk karakterleri içeriyorsa YAML'daki değer kullanılır. YAML'daki değer de boşsa sunucu ilkesi ayarlanmamış olur. Sunucu ilkesi yürürlükteyken güncellemeler mevcut tercihleri korur ve yeni dağıtımlar için yerel tercih kaydedilmez. İlke kaldırıldığında kendi ayarı olmayan roller model ayarını devralır. Bir tercihi temizlemek için değerini `null` olarak ayarlayın. İki rol arasındaki uyumluluk kontrolünde uyarıyla devam edilebilmesi için her iki rolün de buna izin vermesi gerekir.

Sunucu, model veya rol düzeyinde geçerli bir ilke belirtilmemişse GPUStack varsayılan olarak `strict` modunu kullanır ve geriye dönük uyumluluk için aşağıdaki davranışları korur.

- Önizlemede mimarisi bilinmeyen veya desteklenmeyen bir model zamanlayıcı tarafından yine de kuyruğa alınabilir. `strict` açıkça ayarlanırsa model kuyruğa alınırken reddedilir.
- `GPUSTACK_SKIP_MODEL_EVALUATION=1` ile mimari ve Prefill/Decode uyumluluk kontrolleri atlanabilir. Bir ilke açıkça ayarlandığında bu değişken etkin olsa bile kontroller ilkeye göre yapılır.
- GPU'lar elle seçildiğinde `GPUSTACK_SKIP_GPU_COUNT_CHECK=1` veya vLLM için `GPUSTACK_MANUAL_DP=1`, tensör paralelliği derecesine (TP) tam bölünebilirliğin son kontrolünü de atlayabilir. Bir ilke açıkça ayarlandığında GPU sayısı kontrolü yine atlanır ancak paralellik düzeni biliniyorsa TP'ye tam bölünebilirlik kontrol edilir.

`strict` modunda GPU'ları elle seçmek, tek bir replikanın tahmini kapasiteyi aşmasına izin verebilir. `warn` modunda zamanlayıcı, henüz motor uyumluluğu uyarısı olmasa bile kapasiteyi aşan yerleştirmeleri reddeder.

Değerlendirme yanıtındaki `results[].validation_warnings` alanı, ihlal edildiğinde yalnızca uyarı verilen kuralları listeler. Devam etmeden önce `compatible` ve `error` alanlarını kontrol edin. Otomatik yerleştirmede GPU kapasitesi denetlenmeye devam eder. Her iki modda da ayrılmış bağlantı noktaları, çalışanların uygunluğu, izinler, rank atamaları ve zorunlu yapılandırma yapısıyla ilgili kısıtlamalar uygulanır. Motor, başlatma sırasında veya roller ilk kez veri alışverişi yaparken bağımsız değişkenleri reddedebilir. Yerleştirme sırasında kullanılan modu ve uyarıları görmek için örneğin `scheduler_validation_result` alanına, başlatma hataları için motor günlüğüne bakın.

#### Çok Rollü Grup Planlama { #multi-role-group-scheduling }

Bu ağırlıklar ve pencereler, önceden doldurma-kod çözme ayrıştırılmış grup ve yönlendiricisi gibi rolleri bildiren dağıtımlar için geçerlidir. Düz, tek rollü bir dağıtım üzerinde hiçbir etkileri yoktur. Aşağıdaki her puan, planlayıcının puan zincirine maksimum katkıdır; birini `0` olarak ayarlamak bu değerlendirmeyi tamamen ortadan kaldırır.

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| ---------------------------------------------------- | --------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_SCHEDULER_TOPOLOGY_PROXIMITY_MAX_SCORE`    | Bir rolün ölçeğini genişletirken veya yönlendiriciyi yerleştirirken, aday çalışanın grubun önceden yerleştirilmiş üyeleriyle paylaştığı topoloji başına maksimum puan. Yedek kapasitenin beyan edilen topolojinin tüm basamağını geçememesi için yerleştirme puanlayıcısının 100 puanlık dağılımının üzerine ayarlayın. `0` sonraki üyeleri yalnızca kaynağa uygun olarak yerleştirir. | `150`   | Sunucu |
| `GPUSTACK_SCHEDULER_PAIRING_AFFINITY_MAX_SCORE`      | Ayrıştırılmış bir grubun bir rolünü büyütürken aday worker üzerinde zaten bulunan her karşıt rol üyesi için en yüksek puan; KV aktarımının aynı host üzerinde kalmasını bu sağlar. Bu, kullanılan ağırlık değil, **alt sınırdır**: zamanlayıcı, bu değer ile zincirdeki diğer puanlayıcıların toplam üst sınırının bir fazlasından büyük olanı alır. Böylece hangi puanlayıcılar etkin olursa olsun «en fazla karşıt rol kardeşi olan kazanır, eşitliği kapasite bozar» kuralı geçerli olur. `0` kapatma anahtarı olarak yorumlanır ve asla alt sınıra yükseltilmez. | `200`   | Sunucu |
| `GPUSTACK_SCHEDULER_SCALE_DOWN_PAIRING_MAX_SCORE`    | Bir grubun bir rolünü küçültürken aynı worker üzerindeki karşıt rol üyelerinin bir üyeyi koruma puanına en yüksek katkısı. Tüm fazla üyelerin sağlıklı olduğu, durum ve boşaltma puanlarının eşit olduğu olağan durumda hangi üyenin silineceğini belirler. Durum puanlayıcısının «başlatılıyor» ile «çalışıyor» arasındaki farkı olan **50 değerinin altında** tutun. 50 veya üzerinde, komşuları olan başlatılmakta bir üye tek başına duran sağlıklı üyeyi geride bırakır ve zamanlayıcı artık önce bozuk üyeyi silmez. `0`, silinecek üyeyi yalnızca durum ve yerleşime göre seçer. | `20`    | Sunucu |
| `GPUSTACK_SCHEDULER_DRAIN_WINDOW_SECONDS`            | Küçültülen bir grup üyesinin yönlendiricinin kayıt defterinden çıktıktan sonra ne kadar süre çalışmaya devam edeceği. Bu, işlem sonlandırma tolerans süresi değildir: hâlâ o üyeden KV önbelleği alan decode işlemlerinin tamamlanması için gereken süredir; motor bunu kendi başına bekleyemez. `0` hemen siler; rol tanımlamayan dağıtımlarda zaten bu davranış uygulanır. | `60`    | Sunucu |
| `GPUSTACK_PD_ROUTER_START_TIMEOUT_SECONDS`           | Statik bir PD yönlendiricisinin yerine geçecek olanın başlaması için tanınan süre; aşılırsa vazgeçilir ve daha sonra yeniden denenir (en az `30`). Otomatik ölçeklemenin yönlendiriciyi değiştirmesine izin veren dağıtımlar için geçerlidir. O zamana kadar önceki yönlendirici hizmet verir, ayrılacak Prefill veya Decode üyeleri de bekler. Varsayılan değer ilk imaj çekme süresini hesaba katar. Başka bir dağıtıma ayrılan GPU'lar yalnızca birkaç dakika tutulur; bu nedenle yönlendirici imajı bulunmayan düğümlerde bu ayırma önce sona erebilir ve üyeler hizmette kalır. | `600`   | Sunucu     |
| `GPUSTACK_SCHEDULER_GATHER_BLOCKED_DWELL_SECONDS`    | Bir `MustGather` grubunun bir üyesinin dağıtım raporları `gather_blocked_scale_out` gelmeden ne kadar süre yersiz oturabileceği. Geçtiğinde hiçbir şeyin süresi dolmaz - yalnızca "zamanlayıcı henüz çalışmadı" ile "zamanlayıcı çalıştı ve toplama etki alanı içinde bunu koyacak hiçbir yer yok" ifadesini ayırır. Her ölçeklendirme bunlardan ilkini harcar, dolayısıyla bekleme olmadan işaretçi hepsinde görünür. `0`, yeri doldurulmamış bir üye bulunduğu anda reddi bildirir. | `120`   | Sunucu |

### GPU Örnek Yapılandırması { #gpu-instance-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ---------- |
| `GPUSTACK_GPU_INSTANCE_TRANSITIONING_REQUEUE_INTERVAL`      | Denetleyicinin hâlâ durum değiştiren GPU örneğini bellekteki kuyruğa yeniden ekleyerek tekrar kontrol ettiği aralık, saniye cinsinden. PV/PVT sonlandırma denetleyicileri, hâlâ sonlandırılan örneği yeniden kontrol etmek için aynı aralığı kullanır. Hazır durumdaki kayıtlardaki değişiklikler ise alt katmandaki watch mekanizmasıyla izlenir. En düşük değer `1` saniyedir. | `15`    | Sunucu |
| `GPUSTACK_GPU_INSTANCE_READY_SWEEP_INTERVAL`                | Ready durumuna yerleşmiş GPU örneklerini yeniden kontrol eden isteğe bağlı, düşük sıklıklı taramanın saniye cinsinden aralığı. Watch mekanizmasının yeniden bağlanırken kaçırabileceği worker tarafındaki değişiklikleri yakalayan yedek mekanizmadır. `0` (varsayılan) taramayı kapatır; yalnızca böyle bir izleme boşluğu görülürse düşük sıklıkta etkinleştirin. | `0`     | Sunucu |
| `GPUSTACK_GPU_INSTANCE_PV_FINALIZING_UNREACHABLE_TOLERANCE` | Kalıcı birim (PV / PVT) sonlandırıcısının, tüm Worker'ları erişilemez olan bir Kubernetes kümesini, o kümeden vazgeçip satırı serbest bırakmadan önce kaç saniye bekleyeceği. Hiç Worker'ı olmayan küme hemen atlanır — o birimi hiç tutmamıştı. Erişilemez kalan küme önce beklenir, sonra serbest bırakılır ve birimi o kümede kalabilir. `0` hemen vazgeçmek anlamına gelir; `GPUSTACK_GPU_INSTANCE_UNREADABLE_CR_TOLERANCE` için `0` ise bunun tersidir (sınır yok). | `1800` | Sunucu |
| `GPUSTACK_GPU_INSTANCE_FINALIZING_UNREACHABLE_TOLERANCE` | Bir GPU örneğinin silinmesi, erişilemeyen bir kümeye (tüm Worker'ları durmuş, ağı çalışmayan veya kümesi silinmiş) vazgeçip satırı serbest bırakmadan önce kaç saniye bekler. Satır kümenin adını belirten bir mesajla bekler ve ardından serbest bırakılır; örneğin özel kaynağı bu kümede kalabilir. `0` hemen vazgeçmek anlamına gelir; `GPUSTACK_GPU_INSTANCE_PV_FINALIZING_UNREACHABLE_TOLERANCE` için de aynısı geçerlidir, `GPUSTACK_GPU_INSTANCE_UNREADABLE_CR_TOLERANCE` için `0` ise bunun tersidir (sınır yok). | `1800` | Sunucu |

### Çalışan ve Model Yapılandırması { #worker-and-model-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
|------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|---------|----------------|
| `GPUSTACK_WORKER_HEARTBEAT_INTERVAL`                             | Saniye cinsinden işçi kalp atışı aralığı. | `30`    | İşçi |
| `GPUSTACK_WORKER_STATUS_SYNC_INTERVAL`                           | Saniye cinsinden çalışan durumu senkronizasyon aralığı. | `30`    | İşçi |
| `GPUSTACK_KV_TRANSFER_IFNAME`                                    | Yerleşik vLLM NIXL ve SGLang NIXL dağıtımlarında KV aktarım arayüzünü belirleyen Worker başlangıç ayarı. Örnekler arasında Linux ağ arayüzü `ens5f0`, RDMA HCA portu `mlx5_2:1` ve virgülle ayrılmış cihaz listesi `ens5f0,ens6f0` bulunur. Bkz. [KV Aktarım Arayüzü](user-guide/pd-disaggregation.md#the-kv-transfer-interface). | (boş)   | İşçi |
| `GPUSTACK_WORKER_UNREACHABLE_CHECK_MODE`                         | İşçiye ulaşılamıyor kontrol modu. Seçenekler: `auto`, `enabled`, `disabled`. `auto` işçi sayısı > 50 olduğunda kontrolü durdurur; ancak ulaşılamaz olarak işaretlenmiş işçileri, düzelebilmeleri için denetlemeyi sürdürür. | `auto`  | Sunucu |
| `GPUSTACK_WORKER_HEARTBEAT_GRACE_PERIOD`                         | Worker kalp atışı için saniye cinsinden tolerans süresi. | `150`   | Sunucu |
| `GPUSTACK_MODEL_INSTANCE_RESCHEDULE_GRACE_PERIOD`                | Model örneğinin yeniden zamanlanması için saniye cinsinden tolerans süresi. | `300`   | Sunucu |
| `GPUSTACK_SLEEP_HOLD_DELAY_SECONDS`                              | Kaynak havuzunda uykuya geçen bir motorun, hizmetten çekildikten sonra isteklere kaç saniye daha yanıt vereceği. Ağ geçidi çekilmeyi yaklaşık bir saniye içinde fark eder ve o zamana kadar motora istek gönderir. Modeller arası geçiş bu kadar uzar. `0` beklemeyi kapatır: geçiş hızlanır, ancak bir istek HTTP 503 alabilir. Tam saniye saklayan MySQL ve OceanBase ile bekleme en fazla bir saniye daha uzun olabilir. | `1.5`   | Sunucu         |
| `GPUSTACK_MODEL_EVALUATION_CACHE_MAX_SIZE`                       | Model değerlendirme önbelleğinin maksimum boyutu. | `1000`  | Sunucu |
| `GPUSTACK_MODEL_EVALUATION_CACHE_TTL`                            | Saniyeler içinde model değerlendirme önbelleğinin TTL'si. | `3600`  | Sunucu |
| `GPUSTACK_WORKER_ORPHAN_WORKLOAD_CLEANUP_GRACE_PERIOD`           | Worker üzerinde sahipsiz kalan iş yüklerinin temizlenmesi için saniye cinsinden tolerans süresi. | `300`   | İşçi |
| `GPUSTACK_WORKER_ORPHAN_BENCHMARK_WORKLOAD_CLEANUP_GRACE_PERIOD` | Worker üzerinde sahipsiz kalan benchmark iş yüklerinin temizlenmesi için saniye cinsinden tolerans süresi. | `300`   | İşçi |
| `GPUSTACK_WORKER_STATUS_COLLECTION_LOG_SLOW_SECONDS`             | Saniye cinsinden bu süreyi aşarsa yavaş çalışan durumu toplama için hata ayıklama günlüğü ekleyin. | `180`   | İşçi |
| `GPUSTACK_MODEL_INSTANCE_HEALTH_CHECK_INTERVAL`                  | Saniye cinsinden örnek durum kontrolü aralığını modelleyin. | `3`     | İşçi |
| `GPUSTACK_DISABLE_OS_FILELOCK`                                   | İşletim sistemi dosya kilidini devre dışı bırakın. | `false` | İşçi |
| `GPUSTACK_ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY`               | Daha düşük CUDA alt sürümüne sahip cihazların daha yüksek alt sürüm kullanan imajları çalıştırmasına izin verir. Worker genelinde veya model başına ayarlanır; model ayarı önceliklidir. | `false` | İşçi ve Model |
| `GPUSTACK_HOST_IPC` | Çıkarım konteynerlerinin ana makinenin IPC ad alanına katılıp katılmayacağı. Ayarlanmadığında yalnızca bir [önbellek hizmetine](user-guide/cache-service-management.md) bağlı dağıtımlar host IPC kullanır (CUDA-IPC sıfır kopya aktarımı bunu gerektirir). Worker genelinde veya model başına `true`/`false` ayarlayarak geçersiz kılın (model başına öncelikli); örneğin PodSecurity politikasının `hostIPC` pod'larını reddettiği Kubernetes kümelerinde `false`; bu durumda önbellek ana makine kopyalamasına geri döner. Host IPC altında Docker `shm_size` değerini yok sayar. Önbellek hizmetinin env'i aracılığıyla önbellek hizmeti konteynerlerine de uygulanır. | (boş) | İşçi ve Model |
| `GPUSTACK_RESTART_IN_FLIGHT_LAPSE_SECONDS`                       | İlk yeniden başlatma hala yeniden oluşturulurken `POST /models/{id}/restart` HTTP 409 ile ikinci bir isteği ne kadar süreyle reddetmeye devam eder? Koruma olmadan, ikinci sökme işlemi, ilk oluşturulan değiştirmeleri siler. Koruma kendi kendine sona erer ve böylece `running`'e asla ulaşmayan bir konuşlandırma yine de yeniden başlatılabilir; görüntüyü çeken ve diskteki ağırlıkları okuyan soğuk başlatmadan daha uzun süre dayanacak şekilde boyutlandırın. | `900`   | Sunucu |
| `GPUSTACK_SERVE_LOG_MAX_BYTES`                                   | Bir model sunum günlüğünün tek yeniden başlatma için bayt sınırı. Sınır aşıldığında günlüğün başlangıcı korunur, son bölümü döndürülür ve araya bir işaret yerleştirilir. `0` sınırı kaldırır. | `67108864` | İşçi |
| `GPUSTACK_SERVE_LOG_HEAD_BYTES`                                  | Bu sınırın günlüğün başlangıcına ayrılan kısmı; bir kez yazılır ve bir daha üzerine yazılmaz. Toplam sınırın yarısını aşamaz; `0` yalnızca ilk satırı korur. | `8388608` | İşçi |

### Karşılaştırma Yapılandırması { #benchmark-configuration }

| Değişken | Açıklama | Varsayılan | Şunlar için geçerlidir: |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- | ---------- |
| `GPUSTACK_BENCHMARK_DATASET_SHAREGPT_PATH` | `dataset_name` `ShareGPT` olarak ayarlandığında kıyaslama kapsayıcısı tarafından kullanılan ShareGPT veri kümesi yolu. Varsayılan görüntü zaten bu veri kümesini içeriyor. | `/workspace/benchmark-runner/sharegpt_data/ShareGPT_V3_unfiltered_cleaned_split.json` | İşçi |
| `GPUSTACK_BENCHMARK_REQUEST_TIMEOUT`       | Her kıyaslama isteği için saniye cinsinden zaman aşımı. | `3600`                                                                                | İşçi |

### Model Dağıtım Yapılandırması { #model-deployment-configuration }

!!! note

    Bu ortam değişkenleri GPUStack başlatılırken **ayarlanmaz**. Model dağıtılırken **Gelişmiş Seçenekler > Ortam Değişkenleri** bölümünde yapılandırılmalıdır. Modelin sunum davranışını özelleştirmek için kullanılırlar.

| <div style="width:180px">Değişken</div> | Açıklama | Varsayılan | Şunlar için geçerlidir: |
|-----------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------|----------------|
| `GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED`          | Otomatik sunum komutu komut dosyası yürütmesini devre dışı bırakın. `1` veya `true` olarak ayarlandığında, paket kurulumunu ve diğer kurulum görevlerini yürüten komut dosyası çalışmayacaktır. | `0`     | Modeli |
| `PYPI_PACKAGES_INSTALL`                                   | Model sunumu veya kıyaslama kapsayıcısı başlatılmadan önce kurulacak ek PyPI paketleri. Birden fazla paket boşluklarla ayrılmalıdır. Komut dosyası, varsa `uv pip install`, aksi takdirde `pip install` kullanır. Kıyaslamalar için kıyaslamanın `env` alanı üzerinden yapılandırılır (örneğin, `transformers` sürümünü yükseltmek veya tokenizer bağımlılıklarını kurmak için). | (boş) | Model ve Kıyaslama |
| `GPUSTACK_NON_MODEL_WORKLOAD`                           | Model ağırlıklarını yüklemeyen bağımsız servisler için hızlandırıcı atamadan zamanlamayı etkinleştirir (`true`, `1`, `yes` veya `on`, büyük/küçük harf ayrımı yoktur). [Model Yüklemeyen İş Yükleri](#non-model-workloads) bölümüne bakın. | `false` | Modeli |
| `GPUSTACK_MODEL_CPU_CLAIM`                              | Model yüklemeyen iş yükleri için isteğe bağlı CPU çekirdek sayısı; sonlu ve pozitif bir sayı olmalıdır. GPUStack zamanlama kapasitesinde değil, konteyner kaynaklarında kullanılır. | (boş) | Modeli |
| `GPUSTACK_MODEL_RAM_CLAIM`                              | Zamanlayıcının kapasite planlaması için kullanıcı tarafından belirtilen RAM gereksinimi (bayt). `GPUSTACK_NON_MODEL_WORKLOAD=true` olduğunda, varsayılan 2 GiB zamanlayıcı ayırmasını ve konteyner bellek sınırını geçersiz kılar; en az 64 MiB (67108864 bayt) olan bir tam sayı olmalıdır. | (boş) | Modeli |
| `GPUSTACK_MODEL_VRAM_CLAIM`                               | Kapasite planlama için zamanlayıcı tarafından kullanılan, model için kullanıcı tarafından beyan edilen VRAM gereksinimi (Bayt cinsinden). | (boş) | Modeli |
| `GPUSTACK_SKIP_MODEL_EVALUATION`                          | Model meta verileri değerlendirilirken hata oluşsa da önizlemenin devam etmesi için dağıtımın en üst düzey `env` alanına `1` gibi boş olmayan bir değer girin. Katalogdaki model tanımı bu değeri varsayılan olarak belirleyebilir. Önizleme girdileri doğrular ve mümkün olduğunda kaynak gereksinimlerini hesaplar. PD için hızlandırıcı türü ön kontrolü atlanır. P/D eşleşme kontrolleri yalnızca bir doğrulama ilkesi ayarlanmamışsa atlanır. Dağıtım planlanırken ve başlatılırken yapılan kontroller geçerliliğini korur. | (boş) | Modeli |
| `GPUSTACK_MANUAL_DP` | GPUStack 2.3.1 sonrasında eklendi. Yeni vLLM MP sürümlerinde ayrı dağıtımlar üzerinden manuel DP yöntemini korumak için `1` olarak ayarlayın. | `0` | Modeli |
| `GPUSTACK_SKIP_GPU_COUNT_CHECK`                           | Manuel olarak seçilen GPU sayısının paralellik dünya boyutuna (tp×pp×dp) eşit olması gerektiği doğrulamasını atlar. Yalnızca GPU'lar manuel olarak seçildiğinde etkili olur; otomatik planlama hiçbir zaman etkilenmez. Paralellik parametrelerinin kasıtlı olarak seçilen GPU sayısından farklı olduğu manuel tek düğümlü dağıtımlar için kullanın. | (boş) | Modeli |
| `GPUSTACK_MAIN_WORKER`                                    | Bir çoğaltma birden fazla çalışana yayıldığında birincil çalışan olarak kullanılacak çalışanın adı. Yalnızca GPU'lar elle seçildiğinde etkili olur. Bu durumdaki tüm çoğaltmalar bu çalışanı kullanır; bu nedenle çalışanda her biri için yeterli sayıda boş ve seçili GPU bulunmalıdır. O çalışanda seçili GPU yoksa yok sayılır. Çalışan kullanılamıyorsa SGLang çoğaltmaları zamanlanmaz, diğer arka uçlar varsayılan sırayı kullanır. GGUF modellerinde desteklenmez. | (boş) | Modeli |
| `GPUSTACK_DISABLE_METRICS`                                | Model için metrik açığa çıkarmayı ve toplamayı devre dışı bırakır. | (boş) | Modeli |
| `GPUSTACK_MODEL_HEALTH_CHECK_PATH`                        | Modelin sunduğu HTTP durum denetimi yolunu belirtir. | (boş) | Modeli |
| `GPUSTACK_MODEL_RUNTIME_UID`                              | Container içerisinde çalışan işlemlerin kullanıcı izinlerini kontrol edin. | (boş) | Modeli |
| `GPUSTACK_MODEL_RUNTIME_GID`                              | Container içerisinde çalışan işlemlerin grup izinlerini kontrol edin. | (boş) | Modeli |
| `GPUSTACK_MODEL_RUNTIME_SHM_SIZE_GIB`                     | Kapsayıcı için paylaşılan bellek (`/dev/shm`) boyutu (GiB). Varsayılan olarak worker'ın ayrılabilir RAM'inin %50'sidir (kapsayıcıda bellek sınırı varsa o sınırın %50'siyle sınırlandırılır; worker bellek bilgisi yoksa `10.0` GiB kullanılır). Host IPC etkinken (`GPUSTACK_HOST_IPC=true` veya bir önbellek hizmetine bağlıyken) yok sayılır. | `50% RAM` | Modeli |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED`           | Bu model için çıkarım durumu denetimini etkinleştirin. Etkinleştirildiğinde, GPUStack modelin doğru yanıt verdiğini doğrulamak için periyodik olarak minimum çıkarım istekleri gönderir. | `false` | Modeli |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_INTERVAL`          | Saniye cinsinden sağlık kontrolü aralığını çıkarım (minimum `60`). Bu aralıkta yakın zamandaki başarılı çıkarım trafiği gözlemlenirse etkin denetim atlanır. | `300`   | Modeli |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_TIMEOUT`           | Her periyodik çıkarım durumu kontrolü isteği için saniye cinsinden zaman aşımı. SGLang PD motor rolleri için varsayılan değer 25, aksi takdirde 15'tir; açık bir değer önceliklidir. | `15/25` | Modeli |
| `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_FAILURE_THRESHOLD` | Örneği sağlıksız olarak işaretlemeden önce ardışık çıkarım durumu kontrolü başarısızlıklarının sayısı. | `3`     | Modeli |
| `GPUSTACK_ENABLE_CUDA_MINOR_VERSION_COMPATIBILITY`        | Daha düşük CUDA alt sürümüne sahip cihazların daha yüksek alt sürüm kullanan imajları çalıştırmasına izin verir. Worker genelinde veya model başına ayarlanır; model ayarı önceliklidir. | `false` | İşçi ve Model |

#### Kullanım Örneği { #usage-example }

Bir modeli dağıtırken **Gelişmiş Seçenekler > Ortam Değişkenleri** seçeneğine gidin ve şunu ekleyin:

```bash
# Install additional packages before model serving starts
PYPI_PACKAGES_INSTALL=torch-audio==2.0.0 transformers==4.30.0

# Disable the serving command script entirely
GPUSTACK_MODEL_SERVING_COMMAND_SCRIPT_DISABLED=1
```

Sunum komut dosyası otomatik olarak şunları yönetir:

- `PYPI_PACKAGES_INSTALL`'de belirtilen ek PyPI paketlerini yükleme
- Paket kurulumu için hem `uv pip` hem de `pip` desteği
- Özel PyPI endekslerini `PIP_INDEX_URL` ve `PIP_EXTRA_INDEX_URL` aracılığıyla yönetme

#### Model Yüklemeyen İş Yükleri { #non-model-workloads }

Dynamo frontend gibi model ağırlıklarını yüklemeyen bağımsız bir servis için,
dağıtımın ortam değişkenlerinde `GPUSTACK_NON_MODEL_WORKLOAD=true` ayarlayın:

```yaml
env:
  GPUSTACK_NON_MODEL_WORKLOAD: "true"
  GPUSTACK_MODEL_RAM_CLAIM: "4294967296"  # Optional: 4 GiB
  GPUSTACK_MODEL_CPU_CLAIM: "1.5"  # Optional: 1.5 CPU cores
```

Bu mod, model mimarisi ve ağırlıklara dayalı kaynak değerlendirmesini atlar.
GPUStack GPU atamaz ve VRAM ayırmaz. Kaynak dosyası kontrolleri, indirmeler ve bağlamalar
uygulanmaya devam eder; böylece servis tokenizer dosyalarını kullanabilir. Bayrak,
arka uç sürümünün çerçevesinden bağımsızdır ve normal CPU model çıkarımını değiştirmez.

Kademeli yükseltme sırasında zamanlayıcı, model dışı iş yüklerini yalnızca bu yüklerin
CPU ve bellek ayarlarını desteklediğini bildiren çalışanlara atar. Uygun bir çalışan
yoksa uyumlu bir çalışan kullanılabilir olana kadar örnek beklemede kalır.

Zamanlayıcı, Custom dışındaki arka uçlar dahil tüm bağımsız dağıtımlar için GPU türü
seçimi dahil kaynak gereksinimlerini kaydeder. Örneğin sonraki her başlatılması,
kaydedilen kaynak tahsisini kullanır.
Bayrağı, CPU/RAM bildirimlerini veya GPU türü seçimini değiştirmek mevcut tahsisi değiştirmez.
Custom dışındaki bir arka uç Custom olarak değiştirildikten sonra aynı örnek yerinde
yeniden başlatıldığında da bu geçerlidir. Yeni kaynak ayarları, örnek yeniden
zamanlandığında veya yeni bir örnek oluşturulduğunda uygulanır.
Model dışı iş yüklerinde konteyner bellek sınırı, kaydedilen RAM tahsisini kullanır.
Bu yalnızca kaynak yapılandırmasının tutarlılığını sağlar; görüntü, komut ve diğer
arka uç ayarları sabitlenmez. Kaydı olmayan eski örnekler uyumluluk davranışını korur.
GPUStack, bunların güncel dağıtım ayarlarından kayıt oluşturmaz; aynı kaynak
güvencelerini sağlamak için yeniden zamanlanmaları gerekir.

Model dışı iş yükleri için zamanlayıcı varsayılan olarak 2 GiB RAM ayırır ve
konteynerin kesin bellek sınırı da 2 GiB'dir. Açıkça belirtilen
`GPUSTACK_MODEL_RAM_CLAIM` her iki değerin yerini alır.
CPU kaynakları yalnızca `GPUSTACK_MODEL_CPU_CLAIM` ayarlandığında bildirilir. Geçersiz kaynak
bildirimleri dağıtım oluşturulurken veya güncellenirken reddedilir.

Açıkça belirtilen CPU için Docker CPU shares (göreli ağırlık) kullanırken Kubernetes,
CPU requests ve limits değerlerini eşit ayarlar (kesin üst sınır). Her iki çalışma zamanı
da bellek sınırını uygular. Docker ayrıca bellek sınırı ile bellek ve swap toplamı sınırını
aynı değere ayarlayarak ek swap kullanımını devre dışı bırakır. Kubernetes, bellek requests
ve limits değerlerini eşit ayarlar; varsayılan değer 2 GiB'dir. CPU bildirilmediğinde Pod,
Burstable QoS sınıfındadır. CPU bildirildiğinde Pod'un QoS sınıfı diğer konteynerlerin
kaynak ayarlarına da bağlıdır; bkz. [Kubernetes Pod QoS](https://kubernetes.io/docs/concepts/workloads/pods/pod-qos/).

Model dışı mod, yalnızca özel arka uç sürümü veya görüntü ve komutun açıkça belirtildiği
**Custom** arka ucunu kullanan bağımsız dağıtımları destekler. Manuel
`gpu_selector.gpu_ids`, açıkça belirtilen
`gpu_selector.gpus_per_replica`, `gpu_type_selector`, `GPUSTACK_MODEL_VRAM_CLAIM`,
`distributed_inference_across_workers=true` ve yerel çok rollü/PD dağıtımları
reddedilir. Bu ayarları kullanmak için bayrağı
kapatın. Konteyner ayrıcalıkları ve ortam değişkenleri Custom arka ucunun normal
davranışını izler. Görüntü ve uygulamayı CPU çalışması için yapılandırın: konteynerler
GPU aygıtlarına erişmeye devam edebilir ve Docker yansıtılmış dağıtımları worker'ın
aygıt isteklerini devralabilir.

## GPUStack Çalışma Zamanı Ortamı Değişkenleri { #gpustack-runtime-environment-variables }

Bu ortam değişkenleri GPUStack çalışma zamanı tarafından kullanılır. Genellikle Docker/Kubernetes'te çalışan çıkarım arka uçlarının davranışını ayarlamak için kullanılır.

Sadece çalışanlar arasında kullanılabilir. Düzgün bir şekilde etkili olmalarını sağlamak için lütfen ortam değişkenlerini çalışanların kapsayıcılarına ayarlayın.

### Küresel Değişkenler { #global-variables }

| Değişken | Açıklama | Varsayılan |
| -------------------------------- | -------------------------- | ------- |
| `GPUSTACK_RUNTIME_LOG_LEVEL`     | Günlük seviyesi. | `INFO`  |
| `GPUSTACK_RUNTIME_LOG_WARNING`   | Günlüğe kaydetme uyarılarını etkinleştirin. | `0`     |
| `GPUSTACK_RUNTIME_LOG_EXCEPTION` | Günlüğe kaydetme istisnalarını etkinleştirin. | `0`     |

### Dedektör Değişkenleri { #detector-variables }

| Değişken | Açıklama | Varsayılan |
| -------------------------------------------------- |--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------| --------------------------------------- |
| `GPUSTACK_RUNTIME_DETECT`                          | Kullanılacak dedektör. Seçenekler: Otomatik, AMD, ASCEND, CAMBRICON, DENGLIN, HYGON, ILUVATAR, INTEL, METAX, MTHREADS, NVIDIA. | `Auto`                                  |
| `GPUSTACK_RUNTIME_DETECT_NO_PCI_CHECK`             | Algılama sırasında PCI kontrolünün yapılmamasını etkinleştirin. WSL ortamları için kullanışlıdır. | (boş) |
| `GPUSTACK_RUNTIME_DETECT_PCI_CLASS_PREFIXES`       | Algılama sırasında kontrol edilecek PCI sınıfı önekleri. `GPUSTACK_RUNTIME_DETECT_NO_PCI_CHECK` yanlış olduğunda dedektör, cihazın PCI sınıfının verilen öneklerden herhangi biriyle başlayıp başlamadığını kontrol edecektir. | 02,03,0b,12                             |
| `GPUSTACK_RUNTIME_DETECT_BACKEND_MAP_RESOURCE_KEY` | Kaynak anahtarlarıyla algılanan arka uç eşlemesi, örneğin `{"cuda": "nvidia.com/devices", "rocm": "amd.com/devices"}`. Gpustack-runner'ın arka uç adını karşılık gelen kaynak anahtarıyla eşlemek için kullanılır. | Her satıcı tarafından adlandırılan varsayılan değerler |
| `GPUSTACK_RUNTIME_DETECT_DENGLIN_METRICS`          | DLML aracılığıyla Denglin GPU'lar için isteğe bağlı sıcaklık ve güç ölçümlerini sorgulayın. | `0`                                     |
| `GPUSTACK_RUNTIME_DETECT_PHYSICAL_INDEX_PRIORITY`  | Cihaz tespitinde fiziksel indeks önceliğini kullanın. | `1`                                     |

#### ROCm Dedektörüne Özel Değişkenler { #rocm-detector-specific-variables }

!!! note

    Hygon gibi ROCm tabanlı arka uçlara da uygulanabilir.

| Değişken | Açıklama | Varsayılan |
| -------------------- | ----------------------- | ----------- |
| `ROCM_SMI_LIB_PATH`  | ROCm SMI kütüphane yolu. | (boş) |
| `ROCM_HOME`          | ROCm ana dizini. | (boş) |
| `ROCM_PATH`          | ROCm yolu. | `/opt/rocm` |
| `ROCM_CORE_LIB_PATH` | ROCm çekirdek kütüphane yolu. | (boş) |

### Dağıtıcı Değişkenleri { #deployer-variables }

| Değişken | Açıklama | Varsayılan |
| ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `GPUSTACK_RUNTIME_DEPLOY`                                          | Kullanılacak dağıtıcı. Seçenekler: Otomatik, Docker, Kubernetes, Podman(Deneysel). | `Auto`                                          |
| `GPUSTACK_RUNTIME_DEPLOY_API_CALL_ERROR_DETAIL`                    | Dağıtım sırasında API çağrı hatasının ayrıntılandırılmasını etkinleştirin. | `1`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_PRINT_CONVERSION`                         | Dağıtım sırasında dönüşümün yazdırılmasını etkinleştirin. GPUStack Çalışma Zamanı, belirli Container Runtime API çağrılarına (ör. Docker SDK, Kubernetes API, Podman SDK) dönüştürülecek birleşik bir İş Yükü tanımı API'si sağlar. Bu seçeneğin etkinleştirilmesi, hata ayıklama amacıyla INFO günlüğündeki son dönüştürülen API çağrılarını yazdıracaktır. | `0`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_ASYNC`                                    | Eşzamansız dağıtımı etkinleştirin. | `1`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_ASYNC_THREADS`                            | İş parçacığı havuzundaki iş parçacıklarının sayısı. | (boş) |
| `GPUSTACK_RUNTIME_DEPLOY_MIRRORED_NAME`                            | Dağıtıcının adı. | (boş) |
| `GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT_IGNORE_ENVIRONMENTS`  | Yansıtılmış dağıtım sırasında göz ardı edilecek ortam değişkeni adları. | (boş) |
| `GPUSTACK_RUNTIME_DEPLOY_MIRRORED_DEPLOYMENT_IGNORE_VOLUMES`       | Yansıtılmış dağıtım sırasında yok sayılacak birim bağlama hedefleri. | (boş) |
| `GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_REGISTRY_USERNAME`      | Varsayılan kapsayıcı kayıt defteri için kullanıcı adı. GPUStack koşucu görüntüleri, kimlik doğrulamalı erişim gerektiren bir kapsayıcı kayıt defterinde barındırılıyorsa, bu değişkeni, her GPUStack çalışanın (veya hepsi bir arada GPUStack sunucusunun) başlangıcındaki erişim kullanıcı adına ayarlayın. Uygulamada, erişim kullanıcı adının bunun yerine gerçek kapsayıcı çalışma zamanında yapılandırılması önerilir. | (boş) |
| `GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_REGISTRY_PASSWORD`      | Varsayılan kapsayıcı kaydının şifresi. GPUStack koşucu görüntüleri, kimlik doğrulamalı erişim gerektiren bir kapsayıcı kayıt defterinde barındırılıyorsa, bu değişkeni, her GPUStack çalışanın (veya hepsi bir arada GPUStack sunucusunun) başlangıcında erişim parolasına ayarlayın. Uygulamada, erişim parolasının bunun yerine gerçek kapsayıcı çalışma zamanında yapılandırılması önerilir. | (boş) |
| `GPUSTACK_RUNTIME_DEPLOY_DEFAULT_CONTAINER_NAMESPACE`              | Varsayılan çalıştırıcı konteyner görüntüleri için ad alanı. GPUStack koşucu görselleri `gpustack` ad alanının dışında barındırılıyorsa, ör. `gpustack-ai`, bu değişkeni `gpustack-ai` olarak ayarlayın. Çok düzeyli bir ad alanı için, ör. `awesome.com/amazing-group/amazing-subgroup/gpustack-ai`, `--system-default-container-registry` (veya çalışan `system_default_container_registry` yapılandırma anahtarı veya `GPUSTACK_SYSTEM_DEFAULT_CONTAINER_REGISTRY` ortam değişkeni) aracılığıyla üst ad alanıyla kayıt defterini bildirin, ör. `--system-default-container-registry=awesome.com/amazing-group/amazing-subgroup`. | `gpustack` |
| `GPUSTACK_RUNTIME_DEPLOY_IMAGE_PULL_POLICY`                        | Dağıtıcı için görüntü çekme politikası (örneğin, Her Zaman, IfNotPresent, Never). | `IfNotPresent`                                  |
| `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY`                      | Dağıtım sırasında, Konteyner Cihaz Arayüzü (CDI) spesifikasyonlarını içeren dizinin yolu veya CDI spesifikasyonlarının oluşturulacağı dizin. | `/var/run/cdi`                                  |
| `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_CDI`                     | Konteyner Çalışma Zamanına konteynere hangi cihazların enjekte edileceğini söylemek için kullanılan konteyner cihazı arayüzlerinin manuel eşlemesi, örneğin `nvidia.com/devices=nvidia.com/gpu;amd.com/devices=amd.com/gpu`. Anahtar, kaynak anahtarıdır ve değer, Konteyner Cihaz Arayüzü (CDI) anahtarıdır. | Her satıcı tarafından adlandırılan varsayılan değerler |
| `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES` | Konteyner Çalışma Zamanına hangi cihazların konteynere enjekte edileceğini söylemek için kullanılan, çalışma zamanı görünür cihazları ortam değişkenlerinin manuel eşlemesi, örneğin, `nvidia.com/devices=NVIDIA_VISIBLE_DEVICES;amd.com/devices=AMD_VISIBLE_DEVICES`. Anahtar, kaynak anahtarıdır ve değer, ortam değişkeninin adıdır. | Her satıcı tarafından adlandırılan varsayılan değerler |
| `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_BACKEND_VISIBLE_DEVICES` | Cihaz Çalışma Zamanına (örn., ROCm, CUDA, OneAPI) kapsayıcı içinde hangi cihazların kullanılacağını söylemek için kullanılan arka uç görünür cihaz ortam değişkenlerinin manuel eşlemesi, örn., `nvidia.com/devices=CUDA_VISIBLE_DEVICES;amd.com/devices=ROCR_VISIBLE_DEVICES`. Anahtar, kaynak anahtarıdır ve değer, ortam değişkeni adlarının bir listesidir. | Her satıcı tarafından adlandırılan varsayılan değerler |
| `GPUSTACK_RUNTIME_DEPLOY_RUNTIME_VISIBLE_DEVICES_VALUE_UUID`       | Verilen çalışma zamanı görünür aygıt ortam değişkenleri için UUID'leri kullanın. | (boş) |
| `GPUSTACK_RUNTIME_DEPLOY_BACKEND_VISIBLE_DEVICES_VALUE_ALIGNMENT`  | Verilen arka uç görünür aygıt ortam değişkenleri için değer hizalamasını etkinleştirin. | `ASCEND_RT_VISIBLE_DEVICES,NPU_VISIBLE_DEVICES` |
| `GPUSTACK_RUNTIME_DEPLOY_CPU_AFFINITY`                             | Dağıtılan iş yükleri için CPU benzeşimini etkinleştirin. | `0`                                             |
| `GPUSTACK_RUNTIME_DEPLOY_NUMA_AFFINITY`                            | Dağıtılan iş yükleri için NUMA benzeşimini etkinleştirin. Etkinleştirildiğinde `GPUSTACK_RUNTIME_DEPLOY_CPU_AFFINITY` de ima edilir. | `0`                                             |

#### Docker Deployer'a Özel Değişkenler { #docker-deployer-specific-variables }

| Değişken | Açıklama | Varsayılan |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| `GPUSTACK_RUNTIME_DOCKER_HOST`                      | Docker bağlantısı için ana bilgisayar. Varsayılan Docker ana bilgisayarını geçersiz kılmak için kullanılır. | `http+unix:///var/run/docker.sock` |
| `GPUSTACK_RUNTIME_DOCKER_PAUSE_IMAGE`               | Docker'deki duraklatma kapsayıcısı için kullanılan kapsayıcı resmi. | `gpustack/runtime:pause`           |
| `GPUSTACK_RUNTIME_DOCKER_UNHEALTHY_RESTART_IMAGE`   | Docker'de kapsayıcının sağlıksız yeniden başlatılması için kullanılan kapsayıcı görüntüsü. | `gpustack/runtime:health`          |
| `GPUSTACK_RUNTIME_DOCKER_RESOURCE_INJECTION_POLICY` | Docker konuşlandırıcı için kaynak ekleme politikası (ör. Env, CDI). <br/>`Env`: Kaynakları `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES`'e dayalı standart ortam değişkenini kullanarak enjekte eder. <br/>`CDI`: `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_CDI`'e dayalı olarak CDI kullanarak kaynakları enjekte eder. | `Env`                              |
| `GPUSTACK_RUNTIME_DOCKER_CDI_SPECS_GENERATE`        | CDI kaynak ekleme politikasını kullanırken dağıtım sırasında CDI spesifikasyonları oluşturun, `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY`'in mevcut olmasını gerektirir. Yalnızca `GPUSTACK_RUNTIME_DOCKER_RESOURCE_INJECTION_POLICY` `CDI` olarak ayarlandığında çalışır. Dağıtıcı için CDI spesifikasyonlarını oluşturmak amacıyla dahili bilgiyi kullanarak, çıktı dosyası CDI spesifikasyonlarını oluşturan diğer araçlarla (örneğin, NVIDIA Container Toolkit) çakışıyorsa, lütfen bunu devre dışı bırakın ve çıktı dosyasını manuel olarak kaldırın. | `1`                                |

#### Kubernetes Dağıtıcısına Özel Değişkenler { #kubernetes-deployer-specific-variables }

| Değişken | Açıklama | Varsayılan |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| `GPUSTACK_RUNTIME_KUBERNETES_NODE_NAME`                      | İş yüklerinin dağıtılacağı Kubernetes Düğümünün adı. | (boş) |
| `GPUSTACK_RUNTIME_KUBERNETES_NAMESPACE`                      | İş yüklerinin dağıtılacağı Kubernetes'in ad alanı. | `default`       |
| `GPUSTACK_RUNTIME_KUBERNETES_DOMAIN_SUFFIX`                  | Kubernetes hizmetleri için alan adı son eki. | `cluster.local` |
| `GPUSTACK_RUNTIME_KUBERNETES_SERVICE_TYPE`                   | Kubernetes hizmetler için hizmet türü. Seçenekler: ClusterIP, NodePort, LoadBalancer. | `ClusterIP`     |
| `GPUSTACK_RUNTIME_KUBERNETES_QUORUM_READ`                    | Kubernetes hizmetleri için yetersayı okumanın kullanılıp kullanılmayacağı. | `0`             |
| `GPUSTACK_RUNTIME_KUBERNETES_DELETE_PROPAGATION_POLICY`      | Kubernetes kaynakları için silme yayılım politikası. Seçenekler: Foreground, Background, Orphan. | `Foreground`    |
| `GPUSTACK_RUNTIME_KUBERNETES_RESOURCE_INJECTION_POLICY`      | Kubernetes konuşlandırıcı için kaynak ekleme politikası. Seçenekler: Otomatik, Zarf, KDP. <br/>`Auto`: Ortama göre kaynak enjeksiyon politikasını otomatik olarak seçin. <br/>`Env`: Standart ortam değişkenini kullanarak kaynakları enjekte eder, `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES`'ye dayalı olarak temel Container Toolkit'e bağlıdır. <br/>`KDP`: Kubernetes Cihaz Eklentisini kullanarak kaynakları enjekte eder. | `Auto`          |
| `GPUSTACK_RUNTIME_KUBERNETES_KDP_PER_DEVICE_MAX_ALLOCATIONS` | Kubernetes Cihaz Eklentisinde bir cihaz için maksimum tahsisler. | `10`            |
| `GPUSTACK_RUNTIME_KUBERNETES_KDP_DEVICE_ALLOCATION_POLICY`   | Kubernetes Cihaz Eklentisi için cihaz tahsis politikası. Seçenekler: Otomatik, CDI, Zarf, Opak. <br/>`Auto`: Ortama göre cihaz tahsis politikasını otomatik olarak seçin. <br/>`Env`: `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_RUNTIME_VISIBLE_DEVICES`'ye dayalı olarak çalışma zamanında görülebilen ortam değişkenlerini kullanarak cihazları tahsis eder; Container Toolkit desteği gerektirir. <br/>`CDI`: `GPUSTACK_RUNTIME_DEPLOY_RESOURCE_KEY_MAP_CDI`'e dayalı olarak oluşturulan CDI spesifikasyonlarını kullanarak cihazları tahsis eder, hata ayıklamayı ve sorun gidermeyi kolaylaştırır; `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY`'in var olmasını gerektirir. <br/>`Opaque`: Dağıtım için uygun ancak sorun gidermesi zor olan tahsis için dahili mantığı kullanır. | `Auto`          |
| `GPUSTACK_RUNTIME_KUBERNETES_KDP_CDI_SPECS_GENERATE`         | Dağıtım sırasında CDI spesifikasyonları oluşturun, `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY`'in mevcut olmasını gerektirir. Yalnızca `GPUSTACK_RUNTIME_KUBERNETES_KDP_DEVICE_ALLOCATION_POLICY` `CDI` olarak ayarlandığında çalışır. Dağıtıcı için CDI spesifikasyonlarını oluşturmak amacıyla dahili bilgiyi kullanarak, çıktı dosyası CDI spesifikasyonlarını oluşturan diğer araçlarla (örneğin, NVIDIA Container Toolkit) çakışıyorsa, lütfen bunu devre dışı bırakın ve çıktı dosyasını manuel olarak kaldırın. | `1`             |

#### Podman Dağıtıcısına Özel Değişkenler { #podman-deployer-specific-variables }

!!! note

    Podman dağıtıcısı deneyseldir ve 4.9 veya daha yüksek bir sürüme ihtiyaç duyar.

| Değişken | Açıklama | Varsayılan |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| `GPUSTACK_RUNTIME_PODMAN_HOST`                    | Podman bağlantısı için ana bilgisayar. Varsayılan Podman ana bilgisayarını geçersiz kılmak için kullanılır. | `http+unix:///run/podman/podman.sock` |
| `GPUSTACK_RUNTIME_PODMAN_PAUSE_IMAGE`             | Podman'da duraklatma kapsayıcısı için kullanılan kapsayıcı resmi. Varsayılan `GPUSTACK_RUNTIME_DOCKER_PAUSE_IMAGE` ile aynıdır. | `gpustack/runtime:pause`              |
| `GPUSTACK_RUNTIME_PODMAN_UNHEALTHY_RESTART_IMAGE` | Podman'da kapsayıcının sağlıksız yeniden başlatılması için kullanılan kapsayıcı görüntüsü. Varsayılan `GPUSTACK_RUNTIME_DOCKER_UNHEALTHY_RESTART_IMAGE` ile aynıdır. | `gpustack/runtime:health`             |
| `GPUSTACK_RUNTIME_PODMAN_CDI_SPECS_GENERATE`      | Dağıtım sırasında CDI spesifikasyonları oluşturun, `GPUSTACK_RUNTIME_DEPLOY_CDI_SPECS_DIRECTORY`'in mevcut olmasını gerektirir. Dağıtıcı için CDI spesifikasyonlarını oluşturmak amacıyla dahili bilgiyi kullanarak, çıktı dosyası CDI spesifikasyonlarını oluşturan diğer araçlarla (örneğin, NVIDIA Container Toolkit) çakışıyorsa, lütfen bunu devre dışı bırakın ve çıktı dosyasını manuel olarak kaldırın. Varsayılan `GPUSTACK_RUNTIME_DOCKER_CDI_SPECS_GENERATE` ile aynıdır. | `1`                                   |
