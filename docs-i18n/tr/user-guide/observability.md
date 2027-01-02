---
translation_status: translated
---

# Gözlemlenebilirlik { #observability }

GPUStack metriklerini Prometheus ve Grafana ile izleyin ve tek tek istekleri incelemek için çıkarım günlüklerini ve izlerini kullanın.

## Genel Bakış { #overview }

GPUStack, model sunumu ve GPU kaynak yönetimi için kapsamlı bir ölçüm seti sağlar. Kullanıcılar, Prometheus ve Grafana'yı entegre ederek bu ölçümleri gerçek zamanlı olarak toplayabilir, saklayabilir ve görselleştirebilir, böylece etkili izleme ve sorun giderme işlemleri yapılabilir.

## Yerel model izleme { #native-model-monitoring }

**Model Service → Deployments** altında dağıtım adını açın. Overview, Monitoring, Instances, GPU Resources ve Configuration sekmeleri bulunur. İzleme grupları ayrı ayrı açılabilir; zaman, örnek ve PD rolü filtrelerini paylaşır.

- Grafikler çıkarım motoru metriklerini kullanır. Eksik motor örnekleri ağ geçidi değerleriyle doldurulmaz. PD gecikmesi kaynak rolüyle gösterilir ve yerel alt isteği ölçer; otomatik olarak tüm istemci isteğini temsil etmez.
- Desteklenen gecikme istatistikleri Avg, P50, P95 ve P99'dur. İstatistik satırı seçilen aralığın tamamını, grafik noktaları sayfada belirtilen daha kısa hız aralığını kapsar. Eksik gözlemler sıfır yapılmaz; desteklenmeyen, uygulanamayan, başarısız ve eski veriler ayrılır.
- GPU ve sunucu geçmişi sahip bilgisi içeren kararlı kimlikleri kullanır. Yeni geçmiş serileri için Worker'ları güncelleyin. Eski Worker'ların son bildirdiği değerler gösterilebilir; doğrulanamayan geçmiş GPU indekslerinden tahmin edilmez. Fiziksel değerler paylaşılan cihazdaki veya sunucudaki diğer iş yüklerini de içerir.
- Motor geçmişi mevcut örnekleri ve gözlemlenen kaynak nesillerini; donanım geçmişi şu anda ilişkili cihazları ve kaydedilen sahipliği kapsar. Tam bir geçmiş yerleşim denetimi değildir.

Model izleme, model panosuna yönlendirme ve kıyaslama izleme için kuruluşun Owner rolü veya platform yöneticisi erişimi gerekir. GPUStack ayrıca istenen dağıtımın veya kıyaslamanın ve ilişkili kaynakların görünürlüğünü denetler.

Worker ve GPU izleme ve panolarına yönlendirme, kaynak görünürlüğüne göre yetkilendirilir. Kuruluş üyeleri bu uçları görüntüleyebildikleri kaynaklar için kullanabilir. Grafana ve Prometheus proxy uçları kendi erişim izinlerini uygular.

API uçları `GET /v2/models/{id}/metrics` ve `GET /v2/models/{id}/resource-metrics`'tir. Yalnızca kontrollü filtreleri kabul ederler; istemci PromQL'i kabul edilmez. Grafikler, tablolar ve CSV aynı yetkilendirilmiş sonuçları kullanır.

## Dahili Gözlemlenebilirlik (Varsayılan) { #built-in-observability-default }

Varsayılan olarak GPUStack gömülü Prometheus ve Grafana ile başlar. Bunlara şu yollarla erişebilirsiniz:

- **Prometheus**: `http://your_gpustack_server_host_ip/prometheus`
- **Grafana**: `http://your_gpustack_server_host_ip/grafana`

Yerleşik Grafana, anonim Görüntüleyici erişimi için yapılandırılmıştır ve oturum açma formu devre dışı bırakılmıştır. Yönetici kimlik bilgileri varsayılan olarak `admin` / `grafana` olarak kalır.

## Harici Gözlemlenebilirlik (Opsiyonel) { #external-observability-optional }

Harici bir Prometheus/Grafana yığını istiyorsanız sağlanan Docker Compose dosyalarını kullanmanızı öneririz:

En son kararlı sürümü kopyalamak için aşağıdaki komutları çalıştırın:

```bash
LATEST_TAG=$(
    curl -s "https://api.github.com/repos/gpustack/gpustack/releases" \
    | grep '"tag_name"' \
    | sed -E 's/.*"tag_name": "([^"]+)".*/\1/' \
    | grep -Ev 'rc|beta|alpha|preview' \
    | head -1
)
echo "Latest stable release: $LATEST_TAG"
git clone -b "$LATEST_TAG" https://github.com/gpustack/gpustack.git
cd gpustack/docker-compose
```

Başlamadan önce, `GPUSTACK_GRAFANA_URL`'i tarayıcı tarafından erişilebilen bir Grafana URL'sine ayarlayın (`grafana` gibi yalnızca kapsayıcı ana bilgisayar adı değil). Compose dosyası, GPUStack'in yerleşik izleme grafiklerinin doğrudan Prometheus'u sorgulayabilmesi için Compose ağında varsayılan olarak `GPUSTACK_PROMETHEUS_URL` değerini `http://prometheus:9090` olarak ayarlar.

Harici Prometheus/Grafana'yı başlatın (bu, yerleşik yığını devre dışı bırakır):

```bash
sudo docker compose -f docker-compose.external-observability.yaml up -d
```

Zaten harici bir Prometheus/Grafana yığınınız varsa, bunu manuel olarak yapılandırabilirsiniz:

1. **Prometheus'u GPUStack ölçümlerini çıkaracak şekilde yapılandırın**
   GPUStack ölçüm uç noktası (varsayılan `:10161`) ve çalışan keşif uç noktası için hedefler ekleyin. Örnek:

   ```yaml
   scrape_configs:
     - job_name: gpustack-worker-discovery
       scrape_interval: 5s
       http_sd_configs:
         - url: "http://<gpustack_server_host>:10161/metrics/targets"
           refresh_interval: 1m
     - job_name: gpustack-server
       scrape_interval: 10s
       static_configs:
         - targets: ["<gpustack_server_host>:10161"]
   ```

   `tunnel` proxy modundaki worker'lara yalnızca sunucunun ileri vekil sunucusu (varsayılan port `30079`) üzerinden erişilebilir ve bu vekil, aktardığı her isteği doğrular. Bu worker'ların ölçümlerini kazanmak için, vekil atlama kimlik bilgisi olarak bir kümenin kayıt belirtecini sunan bir iş ekleyin. Bu belirteç, worker eklerken arayüzde gösterilen komutta yer alır. Gizli tutun, çünkü bu belirteçle kümeye worker da eklenebilir. Arayüzde oluşturulan API anahtarları 401 ile reddedilir. Varsayılan olan gömülü ağ geçidinde bu bağlantı noktası yalnızca sunucu konteynerinin içinden gelen bağlantıları kabul eder:

   ```yaml
     - job_name: gpustack-proxy-worker-discovery
       scrape_interval: 5s
       proxy_url: "http://<gpustack_server_host>:30079"
       authorization:
         credentials: "<cluster_registration_token>"
       http_sd_configs:
         - url: "http://<gpustack_server_host>:10161/metrics/proxy-targets"
           refresh_interval: 1m
   ```
2. **GPUStack kontrol panellerini Grafana'ya aktarın**
   Başlangıç noktası olarak `docker-compose/grafana/grafana_dashboards/` dizininde sağlanan kontrol panellerini kullanın.
3. **GPUStack'i Grafana ve Prometheus'unuza yönlendirin**
   Kontrol paneli yönlendirmelerinin çalışması için `GPUSTACK_GRAFANA_URL` değerini tarayıcıdan erişilebilen Grafana URL'sine ayarlayın ve yerleşik izleme grafiklerinin ölçümleri sorgulayabilmesi için `GPUSTACK_PROMETHEUS_URL` değerini GPUStack Sunucusundan erişilebilen Prometheus temel URL'sine ayarlayın.

## Metriklere Erişim { #accessing-metrics }

- **GPUStack Metrikleri Uç Noktası**:
  `http://<gpustack_server_host>:10161/metrics`'deki ölçümlere erişim
- **GPUStack Çalışan Metrik Hedefleri**:
  `http://<gpustack_server_host>:10161/metrics/targets`'deki ölçümlere erişim
- **Prometheus Kullanıcı Arayüzü**:
  Prometheus'a varsayılan olarak `http://<host>:19090` adresinden veya `--builtin-prometheus-port` / `GPUSTACK_BUILTIN_PROMETHEUS_PORT` ile yapılandırılan bağlantı noktasından erişin.
- **Grafana kullanıcı arayüzü**:
  Grafana'ya varsayılan olarak `http://<host>:13000` adresinden veya `--builtin-grafana-port` / `GPUSTACK_BUILTIN_GRAFANA_PORT` ile yapılandırılan bağlantı noktasından erişin. Yerleşik Grafana, oturum açma formu devre dışı bırakılarak anonim Görüntüleyici erişimi için yapılandırılmıştır. Yönetici kimlik bilgileri varsayılan olarak `admin` / `grafana` olarak kalır.

## Çıkarım Günlükleri ve İzleri { #inference-logs-and-traces }

Çıkarım günlüklerini, izlerini ve kullanım kayıtlarını bulmak için `X-GPUStack-Request-Id` yanıt başlığını kullanın. Paketle gelen ağ geçidi bu başlığı her zaman ekler. Docker sunucuları varsayılan olarak izleri gömülü Tempo'ya aktarır. Helm sunucu sürümleri varsayılan olarak ayrı bir Tempo iş yükü dağıtır. Günlük aktarımı ayrı yapılandırılır ve bir günlük uç noktası gerektirir.

Yerel modda (ağ geçidi devre dışıyken) GPUStack her çıkarım isteği için her zaman bir platform UUID değeri üretir, bunu `X-GPUStack-Request-Id` yanıt başlığında döndürür ve kullanım kayıtlarına işler. İz veya günlük aktarımı etkinleştirildiğinde, Worker ve motor günlükleri, izler ve kullanım kayıtlarının aynı kimliği paylaşması için alt bileşenlere iletilen istekte istemcinin gönderdiği `X-Request-Id` değerini de değiştirir. İstemci tarafında döndürülen platform kimliğini kendi iş isteği kimliğinizle eşleştirin. Her iki aktarım da devre dışıysa GPUStack alt bileşenlere iletilen istemci `X-Request-Id` değerini korur ancak `X-GPUStack-Request-Id` yanıt başlığını döndürmeye devam eder.

| İz hedefi veya ayarı | Docker | Helm |
| --- | --- | --- |
| Yerleşik Tempo | Sunucuda varsayılan | Sunucu sürümünde varsayılan |
| Harici OTLP/gRPC alıcısı | `GPUSTACK_TRACE_OTLP_ENDPOINT` ayarlayın | `tracing.endpoint` ayarlayın |
| Yerleşik Tempo bloklarının saklama süresi (varsayılan `168h`) | `GPUSTACK_BUILTIN_TEMPO_RETENTION` ayarlayın | `tracing.tempo.retention` ayarlayın |
| Devre dışı | `GPUSTACK_DISABLE_TRACING=true` ayarlayın | `tracing.enabled=false` ayarlayın |

Tempo, saklama süresi dolan blokları düzenli temizlik sırasında siler. Saklama süresi, blokların yaşını belirler. Toplam disk kullanımı, alınan izlerin hacmine ve önden yazma günlüğü (WAL), blok birleştirme ve silinmeyi bekleyen bloklar için gereken alana bağlıdır.

Saklanan blokların kaplayacağı alanı hesaplamak için saniyede alınan iz sayısını, iz başına diskteki ortalama blok baytı ve saniye cinsinden saklama süresiyle çarpın. Örnek hesapta saniyede 10 istek, %100 örnekleme, örneklenen istek başına bir iz ve iz başına diskte 1.000 blok baytı varsayın. Bu, günde yaklaşık 864 MB ve yedi günde yaklaşık 6,05 GB blok alanı demektir. Örnek olarak %50 ek alan ayrıldığında toplam yaklaşık 9,1 GB olur. Gerekli birim kapasitesini ve ek alanı belirlemek için temsili bir iş yükünde iz başına blok baytını ve WAL, blok birleştirme ve silinmeyi bekleyen blokların en yüksek alan kullanımını ölçün.

Dağıtım ayrıntılarındaki `Request Tracing` sekmesi ilk sorguda varsayılan olarak son 24 saatten eşleşen en fazla 20 platform isteğini gösterir. Kuruluş sahipleri ve platform yöneticileri, erişebildikleri modellerin izlerini görüntüleyebilir. Zaman aralığını seçin ve örneğe, HTTP durumuna veya minimum istek süresine göre filtreleyin. Belirli bir isteği bulmak için `X-GPUStack-Request-Id` değerinin tamamını yapıştırın. Harici Tempo için sorgu uç noktasını `GPUSTACK_TRACE_QUERY_URL` veya `tracing.queryURL` ile ayarlayın.

`GET /v2/models/{id}/request-traces/capabilities` yanıtında hem `tracing_enabled` hem de `trace_query_configured` değeri `true` olmalıdır. İlki `false` ise iz aktarımını, yalnızca ikincisi `false` ise sunucudaki Tempo sorgu istemcisini ve HTTP uç noktasını (`GPUSTACK_TRACE_QUERY_URL` veya Helm'de `tracing.queryURL`) kontrol edin. Tek başına OTLP alıcısı sorguları yanıtlayamaz.

[Enterprise kaynak havuzlarında](https://docs.gpustack-enterprise.ai/enterprise/resource-pools/#investigate-a-slow-request-with-request-traces) `pool.queue_wait` (GPU bekleme), `pool.drain_previous` (önceki isteklerin tamamlanması) ve `pool.model_switch` (sonraki modelin başlatılması) sürelerini karşılaştırın. Geçiş uzuyorsa örnek başlangıç günlüklerini havuzun geçiş geçmişiyle karşılaştırın. İz sorguları yapılandırılmamış olsa da yetkili kullanıcılar geçmişi görebilir.

Aynı filtrelerle sonuç eklemek için **Daha fazla yükle** düğmesini kullanın. Her tıklama tek bir arama yapar. Yoğun zamanlarda bazı istekler örnekleme girmeyebilir. Yedek modele geçildiğinde iki modelin altında da birer kayıt görünebilir. HTTP 200 alındıktan sonra bağlantısı kesilen bir akış hem **2xx** hem de **Bağlantı kesildi** filtresiyle eşleşebilir. Nihai sonucu, yeniden denemeleri ve kaydedilen Router, Prefill ve Decode span'lerini görmek için istek ayrıntılarını açın. Doğrudan örneğe yapılan çağrılar listede gösterilmez.

`GET /v2/models/{id}/request-traces` API’si `q` (platform isteğinin tam kimliği), `window` veya `start` ve `end` (Unix saniyesi), `instance_id` (platform giriş örneği), `http_status`, `min_duration_ms` ve `page_size` (1–200) parametrelerini kabul eder. Devam etmek için filtreleri koruyup `window` yerine `next_query` alanlarını kullanın. Yinelenen kayıtları `trace_id` ve `entry_span_id` çiftine göre ayıklayın. `truncated` değeri `true` ise yoğun bir zaman aralığının bir kısmı atlandığı veya Tempo tüm arama görevlerini tamamlamadığı için sonuçlar eksiktir. Tempo aramanın tamamlanmadığını bildirirse ve eşleşme yoksa API, isteğin yeniden denenebilmesi için HTTP 503 döndürür.

Harici Tempo kullanırken her GPUStack kurulumu için ayrı bir Tempo kiracısı veya ayrı bir Tempo örneği gerekir. Bir kuruluma ait tüm iz yazma ve sorgulama işlemlerini aynı kiracıya yönlendirin. Model kimlikleri yalnızca ilgili GPUStack kurulumu içinde benzersizdir. Kiracı paylaşılırsa kullanıcılar başka bir kurulumda aynı model kimliğine ait istekleri görebilir.

Günlük aktarımı etkin olduğunda Sunucu ve Worker'lar kapsayıcı konsoluna tek bir JSON akışı yazar. Alloy bu akışı desteklenen motor günlüğü biçimleriyle birlikte okur. Atılan kayıtları kontrol etmek için Alloy'un `otelcol_processor_filter_logs_filtered_total` metriğine `engine_format` veya `higress_format` bileşeniyle bakın. Motor filtresi, tanınan bir günlük öneki olmayan bağımsız düz metin satırlarını eler.

Standart vLLM ve SGLang başlatmalarında GPUStack, etkinleştirilen günlük aktarımını (`vLLM >= 0.10.1`, `SGLang >= 0.5.9`) ve yönetilen runner görüntülerinde iz aktarımını (`vLLM >= 0.17.0`, `SGLang >= 0.5.12`) otomatik olarak yapılandırır. Yönetilen PD Router tarifleri, destekledikleri varsayılan gözlemlenebilirlik ayarlarını uygular. Eski veya özel görüntüler mevcut başlatma davranışını korur ve açıkça belirtilen telemetri ayarlarıyla çalışmaya devam eder; açık ayarlar her zaman önceliklidir.

Tek bir dağıtımın motorları ve yönetilen PD Router için otomatik izlemeyi kapatmak üzere dağıtımın ortam değişkenlerine `GPUSTACK_DISABLE_ENGINE_TRACING=1` ekleyip örnekleri yeniden başlatın. Ağ geçidi ve Worker genel izleme ayarlarını kullanmaya devam eder. Değişkeni kaldırdığınızda bir sonraki başlatmada otomatik izleme geri gelir.

Yönetilen motorlar, örneğe özel kimlik bilgileriyle Worker'ın yerel iz proxy'sine bağlanır. Yerleşik Tempo kullanıldığında yerleşik ağ geçidi ve Helm Ingress, `POST /v2/traces/otlp` isteklerini ayrı bir `trace-ingest` işlemine yönlendirir. Bu işlem veritabanında Worker kimliğini ve örnek atamalarını doğrular, kabul edilen kayıtları Tempo’ya iletir. Higress kendi izlerini doğrudan Tempo’ya gönderir. Tempo'ya yazma karşılıklı TLS gerektirir; istemci kimlik bilgileri yalnızca platform bileşenlerine verilir. Genel çıkarım girişleri yeni bir trace ID oluşturur ve çağıranın iz bağlamını devralmaz.

Alıcı aynı anda en fazla 16 yükleme işler ve en fazla dört veritabanı bağlantısı kullanır. Alıcı ve ana API, tüm yükleme yuvaları dolduğunda veya yükleme 4 saniyeyi aştığında HTTP 503 döndürür. Alıcı, istekler arasında paylaşılan Worker kimlik bilgisi sorgusunu da 2 saniyeyle sınırlar. Alıcının durumunu Server API’den ayrı olarak dahili alıcı portunda (varsayılan `30082`) `GET /healthz` ile kontrol edin. Bu kontrol, verilerin Tempo’ya ulaştığını doğrulamaz.

Worker kayıt sırasında yeni bir API anahtarı alırsa, o Worker'ın yerel proxy'si üzerinden iz gönderen çalışan model örneklerini yeniden başlatın. Böylece örnekler yeni iz kimlik bilgilerini alır. Worker aynı API anahtarıyla yeniden başlatıldığında mevcut iz kimlik bilgileri geçerliliğini korur.

Harici alıcının kimlik doğrulaması ve ağ yalıtımı operatörün sorumluluğundadır. İş yükü kapsayıcılarının doğrulama girişini atlayarak ortak alıcıya doğrudan yazmasını engelleyin. Erişilebilir fakat kimlik doğrulamasız bir alıcı kiracı yalıtımı sağlamaz. Platform kimlik bilgilerini ve Worker veri dizinini kapsayıcılara açmayın. Ana makine yetkilerine sahip kapsayıcılar ayrı güvenilir Worker'lar gerektirir. Dağıtım sırasında izleri doğrudan harici bir alıcıya yönlendirmek veya izlemeyi devre dışı bırakmak yerleşik Tempo’yu durdurur.

Platform yöneticileri **Ayarlar > Gözlemlenebilirlik** bölümünde iz ve günlük dışa aktarımını ayrı ayrı etkinleştirebilir. Her iki özellik de **deneyseldir**. İlk kullanımda Docker için `GPUSTACK_MANAGED_TRACE_EXPORT=true` veya `GPUSTACK_MANAGED_LOG_EXPORT=true` ayarlayıp sunucu kapsayıcısını yeniden oluşturun. Helm için `tracing.managedExport` veya `logging.managedExport` seçeneğini etkinleştirip sunucu sürümünü yükseltin. Yönetilen izleme yerleşik Tempo’yu korur ve izlerin bir kopyasını harici alıcıya gönderir. Aynı sinyal için doğrudan hedef belirtmeyin. Günlük toplama kaynaklara erişim gerektirir.

Ayrı bir Docker Worker için günlük toplamayı etkinleştirmek üzere o Worker üzerinde de `GPUSTACK_MANAGED_LOG_EXPORT=true` ayarlayın. Sunucu URL’si doğrulanabilir sertifikalı HTTPS kullanmalıdır. Harici toplayıcının kimlik bilgilerini yalnızca sunucuda saklayın. Yalnızca Worker içeren Helm sürümü kendi günlük hedefini kullanır.

OTLP/gRPC iz adresini (`host:port`) ve tam OTLP/HTTP günlük URL’sini ayrı ayrı belirtin. `Authorization` değerini kaydetmek için [ayar şifreleme anahtarı (otomatik oluşturulan veya `GPUSTACK_SYSTEM_SETTINGS_KEY` ile belirtilen)](../environment-variables.md#authentication-security) gerekir. İzler için TLS, günlükler için HTTPS kullanın. İsteğe bağlı test, ayarları kaydetmeden sunucudan tek bir örnek gönderir. Başarılı sonuç, toplayıcının örneği kabul ettiğini gösterir. Sunucu, kaydedilen değişiklikleri birkaç saniye içinde yükler. Dışa aktarım tüm kuruluşları kapsar. Aşırı yük veya alıcıdaki arızalar veri kaybına yol açabileceğinden gerçek verilerin ulaştığını alıcıda doğrulayın.

### Docker'ı Yapılandırma { #configure-docker }

1. Günlük aktarımını etkinleştirmek için sunucuda ve günlük aktaran her ayrı çalışanda `GPUSTACK_LOG_OTLP_ENDPOINT=http://<collector-host>:4318/v1/logs` değerini ayarlayın. `/var/run/docker.sock:/var/run/docker.sock` soketini bağlayın ve `docker logs` komutunu destekleyen bir günlük sürücüsü kullanın.
2. İzleri harici bir alıcıya aktarmak için sunucuda ve her ayrı çalışanda `GPUSTACK_TRACE_OTLP_ENDPOINT=<collector-host>:4317` değerini ayarlayın. Uzak çalışanlarla yerleşik Tempo'yu kullanmak için [Mevcut Docker Çalışanlarında İzlemeyi Etkinleştirme](../upgrade/cluster.md#enable-tracing-on-existing-docker-workers) bölümüne bakın.
3. `<collector-host>` yerine bu konteynerlerin erişebildiği bir ad veya adres yazın. Değişkenleri `docker run -e` ile ya da Compose dosyanızdaki `environment` altında iletin, ardından konteynerleri yeniden oluşturun.

Docker, Tempo ve Alloy'u GPUStack kapsayıcısında çalıştırır. Tempo, WAL ve blokları `<data_dir>/tempo` altında saklar ve varsayılan olarak hem sorguları hem OTLP alımını yalnızca loopback (`127.0.0.1`) üzerinden dinler. Ayrı Docker Worker'ları, `4317` portunu açmadan yerel Worker ve motor span'lerini Sunucu'nun kimlik doğrulamalı iz alım API'si üzerinden otomatik olarak iletir. İz dosyaları sunucu veri biriminin yaşam döngüsünü izler. Blok saklama süresini değiştirmek için Sunucu'da `GPUSTACK_BUILTIN_TEMPO_RETENTION` değerini ayarlayıp kapsayıcıyı yeniden oluşturun.

Tek bir GPUStack kurulumunda yükü Docker üzerinde çalışan birden fazla sunucu replikasına dağıtıyorsanız her replikada `GPUSTACK_TRACE_OTLP_ENDPOINT` ve `GPUSTACK_TRACE_QUERY_URL` değerlerini aynı harici Tempo örneğini veya kiracısını kullanacak şekilde yapılandırın. Her replika kendi yerleşik Tempo örneğini kullanırsa replikalar farklı iz listeleri döndürebilir veya listedeki bazı izlerin ayrıntılarını getiremeyebilir.

`GPUSTACK_BUILTIN_TEMPO_OTLP_LISTEN_ADDRESS` değişikliği karşılıklı TLS'yi kapatmaz. Worker'lar Tempo istemci sertifikaları yerine Sunucu API'sini kullanır. Tempo yapılandırması hazırlanamazsa kapsayıcı başlatma hata ile durur.

### Helm'i Yapılandırma { #configure-helm }

1. Her GPUStack sürümünün Helm values dosyasında alıcı uç noktalarını yapılandırın. Günlük aktarımını etkinleştirmek için `logging.endpoint`, harici iz alıcısı kullanmak için `tracing.endpoint` değerini ayarlayın. Yalnızca çalışan içeren sürümlerde `tracing.endpoint` değerini ayarlayarak sunucunun alıcısını kullanabilirsiniz.

   ```yaml
   logging:
     endpoint: "http://<collector-host>:4318/v1/logs"
   tracing:
     endpoint: "<collector-host>:4317"
   ```

2. `<collector-host>` yerine alıcı adresini yazın ve Helm sürümünü yükseltin. Collector başka bir ad alanındaysa ad alanını içeren bir Service DNS adı kullanın.

Yerleşik Higress ağ geçidi varsayılan olarak JSON biçiminde erişim günlüğü yazar. Biçimi değiştirmek için Helm values dosyasında `higress-core.meshConfig.accessLogEncoding` ve `higress-core.meshConfig.accessLogFormat` değerlerini ayarlayın.

Tempo ve Alloy imajları, varsayılan değeri `docker.io` olan `global.hub` ayarını kullanır. Özel bir kayıt defterine yansıtırken `gpustack/mirrored-tempo` ve `gpustack/mirrored-alloy` depo yollarını koruyun.

Chart, Tempo'yu Sunucu Pod'larından ayrı çalıştırır ve varsayılan olarak `/var/tempo` yoluna bir `emptyDir` bağlar. Tempo Pod'u değiştirildiğinde bu birimde saklanan izler kaybolur. Pod değişimlerinde izleri korumak için `tracing.tempo.existingClaim` değerini sürümün ad alanındaki mevcut bir PVC'ye ayarlayın. Birim, `10001` UID'si veya grubu tarafından yazılabilir olmalıdır. Blok saklama süresini değiştirmek için `tracing.tempo.retention` değerini ayarlayın ve sürümü yükseltin. Saklama süresi boş veya geçersizse `168h` kullanılır.

Aynı sürümdeki Worker'lar varsayılan olarak dahili Sunucu hizmetinin özel bağlantı noktasına bağlanır. Ingress adresini kullanan uzak Worker’lar verileri bu sunucudaki `POST /v2/traces/otlp` yoluna gönderir. Ingress bu yolu aynı alıcıya yönlendirir. Alıcı bir yükleme yuvası ayırmadan önce Worker kimlik bilgilerini ve kimlik doğrulama ilkelerini denetler. Alıcı portunu (varsayılan `30082`) yalnızca iç ağda erişime açın. API bağlantı noktasına doğrudan gelen istekleri ana işlem karşılar. Sunucu ve yerleşik Higress, Tempo'ya karşılıklı TLS ile yazar; çıkarım kapsayıcıları Tempo istemci kimlik bilgilerini almaz.

GitOps dağıtımlarında, Sunucu sürümünün ad alanında bir Secret oluşturun ve adını `tracing.tempo.queryTLSSecretName` olarak ayarlayın. `ca.crt`, `server.crt`, `server.key`, `client.crt` ve `client.key` dosyalarını ekleyin. Sunucu sertifikası `<release>-tempo.<namespace>.svc.<cluster-domain>` adını kapsamalıdır. Sunucu ve istemci sertifikalarını yenilerken aynı CA'yı kullanın. Tempo ve Sunucu Pod'larını yenilenen sertifikalarla yeniden başlatmak için yeni bir Secret oluşturun ve Helm değerlerindeki adını güncelleyin. Higress'in SDS üzerinden alabilmesi için `client.crt` ve `client.key` ile aynı içerikleri sırasıyla `tls.crt` ve `tls.key` olarak da ekleyin. Yükseltmeden sonra iz kimlik bilgilerini sağlamak için mevcut model örneklerini yeniden başlatın.

İz aktarım uç noktasını değiştirdikten sonra çalışan model örneklerini yeniden başlatın veya yeniden dağıtın.

### Aktarılan Günlükleri Maskeleme { #redact-exported-logs }

Alloy günlükleri aktarmadan önce kayıt gövdesindeki, istisna yığın izindeki ve `path` alanındaki eşleşmeleri `***` ile değiştirebilir. Boş olmayan RE2 düzenli ifadelerinden oluşan bir liste kullanın. Boş liste maskelemeyi devre dışı bırakır. İstek, iz ve span kimlikleri kayıtları ilişkilendirmek için kullanılmaya devam edilebilir.

Docker için günlük aktaran her konteynere `GPUSTACK_LOG_REDACT_PATTERNS` değişkenini bir JSON dize dizisi olarak iletin. Bu örnek e-posta adreslerini ve Çin ana karasındaki cep telefonu numaralarını maskeler.

```bash
GPUSTACK_LOG_REDACT_PATTERNS='["(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+[.][A-Z]{2,}","\\b1[3-9][0-9]{9}\\b"]'
```

Helm için günlük aktaran her sürümde eşdeğer YAML listesini ayarlayın.

```yaml
logging:
  redactPatterns:
    - '(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+[.][A-Z]{2,}'
    - '\b1[3-9][0-9]{9}\b'
```

Kuralları uygulamak için Docker konteynerlerini yeniden oluşturun veya Helm sürümünü yükseltin. Günlük sisteminizde aktarılan kayıtları `request_id` ile kontrol edin. Kurallar GPUStack tarafından yönetilen Alloy'un yeni aktardığı kayıtlara uygulanır. Özgün kayıtlara `docker logs`, `kubectl logs` veya çalışma zamanının günlük dosyalarından erişebilirsiniz. Daha önce aktarılmış kayıtlar ve izler bu kuralların kapsamı dışındadır.

Docker günlük aktarımında hatalı biçimlendirilmiş `GPUSTACK_LOG_REDACT_PATTERNS`, GPUStack hizmetleri başlamadan önce ön çalıştırma adımının çıkmasına neden olur; bu nedenle konteyner başlatmayı tamamlayamaz. Değer, her girdisi boş olmayan bir dize olan geçerli bir JSON dizisi olmalıdır. Konteyner günlüğü `Failed to pre-check the configuration: GPUSTACK_LOG_REDACT_PATTERNS must be a JSON array of strings` hatasını bildirir veya sorunlu girdiyi `GPUSTACK_LOG_REDACT_PATTERNS[<index>] must be a non-empty RE2 expression` olarak tanımlar. JSON'u veya belirtilen girdiyi düzeltin ve ardından konteyneri yeniden oluşturun. Bu ön çalıştırma denetimi boş olmayan RE2 ifadelerini derlemez; Alloy'un derleyemediği bir ifade, GPUStack isteklere hizmet vermeye devam ederken günlük aktarımını yine de durdurabilir.

### Bir İsteği Bulma { #look-up-a-request }

1. Çalışan bir sohbet modeline istek gönderin ve yanıt başlıklarını saklayın. `<gpustack-host>`, `<api-key>` ve `<model-name>` yerine dağıtımınızın değerlerini yazın. Çıkarım izinleri için [API Anahtarı Yönetimi](api-key-management.md) bölümüne bakın.

   ```bash
   curl --silent --show-error --no-buffer \
     --dump-header response-headers.txt \
     'http://<gpustack-host>/v1/chat/completions' \
     --header 'Authorization: Bearer <api-key>' \
     --header 'Content-Type: application/json' \
     --data '{"model":"<model-name>","messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":8,"stream":true}'

   grep -i '^X-GPUStack-Request-Id:' response-headers.txt
   ```

2. Günlük sisteminizde zaman aralığını istek zamanını kapsayacak biçimde ayarlayın ve `request_id` günlük özniteliğiyle filtreleyin. `higress`, `gpustack.server` veya `gpustack.engine` gibi bir kaynak seçmek için `service.name` OTLP kaynak özniteliğini kullanın. Varsa `worker_id`, `model_instance_id` ve `role` alanlarıyla sonuçları daraltabilirsiniz.
3. Bir günlük kaydı OTLP iz kimliği içeriyorsa iz sisteminizde o kimlikle izi bulun. İzleme etkinse günlük aktarımı kapalı olsa bile platform istek kimliğini `gpustack.request_id` span özniteliğiyle arayabilirsiniz.

### Loki ve Grafana Örneği { #example-with-loki-and-grafana }

1. [OTLP alımı ve yapılandırılmış meta verileri etkin](https://grafana.com/docs/loki/latest/send-data/otel/) bir Loki dağıtımında `GPUSTACK_LOG_OTLP_ENDPOINT` veya `logging.endpoint` değerini `http://<loki-host>:3100/otlp/v1/logs` gibi tam alım URL'si olarak ayarlayın. İzler için `GPUSTACK_TRACE_OTLP_ENDPOINT` veya `tracing.endpoint` değerini span gönderen bileşenlerin erişebileceği Tempo OTLP/gRPC adresi olarak ayarlayın. Grafana veri kaynaklarını Loki ve Tempo'nun HTTP sorgu URL'leriyle yapılandırın.
2. Grafana'da `Explore` bölümünü açıp Loki'yi seçin, isteğin zaman aralığını ayarlayın ve `<request-id>` yerine `X-GPUStack-Request-Id` yanıt başlığının değerini yazın. Loki'nin varsayılan OTLP eşlemesi, `service.name` değerini `service_name` akış etiketine dönüştürür ve `request_id` değerini yapılandırılmış meta veri olarak kaydeder.

   ```logql
   {service_name=~"higress|gpustack[.](server|worker|engine)"} | request_id="<request-id>"
   ```

   Sonuçları daraltmak için bu alanları taşıyan kayıtlarda `| worker_id="<worker-id>"` veya `| model_instance_id="<instance-id>"` ifadesini ekleyin.
3. Bir sonuç `trace_id` içeriyorsa bu değeri Tempo veri kaynağının `TraceQL` sorgu alanına kopyalayın. İzleri doğrudan günlük sonuçlarından açmak için Loki'de `^trace_id$` ile eşleşen `Label` türünde bir [türetilmiş alan](https://grafana.com/docs/grafana/latest/datasources/loki/configure/#derived-fields) yapılandırın. Tempo veri kaynağına iç bağlantı ekleyin ve sorgu olarak `${__value.raw}` kullanın.

Veri saklama ve erişim ayarlarını harici platformda yönetin. Kiracı kullanıcıları verileri sorgulayabiliyorsa kiracı yalıtımını o platformda uygulayın.

!!! tip "PD motor günlüklerini bulma"

    SGLang Mooncake için her iki motorun günlüklerini `request_id` ile bulun ve gönderim denemelerini `pd_attempt_id` ile ayırt edin. vLLM NIXL için giriş kaydını `request_id` ile bulun, ardından buradaki `pd_coordinator_id` değerini iki motorun günlüklerinde arayın. Giriş kaydında bu alan yoksa isteğin zamanı ve model örneğiyle Prefill günlüklerini daraltın ve doğruladığınız kayıttaki `pd_coordinator_id` değerini kopyalayın.

### Sistem Sağlığı ve Aktarılan Günlük Sorguları { #system-health-and-exported-log-queries }

Platform yöneticileri, GPUStack'in REST API'si, yerleşik [Asistan](assistant.md) veya [MCP Sunucusu](../integrations/mcp-server.md) aracılığıyla kontrol düzlemi sağlığını inceleyebilir ve aktarılan Loki günlüklerini doğrudan sorgulayabilir:

- **Kontrol düzlemi sağlığı** (`GET /v2/system/health`, `inspect_system_health` aracı): Veritabanı yoklama gecikmesini, Event Bus abone kuyruğu doygunluğunu, sağlıksız worker'ları ve model örneklerini ve günlük aktarımı, günlük sorgulama, izleme ve iz sorgulamanın yapılandırılıp yapılandırılmadığını döndürür. Günlük sorgu arka ucu olmadan da çalışır.
- **Aktarılan sistem günlükleri** (`GET /v2/system/logs`, `query_system_logs` aracı): Sınırlı yapılandırılmış filtrelerle Loki'den aktarılan günlükleri sorgular (`service`: `all`, `gpustack.server`, `gpustack.worker`, `higress` veya `gpustack.engine`; en düşük önem düzeyi `severity` (`ERROR`, `WARNING` veya `INFO`); `request_id`; `trace_id`; `worker_id`; `model_id`; `model_instance_id`; `keyword`; en fazla 24 saatlik zaman penceresi, varsayılan `15m`; `limit` en fazla 100). Döndürülen tanılama metninde bulunan kimlik bilgileri maskelenir.

`/v2/system/logs` ve `query_system_logs` ile mevcut günlükleri aramak için **Ayarlar > Gözlemlenebilirlik > Loki sorgusu** bölümünde Loki temel URL’sini günlük dışa aktarımından ayrı olarak yapılandırın. İsteğe bağlı `Authorization` başlığı HTTPS gerektirir. Sorgu kimlik bilgileri dışa aktarım kimlik bilgilerinden bağımsızdır. URL’yi değiştirirken sorgu kimlik bilgilerini yeniden girin veya temizleyin. Test ayarları kaydetmez ve eşleşme olmasa da başarılı olabilir. Ayarlar sayfası özel ağ adreslerine izin verir ancak geri döngü ve meta veri hizmeti adreslerini engeller.

Sorguları dağıtım sırasında da yapılandırabilirsiniz. Aşağıdaki seçeneklerden birini belirtirseniz Ayarlar sayfasındaki Loki sorgu grubunun tamamı salt okunur olur.

- `--log-query-url` / `GPUSTACK_LOG_QUERY_URL`: Loki HTTP(S) temel URL'si (örneğin `https://loki.example.com:3100`).
- `GPUSTACK_LOG_QUERY_AUTHORIZATION`: Kimlik doğrulamalı HTTPS Loki uç noktaları için isteğe bağlı `Authorization` başlık değeri.
- `--log-query-ca-file` / `GPUSTACK_LOG_QUERY_CA_FILE`: HTTPS Loki uç noktaları için isteğe bağlı özel CA paketi yolu.

Hem `GPUSTACK_LOG_QUERY_AUTHORIZATION` hem de `--log-query-ca-file` / `GPUSTACK_LOG_QUERY_CA_FILE`, `https://` şemalı bir `GPUSTACK_LOG_QUERY_URL` gerektirir.

Komut satırı seçenekleri ortam değişkenlerinden, ortam değişkenleri de YAML ayarlarından önceliklidir. Loki adresinin şemasını, ana makinesini veya bağlantı noktasını değiştirirken devralınan yetkilendirme başlığını ve CA dosyası yolunu aynı yapılandırma kaynağında yeniden ayarlayın veya açıkça boş bırakın. Aksi hâlde sunucu başlamaz. Kimlik doğrulaması gerektiren bir adrese geçerken URL ile kimlik bilgilerini ortam değişkenlerinde birlikte ayarlayın.

## Eski Oluşturma Kurulumlarından Geçiş { #migration-from-older-compose-setups }

Daha önce Prometheus/Grafana'yı GPUStack ile birlikte çalıştırmak için Docker Compose'u kullandıysanız:

- **Harici gözlemlenebilirliği koruyun (süreklilik için önerilir)**:
  Mevcut Prometheus/Grafana konteynerlerinizi çalışır durumda bırakın. Prometheus kazıma hedeflerini yeni GPUStack ölçüm uç noktasına güncelleyin, `GPUSTACK_GRAFANA_URL` değerini tarayıcıdan erişilebilen Grafana adresinize ve `GPUSTACK_PROMETHEUS_URL` değerini GPUStack Sunucusundan erişilebilen Prometheus temel URL'sine ayarlayın.

- **Yerleşik gözlemlenebilirliğe geçin**:
  Eski Prometheus/Grafana kapsayıcılarını durdurun, ardından en yeni `docker-compose.server.yaml`'yi (yalnızca GPUStack) kullanın. Yerleşik Grafana/Prometheus görevi devralacak. Eski yığını salt okunur olarak tutmadığınız sürece, eski Prometheus'un geçmiş ölçümleri taşınmayacaktır.

## Metrik Eşlemeyi Özelleştirme { #customizing-metrics-mapping }

GPUStack, yapılandırma API'si aracılığıyla metrik eşlemesinin dinamik olarak özelleştirilmesini destekler. Bu, hizmeti yeniden başlatmadan çalışma zamanı motor ölçümlerinin GPUStack ölçümleriyle nasıl eşlendiğini güncellemenize olanak tanır. Yapılandırma sunucuda merkezi olarak yönetilir ve HTTP API aracılığıyla erişilebilir veya değiştirilebilir.

### API Uç Noktaları { #api-endpoints }

- **Mevcut Metrik Yapılandırmasını Al**

  - AL `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config`
  - Geçerli metrik eşleme yapılandırmasını JSON formatında döndürür.

- **Metrik Yapılandırmasını Güncelle**

  - POST `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config`
  - Metrik eşleme yapılandırmasını güncellemek için bir JSON yükünü kabul eder. Değişiklikler tüm çalışanlar için anında geçerli olur.

- **Varsayılan Metrik Yapılandırmasını Al**
  - AL `http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/default-config`
  - Referans veya sıfırlama için yararlı olan varsayılan metrik eşleme yapılandırmasını JSON formatında döndürür.

### Örnek Kullanım { #example-usage }

**Mevcut yapılandırmayı al:**

```bash
curl http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config
```

**Yapılandırmayı güncelle:**

```bash
curl -X POST http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/config \
     -H "Content-Type: application/json" \
     -d @custom_metrics_config.json
```

_(burada `custom_metrics_config.json` yeni yapılandırma dosyanızdır)_

**Varsayılan yapılandırmayı al:**

```bash
curl http://<gpustack_server_host>:<gpustack_server_port>/v2/metrics/default-config
```

> **Not**: Yapılandırma geçerli JSON formatında sağlanmalıdır.

## GPUStack Tarafından Ortaya Çıkan Metrikler { #metrics-exposed-by-gpustack }

Aşağıdaki metrikler GPUStack tarafından ortaya çıkarılmıştır ve Prometheus tarafından kazınabilir. Her metrik, küme, çalışan, model ve örnek tanımlamaya yönelik hiyerarşik etiketleri içerir.

### LLM Hizmet Çalışma Zamanı Metrikleri { #llm-serving-runtime-metrics }

| Metrik Adı | Tür | Açıklama |
| -------------------------------------- | --------- | --------------------------------------------------------------------------- |
| gpustack:num_requests_running          | Gauge     | Şu anda işlenmekte olan isteklerin sayısı.                               |
| gpustack:num_requests_waiting          | Gauge     | Kuyrukta bekleyen isteklerin sayısı.                                    |
| gpustack:num_requests_swapped          | Gauge     | CPU'ya aktarılan isteklerin sayısı.                                      |
| gpustack:prefix_cache_hit_rate         | Gauge     | Önek önbellek isabet oranı.                                                      |
| gpustack:kv_cache_usage_ratio          | Gauge     | KV-önbellek kullanım oranı. 1.0 tamamen kullanılmış anlamına gelir.                                 |
| gpustack:prefix_cache_queries          | Counter   | Önek önbellek sorgularının sayısı (toplam token'lar).                              |
| gpustack:prefix_cache_hits             | Counter   | Önek önbellek isabetlerinin sayısı (toplam token'lar).                                 |
| gpustack:prompt_tokens                 | Counter   | İşlenen önceden doldurma token'larının toplam sayısı.                                   |
| gpustack:generation_tokens             | Counter   | Oluşturulan token'ların toplam sayısı.                                           |
| gpustack:request_prompt_tokens         | Histogram | İstek başına işlenen önceden doldurma token'larinin sayısı.                             |
| gpustack:request_generation_tokens     | Histogram | İstek başına işlenen oluşturma token'larinin sayısı.                          |
| gpustack:time_to_first_token_seconds   | Histogram | İlk token'ı oluşturma zamanı.                                               |
| gpustack:inter_token_latency_seconds   | Histogram | Önceki token üretildikten sonra sonraki token'ı oluşturma zamanı. |
| gpustack:time_per_output_token_seconds | Histogram | Oluşturulan token başına süre.                                                   |
| gpustack:e2e_request_latency_seconds   | Histogram | Uçtan uca istek gecikmesi.                                                 |
| gpustack:request_success               | Counter   | Başarılı isteklerin toplam sayısı.                                        |
| gpustack:request_preemptions           | Counter   | Motordan gelen toplam önleme sayısı.                                |

Bu ölçümler, metrics_config.yaml'da tanımlandığı gibi çeşitli çalışma zamanı motorlarından (vLLM, SGLang, MindIE) eşlenir.

### Çalışan Metrikleri { #worker-metrics }

| Metrik Adı | Tür | Açıklama |
| ------------------------------------------------ | ----- | ------------------------------------------------ |
| gpustack:worker_status                           | Gauge | Çalışan durumu (durum etiketiyle).                |
| gpustack:worker_node_os                          | Info  | Çalışan düğümün işletim sistemi bilgisi. |
| gpustack:worker_node_kernel                      | Info  | Çalışan düğümün çekirdek bilgisi.           |
| gpustack:worker_node_uptime_seconds              | Gauge | Çalışan düğümün saniye cinsinden çalışma süresi.            |
| gpustack:worker_node_cpu_cores                   | Gauge | Çalışan düğümün toplam CPU çekirdeği.              |
| gpustack:worker_node_cpu_utilization_rate        | Gauge | Çalışan düğümün CPU kullanım oranı.         |
| gpustack:worker_node_memory_total_bytes          | Gauge | Çalışan düğümün bayt cinsinden toplam belleği.        |
| gpustack:worker_node_memory_used_bytes           | Gauge | Çalışan düğümün bayt cinsinden kullanılan bellek.         |
| gpustack:worker_node_memory_utilization_rate     | Gauge | Çalışan düğümün bellek kullanım oranı.      |
| gpustack:worker_node_gpu                         | Info  | Çalışan düğümün GPU bilgisi.              |
| gpustack:worker_node_gpu_cores                   | Gauge | Çalışan düğümün toplam GPU çekirdekleri.              |
| gpustack:worker_node_gpu_utilization_rate        | Gauge | Çalışan düğümün GPU kullanım oranı.         |
| gpustack:worker_node_gpu_temperature_celsius     | Gauge | Santigrat cinsinden GPU sıcaklığı.                      |
| gpustack:worker_node_gpu_power_limit_watts       | Gauge | Watt cinsinden GPU güç yönetimi sınırı.             |
| gpustack:worker_node_gpu_power_used_watts        | Gauge | Watt cinsinden GPU güç kullanımı.                        |
| gpustack:worker_node_gram_total_bytes            | Gauge | Bayt cinsinden toplam GPU RAM.                          |
| gpustack:worker_node_gram_allocated_bytes        | Gauge | Bayt cinsinden tahsis edilen GPU RAM.                      |
| gpustack:worker_node_gram_used_bytes             | Gauge | Bayt cinsinden kullanılan GPU RAM.                           |
| gpustack:worker_node_gram_utilization_rate       | Gauge | GPU RAM kullanım oranı.                        |
| gpustack:worker_node_filesystem_total_bytes      | Gauge | Bayt cinsinden toplam dosya sistemi boyutu.                  |
| gpustack:worker_node_filesystem_used_bytes       | Gauge | Bayt cinsinden kullanılan dosya sistemi boyutu.                   |
| gpustack:worker_node_filesystem_utilization_rate | Gauge | Dosya sistemi kullanım oranı.                     |

### Sunucu Metrikleri { #server-metrics }

| Metrik Adı | Tür | Açıklama |
| ------------------------------------------- | ----- | ------------------------------------------------------------- |
| gpustack:cluster                            | Info  | Küme bilgisi (kimlik, ad, sağlayıcı).                     |
| gpustack:cluster_status                     | Gauge | Küme durumu (durum etiketiyle).                            |
| gpustack:model                              | Info  | Model bilgisi (kimlik, ad, çalışma zamanı, kaynak, kategori).      |
| gpustack:model_desired_instances            | Gauge | Tüm rollerin toplam hedef örnek sayısı. Dağıtım durdurulduğunda sıfırdır. |
| gpustack:model_running_instances            | Gauge | Yönlendiriciler ve mevcut isteklerini tamamlayan örnekler dahil çalışan örnek sayısı. |
| gpustack:model_unready_instances            | Gauge | Her rol için hesaplanan hazır örnek açığının toplamı. |
| gpustack:model_instance_status              | Gauge | Her model örneğinin durumu (durum etiketiyle).             |
| gpustack:model_instance_restart_count       | Gauge | Model örneği yeniden başlatma sayısı.                                 |
| gpustack:model_instance_latest_restart_time | Gauge | Unix zaman damgası saniyesi olarak model örneği en son yeniden başlatma süresi. |
| gpustack:server_gc_full_duration_seconds    | Histogram | Sunucuda tam çöp toplama (2. nesil) işleminin saniye cinsinden süresi. |

Büyük kümelerde sık yapılan tam çöp toplama işlemleri API isteklerini geciktirebilir. Sunucu metrikleri etkinken her sunucunun tam çöp toplamaya ayırdığı zamanın yüzdesini tahmin etmek için `100 * rate(gpustack:server_gc_full_duration_seconds_sum[15m])` sorgusunu kullanın. Bu değeri istek gecikmesi ve sürecin yerleşik bellek kullanımı (RSS) ile karşılaştırın.

Sunucu varsayılan olarak Python'un çöp toplama eşiklerini korur. Tam çöp toplama sıklığını azaltmayı denemek için sunucuda [`GPUSTACK_SERVER_GC_THRESHOLD2=500`](../environment-variables.md#server-garbage-collection) ayarını yapın ve sunucuyu yeniden başlatın. `threshold2` sonundaki `2`, Python'un en eski neslini belirtir. Eşik, 1. nesil toplama sayısına dayanır. Python tam toplama için [başka koşulları](https://docs.python.org/3.11/library/gc.html#gc.set_threshold) da değerlendirir. Worker eşikleri korunur. Daha yüksek bir eşik, erişilemeyen nesnelerin bellekte daha uzun kalmasına ve bellek kullanımının artmasına yol açabilir. Tek bir toplama işleminin süresini sınırlamaz. Ayarı geri almak için değişkeni kaldırıp sunucuyu yeniden başlatın.

### Olay Veri Yolu Metrikleri { #event-bus-metrics }

| Metrik Adı | Tür | Açıklama |
| ----------------------------------- | ------- | ---------------------------------------------------------------------------------------------------------------- |
| gpustack:bus_subscribers            | Gauge   | `topic` + `source` başına aktif veri yolu aboneleri (birkaç kişi `source=streaming`'i paylaşabilir, açık izleme akışı başına bir tane). |
| gpustack:bus_queue_depth            | Gauge   | `topic`+`source` paylaşan aboneler arasında maksimum kuyruk derinliği.                                                     |
| gpustack:bus_queue_capacity         | Gauge   | Abone başına kuyruk maksimum boyutu (aşağıdaki env düğmesine bakın).                                                               |
| gpustack:bus_queue_full             | Gauge   | 1, eğer `topic`+`source` paylaşan herhangi bir abonenin kuyruğu doluysa.                                                   |
| gpustack:bus_queue_saturation_ratio | Gauge   | Maksimum `qsize / maxsize` `[0, 1]`'de. Sürekli > 0.8 ⇒ yavaş tüketici.                                              |
| gpustack:bus_subscriber_latest_keys | Gauge   | Birleştirilmiş GÜNCELLENMİŞ teslimatı bekleyen maksimum kimlikler (boyut `latest_by_key`).                                            |
| gpustack:bus_events_total           | Counter | `topic`+`source` paylaşımı yapan aboneler arasında toplanan kümülatif olay sayıları. Ekstra etiketler: `kind`, `event_type`.  |

> **Not**: Ayrıntılı izleme ve filtreleme için tüm ölçümler ilgili tanımlayıcılarla (küme, çalışan, model, örnek, kullanıcı) etiketlenmiştir.

## Yüksek Hızlı Ağ (InfiniBand / RoCE) Bağlantı Sağlığı { #high-speed-network-infiniband-roce-link-health }

Linux GPUStack Çalışanları, `10151` bağlantı noktasındaki yerleşik Worker `MetricExporter` aracılığıyla adaptör ve bağlantı noktası bazında InfiniBand ve RoCE bağlantı sağlığı telemetrisi toplar. Hem yerleşik Prometheus yığını hem de harici Prometheus toplayıcıları (`tunnel` proxy modundaki Çalışanlar dahil), harici bir `node_exporter` olmadan bu metrikleri otomatik olarak toplar.

### RDMA Bağlantı Sağlığı Metrikleri { #rdma-link-health-metrics }

#### Bağlantı Noktası Meta Verileri ve Çalışma Durumu { #port-metadata-and-operational-state }

| Metrik Adı | Tür | Açıklama |
| --- | --- | --- |
| `gpustack:worker_rdma_port_info` | Gauge (`1.0`) | Her fiziksel RDMA bağlantı noktası için meta veri serisi. Değişmez etiketleri (`worker_id`, `worker_uuid`, `owner_principal_id`, `adapter`, `port`, `link_layer`) ve değişken meta veri etiketlerini (`netdev`, `pci_bdf`, `rate_gbps`, `worker_name`) taşır. |
| `gpustack:worker_rdma_port_state` | Gauge | Her fiziksel RDMA bağlantı noktasının çalışma durumu kodu: `0=UNKNOWN`, `1=DOWN`, `2=INIT`, `3=ARMED`, `4=ACTIVE`, `5=ACTIVE_DEFER`. Yalnızca değişmez etiketlerle (`worker_id`, `worker_uuid`, `owner_principal_id`, `adapter`, `port`, `link_layer`) anahtarlanır. |

Kümülatif RDMA sayaçları ve `gpustack:worker_rdma_port_state`, yalnızca altı değişmez bağlantı noktası kimlik etiketini (`worker_id`, `worker_uuid`, `owner_principal_id`, `adapter`, `port`, `link_layer`) taşır. Değişken alanlar (`netdev`, `pci_bdf`, `rate_gbps`, `worker_name`) yalnızca `gpustack:worker_rdma_port_info` üzerinde bulunur. Değişken öznitelikleri sayaç serilerinin dışında tutmak, ağ arayüzü yeniden adlandırmalarının, bağlantı hızı yeniden anlaşmalarının veya çalışan yeniden adlandırmalarının kümülatif `_total` zaman serilerini bölmesini önler.

#### Kümülatif Bağlantı Sağlığı ve Aktarım Hızı Sayaçları { #cumulative-link-health-and-throughput-counters }

Aşağıdaki her sayaç yalnızca `(worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)` ile anahtarlanır:

| Metrik Adı | Tür | Birim | Açıklama |
| --- | --- | --- | --- |
| `gpustack:worker_rdma_link_down_total` | Counter | `events` | Kümülatif RDMA bağlantı noktası bağlantı kesilmesi geçiş sayısı. |
| `gpustack:worker_rdma_pcs_symbol_errors_total` | Counter | `errors` | Kümülatif RDMA bağlantı noktası PCS sembol hataları. |
| `gpustack:worker_rdma_fec_corrected_bits_total` | Counter | `bits` | Kümülatif RDMA bağlantı noktası FEC düzeltilmiş bit sayısı. |
| `gpustack:worker_rdma_fec_corrected_blocks_total` | Counter | `blocks` | Kümülatif RDMA bağlantı noktası FEC düzeltilmiş blok sayısı. |
| `gpustack:worker_rdma_fec_uncorrectable_blocks_total` | Counter | `blocks` | Kümülatif RDMA bağlantı noktası FEC düzeltilemeyen blok sayısı. |
| `gpustack:worker_rdma_port_rcv_errors_total` | Counter | `errors` | Kümülatif RDMA bağlantı noktası alım hataları. |
| `gpustack:worker_rdma_port_xmit_discards_total` | Counter | `packets` | Kümülatif RDMA bağlantı noktası iletim atılan paket sayısı. |
| `gpustack:worker_rdma_excessive_buffer_overrun_errors_total` | Counter | `errors` | Kümülatif RDMA bağlantı noktası aşırı arabellek taşması hataları. |
| `gpustack:worker_rdma_np_cnp_sent_total` | Counter | `packets` | Kümülatif RoCE bildirim noktası gönderilen CNP sayısı. |
| `gpustack:worker_rdma_rp_cnp_handled_total` | Counter | `packets` | Kümülatif RoCE tepki noktası işlenen CNP sayısı. |
| `gpustack:worker_rdma_out_of_buffer_total` | Counter | `packets` | Kümülatif RDMA bağlantı noktası arabellek yetersizliği olayları. |
| `gpustack:worker_rdma_rx_bytes_total` | Counter | `bytes` (hız sorgularında `bytes_per_second`) | Kümülatif RDMA bağlantı noktası alınan bayt sayısı. |
| `gpustack:worker_rdma_tx_bytes_total` | Counter | `bytes` (hız sorgularında `bytes_per_second`) | Kümülatif RDMA bağlantı noktası iletilen bayt sayısı. |

Sayaç toplama aşağıdaki kuralları izler:

- **64 bit sayaç önceliği:** GPUStack, dar InfiniBand PMA `counters/` sayaçları (`255` veya `65535` değerinde doyuma ulaşan 8 bit `link_downed` veya 16 bit `symbol_error` gibi) yerine 64 bit satıcı `hw_counters/`, genişletilmiş sayaçlar (`counters_ext/`), netdev sayaçları ve Linux Generic Netlink `ethtool` istatistiklerine öncelik verir.
- **Ayrı FEC serileri:** `gpustack:worker_rdma_fec_corrected_bits_total`, `gpustack:worker_rdma_fec_corrected_blocks_total` ve `gpustack:worker_rdma_fec_uncorrectable_blocks_total` ayrı metrikler olarak kalır. GPUStack düzeltilmiş bitleri hiçbir zaman düzeltilmiş bloklara eklemez.
- **Bayt dönüşümü:** InfiniBand ve RoCE `port_rcv_data` ile `port_xmit_data` sayaçları 4 baytlık sözcükler bildirir ve bayt olarak dışa aktarmak için 4 ile çarpılır; Ethernet `netdev` yedek sayaçları (`statistics/rx_bytes`, `statistics/tx_bytes`) doğrudan bayt olarak dışa aktarılır.
- **`Unavailable` ve `0` anlamı:** Bir sürücü, ağ kartı veya çekirdek bir sayacı sunmadığında ya da `UINT64_MAX` işaret değerini döndürdüğünde GPUStack, `0` yaymak yerine o metrik örneğini `/metrics` çıktısından çıkarır ve arayüzde sayacı `Unavailable` olarak işaretler.

### Toplama Gereksinimleri, Kapsayıcı Notları ve Kapsam Sınırları { #collection-requirements-container-notes-and-scope-boundaries }

- **Otomatik Çalışan sunumu:** Worker `MetricExporter` (`:10151`), hem yerleşik Prometheus hem de harici Prometheus (`tunnel` yönlendirme proxy'si üzerinden toplanan Çalışanlar dahil) için tüm RDMA bağlantı noktası metriklerini doğrudan sunar. `node_exporter` dağıtmayın veya ana bilgisayar-çalışan yeniden etiketleme kuralları eklemeyin.
- **Yalnızca fiziksel PCIe adaptörleri:** GPUStack `/sys/class/infiniband` dizinini inceler ve arızalı ya da gidip gelen bağlantı noktalarının görünür kalması için tüm çalışma durumlarındaki (`DOWN`, `INIT`, `ARMED`, `ACTIVE`, `ACTIVE_DEFER`, `UNKNOWN`) fiziksel ana bilgisayar PCIe InfiniBand ve RoCE bağlantı noktalarını korur. SR-IOV sanal işlevleri (`device/physfn`) ve sanal yazılım RDMA cihazları (PCI `device` sembolik bağlantısı olmayan `rxe`, `siw`) hariç tutulur.
- **Kapsayıcılaştırılmış Çalışanlar:** Ana bilgisayar ağıyla (Docker'da `--network=host` veya Kubernetes'te `hostNetwork: true`) çalışan Linux Çalışanları, etkin ağ ad alanında eşleşen `ifindex` kimliğini doğruladıktan sonra sysfs sayaçlarını okur ve Linux `>= 5.13` Generic Netlink `ethtool` (`ETHTOOL_MSG_FEC_GET`, `ETHTOOL_MSG_STATS_GET`) istatistiklerini doğrudan işlem içinden sorgular. Ne `ethtool` CLI ikili dosyası ne de `CAP_NET_ADMIN` gereklidir. Bir Çalışan yalıtılmış bir ağ ad alanında veya Generic Netlink istatistiklerinin erişilemediği daha eski bir çekirdekte çalıştığında GPUStack desteklenmeyen sayaçları hariç tutar ve arayüzde `0` yerine `Unavailable` gösterir.

!!! note "Kapsam sınırları"

    Ascend NPU yerleşik ürün yazılımı RoCE bağlantı noktaları (Linux `/sys/class/infiniband` dışında yönetilenler) ile Windows veya macOS ana bilgisayarları, Linux ana bilgisayar HCA bağlantı sağlığı toplama kapsamının dışındadır.

### Prometheus Uyarı Kuralları { #prometheus-alerting-rules }

Tekrarlanan RDMA bağlantı kesilmeleri ve yeni gözlemlenen düzeltilemeyen FEC blokları için uyarı almak üzere aşağıdaki kopyalamaya hazır `groups:` kural dosyasını Prometheus yapılandırmanıza ekleyin.

Her iki ifade de `group_left(worker_name, netdev)` kullanarak altı değişmez bağlantı noktası kimlik etiketinin tümü (`worker_id`, `worker_uuid`, `owner_principal_id`, `adapter`, `port`, `link_layer`) üzerinden `gpustack:worker_rdma_port_info` ile birleştirilir. Tam 6 etiketli bağlantı noktası anahtarı üzerinden birleştirme, her fiziksel bağlantı noktası için kesin 1'e 1 eşleşme sağlar ve çok bağlantı noktalı veya çok adaptörlü Çalışanlarda Prometheus çoktan çoğa birleştirme hatalarını önler.

```yaml
groups:
  - name: gpustack-rdma-link-health
    rules:
      - alert: GPUStackWorkerRDMALinkFlapping
        expr: |
          (increase(gpustack:worker_rdma_link_down_total[15m]) >= 2)
            * on (worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)
            group_left(worker_name, netdev)
            gpustack:worker_rdma_port_info
        for: 0m
        labels:
          severity: warning
        annotations:
          summary: "Repeated RDMA link drops on worker {{ $labels.worker_name }} ({{ $labels.adapter }} port {{ $labels.port }})"
          description: >-
            Worker {{ $labels.worker_name }} (worker_id={{ $labels.worker_id }})
            recorded {{ $value }} link-down transitions in the last 15 minutes on
            {{ $labels.link_layer }} adapter {{ $labels.adapter }} port {{ $labels.port }}
            (netdev={{ $labels.netdev }}).

      - alert: GPUStackWorkerRDMAUncorrectableFEC
        expr: |
          (increase(gpustack:worker_rdma_fec_uncorrectable_blocks_total[5m]) > 0)
            * on (worker_id, worker_uuid, owner_principal_id, adapter, port, link_layer)
            group_left(worker_name, netdev)
            gpustack:worker_rdma_port_info
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "Uncorrectable FEC blocks on worker {{ $labels.worker_name }} ({{ $labels.adapter }} port {{ $labels.port }})"
          description: >-
            Worker {{ $labels.worker_name }} (worker_id={{ $labels.worker_id }})
            observed {{ $value }} uncorrectable FEC blocks in the last 5 minutes on
            {{ $labels.link_layer }} adapter {{ $labels.adapter }} port {{ $labels.port }}
            (netdev={{ $labels.netdev }}).
```
