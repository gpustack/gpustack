---
translation_status: translated
---

# Karşılaştırma { #benchmarking }

GPUStack, çalışan model örnekleri üzerinde benchmark çalıştırabilir. Benchmark'lar çalışanlar tarafından özel bir konteyner imajında yürütülür; sonuçlar ve günlükler çalışanda saklanır.

## Önkoşullar { #prerequisites }

- Bir model örneği çalışıyor ve sağlıklı durumda.

### Rota benchmark'ı için ağ geçidi adresi { #route-benchmark-gateway-address }

Rota benchmark'ları, çalışanın erişebildiği Higress temel URL'sini (`/v1` olmadan) aşağıdaki sırayla belirler:

1. Benchmark'ı yürüten çalışanın ait olduğu kümenin `server_url` değeri.
2. Sunucunun `server_external_url` değeri.
3. Sunucunun `trusted_hosts` yapılandırmasında açıkça izin verilen oluşturma isteğinin origin adresi.

İstek origin adresine geri dönüldüğünde joker karakterler kabul edilmez. Yalnızca ana makine adı standart HTTP/HTTPS portlarına izin verir; özel portları `gateway.example:8443` gibi açıkça belirtin. URL bir yol öneki içeriyorsa öndeki proxy, isteği Higress'e iletmeden önce bu öneki kaldırmalıdır.

Hedef, benchmark oluşturulurken sabitlenir. Değiştirilen URL'yi kullanmak için benchmark'ı yeniden oluşturun. İlerleme bildirimi çalışanın yönetim adresini kullanmaya devam eder.

## Karşılaştırma Oluştur { #create-benchmark }

1. `Benchmarks` sayfasına gidin.
2. `Add Benchmark`'a tıklayın.
3. Bir örnek seçin ve yapılandırmaları doldurun.
4. `Save` düğmesine tıklayın.

### ShareGPT İş Yükü Uzunlukları { #sharegpt-workload-lengths }

Yerleşik ShareGPT veri kümesinde giriş token uzunluğu için isteğe bağlı alt sınır, üst sınır veya ikisini birden belirleyebilirsiniz. GPUStack, tokenleştiricinin saydığı token sayısı bu sınırlara uyan ilk tur istemlerini tutar. Çıkış token uzunluğu isteğe bağlıdır: ayarlanırsa seçilen her istem için aynı üst sınır istenir; ayarlanmazsa her istemin veri kümesindeki referans yanıt uzunluğu kullanılır. Aralığa uyan istem yoksa çalışma benchmark istekleri gönderilmeden başarısız olur.

## Karşılaştırma Sonuçlarını Görüntüle { #view-benchmark-results }

1. `Benchmarks` sayfasına gidin.
2. Görüntülemek istediğiniz kriteri bulun.
3. Sonuçları ve yapılandırma anlık görüntüsünü görüntülemek için kıyaslama adına tıklayın.

**PD karşılaştırması sırasında `/v1/chat/completions/render` isteğine HTTP 403 yanıtı verilmesi**

Asıl `/v1/chat/completions` isteğinin sonucunu ayrıca kontrol edin. `vllm-nixl` modunda `cache_aware` ilkesi kullanıldığında vLLM Router 0.1.17, yönlendirme kararı için hem Prefill hem de Decode motorundan istemi işlemesini isteyebilir. Motor bu adımı reddetse bile sohbet isteği başarılı olabilir. vLLM 0.33.0 sürümünde motorun başlatma günlüğündeki `Scale-out endpoints are disabled` iletisi, ilgili uç noktaların devre dışı olduğunu doğrular. Diğer 403 yanıtlarının farklı nedenleri olabilir.

Router üzerinde etkin olan ilkeyi ve motor günlüklerini kontrol edin. Router'ın Prometheus bağlantı noktasında `vllm_router_kv_routing_inputs_total{transport="pd_decode",result="preparation_rejected"}` sayacının artması, Decode tarafında bir hazırlık isteğinin reddedildiğini gösterir. Bu sayaç HTTP durum kodunu veya başarısız sohbet isteklerinin sayısını göstermez.

## Kaydedilen izleme verileri { #saved-monitoring }

GPUStack, yeni kıyaslamaların izleme verilerini sunucu veritabanına kaydeder. Varsayılan olarak gömülü PostgreSQL kullanılır. `--database-url` ile başka bir veritabanı yapılandırılabilir. Dağıtım kaynakları kaldırıldıktan sonra da **Stages and Monitoring** görünümünde kıyaslamanın tamamına ve ölçüm aşamalarına ait mevcut grafikler açılabilir. Kaynak metrikleri eksikse arşiv kısmi olabilir. Arşivlenmiş donanım ayrıntılarını görüntüleme yetkisi olan kullanıcılar, kayıt durumunun yanında sıkıştırılmış boyutu görebilir. Kıyaslama sonuçları arşivden bağımsız olarak görüntülenebilir.

Rota üzerinden çalışan bir kıyaslama oluşturulduğunda, seçilen dağıtımın çalışan replikaları kaydedilir. GPUStack, kaydedilen bir replikanın yeniden başlatıldığını, kaynaklarının yeniden tahsis edildiğini veya kaldırıldığını algılarsa kıyaslamanın canlı izleme verileri kullanılamaz. Arşiv, değişiklikten önceki uygun gözlemleri saklar ve kapsamı kısmi olarak işaretler.

Arşivler sıkıştırılır. Çalıştırma başına boyut sınırı hem sıkıştırılmış hem sıkıştırılmamış verilere uygulanır ve varsayılan olarak 256 MiB'dir. Yaklaşık altı dakika süren iki kıyaslamayla yapılan kapasite ölçümünde sıkıştırılmış veri, standart bir dağıtım için yaklaşık 177 KiB ve bir PD dağıtımı için 528 KiB olmuştur. Daha büyük çalıştırmalar daha büyük arşivler oluşturabilir. Veritabanı kapasitesini ve yedekleri planlarken arşivleri de hesaba katın.

Platform yöneticileri **Benchmarks** sayfasındaki **Archive Storage** bölümünde genel boyut sınırı belirleyebilir. Varsayılan kota sınırsızdır (`0`). Sonlu bir kota, tüm kuruluşların sıkıştırılmış arşiv baytlarını birlikte sayar. Bir kuruluş kullanılabilir alanı tüketirse arşiv alanını artıracak kayıtlar tüm kuruluşlar için durur. Son başarılı kayıtlar erişilebilir kalır.

Her kayıt, sıkıştırılmış arşivi tek bir veritabanı deyimiyle yazar. MySQL uyumlu bir veritabanı için geçerli `max_allowed_packet` değerini kontrol edin. `--benchmark-archive-max-run-bytes` değerini paket sınırının altında tutarak SQL kodlaması ve üst veriler için pay bırakın. [MySQL paket sınırları](https://dev.mysql.com/doc/refman/8.0/en/packet-too-large.html) · [OceanBase paket sınırları](https://en.oceanbase.com/docs/common-oceanbase-database-10000000003681766)

Tamamlanan bir arşiv, önceki onarım denemesinin bitiminden en az bir arşiv yazma aralığı (varsayılan olarak 60 saniye) sonra tekrar onarılabilir.

## Karşılaştırma yapılandırmasını yeniden kullanma { #reuse-a-benchmark-configuration }

`POST /v2/benchmarks/export-config` uç noktasına en fazla 20 karşılaştırma kimliği içeren bir JSON dizisi (örneğin `[12, 13]`) gönderin. Yanıt, yapılandırmaların JSON dizisidir. `source` alanında önceki hedef adları bilgi amaçlı yer alır. Dışa aktarma sırasında hassas anahtarlar filtrelenir ve URL'lerdeki kimlik bilgileri maskelenir. Dosyayı paylaşmadan veya çalıştırmadan önce `env` alanını inceleyin ve gerekli kimlik bilgilerini hedef sunucuda yeniden girin.

Her yapılandırmaya benzersiz bir `name` verin ve hedef kümenin kimliğini kullanarak `{"model_name": "new-model", "cluster_id": 3}` gibi bir `target` ekleyin. Model adı yerine yerel `model_id` kullanabilir, belirli bir `model_instance_name` seçebilir veya yönlendirme modunda `route_name` ekleyebilirsiniz. `POST /v2/benchmarks/import-config` uç noktasına tek bir yapılandırma veya en fazla 20 yapılandırma içeren bir dizi gönderin. GPUStack tüm yapılandırmaları doğruladıktan sonra çalıştırmaları oluşturur. Sentetik veri kümelerinde sabit tohum korunur ve `dataset_seed_random` değeri `true` olduğunda yeni bir tohum üretilir.

## Karşılaştırma Sonuçlarını Dışa Aktarma { #export-benchmark-results }

1. `Benchmarks` sayfasına gidin.
2. Dışa aktarmak istediğiniz kriteri bulun.
3. Dışa aktarmak için bir veya daha fazla kıyaslama çalıştırması seçin.
4. Sonuçları indirmek için `Export` düğmesine tıklayın.

## Karşılaştırmayı Düzenle { #edit-benchmark }

1. `Benchmarks` sayfasına gidin.
2. Düzenlemek istediğiniz kriteri bulun.
3. `Operations` sütunundaki `Edit` düğmesine tıklayın.
4. Adı ve açıklamayı gerektiği gibi değiştirin.
5. `Save` düğmesine tıklayın.

## Karşılaştırmayı Sil { #delete-benchmark }

1. `Benchmarks` sayfasına gidin.
2. Silmek istediğiniz kriteri bulun.
3. `Operations` sütunundaki `Delete` düğmesine tıklayın.
4. Silme işlemini onaylayın.

## Özel CA'lı HTTPS Sunucusunda Karşılaştırmalar { #benchmarks-on-an-https-server-with-a-private-ca }

İlerleme bildirimi ve rota çıkarımı çalışanın TLS politikasını izler. Çalışanda `GPUSTACK_INSECURE_TLS` veya `insecure_tls` yapılandırma seçeneği (`--insecure-tls`) etkin olmadıkça sertifika doğrulaması açıktır. Benchmark için ayrı bir TLS ayarı yoktur.

Girişlerden biri HTTPS kullanıyor ve doğrulama etkinse çalışan, güvendiği CA paketini dosya içeriği olarak benchmark konteynerine aktarır. Buna çalışana içe aktarılan özel CA'lar da dahildir (bkz. [Ek Güvenilir CA'lar](../installation/installation.md#additional-trusted-cas)). İlerleme istemcisi `--progress-ca-cert` kullanır; HTTPS çıkarımı, arka uç doğrulaması açıkken aktarılan paketi `SSL_CERT_FILE` üzerinden kullanır. Yönetim adresinin HTTP olması, HTTPS ağ geçidi için CA aktarılmasını engellemez.

Çalışan doğrulamayı açıkça atlıyorsa benchmark her iki kanalda da doğrulamayı atlar ve CA paketi aktarmaz. Doğrulama gerektiren HTTPS çıkarımı için paket okunamıyorsa benchmark farklı bir güven deposu kullanmak yerine başlatılmayı reddeder. Yalnızca ilerleme bildirimi için en iyi çaba yaklaşımı sürer: bildirim hataları günlüğe yazılır, ancak benchmark ölçümleri atılmaz.
