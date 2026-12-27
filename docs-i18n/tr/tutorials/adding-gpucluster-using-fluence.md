---
translation_status: translated
---

# Fluence Kullanarak GPU Kümesi Ekleme { #adding-a-gpu-cluster-using-fluence }

Bir küme oluştururken GPUStack, çalışanları oluşturmak ve GPUStack kümesine eklemek için [Fluence](https://fluence.ai) GPU bulutunu kullanabilir. Çalışanlar, kataloğundaki tekliflerden saatlik olarak kiralanan Fluence GPU VM'leridir.

## Hazırlık { #preparation }

`gpu:read` ve `gpu:write` kapsamlarına sahip bir Fluence API anahtarına ihtiyacınız var. GPUStack bunu `X-API-KEY` başlığında gönderir ve günlüğe kaydetmez.

GPUStack Sunucusunu başlatırken `--server-external-url` parametresini belirtin. Fluence VM'leri kayıt olmak ve tünellerini açık tutmak için sunucuya bu adres üzerinden ulaşır, bu nedenle adresin onlardan erişilebilir olması gerekir. Sunucunuz bir proxy'nin arkasında çalışıyorsa buraya proxy adresini girin.

## Fluence Kümesi Oluşturma { #create-fluence-cluster }

### Bulut Kimlik Bilgisi Oluşturma { #create-cloud-credential }

`Cloud Credentials` sayfasında bir `Fluence` bulut kimlik bilgisi oluşturun. Doldurulması gereken tek alan `API Key` alanıdır.

### Bulut Kimlik Bilgisiyle Küme Oluşturma { #create-cluster-with-cloud-credential }

Küme oluşturma sayfasında `Cloud Provider` olarak `Fluence` seçin, bir ad girin, az önce oluşturduğunuz bulut kimlik bilgisini seçin ve `GPUStack Server URL` değerini yapılandırın. Fluence'ta seçilecek bölge yoktur: konum, çalışan havuzu için seçtiğiniz teklifle birlikte gelir.

### Çalışan Havuzu Oluşturma { #create-worker-pool }

Gerektiği gibi `Name`, `Replicas` ve `Batch Size` alanlarını doldurun.

`Instance Type`, bir Fluence teklif kimliğidir. Teklifler, API anahtarı gerektirmeyen herkese açık katalog uç noktasıyla listelenir:

```bash
curl "https://api.fluence.dev/v3/gpu/offers?workload=vm"
```

Her teklif, GPU modelini ve sayısını, konumu, saatlik fiyatı ve başlatabildiği işletim sistemi imajlarını gösterir. `capabilities.startupScript` değeri `true` olan bir teklif seçin: GPUStack çalışanı başlatmak için başlangıç betiğini kullanır ve bu betiği olmayan bir teklif, hiçbir şey kiralanmadan önce reddedilir.

`OS Image`, teklifin `osImages` değerlerinden biridir. Teklifin varsayılanı için boş bırakın; GPUStack bunun CUDA ve Docker içeren bir Ubuntu imajı olduğunu varsayar.

Çalışan kurulumu `apt` ile yükleme yaptığı için yalnızca Ubuntu ve Debian imajları çalışır; GPUStack, diğer tüm imajları (örneğin AlmaLinux) herhangi bir şey kiralamadan önce reddeder. İmajın hazır getirdikleri, ilk açılışta ne yapılacağını belirler:

| İmaj adında geçen | İlk açılış |
| --- | --- |
| `cuda` | İmajla gelen NVIDIA sürücüsünü kullanır ve Docker'ı NVIDIA çalışma zamanını kullanacak şekilde ayarlar. |
| `cuda` yok (örneğin `debian-12`) | NVIDIA sürücüsünü ve araç takımını yükler, ardından yeniden başlatır; bu da birkaç dakika ekler. |

Her imajda hazır gelen Docker korunur. GPUStack `docker.io` paketini yalnızca Docker yoksa yükler.

Etiketler desteklenir, örnek başına en fazla 16 tane. Birimler henüz desteklenmiyor.

Her şey hazırsa `Save` düğmesine tıklayın.

## Çalışanların Hazırlanmasını Bekleme { #waiting-for-workers-to-be-provisioned }

Kümeyi kaydettikten sonra Fluence çalışanlarının hazırlanma ilerlemesini görmek için `Workers` sayfasına gidin. Süreç birkaç adımdan oluşur:

1. Bir SSH anahtarı oluşturulur. Fluence, açık anahtarı oluşturma isteğinde değer olarak aldığı için sağlayıcıya hiçbir şey kaydedilmez.
2. Örnek oluşturulur. Oluşturma eşzamansızdır: Fluence isteği kabul eder ve örnek `pending` ve `provisioning` durumlarından `running` durumuna geçer.
3. Örneğin başlaması beklenir.
4. Bağlantı ayrıntılarının atanması beklenir.
5. Çalışan `Initialized` durumuna girer ve çalışan kapsayıcısının başlayıp sunucuya bağlanmasını bekler.

Çalışan `Ready` durumuna ulaştığında üzerine model dağıtabilirsiniz.

Başlangıç betiği, çalışanın cloud-config belgesinin kabuk betiğine dönüştürülmüş halidir; çünkü Fluence ilk açılışta düz bir betiği (`#!` ile başlayan) root olarak bir kez çalıştırır. Çıktısı, örnek üzerinde `/var/log/gpustack-bootstrap.log` dosyasına yazılır.

## SSH ile Çalışana Bağlanma { #connecting-to-a-worker-over-ssh }

Örneğe ulaşan `Host`, `Port` ve `Connection Command` değerlerini almak için çalışanın işlemler menüsündeki `View SSH Access` seçeneğini kullanın. Listelenen IP, Fluence'ın örnek için bildirdiği ana bilgisayardır.

Küme varsayılan olarak `tunnel` proxy modunu kullanır; bu nedenle çalışanlar çıkarımı sunucunun WebSocket tüneli üzerinden sunar ve dışarıdan gelen bağlantıları kabul etmeleri gerekmez. Ağınız örneklere doğrudan yönlendirme yapmıyorsa bunu olduğu gibi bırakın.

## Başarısız Bir Çalışanı Yeniden Deneme { #retrying-a-failed-worker }

Fluence, her idempotency anahtarını, örnek başarısız olduktan sonra bile kalıcı olarak o örneğe bağlar. GPUStack bir çalışanın her oluşturma denemesinde yeni bir anahtar gönderir; bu nedenle başarısız bir çalışanı yeniden denemek için onu silin ve havuzun yerine yenisini oluşturmasına izin verin.

Bir oluşturma isteği, bağlantının kopması gibi, Fluence'ın isteği kabul edip etmediğinin belirsiz kaldığı bir şekilde başarısız olursa GPUStack, başka bir şey yapmadan önce örneği idempotency anahtarıyla arar; böylece yeniden deneme ikinci bir örnek kiralamaz. Arama yaklaşık 20 saniye tekrarlanır ve sonuç hiç netleşmezse idempotency anahtarı sunucu günlüğüne yazılır. Bu durumda anahtarla bir örnek mevcut olabilir; bu yüzden çalışanı yeniden oluşturmadan önce Fluence konsolunuzu kontrol edin.

## Fluence Çalışanlarını Güvenle Küçültme { #safely-scale-down-fluence-workers }

Bir Fluence çalışanına artık ihtiyaç kalmadığında örneği sonlandırmak ve faturalandırmayı durdurmak için şu adımları izleyin:

- Çalışan havuzunun çoğaltma sayısını, silmek istediğiniz çalışan sayısına uyacak şekilde ayarlayın. Bu adımda çalışanların otomatik olarak silinmediğini unutmayın.
- Silmeyi planladığınız çalışanlarda model örneği dağıtılmadığından emin olun.
- Çalışanları gerektiği gibi silin. İlgili örnekler de sonlandırılır.

## Sorun Giderme { #troubleshooting }

**Çalışan `Initialized` durumunda kalıyor ve hiç `Ready` olmuyor.** Örnek açıldı ancak çalışan kapsayıcısı başlamadı. SSH ile bağlanın ve şunları kontrol edin:

```bash
sudo tail -n 100 /var/log/gpustack-bootstrap.log
docker ps -a
```

**Çalışan `Ready` durumunda ama GPU bildirmiyor.** Docker, NVIDIA çalışma zamanını kullanmıyor:

```bash
nvidia-smi
which nvidia-ctk
docker info | grep -i runtime
```

**Oluşturma isteği `no_offer_matches` veya `offer_out_of_stock` ile reddediliyor.** Teklif artık mevcut değil. Katalogdan başka bir teklif seçin ve çalışan havuzunun `Instance Type` değerini güncelleyin.
