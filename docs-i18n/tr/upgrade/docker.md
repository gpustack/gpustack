---
translation_status: translated
---

# Docker aracılığıyla yükseltme { #upgrade-via-docker }

Docker tabanlı GPUStack kurulumunu, daha yeni bir imaj çekip kapları yeniden oluşturarak yükseltebilirsiniz.

Aşağıdaki yükseltme talimatları yalnızca GPUStack v2.0 ve üzeri için geçerlidir.

V0.7'den önceki kurulumlar için lütfen [geçiş kılavuzuna](../migration.md) bakın.

!!! note

    1. Yükseltme yaparken önce GPUStack sunucusunu yükseltin, ardından çalışanları yükseltin.

    2. main(dev) sürümünden veya sürüm adayı (rc) sürümünden kararlı sürüme ya da bu sürümlere **yükseltme yapmayın**; geriye dönük uyumluluğu bozan değişiklikler içerebilirler. main veya rc sürümlerini denemek için temiz bir kurulum kullanın.

!!! warning

    **Önce Yedekleme:** Yükseltme işlemine devam etmeden önce veritabanınızı yedeklemeniz önemle tavsiye edilir.

    Gömülü PostgreSQL veritabanını kullanan varsayılan kurulumlar için, GPUStack sunucusunu durdurun ve kapsayıcının içinde bulunan PostgreSQL veritabanı dizininin bir yedeğini şu adreste oluşturun:

    ```
    /var/lib/gpustack/postgresql/data
    ```

    Harici bir veritabanı kullanıyorsanız, bunun yerine veritabanı sağlayıcınızın yedekleme prosedürünü izleyin.

!!! note "Harici bir Higress yükseltildikten sonra ağ geçidi eklentilerini doğrulama"

    Bu durum, harici bir Higress ağ geçidi eklenti modüllerini GPUStack sunucularından HTTP üzerinden aldığında geçerlidir. Kademeli yükseltme sırasında eski sunucular hâlâ çalışırken bir indirme başarısız olursa, ağ geçidi yeni bir `WasmPlugin` spec güncellemesi gönderilene kadar önceki eklentiyi korur. Yükseltilen sunucular, dağıtım kararlı hâle geldiğinde HTTP uç noktalarını otomatik olarak doğrular ve yönetilen her `WasmPlugin` üzerine `spec.sha256` yazar.

    Ağ geçidi ad alanında indirilemeyen tek bir `WasmPlugin` bile (üçüncü taraf veya özel bir `WasmPlugin` dâhil) Higress'teki tüm eklentilerin güncellemelerini bekletir; bu nedenle ağ geçidi ad alanındaki her `WasmPlugin` indirilebilir olmalıdır.

    Envoy içinde şu anda yüklü olan eklenti özetlerini (`15000/config_dump`, `EcdsConfigDump`) yükseltilen sunucudaki yerleşik özetlerle karşılaştırmak için ilk komutu `python3` kurulu bir ana bilgisayardan çalıştırın (ağ geçidi imajı `python3` içermez ve `127.0.0.1:15000` yalnızca ağ geçidi konteynerine özeldir), ikinci komutu ise yükseltilen sunucu konteyneri üzerinde çalıştırın. Kaynak adları bildirim adlarından farklı olabilir (örneğin `gpustack-llm-ext-auth` ve `gpustack-ext-auth`, `gpustack-model-mapper` ve `gpustack-lb`), bu nedenle SHA-256 özetlerini karşılaştırın:

    ```bash
    docker exec <gateway-container> curl -sS http://127.0.0.1:15000/config_dump | python3 -c '
    import json, os, sys
    doc = json.load(sys.stdin)
    for cfg in doc.get("configs", []):
        if cfg.get("@type", "").endswith("EcdsConfigDump"):
            for item in cfg.get("ecds_filters", []):
                ec = item.get("ecds_filter", {})
                name = ec.get("name", "")
                fn = ec.get("typed_config", {}).get("config", {}).get("vm_config", {}).get("code", {}).get("local", {}).get("filename", "")
                if "gpustack" in name and fn:
                    print(name, os.path.basename(fn).removesuffix(".wasm"))
    '
    ```

    ```bash
    docker exec <gpustack-server-container> python3 -c '
    from gpustack.gateway.plugins import supported_plugins
    for p in supported_plugins:
        print(p.name, p.version, p.get_local_sha256())
    '
    ```

    Tüm eski sunucular durduktan sonra ağ geçidi hâlâ önceki eklentiyi koruyorsa, çalışan eski sunucu kalmadığını ve ağ geçidi ad alanındaki her `WasmPlugin` kaynağının indirilebilir olduğunu doğrulayın, ardından etkilenen `WasmPlugin` kaynağındaki `spec.sha256` alanını sunucunun yerleşik özetiyle güncelleyin (veya ağ geçidi konteynerini yeniden başlatın).

Önce **sunucuyu**, ardından **worker'ları** yükseltin. Sunucuyu yükseltmek için yeni imajı (belirli bir sürüm etiketi veya `latest` etiketi) çekin, eski konteyneri kaldırın ve güncellenmiş imajdan **aynı argümanlar ve birimlerle** yeni bir konteyner başlatın.

!!! note

    Dağıtım ayarlarını ve `GPUSTACK_SYSTEM_SETTINGS_KEY` değerini veritabanından ayrı yedekleyin. Anahtarı Docker oluşturduysa veri birimindeki `<data_dir>/system_settings_key` dosyasını koruyun.

    Aşamalı yükseltme sırasında Ayarlar özelliğini destekleyen tüm sunucularda [`GPUSTACK_SYSTEM_SETTINGS_READ_ONLY=true`](../environment-variables.md#authentication-security) ayarını kullanın. Tüm replikalarda aynı anahtarı ve dağıtım seçeneklerini koruyun. Bir dağıtım seçeneği askıya alınmamış bir ayar grubunu geçersiz kılacaksa yeni replika hazır duruma geçmeden durur. Çakışan seçeneği eski değerine döndürüp yeniden deneyin. Tüm sunucuları yükselttikten sonra arayüzü güncelleyin ve salt okunur modu kaldırın.

    Yalnızca Loki sorgu URL’sini destekleyen bir sürüme dönmeden önce yazmaya izin verilirken geçerli arayüzden sorgu kimlik bilgilerini temizleyin. Ayarlar özelliğini desteklemeyen bir sürüme dönmeden önce gerekli entegrasyonları dağıtım yapılandırmasında geri yükleyin.

## Sunucuyu Yükseltme { #upgrade-the-server }

Yerleşik ağ geçidi ve yerleşik Tempo birlikte kullanıldığında sunucu, Worker izlerini geri döngü adresindeki `30082` numaralı TCP portundan alır. Başka bir işlem bu portu dinliyorsa Worker kimlik bilgilerini korumak için sunucu başlatılmaz. Yükseltmeden önce `GPUSTACK_TRACE_INGEST_PORT` için boş bir port seçin veya GPUStack tarafından yönetilen izlemeyi devre dışı bırakmak için `GPUSTACK_DISABLE_TRACING=true` ayarını kullanın. Alıcı portunu dış erişime açmayın.

```bash
docker pull gpustack/gpustack:latest  # or: docker pull gpustack/gpustack:vx.y.z

docker stop -t 60 gpustack
docker rm gpustack

docker run -d --name gpustack \
  --stop-timeout 60 \
  ... \
  gpustack/gpustack:latest
  ...
```

`--stop-timeout 60` olmadan oluşturulan mevcut konteynerler 60 saniyelik durdurma zaman aşımını otomatik olarak devralmaz; bunları durdururken `docker stop -t 60` kullanın ve konteyneri yeniden oluştururken `--stop-timeout 60` ekleyin.

## İşçileri Yükselt { #upgrade-the-workers }

Sunucu yeni sürümle çalışır hale geldikten sonra her kümedeki işçileri yükseltin. Docker, Kubernetes ve bulut kümesi prosedürleri için [Küme Dağıtımını Yükseltme](cluster.md) konusuna bakın.

DP Attention kullanan SGLang dağıtımlarında önceki bir sürümden kalan eksik port rezervasyonları bulunabilir. Katılan tüm worker'ları yükselttikten sonra dağıtım üzerinde **Restart Model** işlemini kullanın veya modeli yeniden dağıtarak eksiksiz port rezervasyonlarına sahip yeni örnekler oluşturun. Yalnızca motor sürecini veya worker'ı yeniden başlatmak, mevcut örneğin portlarını korur.

Özel `run_command` şablonlarında DP Attention seçeneklerini modelin veya rolün `backend_parameters` alanında belirtin; böylece port planlaması başlatmadan önce gereken aralığı ayırabilir. Worker, şablon parametreleri yerine konmuş komutu denetler ve yayımlanmış portları değiştirmeden yetersiz rezervasyonları bildirir.

## Docker Compose aracılığıyla yükseltme { #upgrade-via-docker-compose }

GPUStack klonlanmış bir depodan Docker Compose ile dağıtıldıysa yeni sürüm etiketine geçin ve konteynerleri güncellenmiş imajla yeniden oluşturun:

```bash
cd gpustack

# Fetch the tags and check out the target stable release
git fetch --tags
git checkout <new-tag>   # e.g. vx.y.z

cd docker-compose

# Pull the new image and recreate the containers
sudo docker compose -f docker-compose.server.yaml pull
sudo docker compose -f docker-compose.server.yaml up -d
```

!!! note

    Birlikte gelen `docker-compose.server.yaml` dosyası, gömülü servislerin düzgün şekilde kapanabilmesi için GPUStack sunucu servisinde `stop_grace_period: 60s` ayarını yapılandırır; özel Docker Compose dosyalarında da `stop_grace_period: 60s` ayarlanmalı ve tek başına `docker run` kurulumlarında `--stop-timeout 60` belirtilmelidir. Konteyner içinde gömülü PostgreSQL servisi `40s` sürelik bir s6 `timeout-kill` sınırı ile kısıtlıdır; dolayısıyla yalnızca `--stop-timeout`, `docker stop -t` veya `stop_grace_period` değerini artırmak bu 40 saniyelik PostgreSQL kapanış sınırını uzatmaz.
