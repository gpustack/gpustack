---
translation_status: translated
---

# Helm aracılığıyla Yükseltme { #upgrade-via-helm }

Kubernetes tabanlı GPUStack kurulumunu `helm upgrade` ile yükseltebilirsiniz.

Aşağıdaki yükseltme talimatları yalnızca Helm aracılığıyla dağıtılabilen ilk sürüm olan GPUStack v2.2.0 ve sonraki sürümleri için geçerlidir.

!!! note

    Higress ile Kubernetes'te GPUStack'i dağıtmak ve yükseltmek şu anda **deneysel** olarak kabul ediliyor.

!!! warning

    **Önce Yedekleme:** Yükseltme işlemine devam etmeden önce veritabanınızı yedeklemeniz önemle tavsiye edilir.

    Paketlenmiş yerleşik PostgreSQL veritabanını kullanırsanız verileri, `/var/lib/gpustack`'deki sunucu bölmesinin içine monte edilen sunucunun PVC'sinde (`gpustack-data-dir-<release-name>-server-0` olarak adlandırılır, örneğin varsayılan `gpustack-server` sürümü için `gpustack-data-dir-gpustack-server-server-0` olarak adlandırılır) bulunur; gömülü PostgreSQL veri dizini `postgresql/data`'deki bu bağın altında bulunur. Yükseltmeden önce yedekleyin.

    Harici bir veritabanı (`server.externalDatabaseURL`) kullanıyorsanız, bunun yerine veritabanı sağlayıcınızın yedekleme prosedürünü izleyin.

!!! note

    Helm değerlerini ve `GPUSTACK_SYSTEM_SETTINGS_KEY` içeren Secret nesnesini veritabanından ayrı yedekleyin.

    Geçerli sürüm Ayarlar özelliğini destekliyorsa önce mevcut chart sürümü ve değerleriyle `helm upgrade` komutunu [`--set-string server.environmentConfig.GPUSTACK_SYSTEM_SETTINGS_READ_ONLY=true`](../environment-variables.md#authentication-security) seçeneğini ekleyerek çalıştırın. Sürümü yükseltmeden önce tüm sunucu Pod’larının salt okunur modda yeniden başlamasını bekleyin.

    Tüm replikalarda aynı anahtarı ve dağıtım seçeneklerini koruyun. Bir dağıtım seçeneği askıya alınmamış bir ayar grubunu geçersiz kılacaksa yeni replika hazır duruma geçmeden durur. Çakışan seçeneği eski değerine döndürüp yeniden deneyin. Yükseltme boyunca salt okunur modu açık tutun. Tüm sunucuları yükselttikten sonra arayüzü güncelleyin, seçeneği `false` olarak ayarlayın ve sunucu Pod’larının aşamalı olarak yeniden başlatılmasını bekleyin.

    Yalnızca Loki sorgu URL’sini destekleyen bir sürüme dönmeden önce yazmaya izin verilirken geçerli arayüzden sorgu kimlik bilgilerini temizleyin. Ayarlar özelliğini desteklemeyen bir sürüme dönmeden önce gerekli entegrasyonları dağıtım yapılandırmasında geri yükleyin.

## Helm yükseltmelerinde iz depolama { #trace-storage-on-helm-upgrades }

Yerleşik Tempo kullanıyorsanız her sunucu Pod'unda Worker izleri için `30082` numaralı TCP portunu ayırın. Port çakışması sunucunun başlatılmasını engeller. Dahili portu değiştirmek için yükseltmeden önce values dosyasında `server.environmentConfig.GPUSTACK_TRACE_INGEST_PORT` değerini ayarlayın. İzlemeyi devre dışı bırakmak için `tracing.enabled=false` ayarını kullanın.

Yerleşik Tempo ayrı bir iş yükü olarak çalışır. Daha önce Tempo'nun Sunucu Pod'u içinde çalıştığı bir sürümü yükselttiğinizde yeni Tempo iş yükü kendi birimini kullanır. Helm, eski `<data_dir>/tempo` dosyalarını Sunucu veri biriminde bırakır. Geçmiş izleri korumanız gerekiyorsa bu dosyaları ayrıca yedekleyin.

Yeni Tempo Pod'u varsayılan olarak `emptyDir` kullanır ve her Pod değişiminde boş iz depolamasıyla başlar. Sonraki Pod değişimlerinde izleri korumak için yükseltmeden önce `tracing.tempo.existingClaim` değerini mevcut bir PVC'ye ayarlayın. Bkz. [Helm'i Yapılandırma](../user-guide/observability.md#configure-helm).

## Sürümü Yükseltme { #upgrade-the-release }

Yerleşik Tempo için `tracing.tempo.queryTLSSecretName` ayarını kullandıysanız yükseltmeden önce ilgili Secret'ı güncelleyin. `tls.crt` ve `tls.key` alanlarına sırasıyla `client.crt` ve `client.key` ile aynı değerleri verin. Yerleşik Higress, Tempo'ya kimliğini doğrulamak için bu alanları kullanır.

Yükseltmenin bilinen, tekrarlanabilir bir sürüme ulaşması için hedef sürümü her zaman `--version <chart-version>` ile sabitleyin (chart sürümü GPUStack sürümüyle eşleşir, örneğin `2.2.0`) ve başlangıçta kullandığınız aynı `-f values.yaml` (ve/veya `--set`) işaretleriyle yükleme değerlerini yeniden kullanın ya da daha önce uygulanan değerleri korumak için `--reuse-values` kullanın. Sürüm adı, kurulum sırasında izlediğiniz dokümana bağlıdır: eski talimatlarda `gpustack`, güncel olanlarda `gpustack-server` kullanılır. Bu nedenle aşağıdaki komut, adı ad alanındaki StatefulSet'lerin `meta.helm.sh/release-name` ek açıklamalarından otomatik olarak türetir (GPUStack kümeleri aracılığıyla kaydedilen yalnızca çalışan sürümleri StatefulSet'e sahip olmadığından desenle dışlanır) ve yalnızca tam olarak bir eşleşen sürüm bulunduğunda yükseltmeyi çalıştırır:

```bash
RELEASE_NAME=$(kubectl get statefulset -n gpustack-system \
  -o jsonpath='{range .items[*]}{.metadata.annotations.meta\.helm\.sh/release-name}{"\n"}{end}' \
  | grep -E '^gpustack(-server)?$' | sort -u)
[ "$(printf '%s\n' "$RELEASE_NAME" | grep -c .)" -eq 1 ] \
  || { echo "expected one GPUStack server release in gpustack-system, got: '$RELEASE_NAME'" >&2; false; } \
  && helm upgrade "$RELEASE_NAME" oci://registry-1.docker.io/gpustack/gpustack-chart \
    --namespace gpustack-system \
    --version <chart-version> \
    -f values.yaml
```

!!! warning

    `--version`'i atlarsanız Helm, en yeni kararlı chart sürümünü otomatik olarak çözer. Yükseltmeler için bundan kaçının: Hangi sürüme ulaşacağınızı kontrol edemezsiniz. Belirli bir sürümü hedeflemek için her zaman `--version` belirtin.

## Sunucu ve Worker'ları Güncelleme Sırası { #server-and-worker-ordering }

GPUStack sunucusu `StatefulSet` olarak ve chart yönetimli çalışanlar `DaemonSet` olarak dağıtılır, böylece her ikisi de sürüm yükseltmesinin bir parçası olarak yeni imaja aktarılır. Sunucu ve çalışanlar **aynı sürüm**'e ait olduğundan, "önce sunucu, sonra çalışanlar" sırası tek bir `helm upgrade` tarafından uygulanamaz. Ortamınızda katı sıralama önemliyse, çalışan bölmelerinin hareket etmesine izin vermeden önce sunucu bölmesinin hazır olmasını bekleyin:

```bash
kubectl rollout status statefulset/${RELEASE_NAME}-server -n gpustack-system
```

Chart dışında GPUStack kümeleri aracılığıyla kaydedilen çalışanlar (örneğin, kullanıcı arayüzü aracılığıyla eklenen Docker veya Kubernetes kümeleri) bu Helm sürümü tarafından yönetilmez ve [Küme Dağıtımını Yükseltme](cluster.md) adımları izlenerek yükseltilmeleri gerekir.
