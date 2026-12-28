---
translation_status: translated
---

# API Referansı { #api-reference }

GPUStack yerleşik bir Swagger kullanıcı arayüzü sağlar. API'leri görüntülemek ve bunlarla etkileşimde bulunmak için tarayıcınızda `<gpustack-server-url>/docs` seçeneğine giderek buna erişebilirsiniz.

![Swagger kullanıcı arayüzü](assets/swagger-ui.png)

## Dağıtım arka uçları { #deployment-backends }

**API istemcileri için geriye dönük uyumluluğu bozan değişiklik.** `POST /v2/models` isteğinde `backend` alanını açıkça belirtin. Örneğin `"backend": "vLLM"` kullanabilirsiniz. Alan eksikse, `null` ise, boşsa veya yalnızca boşluk karakterleri içeriyorsa sunucu HTTP 422 döndürür. Model değerlendirmesi ve katalog önerileri için arka uç hâlâ isteğe bağlıdır.

Mevcut arka ucu korumak için `PUT /v2/models/{id}` isteğinde `backend` alanını göndermeyin. Yapılandırılmış bir arka ucu `null`, boş dize veya yalnızca boşluk karakterleriyle temizlemeye çalışırsanız sunucu HTTP 400 döndürür.

Mevcut dağıtımlarda ve eski YAML dosyalarının içe aktarımında arka uç eksikse, `null` ise veya boş dizeyse GGUF dosyaları için `Custom`, diğerleri için `vLLM` kullanılır. Dışa aktarılan dosya kullanılan arka ucu içerir.

Elle seçilen GPU havuzu için kayıtlı `gpu_selector.gpus_per_replica` değeri motorun paralellik ayarlarıyla çelişiyorsa yeniden hesaplanması için değeri temizleyin veya açıkça belirtin. Örneğin dört GPU seçtiyseniz ve yalnızca `--tensor-parallel-size=2` ayarladıysanız değeri `2` olarak belirtin.
