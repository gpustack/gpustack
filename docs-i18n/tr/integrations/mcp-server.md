---
translation_status: translated
---

# MCP Sunucusu { #mcp-server }

GPUStack, Streamable HTTP üzerinden `/mcp` adresinde yerleşik, durumsuz ve **salt okunur** bir [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) sunucusu sunar. Harici yapay zekâ ajanları ve IDE istemcileri, yerleşik [Asistan](../user-guide/assistant.md) bileşeninden bağımsız olarak küme kaynaklarını incelemek, tek başına veya Prefill/Decode (PD) dağıtımlarını planlamak, yapılandırma farklarını önizlemek, günlükleri, metrikleri ve istek izlerini analiz etmek ve GPUStack'in dahili belgelerinde arama yapmak için `/mcp` uç noktasına bağlanabilir.

## Genel Bakış { #overview }

- **Uç Nokta**: `<gpustack-server-url>/mcp`
- **Aktarım**: Streamable HTTP (`stateless=True`, JSON yanıtları)
- **Güvenlik garantisi**: Her MCP aracı `readOnlyHint: true`, `destructiveHint: false` ve `openWorldHint: false` ek açıklamalarına sahiptir. MCP araçları hiçbir zaman kaynak oluşturmaz, değiştirmez, yeniden başlatmaz, ölçeklemez veya silmez. Harici bir ajandan onaylı yazma işlemleri gerçekleştirmek için `/mcp` uç noktasını GPUStack'in REST API'si ve dahili [Ajan Becerileri](agent-skills.md) ile birlikte kullanın.
- **Dinamik izin filtrelemesi**: `tools/list`, yalnızca çağıranın rolü ve etkin kuruluşu için yetkilendirilmiş araçları gösterir.

Kayıtlı MCP sunucuları için GPUStack'ın toplu MCP hub'ı `/mcp-hub` adresinde ayrı bir uç noktadır; bu sayfa `/mcp` adresindeki yerleşik salt okunur sunucuyu belgelemektedir.

## Kimlik Doğrulama ve Kiracı Kapsamı { #authentication-and-tenant-scope }

`/mcp` adresine yapılan her istek, MCP aktarım katmanına girmeden önce kimlik doğrulamadan geçirilir:

- **Desteklenen kimlik bilgileri**:
  - `Authorization: Bearer <api-key>` (önerilir)
  - `X-API-Key: <api-key>`
  - HTTP Basic kimlik doğrulaması veya geçerli bir Web Arayüzü oturum çerezi
- **Gerekli API anahtarı kapsamı**: `management` veya `*`. Yalnızca `inference` kapsamlı anahtarlar reddedilir. Normal worker ve sistem hesapları `/mcp` erişimine sahip değildir. Eski HTTP Basic kimlik doğrulamasında kullanılan platform sunucu belirteci istisnadır. Harici ajanlar için kapsamı sınırlı bir API anahtarı kullanın. Bkz. [API Anahtar Yönetimi](../user-guide/api-key-management.md).
- **Kuruluş seçimi**:
  - Kuruluş kapsamlı API anahtarları otomatik olarak bağlı oldukları kuruluş içinde çalışır.
  - Sabit bir kuruluş olmadan oluşturulan Platform Yöneticisi anahtarları, `X-Organization-Id: <org-id>` istek başlığını göndererek belirli bir kuruluşu hedefleyebilir.

## Aktarım Güvenliği (Host ve Origin) { #transport-security-host-and-origin }

GPUStack, DNS yeniden bağlama ve çapraz kökenli kötüye kullanıma karşı koruma sağlamak için `/mcp` isteklerindeki `Host` ve `Origin` başlıklarını doğrular:

- **Host doğrulaması**: `--trusted-hosts` ayarlanmadığında (varsayılan `*`), yerel MCP istemcileri herhangi bir ana makine adını kullanarak bağlanabilir. `--trusted-hosts` (veya `--server-external-url`) yapılandırıldığında, isteğin `Host` başlığı yapılandırılan güvenilir ana makinelerden biriyle eşleşmelidir.
- **Tarayıcı `Origin` doğrulaması**: Tarayıcı dışı yerel istemciler `Origin` başlığı göndermez ve doğrudan çalışır. Tarayıcı tabanlı MCP istemcileri ise aşağıdakilerden biriyle eşleşmesi gereken bir `Origin` başlığı gönderir:
  - `--trusted-hosts` ayarından türetilen ana makineler (HTTP veya HTTPS)
  - `--trusted-hosts` değeri `*` olduğunda geri döngü HTTP kökenleri (`http://localhost`, `http://127.0.0.1`, `http://[::1]`, herhangi bir bağlantı noktası)
  - `--server-external-url` kökeni
  - `--enable-cors` etkin olduğunda `--allow-origins` içindeki joker olmayan girdiler

Bu bayraklarla ilgili ayrıntılar için [CLI Referansı: Başlat](../cli-reference/start.md#server-options) sayfasına bakın.

## İstemci Yapılandırması { #client-configuration }

`https://gpustack.example.com` adresini GPUStack sunucu URL'nizle ve `gpustack_...` değerini bir `management` (veya `*`) API anahtarıyla değiştirin.

### Claude Code { #claude-code }

Claude Code CLI kullanarak GPUStack'i bir Streamable HTTP MCP sunucusu olarak kaydedin:

```bash
claude mcp add --transport http gpustack https://gpustack.example.com/mcp \
  --header "Authorization: Bearer gpustack_your_management_api_key"
```

Sabit bir kuruluşu olmayan bir Platform Yöneticisi anahtarı kullanıyorsanız ve oturumu belirli bir kuruluşa kapsamlandırmak istiyorsanız `--header "X-Organization-Id: <org-id>"` seçeneğini ekleyin.

### Codex { #codex }

Codex CLI kullanarak GPUStack'i bir Streamable HTTP MCP sunucusu olarak kaydedin (API anahtarınızı tutan ortam değişkeninin **adını** belirtin):

```bash
export GPUSTACK_API_KEY="gpustack_your_management_api_key"
codex mcp add gpustack \
  --url https://gpustack.example.com/mcp \
  --bearer-token-env-var GPUSTACK_API_KEY
```

Alternatif olarak sunucuyu doğrudan `~/.codex/config.toml` (veya proje içindeki `.codex/config.toml`) dosyasına ekleyin:

```toml
[mcp_servers.gpustack]
url = "https://gpustack.example.com/mcp"
bearer_token_env_var = "GPUSTACK_API_KEY"
```

Sabit bir kuruluşu olmayan bir Platform Yöneticisi anahtarını belirli bir kuruluşa kapsamlandırmak için `[mcp_servers.gpustack]` altına `http_headers = { "X-Organization-Id" = "<org-id>" }` ekleyin.

### Antigravity { #antigravity }

GPUStack'i `~/.gemini/config/mcp_config.json` (veya çalışma alanı için `.agents/mcp_config.json` dosyasına ya da arayüzde **MCP Servers** > **Manage MCP Servers** > **View raw config** / CLI'da `/mcp` üzerinden ham yapılandırmaya) ekleyin:

```json
{
  "mcpServers": {
    "gpustack": {
      "serverUrl": "https://gpustack.example.com/mcp",
      "headers": {
        "Authorization": "Bearer gpustack_your_management_api_key"
      }
    }
  }
}
```

Sabit bir kuruluşu olmayan bir Platform Yöneticisi anahtarı kullanıyorsanız ve oturumu belirli bir kuruluşa kapsamlandırmak istiyorsanız `headers` içine `"X-Organization-Id": "<org-id>"` ekleyin.

### Genel Streamable HTTP MCP İstemcileri (Cursor, VS Code vb.) { #generic-streamable-http-mcp-clients-cursor-vs-code-etc }

```json
{
  "mcpServers": {
    "gpustack": {
      "type": "http",
      "url": "https://gpustack.example.com/mcp",
      "headers": {
        "Authorization": "Bearer gpustack_your_management_api_key"
      }
    }
  }
}
```

### `curl` ile Bağlantıyı Doğrulama { #verify-connectivity-with-curl }

Streamable HTTP üzerinden kimlik doğrulamayı doğrudan test edebilir ve yetkili araçları listeleyebilirsiniz:

```bash
curl -sS https://gpustack.example.com/mcp \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

## Kullanılabilir Araçlar { #available-tools }

`/mcp`, GPUStack'in asistan araç setinden alınan **30** salt okunur araç sunar. Yalnızca Web Arayüzüne özgü etkileşimli araçlar (`ask_user_questions`, `propose_deployment`, `propose_benchmark` ve `enable_capabilities`) `/mcp` kapsamı dışındadır.

### Belgeler ve Yapılandırma { #documentation-and-configuration }

| Araç | Gerekli Rol | Açıklama |
| --- | --- | --- |
| `search_docs` | Kimliği doğrulanmış herhangi bir kullanıcı | GPUStack'in dahili çevrimdışı belgelerinde (`/help/`) arama yapar. |
| `read_doc` | Kimliği doğrulanmış herhangi bir kullanıcı | Konuma veya `/help/` URL'sine göre çevrimdışı belgelerden bir bölüm okur (çağrı başına en fazla 6.144 bayt). |
| `lookup_runtime_config` | Kimliği doğrulanmış herhangi bir kullanıcı | Kurulu paketten statik çalışma zamanı yapılandırma alanlarını, ortam değişkenlerini ve CLI bayrak tanımlarını sorgular (gizli varsayılanları maskeler; canlı sunucu gizli bilgilerini açığa çıkarmaz). |
| `get_deployment_guide` | Kimliği doğrulanmış herhangi bir kullanıcı | Konuya göre yerleşik bir dağıtım kılavuzu okur (`standard_deploy`, `pd_disaggregation`, `compatibility_rules`, `backend_parameters`). |

### Küme, Kaynak ve Katalog Keşfi { #cluster-resource-and-catalog-discovery }

| Araç | Gerekli Rol | Açıklama |
| --- | --- | --- |
| `get_resources` | Kimliği doğrulanmış herhangi bir kullanıcı | Görünür kümeleri, worker'ları ve GPU'ları bellek ve tahsis ayrıntılarıyla birlikte listeler. |
| `inspect_cluster_context` | Kimliği doğrulanmış herhangi bir kullanıcı | Dağıtılabilir kümeleri, GPU'ları, arka uç sürümlerini ve isteğe bağlı model veya PD bağlamını tek bir çağrıda birleştirir. Üyeler katalogda arama yapabilir ve görünür bir küme belirtebilir. Sonuçlarda dağıtılabilir kümeler ve model dosyaları yer almaz. Görünür kaynaklar için `get_resources` kullanın. |
| `get_deployments` | Kuruluş Sahibi / Platform Yöneticisi | Dağıtılmış modelleri ve örnek durumlarını okur. |
| `get_model_config` | Kuruluş Sahibi / Platform Yöneticisi | Bir model dağıtımının düzenlenebilir yapılandırmasını okur. |
| `search_catalog` | Kimliği doğrulanmış herhangi bir kullanıcı | Model adı, görev/yetenek anahtar kelimesi veya kategoriye göre Model Kataloğunda arama yapar ya da göz atar. |
| `get_catalog_specs` | Kimliği doğrulanmış herhangi bir kullanıcı | Kimliğe göre bir Model Kataloğu kaydının dağıtılabilir teknik özelliklerini okur. |
| `get_inference_backends` | Kimliği doğrulanmış herhangi bir kullanıcı | Kullanılabilir çıkarım arka uçlarını ve sürümlerini listeler. |
| `resolve_pd_modes` | Kimliği doğrulanmış herhangi bir kullanıcı | Bir küme ve arka uç için desteklenen Prefill/Decode ayrıştırma modlarını ve yönlendiricileri çözümler. |
| `get_cluster_topology` | Kimliği doğrulanmış herhangi bir kullanıcı | Etkin küme topoloji katmanlarını ve toplama etki alanlarını okur. |
| `get_cache_services` | Kuruluş Sahibi / Platform Yöneticisi | Paylaşılan KV önbellek hizmetlerini listeler. |
| `get_model_files` | Kuruluş Sahibi / Platform Yöneticisi | Önbelleğe alınmış model dosyalarını ve konumlarını listeler. |

### Dağıtım, Değişiklik ve Performans Ölçümü Planlama { #deployment-change-and-benchmark-planning }

Tüm planlama araçları `/mcp` üzerinden durumsuz salt okunur modda çalışır: yazma işlemi yürütmeden yerleşimi değerlendirir, farkları hesaplar ve parametreleri doğrular.

| Araç | Gerekli Rol | Açıklama |
| --- | --- | --- |
| `plan_deployment` | Kuruluş Sahibi / Platform Yöneticisi | Tek başına veya PD dağıtımı planlayıp değerlendirir; aday teknik özellikleri ve statik yerleşim önizlemelerini döndürür. |
| `evaluate_deployment` | Kuruluş Sahibi / Platform Yöneticisi | Hedef bir kümede bir dağıtım teknik özelliği için statik uyumluluk ve kaynak değerlendirmesi çalıştırır. |
| `propose_model_change` | Kuruluş Sahibi / Platform Yöneticisi | Değişikliği uygulamadan, parametre farkları ve yerleşim önizlemeleriyle bir model güncellemesi (`config`), ölçekleme (`replicas`), yeniden başlatma, silme veya revizyon geri alma (`revision`) işlemini önizler. |
| `get_benchmarks` | Kuruluş Sahibi / Platform Yöneticisi | Performans ölçümlerini listeler, bir çalıştırmayı inceler veya bir çalıştırmayı taban çizgisiyle karşılaştırır. |
| `plan_benchmark` | Kuruluş Sahibi / Platform Yöneticisi | Hazır bir LLM için performans ölçümü planını doğrular veya iş yükü parametreleri belirtilmediğinde tercih soruları döndürür. |

### Tanılama, Metrikler ve İstek İzleme { #diagnostics-metrics-and-request-tracing }

| Araç | Gerekli Rol | Açıklama |
| --- | --- | --- |
| `inspect_model_diagnostics` | Kuruluş Sahibi / Platform Yöneticisi | Model durumunu, örnek özetlerini, yerleşimi, sınırlı günlükleri, tespit edilen hata desenlerini ve kullanılabilir metrikleri birleştirir. |
| `inspect_model_instance` | Kuruluş Sahibi / Platform Yöneticisi | Tek bir model örneğini, yerleşimini, üst modelini ve son günlüklerini inceler. |
| `get_model_instance_logs` | Kuruluş Sahibi / Platform Yöneticisi | İsteğe bağlı olarak anahtar kelimeye veya yeniden başlatma denemesine göre filtrelenmiş sınırlı bir model örneği günlük kesiti okur. |
| `get_resource_metrics` | Kimliği doğrulanmış herhangi bir kullanıcı | Bir worker veya GPU cihazı için geçmiş donanım metriklerini özetler. |
| `get_model_metrics` | Kuruluş Sahibi / Platform Yöneticisi | Bir model için geçmiş çıkarım çalışma zamanı metriklerini (TTFT, TPOT, gecikme yüzdelikleri, kuyruk derinliği, KV önbelleği, kesintiler, önek önbelleği) özetler. |
| `lookup_request_traces` | Kuruluş Sahibi / Platform Yöneticisi | Tam istek kimliği, zaman aralığı (varsayılan `24h`), giriş örneği `instance_id`, `http_status` veya `min_duration_ms` ile en fazla 10 platform isteği örneği bulur. Nihai sonuç için ayrıntılara bakın. |
| `inspect_request_trace` | Kuruluş Sahibi / Platform Yöneticisi | Ağ geçidi, proxy, PD yönlendirici, kuyruk, prefill ve decode gecikmesini ayrıştırmak için `trace_id`, `request_id` veya Request Tracing URL'si ile tek bir istek izini inceler. |

Örnek günlüklerini okuyan üç araçta da `log_round` için `auto` (varsayılan), `current` veya `previous` kullanılabilir.

### Platform Yönetimi { #platform-administration }

| Araç | Gerekli Rol | Açıklama |
| --- | --- | --- |
| `inspect_system_health` | Platform Yöneticisi | Kontrol düzlemi sağlığını inceler: veritabanı yoklama gecikmesi, Event Bus kuyruk doygunluğu, sağlıksız worker'lar ve model örnekleri ile günlük/izleme yetenekleri. |
| `query_system_logs` | Platform Yöneticisi | `GPUSTACK_LOG_QUERY_URL` yapılandırıldığında aktarılan platform günlüklerini (`gpustack.server`, `gpustack.worker`, `higress`, `gpustack.engine`) yapılandırılmış filtrelerle sorgular. Bkz. [Gözlemlenebilirlik](../user-guide/observability.md#system-health-and-exported-log-queries). |
| `inspect_gpustack_source` | Platform Yöneticisi | Geri izlemeleri yerelleştirmek için konum, hata metni veya anahtar kelimeye göre izin listesindeki GPUStack paket kaynak kodundan sınırlı parçacıkları inceler. Rastgele ana makine dosyalarına erişime izin verilmez. |

## İlgili Belgeler { #related-documentation }

- [Ajan Becerileri bağlantı istemini](agent-skills.md#one-prompt-bootstrap) kullanarak `/llms.txt` üzerinden `/mcp` uç noktasını bulun ve dahili beceriyi okuyun veya kurun.
- [Asistan](../user-guide/assistant.md) — Etkileşimli onay kartlarıyla yerleşik Web Arayüzü Asistanını kullanın.
- [Gözlemlenebilirlik](../user-guide/observability.md) — Tanılama araçlarını desteklemek için Prometheus, Tempo ve Loki (`GPUSTACK_LOG_QUERY_URL`) yapılandırın.
