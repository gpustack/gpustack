---
translation_status: translated
---

# MCP Sunucusu Yönetimi { #mcp-server-management }

GPUStack, harici MCP (Model Context Protocol) sunucularını kaydedebilir ve ağ geçidi üzerinden erişime açabilir. Her sunucu sabit bir yol, GPUStack API anahtarı kimlik doğrulaması ve platform tarafından yönetilen yukarı akış kimlik bilgileri alır; böylece istemcilerin yukarı akış adresine veya sırrına ihtiyacı kalmaz.

## MCP Sunucusu Oluşturma { #create-an-mcp-server }

1. `Models` - `MCP Servers` sayfasına gidin.
2. `Add MCP Server` seçeneğine tıklayın.
3. `Name` ve `Slug` alanlarını doldurun. Slug, `/mcp/default/` altındaki herkese açık URL segmenti haline gelir ve oluşturulduktan sonra değiştirilemez.
4. Yukarı akış `Endpoint` adresini girin (yalnızca `http` veya `https`). `Transport` Streamable HTTP'tir; v1'in desteklediği tek aktarımdır ve HTTP+SSE sunucusu kaydedilemez.
5. Yukarı akış MCP yolu herkese açık yoldan farklı olduğunda isteğe bağlı `Upstream Path` ayarlayın.
6. İsteğe bağlı olarak `Upstream Authentication` yapılandırın (bearer, basic veya özel başlıklar). Ağ geçidi bu kimlik bilgilerini her isteğe ekler.
7. Kaydetmeden önce uç noktada `initialize` ve `tools/list` çalıştırmak için `Test Connection` seçeneğine tıklayın.
8. `Save` seçeneğine tıklayın.

Ağ geçidi kaynakları yazıldığında sunucunun durumu `Ready` olur. Ayrıntı sayfası, sunucunun kayıtlı araç kataloğunu gösterir. Yukarı akıştan `tools/list` alıp katalogla birleştirmek için `Sync` seçeneğine tıklayın: yeni araçlar etkin olarak eklenir, şeması değişen araçların anlık görüntüsü güncellenir ve yukarı akışın artık sunmadığı bir araç silinmek yerine devre dışı olarak işaretlenir.

## Yol { #path }

Her sunucuya `/mcp/{owner_name}/{slug}` yolundan erişilir. v1'de sahip her zaman varsayılan kuruluştur, dolayısıyla yol `/mcp/default/{slug}` olur. Slug, `^[a-z][a-z0-9-]{0,62}$` deseniyle doğrulanır ve kuruluş içinde benzersiz olmalıdır. Yolu değiştirmek için sunucuyu silip yeniden oluşturun.

## Erişim Kontrolü { #access-control }

Erişim politikaları model rotalarını izler:

| Politika | Davranış |
| --- | --- |
| `Authenticated` | Kimliği doğrulanmış herhangi bir GPUStack kullanıcısı sunucuyu çağırabilir. Varsayılan kuruluş için varsayılan budur. |
| `Allowed Principals` | Yalnızca sunucuda yetki verilmiş kullanıcılar, gruplar veya kuruluşlar çağırabilir. |
| `Public` | Ağ geçidine erişebilen herkes kimlik doğrulaması olmadan sunucuyu çağırabilir. Arayüz, seçmeden önce onay ister. |

Yönetim (oluşturma, düzenleme, silme, erişim kontrolü) kuruluş OWNER rolü veya platform yöneticisi olmayı gerektirir. Kuruluş üyeleri sunucuları görüntüleyebilir, araçlara göz atabilir ve istemci yapılandırmasını kopyalayabilir.

## Üye Görünümü { #member-view }

Kuruluş üyeleri, çağırabilecekleri sunucuları listeleyen kullanıcıya yönelik bir `MCP Servers` sayfasına sahiptir: erişim politikası `Authenticated` veya `Public` olan etkin her sunucu ile kullanıcıya, gruplarından birine veya kuruluşuna verilen `Allowed Principals` sunucuları. Devre dışı bırakılmış sunucular ve izin verilmemiş sunucular görünmez.

Yönetim (oluşturma, düzenleme, silme, erişim kontrolü) `Gateway` altındaki `MCP Servers` bölümünde kalır ve kuruluş OWNER rolü veya platform yöneticisi olmayı gerektirir.

## Yerleşik Yardımcı { #built-in-helper }

GPUStack, salt okunur asistanını yerleşik bir MCP sunucusu olarak sunar: `GPUStack Helper` (slug `gpustack-helper`). Kaydettiğiniz sunucuların yanında listelenir; `/mcp/default/gpustack-helper` yolundan ve `/mcp-hub` üzerinden `gpustack-helper___{tool}` biçiminde erişilebilir. Sağlayıcı kurallarına uyar, iki farkla:

- Araçları platform tarafından araç kataloğuna yazılır ve düzenlenemez. Katalog, bu GPUStack yapısında gelen araçları listeler: belge ve küme inceleme araçları kimliği doğrulanmış her kullanıcıya, dağıtım araçları kuruluş OWNER rolüne, sistem araçları platform yöneticilerine açıktır.
- Yetkilendirme devredilmiştir (delegated). Ağ geçidi yardımcı için yukarı akış kimlik bilgisi eklemez ve sizinkini de kaldırmaz: her istek çağıranın kendi API anahtarı veya oturumuyla asistana ulaşır ve asistan bunu `/mcp` uç noktasında yaptığıyla tamamen aynı şekilde yetkilendirir. Hub, yardımcının araçlarını aynı kurala göre listeler; dolayısıyla çağıran yalnızca rolünün kullanabildiği araçları görür.

`/mcp` gibi yardımcı da `management` kapsamına sahip bir API anahtarı gerektirir; yalnızca `mcp` kapsamına sahip bir anahtara hub'da yardımcının araçları gösterilmez.

## İstemci Yapılandırması { #client-configuration }

Ayrıntı sayfası, Claude, Codex ve Cursor için yapıştırmaya hazır yapılandırma sağlar. Her varyant bir yer tutucu API anahtarı kullanır; onu kendi GPUStack API anahtarınızla değiştirin. Yukarı akış kimlik bilgisi hiçbir zaman dahil edilmez, çünkü onu ağ geçidi ekler.

Her varyant Streamable HTTP'tir; bu, v1'in desteklediği tek aktarımdır.

## Güvenlik Notları { #security-notes }

- Yukarı akış kimlik bilgileri her API yanıtında maskelenir. Güncelleme sırasında maskelenmiş bir değer (`********`) "saklananı koru" anlamına gelir.
- Yerleşik yardımcının eklenecek bir yukarı akış kimlik bilgisi yoktur: ağ geçidi çağıranın kendi kimlik bilgisini olduğu gibi iletir ve asistan çağrıyı yetkilendirir; bu nedenle anahtarınızla yapılan bir çağrı yalnızca sizin izinlerinizle çalışır, daha fazlasıyla değil.
- Araç keşfi ağ geçidinden değil, kontrol düzleminden çalışır. Hedefe sunucudan erişilebilir olmalıdır.
- Araç keşfi loopback, link-local ve bulut metaverisi aralıklarını (her sağlayıcının link-local olmayan metaveri adresleri dahil), belirtilmemiş ve multicast adresleri reddeder. Özel ağlara erişilebilir, bu nedenle küme içi bir MCP sunucusu ek yapılandırma gerektirmez.
- Keşif yanıtları 1 MB ve 500 araçla, 15 saniyelik zaman aşımıyla sınırlıdır. Hiçbir şey önbelleğe alınmaz: bir bağlantı testi veya eşitleme her zaman yukarı akışa başvurur.
- Yetkilendirme, MCP sunucusunu ağ geçidinin kimlik doğrulamadan önce türettiği istek yolundan (`/mcp/{owner_name}/{slug}`) belirler; canlı bir sunucuyla eşleşmeyen bir yol reddedilir. Sunucuyu adlandıran bir başlık yoktur, dolayısıyla istemcinin gönderdiği bir başlık asla güvenilmez.
