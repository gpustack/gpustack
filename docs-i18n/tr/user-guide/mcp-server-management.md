---
translation_status: translated
---

# MCP Sunucusu Yönetimi { #mcp-server-management }

GPUStack, harici MCP (Model Context Protocol) sunucularını kaydedebilir ve ağ geçidi üzerinden erişime açabilir. Her sunucu sabit bir yol, GPUStack API anahtarı kimlik doğrulaması ve platform tarafından yönetilen yukarı akış kimlik bilgileri alır; böylece istemcilerin yukarı akış adresine veya sırrına ihtiyacı kalmaz.

## MCP Sunucusu Oluşturma { #create-an-mcp-server }

1. `Models` - `MCP Servers` sayfasına gidin.
2. `Add MCP Server` seçeneğine tıklayın.
3. `Name` ve `Slug` alanlarını doldurun. Slug, `/mcp/default/` altındaki herkese açık URL segmenti haline gelir ve oluşturulduktan sonra değiştirilemez.
4. Yukarı akış `Endpoint` adresini girin (yalnızca `http` veya `https`). `Transport` Streamable HTTP'tir: v1 yalnızca Streamable HTTP'i destekler, SSE desteklenmez. SSE aktarımıyla sunucu oluşturma, güncelleme veya test etme reddedilir.
5. Yukarı akış MCP yolu herkese açık yoldan farklı olduğunda isteğe bağlı `Upstream Path` ayarlayın.
6. İsteğe bağlı olarak `Upstream Authentication` yapılandırın (bearer, basic veya özel başlıklar). Ağ geçidi bu kimlik bilgilerini her isteğe ekler.
7. Kaydetmeden önce uç noktada `initialize` ve `tools/list` çalıştırmak için `Test Connection` seçeneğine tıklayın.
8. `Save` seçeneğine tıklayın.

Ağ geçidi kaynakları yazıldığında sunucunun durumu `Ready` olur. Ayrıntı sayfası açıldığında araç listesi yukarı akış sunucusundan canlı olarak yüklenir; hiçbir yerde saklanmaz.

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

## İstemci Yapılandırması { #client-configuration }

Ayrıntı sayfası, Claude, Codex ve Cursor için yapıştırmaya hazır yapılandırma sağlar. Her varyant bir yer tutucu API anahtarı kullanır; onu kendi GPUStack API anahtarınızla değiştirin. Yukarı akış kimlik bilgisi hiçbir zaman dahil edilmez, çünkü onu ağ geçidi ekler.

v1 yalnızca Streamable HTTP'i desteklediği ve SSE desteklenmediği için her varyant Streamable HTTP'tir.

## Güvenlik Notları { #security-notes }

- Yukarı akış kimlik bilgileri her API yanıtında maskelenir. Güncelleme sırasında maskelenmiş bir değer (`********`) "saklananı koru" anlamına gelir.
- Araç keşfi ağ geçidinden değil, kontrol düzleminden çalışır. Hedefe sunucudan erişilebilir olmalıdır.
- Araç keşfi loopback, link-local (bulut metaverileri dahil), multicast, ayrılmış ve listelenmemiş özel adresleri reddeder. Özel bir ağda MCP sunucusu kaydetmek için CIDR'lerini `GPUSTACK_MCP_ALLOW_PRIVATE_CIDRS` içinde listelemeniz gerekir.
- Keşif yanıtları 1 MB ve 500 araçla, 15 saniyelik zaman aşımı ve 30 saniyelik bellek içi önbellekle sınırlıdır.
- Yetkilendirme, MCP sunucusunu ağ geçidinin kimlik doğrulamadan önce türettiği istek yolundan (`/mcp/{owner_name}/{slug}`) belirler; canlı bir sunucuyla eşleşmeyen bir yol reddedilir. Sunucuyu adlandıran bir başlık yoktur, dolayısıyla istemcinin gönderdiği bir başlık asla güvenilmez.
