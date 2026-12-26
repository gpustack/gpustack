---
translation_status: translated
---

# Model Rotaları Yönetimi { #model-route-management }

GPUStack model rotası yönetimi sağlar. Model rotalarıyla model takma adları, trafik dağıtımı, olağanüstü durum kurtarma ve hem herkese açık hem de özel modeller için ortak bir giriş noktası oluşturabilirsiniz.

## Rota Oluştur { #create-route }

1. `Routes` sayfasına gidin.
2. `Add Route`'a tıklayın.
3. Rotanın `Name` alanına modelin sunulacağı adı girin.
4. Bir veya daha fazla `Route Targets` seçin.
5. `Save` düğmesine tıklayın.

## Rota Hedeflerini Yönet { #manage-route-targets }

1. `Routes` sayfasına gidin.
2. Hedefleri yönetmek istediğiniz model rotasını açın.
3. Tutmak istemediğiniz hedef için `Operations` sütunundaki `Delete` butonuna tıklayın.
4. `Operations` sütunundaki `Edit` düğmesine tıklayın. Rota düzenleme sayfasında, model rota için hedefleri ekleyin veya kaldırın ya da hedeflere ilişkin trafik ağırlığını ayarlayın.
5. Rota düzenleme sayfasında bu rotanın yedek hedefini seçin veya seçimini kaldırın.

## Yük Dengeleme { #load-balancing }

Bir model rotasının birden fazla hedefi varsa her isteği hangi hedefin karşılayacağını GPUStack ağ geçidindeki yük dengeleme (LB) eklentisi seçer. Davranış rota yapılandırmasından türetilir: hedef ağırlıkları ve etkin politika eklentileri (Oturum Yakınlığı, En Az İşlenmekte Olan İstek, Karar Hizmeti Yönlendirmesi) birlikte gösterilen `Route By` modunu belirler.

### Yönlendirme Yöntemi { #route-by }

Rota listesindeki `Route By` sütunu, isteklerin hedeflere nasıl dağıtıldığını gösterir. GPUStack bu değeri her rota değişikliğinde hedef ağırlıklarından ve etkin politika eklentilerinden hesaplar; değer istemci tarafından girilmez.

| Şuna Göre Yönlendir | Yapılandırma şekli | Yönlendirme davranışı |
| --- | --- | --- |
| `Target Weight` | Her hedefin ağırlığı 0'dan büyüktür | Trafiği hedeflere göre ağırlığa göre bölün; her hedefin ağırlığı 0'dan büyük olmalıdır |
| `Policy` | Ağırlık yoktur ve en az bir politika eklentisi (Oturum Yakınlığı, En Az İşlenmekte Olan İstek, Karar Hizmeti Yönlendirmesi) etkindir | Hedefler etkin politika eklentileriyle seçilir |
| *(dönüşümlü)* | Hiçbir hedefin ağırlığı yoktur ve hiçbir politika etkin değildir | Hedefler sırayla seçilir (round-robin) |

Notlar:

- Ağırlıklar ve politikalar birbirini dışlar: ya her hedefin ağırlığı olmalı ya da hiçbirinin olmamalıdır. Karma yapılandırma rotayı kullanılamaz yapar; tüm hedeflerin ağırlığını 0'dan büyük veya hepsini 0 olarak ayarlayın.
- Yedek hedefler hiçbir zaman aday sayılmaz; mod belirlenirken ağırlıkları yok sayılır.
- Mod, canlı örnek durumunu değil, yapılandırmanın şeklini açıklar; tüm ağırlıklı bir rota, örnekleri kapalıyken `Target Weight` kalır.

### Politika Eklentileri { #policy-plugins }

Politika eklentileri `Policy` yönlendirmesine katılır: her eklenti her hedef için bir puan döndürür ve ağ geçidi en iyi ağırlıklı toplama sahip hedefi seçer. Eklentinin `Weight` değeri (kesirli olabilen pozitif sayı) toplama katkısını belirler. Değer ayarlanmazsa eklentinin yerleşik varsayılanı kullanılır.

#### Oturum Yakınlığı { #session-affinity }

Aynı oturumun isteklerini aynı hedefe yönlendirerek istem önbelleklerinin yeniden kullanılmasını sağlar. Oturumlar sıralı bir anahtar zinciriyle tanımlanır.

- `Session Keys (Ordered, First Match Wins)` — sıralı anahtar kaynakları zinciridir; ilk değer döndüren kaynak kullanılır. Her giriş bir istek `Header` değeri (ör. `session-id`) veya `Body Key` (ör. `prompt_cache_key`) olabilir. Oturum yakınlığı etkinse en az bir oturum anahtarı gerekir.

Varsayılan olarak ağ geçidi, istek gövdesindeki anahtarları yalnızca `/responses` veya `/messages` ile biten yollarda denetler. `/v1/chat/completions` için `prompt_cache_key` tek başına aynı oturumdaki istekleri aynı hedefe yönlendirmeye yetmez. Oturumdaki her istekte aynı değeri taşıyan `session-id` başlığını gönderin. Varsayılan zincir bu başlığı zaten içerir. Özel zincirinizde bu anahtar yoksa `session-id` değerini `Header` olarak ekleyin.

İstemciniz yalnızca `prompt_cache_key` gönderebiliyorsa rota API’sine gönderdiğiniz isteğin `plugins["session-affinity"]` bölümünde `enableOnPathSuffix` değerini `["/responses", "/messages", "/v1/chat/completions"]` olarak ayarlayın. Böylece varsayılan son ekleri koruyarak sohbet tamamlama yolunu da eklersiniz. Bu bölüm kayıtlı yapılandırmanın yerini alır. Bölümün tamamını `sessionKeys` ile birlikte gönderin ve zincirde `prompt_cache_key` değerinin `Body Key` olarak yer aldığından emin olun. Ağ geçidi, gövdedeki bir anahtarı denetlerken istek gövdesinin bir kopyasını arabellekte tutar.

#### En Az İşlenmekte Olan İstek { #least-inflight-request }

Hedefleri o anda işledikleri istek sayısına göre puanlar ve en az isteği işleyen hedefi tercih eder.

İki eklenti birlikte etkinse Oturum Yakınlığı oturumun bağlı olduğu hedefi, En Az İşlenmekte Olan İstek ise boş hedefi ödüllendirir. Oturum ancak ikinci eklentinin puan farkı yakınlığın avantajını aşarsa başka hedefe geçer. Varsayılan ağırlıklarda bu durum 2–3 hedefli rotalarda kolayca oluşur, 5 veya daha fazla hedefli rotalarda ise hiç oluşmaz. Dengeyi değiştirmek için eklentilerin `Weight` değerlerini ayarlayın; hesaplamalar ve örnekler için [LB Politikalarıyla Yönlendirme](../tutorials/routing-with-lb-policies.md) bölümüne bakın.

#### Karar Hizmeti Yönlendirme { #decision-service-routing }

Hedefleri görev zorluğuna göre puanlar: her istek kısaltılarak model seçimi sorusuyla birlikte Jev uyumlu bir karar hizmetine — `Model` - `Provider` sayfasındaki harici `TypeSafe Decision Service (Jev)` sağlayıcısına veya yerel olarak dağıtılmış bir karar modeline ([Karar Modellerini Kullanma](../using-models/using-decision-models.md) bölümüne bakın) — gönderilir ve yanıtı ağırlıklı oy olarak kullanılır. Karar hatası, zaman aşımı veya 2xx dışı yanıt durumunda sessizce diğer eklentilere dönülür.

Ayarlar:

- `Decision Service` — karar hizmeti kaynağı (gerekli): harici bir TypeSafe sağlayıcısı veya yerel olarak dağıtılmış bir karar modeli (`decision` kategorisindeki çalışır durumdaki dağıtımlar). İkisi birbirini dışlar — tam olarak birini seçin.
- `Decision Model` — sorulacak karar motoru, seçilen kaynaktan türetilir: harici sağlayıcı için seçilen motor (örn. `jev-latest`, sağlayıcıda önbelleğe alınan motorlardan okunur), yerel dağıtım için dağıtımın adı. Ayarlanmamışsa veya geçersizse karar yönlendirme atlanır ve istekler diğer eklentilere geri döner.
- `Instructions` — Karar servisine gönderilen model seçimi sorusu için ekstra rehberlik.
- `Model Criteria` — model adı → yetenek açıklaması: karar hizmetinin bir model seçmek için kullandığı temel. En az bir kriter gereklidir; girişler rotanın hedeflerinden oluşturulabilir.
- `Weight` — diğer politikalarla birlikte kullanıldığında ağırlıklı toplama katkısıdır; ayarlanmazsa yerleşik varsayılan (10) kullanılır.

Küçük ve büyük bir model arasında uçtan uca bir yönlendirme örneği için [LB Politikalarıyla Yönlendirme](../tutorials/routing-with-lb-policies.md) konusuna bakın.

### Hedef Grupları { #target-groups }

Hedef grupları, ağırlıklar veya ilke eklentileri uygulanmadan önce her istek için rotanın aday havuzunu daraltır. Her hedef, grup adlarından oluşan bir `groups` listesi taşır; rotanın LB eklentisi yapılandırması bu grupları `plugins.lb.groups` altında sıralı bir `{name, match}` girdi listesi olarak tanımlar:

- `name` — hedeflerin katılmak için kullandığı seçici; küçük harf DNS etiketi stili (`a-z`, `0-9`, `-`, harfle başlar, en fazla 63 karakter), rota içinde benzersizdir.
- `match` — birlikte VE'lenen koşullar; tüm koşulları sağlayan ilk grup kazanır ve yalnızca adını listeleyen hedefler aday olarak kalır. Koşullar:
    - `headers[]` — `exact` veya `prefix` seçeneklerinden tam olarak biriyle istek başlığı `name`.
    - `context_length` — istek gövdesinin bayt cinsinden uzunluğu `min` / `max` aralığında. Ölçülemeyen bir sınır hiçbir zaman eşleşmez; bu durumda istek tam havuzda kalır.
    - `context_tokens` — isteğin **tahmini** prompt token sayısı `min` / `max` aralığında: baytlardan türetilmiş bir oran değil, ağ geçidinin proxy yönlendiricisinin istek metni üzerinde yaptığı gerçek belirteç sayımı. Yönlendiricinin ölçmediği istekler hiçbir sınırla eşleşmez. `context_length` ile karşılıklı dışlar (eklenti yalnızca baytları değerlendirir, token sınırlarını yok sayar); bu koşulu içeren bir LB eklentisi sürümü ve `gpustack-generic-proxy-router` 1.3.0 veya üzeri gerekir. Yönlendirici varsayılan olarak ölçüm yapar; etkinleştirmek için ayrı bir ağ geçidi ayarı gerekmez.
    - `has_image` — `true` / `false`: istek görüntü içerik parçaları taşıyor mu. `false` gerçek bir koşuldur ("bu havuz görme desteklemez"), "ayarlanmadı" değil. `context_tokens` ile aynı eklenti sürümünü gerektirir.
    - Boş bir `match` her şeyle eşleşir: her istek grubun üyelerine daraltılır.

`match.model` desteklenmez ve 422 ile reddedilir: bir rota tek bir model adına hizmet verir, bu nedenle istenen modele göre gruplandırmanın ayırt edeceği bir şey yoktur.

Hiçbir grupla eşleşmeyen istek, gruplu olsun veya olmasın tam aday havuzu tarafından karşılanır. Bir hedef birden fazla gruba ait olabilir. Yedek hedefler hiçbir zaman gruplara katılmaz. Bir LB rotasında `fallback_status_codes` yalnızca hedefi yedekleme katmanı adayı olarak işaretler — kodların kendisi karşılaştırılmaz; hangi grup eşleşmiş olursa olsun yedekleme katmanına yalnızca ana katman tükendiğinde veya bütçesi harcandığında geçilir.

Adlar rota işlenirken çözülür: rotanın tanımlamadığı bir adı listeleyen hedef yalnızca tam havuzda kalır ve hiçbir hedefin listelemediği bir tanım bırakılır (sunucu günlüğünde bir uyarıyla). Tipik kullanımlar, bir trafik sınıfını (bir kiracı başlığı, uzun bağlam isteği) belirli hedeflere sabitlemek ve geri kalan her şeyin ağırlıklı dağılımı korumasını sağlamaktır.

### Yeniden Seçim Bütçesi { #re-selection-budget }

Bir gönderim yönlendirilebilir bir durum koduyla başarısız olduğunda istek rotaya yeniden girer ve LB eklentisi onu **başka bir** adaya yönlendirir. Bunu iki bütçe sınırlar, katman başına bir tane:

- `plugins.lb.max_reselections`: isteğin başka bir **ana katman** adayına kaç kez yönlendirilebileceği. Ayarlanmadıysa uyarlanabilir varsayılan geçerlidir: yedekleme katmanı **olmayan** bir rotada yönlendirilebilir hatalarda ana havuz boşaltılır — küme başına bir yeniden seçim — böylece geçici bir arıza (örneği Envoy'da kümesi oluşmadan yapıya kaydeden bir ölçekleme, dağıtım ortasında ölen bir uç nokta) sağlıklı bir eş tarafından emilir; yedekleme katmanı **olan** bir rotada ayarlanmamış 0 demektir: ilk hata doğrudan o katmana gider, kurulumun istediği de budur.
- `plugins.lb.fallback_max_reselections`: ilk hedeften sonra başka bir **yedekleme katmanı** adayına kaç kez yönlendirilebileceği. Ayarlanmamış 0 olarak işlenir: yedekleme katmanının ilk hedefi tüm denemedir.

Bunlar yeniden seçim sayar, yeniden deneme saymaz: aynı kümeye istek hiçbir zaman iki kez gönderilmez, dolayısıyla üç kümeli bir havuz bütçeden bağımsız olarak üç denemede durur. Açık bir `max_reselections: 0`, yedekleme katmanı olmayan rotalarda bile ana katman yeniden seçimini kapatır — ilk hata istemciye (veya yedekleme katmanına) ulaşır. İki bütçe bağımsız sayılır: ana bütçenin tükenmesi bir yedek hedefe ulaşılıp ulaşılmayacağını belirlemez. İkisi de tükendiğinde LB eklentisi ek yönlendirme yapmadan `no_candidate` 503 yanıtını anında verir.

Neyin yeniden denenabilir olduğu havuza bağlıdır. Yedekleme katmanı olmayan bir rota yalnızca `503` durumunda yeniden girer — isteğin bir motora hiç ulaşmadığını gösteren, Envoy'nun ürettiği durum kodu (küme bulunamadı, bağlantı hatası, sağlıklı üst akış yok). Diğer her hata — çok uzun bir istem için `400`, motordan `500`, sağlayıcıdan `401` veya `429` — ilk denemeden sonra istemciye değişmeden ulaşır. Üst akıştan dönen bir `503` bu eşleştiriciyle sentezlenenden ayırt edilemediğinden, havuz boşaltma varsayılanı yalnızca GPUStack tarafından yönetilen örneklerden oluşan havuzlarda etkindir; burada `503` motorun kullanılamadığı anlamına gelir ve sağlıklı bir eşe geçmek doğru yanıttır. Bir sağlayıcı adayı gerçekten `503` ile yük atar ve çoğunlukla uyulması gereken bir `Retry-After` ipucu taşır; bu yüzden sağlayıcı içeren havuz açık seçimi korur: onu da boşaltmak için `max_reselections` değerini elle belirleyin. Yedekleme katmanı olan rota daha geniş 4xx/5xx tetikleyicisini korur; bu katmana girmek bu hataların yanıtıdır. Tek kümeli bir rota bütçeden bağımsız olarak hiçbir yönlendirme politikası kurmaz: isteğin gidecek yeri yoktur.

Yedek hedefler (`fallback_status_codes`), rotanın LB aday havuzunun yedekleme katmanını oluşturur: normal trafiğe katılmazlar ve yalnızca ana katman tükendiğinde veya bütçesi harcandığında kullanılırlar.
## Rota Erişimini Yetkilendir { #authorize-route-access }

1. `Routes` sayfasına gidin.
2. Yetkilendirme ayarını değiştirmek istediğiniz rotayı bulun.
3. `Operations` sütunundaki `Access Settings` düğmesine tıklayın.
4. `Access Scope`'ı gerektiği gibi değiştirin.
5. `Allowed Users` kapsamı için bu rota için yetkilendirmek istediğiniz kullanıcıları seçin ve onaylamak için `>` tuşuna tıklayın.
6. `Save` düğmesine tıklayın.

## Rotayı Düzenle { #edit-route }

1. `Routes` sayfasına gidin.
2. Düzenlemek istediğiniz rotayı bulun.
3. `Operations` sütunundaki `Edit` düğmesine tıklayın.
4. Adı, model kategorisini, açıklamayı ve rota hedeflerini gerektiği gibi değiştirin.
5. `Save` düğmesine tıklayın.

## Rotayı Sil { #delete-route }

1. `Routes` sayfasına gidin.
2. Silmek istediğiniz rotayı bulun.
3. `Operations` sütunundaki `Delete` düğmesine tıklayın.
4. Silme işlemini onaylayın.
