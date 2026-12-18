---
translation_status: translated
---

# Kullanıcı Yönetimi { #user-management }

GPUStack'in iki kullanıcı rolü vardır: `Admin` ve `User`.

Yöneticiler kümeleri, kaynakları, modelleri, kullanıcıları ve sistem ayarlarını yönetebilir.

Kullanıcılar kendi API anahtarlarını yönetebilir ve model API'lerine erişebilirler.

## Varsayılan Yönetici { #default-admin }

Bootstrap'te GPUStack varsayılan bir yönetici kullanıcı oluşturur.

Başlangıç şifresi `<data-dir>/initial_admin_password`'e kaydedilir.

Varsayılan kurulumda bu dosya sunucu kapsayıcısının içindeki `/var/lib/gpustack/initial_admin_password` konumunda bulunur.

`GPUStack`'i başlatırken `--bootstrap-password` işaretini kullanarak varsayılan yönetici için özel bir şifre belirleyebilirsiniz.

## Şifre Gereksinimleri { #password-requirements }

Kullanıcı arayüzü veya API aracılığıyla belirlenen bir şifre en az bir büyük harf, bir küçük harf, bir rakam ve aşağıdaki özel karakterlerden birini içermelidir:

```
! @ # $ % ^ & * _ + .
```

Hem kullanıcı arayüzü hem de API, şifrelerin en az 6 karakter uzunluğunda olmasını gerektirir. Kullanıcı arayüzü ayrıca şifreleri en fazla 64 karakterle sınırlandırır.

## Kullanıcı Oluştur { #create-user }

1. `Users` sayfasına gidin.
2. `Add User` düğmesine tıklayın.
3. Kullanıcı için `Name`, `Full Name`, `Password`'yi doldurun ve `Role`'i seçin.
4. `Save` düğmesine tıklayın.

## Kullanıcıyı Güncelle { #update-user }

1. `Users` sayfasına gidin.
2. Düzenlemek istediğiniz kullanıcıyı bulun.
3. `Operations` sütunundaki `Edit` düğmesine tıklayın.
4. Nitelikleri gerektiği gibi güncelleyin.
5. `Save` düğmesine tıklayın.

## İstek Önceliği { #request-priority }

Bir platform yöneticisi, `Users` sayfasında veya API üzerinden (`request_priority_class_id` ve `request_priority_policy`) bir kullanıcıya bir **istek öncelik sınıfı** ve kullanıcının kendi API anahtarlarının bunun içinde neler seçebileceğine dair bir **ilke** atar. Sınıf, kuyruktaki adlandırılmış bir yerdir — `urgent (40)`, `elevated (20)`, `baseline (0)`, `deferred (-20)` veya yöneticinin **Ayarlar > Öncelik Sınıfları** altında eklediği bir sınıf —; büyük değer daha acil demektir ve 0 temel düzeydir. Aynı modeli bekleyen istekler arasında kullanıcının isteklerinin sırasını belirler. Yeni kullanıcıya varsayılan sınıf verilir; yönetici **Ayarlar > Öncelik Sınıfları** altında başka birini varsayılan yapana kadar bu `baseline`'dir.

İlke, o kullanıcının API anahtarlarının hangi sınıfla çalışabileceğini belirler:

| İlke | Kendi sınıfı olmayan anahtar | Anahtarın adlayabileceği sınıf |
| --- | --- | --- |
| `DECREASE_ONLY` (varsayılan) | kullanıcının sınıfı | kullanıcının sınıfı veya altı |
| `CEILING` | `baseline`, temel düzey | kullanıcının sınıfı veya altı; sınıf bu durumda bir tavan |
| `FIXED` | kullanıcının sınıfı | hiçbir zaman |

Önceliğin nasıl çözüldüğü ve nerede geçerli olduğu için bkz. [API Anahtarı Yönetimi](api-key-management.md#request-priority).

## Kullanıcıyı Devre Dışı Bırak { #deactivate-user }

1. `Users` sayfasına gidin.
2. Devre dışı bırakmak istediğiniz kullanıcıyı bulun.
3. `Operations` sütunundaki `Deactivate Account` düğmesine tıklayın.

## Kullanıcıyı Etkinleştir { #activate-user }

1. `Users` sayfasına gidin.
2. Etkinleştirmek istediğiniz kullanıcıyı bulun.
3. `Operations` sütunundaki `Activate Account` düğmesine tıklayın.

## Kullanıcıyı Sil { #delete-user }

1. `Users` sayfasına gidin.
2. Silmek istediğiniz kullanıcıyı bulun.
3. `Operations` sütunundaki üç nokta düğmesini tıklayın, ardından `Delete`'i seçin.
4. Silme işlemini onaylayın.

!!! note

    Yönetici kullanıcı kullanıcı arayüzünden devre dışı bırakılamaz veya silinemez.
