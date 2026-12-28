---
hide:
  - toc
translation_status: translated
---

# gpustack info

Tanılamak istediğiniz makinede veya kapsayıcıda bu komutu çalıştırın. JSON raporunda GPUStack derlemesi, Python sürümü, işletim sistemi, işlemci sayısı, bellek ve görünen hızlandırıcılar yer alır.

```bash
gpustack info
```

Boş bir `accelerators` listesi, işlemin hiçbir cihaz algılamadığını gösterir. Algılama sırasında bir istisna oluşursa `accelerator_detection_error` istisna türünü gösterir. Paylaşmadan önce raporu gözden geçirin.
