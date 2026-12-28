---
hide:
  - toc
---

# gpustack info

診断対象のマシンまたはコンテナ内で実行します。GPUStack のビルド、Python のバージョン、OS、CPU 数、メモリ、認識されたアクセラレータの情報を JSON 形式で出力します。

```bash
gpustack info
```

`accelerators` が空の場合、プロセスはデバイスを検出できませんでした。検出中に例外が発生した場合、`accelerator_detection_error` に例外の種類が表示されます。報告を Issue に添付する前に内容を確認してください。
