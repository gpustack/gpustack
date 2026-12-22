# ユーザー管理 { #user-management }

GPUStack には `Admin` と `User` の 2 つのユーザーロールがあります。

管理者は、クラスター、リソース、モデル、ユーザー、システム設定を管理できます。

ユーザーは、自分の API キーを管理し、モデル API にアクセスできます。

## 既定の管理者 { #default-admin }

GPUStack は初回起動時に、既定の管理者ユーザーを作成します。

初期パスワードは `<data-dir>/initial_admin_password` に保存されます。

既定の構成では、このファイルは Server コンテナ内の `/var/lib/gpustack/initial_admin_password` にあります。

`GPUStack` の起動時に `--bootstrap-password` フラグを使用すると、既定の管理者のパスワードを指定できます。

## パスワードの要件 { #password-requirements }

UI または API で設定するパスワードには、大文字、小文字、数字、および次の特殊文字のいずれかを、それぞれ 1 文字以上含める必要があります。

```
! @ # $ % ^ & * _ + .
```

UI と API のどちらでも、パスワードは 6 文字以上である必要があります。UI では、さらにパスワードの長さを最大 64 文字に制限しています。

## ユーザーの作成 { #create-user }

1. `Users` ページに移動します。
2. `Add User` ボタンをクリックします。
3. `Name`、`Full Name`、`Password` を入力し、ユーザーの `Role` を選択します。
4. `Save` ボタンをクリックします。

## ユーザーの更新 { #update-user }

1. `Users` ページに移動します。
2. 編集するユーザーを探します。
3. `Operations` 列の `Edit` ボタンをクリックします。
4. 必要に応じて属性を更新します。
5. `Save` ボタンをクリックします。

## リクエスト優先度 { #request-priority }

プラットフォーム管理者は、`Users` ページまたは API（`request_priority_class_id` と `request_priority_policy`）で、ユーザーに**リクエスト優先度クラス**を付与し、そのユーザーの API キーがその範囲内で何を選べるかを決める**ポリシー**を設定できます。クラスはキュー内の名前付きの位置で、`urgent (40)`、`elevated (20)`、`baseline (0)`、`deferred (-20)`、または管理者が **設定 > 優先度クラス** で追加したものです。値が大きいほど緊急で、0 が基準です。同じモデルで待っているリクエスト間の順序を決めます。新規ユーザーにはデフォルトのクラスが与えられます。管理者が **設定 > 優先度クラス** で別のクラスをデフォルトにするまでは `baseline` です。

ポリシーは、そのユーザーの API キーがどのクラスで実行できるかを決めます。

| ポリシー | クラスを指定しないキー | キーが選べるクラス |
| --- | --- | --- |
| `DECREASE_ONLY`（既定） | ユーザーのクラス | ユーザーのクラス以下 |
| `CEILING` | `baseline`（基準） | ユーザーのクラス以下。このときユーザーのクラスは上限 |
| `FIXED` | ユーザーのクラス | 選べない |

優先度の解決方法と適用範囲については [API キー管理](api-key-management.md#request-priority) を参照してください。

## ユーザーの無効化 { #deactivate-user }

1. `Users` ページに移動します。
2. 無効化するユーザーを探します。
3. `Operations` 列の `Deactivate Account` ボタンをクリックします。

## ユーザーの有効化 { #activate-user }

1. `Users` ページに移動します。
2. 有効化するユーザーを探します。
3. `Operations` 列の `Activate Account` ボタンをクリックします。

## ユーザーの削除 { #delete-user }

1. `Users` ページに移動します。
2. 削除するユーザーを探します。
3. `Operations` 列の省略記号ボタンをクリックし、`Delete` を選択します。
4. 削除を確認します。

!!! note

    管理者ユーザーは UI から無効化または削除できません。
