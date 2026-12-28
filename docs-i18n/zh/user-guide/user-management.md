---
translation_status: translated
---

# 用户管理 { #user-management }

GPUStack 有两种用户角色：`Admin` 和 `User`。

管理员可以管理集群、资源、模型、用户和系统设置。

普通用户可以管理自己的 API 密钥并访问模型 API。

## 默认管理员 { #default-admin }

首次初始化时，GPUStack 会创建一个默认管理员用户。

初始密码保存在 `<data-dir>/initial_admin_password` 中。

默认配置下，此文件位于 GPUStack Server 容器内的 `/var/lib/gpustack/initial_admin_password`。

可以在启动 `GPUStack` 时使用 `--bootstrap-password` 参数，为默认管理员设置自定义密码。

## 密码要求 { #password-requirements }

通过 UI 或 API 设置的密码必须至少包含一个大写字母、一个小写字母、一个数字，以及下列特殊字符之一：

```
! @ # $ % ^ & * _ + .
```

UI 和 API 都要求密码长度至少为 6 个字符。UI 还将密码长度限制为最多 64 个字符。

## 创建用户 { #create-user }

1. 进入 `Users` 页面。
2. 单击 `Add User` 按钮。
3. 填写用户的 `Name`、`Full Name`、`Password`，并选择 `Role`。
4. 单击 `Save` 按钮。

## 更新用户 { #update-user }

1. 进入 `Users` 页面。
2. 找到要编辑的用户。
3. 单击 `Operations` 列中的 `Edit` 按钮。
4. 根据需要更新属性。
5. 单击 `Save` 按钮。

## 请求优先级 { #request-priority }

平台管理员可以在 `用户` 页面或通过 API（`request_priority_class_id` 与 `request_priority_policy`）为用户授予一个**请求优先级档位**，并设置其名下 API 密钥可在多大范围内自行选择的**策略**。档位是队列中的一个命名位置——`urgent (40)`、`elevated (20)`、`baseline (0)`、`deferred (-20)`，或管理员在 **设置 > 优先级档位** 下新增的档位——数值越大越紧急，0 为基线。它决定该用户的请求在同一模型排队时的先后。新建用户默认获得默认档位；在管理员于 **设置 > 优先级档位** 中另设默认之前，默认档位为 `baseline`。

策略决定该用户的 API 密钥可以以什么档位运行：

| 策略 | 未指定档位的密钥 | 密钥可选择的档位 |
| --- | --- | --- |
| `DECREASE_ONLY`（默认） | 用户档位 | 不高于用户档位 |
| `CEILING` | `baseline` | 不高于用户档位，此时用户档位只是上限 |
| `FIXED` | 用户档位 | 不可选择 |

优先级如何解析以及在哪里生效，参见 [API 密钥管理](api-key-management.md#request-priority)。

## 停用用户 { #deactivate-user }

1. 进入 `Users` 页面。
2. 找到要停用的用户。
3. 单击 `Operations` 列中的 `Deactivate Account` 按钮。

## 启用用户 { #activate-user }

1. 进入 `Users` 页面。
2. 找到要启用的用户。
3. 单击 `Operations` 列中的 `Activate Account` 按钮。

## 删除用户 { #delete-user }

1. 进入 `Users` 页面。
2. 找到要删除的用户。
3. 单击 `Operations` 列中的省略号按钮，然后选择 `Delete`。
4. 确认删除。

!!! note

    无法通过 UI 停用或删除 admin 用户。
