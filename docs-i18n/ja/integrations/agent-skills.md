---
translation_status: translated
---

# エージェントスキル { #agent-skills }

## 1 つのプロンプトで接続する { #one-prompt-bootstrap }

サンプルの URL を GPUStack サーバーの URL に置き換え、Claude Code、Codex、OpenClaw または Antigravity に次のプロンプトを貼り付けます。

```text
Read https://gpustack.example.com/llms.txt and follow its links on this server.
Help me connect to the read-only /mcp endpoint over Streamable HTTP using GPUSTACK_API_KEY from my environment.
Never ask me to paste a key into chat or print it. Verify access with tools/list.
Ask whether to read the skill online or install all four Markdown files locally, preserving references/.
Confirm the destination before writing files. Show the impact and get my explicit approval before every mutating REST request.
```

## 同梱スキル { #bundled-skills }

| スキル | 同梱ファイル | 概要 |
| --- | --- | --- |
| `gpustack-model-management` | `SKILL.md`, `references/api.md`, `references/gotchas.md`, `references/openclaw.md` | すべての変更リクエストの前にユーザーの明示的な承認を求めながら、GPUStack モデル（プリフィル/デコード分離を含む）の確認、デプロイ、スケーリング、再起動、ルーティング、ベンチマーク、ロールバック、トラブルシューティングを行うようエージェントをガイドします。 |

## ディスカバリーおよびダウンロードエンドポイント { #discovery-and-download-endpoints }

公開されるのは静的なドキュメントのみです。API キーは不要で、クラスターやテナントのデータは含まれません。

- `GET /` は応答ヘッダー `Link: </llms.txt>; rel="describedby"` で入口を示します。
- `GET /llms.txt` は [llms.txt v2.1](https://llmstxt.org/) 形式のガイドを返します。取得した URL を基準に相対リンクを解決します。
- `GET /skills/<name>/<file_path>` は Markdown ファイルを返します。例は `/skills/gpustack-model-management/SKILL.md` です。

## 動作モード { #operating-modes }

`gpustack-model-management` スキルは、GPUStack の組み込み[アシスタント](../user-guide/assistant.md)とは独立した 2 つのワークフローに対応しています。

1. **純粋な REST モード**：`GPUSTACK_URL`（末尾のスラッシュなし）と `GPUSTACK_API_KEY`（`/v2` 用の `management` または `*` スコープキー）を設定します。`/v1` 推論エンドポイントの検証に別の `inference` スコープキーを使用する場合は、`GPUSTACK_INFERENCE_KEY` も設定します。
2. **MCP + スキルモード（推奨）**：同じ管理用 API キーを使って、エージェントを `<gpustack-server-url>/mcp` にある GPUStack の読み取り専用 [MCP サーバー](mcp-server.md)に接続し、`gpustack-model-management` スキルをオンラインで読むかローカルにインストールします。エージェントはクラスター検査、デプロイ/PD 計画、差分プレビュー、リクエストトレース、範囲制限付きログ、メトリクス、オフラインドキュメント検索に `/mcp` ツールを使用し、ユーザーが承認した書き込み操作と推論確認にのみ REST 呼び出しを使用します。

!!! note

    モデル、ルート、評価、リビジョン、ベンチマークの管理操作には、`management`（または `*`）スコープを持つ**組織オーナー（Organization Owner）**または**プラットフォーム管理者（Platform Administrator）**の API キーが必要です。固定の組織を持たないプラットフォーム管理者キーでは、`X-Organization-Id: <org-id>` を指定して特定の組織を対象にできます。

## スキルのインストール { #install-the-skill }

### GPUStack サーバーからの直接ダウンロード { #direct-download-from-your-gpustack-server }

読み取り専用の作業ではオンラインで参照できます。手動でインストールするには、`skills_dir` をエージェントのスキルディレクトリに設定します。Claude Code では `$HOME/.claude/skills`、OpenClaw では `$HOME/.openclaw/workspace/skills` を使います。同名の 4 ファイルは上書きされます。

```bash
export GPUSTACK_URL="https://gpustack.example.com"
skills_dir="./.agents/skills"
name="gpustack-model-management"
(
  set -e
  mkdir -p "$skills_dir/$name/references"
  for file in SKILL.md references/api.md references/gotchas.md references/openclaw.md; do
    curl -fsS "$GPUSTACK_URL/skills/$name/$file" -o "$skills_dir/$name/$file"
  done
)
```

### 環境変数の設定 { #configure-environment-variables }

エージェントを起動する前に、シェルで認証情報をエクスポートします。

```bash
export GPUSTACK_URL="https://gpustack.example.com"
export GPUSTACK_API_KEY="gpustack_your_management_api_key"
# Optional: separate inference-scoped key for /v1 verification requests
export GPUSTACK_INFERENCE_KEY="gpustack_your_inference_api_key"
```

OpenClaw の場合は、代わりに OpenClaw 設定の `skills.entries` 配下で環境変数を宣言することもできます。

```json5
{
  skills: {
    entries: {
      "gpustack-model-management": {
        enabled: true,
        env: {
          GPUSTACK_URL: "https://gpustack.example.com",
          GPUSTACK_API_KEY: "gpustack_your_management_api_key",
        },
      },
    },
  },
}
```

GPUStack でホストしているモデルを Claude Code や OpenClaw のバックエンド LLM としても利用するには、[Claude Code との連携](integrate-with-claude-code.md)および[OpenClaw との連携](integrate-with-openclaw.md)を参照してください。

## 承認ワークフローと監査相関 { #approval-workflow-and-audit-correlation }

スキルはエージェントに事前承認を求めるよう指示します。GPUStack は REST の権限を確認しますが、チャットでのユーザーの承認は検証できません。最小権限の API キーを使用し、エージェント側でも確認手順を設定してください。

- **追加確認なしの読み取り専用操作**：`GET` クエリー、`/mcp` ツール呼び出し、および読み取り専用の配置評価（`POST /v2/model-evaluations`）。
- **すべての変更前の明示的な確認**：その他の `POST`、`PUT`、`DELETE`、またはベンチマーク停止（`PATCH /v2/benchmarks/{id}/state`）を送信する前に、エージェントは対象の組織とリソース、正確なパラメーターまたは設定差分、および想定される影響（再起動、ダウンタイム、GPU 割り当て、ベンチマーク負荷など）を提示し、明示的な承認を待ちます。
- **無条件のリトライ禁止**：タイムアウトや曖昧なレスポンスが発生した場合、エージェントは作成・再起動・ロールバック・ベンチマーク変更を繰り返す前に、まずライブのリソース状態を読み取ります。
- **監査ヘッダー**：スキルは外部エージェントに対し、以下のヘッダーを含めるよう指示します。
  - `X-GPUStack-Source: external-agent`
  - `X-GPUStack-Correlation-Id: <uuid>`（任意。同一ワークフローに属する複数のリクエストを関連付けるために使用）

GPUStack の `ManagementAudit` は、管理系の変更操作（モデルの作成、更新、再起動、削除、リビジョンロールバック、ルート変更など）において、サーバー側で検証された実行者、組織、対象リソース、結果とともに、これらのクライアント相関情報を記録します。

どちらのヘッダーもクライアントが指定する相関情報です。呼び出し元の身元やユーザーの承認を証明するものではなく、同じ ID を再利用しても重複した書き込みは防げません。次の例では、モデルの更新を承認し、リクエスト本文を `approved-update.json` に保存したとします。`MODEL_ID` に確認したモデルの ID を、`REVIEWED_UPDATED_AT` に確認時の `GET /v2/models/{id}` 応答の `updated_at` をそのまま指定します。

```bash
curl -fsS -X PUT "$GPUSTACK_URL/v2/models/$MODEL_ID" \
  -H "Authorization: Bearer $GPUSTACK_API_KEY" \
  -H "X-GPUStack-Expected-Updated-At: $REVIEWED_UPDATED_AT" \
  -H "Content-Type: application/json" \
  -H "X-GPUStack-Source: external-agent" \
  -H "X-GPUStack-Correlation-Id: 550e8400-e29b-41d4-a716-446655440000" \
  --data-binary @approved-update.json
```

## 関連ドキュメント { #related-documentation }

- [MCP サーバー](mcp-server.md) — 外部エージェントを GPUStack の読み取り専用 `/mcp` Streamable HTTP エンドポイントに接続します。
- [アシスタント](../user-guide/assistant.md) — GPUStack 組み込みの Web UI アシスタントを使用します。
- [API キー管理](../user-guide/api-key-management.md) — スコープ付きの `management` および `inference` API キーを作成します。
