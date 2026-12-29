# MCP Server Management

GPUStack can register external MCP (Model Context Protocol) servers and expose
them through its gateway. Each server gets a stable path, GPUStack API-key
authentication, and platform-managed upstream credentials, so clients never
need the upstream address or secret.

## Create an MCP Server

1. Go to `Models` - `MCP Servers`.
2. Click `Add MCP Server`.
3. Fill in `Name` and `Slug`. The slug becomes the public URL segment under
   `/mcp/default/` and cannot be changed after creation.
4. Enter the upstream `Endpoint` (`http` or `https` only). The `Transport` is
   Streamable HTTP, the only transport v1 supports; an HTTP+SSE server cannot
   be registered.
5. Optionally set `Upstream Path` when the upstream MCP path differs from the
   public one.
6. Optionally configure `Upstream Authentication` (bearer, basic, or custom
   headers). The gateway adds these credentials on every request.
7. Click `Test Connection` to run `initialize` and `tools/list` against the
   endpoint before saving.
8. Click `Save`.

The server's state becomes `Ready` once the gateway resources are written.
The detail page shows the server's stored tool catalog. Click `Sync` to pull
`tools/list` from the upstream and merge it in: new tools land enabled, changed
schemas refresh their snapshot, and a tool the upstream no longer offers is
marked disabled rather than deleted.

## Path

Every server is reachable at `/mcp/{owner_name}/{slug}`. In v1 the owner is
always the default organization, so the path is `/mcp/default/{slug}`. The
slug is validated against `^[a-z][a-z0-9-]{0,62}$` and must be unique within
the organization. To change a path, delete the server and recreate it.

## Access Control

Access policies follow model routes:

| Policy | Behavior |
| --- | --- |
| `Authenticated` | Any authenticated GPUStack user can call the server. This is the default for the default organization. |
| `Allowed Principals` | Only the users, groups, or organizations granted on the server can call it. |
| `Public` | Anyone who can reach the gateway can call the server, without authenticating. The UI asks for confirmation before selecting it. |

Management (create, edit, delete, access control) requires the organization
OWNER role or a platform administrator. Organization members can view servers,
browse tools, and copy client configuration.

## Member View

Organization members have a user-facing `MCP Servers` page that lists the
servers they can call: every enabled server whose access policy is
`Authenticated` or `Public`, plus `Allowed Principals` servers granted to the
user, one of their groups, or their organization. Disabled servers and servers
without a grant do not appear.

Management (create, edit, delete, access control) stays under `Gateway` ->
`MCP Servers` and requires the organization OWNER role or a platform
administrator.

## Built-in Helper

GPUStack ships its read-only assistant as a built-in MCP server,
`GPUStack Helper` (slug `gpustack-helper`), listed beside the servers you
register and reachable at `/mcp/default/gpustack-helper` and through
`/mcp-hub` as `gpustack-helper___{tool}`. It follows the provider rules with
two differences:

- Its tools are seeded into the tool catalog by the platform and cannot be
  edited; the catalog lists the tools this GPUStack build ships with, with the
  documentation and cluster-inspection tools open to every authenticated user,
  the deployment tools to organization owners, and the system tools to platform
  administrators.
- Authorization is delegated. The gateway injects no upstream credential for
  the helper and does not strip yours: each call reaches the assistant with the
  caller's own API key or session, and the assistant authorizes it exactly as
  it does on its `/mcp` endpoint. The hub lists the helper's tools under the
  same rule, so a caller only sees what their role may use.

Like `/mcp`, the helper requires an API key with the `management` scope; an
`mcp`-only key is not shown its tools in the hub.

## Client Configuration

The detail page provides ready-to-paste configuration for Claude, Codex, and
Cursor. Every variant uses a placeholder API key; replace it with your own
GPUStack API key. The upstream credential is never included, because the
gateway injects it.

Every variant is Streamable HTTP, the only transport v1 supports.

## Security Notes

- Upstream credentials are masked in every API response. On update, a masked
  value (`********`) means "keep the stored one".
- The built-in helper has no upstream credential to inject: the gateway passes
  the caller's own credential through to it and the assistant authorizes the
  call, so a call made with your key runs with your permissions and nothing
  more.
- Tool discovery runs from the control plane, not the gateway. The target must
  be reachable from the server.
- Tool discovery refuses loopback, link-local and the cloud metadata ranges
  (including each provider's non-link-local metadata addresses), unspecified
  and multicast addresses. Private networks are reachable, so an in-cluster
  MCP server needs no extra configuration.
- Discovery responses are limited to 1 MB and 500 tools, with a 15-second
  timeout. Nothing is cached: a probe or a sync always contacts the upstream.
- Authorization identifies the server from the request path
  (`/mcp/{owner_name}/{slug}`), which the gateway derives before authentication
  runs; a path that names no live server is refused. No header names the server,
  so a client-supplied one is never trusted.
