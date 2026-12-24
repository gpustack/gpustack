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
   Streamable HTTP: v1 supports Streamable HTTP only, and SSE is not
   supported. Creating, updating, or testing a server with the SSE transport
   is refused.
5. Optionally set `Upstream Path` when the upstream MCP path differs from the
   public one.
6. Optionally configure `Upstream Authentication` (bearer, basic, or custom
   headers). The gateway adds these credentials on every request.
7. Click `Test Connection` to run `initialize` and `tools/list` against the
   endpoint before saving.
8. Click `Save`.

The server's state becomes `Ready` once the gateway resources are written.
Opening the detail page loads the tool list live from the upstream server; it
is never stored.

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

## Client Configuration

The detail page provides ready-to-paste configuration for Claude, Codex, and
Cursor. Every variant uses a placeholder API key; replace it with your own
GPUStack API key. The upstream credential is never included, because the
gateway injects it.

Every variant is Streamable HTTP, because v1 supports Streamable HTTP only
and SSE is not supported.

## Security Notes

- Upstream credentials are masked in every API response. On update, a masked
  value (`********`) means "keep the stored one".
- Tool discovery runs from the control plane, not the gateway. The target must
  be reachable from the server.
- Tool discovery refuses loopback, link-local (including cloud metadata),
  multicast, reserved, and unlisted private addresses. To register an MCP
  server on a private network, list its CIDRs in
  `GPUSTACK_MCP_ALLOW_PRIVATE_CIDRS`.
- Discovery responses are limited to 1 MB and 500 tools, with a 15-second
  timeout and a 30-second in-memory cache.
- Authorization identifies the server from the request path
  (`/mcp/{owner_name}/{slug}`), which the gateway derives before authentication
  runs; a path that names no live server is refused. No header names the server,
  so a client-supplied one is never trusted.
