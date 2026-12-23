# Security policy

## Supported versions

Security fixes go into the latest release and `master`. Older releases are not
patched; upgrade to the current `:latest` image (or the newest `vX.Y.Z` tag).

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately
through GitHub: on this repository open **Security → Report a vulnerability**
(private vulnerability reporting). Include:

- what you found and which version or image tag it affects,
- steps or a configuration that reproduces it,
- the impact you expect (what an attacker gains, and what they need first).

You should get an acknowledgement within a few days. This is a volunteer-run
project, so there is no formal response-time guarantee, but a confirmed
vulnerability is fixed ahead of other work and credited in the release notes
unless you prefer otherwise.

## What is in scope

The server, the CLI, the container image and the shipped deployment templates.
Examples: authentication or authorization bypass on `/mcp`, `/status`,
`/metrics` or `/admin/*`; path traversal or symlink escape out of the
knowledge-base directory; a way past per-principal access control
(`mcp.policy`); secrets written to logs; injection through document content
into tool output.

## Documented behaviour that is not a vulnerability

Some exposure is deliberate and documented. In particular, the web UI and its
`/api/*` routes (including document writes and deletes) carry no authentication
of their own unless `ui.api_auth` is enabled, so they must sit behind an
authenticating reverse proxy or be reachable only from a trusted network. See
[`docs/oauth.md`](docs/oauth.md) and the Web UI section of the
[README](README.md) for the deployment postures. Reports that amount to "an
unauthenticated route is reachable without a credential" on a deployment that
exposed it directly are configuration issues, not vulnerabilities.

## Hardening checklist for operators

- Put the web UI behind an authenticating proxy, or set `ui.api_auth: true`.
- Prefer OAuth (`mcp.oauth`) over a shared static bearer token; mint named tokens
  with `mcp-md-wiki token mint` when you need several.
- Keep port 8001 bound to loopback (the default) unless something must reach it
  from another host, and set `mcp.allowed_hosts` when you do.
- Give `GIT_PULL_TOKEN` the least access that works: read-only for a
  read-only knowledge base, write access only when the write tools are used.
