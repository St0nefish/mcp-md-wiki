# Changelog

Releases are cut by the owner publishing a GitHub release `v<Cargo.toml version>`;
`.github/workflows/release.yml` then promotes the already-tested image.
The container image `ghcr.io/st0nefish/mcp-md-wiki` has three kinds of tag: `:latest`
is the most recent release, `:vX.Y.Z` pins one release, and `:dev` follows `master`.
This file tracks notable, operator-relevant changes: unreleased ones under
`[Unreleased]`, which a release moves under its own version heading. `fix #N`
references are GitHub issues; see the repo's closed-issues list for the complete
history. 0.1.0 is the first tagged release and collects everything before it; its
entries are a representative sample rather than an exhaustive list.

## [Unreleased]

### Security: `oauth-resource-server` 0.5.1

The OAuth library moves to `jsonwebtoken` 12, clearing GHSA-h395-gr6q-cpjc from the
dependency tree. This server was not exposed. No config change.

### The `linux/arm64` image is no longer built

`:latest-arm64`, `:vX.Y.Z-arm64` and `:sha-<commit>-arm64` stop at the previous release:
no arm64 build runner is available, and building under emulation takes hours. The published
arm64 tags stay but no longer move. Upgrade: nothing to do on x86 hosts; on an arm64 host,
build the image from source with `docker build`.

### Docs ready for a public repository; a git clone that works from `.env`

- **Fixed:** the Compose files (`docker-compose.yml` and every `deploy/templates/compose-*.yml`)
  now pass `GIT_URL` and `GIT_BRANCH` through to the container, so the documented
  "set `GIT_URL` in `.env`" flow actually clones the knowledge base. Before, those variables
  never reached the server. A blank `GIT_URL` now reads as unset (no git integration), which is
  what a Compose file passing `GIT_URL=${GIT_URL:-}` hands a deployment that never set it.
  No config change or reindex is needed.
- **Changed:** the error for a pull with no remote (`POST /admin/sync`, `git-pull`) now names
  `GIT_URL`, the variable you actually set, instead of the retired `source.git_url` key.
- **Docs:** the Quick Start no longer tells you to set `source.git_url` in `config.yaml`; the
  README's development section moved into a rewritten `CONTRIBUTING.md` (prerequisites, running
  locally, test layout, CI as a contributor sees it, docs-sync rules); added `SECURITY.md`,
  `CODE_OF_CONDUCT.md` and `THIRD_PARTY_NOTICES.md`; corrected the deployment-posture notes
  (`ui.api_auth`, the full list of gated routes); removed deployment-specific wording from
  the examples; replaced the issue-specific `docs/eval/heading-context-166.yaml` with a generic
  `docs/eval/example-queries.yaml`.

### A smaller tool surface for every session

The served tool input schemas are about 15% smaller (roughly 700 fewer tokens in a client that
loads every tool up front), and a test now holds their total size to a budget.

- **Removed:** `update_schema`'s deprecated flat `operation`/`field`/`values`/`definition`
  parameters, which 0.3.0 announced for removal after one release. Send the changes as
  `ops`; a call without `ops` is refused ("update_schema needs `ops`"), and an old flat key
  sent alongside is ignored. This is the only behaviour change; no reindex is needed.
- `search`'s `filters` schema no longer repeats the whole condition shape inside a correlated
  list filter (a key ending in `[]`): it is advertised as a plain object. Validation, error
  messages and results are unchanged.
- Shorter parameter descriptions for `get_document` `heading_path` and `write_document`
  `archive`.

### `path_prefix` finds every document in a large folder

A search with a query and a `path_prefix` that matched more than 2,000 documents only
searched the first 2,000 by path, so in a folder of dated files the newest could never be
found (the response did carry `path_prefix_truncated`). Such a needle is now filtered on the
folders it matches, with no limit on how many documents they hold. Only a needle that matches
more than 2,000 separate file names is still cut, and still reported. No reindex.

### Qdrant writes are applied before they return

Point upserts and deletes, and payload index creation and removal, now wait for Qdrant to
apply them instead of returning at its acknowledgement. Before, the semantic-edge pass that
runs right after an indexing batch could query a point Qdrant had not applied yet: it logged
"Failed to compute semantic neighbors" or computed the edges from the document's old vector,
and kept them until the document next changed. `/status` also reported a payload index as
created once Qdrant queued it, so a build that failed later never showed. The Qdrant client's
per-request timeout is now 30 seconds (it was the client library's 5-second default), because
a write's latency now includes the server applying it. No configuration change and no reindex.

## [0.3.1] - 2026-12-23

### Docs ready for a public repository; a git clone that works from `.env`

- **Fixed:** the Compose files (`docker-compose.yml` and every `deploy/templates/compose-*.yml`)
  now pass `GIT_URL` and `GIT_BRANCH` through to the container, so the documented
  "set `GIT_URL` in `.env`" flow actually clones the knowledge base. Before, those variables
  never reached the server. A blank `GIT_URL` now reads as unset (no git integration), which is
  what a Compose file passing `GIT_URL=${GIT_URL:-}` hands a deployment that never set it.
  No config change or reindex is needed.
- **Changed:** the error for a pull with no remote (`POST /admin/sync`, `git-pull`) now names
  `GIT_URL`, the variable you actually set, instead of the retired `source.git_url` key.
- **Docs:** the Quick Start no longer tells you to set `source.git_url` in `config.yaml`; the
  README's development section moved into a rewritten `CONTRIBUTING.md` (prerequisites, running
  locally, test layout, CI as a contributor sees it, docs-sync rules); added `SECURITY.md`,
  `CODE_OF_CONDUCT.md` and `THIRD_PARTY_NOTICES.md`; corrected the deployment-posture notes
  (`ui.api_auth`, the full list of gated routes); removed deployment-specific wording from
  the examples; replaced the issue-specific `docs/eval/heading-context-166.yaml` with a generic
  `docs/eval/example-queries.yaml`.

### A smaller tool surface for every session

The served tool input schemas are about 15% smaller (roughly 700 fewer tokens in a client that
loads every tool up front), and a test now holds their total size to a budget.

- **Removed:** `update_schema`'s deprecated flat `operation`/`field`/`values`/`definition`
  parameters, which 0.3.0 announced for removal after one release. Send the changes as
  `ops`; a call without `ops` is refused ("update_schema needs `ops`"), and an old flat key
  sent alongside is ignored. This is the only behaviour change; no reindex is needed.
- `search`'s `filters` schema no longer repeats the whole condition shape inside a correlated
  list filter (a key ending in `[]`): it is advertised as a plain object. Validation, error
  messages and results are unchanged.
- Shorter parameter descriptions for `get_document` `heading_path` and `write_document`
  `archive`.

### `path_prefix` finds every document in a large folder

A search with a query and a `path_prefix` that matched more than 2,000 documents only
searched the first 2,000 by path, so in a folder of dated files the newest could never be
found (the response did carry `path_prefix_truncated`). Such a needle is now filtered on the
folders it matches, with no limit on how many documents they hold. Only a needle that matches
more than 2,000 separate file names is still cut, and still reported. No reindex.

### Qdrant writes are applied before they return

Point upserts and deletes, and payload index creation and removal, now wait for Qdrant to
apply them instead of returning at its acknowledgement. Before, the semantic-edge pass that
runs right after an indexing batch could query a point Qdrant had not applied yet: it logged
"Failed to compute semantic neighbors" or computed the edges from the document's old vector,
and kept them until the document next changed. `/status` also reported a payload index as
created once Qdrant queued it, so a build that failed later never showed. The Qdrant client's
per-request timeout is now 30 seconds (it was the client library's 5-second default), because
a write's latency now includes the server applying it. No configuration change and no reindex.

## [0.3.0] - 2026-11-22

### Per-caller access control and an agent-memory tool group (#381)

**Nothing changes unless you opt in:** with no `mcp.policy` and no `memory` section the server
behaves as before (same seven tools, same credentials, full access for every credential that
gets in). The release is 0.3.0 because the two features below add configuration and a CLI
subcommand.

- **Per-principal access control.** `mcp.policy` names policies (`tools`, `read` and `write`
  directory prefixes, `admin`), `mcp.tokens` gives each static caller its own named secret, and
  `mcp.principals` maps OAuth callers (by scope, `client_id` or a claim). Once any policy exists
  the server is **default-deny**: a credential nothing maps to can do nothing (an OAuth token
  that matches no rule gets `403`), the single `bearer_token_env` token stays full access and
  counts as admin so an upgrade does not lock anyone out, and `/status*`, `/metrics` and
  `/admin/*` need an `admin: true` policy. A path outside a caller's `read` prefixes is treated
  as absent by search, enumeration, `get_document` (and its links and history),
  `changes_since`, `get_schema`, the web UI and the server instructions; every path a write
  touches must lie inside a `write` prefix. Config load refuses a write prefix outside the read
  prefixes, and a policy combined with `ui.api_auth: false` or `allow_unauthenticated`.
  `mcp.policy` and `mcp.principals` are live-reloadable; `mcp.tokens` needs a restart.
  A policy's `tools` allowlist also binds the matching `/api/*` web routes.
  Two exposures are accepted and documented: operator extension text is shown to every caller,
  and a commit subject in history can name a path outside reach when one commit touched several.
- **`mcp-md-wiki token mint --name N --policy P --out FILE`** writes a random secret to a new
  file (mode 0600, never overwritten) and prints the `mcp.tokens` entry, never the secret.
- **Memory tool group** (`memory.enabled`, default off, restart required):
  `memory_create` (with a duplicate check: `on_duplicate` `reject` by default, `supersede`,
  `keep_both`), `memory_search`, `memory_get`, `memory_update`, `memory_forget` (a soft delete)
  and `memory_recall` (a stable, size-bounded block of `confirmed` memories). Memories are
  ordinary markdown documents under `memory.root`, validated by a schema compiled into the
  binary; `update_schema` refuses that area and a `.schema.yaml` file under it is rejected. New
  memories start `proposed` and are used by recall only once confirmed. The three write tools
  need `mcp:write` under OAuth. The server reports `memory_contract_version` (in `get_schema`
  and `initialize`). `memory.duplicate_threshold` (0.85) is a starting value, not calibrated
  on memory text. See `docs/memory.md` and `docs/memory-contract.md`.
- **Client plugins** (`clients/hermes`, `clients/open-webui`): fail-open recall for Hermes and
  Open WebUI, tested with stubs only; not yet run against the real products.
- **Under the hood:** `src/mcp.rs` is split into `src/mcp/` (no behaviour change), and the
  near-duplicate query and neighbour ranking moved from `write.rs` into `similarity.rs`, shared
  with the contradiction job and the semantic-edge builder.

### Markdown is formatted automatically when a document is written

Every `.md` / `.markdown` document stored by `write_document` (create, edit, full replace,
batch, and a move that also changes the content) is now normalised in memory by
[rumdl](https://github.com/rvben/rumdl)'s auto-fixes before it is committed and
indexed: blank lines around headings and lists, trailing whitespace, list markers,
code-fence style and so on. **On by default.** A pure move is never reformatted, and a
document already in the knowledge base is only formatted the next time it is written (no
bulk rewrite happens on upgrade).

- **Policy.** The default is rumdl's `standard` flavor with only `MD013` (line length)
  switched off. A `title:` in the frontmatter counts as the document's H1 (rumdl's MD025), so
  a body `# Heading` below it is demoted to `##`; set `formatting.markdown.disable:
  [MD013, MD025]` for a corpus that wants both.
- **Configuration** (`formatting.markdown`, live-reloadable): `enabled` (default `true`),
  `flavor` (default `standard`), `disable` (default `[MD013]`) and `config_file`, a full
  `.rumdl.toml` relative to the knowledge-base root (no `..`) that replaces the other two and
  is read again on every write. A `disable` entry must be a rumdl rule id or alias
  (`MD013`, `line-length`); an unknown one fails config load. See `deploy/config.example.yaml`.
- **The first edit to a document that was not already formatted** commits the formatting
  changes for the whole file along with the edit, and the returned `diff` shows them.
- **The write result** says what happened: `formatted` lists the rumdl rule ids that changed
  the content, and `formatting_skipped` explains why formatting could not be applied. Both
  are omitted when formatting did nothing. The returned `diff` and `version` describe the
  stored (formatted) bytes.
- **It never blocks a write.** If rumdl fails, does not settle on one result, the configured
  `config_file` cannot be loaded, or formatting would change what the frontmatter says, the
  document is stored exactly as sent and `formatting_skipped` carries a short reason (no
  filesystem path).
- **Build:** adds `rumdl` 0.3.5 (library, pinned exactly, `default-features = false`) and
  about 55 transitive crates; it requires Rust 1.98 (see below). `serde-saphyr`'s `comments`
  feature is now on (rumdl enables it for the shared crate); `yaml.rs` sets
  `emit_comments: false`, so a long comment block in `config.yaml` still loads.

### Security: dependency refresh, and the Rust toolchain moves to 1.98

- **Dependencies:** `cargo update` clears the `openssl` (eight advisories, via
  `native-tls`), `quinn-udp` and `rustix` findings; `sqlx` 0.8 → 0.9 and `libsqlite3-sys`
  0.30 → 0.40 clear RUSTSEC-2026-0459 (bundled SQLite). No operator action: the state
  database file format is unchanged.
- **rmcp 1.8 → 3.11** (#382). Clears RUSTSEC-2026-0462; the ignore is gone from `deny.toml`
  and `.cargo/audit.toml`. No operator action and no change to the tools, their schemas or
  the `/mcp` wire behaviour this server relies on: the stateless, JSON-response transport and
  the 10 MB request ceiling are configured exactly as before (rmcp 3's own body limit, 4 MiB by
  default, is raised to match).
- **`chrono` → `jiff` for this crate's own date handling** (#383). Same accepted forms and
  the same stored values: an RFC 3339 `timestamp` still needs seconds and `Z` or a `±HH:MM`
  offset, a `date` is still `YYYY-MM-DD`, and the Qdrant datetime payload text is unchanged
  (so no refresh or reindex). `chrono` itself remains in the dependency tree through `rmcp`
  and `schemars`, so its RUSTSEC-2026-0543 ignore stays in `deny.toml`.
- **Build requirement:** the pinned toolchain is now **1.98.0** (`rust-toolchain.toml`,
  `rust-version` in `Cargo.toml`, the Dockerfile's `RUST_VERSION`), up from 1.89. CI and the
  image follow the pin automatically; a local checkout is switched by rustup. Nothing
  changes at runtime.

### The reconcile's mtime walk no longer blocks webhooks and writes

`build_git_mtimes` held the global git lock for the whole `git log` walk that derives each
document's last-commit time. On a large history that walk can take minutes (each chunk is
bounded by the 120 s git timeout), and the push webhook's pull waits on the same lock before
it replies, so the sender saw "awaiting headers" timeouts (Gitea's delivery to a changelog
server failed 416 times over two days) while writes queued behind the reindex. The lock is
now held only to read HEAD; the walk runs without it, pinned to that commit, and the
result is no longer re-read from the shared cache (a concurrent caller at another HEAD
could have swapped the cache's generation under it). No operator action and no reindex.

### Large corpora: the git-derived mtime lookup no longer times out (#386)

The reconcile's `git log` for each document's last-commit time passed every path as a
pathspec, and pathspec matching costs commits × paths. On a corpus of about 11.5k
single-file commits every chunk hit the 120 s timeout, so a first `index --full` spent
most of its time there and then fell back to clone-time mtime for every document.
`git_log_mtimes` now answers a list of more than 50 paths with one unscoped walk of the
history (about 4.5 s at that size) and keeps only the wanted paths; below that, pathspec
calls carry at most 50 paths each. The answers are the same, the walk passes
`--no-renames` so they no longer depend on a `diff.renames` setting, and a failed walk
still falls back to filesystem mtime. No operator action; the first reconcile after
upgrading gets accurate `mtime` where it had fallen back before, and a document's
`mtime` can change when it does.

### Documents with no body can be indexed from a frontmatter field (#386)

New `chunking.embedding_prefix_field` (default unset). A document whose body is empty or
blank produces no chunk, so it was skipped (`No chunks produced for: …`) and could not be
found, even when its meaning lives in frontmatter (`summary`, `nodes`, `tags`). Set the key
to a field name and `prepend_description` uses that field instead of `description` — a
string, or a list of strings joined with `,` — and a body-less document whose field has
text is indexed as one chunk of just that text. (A body that is only a heading already
produced a chunk; it is the blank body that did not.)

- **Unset changes nothing**, including the fingerprint: an upgrade re-embeds nothing, and a
  body-less document stays unindexed until the key is set.
- **Setting or changing it re-chunks and re-embeds every document** on the next reconcile
  (`reindex_scheduled`), since the text each chunk embeds changes — about 11.5k documents to
  pick up 2.1k body-less ones on the corpus that reported it.
- The create-path dedup query uses the same field. `prepend_description: false` turns the
  prefix and this chunk off.

### YAML library replaced: `serde_yaml_ng` → `serde-saphyr`, `gray_matter` 0.3

`unsafe-libyaml` (RUSTSEC-2024-0449, unmaintained) is out of the dependency tree: every
read and write of YAML text now goes through the new `yaml` module on `serde-saphyr`
(pinned exactly; the same library and version the rumdl markdown formatter uses), and
frontmatter splitting uses `gray_matter` 0.3 (`yaml-rust2`, no C). No operator action and no
reindex. What can be seen from outside:

- **Quoting in written YAML.** A string that would read back as another type is now
  written with **double** quotes (`"123"`, `"yes"`, `"2026-01-02"`) where it was single-quoted
  before, and a mapping key such as `n` or `yes` is quoted. The written text reads back to
  the same value. A document's frontmatter entries are only re-rendered when that entry is
  edited, so existing single-quoted entries are left alone until then; a `.schema.yaml`
  rewritten by `update_schema` is normalised the first time it is rewritten. Multi-line
  strings are still literal blocks and long lines are still not folded.
- **Config and schema error messages** keep the line and column but no longer name the key
  path (`search.granularities: unknown variant …` is now `unknown variant … at line 2, column
  26`), and the "expected one of" list is no longer backtick-quoted.
- **Stricter in two places.** A bare null where a `String` is expected (`name:` with no
  value) is now an error instead of the empty string; a typed boolean accepts only
  `true`/`false` in any of the YAML 1.2 spellings (`yes`/`no`/`on` were already rejected).
- **Frontmatter `True`/`TRUE`/`False`/`FALSE`** now read as booleans (YAML 1.2), where they
  were strings. A document that uses them is re-projected the next time it is indexed.

### FULL RE-EMBED on the first reconcile after upgrading: typed, namespaced Qdrant payload (#350)

**Coordinate the release with the owner.** This release changes what every Qdrant
point carries, and bumps `ingest::CHUNKER_VERSION` (2 → 3) to rewrite them: every
file's chunking fingerprint goes stale, so **the first reconcile after the new
version starts (startup, the periodic sweep, or `/admin/reload`) re-chunks and
re-embeds the whole corpus** — one embedding call per chunk of every document,
with the time and embedding-endpoint cost of a full `index --full` (but without
dropping the collection). No operator step is needed to start it. While it runs:

- points still in the old shape match **no** frontmatter filter (query-mode
  `filters`, and the CLI/web `domain`/`type`/`tags` filters, now address `fm.*`
  keys), so filtered search results are **incomplete until the re-embed finishes**;
  unfiltered search, `get_document` and enumeration mode (`search` without a
  `query`, which reads SQLite) are unaffected. The sticky `stale_chunking` latch
  behind `IndexStatus::is_bulk_indexing` is set by the reconcile scan and stays set
  through retries until a run completes, so `section` and `heading_prefix` results
  carry the "results may be incomplete" note for the whole transition;
- result titles, `type` and `tags` still render for old-shape points: a payload
  with no `fm` key is read at its top level (`qdrant::frontmatter_value`);
- `/status` shows the run's progress (`chunks_total`, `phase`).

Rolling back to an older binary afterwards would face the opposite mismatch and
re-embed again (its `CHUNKER_VERSION` differs too).

- **Payload shape.** Frontmatter moves from the top level of each point's payload
  into one `fm` object, with its own structure (`fm.planning.prep_minutes`,
  `fm.npcs[].role`); `title` and `description` live there too. The built-in keys —
  `file_path`, `mtime`, `chunk_index`, `text`, `text_body_offset`, `line_start`,
  `line_end`, `path_ancestors`, the heading/section keys — stay at the top level, so
  a frontmatter key can no longer collide with one.
- **Typed values.** A declared field's value is written as its type: `integer` as an
  integer (an integral `3.0`, which validation accepts, as `3`, so it matches an
  integer filter), `number` as the number written, `text`/`enum` as a string, `boolean` as is,
  `date`/`timestamp` as RFC 3339 UTC text (`2024-01-02` → `2024-01-02T00:00:00Z`,
  offsets normalized to `Z`). Undeclared fields are written as they are. Dates are
  parsed by the same function as the metadata index's epoch seconds, so both search
  modes place a date at the same instant.
- **Datetime indexes and ranges with a query.** `date`/`timestamp` fields declared
  `indexed` get a Qdrant datetime index (was keyword), and a range on them works
  with a `query` (`{"published": {"gte": "2024-01-01"}}`, date-only bounds at
  midnight UTC, compared at microsecond precision), lifting #349's refusal. Equality
  on such a field matches the instant (enumeration mode compares the text as
  written, so a timestamp spelled with another offset for the same instant matches
  only in query mode).
- **Correlated list filters with a query.** `{"npcs[]": {...}}` runs as a Qdrant
  nested filter, every condition within one element, lifting #349's refusal. List
  sub-fields declared `indexed: true` (`npcs[].role`) get payload indexes
  (`fm.npcs[].role`), which a query-mode filter on them — plain or correlated —
  needs; a `list` with typed `items` is indexed as the item type.
- **Payload indexes are reconciled on every startup and indexing run.** One whose
  kind no longer matches the declared type is deleted and recreated, a missing one is
  created, and the unprefixed index an older version left on a declared field's name
  (`tags`) is dropped — no more "delete the payload index and reindex" after a type
  change. **`/status` and `/metrics` now name indexes by payload key**: `fm.tags`,
  `fm.planning.prep_minutes` (`file_path`, `mtime`, `path_ancestors`, `text` and the
  heading keys unchanged); update dashboards or alerts on
  `kb_payload_index_ok{field=...}`.
- A schema `type` change that writes values differently (`text` → `integer`) now
  refreshes the payload in place through #351's path (no re-embed); one that does
  not (`text` → `enum`) changes nothing in Qdrant.
- The reserved-name lint for top-level schema fields (`file_path`, `text`, …, `fm`)
  stays, reworded: frontmatter no longer collides with those keys, but a `file_path`
  filter always means the document's path.

### Breaking: `domain` derivation and the root-edit guard are opt-in (#345)

**Upgrade action required right after deploying.** Two policies that were
hard-coded for one knowledge base now come from two new root-only blocks in the root
`.schema.yaml`, and both are **absent by default**: no `derived:` block means no
field is derived (`domain` included), and no `root_edit:` block means `update_schema`
edits to the root need no acknowledgement. A knowledge base that relies on either
must add, to its root `.schema.yaml`, **as soon as the new version is running —
never before**: an older binary rejects the unknown `derived:`/`root_edit:` keys,
so a commit that lands first makes the running old server refuse the schema
rebuild (and fail to start if it restarts). Commit:

```yaml
derived:
  domain: { from: path_segment, index: 0 }
root_edit:
  require_ack: true
  policy_doc: meta/schema-tag-policy.md   # the owner KB's policy document
```

Until the blocks are committed, `domain` derivation and the root-edit guard
**silently stop**. The gap is harmless to the existing index — without a `derived:`
block every fingerprint is unchanged, so nothing is reindexed — but a document
written or reindexed in the gap is stored without `domain` (or with whatever it
authors) until the block lands and reprocesses it, and root schema edits go through
unacknowledged meanwhile. Keep the gap short. A deployment with no root
`.schema.yaml` (rules only in `config.yaml`'s `frontmatter` block) derives
nothing; add a root schema file to keep deriving.

- **`derived:`** maps a field name to `{from: path_segment, index: n}`: the
  document's `n`-th directory (0 = the top-level folder; the file name never counts),
  so other corpora can derive other fields (`campaign: {from: path_segment, index:
  1}`) or none. A document with no such directory gets no value. Everything that
  used to be special-cased for `domain` now follows the configured names: the value
  is written to the Qdrant payload and the metadata index, overriding an authored
  one; a write that authors a derived field is refused (`rule: "derived"`, now
  worded "`<field>` is set from the document's folder; remove it from the
  frontmatter"); a schema `required`/`default` on it is ignored; `get_schema` never
  lists it; `search` accepts it as a filter and leaves it out of a row's
  `frontmatter` unless named in `fields`. Invalid entries (another `from`, an `index`
  over 32, a name that is not a plain top-level field name of up to 64 characters,
  a reserved name such as `file_path` or `title`, more than 16 fields, a field named
  twice) make the file invalid.
- **`root_edit:`** `{require_ack: true}` refuses a root `add_values`/`set_field`/
  `remove_field` without `acknowledge_root_change: true` (`dry_run` and
  `remove_values` stay exempt). The refusal names `policy_doc` only when set and no
  longer carries this KB's wording ("tag vocabulary is identity-only").
- Both blocks take effect only in the root schema and are inherited by every
  directory; in any other schema file they are ignored with a lint warning.
  `update_schema` cannot write them but preserves them when it rewrites the root
  file.
- **Reindex:** `derived` is part of the schema fingerprint (only when non-empty, so
  every existing schema hashes exactly as before and the upgrade alone reindexes
  nothing). Adding the `derived:` block above therefore changes every document's
  fingerprint, and the next reconcile reprocesses the whole corpus, as does any
  later change to the block — since #351 (below) by refreshing each document's
  metadata and Qdrant payload in place, not by re-chunking or re-embedding it.
  Adding, changing or removing `root_edit:` reindexes nothing.
- The server instructions still say nothing about derived fields; the write-time
  refusal is what tells a model.

### Explicit cascade semantics and batched `update_schema` ops (#348)

**Deploy order:** the new schema keys `removed` and `exclude_values` (like `items`
from #346) are unknown to older servers, whose schema files are
`deny_unknown_fields`: an older server refuses the whole schema over one. Deploy
this version before any `.schema.yaml` uses them, and if you roll back afterwards,
take them out of the knowledge base first — otherwise the older server refuses the
schema rebuild and fails to start.

- **`removed: true`** in a directory's schema deletes an inherited field, with
  everything nested under it, from that directory and every directory below it; a
  deeper directory may declare it again from scratch. It works at any depth
  (`planning.effort`, `npcs[]`). A removing declaration may carry no other key (the
  file is invalid otherwise).
- **`exclude_values: [...]`** takes inherited values out of a field's set in that
  directory: applied after the declaration's own `values` (and its `$values`
  splice), so a value in both is excluded. `$`-prefixed entries make the file
  invalid.
- **Same-kind type changes.** A directory may retype an inherited field within one
  kind (`text`/`enum`/`date`/`timestamp`; `integer`/`number`); a change to another
  kind (scalar ↔ `list`/`object`, `list` ↔ `object`, to or from `boolean`) is now a
  **lint warning**, not yet an error — logged and returned in `update_schema`'s
  `warnings`, never a refusal. Also warned: `removed: true` on a field nothing above
  declares, `exclude_values` naming a value the field does not have there (or on a
  field with no value set — such a declaration also declares no field), a value in
  both `values` and `exclude_values`, and `values`/`exclude_values` that no longer
  permit the default the field inherits (documents omitting it would be given an
  invalid value).
- **`update_schema` takes `ops`**: a list of `{operation, field, values?,
  definition?}` applied in order and **atomically** — validated once on the result
  and written as **one commit**, or not at all if any op fails (the error names it:
  `ops[2] (remove_field 'x'): …`); at most 50 per call. `operation` is a closed enum
  (`add_values`, `remove_values`, `set_field`, `patch_field`, `remove_field`). The
  root-edit guard applies when any op in the batch needs it. A multi-op `dry_run`
  returns `ops: [{operation, field, summary, definition?}]` and one combined
  `would_invalidate`; a single op keeps the old `field`/`definition` shape.
- **Deprecated:** the flat `operation`/`field`/`values`/`definition` parameters.
  They still work for this release, as a one-op batch with the same result and
  response shape, and will be removed in the next; passing them together with `ops`
  is refused. The new `patch_field` is only available through `ops` (the flat
  `definition` cannot carry its `null`s). No parameter is marked required in the
  advertised schema any more.
- `add_values`, `remove_values` and `patch_field` on a field the directory itself
  removes (`removed: true`) are refused; re-declare it with `set_field` first.
- **`patch_field`** changes only the keys it is given (nested `fields` merge per
  child, `items` likewise; any other key replaces), `null` for a key drops the
  directory's own setting so it is inherited again — or, for a client that enforces
  the advertised schema (which carries no `null` arms), the op's `reinherit` array
  names those keys (`"reinherit": ["required"]`) — and the written declaration is
  minimized against the inherited one — attributes equal to what it inherits are
  not written, and a declaration left saying nothing is removed.
- **`remove_values` of an inherited value** now writes `exclude_values` in the
  directory instead of failing with "not declared in this scope" / "has no value
  list"; `add_values` of an excluded value drops the exclusion.
- **`get_schema` `compact: true`** (opt-in; the default output is unchanged) names
  each declaring directory once, in a top-level `declared_in` map of directory →
  field names, instead of on every field.
- **Reindex:** none on upgrade. The new keys change the schema fingerprint only
  through what they remove or exclude, and only for the directories that use them,
  so a knowledge base that does not use them hashes exactly as before.

### Schema edits no longer re-embed (#351)

- A schema edit used to re-chunk and re-embed every document it governs, although
  chunk text does not depend on the schema. Now a document whose bytes and chunking
  settings are unchanged is **revalidated** (an invalid one is still dropped from the
  index in non-strict mode, and a strict-mode rejection still keeps its last good
  version), its metadata index row and links are rewritten, and — only when the
  edit changed what goes into its Qdrant payload, i.e. a field `default` or the root
  `derived:` block — its payload is updated **in place** (with #350, one write
  replacing the `fm` object, which drops a key the edit removed; chunk text, line
  ranges and heading keys are untouched). No embedding call, no point upsert.
- **Exception:** with `chunking.prepend_description` on (the default), a document's
  `description` is prepended to every chunk's embedded text, and a schema `default`
  for `description` can change it. A document whose prepended description a schema
  edit changes (the default added, changed or removed while the document has no
  `description` of its own) is still re-chunked and re-embedded; one with its own
  `description` is not. A document with no stored metadata row is re-embedded too.
- New `indexed_files.payload_hash` column (added automatically) tracks the
  payload-shaping part of the schema next to `schema_hash`, which keeps its meaning.
  `/status`, `/metrics` and the run summary gain a `refreshed` count.
- A schema edit no longer lights the "results may be incomplete" note on `section`
  and `heading_prefix` results: the chunks those come from are unchanged.
- **Reindex:** the new column forces nothing by itself — existing rows get an
  empty `payload_hash`, read as "current" while `schema_hash` matches. **This
  release re-embeds the whole corpus anyway**, because #350 bumps
  `CHUNKER_VERSION` (see the top of this section); that re-embed writes every row's
  `payload_hash`, so later schema edits refresh payloads in place without
  re-embedding.
- Since #350 (same release) the frontmatter is one `fm` payload key, which the
  refresh sets as a whole, so a frontmatter key named like a heading/section payload
  key (`section_key`, …) no longer meets the chunk's own key in either mode.

### Schema-driven metadata projection and correlated list filters (#349)

- **First start after upgrading rebuilds `document_fields` automatically.** The
  table gains an `elem` column in its primary key, which SQLite cannot add in place,
  so opening an older database drops the table; the server (and every `index` run)
  then reprojects every document from the stored `documents.frontmatter` before
  serving or indexing. **Reproject only: no markdown is re-read, nothing is
  embedded, and Qdrant is not touched.** The projection version is kept in SQLite's
  `PRAGMA user_version` and recorded only once a reproject completes with no
  failed document, so an interrupted one simply reruns. A future change to the
  projection rules bumps `state::PROJECTION_VERSION` and is caught up the same way.
  `reproject-fields` now reads each document under its governing schema (it builds
  the schema tree, refusing to run on an invalid schema file like `validate`).
  Run against an old database first, a CLI command that does not reproject
  (`status`, `lint`, `validate`) still rebuilds the table on open, leaving the
  projection empty — enumeration filters match nothing, `/status` breakdowns are
  blank — until the next `serve`, `index` or `reproject-fields`. An automatic
  reproject that fails is retried once per process, then left to the next start
  or a `reproject-fields`.
- Date and timestamp ranges work with a `query` too (#350, same release). A range
  on a field every scope declares `text`, `enum`, `list` of non-numbers or `object`
  is refused in both modes, naming the type, instead of silently matching nothing.
- **Lists of objects are filterable.** `npcs: [{role: guard, level: 3}]` projects
  as `npcs[].role`/`npcs[].level` rows keyed by element, in enumeration mode
  (`search` without `query`, `/api/enumerate`): `{"npcs[].role": "guard"}` matches
  any element, and the new **correlated list filter**
  `{"npcs[]": {"role": "guard", "level": {"gte": 3}}}` requires every condition to
  hold within **one** element. Its conditions are any ordinary filter form (one
  level only, at most 20 row tests, each `all_of` value counting as one). With a
  `query` it runs as a Qdrant nested filter (#350, same release). Unknown
  sub-fields and values outside a sub-field's closed set are refused with the
  options listed, like any other filter. Previously a list holding objects was
  skipped entirely.
- **Projection depth is 16 path steps** (was 4), the same limit `update_schema`
  allows a schema to declare, so a declared field is always filterable. Deeper
  values are still skipped with a warning; the 2000-row cap per document stays.
- **Behavior change: a declared field's type now decides its `value_num`.** A field
  declared `text` or `enum` that holds a number (`code: 42`) no longer gets a
  numeric value, so a range filter (`gte`/`lte`/…) on it now matches nothing;
  equality is unchanged. `integer`/`number` store the number, `boolean` 1/0, and an
  undeclared field keeps the old JSON-type guess. Declare the field `integer` or
  `number` if range filters on it are wanted.
- **Dates are comparable.** `date` and `timestamp` fields store seconds since the
  Unix epoch (UTC; a date is its midnight UTC, a timestamp is normalized from its
  offset), and a range bound may be given as a date or RFC 3339 timestamp string:
  `{"published": {"gte": "2024-01-01"}}` — in query mode too, on a datetime index
  (#350).
- `/status` and `/metrics` field breakdowns leave out `[]` fields; `get_schema`'s
  `other_fields_in_use` lists an undeclared `npcs[].x` like any other undeclared
  field and no longer lists a declared one.

### Security

- **Symlinks and `.git` paths are refused on write and read, and skipped by
  incremental indexing.** A path with a `.git` component (any case) or a symlink
  anywhere along it, leaf included, is refused by `write_document`, `delete_document`
  and directory moves (`write::resolve_safe_write_path`) and by `get_document` and
  `GET /api/doc` (`retrieval::resolve_within_data`), whatever `indexing.include`
  says. Before, a leaf symlink to a file inside the KB (`x.md -> .git/config`) passed
  the write check and the write landed in its target, and a broad include such as
  `**/*` made `.git/config` readable. A path the webhook, `POST /admin/sync` or a
  write's rebase hands the indexer is now checked the same way
  (`ingest::inspect_kb_path`, the one shared definition): a symlink (or a path under
  a symlinked directory, or a `.git` path) is treated as deleted and its index row
  purged, never read — before, a pushed `leak.md -> /proc/self/environ` was embedded
  and served from `search`. The full reconcile walk already skipped symlinks; a
  previously indexed file that became one is now purged on the next reconcile.
  Behavior change: a symlinked document or directory that used to be readable or
  writable through the link is refused; replace the link with the real file.
- **An absolute path no longer probes the host filesystem.** `get_document` and
  `/api/doc/{*path}` used to try an absolute path literally on the host first, so the
  error told a caller whether a file existed outside the KB. A leading `/` now always
  means the KB root, as it already did for the write tools.
- **The web UI's `/api/*` routes check `Host` and `Origin`.** With
  `mcp.allowed_hosts` set, a request whose `Host` is not listed is refused with `403`
  (matched the way `/mcp` matches it), closing DNS rebinding against the UI API, which
  had no Host check before. A `POST`/`PUT`/`PATCH`/`DELETE` carrying an `Origin` must
  come from the request's own host (host-only comparison) or a listed host; a request
  without `Origin` passes. `mcp.allowed_hosts` is still restart-required; its docs now
  say it guards the UI API too. Behavior change: with `mcp.allowed_hosts` set, a
  browser or script reaching the UI under a hostname not in the list now gets `403`
  on `/api/*` — add that hostname.
- **UI responses carry browser hardening headers.** `/`, `/assets/*` and `/api/*`
  send a `Content-Security-Policy` (`script-src 'self'`, `frame-ancestors 'none'`,
  `base-uri 'none'`, `object-src 'none'`; inline styles and external images stay
  allowed for rendered markdown), `X-Content-Type-Options: nosniff`,
  `Referrer-Policy: no-referrer` and `X-Frame-Options: DENY`. `/mcp`, `/health` and
  `/metrics` are unchanged.
- **Startup warning when the UI write API is unauthenticated.** With `ui.api_auth`
  off and `mcp.allowed_hosts` unset, `serve` warns that `/api/*`, writes included, is
  unauthenticated and has no `Host` check, so a DNS-rebinding page can reach it from a
  browser that can reach the port; the remedies are an authenticating proxy or
  `ui.api_auth: true`, and setting `mcp.allowed_hosts`. With `mcp.allowed_hosts` set,
  the same fact is logged at `info`.
- **Compose files publish port 8001 on loopback by default.** `docker-compose.yml`
  and `deploy/templates/compose-*.yml` now map
  `"${MCP_BIND:-127.0.0.1}:${MCP_PORT:-8001}:8001"` (`MCP_BIND` and `MCP_PORT` are
  documented in `deploy/.env.example`). A Traefik on the same Docker network reaches
  the container port directly and is unaffected. Behavior change: agents or devices
  on other hosts connecting directly to `:8001` must set `MCP_BIND=0.0.0.0`.
  `deploy/templates/traefik-labels.yml` now warns that without an auth middleware
  the UI write API is open, and carries a commented-out forward-auth (Authentik
  outpost) example applied to the UI router only, with `/mcp` and the other
  self-authenticating routes on a separate router.

### Added

- **Corpus health checks** (#354, milestone 2). `mcp-md-wiki lint` gains `orphans`,
  `stale`, `oversize` and `tags` next to `dead-links`, driven by a new `lint:` config
  section (per-check switches, `orphan_entry_points`, `stale_after_days` /
  `draft_stale_after_days` / `stale_field`, `max_lines` / `max_bytes`, `tags_field`;
  all live-reloadable, defaults in `deploy/config.example.yaml`), and the same report
  is served at `GET /status/lint?check=&limit=` (behind the `/status` auth; 503 before
  the first index) for an external scheduler to poll. Severities are fixed: dead links
  and tags outside a declared enum are `error`, orphans / stale / oversize are
  `warning`, singleton tags are `info`. Read-only over the state DB, the schema tree
  and (oversize only) every indexed file larger than `lint.max_lines` bytes, read from disk; no reindex, no schema or state change.
  **Behavior change:** `lint` with no `--check` now runs every check `lint:` enables
  (all five by default) instead of dead links only, `--check` is repeatable, and
  `--json` prints a new envelope (`{"checks": [{check, severity, count, findings,
  ...}]}`) rather than the old dead-link document list; `--limit` now caps findings
  per check. The exit code is unchanged (0 unless there is no state DB), and
  `GET /status/links` is unchanged.
- **Report-only contradiction detection** (#355). New `mcp-md-wiki contradictions`
  subcommand (`--json`, `--no-judge`, `--list`) and `GET /status/contradictions?limit=`
  (behind the `/status` auth; 503 before the first index), driven by a new
  `contradictions:` config section. For each document whose content changed since
  it was last analysed, a run finds its nearest neighbours from the vector already
  stored for its first chunk (no embedding calls; a conflict confined to a later
  section can be missed), keeps those scoring at least `min_similarity` (at most
  `top_k` per document) and — only when a judge is configured — has an LLM decide
  whether each pair conflicts; otherwise pairs are stored as `candidate`. Findings
  go to the state DB; **no document is modified** and no schema field is written
  (`contested` / `contradictions` / `confidence` metadata fields are deferred). A
  pair is evaluated once per version of its two documents, `max_pairs_per_run` caps a
  run (the rest carries over) and a failed judge call is stored with its `error` and
  retried. `contradictions.enabled` (default `false`) runs the same pass every
  `interval_secs` (default 86400) inside `serve`, the first run five minutes after
  startup, waiting up to five minutes for an in-flight indexing run to end before
  skipping to the next interval; `enabled`, `interval_secs`, `top_k`, `min_similarity` and
  `max_pairs_per_run` are live-reloadable, the judge settings need a restart. The
  judge is **off by default** and no model is chosen for you: `judge: true` needs
  `CONTRADICTIONS_JUDGE_MODEL`, `CONTRADICTIONS_JUDGE_BASE_URL` (required for
  `judge_provider: openai`, optional for `anthropic`) and, for `anthropic`, an API key
  from `judge_api_key_env`. **With `judge_provider: anthropic` the text of judged
  documents is sent to Anthropic's API**; `openai` pointed at a self-hosted
  OpenAI-compatible server keeps everything local. Upgrade: two additive tables
  (`contradiction_docs`, `contradiction_pairs`) are created on open; no reindex, no
  re-embed, nothing to do unless you turn the job on.
- **Schema list element definitions (`items`) and one path grammar** (#346). A
  `.schema.yaml` field (and `update_schema`'s `set_field` `definition`) accepts
  `items:`, the definition of each element of a list — a scalar, or an `object` with
  its own `fields:`; a typeless field with `items` is a `list`. Field paths, as
  schema keys and as `update_schema`'s `field`, follow one grammar: `a.b`, `a[]` (a
  list's elements), `a[].b` (a field of each element); `[]` steps count toward the
  16-step depth cap. Item definitions cascade per attribute like any other field and
  are shown by `get_schema` under the list field's `items`, and are enforced on every
  element (#347, under Changed), but are **not indexed or filterable yet**. Internally the resolved schema is now
  a tree with per-attribute provenance and one per-type table (`FieldKind`) shared by
  validation, Qdrant index kinds, range-filter support and type names; for every
  schema that does not use `items` the result is unchanged, including its
  fingerprint, so **upgrading triggers no revalidation and no reindex** (a golden test
  pins the fingerprint). Two narrow edge cases now read differently: a schema key
  ending in `[]` (`tags[]:`) or containing `[].` used to declare a literal field of
  that name and now addresses list elements (a `tags[]:` key alone also declares
  `tags` as a `list`), and `items:` is a new key, so a schema file that
  uses it is rejected as invalid by an older binary — roll back only after removing
  it.
- **Schema lint warnings** (#347). A schema definition that loads but is probably a
  mistake is now reported, never refused: a `default` that fails the field's own
  `type` or `values`, `values` on an `object` or `boolean` field, and a top-level
  field named like a key the search index writes itself (`file_path`, `mtime`,
  `chunk_index`, `text`, `text_body_offset`, `line_start`, `line_end`,
  `path_ancestors`, the `heading_*`/`section_*` keys, and `fm`, reserved for the
  frontmatter namespace), and any `default` under a list's `items` (defaults are
  never applied to list elements, so it does nothing). The server logs each one at
  `warn`, naming the scope: every finding once at startup and in `mcp-md-wiki
  validate`, and afterwards only findings a schema rebuild newly introduces (indexing
  runs never log them). `update_schema` returns them in a new `warnings` array (dry
  run included; omitted when empty; capped at 20). Nothing that loaded before stops
  loading.

### Changed

- **Frontmatter validation now walks nested and list structure** (#347). Behavior
  changes, applying to writes, `update_schema`'s casualty check, `validate` and
  index-time validation alike:
  - **Stricter:** a list's elements are checked against its `items` (type, `values`,
    and an object element's own `required`/`open`/children), with errors at indexed
    paths such as `npcs[2].name`; `open: false` is enforced on every object at any
    depth, inside list elements included (and on an `open: false` field with no
    declared type whose value is an object). A `null` list element is now a
    `type_mismatch` against a typed `items`. A document accepted before can now be
    refused on its next write.
  - **Looser:** a required nested field is required only when its parent is present.
    With `planning.effort` required, a document with no `planning` (or
    `planning: null`) used to fail and now passes; `planning: {}` still fails.
    Required top-level fields are unaffected. A nested `default` still creates its
    parent object, so in a scope that defaults one child of `planning`, `planning`'s
    other required children still apply to every document. A closed object no
    longer rejects a key that only a deeper declared path passes through (`a` closed
    with `a.b.c` declared now accepts `a: {b: {c: …}}`).
  - **Looser:** `type: integer` accepts a whole number written as a decimal (`3.0`);
    `3.5` is still refused.
  - Defaults are never applied inside list elements.
  - A document's schema errors are capped at 100; past that, one final
    `rule: "too_many_errors"` entry (field `<more>`) counts the rest.

  **Upgrade:** the schema fingerprint is unchanged, so upgrading re-validates and
  re-embeds nothing. Existing documents are not re-checked against the stricter
  rules until they are next reindexed — a git push that touches them, a change to
  their governing schema, `index --full`, or a future chunker-version bump. **With
  the default `validation.strict: false`, a document that now fails (a bad list
  element, say) is purged from the index at that point and stays out of search until
  it is fixed**; with `validation.strict: true` the index keeps its last good version
  and lists it as rejected. Run `mcp-md-wiki validate` after upgrading to find such
  documents ahead of time.

### Fixed

- **Moving or archiving a document keeps link anchors and titles.** The link
  rewrite behind a document move, a directory move and `archive` with
  `archive_links: repoint` replaced a link's whole target with the new bare path, so
  `[x](guide.md#install "Title")` became `[x](../guide.md)` and `[[guide#Setup]]`
  lost its anchor — for every link in a moved document, even on a rename within one
  directory. Only the path portion is replaced now (`ingest::LinkOccurrence::path_span`);
  a `#fragment`, a `"title"` and a wiki `|alias` stay as written, for inline,
  wiki-style, reference-definition and autolink syntax. Links without a fragment or
  title are rewritten exactly as before. Links already rewritten by an earlier move
  are not repaired.
- **A timed-out git command no longer keeps running.** A fetch, push or other git
  subprocess that hit the 120-second limit was abandoned but left running after the
  git lock was released, so it could overwrite `FETCH_HEAD` or hold
  `.git/index.lock` against the next write or webhook. It is now killed and reaped
  before the lock is released (`git::run_bounded`). A rebase that times out during a
  write's sync is also aborted, instead of leaving the clone mid-rebase until the
  next restart.
- **Webhooks and `POST /admin/sync` pull again after a failed push.** When a write's
  push failed (the remote unreachable, say) the commit stayed local; once the remote
  moved on, every pull's fast-forward failed until some write happened to run, so
  remote pushes were neither pulled nor indexed. A pull that cannot fast-forward now
  rebases the unpushed commits onto the remote (one that conflicts is saved under
  `refs/mcp-md-wiki/unsynced/<sha>` and the clone reset to the remote tip), the same
  sync a write runs first. The commits are still pushed by the next write.
- **Files a write's rebase pulled in are indexed when its push then fails.** The
  changes other commits brought in during a write's rebase were marked for
  reindexing only when the push succeeded; after a failed push they waited for the
  periodic reconcile. `CommitSyncError::PostCommit` now carries them and every write
  path marks them dirty.
- **An interrupted clone is reported at startup.** A `.git` left by a clone that
  was killed part-way was accepted as a repository, and every later fetch and
  rebase failed. Startup now refuses a `.git` that git cannot open, or one with no
  commit while the remote branch has commits, with an error naming the data
  directory. Nothing is deleted: move the directory aside and restart to clone
  again. An empty repository whose remote is empty (or unreachable) still starts,
  as does one whose remote has only a branch ending in the configured name
  (`feature/main` for `main`). Once the check has reached a verdict the
  repository is not checked again in that process (one that could not ask the
  remote is retried), so a hanging remote no longer holds the git lock on each
  indexing run. A
  clone that fails or times out into a data directory that was empty beforehand now
  removes what it left there (the directory itself stays), so the next start clones
  again instead of refusing a partial `.git`; a non-empty directory is never touched.
- **A document that becomes empty or invalid stops being served.** An indexed
  document edited down to frontmatter only (no chunks), or one that fails
  validation with `validation.strict: false`, kept its old chunks, metadata row and
  links in the index indefinitely, and the reconcile re-read it on every sweep;
  only `index --full` dropped it. Both are now purged like a deleted file. An empty
  document keeps a zero-chunk state row, so the reconcile skips it until it
  changes; an invalid one keeps none, so the next sweep re-validates it. This
  includes a schema or `frontmatter` config change (with `validation.strict: false`,
  the default): documents it makes invalid — a newly required field, say — drop out
  of search on the next reconcile until the schema or the documents are fixed, and
  fixing them re-indexes them on the next sweep. A failing, timed-out or unrunnable
  `validation.lint_command` describes the tooling rather than the document, so when
  the lint failure is the only error it purges nothing: a lint outage cannot empty
  the index. A document with schema or frontmatter errors is invalid, and purged,
  whether or not lint also failed. A strict-mode rejection is unchanged: the
  last good version stays served and
  `/status` lists the rejection. No reindex needed: an affected document's state
  row never matched its content, so the first reconcile after upgrading cleans it
  up.
- **A frontmatter patch no longer duplicates the frontmatter.** A document whose
  `---` delimiter line had trailing whitespace was read as having no frontmatter
  by the write path (the indexer's parser accepts it), so `frontmatter_patch`, and
  the `status: archived` step of `archive`, prepended a second block and left the
  old one in the body. Both now share one delimiter rule
  (`heading::is_frontmatter_delimiter_line`). Documents already affected are not
  repaired.
- **A failed move leaves no partial destination.** A single-document move whose
  destination write failed part-way (a full disk, say) left the truncated file
  behind, so every retry failed with "already exists" and the reconcile indexed the
  truncated copy. The partial destination is removed again, as a create's is; the
  source is untouched.
- **`index --full` clears the link graph.** `StateDb::clear` emptied
  `indexed_files` and the metadata index but not `document_links`, so a document
  removed while no reconcile ran kept appearing as a `links_in` source after a full
  reindex. All index tables are cleared now; run `index --full` once to drop
  phantom links already there.
- **Reload reports the embedding batching settings as applied.**
  `embedding.batch_size` and `embedding.batch_concurrency` were reported as
  `restart_required`, but only indexing uses them and each indexing run builds its
  embedding client from the live config, so they apply to the next run.
  `embedding.request_timeout_secs` is reported twice: `applied` for indexing,
  `restart_required` for the search and write-dedup client built at startup.

## [0.2.2] - 2026-11-03

### Added

- **`changes_since` MCP tool (the seventh) and `GET /api/changes`** (#358). Read-only,
  corpus-wide listing of the documents that changed since a commit id (the `head` a
  previous call returned) or a timestamp: `path`, net `status` (`added`, `modified`,
  `deleted`, `renamed`, with `old_path`), the last change's `date`, `author`,
  `subject` and `operation` (the REST route also carries its `commit`; the MCP result
  has no revision id beyond the opaque `head`). Parameters `since`, `path_prefix`, `limit` (default 50,
  max 200) and `cursor`. Like `get_document`'s `history` (#257), a deliberate exception
  to "nothing git-related reaches a tool caller". `mcp.disabled_tools` /
  `mcp.enabled_tools` accept the new name.
- **Archive flow and `unlink_inbound`** (#357). `write_document` takes `archive: true`
  (and `archive_links: repoint|unlink`): one commit moves the document under
  `write.archive_prefix`, sets `status: archived` when the destination schema's
  `status` field allows it (otherwise the result carries `status_note`), and rewrites
  inbound links. `delete_document` takes `unlink_inbound`, which unlinks referencing
  documents in the same commit instead of reporting `referencing_paths`. New config
  `write.archive_prefix` (default `_archive`; must not be excluded by
  `indexing.exclude`) and `write.archive_links` (default `repoint`), both applied on
  reload. Known limitation: `repoint` drops a markdown link's `"title"` suffix, as a
  move already did.
- **Related documents on create** (#356). A `write_document` create returns
  `related: [{path, score}]` (nearest first) from the same query as the duplicate
  check. New `write.related_min_score` (default 0.50) and `write.related_limit`
  (default 5, `0` turns it off, max 20), applied on reload, and overridable per
  directory in the `.schema.yaml` `dedup:` block; `get_schema` reports the override.
- **`mcp:write` scope for write tools** (#360). With `mcp.oauth` configured,
  `write_document`, `delete_document` and `update_schema` require the `mcp:write` scope
  (403 `insufficient_scope`, `WWW-Authenticate` naming it); read tools need only the
  configured required scope. Static bearer tokens keep full access; static-only and
  unauthenticated deployments are unaffected. The scope name is fixed. A startup
  warning fires when `mcp.oauth.scopes_supported` omits `mcp:write`.
- **`ui.api_auth`** (#297, default `false`, `restart_required`): puts the same auth
  layer as `/mcp` in front of the web UI's `/api/*` routes (not `/` or `/assets/*`).
- **`GET /api/enumerate`; `GET /api/search` parity** (#295, #296). `/api/enumerate`
  is the REST face of `search` without a query (`filters`, `path_prefix`, `limit`
  default 100 / 1-1000, `offset`; `{total, has_more, documents}`). `/api/search` gains
  `granularity` (`chunk`/`section`/`document`), `filters`, `path_prefix` and repeatable
  `heading_prefix`; chunk rows carry `text_truncated` (always `false` here).
- **`embedding.query_prefix` / `embedding.document_prefix`** (#306, default empty,
  YAML-only, `restart_required`) for asymmetric embedding models. The document prefix
  applies to chunk text and the write dedup gate.
- **On-demand sync** (#300). `POST /admin/sync` (same auth as `/admin/reload`) and the
  `mcp-md-wiki git-pull` subcommand run the webhook's fetch, fast-forward, diff, filter
  and mark-dirty sequence (`sync.rs`) for instances with no webhook.
- **Dead-link report** (#354, milestone 1 only). `mcp-md-wiki lint [--check dead-links]
  [--json] [--limit N]` (default 200, max 5000; exits 0 unless there is no state DB)
  and `GET /status/links?limit=N` (behind the `/status` auth; 503 before the first
  index). The report can list slightly fewer links than the per-document
  `broken_links`: it also skips targets that exist on disk but are excluded from
  indexing.

### Changed

- **Writes to an excluded path are refused** (#312). A `write_document` create, edit or
  move destination that matches `indexing.include` but is also excluded by `exclude` /
  `exclude_files` (for example `README.md`) now fails with an "excluded from indexing"
  error instead of committing a document that is never indexed. A move source and a
  delete need only match `include`, so documents already in an excluded directory can
  still be moved out or deleted.
- **Upgrade: OAuth tokens that carry only `mcp:read` can no longer write** (#360).
  Authorization servers must issue `mcp:write` to the users who edit the knowledge
  base. Static bearer tokens are unaffected.
- **Upgrade: setting or changing `embedding.document_prefix` re-embeds the corpus on
  the next reconcile** (#306): the prefix is folded into each file's fingerprint
  (equal to the chunking fingerprint while it is empty, so existing indexes do not
  re-embed on upgrade). Changing only `query_prefix` needs no reindex. Match the
  prefixes to the model's conventions.

### Fixed

- **`move_directory` carries documents excluded from indexing.** A directory holding a
  `README.md` or `CLAUDE.md` (default `indexing.exclude_files`) is no longer refused
  whole: a document already excluded at its source only has to land inside
  `indexing.include`; an indexable document is still refused a destination the
  exclusion rules rule out.
- **`ui.api_auth` with OAuth: a read-only token cannot write over REST.** `POST` and
  `DELETE /api/doc/{*path}` now require `mcp:write`, like the write tools on `/mcp`;
  `GET` stays read-scoped and a static token keeps full access.
- **`changes_since` / `GET /api/changes` cap `since`, `cursor` and `path_prefix` at
  4096 characters** (invalid params / HTTP 400 above it).

## [0.2.1] - 2026-10-09

### Release process

- **Releases are GitHub releases the owner creates; PRs no longer queue.** A release
  is now `gh release create vX.Y.Z --target <commit>` (the version in `Cargo.toml` at
  that commit) instead of `gh workflow run release.yml`; the workflow validates it,
  promotes the commit's tested `:sha-<commit>` image to `:vX.Y.Z` and `:latest`,
  attaches `mcp-md-wiki-linux-amd64` (now with a `SHA256SUMS` file), deploys, and
  rolls `master` to the next patch version. PRs are no longer serialized through a
  merge train: each is tested merged onto `master` as of its test, and a merge whose
  tree nobody tested is tested again on `master` before it gets an image. Image tags
  are unchanged.

## [0.2.0] - 2026-10-07

### Smaller up-front context; vocabularies on demand

- **Smaller descriptions and schemas.** Every tool description now says what the tool
  does and the cross-parameter workflow only — per-parameter rules live on the
  parameter, response shapes are left to the (self-describing) response, and the
  server instructions repeat nothing a tool says. Compiled + config-derived text per
  description is budgeted at 600 characters (was 1500), leaving ~1400 for a KB
  extension. Input schemas are compacted when served (no `$schema`, no `null` arm on
  optional properties, no `"default": null`, no non-standard `format`), batch entries
  no longer repeat their top-level twins' descriptions, `update_schema`'s field `type`
  is a flat enum, and `update_schema`'s `operation`, `frontmatter_patch[].operation`
  and `search`'s `order_by` advertise an `enum` — the server accepts the same strings
  and aliases as before. `definition.extend` (deprecated) is still accepted but no
  longer advertised; `definition.values` now says it replaces the inherited set unless
  it includes `$values`.
- **Server instructions no longer enumerate vocabularies.** The `Available
  status/tags/type` lines, the list of folders with their own rules, the retrieval-mode
  sentence, the text-matching paragraph and the "Do NOT write a `domain` field" rule
  are gone. What remains is the base line, `Top-level areas: …` (capped at 30) and one
  pointer: "Field values and per-folder rules: get_schema with a path." (dropped when
  `get_schema` is disabled). Server instructions no longer query Qdrant facets.
- **Filters teach on error.** `search` refuses, in both modes, a filter that could only
  match nothing: one on a field no schema declares and no document carries (`unknown
  filter field '…'; filterable fields: …`, `data.filterable_fields`), or on a value
  outside the field's closed value set (`… is not an allowed value; allowed: …`, or
  `… are not allowed values; …` for several, with `data.field`/`data.allowed`), lists
  capped at 30. A list of values is refused only when none of them could match, an
  `all_of` as soon as one could not. The closed set is the union over the scopes
  `path_prefix` names (all scopes otherwise), `path_prefix` being read as `search`
  matches it: a trailing `/` is ignored, a leading one is not, so `/food` names no
  top-level scope. Any value a document actually uses is accepted, so a refusal never
  hides a match. Previously these returned an empty result (an unknown field with a
  query got a "not indexed" error).
- **`get_schema` `values_in_use`.** New optional flag: open fields gain `in_use` (the 20
  most-used values under the path, with document counts) and the result gains
  `other_fields_in_use` (fields documents there carry that no schema declares, derived
  ones such as `domain` aside).
- **Writing `domain` is a validation error.** A write whose frontmatter sets `domain`
  (derived from the top-level folder at index time) is refused with `rule: "derived"`
  and "`domain` is set by the document's top-level folder; remove it from the
  frontmatter". Indexing and the `validate` CLI still accept existing documents that
  carry one, so nothing is reindexed — but an edit or a single-document move of such a
  document now has to remove the key (a `frontmatter_patch` `remove_field` in the same
  call works). A `required` or `default` a schema gives `domain` is ignored, so it
  cannot make every write fail, and `get_schema` never lists the field, even when a
  schema declares it (to filter on it).

### Schema files are now `.schema.yaml`; the legacy name still works

- **Canonical name `.schema.yaml`.** `.kb-schema.yaml` no longer fits a server that
  hosts more than knowledge bases. The legacy name is still read everywhere the new one
  is, so the rename needs nothing on upgrade and reindexes nothing. The next
  `update_schema` in a directory on the legacy name writes `.schema.yaml` and removes
  `.kb-schema.yaml` in the same commit, so a corpus migrates one directory at a time as
  it is edited (or all at once with a `git mv`). A directory holding **both** names is
  an invalid schema file — fatal at startup, refused at runtime — until they are merged
  into `.schema.yaml`. **Downgrade:** a server from before this change reads only
  `.kb-schema.yaml`, so it silently ignores every directory already migrated to
  `.schema.yaml`; rename those files back before rolling back.
- **Schemas are named by directory in everything the model reads.** Tool descriptions,
  `get_schema`'s `declared_in` (and the web UI's `/api/schema`), validation errors'
  `[declared in …]`, and `update_schema`'s results and errors name the scope directory
  (`food/recipes/`, the root as `/`) instead of a schema file path. `update_schema`'s
  result `path` is now that directory.
  Logs, `/status`'s `schema_error`, the `validate` CLI and the `kb_schema_invalid*`
  metric names are unchanged and keep real file paths.
- **A directory move names the schemas it carries by directory.** A validation
  refusal's `moved_schema_files` is now `moved_schema_dirs` (`from`/`to` directories),
  and a successful move reports the schemas it carried there too, no longer as entries
  in `moved` (which now lists documents only).
- **Fix: `add_values` in a subdirectory no longer narrows the inherited set.** When the
  subdirectory's schema had no `values` of its own for the field, `add_values` wrote a
  fresh list of only the new values, which replaced the inherited set (and forced
  `type: enum`). It now writes `[$values, ...new]` and keeps the inherited `type`
  (`enum`, as for a new field, when no ancestor gives a type or values), so
  root `[a, b]` plus a child `add_values [c]` resolves to `[a, b, c]`. A child list that
  already exists without `$values` is still appended to as-is, and a value the scope
  already inherits is not written again (a call with nothing else to add is refused as
  already permitted). Schema files written by the old behavior are not rewritten;
  re-add `$values` to them by hand if the narrowing was not intended.

### Breaking: an invalid schema file is never loaded

The "frozen scope" mechanism is gone. A schema file in the indexed tree that is
present must be valid; a root one is still optional (config.yaml's `frontmatter` block
still stands in when there is none). A file is invalid when it cannot be read, is over
256 KB, does not parse (unknown key, wrong type, bad `dedup:` block), or contradicts itself.

- **Only the indexed tree's schema files are read.** A schema file in a hidden
  directory, or in a directory whose every document `indexing.exclude` rules out (for
  example `templates/**`), is never loaded or validated, so it cannot stop startup or a
  rebuild, and a push that changes one queues no reconcile. Previously every non-hidden
  directory's schema file was read, excluded or not. `include` and `exclude_files` do not
  remove a directory from the schema tree.
- **Startup is fatal.** `serve` refuses to start while any schema file is invalid, and
  the error lists every invalid file with its reason, not just the first. Previously the
  server started and silently stopped indexing the bad file's whole subtree. **Upgrade
  note:** run `mcp-md-wiki validate` before upgrading; a schema file the old version had
  frozen will now stop the server from starting.
- **`index` and `validate` fail the same way.** `index` (incremental or `--full`) aborts
  before touching anything. `validate` prints a `SCHEMA ERRORS` list and exits non-zero
  whether or not `--strict` is set; it no longer prints a `FROZEN` list or validates
  documents against the rest of the tree.
- **At runtime a bad schema is refused, and the previous one kept.** When a push
  (webhook), a reconcile or a moved directory brings in an invalid schema file, the
  rebuild is refused: every write and read keeps using the last schema that loaded
  cleanly, nothing is indexed until the file is fixed, and the refusal is logged at error
  level on every reconcile sweep while it lasts. `/status` gains `schema_error` (`since_unix`,
  `since_at`, and `files[]` with `path` and `reason`), and `/metrics` gains the
  `kb_schema_invalid` (0/1) and `kb_schema_invalid_files` gauges. Both clear on the next
  rebuild that succeeds. `/health` stays healthy. An indexing run that hits the invalid
  file (a document written in the meantime) is dropped without retrying, logs every
  invalid file at error level, and sets `schema_error` at once rather than at the next
  sweep. The fix itself queues a full reconcile, and the first rebuild that succeeds after
  a refusal queues one too, which indexes everything written in the meantime.
- **A pushed schema change now rebuilds the schema.** The webhook used to drop a changed
  schema file with the other non-document paths, so a schema pushed straight to the
  knowledge base's git host was not picked up until the next periodic sweep. A changed
  schema file in a push, in a write's own rebase, or carried by a directory move now
  queues a full reconcile, which rebuilds the schema and re-validates the documents it
  governs.
- **Document tools refuse schema file paths.** `write_document` (create, edit and
  move), `delete_document`, batch writes and the web UI's `POST`/`DELETE /api/doc/...`
  reject a path whose file name is `.schema.yaml` or `.kb-schema.yaml`, whatever `indexing.include` says,
  and point at `update_schema` (an invalid params error over MCP, a 400 over HTTP).
  Moving a directory that contains schema files still carries them along, but is refused
  while one of them is invalid on disk (see below).
- **`update_schema` refuses a file over 256 KB** — the same cap a rebuild enforces — and,
  if another schema file is invalid when it rebuilds, says its own change is saved but
  not in effect yet.
- **Response shapes:** `get_schema`'s `structured_content` and the web UI's
  `/api/schema/...` drop `frozen` and `frozen_reason`, and `get_schema`'s text loses its
  "this scope is frozen" warning. The write error for a frozen scope is gone, and so is
  directory moves' "frozen" error. A directory move whose source carries a schema file
  that is invalid on disk (while the server is still using that directory's last good
  rules) is refused with an invalid params error naming the directory and the reason, and
  `data.invalid_schema_dir`/`data.reason`; fix or revert the file in git, then move.
  That includes a schema file the move would bring into the schema tree out of a hidden
  or excluded directory, which no rebuild ever read: a file is checked when it is in the
  tree at its source or at its destination. `/status`'s per-run counters drop
  `frozen_by_broken_schema` and `broken_schemas`, and so do the matching
  `kb_index_last_run_files{outcome=...}` series in `/metrics`.

### Breaking: tool results are one compact JSON object

**Breaking response-shape change** for every MCP tool result. Claude Code shows the
model only `structured_content`, so a fact carried only by the prose text block never
reached it — notably `update_schema`'s "saved but not in effect yet" warning. Each result
is now a single JSON object: `structured_content`, with the text block its compact
serialization (the MCP spec's fallback for text-only clients). The prose renderings are
gone. Keys that would be `false`, `null`, empty or a default are omitted throughout.
Errors are unchanged (plain messages). The web UI's HTTP API keeps its own shapes except
where noted.

- **Writes** return `path` and `action` (`created`/`updated`/`moved` with `from`, or
  `deleted`). `diff` comes only with an edit or move — never a create or delete — and
  `diff_truncated`/`diff_total_bytes` only when it was cut. Batch entries carry `action`
  instead of `is_create`. Empty `rewritten_paths`/`referencing_paths` are omitted.
- **`update_schema`**: a change saved but not in effect yet carries `warning`. `dry_run:
  false` is gone; `invalidated`/`would_invalidate` appear only when non-empty and
  `casualties_total`/`casualties_truncated` only when capped. A dry run returns `field`
  and `definition` (the field as the scope would resolve it) instead of the whole
  `yaml`. It now declares `destructiveHint: true`, `idempotentHint: false`, and reads the
  inherited definition from its parent scopes under the write lock rather than from the
  cache before it.
- **`get_schema`**: `fields` is an object keyed by field name; each definition carries
  only `type`/`values` when set, `required`/`indexed` when true, `default` when set,
  `open: false` on a closed object, and `declared_in`. The config-derived root is `/`,
  never `config.yaml` — in `declared_in`, the web UI's `/api/schema`, and validation
  errors' `[declared in …]`. `path` is `/` for the root; `omitted_fields` only when > 0.
- **`search`**: chunk snippets start at the chunk's own text — the heading breadcrumb and
  description prepended for the embedding no longer fill half of every snippet — and a
  cut one ends in `…` (the web UI's `/api/search` and the `search` CLI command start at
  the chunk's own text too). Chunk rows drop
  `chunk_index`, `domain`, `text_truncated`, and unset per-arm scores; `explain` adds
  `mode` to the response. Document rows drop `title`/`description`/`domain` from
  `frontmatter` (`domain` stays when named in `fields`) and `mtime` unless enumerating
  ordered by it. Enumeration drops `offset` and `has_more: false`; section rows drop
  `scope: "section"` and an empty `heading_path`. Every score is rounded to four
  significant digits.
- **`get_document`**: a whole read omits `start_line`/`end_line`/`partial`; `outline_only`,
  `oversized`, `truncated`, `partial` appear only when true, `total_entries` only on a
  capped outline, `intro` only when there is one, and outline/section entries drop
  `heading` (the last element of `heading_path`) — the same in `/api/doc` (the web UI
  reads only `content`, `truncated` and `version`, so it is unaffected). The link graph
  comes only with a whole-document read (including one the size cap cuts short or turns
  into an outline) or the new `links: true`, as path lists — `links_out`, `broken_links`,
  `links_in`, `similar` (`{path, score}`) — capped at 20 per direction (was 100), with
  `links_out_total`/`links_in_total` (every kind of link counted) when cut. `history` is
  now `{changes: [{date, author, subject, operation?}], truncated?}` or
  `{available: false}`: no revision id, email or provenance trailer (the web UI's
  `/api/history` is unchanged).

**Reindex:** chunk payloads gain `text_body_offset`, so the chunker version is bumped and
the next reconcile re-chunks and re-embeds every document once, automatically. Until a
document is reached, its snippets drop only a leading description.

### Tool results no longer expose git

**Breaking response-shape change** for MCP clients that read the write tools' results.
How the server versions the knowledge base is an internal detail, so nothing about it
reaches an MCP tool caller any more — not in results, errors or descriptions. Logs,
`/status`, `/metrics` and the reindex worker are unchanged, and so is the web UI's HTTP
API (`/api/doc/...` still returns `outcome`/`sha`; its version fields are renamed — see
below).

- **Success results** of `write_document` (single, batch and directory move),
  `delete_document` and `update_schema` drop `outcome`, `sha`, `rebased_paths` and
  `sync_failure_cause` from `structured_content`, and the text drops `(commit <sha>)` and
  the "committed locally, but the push … failed" wording. A change saved locally whose
  push to the knowledge base's remote failed is reported as an ordinary success (it is
  still logged at `warn`); the next write pushes it along with its own. If it then
  conflicts with what reached the remote in the meantime, the server resets its copy to
  the remote and keeps the unpushed commits under `refs/mcp-md-wiki/unsynced/<sha>`,
  logging an error, for an operator to recover.
- Concurrent changes to *other* documents are no longer reported at all (they used to be
  listed in `rebased_paths`); they are still marked for reindexing. A concurrent change
  to the caller's own document is covered below.
- **Failures** carry no `data.outcome` and no git output. A change that could not be
  saved and was fully undone says so ("could not be saved. Nothing was changed; try
  again"); one whose undo also failed tells the caller not to retry and to report it to
  the operator. The cause, including git's own output, is logged where it happened. A
  bad server-side git credential is reported as a server misconfiguration, without the
  variable's name.
- **Wording:** the server instructions describe the corpus as "versioned" rather than
  "git-backed", tool descriptions no longer say a write "commits and pushes", and the
  batch `message` refusal and invalid-`message` errors no longer say "commit".
  `get_document`'s opt-in `history` (#257) is git-free too — see the previous section.

### Breaking: concurrent writes are safe, and replacing a document needs its version

Two writers editing the same knowledge base — two agents, an agent and the web UI, or a
write racing a push from elsewhere — could overwrite each other's changes or leave the
server's copy diverged from the remote. Every write now syncs with the remote first and
does its whole read-edit-validate-save under one lock, so writes never interleave.

- **`content_hash` is now `version`, and `expected_hash` is now `expected_version`** — in
  `get_document`'s result, `write_document`'s parameters (single and per batch entry),
  and the web UI's `GET`/`POST /api/doc/...`. `version` is still opaque and still covers
  the whole file, but its value changed: a hash a client stored from an older server
  will not match. Write results now also carry the document's new `version`.
- **`expected_version` is required** to replace an existing document with `content`, to
  move a single document, to delete one (`delete_document` and `DELETE /api/doc/...`
  take it now), and for a batch entry that replaces an existing document. Without it the
  call is refused and told to pass the `version` from `get_document`. Creating a new
  document and the relative edits (`old_string`/`new_string`, `frontmatter_patch`,
  `append`) do not need it. A create that does pass one is refused as not found — the
  document it was read from was deleted or moved: find it, or omit `expected_version`
  to create a new document.
- **Relative edits apply to the current document**, so a concurrent change elsewhere in it
  is kept; when the edit passed an `expected_version` that is no longer current, the
  result says so (`merged_with_other_changes: true`). An `old_string` someone else's
  change removed is refused with "the document was edited by someone else; re-read it
  and try again". `update_schema` operations work the same way: two concurrent
  operations on one schema both land.
- **A stale full replace is merged, not refused or clobbered**: when `expected_version`
  is older than the document, the changes made since are three-way merged with the
  caller's. A clean merge is re-validated and saved, and the result says so
  (`merged_with_other_changes: true`; the tool description says to re-read);
  overlapping changes are refused — as is every stale full replace in a repository that
  converts content on checkout (`.gitattributes` `eol` or filters, `core.autocrlf`) or
  stores SHA-256 object ids, where the old version cannot be found to merge against. A
  stale move or delete is refused. A directory move is refused if anything under it
  changed after the server checked it.
- A push that loses a race, or a rebase that conflicts with what reached the remote in
  the meantime, drops that write's own commit and runs the write again against the fresh
  remote state, up to three attempts; then it is refused as edited by someone else, with
  none of its own commits left behind to diverge from the remote. Changes an earlier
  outage left unpushed are kept and go out with the next write that gets through. A push
  that fails because the remote is unreachable still keeps the local save and reports
  success.
- `write_document` and `delete_document` now declare `destructiveHint: true`,
  `idempotentHint: false`; `search`, `get_document` and `get_schema` declare
  `readOnlyHint: true`.
- Web UI: the editor sends the version it loaded on save and move, and the document view
  sends the version it rendered on delete, so a document changed since it was opened is
  never deleted unseen (the view refreshes and says so). A stale save's or delete's 409
  body carries `edited_elsewhere: true` (replacing the old `expected_hash`/`actual_hash`
  pair).

No config change is needed. (The first reconcile after upgrading does re-chunk every
document once, for the reason given under "Breaking: tool results are one compact JSON
object".)

### MCP tools

- **Near-duplicate detection can be overridden per directory** (closes #272).
  `write.dedup_enabled` and `write.dedup_threshold` were global only, so structurally
  templated folders (meal plans, recipes) tripped the check on every create. A
  schema file may now carry `dedup: {enabled, threshold}`; each key cascades
  independently, nearest scope wins, and a key no schema sets falls back to the global
  `write.*` value. Hand-edited only (`update_schema` has no operation for it but preserves
  an existing block); `get_schema` reports the effective override when set. A threshold
  outside 0.0–1.0, a wrong-typed value or an unknown key makes the file invalid like any
  other schema error (see above). The block is not part of the schema fingerprint, so
  editing it revalidates and reindexes nothing. No config change needed.

### Fixed

Bugs in behavior that shipped in 0.1.3 or earlier.

- **`delete_document`'s `path` description no longer promises a basename.** It said a
  unique basename would resolve, as it does in `get_document`; it never did (a bare
  basename is "document does not exist"), so the description now reads "Path relative to
  the KB root."
- **A near-duplicate refusal reports clean numbers.** `similarity` and `threshold` in its
  error data carried float noise (`0.9300000071525574`); both are rounded to four
  significant digits, over MCP and the web UI alike.
- **An edit that changes nothing succeeds.** Saving unchanged content, or applying a
  `frontmatter_patch` that is already in effect, failed with "could not be saved … try
  again" over MCP (a 500 from the web UI) because there was nothing to commit. It now
  returns the document's current `version` with no `diff` and no commit; a batch whose
  entries all change nothing does the same.
- **A write that fails partway leaves no half-written document.** A `write_document`
  create or edit that hit a disk or I/O error left the file truncated and uncommitted in
  the server's copy; the previous content is restored (a partly written new file is
  removed). The same for the failing entry of a batch, which was left truncated while
  the entries before it were rolled back; its error names any document the undo could
  not restore.
- **The web UI's saves and deletes finish when the browser disconnects.** `POST` and
  `DELETE /api/doc/...` ran inside the request, so a client that went away mid-write
  could leave an uncommitted change behind; the write now runs to completion on its own.
- **A directory move no longer panics on `./notes`, `.` or `/`.** Such a source crashed
  the request instead of answering. A `.` segment and doubled slashes are dropped from
  both directories (`./notes/` is `notes`), including from the moved paths, and the
  knowledge-base root itself is refused as a source.
- **`get_schema` and `update_schema` accept `.` as the root path** (it was refused as an
  invalid path) and read `food/./recipes` and `food//recipes` as `food/recipes` (they
  were carried into scope names and commit messages as written).
- **`update_schema` no longer follows a symlinked schema file.** The schema walk already
  ignored one, but `update_schema` read through it: a link to another file on the server
  could surface that file's text in a parse error, and a link to a device read without
  bound. A symlink now counts as no schema file there too, and a schema file over 256 KB
  is refused before it is read.
- **A document already over the 512 KB write limit can be shrunk or moved over MCP.** An
  edit that shrinks it, and a move, were refused as too large; an edit is now refused
  only when it would grow the document past the limit.

## [0.1.3] - 2026-10-06

### MCP tools

- **`get_document` can return a document's git history** (closes #257). The new `history`
  parameter (commit count, clamped 1–100) adds `structured_content.history` and a text
  summary: each commit's `sha`, author, `timestamp`, `subject` and the `Tool:`/`Operation:`
  provenance trailers (`tool`, `operation`, `tool_authored`), so an agent can tell tool-made
  edits from hand-made ones. This was previously reachable only through the web UI's
  `/api/history`, which now shares the same response builder (its JSON is unchanged).
  Still six tools; no config or reindex impact.
- **`search`'s `query` description no longer calls retrieval semantic-only** (fix #309).
  The schema said "Semantic query." and the tool description "ranked by semantic
  relevance", although the default (`search.hybrid: true`) also matches literal terms. The
  `query` property now says so when `search.hybrid` is on, and still says "Semantic query."
  when it is off; the tool description just says "ranked by relevance". No reindex needed.
- **`write_document`'s `frontmatter_patch` keeps untouched formatting** (fix #269). A patch
  used to re-serialize the whole frontmatter block, alphabetizing keys, flattening `>-`
  block scalars to one long line, dropping comments and rewriting `[a, b]` lists. It now
  edits the document's own block in place: fields the patch does not change are left
  byte-for-byte as written, a changed field is re-rendered where it sits, and a new field
  is appended. A dot-path edit re-renders its whole top-level field, and comments on a
  changed field are dropped. A block that cannot be edited safely (top-level flow style,
  anchors, duplicate keys) still gets the old full re-render. No reindex is needed.
- **`update_schema` edits nested fields in place** (fix #268). `field` is a dot-path, but it
  was used as a literal top-level key, so editing `planning.method` created a sibling
  `planning.method` key beside the nested `planning` → `method` declaration. Both flattened
  to the same path and the winner varied per process, which could silently turn a closed
  enum into an open one. All four operations now resolve the dot-path through nested
  `fields:` and flat keys alike; `add_values`/`set_field` create missing parents as
  `type: object` fields. A `field` with an empty segment (`a..b`) or more than 16
  segments is refused.
- **Upgrade note:** a `.kb-schema.yaml` that declares one path twice (nested `fields:` plus
  a flat dot-path key) is now rejected as an invalid schema file, which stops the server
  from starting until the duplicate is removed. Previously one declaration was silently
  dropped. A schema already damaged by the old bug will show up this way.
- **The MCP handshake names this server, not `rmcp`** (fix #277). `initialize` reported
  `serverInfo` as `{"name":"rmcp","version":"1.8.0"}` because `Implementation::from_build_env()`
  reads rmcp's own build environment. It now reports `mcp-md-wiki` and this crate's version.
- **Server instructions no longer list `title`/`description` values** (fix #333). Both are
  free text, so their `Available title: ...` line was one value per document and could push
  the instructions past Claude Code's 2048-character cap by itself. Other fields, including
  declared `values:`, are unchanged. `title` and `description` stay filterable.

### Operations

- **`/status` and `/metrics` report the running build** (fix #264). `/status` gains
  `revision` and `kb_build_info` gains a `revision` label (`mcp-md-wiki status` prints it
  too), so "is the release I just published the one that's running" is one `curl`. The value
  is the image's `REVISION` build arg, i.e. the git **tree** hash the train tested, and equals
  the `org.opencontainers.image.revision` label (it maps to the `:tree-<hash>` image). A plain
  `cargo build` reports `unknown`. Dashboards keyed on the exact `kb_build_info{version=...}`
  label set will see the extra label.
- **`/api/history?commit=` returns 400 for an unknown revision** (fix #265). A nonexistent,
  malformed or non-commit revision used to be a 500 `failed to read commit diff` that looked
  like a server fault. It is now a 400 `unknown revision '<rev>'` logged at `warn`; a real git
  failure is still a 500 logged at `error`. The revision is also resolved with
  `--end-of-options`, so a leading-dash value can no longer be read as a git option.

### Indexing and retrieval correctness

- **Newly excluded files are purged from the index** (fix #266). A file indexed before it
  matched `indexing.exclude`/`exclude_files` (or stopped matching `include`) kept its
  `indexed_files`, `documents`, `document_fields` and link rows and its Qdrant chunks
  forever, so it stayed searchable and counted in `/api/graph` and enumeration totals. The
  next reconcile (a restart, `/admin/reload`, or the periodic sweep) now purges it like a
  deleted file; the file on disk is untouched. **Upgrade note:** an instance with such
  stale rows shrinks on its first reconcile after upgrading, and narrowing `include` purges
  everything it no longer matches. The purge fails closed: an unbuildable path filter, an
  `include` with no valid pattern, a walk that finds no indexable file at all, or one that
  would drop more than half of the indexed files while they are still on disk (an unmounted
  subtree, an `include` typo) purges nothing by exclusion and logs an error; files really
  gone from disk are still purged. To exclude a majority of the corpus on purpose, apply it in
  steps or run `index --full`. Excluded paths are reported under `orphans_removed`.

### Security

- **The rate limiter no longer trusts a caller-supplied `X-Forwarded-For`** (fix #275).
  It keyed on the *leftmost* forwarded address, which each proxy hop preserves, so a caller
  could rotate the header for a fresh bucket per request (no volumetric protection in front
  of the bearer compare, JWT verification and JWKS refetch) or forge a victim's address to
  drain theirs. The new `rate_limit.client_ip_source` picks the key: `peer` (the default,
  headers ignored), `cf_connecting_ip` (`CF-Connecting-IP`, for a Cloudflare-fronted
  deployment) or `x_forwarded_for_rightmost`; each falls back to the socket peer.
  **Upgrade note:** the default changed from forwarded-header keying to `peer`, so behind a
  reverse proxy all callers now share one bucket until you set `cf_connecting_ip` or
  `x_forwarded_for_rightmost`. `X-Real-IP` and `Forwarded` are no longer read. Restart
  required; no reindex.

## [0.1.2] - 2026-10-05

### Deployment

- **Docker secrets: `<NAME>_FILE` for the secret env vars** (fix #332).
  `GIT_PULL_TOKEN`, `WEBHOOK_SECRET`, `MCP_BEARER_TOKEN`, `EMBEDDING_API_KEY` and
  `RERANKING_API_KEY` (or whatever `source.git_token_env` / `webhook.secret_env` /
  `mcp.bearer_token_env` / `embedding.api_key_env` / `reranking.api_key_env` name) can now
  be supplied as `<NAME>_FILE=/run/secrets/...`; the file's contents are trimmed. Setting
  both forms (a blank plain variable yields to the file), or pointing `_FILE` at an empty
  or unreadable file, fails startup (and a `/admin/reload`). Upgrade: nothing to do —
  a value in the plain variable is used exactly as before. Built on
  `oauth-resource-server` 0.4 (`env::config_value_from_env`), which this release raises
  from 0.1.

- **Three new `mcp.oauth` keys, from `oauth-resource-server` 0.4:** `max_token_age_secs`
  (refuse a token issued longer ago, by `iat`), `allowed_client_ids` (accept only listed
  `client_id`/`azp` values — for a shared audience) and `required_claims` (claim name to
  required value). All default to off, are `restart_required` on `/admin/reload`, and are
  documented in `docs/oauth.md`. Also from the crate: a rejected `mcp.oauth.issuer` with a
  query string now echoes the query masked (`?***`) in the startup error.

- **The image is `linux/amd64` only.** The `linux/arm64` image and the
  `mcp-md-wiki-linux-arm64` release binary are no longer built. Upgrade: nothing to do
  on x86 hosts; an arm64 host pulling `:latest` gets no matching platform from the next
  release on — use `:latest-arm64` instead, which every release builds (as a separate
  run, after the amd64 image ships); `gh workflow run arm64-image.yml` rebuilds it on
  demand (`-f sha=<commit>` for any master commit).

## [0.1.1] - 2026-10-02

### Deployment

- **PRs merge through a merge train, and releases are started by hand.** Each armed
  PR is squashed onto `master` and tested once, on exactly the tree that lands; the
  image is built from that tree before the merge and tagged `:tree-<tree hash>`, and
  the merge commit then gets `:sha-<commit>`, `:<x.y.z>-dev.<n>` and `:dev` on the
  same digest without a rebuild. Docs-only merges no longer produce an image, so
  `:dev` stays on the last code change. A release is now `gh workflow run
  release.yml` rather than publishing a GitHub release: it tags `v<Cargo.toml
  version>`, attaches `mcp-md-wiki-linux-amd64`/`-arm64` binaries copied out of the
  image, retags `:latest`/`:vX.Y.Z`, and opens the next patch-version PR. Image
  labels change: `org.opencontainers.image.revision` is now the source **tree**
  hash (not a commit), and `org.opencontainers.image.version` is the plain
  `Cargo.toml` version.

## [0.1.0] - 2026-09-29

### Deployment

- **`:latest` now moves only on a GitHub release, not on every merge to `master`.**
  A merge builds one multi-arch image (`linux/amd64` + `linux/arm64`) and tags it
  `:sha-<commit>`, `:<x.y.z>-dev.<n>` and, if it is still master's tip, `:dev`. A
  release retags that same image as `:latest` and `:vX.Y.Z` (no rebuild) and
  triggers Watchtower. The arm64 image is now built natively per master commit
  into the same multi-arch tag; the separate nightly build and its single-platform
  `:latest-arm64` tag are gone. Upgrade: compose files that pull `:latest` keep
  working but now track releases, so they will not update until the first release
  is published; pull `:dev` instead to keep tracking `master`.

### MCP tools

- **`mcp.disabled_tools`**: a new config key (default `[]`) disables MCP tools
  at the server level. A disabled tool disappears from `tools/list`,
  `tools/get` returns nothing for it, and `tools/call` refuses it with the
  same `invalid_params("tool not found")` error an unknown tool name gets —
  `KbSearchServer::enabled_tool_router` builds a fresh `ToolRouter` per
  request with every configured name disabled (rmcp 1.8's
  `ToolRouter::disable_route`), so all three code paths agree. Every entry
  must be one of the six MCP tool names, with no duplicates, and the list may
  not disable all six — config load fails naming the problem otherwise.
  Server-instructions sentences that reference a disabled tool by name are
  dropped: the top-level-areas listing (which points at `search`) disappears
  when `search` is disabled, and the "call `get_schema` before writing there"
  prompt disappears when `get_schema` is disabled (the surrounding directory
  listing itself survives, since it isn't tool-specific). Live-reloadable:
  read fresh from the live config on every `tools/list`/`tools/get`/
  `tools/call`, so a `POST /admin/reload` change takes effect starting with
  the very next request — no restart, no metadata-refresh-tick wait — though
  an already-connected client that cached an earlier `tools/list` is not
  proactively notified, since this server does not advertise the
  `listChanged` tool capability. The web UI's `/api/doc/*` write routes call
  `write::write_document`/`write::delete_document` directly, not through MCP
  dispatch, so they are unaffected by this setting. No reindex.
  **`mcp.enabled_tools`**: an allowlist alternative — `Option<Vec<String>>`,
  absent by default — that resolves to the complement of `disabled_tools`:
  every tool NOT named is disabled, computed once at config-resolve time
  against the same six tool names. Setting both `enabled_tools` and a
  non-empty `disabled_tools` fails config load, as does an unknown name, a
  duplicate, or an empty `enabled_tools: []` (which would disable every
  tool). The resolved effective set is what every downstream reader
  (`enabled_tool_router`, server instructions, reload reporting) already
  reads, so an allowlist gets the exact same live-reload and instructions
  behavior described above with no separate code path. Unlike
  `disabled_tools`, a tool added to this binary in a future release stays
  disabled under an existing allowlist until the allowlist itself is updated
  to name it.
- **Tool descriptions and server instructions trimmed to fit Claude Code's
  2048-character cap.** Claude Code truncates each tool description and the
  server instructions at 2048 characters; `search` (3189), `get_document`
  (5726) and `write_document` (4977) were all being cut, and the server
  instructions went over once a KB's `server.md` extension was appended.
  Descriptions now carry what a tool does, when to use it, and the behavior a
  model would otherwise get wrong; the detailed rules moved onto the parameter
  they govern, whose schema descriptions are not truncated: `search`'s
  granularity details (now only on `granularity`), `path_prefix`'s
  substring/truncation rules and `filters`' shapes; `get_document`'s
  `heading_path` resolution tiers, ambiguity/suggestion errors and
  oversized-section behavior (on `heading_path`/`line`) and outline capping
  (on `outline`); `write_document`'s per-mode rules (on `content`,
  `old_string`, `frontmatter_patch`, `append`, `new_path`, `expected_hash`)
  and the whole batch contract (on `documents`). Tool-to-tool references that
  would dangle when a tool is disabled via `mcp.disabled_tools` were dropped,
  and with `search` disabled the server instructions also omit their
  text-matching/`path_prefix` narrative and retrieval-mode sentence.
  When every top-level area has its own `.kb-schema.yaml`, the server
  instructions' scoped-directory line now reads "Every top-level area has its
  own stricter frontmatter rules, as do: …" and lists only the deeper scopes,
  instead of repeating the whole areas list.
  Parameter descriptions no longer leak internal Rust paths or issue numbers.
  Every compiled + config-derived description, and the server instructions
  for a realistic corpus, is now held to 1500 characters by tests, leaving
  ~500 for each per-KB extension; **an extension that pushes a description
  past 2048 characters is still truncated by Claude Code**, and the server now
  logs a warning naming the tool (or the server instructions) and its length
  when that happens. No config change, no reindex.

### Authentication

- **OAuth support moved into a separate, general-purpose crate,
  [`oauth-resource-server`](https://github.com/St0nefish/oauth-resource-server)
  (mcp-md-wiki#308).** The validator, JWKS handling, RFC 9728 metadata,
  `WWW-Authenticate` challenges, and the axum auth middleware are now published
  code rather than living only in this binary, so the same reviewed
  implementation can protect other services. It is an internal move: every
  `mcp.oauth` key, default and validation message stays the same, and for a
  config that parsed before, the 401/403 statuses, headers and bodies a client
  sees are the same, except for the edge cases listed below. Three new keys:
  **`mcp.oauth.required_scopes`** (default `[]`) lists
  further required scopes, unioned with `required_scope` — a token must carry
  all of them. `required_scope` still defaults to `mcp:read` when neither key
  is set; setting `required_scopes` alone replaces that default with exactly
  the list given. **`mcp.oauth.allow_insecure_http`** (default `false`) is
  the opt-in for a plain-`http` URL described below.
  **`mcp.oauth.allow_unscoped_tokens`** (default `false`) exists because the
  crate has it and has no effect here, since this server always requires a
  scope. Auth log lines now carry the `oauth_resource_server` target
  rather than `mcp_md_wiki`. The WARN-level lines (rejection reasons, JWKS
  load/refresh failures) are visible under the default `RUST_LOG=info` as
  before; only the DEBUG-level accept/reject detail needs
  `oauth_resource_server=debug` added to `RUST_LOG`, e.g.
  `RUST_LOG=info,mcp_md_wiki=debug,oauth_resource_server=debug` — see
  `main.rs`'s `DEFAULT_LOG_FILTER` doc comment for the full reasoning.
  `oauth-resource-server` is an ordinary
  [crates.io](https://crates.io/crates/oauth-resource-server) dependency (docs at
  [docs.rs](https://docs.rs/oauth-resource-server)).
  **Upgrade action, only for a plain-`http` URL:** an `mcp.oauth.issuer`,
  `jwks_uri` or `resource` that is plain `http://` on a non-loopback host (an
  in-cluster `http://authentik-server:9000/...` `jwks_uri`, say) now fails
  startup — keys fetched over cleartext can be substituted by anyone on the
  path (RFC 8414 §2, RFC 9728 §1.2). Switch it to `https`, or set
  `mcp.oauth.allow_insecure_http: true` if that network is trusted; each such
  URL then logs a startup warning, as a plain-http `issuer` or `jwks_uri` did
  before.
  Tokens this server now refuses that it accepted before (none issued by a
  standard deployment of the tested providers):
  - a token whose header lists critical extensions (`crit`, RFC 7515
    §4.1.11 — none is supported);
  - a token whose `nbf` is present but not a non-negative number (it used to
    skip the not-before check entirely);
  - a sender-constrained token (a `cnf` claim: DPoP or mTLS-bound), which is
    no longer accepted as a plain bearer token (RFC 9449 §7.2, RFC 8705 §3);
  - a token signed by a JWKS key whose `key_ops` omits `verify`.
  Config values now refused at startup: a required or advertised scope that
  is not an RFC 6749 scope-token (a space, `"`, `\`, or a non-printable
  character), and an `issuer`, `resource` or `jwks_uri` containing a space,
  control or non-ASCII character (either could make every 401 go out without
  `WWW-Authenticate`).
  Other edge-case behavior changes, none affecting a default deployment:
  - With an explicit `mcp.oauth.scopes_supported: []`, the metadata document
    omits `scopes_supported` (it published `[]`; RFC 9728 §3.2 says to omit
    a parameter with no values), and the `invalid_token` challenge names the
    required scope (`scope="mcp:read"`) instead of sending `scope=""`. The
    startup warning that a required scope is missing from
    `scopes_supported` is no longer logged for that case, since clients are
    now told the required scope.
  - A `jwks_uri` discovered from a loopback `http://` issuer, or a redirect
    followed while fetching the metadata or keys, that lands on plain `http`
    on a non-loopback host is refused (a JWKS refresh failure) unless
    `mcp.oauth.allow_insecure_http` is set, which then logs each use as a
    warning. It used to be followed silently.
  - A `mcp.oauth.resource` whose path ends in a slash keeps it in the
    metadata URL (RFC 9728 §3.1): `https://host/mcp/` is described at
    `/.well-known/oauth-protected-resource/mcp/`, not `…/mcp`.
  - A JWKS refetch runs to completion even if the request that started it is
    dropped (a client disconnect used to spend the one-per-minute unknown-`kid`
    refetch without loading keys), and the background key refresh retries a
    failed pass after a minute, backing off to an hour, rather than waiting
    the full hour.
  - A JWKS key that declares no `alg` and could verify several algorithms is
    still used, and now logged at WARN (naming its `kid`) when it first
    appears.
  - The path-suffixed metadata route is derived from `mcp.oauth.resource`'s
    path (RFC 9728 §3.1) instead of being fixed at `/mcp`: a resource at
    `https://host/kb/mcp` is now described at
    `/.well-known/oauth-protected-resource/kb/mcp`, the URL its challenge
    already advertised, and no longer at `…/oauth-protected-resource/mcp`. The
    startup warning "mcp.oauth.resource derives a protected-resource metadata
    URL this server does not serve" is gone, since that can no longer happen.
    For the usual `https://…/mcp` resource nothing changes.
  - An explicit YAML null (`required_scope: ~`, `jwks_uri: ~`,
    `scopes_supported: ~`) now means unset, taking the default, instead of
    failing to parse.
  - With OAuth off, a non-GET request to `/.well-known/oauth-protected-resource/mcp`
    is answered 404 (it was 405); every method there is 404 when there is no
    document to serve.
  - `/admin/reload` reports a scope change under the setting
    `mcp.oauth.required_scope / mcp.oauth.required_scopes`, with the resolved
    scope list as its old/new value (e.g. `["mcp:read"]`), and renders
    `jwks_uri` values as `Some("…")`/`None` instead of a bare string.
  No reindex.

- **OAuth is now provider-agnostic, and the recommended way to authenticate.**
  Before this, the resource server read scopes only from the `scope` claim, so a
  perfectly valid Authelia access token (scopes in `scp`, a JSON array) got
  `403 insufficient_scope` with `present=[]`. Scopes are now read from every claim
  in `mcp.oauth.scope_claims` (default `["scope", "scp"]`), as either a
  space-delimited string or an array, and combined. Other additions, all under
  `mcp.oauth`:
  - `audiences`: extra accepted `aud` values, combined with `audience`. One of the
    two is required.
  - `jwks_uri` is now optional. When omitted it is discovered from the issuer
    (OIDC, then RFC 8414), and a document whose `issuer` differs is refused.
  - `algorithms`: an asymmetric allowlist, adding ES256/ES384/PS*/EdDSA (Kanidm
    signs ES256). Each key is limited to what its own type can produce, and
    `HS*`/`none` are refused at startup.
  - `leeway_secs` (default 60, max 300). `nbf` is now checked too.
  - `require_at_jwt` (default off): enforce RFC 9068's `typ`. Other explicit JWT
    types such as `dpop+jwt` are now always refused.
  - `principal_claims` (default `["preferred_username", "sub"]`) names the caller
    in logs.
  - `accept_static_bearer` (default true) runs OAuth-only when set to `false`,
    even with `MCP_BEARER_TOKEN` set.

  Signing keys load at startup and refresh hourly in the background, so an
  unreachable issuer shows up as one startup warning and a withdrawn key stops
  being trusted. Refreshes no longer hold the key lock across the network, so a
  slow IdP cannot stall requests whose key is cached. Metadata/JWKS bodies are
  capped, and https→http redirects are refused. The `Bearer` scheme is now matched
  case-insensitively. Running with only a static bearer token logs a startup
  warning recommending OAuth. The docs lead with OAuth; the new
  [`docs/oauth.md`](docs/oauth.md) covers the `mcp.oauth` keys and this
  server's setup — recipes for Authentik, Authelia and Kanidm, each marked
  with what was actually tested, plus a checklist for any other provider,
  now live in the [`oauth-resource-server`](https://github.com/St0nefish/oauth-resource-server)
  crate's `docs/providers.md` (mcp-md-wiki#308).

  **Upgrade:** no action needed. Existing `mcp.oauth` blocks and
  `MCP_BEARER_TOKEN` keep working unchanged; a regression test pins the
  production Authentik config and token shape. Config load is stricter only for
  values that could never have worked: `issuer`/`resource`/`jwks_uri` must be
  absolute http(s) URLs, and `required_scope` must be a single scope. No reindex.

### Retrieval

- **`reranking.max_document_bytes` decouples the reranker's per-document byte
  budget from `chunking.max_chunk_size`** (fix #307). Chunks get a description
  and heading breadcrumb prepended *after* chunking, so enriched chunk text
  routinely exceeded the old derived budget and was truncated before the
  cross-encoder ever saw it. The budget is now its own YAML-only key, default
  `6144` — sized to an 8192-token reranker (the documented
  `gte-reranker-modernbert-base` setup) served with `--ubatch-size` equal to
  `--ctx-size`, minus 2048 tokens reserved for the query and special tokens, at
  one token per byte worst case. It still guards #128 (the reranker rejects
  the *whole request* when one document exceeds its physical batch size), and
  is restart-required, same as before. **Upgrade note:** a reranker running a
  small `--ubatch-size` (such as llama.cpp's 512 default) previously got an
  implicit ~1500-byte budget from the default `max_chunk_size`; it must now
  set `reranking.max_document_bytes: 1500` explicitly, or it will hit #128's
  whole-request 500s. No reindex is needed.
- **`start_line: 1` is valid against an empty document** (fix #298), a
  regression from #290: `get_document`/`/api/doc` now serve `start_line: 1`
  against a 0-byte document as `content: ""`, `end_line: 0`, `partial: false`
  instead of a `start_line past the end of the document` error, since reading
  from the beginning is meaningful even when there is nothing there. This is
  what let the web UI's `?start_line=1` viewer/editor fetch (added by #290)
  404 on an empty document; that call site is unchanged, the server now
  answers it correctly. `start_line: 2` or higher against an empty document
  is still an error, as is any out-of-range `start_line` against a non-empty
  document.
- **Whole-document reads and heading-less sections are capped** (#290).
  `search.section_max_bytes` (default 16000 bytes) now governs every
  `get_document` read the caller did not bound itself, not just section and
  outline modes. A bare `get_document` on a document over the cap returns the
  document's own outline instead of its text — `outline_only: true` plus
  `intro`, the range from line 1 (frontmatter included) through the line
  before the first heading, or `null` when there is nothing there — so the
  caller narrows with `heading_path`/`line`. With no headings to narrow into,
  the text is cut on a line boundary and flagged `truncated: true` with
  `end_line` naming the last line served; the same now applies to an
  `oversized` section with no sub-headings, which previously returned
  unbounded text. An explicit `start_line`/`end_line` range is still served in
  full, however large. No new config key, no reindex. The new keys appear only
  on responses that were impossible before, so existing response shapes are
  unchanged; both MCP `structured_content` and `/api/doc` get them, and MCP's
  text block carries a trailing note when it was cut. The web UI reads
  `/api/doc/{path}?start_line=1` so its viewer and editor always hold the
  whole file (the editor refuses to save anything it did not load in full).
- **`get_document` `heading_path` accepts a skipped middle segment, and
  suggests candidates when nothing resolves** (fix #291), extending #286's
  exact-path and suffix tiers with a third: an ordered, not-necessarily-
  contiguous subsequence match, so `["Feats", "Dual Wielding"]` now resolves
  against `Feats > Combat > Dual Wielding` even though it skips "Combat".
  Segment comparison stays exact at all three tiers, and each still resolves
  only when it names exactly one section — several matches at the same tier
  is `Ambiguous`, same as before. When no tier matches, the `NotFound` error
  now also carries `candidates`: sections the query matches as an ordered
  subsequence under a looser, substring-per-segment comparison (so
  `["Dual Wield"]` still surfaces a `Dual Wielding` section, without ever
  resolving to it), capped at 10 and ordered by fewest skipped segments then
  document order. The existing `hint` (a few top-level headings) remains for
  when there is nothing to suggest.
- **Small-to-big section retrieval** (#286): `get_document` gains `line`/
  `heading_path` (select the section containing a line, or matching a
  suffix of a heading path — two ways to name the same section) with
  optional `levels_up`, and `outline` (headings with line ranges: the whole
  document's, or with a selector just that section's sub-headings), so a
  client can fetch exactly the section it needs instead of a whole document
  or a raw line range whose end it couldn't know. A selected section over
  `search.section_max_bytes` (default 16000 bytes) comes back as
  `outline_only`: its sub-heading outline instead of text, plus an `intro`
  range (`null` when there is none) to read with `start_line`/`end_line`.
  Outlines are capped to about `section_max_bytes`, shallowest levels first,
  with `truncated`/`total_entries` and a `hint` on going deeper. The web UI's
  `GET /api/doc/{*path}` accepts the same `line`/`heading_path`/`levels_up`/
  `outline` query params (`outline` takes `true`/`false`; `?outline=1` is a
  400) with identical JSON. These parameters were previously ignored on both
  transports (the whole document came back); a request that passes them now
  gets a section, an outline, or — for combinations such as `start_line` with
  `outline` — an invalid-params error.
- **`section` granularity and `heading_prefix` filter** (#286), behind a new
  opt-in `chunking.heading_metadata` flag: `search` gains a `section`
  granularity — one path-only row (`heading_path`, the section's line range,
  the matched chunk's own `hit_line_start`/`hit_line_end`, score, `scope`, no
  text) per matching section, where `scope` (`section`, `preamble` or
  `whole_document`) says how to fetch it; a row for a heading with
  sub-headings matched in that heading's own text before its first
  sub-heading, which the hit range reads on its own — and a
  `heading_prefix` filter (query mode only) that matches a run of
  consecutive headings anywhere in a chunk's heading path. Each segment is a
  complete heading name: `["Conditions"]`, `["Chapter 10: Game Mastering",
  "Conditions"]` and `["Conditions", "Blinded"]` all match a chunk under
  `Chapter 10: Game Mastering > Conditions > Blinded`, while `["Chapter 10",
  "Conditions"]` does not. (`get_document`'s `heading_path`, by contrast,
  must match the end of a section's path.) Both match headings ignoring case
  (full Unicode case folding), invisible characters such as soft hyphens,
  zero-width spaces and joiners, and whitespace differences; a segment of
  only invisible characters is rejected as blank. With the flag on, chunk results carry `heading_path` (`[]`
  before the first heading); with it off the key is omitted. Chunk results
  now also carry `chunk_index` (MCP `structured_content` and `/api/search`),
  regardless of the flag.
- **`chunking.heading_metadata` changes chunk boundaries** (#286). While it is
  on, chunking never merges content across a heading: every chunk lies
  within one heading's own section (its heading line up to the next heading
  of any level) or the text before the first heading, so a `section` row
  names the deepest heading containing the match rather than a parent
  covering many short siblings. `target_chunk_size` has no effect; an
  oversized section still splits into several chunks, and a heading with no
  text before its first sub-heading becomes a small chunk of its heading
  line. Expect more, smaller chunks on documents with many short sections.
  With the flag off (the default) sections still merge up to
  `target_chunk_size`.
- **Heading detection follows CommonMark, which moves section boundaries in
  some existing documents** (#286, takes effect on the automatic re-embed
  below). Headings are parsed by pulldown-cmark instead of "a line starting
  with `#` outside a backtick or tilde fence": setext headings (`Title` over `===`
  or `---`, including a paragraph directly above a `---` line) and ATX
  headings indented by 1–3 spaces (`   # Title`) are now section boundaries;
  `#tag` lines, `#` followed by a non-breaking space, runs of 7+ `#`, and `#`
  lines inside HTML blocks are not; and a shorter fence inside a longer one, or a `~~~`
  line inside a backtick fence, no longer ends the code block. Headings
  inside blockquotes and list items remain non-boundaries, and with lone-CR
  (classic Mac) line endings only the first heading on a line counts.
  Heading text in breadcrumbs, `heading_path` and outlines is the rendered
  plain text — emphasis markers, link syntax and a closing `#`
  sequence are dropped, invisible characters that never affect rendering
  (soft hyphens, zero-width spaces, BOM) removed, whitespace collapsed — and
  is capped at 200 characters (cut on a character boundary, no ellipsis).
  Zero-width joiners, direction marks and variation selectors stay in the
  text, so emoji sequences and Persian or Indic joining display intact; they
  don't count toward the cap.
- **Config and schema surface** (#286). Both new config knobs default to
  preserving current behavior (`heading_metadata: false`;
  `search.granularities` defaults to all three granularities, but the
  effective set drops `section` while the flag is off). Disabled
  granularities and filters are removed from the MCP tool schema and
  description, not just rejected at call time — as are parameters and
  sentences that only apply to a disabled granularity or (with `document`
  disabled) to searching without a query — and errors name only enabled
  granularities. A `search.granularities` whose effective set is empty fails
  config load; explicitly setting it with `section` while the flag is off
  logs a warning (the default does not). Caller-visible changes on a
  default config: the `search` schema's `granularity` gains an `enum` of the
  enabled lowercase values (the server still accepts `"Chunk"`, but a
  schema-validating client will not send it); `search` and `get_document`
  tool and property descriptions are reworded; `heading_prefix`, previously
  ignored, is an invalid-params error while the flag is off, as is
  `granularity: "section"` (now "not enabled on this server" rather than
  "unknown granularity"); and the `fields`-at-chunk rejection is reworded.
  Enabling `chunking.heading_metadata` re-indexes the corpus automatically
  (see below); while an indexing run spanning more than one file is in
  progress (from the moment the reconcile scan first finds a document
  chunked under different settings), `section` and `heading_prefix` results
  carry a note (and
  `indexing_in_progress: true`) that they may be incomplete. That note is a
  sticky latch, not just an "is a run active right now" check: it stays on
  through a failed run's retry backoff or permanent give-up and the wait for
  the next reconcile, clearing only once a scan confirms nothing is left
  stale or the run that processed a scan's findings succeeds. A frozen
  scope's stale files never set it, by design — they are never re-chunked
  until the schema is fixed.
- **Changing `chunking.*` now re-chunks automatically — no silent mixed
  index.** Each `indexed_files` row stores a fingerprint of every
  `chunking.*` setting plus a code-level chunker version; the reconcile
  scan and the indexer's skip-if-unchanged check both treat a mismatch as
  dirty, so a chunking change applied by restart or `POST /admin/reload`
  re-chunks and re-embeds affected documents on the next reconcile. The
  reload response reports these settings under a new `reindex_scheduled`
  bucket instead of `reindex_required` (which now lists only
  `ui.semantic_edges.*`). **Upgrade note: one-time full re-embed.** Rows
  written before this change have no fingerprint, so the first reconcile
  after upgrading (startup) re-chunks and re-embeds the whole corpus once —
  expect embedding load proportional to corpus size. While
  `chunking.heading_metadata` is on, `target_chunk_size` has no effect and
  is left out of the fingerprint, so changing it re-embeds nothing.
- **Bug fix, takes effect on reindex:** chunk `line_start`/`line_end` now
  count from the top of the raw file (including frontmatter), matching
  `get_document` — previously they counted from the top of the frontmatter-
  stripped body. Also, a merged chunk's heading breadcrumb is now the
  deepest heading its merged sections actually share, rather than
  defaulting to the first merged section's — content from later sections
  was previously attributed to the wrong heading. The one-time
  post-upgrade re-embed above rewrites existing chunks with the corrected
  numbering, breadcrumbs and heading detection; no `index --full` is needed.
  **Exception:** documents under a frozen schema scope (a `.kb-schema.yaml`
  that fails to parse) are skipped by both the scan and the indexer, so
  they keep their old chunks — old line numbering, no heading metadata, and
  therefore absent from `section` and `heading_prefix` results — until the
  schema is fixed, which re-indexes them. Documents that fail validation
  likewise keep whatever chunks they already had.

### Documentation

- Added a Backup and Recovery section to `deploy/TROUBLESHOOTING.md` covering what's
  actually authoritative (the git-hosted corpus), how to rebuild `state.db` and the
  Qdrant collection from it, the frozen-schema interaction that can block that
  rebuild, and the current (passive-only) detection for a Qdrant data wipe (fix #184).
- Added a `deploy/TROUBLESHOOTING.md` entry for the schema-freezing failure mode —
  symptoms, `md-kb-rag validate`'s `SCHEMA ERRORS`/`FROZEN` output, and the fix
  (fix #188).
- Added a worked, three-level `.kb-schema.yaml` cascade example to `deploy/USAGE.md`,
  showing the resolved schema at each level and a matching `get_schema` excerpt
  (fix #190).
- Documented the `ui`/`ui.semantic_edges` config block in `deploy/config.example.yaml`
  (previously undocumented despite being a real, deployable feature), and closed a
  smaller drift gap around `search.min_score` found during the same pass (fix #197).
- Added this file, `CONTRIBUTING.md`, and `.github/ISSUE_TEMPLATE`/
  `.github/pull_request_template.md` (fix #189).

### Server hardening

- **Self-contained tool input schemas** (#288): `tools/list` now returns
  schemas with no `$ref`, no `$defs`/`definitions`, and no boolean
  `true`/`false` subschema, fixing llama.cpp-backed clients (Crush, OpenCode)
  that turn a tool's schema into a grammar and fail the whole request if it
  doesn't convert. `$ref`s are inlined recursively; a ref back to a type
  already being expanded (`update_schema`'s recursive `RawFieldDef.fields`)
  is cut to a plain object one level in rather than expanding forever, so
  nested `update_schema` `fields` entries advertise as plain objects instead
  of their named property list — the server still deserializes and validates
  them exactly as before. No config change, no reindex.
- **Breaking (config key rename):** `rate_limit.per_second` is now
  `rate_limit.requests_per_second`, and it finally means what it says. The old key
  was passed straight to `tower_governor`'s `GovernorConfigBuilder::per_second`,
  which takes *the interval between replenished tokens, in seconds* — not a rate. A
  config reading `per_second: 25` therefore admitted **one request every 25 seconds**
  (0.04 req/s) rather than 25 req/s, and the shipped default of `20` was one request
  every 20 seconds. The server now inverts the configured rate into a period
  (`RateLimitConfig::replenish_period`) before handing it to the builder, so the
  default is a genuine 20 req/s per IP. The old key still parses as an alias for the
  new one, so an image rollout that lands ahead of its config edit keeps booting;
  note that on upgrade this makes an existing limit dramatically *more* permissive —
  which was always the documented intent — so re-check the value if you were relying
  on the accidental behaviour. Minimum is 1 req/s.
- `POST /admin/reload` now warns explicitly about the class of settings it cannot
  apply live; the reindex worker is supervised and restarted rather than silently
  dying; `/mcp` request bodies are size-bounded; passive detection was added for a
  Qdrant collection wiped out from under a surviving `state.db` (`kb_qdrant_points_deficit`
  in `/status`/`/metrics`) (fix #154, fix #163, fix #205).
- Config provenance drift, a reranking `candidate_limit` bound, `min_score`
  documentation, and a schema-fingerprint collision were fixed together (fix #137,
  fix #144, fix #149, fix #152).

### Indexing and retrieval correctness

- Webhook pushes, MCP/HTTP writes, and concurrent-write rebases now respect
  `indexing.include`/`exclude`/`exclude_files` the same way a full reconcile does
  (fix #278): a push, a write's own target path, or a rebase-pulled-in commit
  touching a non-indexable path (e.g. the default-excluded `README.md`) is no
  longer marked dirty, indexed, and counted as invalid — it is filtered out
  before it ever reaches the reindex queue, exactly as a reconcile would have
  ignored it. A glob-build error fails open (marks the paths unfiltered,
  logged loudly) rather than failing the webhook or the write.
- Strict-mode indexing no longer drops an entire batch when one rejection occurs, and
  embedding-dimension mismatches are now caught rather than silently corrupting the
  collection (fix #156, fix #159).
- Git-layer correctness fixes: an orphaned commit sha, a stale content-hash race, and
  mishandling of non-ASCII paths in diff output (fix #140, fix #142, fix #143).
- MCP `search` filter, casualty-reporting, and path-length surface cleanup (fix #148,
  fix #151, fix #153).
- Wiki-style `[[link]]` rendering fixed in the web UI graph, and `/api/graph` node
  count capped (fix #170, fix #174).
- `validation.lint_command` is now bounded by a configurable timeout, so a hanging
  external linter can no longer stall the whole indexing pipeline (fix #146).

### Accessibility and UI

- Document navigation links in the web UI now carry real `href`s, restoring keyboard
  and assistive-technology navigation (fix #165).

### Earlier structural changes worth knowing about

These predate the `[Unreleased]` window above but are still the kind of thing an
operator upgrading an old deployment needs to know happened at some point:

- **Hybrid sparse+dense retrieval with RRF fusion** (#59) — added a `sparse` named
  vector alongside `dense`; an existing pre-hybrid collection (single unnamed vector)
  needs a one-time `md-kb-rag index --full` to migrate to the named-vector schema.
- **Relative-path indexing** (#58, part of a broader shared-retrieval-core refactor)
  — internal state moved from absolute to KB-relative paths.
- **Directory-cascading `.kb-schema.yaml` support** — every indexed file gained a
  `schema_hash` fingerprint column (added automatically via a guarded
  `ALTER TABLE ... ADD COLUMN`, no manual migration step); the first index run after
  upgrading to a version with schema support revalidates every file once to backfill
  it, and is also the run where every document's `domain` is (re)computed from its
  folder rather than trusted from frontmatter. See [Backward compatibility and
  upgrade note](deploy/USAGE.md#backward-compatibility-and-upgrade-note) in
  `deploy/USAGE.md` for the full detail.

[Unreleased]: https://github.com/St0nefish/mcp-md-wiki/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/St0nefish/mcp-md-wiki/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/St0nefish/mcp-md-wiki/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/St0nefish/mcp-md-wiki/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/St0nefish/mcp-md-wiki/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/St0nefish/mcp-md-wiki/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/St0nefish/mcp-md-wiki/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/St0nefish/mcp-md-wiki/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/St0nefish/mcp-md-wiki/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/St0nefish/mcp-md-wiki/releases/tag/v0.1.0
