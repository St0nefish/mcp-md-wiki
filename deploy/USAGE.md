# Usage Guide

This guide explains how to set up a markdown knowledge base for mcp-md-wiki, how documents are processed, and how to configure the system for your project.

## Knowledge Base Structure

A knowledge base is a directory of markdown files. Each file should have YAML frontmatter at the top with metadata about the document. The indexer walks the directory recursively, validates frontmatter, chunks the content, generates embeddings, and stores everything in Qdrant for semantic search.

### Sample Document

Every document in your knowledge base should look like this:

```markdown
---
title: Deploying with Docker Compose
description: Step-by-step guide to deploying services with Docker Compose.
type: guide
tags:
  - docker
  - deployment
status: active
---

## Deploying with Docker Compose

Your markdown content goes here. Use headings, code blocks, lists —
any standard markdown.

## Section Two

The chunker splits at heading boundaries, so each major section
becomes part of a chunk.
```

A complete sample file is available at [`docs/sample-document.md`](../docs/sample-document.md). Note there's no `domain:` key — in a knowledge base whose root schema derives `domain`, it isn't author-written frontmatter; see the note below.

**Frontmatter fields used by the system:**

| Field | Purpose |
|---|---|
| `title` | Document title (stored as Qdrant payload) |
| `description` | Summary text; optionally prepended to every chunk for better embedding context |
| `type` | Document type (e.g. `guide`, `reference`, `runbook`); filterable in MCP search |
| `domain` | **Not a frontmatter field when the root schema derives it** (`derived: {domain: {from: path_segment, index: 0}}`): then it is set from the document's top-level folder — see below. Filterable in MCP search either way |
| `tags` | List of tags; filterable in MCP search (match-any) |

**Derived fields are set from the path, not authored.** Derivation is opt-in: the root `.schema.yaml`'s `derived:` block names the fields (see [Root-only blocks](#root-only-blocks-derived-and-root_edit)). With `derived: {domain: {from: path_segment, index: 0}}`, `domain` is computed from the document's top-level folder name (e.g. a file at `infrastructure/docker-compose.md` gets `domain: infrastructure`) and written into both the Qdrant payload and the SQLite metadata index — it is *not* read from a `domain:` key in frontmatter. If a document carries one anyway, it's overwritten on the next index run and the server logs a warning when the two disagree. Documents with no such folder (sitting directly at the knowledge-base root, for index 0) get no value at all. Filtering works as for any field: `search(filters={"domain": ...})` — whether ranking or enumerating — and the CLI's `--domain` flag. A write whose frontmatter carries a derived field is refused (`rule: "derived"`), while indexing and `validate` still accept existing documents that have one; a schema rule that makes a derived field `required`, or gives it a `default`, is ignored, so it is never demanded of an author nor filled in. Without a `derived:` block nothing is derived.

You can add any other fields you like. Every chunk's Qdrant payload carries the whole frontmatter under an `fm` key (values of declared fields written as their declared type — integers as integers, dates as RFC 3339 UTC), but only fields with a payload index — `indexed: true` in a schema, or listed in `frontmatter.indexed_fields` — can be filtered by `search` with a `query`. All frontmatter fields are also stored (as JSON, and projected into a filterable dot-path index) in the state DB, so any field — indexed or not — can be filtered, ranged, and sorted on via `search`'s enumeration mode (omit `query`). Whether a field can be ranged depends on its declared type: `integer`/`number`/`boolean` and `date`/`timestamp` (compared as epoch seconds, so `{"gte": "2024-01-01"}` works) can be; a `text` or `enum` field cannot, even when it holds a number; an undeclared field can when its value is a number or boolean.

## How Chunking Works

Documents are split into chunks before embedding. The chunker is **section-aware** — it uses markdown headings as natural boundaries rather than blindly splitting at character counts.

### The Algorithm

1. **Split at headings** — The document body is divided into sections at each heading, detected the way CommonMark parses markdown (via pulldown-cmark): ATX headings (`## Title`) and setext headings (`Title` on a line above `===` or `---` — so a paragraph directly above a `---` rule becomes a heading) count; `#` lines inside fenced or indented code, HTML blocks, blockquotes or list items do not, and neither do `#tag` lines or runs of 7+ `#`. Each section includes its heading plus all content until the next heading. Heading text (used in breadcrumbs and heading metadata) is the rendered plain text with invisible characters such as soft hyphens removed, capped at 200 characters (zero-width joiners, direction marks and variation selectors, which are kept in the stored text, don't count toward the cap).

2. **Accumulate sections** — Sections are greedily combined into chunks. The chunker adds sections to the current chunk as long as the total stays under `target_chunk_size` (default: 1000 characters). With `chunking.heading_metadata` on, this step is skipped: sections are never combined, so every chunk lies within a single heading's own section (a heading with no text before its first sub-heading becomes a small chunk of its own), and `target_chunk_size` has no effect.

3. **Flush on overflow** — When adding the next section would exceed `target_chunk_size`, the current chunk is finalized and a new one starts.

4. **Force-split oversized sections** — If a single section exceeds `max_chunk_size` (default: 1500 characters), it is split further by a secondary markdown-aware text splitter. Small fragments (under 200 characters, e.g. a lone heading) are merged into adjacent chunks to avoid orphaned headings (with `chunking.heading_metadata` on, only into chunks of the same section).

5. **Prepend description** — If `chunking.prepend_description` is enabled (default: `true`) and the document has a `description` frontmatter field, that description is prepended to every chunk. This gives the embedding model context about what the chunk relates to. `chunking.embedding_prefix_field` names a different frontmatter field to use in its place and, when set, lets a document with no body text of its own be indexed as one chunk of that field's text. The prefix (and the heading breadcrumb `chunking.prepend_heading_path` adds) is for the embedding only: search snippets start at the chunk's own text.

### Example

Given a document with three sections of ~400 characters each and `target_chunk_size: 1000`:

- Sections 1 + 2 (800 chars) fit together → **Chunk 0**
- Section 3 (400 chars) alone → **Chunk 1**

### Tuning Chunk Size

```yaml
chunking:
  target_chunk_size: 1000   # ideal chunk size (characters)
  max_chunk_size: 1500      # hard upper limit
  prepend_description: true # prepend description to every chunk
  # embedding_prefix_field: summary  # use this frontmatter field instead of `description`;
  #                                  # also indexes documents with no body (one chunk of its text)
```

- **Smaller chunks** (500–800) → more precise search results, more vectors, higher storage/compute cost.
- **Larger chunks** (1500–2000) → broader context per result, fewer vectors, may dilute relevance.
- `target_chunk_size` should be ≤ `max_chunk_size`. The target controls when new chunks start; the max controls when oversized sections are force-split.
- **Reranking** has its own per-document byte budget, `reranking.max_document_bytes` (default `6144`), separate from `max_chunk_size` — chunks get a description and heading breadcrumb prepended after chunking, so enriched chunk text routinely exceeds `max_chunk_size` before it ever reaches the reranker. See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) under "Reranking returns 500 on every request".

## Frontmatter Validation

Configure which frontmatter fields are required, which are indexed for filtering, and what defaults to apply.

**This whole section describes the deprecated way to do it.** The `frontmatter` block below lives in `config.yaml`, which is deployment config on the container host — not part of the knowledge base's own git repo. Prefer a root `.schema.yaml` (see [Directory Schemas](#directory-schemas-schemayaml) below): it's the same mechanism every subdirectory already uses, it travels with the KB wherever it's cloned or served, and it's the one level `update_schema` can actually edit for you. `config.yaml`'s `frontmatter` block still works — it's consulted only when the knowledge base has no root `.schema.yaml` at all — but every build logs a warning while it's in use, and once you add a root `.schema.yaml`, this block stops applying (see [Backward compatibility and upgrade note](#backward-compatibility-and-upgrade-note)).

### Sample Config

```yaml
frontmatter:
  # Files missing these fields are skipped during indexing (with a warning).
  required:
    - title
    - description
    - type

  # These fields get Qdrant payload indexes (on `fm.<field>`), so they can be
  # filtered with a query.
  # The MCP search tool can filter on domain, type, and tags (domain is derived
  # from the folder only when a root .schema.yaml declares it under `derived:`).
  indexed_fields:
    - type
    - domain
    - tags
    - status

  # Auto-injected if missing from a file's frontmatter.
  defaults:
    status: "active"

  # Closed-set (enum) enforcement. Maps a field to its exhaustive list of
  # allowed values; a present field whose value isn't in the list fails
  # validation. Absent fields are governed by `required`, not here. Leave a
  # field out of this map to keep it open-ended (e.g. tags). A field a root
  # .schema.yaml derives (`derived:`, e.g. domain) isn't author-set at all, so
  # it never belongs here (nor in `required` or `defaults`, which are ignored
  # for it).
  allowed:
    type: [guide, reference, research, config, troubleshooting, architecture, project, decision-record, migration]
    status: [active, draft, archived]

validation:
  enabled: true     # set false to skip all frontmatter checks
  strict: false     # true = abort indexing on first invalid file
  lint_command: null # e.g. "markdownlint" to run an external linter
```

**What happens when validation fails:**

- `strict: false` (default) — invalid files are skipped with a warning; indexing continues.
- `strict: true` — the first invalid file aborts the entire indexing run.

With `validation.enabled: false`, frontmatter is still parsed — just not checked against `required`/`allowed`/lint rules — so Qdrant and the state DB's metadata index still reflect each file's actual frontmatter, rather than treating unvalidated files as fieldless.

`frontmatter.allowed` is enforced by both `mcp-md-wiki validate` and the MCP write tools. When a write tool rejects a document, it returns a structured error (`field_errors`) naming the offending field, the rule it broke (`required` / `allowed_value` / `lint` / `type_mismatch` / `closed_object`, or `derived` for an authored derived field such as `domain`; past 100 errors, one final `too_many_errors` entry counts the rest), and — for closed-set fields — the value it `got` versus the values it `expected`, so an agent can fix and retry without guessing.

Run `mcp-md-wiki validate` to check all files without indexing — useful for CI or pre-commit hooks.

## Directory Schemas (`.schema.yaml`)

The `frontmatter` block above is the deprecated, single, global rule set. `.schema.yaml` is the non-deprecated replacement, and it isn't limited to subdirectories — a `.schema.yaml` at the knowledge-base root replaces `frontmatter` entirely (see [Root schema](#root-schema-schemayaml-at-the-kb-root) below). For a knowledge base where different folders need different fields — recipes need `planning.prep_minutes`, runbooks need `severity` — drop a `.schema.yaml` file into a directory. It governs that directory and everything beneath it, cascading like `CLAUDE.md`.

### Authoring

```yaml
fields:
  planning:
    type: object
    open: false          # reject undeclared keys under planning.* (default: true)
    fields:
      prep_minutes: { type: integer, indexed: true }
      effort:       { type: enum, values: [low, medium, high], indexed: true }
  tags:
    type: list
    values: [$values, dinner, quick]   # inherited values, then these — see below
```

Nested authoring (as above) and flat dot-paths (`planning.prep_minutes:`) are equivalent — both name the same field of the resolved schema tree.

A `list` field can describe its elements with `items:` (a scalar definition, or an `object` with its own `fields:`); `items` on a typeless field makes it a `list`, and `items` on any other type, or next to `fields:`, makes the file invalid. Paths use one grammar everywhere — `a.b` a child field, `a[]` a list's elements, `a[].b` a field of each element — so `npcs[].name:` as a key is the same field as `npcs: {items: {fields: {name: ...}}}`. Item definitions cascade like other fields, show up in `get_schema`, and are enforced on every element. Their fields are filterable as `npcs[].name` (any element), or all together within one element with a correlated filter such as `{"npcs[]": {"role": "guard", "level": {"gte": 3}}}`, in both modes; with a `query`, each sub-field named must be `indexed: true` (it then gets the payload index `fm.npcs[].name`).

**Types:** `text`, `integer`, `number`, `boolean`, `enum`, `list`, `date` (`YYYY-MM-DD`), `timestamp` (RFC 3339), `object`. Types are strictly enforced with no coercion (`prep_minutes: "45"` fails against `type: integer`); the one allowance is that `integer` accepts a whole number written as a decimal (`3.0`, not `3.5`). Undeclared fields are never type-checked and remain legal.

**Nested and list validation.** Validation walks the schema tree. A nested `required` field is required only when its parent is present: with `planning.effort` required, a document with no `planning` (or `planning: null`) passes, while `planning: {}` fails; top-level required fields are always checked. A nested `default` creates its parent, so it makes the parent's other required children apply too. `open: false` is enforced at any depth, inside list elements included. Each list element is checked against `items` (type, `values`, and an object element's own `required`/`open`/children), and errors name the element by index — `npcs[2].name`. Defaults are not applied inside list elements.

**Lint warnings.** A definition that loads but is probably a mistake is reported as a warning, never an error: a `default` that fails the field's own `type` or `values`, `values` on an `object` or `boolean` field, a `default` under a list's `items` (defaults are never applied to list elements), and a top-level field whose name the search index uses for its own payload keys (`file_path`, `mtime`, `chunk_index`, `text`, `text_body_offset`, `line_start`, `line_end`, `path_ancestors`, the `heading_*`/`section_*` keys, and `fm`). Cascade checks compare a file with what its directory inherits: a `type` changed to a different kind of value (below), `removed: true` on a field no parent declares, `exclude_values` naming a value the field does not have there (or on a field with no value set), and `values`/`exclude_values` that no longer permit the inherited default. The server logs them, naming the scope, once at startup and in `mcp-md-wiki validate`, then only the ones a schema rebuild newly introduces; `update_schema` returns them in its result's `warnings`.

A field definition can't declare both a scalar `type` and nested `fields:` — a field is either a value or a container, not both. `type: object` is the exception, since `object` inherently means "has nested fields." `update_schema` rejects this the same way a hand-edited `.schema.yaml` does.

Declaring the same path twice in one file — once under a nested `fields:` and once as a flat dot-path key (`planning.method:` next to `planning: {fields: {method: ...}}`) — makes the file invalid (see [Invalid schema files](#invalid-schema-files)), because the two spellings are the same field and only one could win. `update_schema` addresses a nested field by its path (`planning.method`, `npcs[].name`) and edits it where it lives, nested or flat; `add_values`/`set_field`/`patch_field` on a path whose parents don't exist yet create those parents as `type: object` fields (`type: list` before a `[]`).

**`values:` without a `type:` is enforced leniently.** A field declaring `values:` *and* `type: enum` is checked strictly — any value outside the list fails, whatever its YAML type. A field declaring `values:` with **no** `type:` exempts non-string values from the check, so `status: 3` passes a `values: [active, draft]` list that `status: "retired"` would fail. That is deliberate: it preserves the behaviour of the pre-cascade global `frontmatter.allowed` map so existing deployments don't start failing, and it applies to any field authored that way — including in a `.schema.yaml`, not just the legacy `config.yaml` block. If you want a closed set actually enforced, declare `type: enum`.

`.schema.yaml` files themselves are not indexed as documents, and the document tools (`write_document`, `delete_document`, the web UI editor) refuse to write, move or delete one — edit them with `update_schema`, or in the knowledge base's git repository.

**Legacy file name.** Schema files used to be named `.kb-schema.yaml`. That name is still read everywhere `.schema.yaml` is, so an existing knowledge base keeps working with no change. The next `update_schema` in a directory still on the old name writes `.schema.yaml` and removes `.kb-schema.yaml` in the same commit, so knowledge bases migrate one directory at a time as they are edited (or all at once, by renaming the files in git yourself). A directory holding **both** names is an invalid schema file — the server never picks one — until they are merged into `.schema.yaml`. A directory move carries whichever name it finds.

### Cascade and merge rules

- The **set** of fields unions across levels.
- **Merging is per attribute, not per field.** A field redefined at a deeper level overrides only the attributes it explicitly writes (`type`, `required`, `indexed`, `default`, `open`, `values`) — every attribute it leaves unwritten still inherits from the nearest ancestor that declared this same field. A `recipes/` scope that writes only `values: [recipe]` for `type` does not reset that field's `required`/`indexed`/`default` to nothing; it only changes `values`. This is deliberate: the previous rule (a redefinition replacing the whole definition wholesale) meant a deeper scope narrowing one attribute silently discarded every other attribute the root had set for that field, with nothing reported — a real footgun for a field like `tags` that nearly every domain redeclares just to set its own `values`.
- **`values` is the one attribute with an in-band way to request a merge instead of a plain override**, via a `$values` placeholder inside the list — see below. Every other attribute either inherits wholesale (unwritten) or overrides wholesale (written); there is no partial merge for them.
- **`exclude_values: [...]` narrows an inherited set** without restating it: the resolved values are what the declaration's own `values` (with its `$values` splice) give, minus these — so a value in both lists is excluded, and on a field with no value set it does nothing (on one nothing above declares, it does not even declare the field). `$`-prefixed entries make the file invalid. `update_schema`'s `remove_values` writes it when the value is inherited rather than listed in the directory's own file, and `add_values` of an excluded value drops the exclusion.
- **`removed: true` deletes an inherited field** — and everything nested under it — from this directory and all below it (`status: {removed: true}`, `planning.effort: {removed: true}`, `npcs[]: {removed: true}` for a list's element schema). A deeper directory may declare the field again, starting from nothing. A removing declaration carries no other key; anything next to it makes the file invalid.
- **Only same-kind type changes are meant to cascade.** A directory may retype an inherited field within one kind — `text`, `enum`, `date` and `timestamp` are all a string; `integer` and `number` are both numeric — but a change to another kind (scalar ↔ `list`, scalar ↔ `object`, `list` ↔ `object`, anything ↔ `boolean`) makes documents that are valid in the parent invalid below it. That is a lint warning for now, not an error.
- `removed`, `exclude_values` (and `items`) are unknown to older servers, which refuse the whole schema over them: deploy the version that reads them before writing them, and take them out before rolling back. They change the schema fingerprint only through their effect on the resolved rules, so a knowledge base that does not use them is not reprocessed.
- Top-level folder names are the KB's areas (what a `domain` derived with `index: 0` holds — see [Root-only blocks](#root-only-blocks-derived-and-root_edit)); the MCP server's dynamic instructions list them from a directory read. Filtering on a derived field with a query needs it indexed — either via `frontmatter.indexed_fields` (deprecated fallback) or an `indexed: true` entry for it in a root `.schema.yaml`. If you migrate off `config.yaml`, remember to declare it explicitly — it does not carry over automatically.

#### Per-directory near-duplicate override (`dedup:`)

Alongside `fields:`, a `.schema.yaml` may set a `dedup:` block that overrides the global `write.dedup_enabled` / `write.dedup_threshold` for that directory and everything beneath it. This is for structurally templated folders (`food/plans/`, `food/recipes/`) whose documents are legitimately near-identical and would otherwise trip the [near-duplicate check](#the-tools) on every create:

```yaml
dedup:
  enabled: false     # no near-duplicate check on create in this subtree, or
  threshold: 0.95    # check, but refuse only at cosine >= 0.95 (range 0.0–1.0)
```

Both keys are optional and cascade independently, nearest scope winning; a key no schema in the chain sets falls back to the global `write.*` value. A threshold outside 0.0–1.0, a wrong-typed value, or an unknown key under `dedup:` makes the file invalid like any other schema error (see [Invalid schema files](#invalid-schema-files)). The block is hand-edited — `update_schema` has no operation for it, but it preserves an existing block when it rewrites the file — and `get_schema` reports the effective override when one is set. It applies to creates only (edits and moves never run the check) and, unlike `fields:`, does not affect the schema fingerprint, so changing it revalidates nothing.

#### Root-only blocks: `derived` and `root_edit`

Two blocks set corpus-wide policy, and only in the **root** `.schema.yaml` (anywhere else they are ignored, with a lint warning). Both are absent by default, both are hand-edited (`update_schema` preserves them but cannot write them), and every directory inherits the root's:

```yaml
derived:
  domain: { from: path_segment, index: 0 }   # set `domain` from the top-level folder
root_edit:
  require_ack: true                           # root edits need acknowledge_root_change: true
  policy_doc: meta/schema-tag-policy.md       # optional; named in the refusal
```

- **`derived`** — fields set from the document's path rather than its frontmatter: `index: n` is the `n`-th directory, 0 being the top-level folder (the file name never counts); a document with no such directory gets no value. See [Sample Document](#sample-document) for how a derived field behaves on write, in validation and in search. It is part of the schema fingerprint (only when non-empty), so adding or changing it reprocesses every document — a metadata and Qdrant payload refresh in place, not a re-embed (#351).
- **`root_edit`** — with `require_ack: true`, `update_schema` refuses `add_values`/`set_field`/`patch_field`/`remove_field` on the root (or a batch holding any of them) unless `acknowledge_root_change: true` is passed (`remove_values` and `dry_run` are exempt). Without the block root edits are not guarded. Not part of the fingerprint.

The README's [schema reference](../README.md#root-only-blocks-derived-and-root_edit) lists the validation limits.

#### The `$values` placeholder

Closed value sets (`type: enum`, or `type: list` with `values:`) have a merge mode of their own, because "replace" and "extend" are both legitimate things to want from a deeper scope and only the author knows which. The model is the shell `PATH` idiom:

```sh
PATH=$PATH:/usr/local/bin     # inherit, then add
PATH=/only/this                # replace outright
```

```yaml
values: [$values, one, two]    # inherit, then add
values: [one, two]             # replace outright
```

- **Omitting `$values` replaces the inherited set outright — this is the default**, the same way `PATH=/only/this` clobbers rather than extends. There is no implicit merging; a `values:` list you write is the complete set unless you say otherwise.
- **`$values` inside the list splices the inherited set in at that exact position.** Position is meaningful, same as `$PATH` in a shell assignment: `[$values, one, two]` puts inherited values first, `[one, two, $values]` puts them last, `[one, $values, two]` puts them in the middle.
- The result is **deduplicated**, keeping each value's first occurrence — a value listed both explicitly and inherited appears once.
- `$` is a reserved prefix inside a `values:` list. Any other `$`-prefixed token (`$value`, `$parent`, a typo of `$values`) is a hard parse error naming the offending token, never a silently-accepted literal value — a typo here degrading into "just another permitted tag" is exactly the kind of quiet failure this project avoids elsewhere.
- **`$values` with nothing to inherit** (no ancestor scope declares any `values` for this field, or there is no ancestor definition at all) resolves to contributing *no* values — a loud warning is logged naming the scope and field — rather than silently falling back to "no values declared at all." The field ends up with whatever literal values remain in the list (or a totally empty, closed set if the sentinel was the only token), not an unconstrained one: an empty closed set fails the moment a document sets the field, which is a visible, immediate signal that something upstream is missing; treating the whole `values:` declaration as absent would instead silently stop enforcing the field at all. Declare `values` on an ancestor, or drop the sentinel, to clear the warning.
- **`extend: true` is deprecated** — it was the mechanism before `$values` existed, and is kept only so schema files written before this change keep parsing and cascading identically. `extend: true` behaves exactly like a leading `$values` (`values: [$values, ...]`); using it logs a warning naming the schema file. New schemas should write `$values` directly. Declaring both `extend: true` and an explicit `$values` on the same field is a parse error — the two ways of saying "inherit" must not be able to disagree about where the inherited values land.

### Worked example: a three-level cascade

The rules above are easiest to check against a real, end-to-end example. Take a knowledge base with a root schema, a `food/` schema that both adds a field and extends an inherited value list, and a `food/recipes/` schema that narrows one field's `values` without touching its other attributes.

**Root `.schema.yaml`** (at the knowledge-base root):

```yaml
fields:
  title:       { type: text, required: true }
  description: { type: text, required: true }
  type:        { type: enum, required: true, indexed: true, values: [guide, reference, howto, recipe] }
  status:      { type: enum, indexed: true, values: [draft, active, archived], default: active }
  tags:        { type: list, indexed: true, values: [reference, howto] }
```

Resolved at the KB root — every field's `declared_in` is `/` (the root), since nothing has been inherited yet:

| Field | Type | Required | Indexed | Values | Default |
|---|---|---|---|---|---|
| `title` | text | true | false | — | — |
| `description` | text | true | false | — | — |
| `type` | enum | true | true | `guide, reference, howto, recipe` | — |
| `status` | enum | false | true | `draft, active, archived` | `active` |
| `tags` | list | false | true | `reference, howto` | — |

**`food/.schema.yaml`** — adds a new field (`cuisine`) and extends the inherited `tags` vocabulary rather than replacing it:

```yaml
fields:
  cuisine: { type: text, indexed: true }
  tags:    { values: [$values, dinner, quick] }
```

Resolved for anything under `food/` (merged onto the root's resolved schema above — everything not re-declared here still inherits from it verbatim):

| Field | Type | Required | Indexed | Values | Default | Declared in |
|---|---|---|---|---|---|---|
| `title` | text | true | false | — | — | `/` (root) |
| `description` | text | true | false | — | — | `/` (root) |
| `type` | enum | true | true | `guide, reference, howto, recipe` | — | `/` (root) |
| `status` | enum | false | true | `draft, active, archived` | `active` | `/` (root) |
| `tags` | list | false | true | `reference, howto, dinner, quick` | — | `food/` |
| `cuisine` | text | false | true | — | — | `food/` |

`tags`' merged `values` list is `reference, howto, dinner, quick` — the inherited pair first (the position `$values` sits at in the list), then the two new literals, deduplicated. `type`/`status`/`title`/`description` pass through unchanged because `food/.schema.yaml` never mentions them at all: per-attribute inheritance means a scope that redeclares one field has no effect on every *other* field.

**`food/recipes/.schema.yaml`** — redefines `type`'s `values` wholesale (no `$values`, so this **replaces** rather than extends) and declares a nested `planning` object, reusing the [Authoring](#authoring) example above:

```yaml
fields:
  type:
    values: [recipe]
  planning:
    type: object
    fields:
      prep_minutes: { type: integer, indexed: true }
      effort:       { type: enum, values: [low, medium, high], indexed: true }
```

Resolved for anything under `food/recipes/` — the final, fully-merged schema a document there actually validates against:

| Field | Type | Required | Indexed | Values | Default | Declared in |
|---|---|---|---|---|---|---|
| `title` | text | true | false | — | — | `/` (root) |
| `description` | text | true | false | — | — | `/` (root) |
| `type` | enum | **true** | **true** | **`recipe`** | — | `food/recipes/` |
| `status` | enum | false | true | `draft, active, archived` | `active` | `/` (root) |
| `tags` | list | false | true | `reference, howto, dinner, quick` | — | `food/` |
| `cuisine` | text | false | true | — | — | `food/` |
| `planning` | object | false | false | — | — | `food/recipes/` |
| `planning.prep_minutes` | integer | false | true | — | — | `food/recipes/` |
| `planning.effort` | enum | false | true | `low, medium, high` | — | `food/recipes/` |

`type` is the wholesale-redefinition case the per-attribute merge rule exists for: `food/recipes/.schema.yaml` writes *only* `values: [recipe]` — no `type:`, `required:`, or `indexed:` — and the resolved field still comes out `required: true, indexed: true`, inherited from the root's original declaration. Under the old whole-definition-replacement rule this narrowing would have silently reset `required`/`indexed` to their defaults (`false`); per-attribute merging is precisely what makes narrowing one attribute safe without restating every other one. `declared_in` still moves to `food/recipes/`, though, because that scope's schema is the one that most recently *mentioned* `type` — provenance tracks the nearest scope that touched a field, not which attributes it actually changed.

Calling `get_schema` for a document in that directory (e.g. `food/recipes/lasagna.md`) returns exactly this merged view, with provenance per field. `fields` is an object keyed by dot-path with one entry per row of the table above (two are shown below), and an entry carries only what constrains a document: `type` and `values` when set, `required` and `indexed` when `true`, `default` when there is one, `open` only as `false` on an object that refuses undeclared keys, and `declared_in`:

```json
{
  "path": "food/recipes/lasagna.md",
  "fields": {
    "type": {
      "type": "enum",
      "required": true,
      "indexed": true,
      "values": ["recipe"],
      "declared_in": "food/recipes/"
    },
    "tags": {
      "type": "list",
      "indexed": true,
      "values": ["reference", "howto", "dinner", "quick"],
      "declared_in": "food/"
    }
  }
}
```

**The deprecated equivalent.** `food/.schema.yaml`'s `tags` redefinition above could also have been written with the deprecated `extend: true` flag instead of an explicit `$values` sentinel, with an identical result:

```yaml
tags:
  values: [dinner, quick]
  extend: true
```

`extend: true` is a shorthand for a leading `$values` — internally it becomes `values: [$values, dinner, quick]`, the same list spliced the same way — but using it logs a warning naming the schema file, since `$values` is the non-deprecated way to say the same thing. New schemas should write `$values` explicitly, as in the worked example above.

### Invalid schema files

Every `.schema.yaml` in the indexed tree that is present must be valid — a root one is optional. Hidden directories, and directories whose every document `indexing.exclude` rules out (for example `templates/**`), are not part of the schema tree: a schema file there is never read or validated, and changing it triggers nothing (a directory move that would bring one into the schema tree checks it first, below). A file is invalid when it can't be read, is larger than 256 KB (refused on its file size alone, never read or parsed), doesn't parse (unknown key, wrong type, a bad `dedup:` block), or contradicts itself. An invalid file is never loaded; it never silently falls back to the parent's rules, and there is no partial schema with one subtree switched off.

- **Startup:** the server refuses to start, with an error listing every invalid file and why. `mcp-md-wiki index` (incremental or `--full`) aborts the same way before touching the index, and `mcp-md-wiki validate` lists them under `SCHEMA ERRORS` and exits non-zero, `--strict` or not. Run `validate` before deploying a schema change by hand.
- **Running server:** an invalid file arriving later — pushed to the git host and delivered by the webhook, or found by a reconcile — is refused. The server keeps enforcing the last schema that loaded cleanly, indexes nothing until the file is fixed (writes still commit, and are indexed by the reconcile the fix — or the first rebuild that succeeds afterwards — triggers), and logs the refusal at error level on every reconcile sweep, and each time a write's indexing run is dropped over it. Moving a directory that carries an invalid schema file is refused, with nothing moved: the check covers a file the schema tree reads at the move's source or would read at its destination, one coming out of a hidden or excluded directory included. `/status` shows it as `schema_error` (since when, plus every file's `path` and `reason`) and `/metrics` as `kb_schema_invalid` / `kb_schema_invalid_files`. `/health` stays healthy, since the server is still serving correctly under the previous schema.

`update_schema` cannot produce an invalid file: it re-parses, self-checks and size-checks what it is about to write. It also cannot edit a file that has already gone invalid on disk — fix that one in the git repository. A symlink or other non-regular entry named `.schema.yaml` is not a schema file: neither the schema walk nor `update_schema` follows it.

### Root schema (`.schema.yaml` at the KB root)

Every level of the cascade — including the root — is a `.schema.yaml`. A root schema file is authored exactly like any other: drop one at the top of the knowledge base and it governs every document that no deeper scope claims, the same as a `.schema.yaml` in any subdirectory.

**A root `.schema.yaml`, when present, REPLACES `config.yaml`'s `frontmatter` block outright — it does not merge with it.** This is deliberate, not an oversight: a schema describes the knowledge base's own content rules, and once the KB carries its own root rules, they must not be silently blended with whatever `frontmatter` block the current deploying host's `config.yaml` happens to declare — that would mean the same KB validates differently depending on where it's hosted. So:

- **No root `.schema.yaml` anywhere** — `config.yaml`'s `frontmatter` block is used as the root schema, exactly as before. This is the deprecated fallback described above; it still fully works, but every index run logs a warning naming it.
- **A root `.schema.yaml` exists** — it is the entire root schema. Anything `config.yaml`'s `frontmatter` block still declares (`required`, `indexed_fields`, `defaults`, `allowed`) is ignored for root purposes unless the same field is *also* declared in the root `.schema.yaml`. Every index run logs a warning naming this too, so the interaction is never silent.

Either way, `get_schema` (omit `path` for the root) tells you exactly what's in effect and where each field came from — `/` for a root rule, whether it comes from a root schema file or from the deprecated `config.yaml` fallback.

**Migrating an existing deployment:** translate `config.yaml`'s `frontmatter` block into `.schema.yaml` field syntax (see [Authoring](#authoring) above) and commit it as `.schema.yaml` at the knowledge-base root. Do this *before* or *at the same time as* removing anything from `config.yaml` — since the two don't merge, an incomplete root file written first (with the config block still present) can quietly narrow root's effective rules to only what the config block still contributes, until the root file catches up. `required` fields become `required: true`; `indexed_fields` become `indexed: true`; `defaults` become `default: <value>`; `allowed` becomes `values: [...]` **without** a `type:` — adding `type: enum` changes enforcement strictness (see [Authoring](#authoring) above) and is a separate decision, not a mechanical translation. If a subdirectory's own `.schema.yaml` already redeclares a field the root also declares, double-check after migrating that the subdirectory's definition is still what you want — merging is per attribute (see [Cascade and merge rules](#cascade-and-merge-rules) above), so any attribute the subdirectory's redefinition never mentioned will start inheriting whatever the new root file says about it, even though it did not before the root file existed.

### Backward compatibility and upgrade note

Under the hood, each indexed file now also tracks a `schema_hash` fingerprint (a new `indexed_files` column, added automatically via a guarded `ALTER TABLE ... ADD COLUMN` — no manual migration step). The incremental indexer skips a file only when both its content hash *and* schema fingerprint are unchanged, since editing a schema doesn't touch a document's bytes. Practical consequences:

- The **first index run after upgrading** to a version with schema support revalidates every file once, to backfill the fingerprint.
- **A schema edit never re-embeds by itself (#351).** An unchanged document under an edited schema is revalidated and its metadata refreshed; when the edit changes what lands in its Qdrant payload (a field `default`, the root `derived` block, or a `type` change that writes the value differently, such as `text` → `integer`) the payload is updated in place. A second column, `payload_hash`, tracks that part; upgrading adds it empty, which is read as "current" until the next schema edit, so the upgrade itself re-embeds nothing and writes nothing to Qdrant. Exception: with `chunking.prepend_description` on (the default) a document's `description` ends up in the embedded chunk text, so a schema edit that changes the description a document gets from a `description` default (added, changed or removed, for a document without its own) re-embeds that document.
- **Derivation is opt-in (#345).** Earlier versions always derived `domain` from the top-level folder and always guarded root `update_schema` edits. Both now come only from the root `.schema.yaml`'s [`derived:` and `root_edit:` blocks](#root-only-blocks-derived-and-root_edit); a knowledge base that relied on either must add them (`derived: {domain: {from: path_segment, index: 0}}`, and `root_edit: {require_ack: true}` with its own `policy_doc` if it has one) right after the new version is running — never before, since an older binary rejects the unknown keys, refusing the schema rebuild and failing to start on restart. Until they land, `domain` derivation and the guard silently stop: nothing is reindexed in the gap (without `derived` the fingerprint is unchanged), but a document written or reindexed meanwhile is stored without its derived `domain` until the block lands, and root edits are unguarded. Adding or changing `derived` changes the schema fingerprint, so every document it governs is reprocessed on the next reconcile, which is when its derived fields get (re)computed from its folder and written to Qdrant and the state DB — see [Sample Document](#sample-document) above. If a document's old, hand-authored `domain:` disagreed with its folder, its effective value changes at that point, and any saved `search` filters built around the old value will need updating. Remove now-redundant `domain:` keys from your frontmatter — they're overridden either way.
- Editing a **root-level** schema revalidates the entire knowledge base on the next run.

If you only need to rebuild the document metadata projection backing `search`'s enumeration mode without a full reindex, `mcp-md-wiki reproject-fields` does that from the frontmatter JSON already stored in the state DB, reading each document under its governing `.schema.yaml` (it refuses to run while a schema file is invalid) — no markdown re-read, no re-embedding. You rarely need it by hand: when an upgrade changes the projection rules (`state::PROJECTION_VERSION`, recorded in the state DB's `PRAGMA user_version`), the server's first start and every `index` run reproject automatically before serving or indexing, and the first start after the #349 upgrade also rebuilds the `document_fields` table, whose key gained an `elem` column. It's safe to run against a live server: each document's frontmatter is re-read inside the same transaction that rewrites it, so it retries past contention with a running index or write tool rather than reverting a concurrent update. A document whose stored frontmatter is unparseable is skipped with a warning instead of aborting the run, and the command reports how many documents were reprojected. Note also that a full reindex (`index --full`) clears the metadata index along with the vector collection, so a file deleted from disk since the last full run can't leave a phantom entry behind in that projection.

Declared fields also get typed Qdrant payload indexes on their `fm.` payload key (`fm.tags`, `fm.npcs[].role`): Integer/Float/Bool for numeric and boolean fields and Datetime for `date`/`timestamp` fields, instead of a blanket Keyword index. Query-mode `search` filters run against Qdrant, so a range filter (`gte`/`lte`/`gt`/`lt`) on a field there needs this — an unindexed field is rejected by name rather than filtered slowly. Enumeration mode (no `query`) filters against the SQLite `document_fields` projection instead, which every frontmatter field lands in regardless of `indexed: true`, so its range filters need no Qdrant index at all. The same Qdrant indexing applies to the built-in `mtime` index used by `search`'s `modified_after`/`modified_before` filters in query mode. Every startup and indexing run reconciles the indexes with the collection: a missing index is created, one whose kind no longer matches the declared type (the type changed) is deleted and recreated, and an unprefixed index an older version left on a declared field's name is dropped — no manual step. If a payload index still fails to create, it's logged as an error but never aborts startup or indexing; a query-mode filter on that field is still accepted (the schema still declares it indexed) and returns correct results, just more slowly via a full scan, and `/status` (`payload_indexes`, keyed `fm.<field>`) shows the failure until a later run succeeds.

## Agent Write Tools

Beyond read-only search, the MCP server lets a connected agent **author the knowledge base directly**: `write_document` and `delete_document`. This turns the KB into a living document store that an assistant can curate as it learns, rather than a static index you maintain by hand.

### What a write call does

Both tools run the same pipeline server-side:

1. **Resolve and guard the path** — taken literally, relative to the KB root: a bare basename names a file at the root, it is never searched for the way `get_document` does. A leading `/` is also accepted, and means the KB root, not a filesystem path: a caller has no way to know where the KB actually lives inside the container, so `/food/chili.md` and `food/chili.md` resolve to the same file. `..` components and symlinked ancestors that escape the data root are still rejected — `/../x` is refused exactly like `../x` — as are paths that don't match `indexing.include` (a file the indexer would never pick up).
2. **Validate frontmatter** — required fields, `allowed` enums, and any `validation.lint_command`, against the *destination* directory's schema when the call also relocates the document. Failures come back as structured `field_errors` (see [Frontmatter Validation](#frontmatter-validation)) so the agent can self-correct.
3. **Format markdown** — a `.md` document is normalised in memory by rumdl's auto-fixes per `formatting.markdown` (on by default; a pure move is left alone, and a formatter failure never blocks the write). The result reports the rules that changed something as `formatted`.
4. **Write to disk** — in the container-owned KB clone, the formatted content.
5. **Commit with provenance** — the commit message gets `Tool: mcp-md-wiki` and `Operation: <tool>` trailers, authored under the `write.commit_author_*` identity. Tool-authored commits are trivially distinguishable from your own in `git log`.
6. **Push to the remote** — `add → commit → fetch → rebase → push`, so the KB's git host stays the source of truth. The write already brought the clone up to date before reading the document, under the same lock. If the push loses a race or the rebase conflicts, the write's own commit is dropped, the clone re-synced with the remote and the change re-applied (up to three attempts in all); one that no longer fits the fresh document, or loses the race every time, is refused as edited by someone else. Any other failure (the remote unreachable, a push a hook refuses) keeps the local commit and still reports success; the next write rebases and pushes it (see [Concurrent writers](../README.md#write)).
7. **Reindex** — queued, not run inline: the call returns once the push is done, and the single background worker that also serves the webhook indexes the path shortly after. Every git operation on the clone takes one lock, so a write and a webhook-triggered pull never touch it at the same time.

Each tool returns one compact JSON object: `path`, `action`, the document's new `version` (not for a delete) and, for an edit or a move, the unified `diff`. It never carries a commit SHA or git state; the [README](../README.md#write) lists every field.

### The tools

- **`write_document`** — upserts, edits, and/or moves a document, replacing the old `create_document`, `edit_document`, and `move_directory` tools:
  - **Full-replace** (`content`) — the whole file, including frontmatter. Creates `path` if it's new, replaces it if it already exists.
  - **Surgical** (`old_string` + `new_string`) — replaces a single unique occurrence instead of resending the whole file. Mutually exclusive with `content`.
  - **Move** (`new_path`) — relocates a document. Combines with either edit mode above (edit-then-move, one commit), or stands alone for a pure move — the server reads the current body itself and revalidates it against the destination schema. If `path` names a *directory* instead, `write_document` detects that and moves the whole subtree there in one commit, no `content`/`old_string`/`new_string` allowed — this replaces the old `move_directory` tool. Links pointing at whatever moved are rewritten either way.

  On create, it runs a **near-duplicate check**: it embeds the content and searches the collection; if an existing document scores at or above `write.dedup_threshold`, the write is refused and the close match is named. The score is always a **dense cosine similarity** — this check is pinned to dense-only retrieval with reranking detached, regardless of `search.hybrid` and `reranking.enabled`, because hybrid RRF scores (~0.01–0.03) and cross-encoder relevance scores are not on the same scale as the threshold. Pass `force_new: true` to create anyway. Disable the check globally with `write.dedup_enabled: false` (useful during bulk migrations), or per directory with a [`dedup:` block](#per-directory-near-duplicate-override-dedup) in its `.schema.yaml`, which also overrides `write.dedup_threshold`. The check fails open — if the embedder or Qdrant is unreachable, the write proceeds.

  Replacing (`content`) or moving an existing document requires `expected_version` — the `version` from a prior `get_document`. A replace built on an older version is three-way merged with whatever changed since (a clean merge is saved and flagged `merged_with_other_changes`; overlapping changes are refused), and a stale move is refused. The relative edit modes (`old_string`/`new_string`, `frontmatter_patch`, `append`) don't need it: they apply to the document as it is when the write runs, so another writer's change elsewhere in it is kept; a stale `expected_version` passed to one does not refuse it, it only flags the result `merged_with_other_changes`. A create (a path with no document) given an `expected_version` is refused as not found. An edit that leaves the document exactly as it was commits nothing and succeeds with no `diff`, and a document is capped at 512 KiB, the result of a relative edit included. See [Concurrent writers](../README.md#write) in the README for the full rules.

- **`delete_document`** — requires `expected_version` (a document changed since it was read is not deleted); removes the file, commits and pushes the deletion, then marks the path for the reindex worker, which purges the document's vectors from Qdrant and its row from the state DB (no full reindex needed). Links to it from other documents are left as they are; those documents are returned as `referencing_paths`.

### Schema tools

Two more MCP tools let a connected agent inspect and evolve the [directory schema cascade](#directory-schemas-schemayaml) itself, rather than working around it:

- **`get_schema`** — shows the fully merged rules governing a path (directory or document; omit `path` for the root), with per-field provenance naming the directory whose schema declared each field (`food/recipes/`, the root as `/`) — schemas are named by directory, never by file, in everything a model reads. Optional `fields` restricts the report to specific dot-paths; `values_only` limits it to fields with a closed value set; `values_in_use` adds the 20 most-used values (with document counts) of each open field and the fields documents under the path carry that no scope declares — the on-demand replacement for the vocabulary lines the server instructions used to carry. A derived field (the root schema's `derived:` block, e.g. `domain`) is never listed, even when a scope declares it (to index it, say). `compact: true` names each declaring directory once — a top-level `declared_in` map of directory to field names — instead of on every field.
- **`update_schema`** — edits a directory's `.schema.yaml` through constrained operations (`add_values`, `remove_values`, `set_field`, `patch_field`, `remove_field`) rather than free-form text. They go in `ops`, a list applied in order and **atomically** — validated once on the result and written as one commit, or not at all if any op fails (at most 50 per call). A values edit or patch on a field the directory itself removes is refused — re-declare it with `set_field`. `add_values` in a subdirectory whose schema has no `values` of its own for the field writes `[$values, ...new]`, so it extends the inherited set instead of replacing it, and keeps the inherited `type` (`enum` when no ancestor gives a type or values); a value the scope already inherits is not written again, and an excluded one has its exclusion dropped. `remove_values` of an inherited value writes `exclude_values` in the directory instead of failing. `patch_field` changes only the keys it is given (nested `fields` merge per child; `null` makes an attribute inherited again) and writes only what differs from the inherited definition. A directory still on the legacy `.kb-schema.yaml` name is migrated by the same commit (see [Legacy file name](#directory-schemas-schemayaml)). Before writing anything, the change is validated against every document already indexed under that scope, using the frontmatter stored in the metadata index — no markdown re-read. If any document would fail the new rules, the change is refused and they're listed; pass `force` to apply anyway, or `dry_run` to see the effect without writing. The rendered YAML is re-parsed before writing, so an unparseable schema can never be committed. Like the document write tools, the file is written temp-then-rename and committed and pushed; a full reconcile is then queued, which re-validates the documents the schema governs. When the root schema sets `root_edit: {require_ack: true}` (see [Root-only blocks](#root-only-blocks-derived-and-root_edit)), changing it with any op but `remove_values` (in a batch: if any op needs it) needs `acknowledge_root_change: true` (`remove_values` and `dry_run` are exempt), and the refusal names the block's `policy_doc` when one is set; without the block, root edits need no acknowledgement. A rewrite keeps the root file's `derived:` and `root_edit:` blocks as they are.

Both tools accept a partial directory for `path`, matching on trailing segments — e.g. `recipes` resolves to `lifestyle/kitchen/recipes` if that's the only scope ending in `recipes`. A unique match resolves silently; several matches are refused with the candidates listed rather than guessed at. Zero matches is not an error: the literal path is used, so `get_schema` reports whichever ancestor's rules govern it and `update_schema` introduces a schema for a directory that doesn't have one yet, which is the normal way to start one. Either tool takes `.` or `./` for the root and ignores a `.` segment or a doubled `/`.

### Configuration

The `write` section of `config.yaml` (see [config.example.yaml](config.example.yaml)) controls this behaviour:

```yaml
write:
  dedup_enabled: true            # near-duplicate check on write_document's create path
  dedup_threshold: 0.80          # dense cosine similarity at/above which a create is refused
  commit_author_name: "mcp-md-wiki"
  commit_author_email: "mcp-md-wiki@localhost"
```

For writes to push successfully, the container needs a writable, non-shallow clone of the KB and push credentials — i.e. `GIT_URL` set and `GIT_PULL_TOKEN` carrying a token with **write** access (read-only is enough for webhook pulls, but not for the write tools).

### Telling the agent what the KB is for

Server and tool descriptions are assembled from three layers, appended in this order:

1. **Compiled mechanics** — what's true of *every* deployment this binary could ever serve (how paths resolve, that there's no regex, what `write_document`'s parameters mean). Baked into the binary from `assets/mcp/`; you can't change this short of a fork.
2. **Config-derived mechanics** — short sentences generated from your live config and corpus: on `search`, quoted-phrase syntax (when `search.phrase` is effective) and the enabled granularities; in the server instructions, the top-level areas and one pointer to `get_schema` for field values and per-folder rules. Field vocabularies, scoped folders and authoring rules are not listed up front: `get_schema` serves them on demand, and a `search` filter or write that gets one wrong is refused with the options listed.
3. **Your knowledge base's own policy** — what this KB is for, what belongs in it, tagging conventions, writing style. This is yours to write, and it lives in the *served knowledge base itself*, not in `config.yaml`.

**Nothing about what a knowledge base is for, or what belongs in it, is compiled in or config-derived — that's layer 3, and it's entirely up to you to write.** One binary may serve several knowledge bases with contradictory policies (a durable-reference KB and a scratch-space KB, say), so the compiled and config layers can only ever state what's true of *every* KB the binary might serve. If you want the connected agent to know this KB holds durable reference knowledge only, or that it should tag things a certain way, or anything else about *this* KB specifically — write it yourself, in `<mcp.extensions_path>/` (default `meta/mcp`, relative to the knowledge base root):

- `server.md` — appended to the server instructions (layers 1+2 above).
- `tools/<tool>.md` — appended to that one tool's description, e.g. `tools/write_document.md`.

Both are ordinary indexed KB documents (frontmatter included, stripped before the body reaches a description) — so editing them is a normal `write_document` call, no ssh, no restart: the change is picked up on the next `mcp.metadata_refresh_secs` tick (default 300s), or immediately after a `POST /admin/reload`. Extensions are **append-only** — they can add policy but never suppress or contradict a compiled or config-derived sentence.

```yaml
# meta/mcp/server.md, in the served knowledge base
---
title: MCP server policy
type: reference
status: active
---

This knowledge base holds durable, long-lived reference knowledge only. Do not use it
as a scratchpad for session notes, intermediate analysis, or task state.
```

`mcp.instructions` in `config.yaml` is a **deprecated** narrative override — still honored (logged as deprecated at startup), but a `server.md` extension file, if present, wins over it entirely. New deployments should write policy into `<extensions_path>/server.md` instead; it travels with the knowledge base rather than living on the deploying host.

## Restricting callers and agent memory

Every credential has full access unless you set `mcp.policy` (see
[`config.example.yaml`](config.example.yaml)): named policies list the tools a caller may
use and the directories it may read and write, `mcp.tokens` gives each static caller its own
secret (`mcp-md-wiki token mint --name <name> --policy <policy> --out <file>`), and
`mcp.principals` maps OAuth callers. Once one policy exists, anything unmapped is denied,
and `/status`, `/metrics` and `/admin/*` need an `admin: true` policy.

To run the server as agent memory, set `memory.enabled: true` and give each agent a policy
that reads and writes only `memory`. The agent plugins for Hermes and Open WebUI are in
`clients/`. Setup, behaviour and caveats: [`docs/memory.md`](../docs/memory.md); tool
contract: [`docs/memory-contract.md`](../docs/memory-contract.md).

## Knowledge Base Storage

There are two ways to provide your knowledge base to the container. The **named volume** approach is recommended for most deployments.

**State database location:** The SQLite state database (`state.db`) is written to `<DATA_PATH>/state.db` — by default `/data/state.db`, i.e. inside the knowledge-base volume. With the named-volume setup this means `state.db` is automatically persisted alongside the repository content in `kb_data`. No separate mount is needed.

### Named volume with `GIT_URL` (recommended)

The container manages the knowledge base itself: it clones the repo on first start, and pulls updates via webhook. No host-side git operations needed.

```env
# .env
GIT_URL=https://your-forge.example.com/org/knowledge-base.git
GIT_BRANCH=master
```

```yaml
# docker-compose.yml (mcp-md-wiki service)
volumes:
  - kb_data:/data:rw

# top-level
volumes:
  kb_data:
```

On first start with an empty volume, the server automatically clones the repo (a full clone, not shallow — a later `commit_and_sync` from the write tools needs history to fetch/rebase/push) and runs a full index. Subsequent updates come through the webhook (`git fetch` + `git merge --ff-only` + incremental reindex).

**Why this is preferred:**

- No risk of accidental edits on the host breaking `git merge --ff-only`
- Simpler setup — no pre-cloning step, no `KB_PATH` to configure
- The container owns the data lifecycle end-to-end
- Rebuilding from scratch is just `docker volume rm` + restart

**Volume ownership:** If you run the container with a non-root `user:` directive, the named volume is created as root and the container won't be able to write to it. Fix this once after creating the volume:

```bash
docker run --rm -v kb_data:/data --user root --entrypoint chown \
  ghcr.io/st0nefish/mcp-md-wiki:latest 1000:1000 /data
```

Replace `1000:1000` with the UID:GID from your compose `user:` setting.

Image tags: `:latest` is the most recent GitHub release (it moves only when a release is published, not on every merge), `:vX.Y.Z` pins one release, and `:dev` follows `master` for the newest build. Use the same tag here as in your compose file.

### Bind-mount (alternative)

Mount a pre-cloned repo from the host. Useful when you need direct host access to the files or can't use `GIT_URL` (e.g. local-only repos).

```yaml
# docker-compose.yml (mcp-md-wiki service)
volumes:
  - ${KB_PATH:-./data/repo}:/data:rw
```

With this approach, you're responsible for keeping the directory up to date. If `GIT_URL` is also set, the webhook will still run `git fetch` + `git merge` inside the container, but having the directory accessible on the host risks accidental modifications that could cause merge conflicts.

Without `GIT_URL`, you'll need an external process to update the bind-mounted directory and trigger a reindex (either via webhook or by running `docker compose exec mcp-md-wiki mcp-md-wiki index`).

## Deployment Posture: Network Exposure and Access Control

mcp-md-wiki serves everything — the MCP endpoint, diagnostics, and the web UI — off one port (8001, by default), but not everything on that port carries the same protection. `server.rs`'s `assemble_router` wraps `/mcp`, `/status` (and `/status/links`, `/status/lint`, `/status/contradictions`), `/metrics`, `POST /admin/reload` and `POST /admin/sync` in the [`oauth-resource-server`](https://github.com/St0nefish/oauth-resource-server) crate's `require_auth` middleware layer (mcp-md-wiki#308); `/health` and every route `web.rs`'s `ui_router` registers (`/`, the static UI assets, and the whole `/api/*` family) are merged into the app with no such layer at all, by design. Which of those two groups a given route falls in is fixed in the binary — it doesn't change based on how you deploy it. What *does* change based on deployment is who can reach the unguarded group in the first place, and that's the actual decision this section covers: two supported ways to answer "who can reach `/health` and `/api/*`," each with a different trade-off.

### Posture A: reverse proxy with SSO (the default)

This is the posture the project targets by default: the container's port is never published to the host at all (no `ports:` mapping, or one removed in favor of `docker-compose`'s internal network — see [`deploy/templates/traefik-labels.yml`](templates/traefik-labels.yml)'s own note that using Traefik means dropping the `ports:` mapping from the mcp-md-wiki service). An identity-aware reverse proxy — for example Traefik with a forward-auth provider such as Authentik or Authelia — sits in front of the whole port, and every route the binary doesn't gate itself is gated by that proxy instead. `/mcp`, the `/status*` routes, `/metrics`, and the `/admin/*` routes still additionally require the bearer token (or, with `mcp.oauth` enabled, an OAuth access token — see [docs/oauth.md](../docs/oauth.md)) even behind the proxy — the proxy and the bearer check are two independent layers, not a substitute for each other. See [README.md's Web UI section](../README.md#web-ui) for the full statement of what the web UI's routes grant if this proxy layer is ever missing, and [`deploy/templates/traefik-labels.yml`](templates/traefik-labels.yml) for the label set.

This is a sound default, and it's the only posture worth reaching for on any network that isn't fully trusted. It has two costs worth naming, both observed in practice rather than theoretical:

- **Non-interactive clients can't reach the routes the proxy intercepts.** SSO assumes a browser completing a redirect. `/api/graph` serves the same knowledge base content `/mcp` already hands any bearer-token holder, but a monitoring probe, a script, or an agent hitting it directly gets bounced into the identity provider's login flow instead of a response — `curl`, with or without a bearer token, gets an identical 302 to the SSO login page, because the bearer token means nothing to a gate the proxy applies before the request ever reaches mcp-md-wiki.
- **There's no local diagnostic path when the proxy itself is the problem.** With the port unpublished, `curl` from the LAN can't reach `/health` or `/status` without completing an interactive SSO session first — backwards for the exact endpoints whose job is diagnosing a sick deployment, which may be sick *because* the proxy in front of it is misbehaving. See [TROUBLESHOOTING.md](TROUBLESHOOTING.md#curl-to-health-or-status-returns-a-302-redirect-to-an-sso-login-page) for the two ways around this without publishing the port.

### Posture B: LAN-only, no proxy

If you're content treating LAN reachability itself as the access control for the routes that carry no in-process gate — a single trusted subnet, a homelab, a tailnet where every peer is a device you already own — you can publish the port directly to a specific interface instead of routing everything through a proxy. This is a second supported posture, not a workaround for skipping Posture A's setup.

The change is in the compose file's `ports:` mapping. Every GPU-backend template (the `ports:` key of the `mcp-md-wiki` service in `deploy/templates/compose-cpu.yml`, and the same key in the `-nvidia`/`-rocm`/`-vulkan`/`-apple-silicon` variants) and the root `docker-compose.yml` ship the same default, which publishes on loopback only:

```yaml
ports:
  - "${MCP_BIND:-127.0.0.1}:${MCP_PORT:-8001}:8001"
```

A reverse proxy on the same Docker network (Traefik, say) reaches the container port directly and needs no published port at all. For Posture B you must name the interface the LAN can reach. Setting the host address to `0.0.0.0` binds every interface the host has, including anything routable from outside the LAN, so prefer a specific address:

```yaml
ports:
  - "192.168.1.50:8001:8001"       # a specific LAN interface
  # or, for a tailnet address instead:
  - "100.101.102.103:8001:8001"
```

The templates already read the address from `MCP_BIND`, so you do not need to edit the file: set `MCP_BIND=192.168.1.50` (or `0.0.0.0`) in `.env` alongside the variables from [Set up environment variables](#3-set-up-environment-variables). This is a `docker compose` host-side substitution, not something the binary itself reads.

#### Exactly what publishing the port grants access to

Publishing the port doesn't change which routes are gated — it only changes who can reach the port at all. These four stay behind the bearer token no matter which posture you run, because `assemble_router` wraps them in the crate's `require_auth` middleware regardless (`src/server.rs`):

| Route | Method | Gate |
|---|---|---|
| `/mcp` | Streamable HTTP | `require_auth`, applied via `.route_layer` on `mcp_router` |
| `/status` | GET | `require_auth`, applied via `.route_layer` on `status_router` |
| `/metrics` | GET | `require_auth`, applied via `.route_layer` on `status_router` |
| `/admin/reload` | POST | `require_auth`, applied via `.route_layer` on `admin_router` |

Everything below carries no in-process gate at all in either posture — `assemble_router` merges `/health` in directly with no `require_auth` layer, and merges `web.rs`'s entire `ui_router` in the same unguarded way (`src/server.rs`; the individual routes are registered in `src/web.rs`'s `ui_router` function). On the LAN-only posture, this is the exact list of what "reachable by anyone who can reach the port" means:

| Route | Method(s) |
|---|---|
| `/health` | GET |
| `/` | GET |
| `/assets/viz.css`, `/assets/viz.js`, `/assets/cytoscape.min.js`, `/assets/layout-base.js`, `/assets/cose-base.js`, `/assets/cytoscape-fcose.js`, `/assets/marked.min.js`, `/assets/dompurify.min.js`, `/assets/edit.js` | GET |
| `/api/graph` | GET |
| `/api/search` | GET |
| `/api/schema/{*path}` | GET |
| `/api/doc/{*path}` | **GET, POST, DELETE** |

`/api/doc/{*path}` is the one worth reading twice. It isn't a read-only route with a write route sitting next to it — one `.route()` call in `ui_router` carries all three methods, and `POST`/`DELETE` are thin adapters over the exact same `write::write_document`/`write::delete_document` pipeline the MCP write tools use (see [Agent Write Tools](#agent-write-tools)), reachable with no credential check of any kind. **Stated plainly: on the LAN-only posture, anyone who can reach port 8001 can create, overwrite, or delete any document in the knowledge base.** That is a defensible trade on a network where every device reaching the port is already trusted — the same trust model an unauthenticated Prometheus exporter or a LAN-only NAS admin panel already relies on — and it is unstated risk if you adopt this posture assuming "unauthenticated" meant only the read routes.

Setting `ui.api_auth: true` in `config.yaml` closes this gap without a proxy: every `/api/*` route (reads and writes) then requires the same credential as `/mcp`, and with OAuth configured `POST`/`DELETE /api/doc/{*path}` additionally require the `mcp:write` scope. The shell at `/` and the static assets stay open, so a browser can load the page, but the page's API calls need the credential. It is off by default and restart-required. The trade-off is that a plain browser session cannot present a bearer token, so it suits API clients and proxies that inject a header better than interactive UI use. What it cannot give you is Posture B's *read-only* diagnostics: there is no flag that opens the UI's read routes while closing only its writes, so a script or probe that needs `/api/graph` needs a credential too.

## Configuring Your Project

### 1. Prepare your knowledge base

Organize your markdown files in a git repository. Subdirectories are fine — the indexer walks recursively. Add YAML frontmatter to each file with at least the fields you mark as required.

Commit a `.schema.yaml` at the repository root declaring those rules — see [Root schema](#root-schema-schemayaml-at-the-kb-root) above. This is the preferred place for root-level frontmatter rules: it's part of the knowledge base's own repo, so it travels with it wherever the KB is cloned or served, and `update_schema` can edit it for you later.

```yaml
# .schema.yaml — at the knowledge-base root
fields:
  title:       { type: text, required: true }
  description: { type: text, required: true }
  type:        { type: enum, required: true, indexed: true, values: [guide, reference, howto] }
  tags:        { type: list, indexed: true }
```

### 2. Create your config (optional)

Skip this step if the default chunking settings work for your knowledge base. Otherwise, start from the [config.example.yaml](config.example.yaml) and customize:

```yaml
# config.yaml — minimal production config
indexing:
  include: ["**/*.md"]
  exclude:
    - ".git/**"
    - "node_modules/**"
  exclude_files:
    - "README.md"
    - "CLAUDE.md"

chunking:
  target_chunk_size: 1000
  max_chunk_size: 1500
```

Point `GIT_URL` (and optionally `GIT_BRANCH`) at your knowledge base repo via environment variables — see step 3. All other sections (`embedding`, `mcp`, `webhook`) use defaults that work with the Docker Compose stack. Override only if you need different values.

`config.yaml` still has a `frontmatter` block (see [config.example.yaml](config.example.yaml)) for deployments that haven't moved to a root `.schema.yaml` yet — it's the deprecated fallback described in [Frontmatter Validation](#frontmatter-validation) above, not something a new deployment should reach for.

**Changing `config.yaml` later:** most settings in this file can be applied to a
running server without a restart — edit the file and call:

```bash
curl -X POST -H "Authorization: Bearer $MCP_BEARER_TOKEN" \
  http://localhost:8001/admin/reload
```

The response reports exactly what happened: settings that took effect immediately,
settings that need a restart (rate limiting, embedding batch tuning, and anything
tied to authentication — these are baked into services built once at startup),
settings whose reindex is scheduled automatically (`chunking.*` — every indexed file
records the chunking config it was built under, so the reconcile the reload queues
re-chunks and re-embeds affected documents; search serves a mix of old and new chunks
until it finishes), and settings that need `mcp-md-wiki index --full` to be meaningful
(`ui.semantic_edges.*`). A malformed or invalid file is
rejected with the parse/validation error and the running server is left completely
untouched — same as a failed restart would leave it. See [README.md](../README.md#observability)
for the full endpoint reference.

### 3. Set up environment variables

Create a `.env` file (see [`.env.example`](.env.example)):

```env
# Required
MCP_BEARER_TOKEN=your-secret-token-here
MODEL_PATH=/path/to/your/models
MODEL_FILE=nomic-embed-text-v2-moe-Q8_0.gguf

# Optional — needed for private repos over HTTPS
GIT_PULL_TOKEN=your-gitea-or-github-pat
WEBHOOK_SECRET=your-webhook-secret
RUST_LOG=info
```

If you set `GIT_URL`, also set `GIT_PULL_TOKEN` to a personal access token. Read access is enough for cloning and webhook pulls; grant **write** access if you plan to use the MCP write tools (they push commits back to the repo — see [Agent Write Tools](#agent-write-tools)). The token is injected transiently into the HTTPS clone/fetch URL and never written to disk. SSH URLs don't need a token.

**Docker secrets:** instead of putting `MCP_BEARER_TOKEN`, `GIT_PULL_TOKEN`, `WEBHOOK_SECRET`, `EMBEDDING_API_KEY`, `RERANKING_API_KEY` or `CONTRADICTIONS_JUDGE_API_KEY` in the environment, mount the value as a secret and point `<NAME>_FILE` at it (e.g. `GIT_PULL_TOKEN_FILE=/run/secrets/git_pull_token`). Set one form or the other — both is a startup error.

### 4. Start the stack

```bash
docker compose up -d
```

This starts Qdrant, the embedding server, and the mcp-md-wiki service. The mcp-md-wiki service waits for both dependencies to be healthy before starting.

If `GIT_URL` is set and the data volume is empty, the server **automatically clones the repo and runs a full index** — no manual step needed. Check progress with `docker logs -f mcp-md-wiki`.

### 5. Run the initial index (bind-mount only)

If you're using the bind-mount approach without `GIT_URL`, run the initial index manually:

```bash
docker compose exec mcp-md-wiki mcp-md-wiki index --full
```

Full index drops any existing Qdrant collection and re-processes every file. Also use this after changing `EMBEDDING_VECTOR_SIZE`.

### 6. Connect an MCP client

```bash
claude mcp add --transport http kb-search \
  http://localhost:8001/mcp \
  --header "Authorization: Bearer $MCP_BEARER_TOKEN"
```

### 7. Set up incremental reindexing (optional)

When a webhook fires, the service verifies the HMAC signature, runs `git fetch` + `git merge --ff-only` (if `GIT_URL` is set), and triggers an incremental reindex of changed files.

#### Option A: Native forge webhook (recommended)

The simplest approach — configure the webhook directly in your Git forge's settings. No CI runner required.

**Gitea** — via UI or CLI:

```bash
# Using tea CLI
tea webhooks create \
  --repo org/knowledge-base \
  --login your-login \
  --type gitea \
  --secret "$WEBHOOK_SECRET" \
  --events push \
  --active \
  --branch-filter master \
  "https://your-host/hooks/reindex"
```

Or in the Gitea UI: Repository → Settings → Webhooks → Add Webhook (Gitea), set the target URL, secret, and push event.

**GitHub** — via CLI:

```bash
# Using gh CLI
gh api repos/org/knowledge-base/hooks --method POST \
  -f name=web \
  -f active=true \
  -f 'events[]=push' \
  -f 'config[url]=https://your-host/hooks/reindex' \
  -f 'config[content_type]=json' \
  -f "config[secret]=$WEBHOOK_SECRET"
```

Or in the GitHub UI: Repository → Settings → Webhooks → Add webhook.

**GitLab** — in the UI: Repository → Settings → Webhooks. GitLab uses a shared token (not HMAC), so set the same value for both `X-Gitlab-Token` and `WEBHOOK_SECRET`.

Make sure `webhook.provider` in your config matches your forge (`gitea`, `github`, or `gitlab`). The default is `gitea`.

#### Option B: CI workflow

If you prefer to trigger the webhook from a CI pipeline (e.g. to add logging or conditional logic), see the sample workflows in [`ci-examples/`](ci-examples/). These craft and send the HMAC-signed request as a CI step.

> **Note:** The CI examples use `master` (Gitea) and `main` (GitHub) as default branch names. Adjust the branch name in both the trigger and the payload `ref` field to match your repository.

### File Include/Exclude Patterns

The `indexing` section controls which files are processed:

- `include` — glob patterns for files to index (default: `["**/*.md"]`)
- `exclude` — glob patterns for directories/files to skip (matched against paths relative to `DATA_PATH`)
- `exclude_files` — exact filenames to skip regardless of path (e.g. `README.md`)

Setting any list **replaces** the default — it does not merge. If you add a custom exclude pattern, include the defaults too or they won't apply.
