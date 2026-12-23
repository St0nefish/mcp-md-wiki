use anyhow::Context;
use oauth_resource_server::{ConfigError as OAuthConfigError, KeyNaming};
pub use oauth_resource_server::{OAuthConfig, ResolvedOAuthConfig};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tracing::{info, warn};

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub source: SourceConfig,
    #[serde(default)]
    pub indexing: IndexingConfig,
    #[serde(default)]
    pub frontmatter: FrontmatterConfig,
    #[serde(default)]
    pub chunking: ChunkingConfig,
    #[serde(default)]
    pub embedding: EmbeddingConfig,
    #[serde(default)]
    pub validation: ValidationConfig,
    #[serde(default)]
    pub webhook: WebhookConfig,
    #[serde(default)]
    pub mcp: McpConfig,
    #[serde(default)]
    pub rate_limit: RateLimitConfig,
    #[serde(default)]
    pub write: WriteConfig,
    #[serde(default)]
    pub search: SearchConfig,
    #[serde(default)]
    pub reranking: RerankingConfig,
    #[serde(default)]
    pub ui: UiConfig,
    #[serde(default)]
    pub lint: LintConfig,
    #[serde(default)]
    pub formatting: FormattingConfig,
    #[serde(default)]
    pub contradictions: ContradictionsConfig,
    #[serde(default)]
    pub memory: MemoryConfig,
}

/// `memory` — the memory tool group (`memory_create`, `memory_search`, ...). Off
/// unless `enabled`: with the section absent the server exposes exactly the tools it
/// always has. Every key is restart-required: the tool list, the hidden schema for
/// the memory area and the per-area folders are all fixed when the server starts.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryConfig {
    /// Turn the group on. Needs a section (`memory: {enabled: true}`); a bare
    /// `memory:` is a null, which is the same as leaving it out.
    #[serde(default)]
    pub enabled: bool,
    /// Directory (KB-relative) the memories live under, one subfolder per area.
    /// Its schema is built into the binary; an on-disk `.schema.yaml` at or under it
    /// is refused.
    #[serde(default = "default_memory_root")]
    pub root: String,
    /// The area (subfolder of `root`) a memory goes to when the caller names none.
    #[serde(default = "default_memory_area")]
    pub default_area: String,
    /// `status` a new memory gets. `proposed` keeps it out of `memory_recall` until
    /// someone confirms it.
    #[serde(default)]
    pub default_status: MemoryDefaultStatus,
    /// Cosine similarity at or above which `memory_create` treats an existing live
    /// memory as a duplicate. Same scale as `write.dedup_threshold`.
    #[serde(default = "default_memory_duplicate_threshold")]
    pub duplicate_threshold: f32,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            root: default_memory_root(),
            default_area: default_memory_area(),
            default_status: MemoryDefaultStatus::default(),
            duplicate_threshold: default_memory_duplicate_threshold(),
        }
    }
}

/// The `status` a newly created memory starts in (`memory.default_status`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryDefaultStatus {
    #[default]
    Proposed,
    Confirmed,
}

impl MemoryDefaultStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::Confirmed => "confirmed",
        }
    }
}

fn default_memory_root() -> String {
    "memory".to_string()
}

fn default_memory_area() -> String {
    "general".to_string()
}

fn default_memory_duplicate_threshold() -> f32 {
    0.85
}

/// `source` — YAML side. Every setting is either a secret name-indirection field
/// (`git_token_env`, unaffected by the ENV/YAML split since it never held a secret
/// value itself) or moved to ENV-only. `git_url`, `branch`, and `data_path` used to
/// live here with YAML defaults; they are bootstrap bindings ("what repo, what
/// path") that cannot change without a restart, so they now come exclusively from
/// `GIT_URL` / `GIT_BRANCH` / `DATA_PATH` — see [`ResolvedSourceConfig`]. Setting any
/// of them here now fails loudly via `deny_unknown_fields` rather than being
/// silently ignored.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceConfig {
    /// Name of the env var containing the personal access token for git fetch
    /// over HTTPS.
    #[serde(default = "default_git_token_env")]
    pub git_token_env: String,
}

impl Default for SourceConfig {
    fn default() -> Self {
        Self {
            git_token_env: default_git_token_env(),
        }
    }
}

/// `source` — resolved side. `git_url`/`branch`/`data_path` are read once from
/// `GIT_URL` / `GIT_BRANCH` / `DATA_PATH` in [`Config::resolve`] and carried here;
/// `git_token_env` just passes through from [`SourceConfig`] unchanged (it is a
/// secret name-indirection field, read lazily at each use site via
/// `std::env::var(&config.source.git_token_env)`, not a value itself).
#[derive(Debug, Clone)]
pub struct ResolvedSourceConfig {
    pub git_url: Option<String>,
    pub branch: String,
    /// Path to the knowledge base root (defaults to /data in Docker)
    pub data_path: Option<String>,
    pub git_token_env: String,
}

impl Default for ResolvedSourceConfig {
    fn default() -> Self {
        Self {
            git_url: None,
            branch: default_branch(),
            data_path: default_data_path(),
            git_token_env: default_git_token_env(),
        }
    }
}

impl ResolvedSourceConfig {
    /// True when no git remote is configured (`GIT_URL` unset).
    ///
    /// This is a legitimate, deliberate configuration — a bind-mount-only
    /// deployment provides the knowledge base directly and never wants a clone or
    /// a webhook pull. But `git_url` being `None` is ALSO exactly what a
    /// deployment produces if `GIT_URL` is dropped by accident during a config
    /// migration: the server starts fine, keeps serving whatever is already at
    /// the data path, and every fetch/merge call that gates on `git_url` being
    /// `Some` becomes a permanent, silent no-op — no error, anywhere. Pulled out
    /// as its own predicate (rather than inlined at the log call site) so the
    /// condition can be unit-tested without capturing tracing output.
    pub fn git_integration_disabled(&self) -> bool {
        self.git_url.is_none()
    }
}

fn default_branch() -> String {
    "master".into()
}

fn default_git_token_env() -> String {
    "GIT_PULL_TOKEN".into()
}

fn default_data_path() -> Option<String> {
    Some("/data".into())
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IndexingConfig {
    #[serde(default = "default_include")]
    pub include: Vec<String>,
    #[serde(default = "default_exclude")]
    pub exclude: Vec<String>,
    #[serde(default = "default_exclude_files")]
    pub exclude_files: Vec<String>,
    /// How often (in seconds) the background reindex worker runs a full reconcile
    /// sweep (`ingest::scan_for_dirty`), independent of anything a write, webhook, or
    /// startup explicitly marked dirty.
    ///
    /// This is a backstop for LOST events — the process died mid-run, a webhook was
    /// never delivered, Qdrant was unavailable when a write tried to mark its path —
    /// not the indexing interval. The worker is event-driven and wakes on `Notify`
    /// immediately when a write commits or a webhook lands, so ordinary post-write
    /// index latency is near-instant and does not depend on this value at all. This
    /// interval only bounds how long a *lost* event can go unnoticed before the next
    /// full sweep rediscovers it, which is why an interval measured in minutes (not
    /// seconds) is the right cost/benefit trade at this project's scale: a full sweep
    /// pages through `indexed_files` and stats each file it already knows about
    /// (`StateDb::fetch_indexed_files_page`), not full content hashing, so its cost
    /// grows with corpus size, not with how often it runs.
    #[serde(default = "default_reconcile_interval_secs")]
    pub reconcile_interval_secs: u64,
}

impl Default for IndexingConfig {
    fn default() -> Self {
        Self {
            include: default_include(),
            exclude: default_exclude(),
            exclude_files: default_exclude_files(),
            reconcile_interval_secs: default_reconcile_interval_secs(),
        }
    }
}

fn default_include() -> Vec<String> {
    vec!["**/*.md".into()]
}

fn default_exclude() -> Vec<String> {
    vec![
        ".git/**".into(),
        ".claude/**".into(),
        ".tools/**".into(),
        "node_modules/**".into(),
    ]
}

fn default_exclude_files() -> Vec<String> {
    vec!["CLAUDE.md".into(), "README.md".into()]
}

fn default_reconcile_interval_secs() -> u64 {
    600
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct FrontmatterConfig {
    #[serde(default)]
    pub required: Vec<String>,
    #[serde(default)]
    pub indexed_fields: Vec<String>,
    #[serde(default)]
    pub defaults: HashMap<String, String>,
    /// Maps a frontmatter field name to its closed set of allowed values.
    /// If a field is present in a document but its value is not in the set,
    /// validation fails. Absent fields are not checked (use `required` for that).
    #[serde(default)]
    pub allowed: HashMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChunkingConfig {
    #[serde(default = "default_max_chunk_size")]
    pub max_chunk_size: usize,
    /// Target chunk size — accumulate markdown sections up to this size.
    /// Defaults to max_chunk_size (i.e. fill chunks as much as possible).
    #[serde(default = "default_target_chunk_size")]
    pub target_chunk_size: Option<usize>,
    #[serde(default = "default_true")]
    pub prepend_description: bool,
    /// Prepend each chunk's heading breadcrumb — the chain of ancestor headings
    /// (e.g. `# ares > ## Hardware > ### GPU Backends` rendered as
    /// `ares > Hardware > GPU Backends`) — to its indexed/embedded text (fix
    /// #166). Without this, a chunk sourced from a deeply-nested section carries
    /// no textual signal that it concerns the document/section named only in an
    /// ancestor heading above it, which starves the sparse (BM25) retrieval arm
    /// hardest: it can only match terms literally present in the chunk, so an
    /// identifier-style query (a hostname, a project name) that lives in the
    /// title/heading rather than the body section misses that chunk entirely.
    ///
    /// Deliberately heading-ancestry only, not a separate frontmatter `title` or
    /// the file's repo-relative path: both would need `chunk::chunk_markdown`
    /// to take a new parameter, which would ripple into every caller
    /// (`ingest.rs`, the dedup-query alignment test in `mcp/`) outside this
    /// module's own scope. Heading ancestry needs nothing beyond the section
    /// text `chunk_markdown` already parses, and for the extremely common
    /// single-root-H1 document shape it already carries the document's title as
    /// the top of every subsection's breadcrumb — see `chunk.rs`'s module
    /// comment for the full accounting of what is and is not prepended.
    ///
    /// Defaults ON: per #166 this is a recall win argued from the retrieval
    /// mechanism (see above), not one this project has measured against a real
    /// corpus — see `docs/eval/example-queries.yaml` for the case file that
    /// would make it measurable.
    ///
    /// Like every `chunking.*` field, this changes what every chunk embeds and
    /// feeds `ingest::chunking_fingerprint`: changing it makes the next reconcile
    /// re-chunk and re-embed the affected documents automatically (`reload.rs`
    /// reports it as `reindex_scheduled`).
    #[serde(default = "default_true")]
    pub prepend_heading_path: bool,
    /// Store structured heading data on each chunk's Qdrant payload (#286):
    /// `heading_path`, `heading_level`, `heading_prefixes` (a normalized keyword
    /// array enabling `search`'s `heading_prefix` filter), `section_key`, and
    /// `section_line_start`/`section_line_end` (the attributed section's whole
    /// subtree range). This is what `search`'s `section` granularity groups
    /// by, and what `heading_prefix` filters on — both are unavailable when it
    /// is off.
    ///
    /// It also changes chunking: while on, `chunk::chunk_markdown` never merges
    /// content across a heading boundary, so every chunk lies within one
    /// heading's own section (or the preamble) and a `section` hit names the
    /// exact heading rather than a shared parent. `target_chunk_size` is unused
    /// while it is on, and left out of `ingest::chunking_fingerprint` then, so
    /// changing it re-embeds nothing.
    ///
    /// Off by default, same off-by-default precedent as `RerankingConfig.enabled`:
    /// this widens the Qdrant payload for every chunk. Flipping it changes
    /// `ingest::chunking_fingerprint`, so the next reconcile re-indexes every
    /// document automatically; `section_key` grouping/`heading_prefix` filtering
    /// see a partially populated corpus until that reconcile finishes.
    /// `Chunk::heading_path`/`heading_level` (`chunk.rs`) are always computed
    /// regardless of this flag — cheap to compute, so there is nothing to gate
    /// there — only whether `ingest.rs` writes them (and the derived fields
    /// above) into the Qdrant payload is gated by it.
    #[serde(default)]
    pub heading_metadata: bool,
    /// The frontmatter field whose text is prepended to every chunk (what
    /// `prepend_description` does with `description`), and — when set — the text of a
    /// document's one chunk if its body is empty (#386).
    ///
    /// Unset (the default) keeps exactly the earlier behaviour: the `description`
    /// field, a string only, prepended to the chunks a body produces; a document with
    /// no body text produces no chunk and is not searchable. Set, e.g. to `summary`,
    /// the named field is used instead — a string, or a list of strings joined with
    /// `", "` — and a document whose body is empty or blank but whose field has text
    /// gets a single chunk holding just that text, so a document whose meaning lives
    /// in its frontmatter is still indexed and found. `prepend_description: false`
    /// turns both off.
    ///
    /// Folded into `ingest::chunking_fingerprint` only when set, so an existing
    /// deployment re-embeds nothing on upgrade; setting or changing it re-chunks and
    /// re-embeds every document (`reload.rs` reports `reindex_scheduled`), because the
    /// text each chunk embeds changes.
    #[serde(default)]
    pub embedding_prefix_field: Option<String>,
}

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            max_chunk_size: default_max_chunk_size(),
            target_chunk_size: default_target_chunk_size(),
            prepend_description: true,
            prepend_heading_path: true,
            heading_metadata: false,
            embedding_prefix_field: None,
        }
    }
}

impl ChunkingConfig {
    pub fn target(&self) -> usize {
        self.target_chunk_size.unwrap_or(self.max_chunk_size)
    }
}

fn default_max_chunk_size() -> usize {
    1500
}

fn default_target_chunk_size() -> Option<usize> {
    Some(1000)
}

/// `embedding` — YAML side. `base_url`, `model`, `vector_size` are connection wiring
/// and model identity: they cannot change without a restart (the embedding client
/// and the Qdrant collection's vector size are both fixed at startup), so they are
/// ENV-only (`EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` / `EMBEDDING_VECTOR_SIZE`) and
/// do not appear here — see [`ResolvedEmbeddingConfig`]. The API key is a secret, so
/// it follows the same name-indirection pattern as `source.git_token_env`:
/// `api_key_env` names the env var, never the key itself. `batch_size`,
/// `request_timeout_secs`, and `batch_concurrency` are pure tuning knobs and stay
/// YAML-only with no env override at all.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingConfig {
    /// Name of the env var containing the API key for the embedding provider.
    /// Required for OpenAI, hosted Ollama, or any authenticated embedding service.
    /// Leave the env var unset for local/unauthenticated servers (e.g. bundled
    /// llama.cpp) — an unset var is not an error, it just means no key is sent.
    #[serde(default = "default_embedding_api_key_env")]
    pub api_key_env: String,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    /// Wall-clock timeout for a single embedding HTTP request. A tuning knob, not a
    /// startup-required connection setting, so (per project convention) this is
    /// YAML-only with no env var override.
    #[serde(default = "default_request_timeout_secs")]
    pub request_timeout_secs: u64,
    /// Max number of embedding batches sent concurrently. A tuning knob — YAML-only,
    /// no env var override.
    #[serde(default = "default_batch_concurrency")]
    pub batch_concurrency: usize,
    /// Instruction prefix prepended to every search query before it is embedded, for
    /// asymmetric models (e5: `"query: "`, nomic: `"search_query: "`). Default empty =
    /// no prefix. Part of the vector contract with `document_prefix`; YAML-only.
    #[serde(default)]
    pub query_prefix: String,
    /// Instruction prefix prepended to every chunk (and dedup-gate document text)
    /// before it is embedded (e5: `"passage: "`, nomic: `"search_document: "`).
    /// Default empty. Folded into the per-file indexing fingerprint, so changing it
    /// re-embeds the corpus on the next reconcile. YAML-only.
    #[serde(default)]
    pub document_prefix: String,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            api_key_env: default_embedding_api_key_env(),
            batch_size: default_batch_size(),
            request_timeout_secs: default_request_timeout_secs(),
            batch_concurrency: default_batch_concurrency(),
            query_prefix: String::new(),
            document_prefix: String::new(),
        }
    }
}

fn default_embedding_api_key_env() -> String {
    "EMBEDDING_API_KEY".into()
}

fn default_vector_size() -> u64 {
    768
}

fn default_batch_size() -> usize {
    32
}

fn default_request_timeout_secs() -> u64 {
    // Embedding a batch of 32 chunks legitimately takes several seconds on the
    // deployed CPU-only embeddings service, so this needs to be generous rather
    // than a typical short API timeout (compare rerank.rs's 10s for a single
    // lightweight rerank call). A hung connection that never errors is still
    // caught once this elapses, at which point it becomes a retryable error via
    // the exponential backoff in embed.rs instead of blocking forever.
    60
}

fn default_batch_concurrency() -> usize {
    // The deployed kb-embeddings service (llama.cpp) runs with `--parallel 2`, so
    // concurrency beyond 2 in-flight batches mostly queues server-side today rather
    // than speeding anything up. 4 is a compromise: it doesn't leave throughput on
    // the table if the service later moves to GPU with more parallel slots, and it
    // costs nothing extra when the server is the bottleneck since the excess
    // requests just queue rather than error.
    4
}

/// `reranking` — YAML side. `enabled`, `candidate_limit` and `max_document_bytes`
/// are pure tuning knobs and stay YAML-only with NO env override — `RERANKING_ENABLED` /
/// `RERANKING_CANDIDATE_LIMIT` used to silently override these (the incident this
/// migration fixes: a deployed `RERANKING_CANDIDATE_LIMIT` env var made a YAML
/// change a no-op), so both env vars are now recognized-but-unhonored (see
/// [`DEPRECATED_ENV_VARS`]). `base_url`/`model` are connection wiring and model
/// identity — ENV-only, same reasoning as `embedding.base_url`/`model` — so they
/// live on [`ResolvedRerankingConfig`] instead. `api_key_env` follows the same
/// secret name-indirection pattern as `embedding.api_key_env`.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RerankingConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Name of the env var containing the API key for the reranking provider.
    /// Same semantics as `embedding.api_key_env`: unset means no key is sent.
    #[serde(default = "default_reranking_api_key_env")]
    pub api_key_env: String,
    #[serde(default = "default_reranking_candidate_limit")]
    pub candidate_limit: usize,
    /// Per-document byte budget for the rerank request — see
    /// [`ResolvedRerankingConfig::max_document_bytes`] for what it guards.
    #[serde(default = "default_reranking_max_document_bytes")]
    pub max_document_bytes: usize,
}

impl Default for RerankingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            api_key_env: default_reranking_api_key_env(),
            candidate_limit: default_reranking_candidate_limit(),
            max_document_bytes: default_reranking_max_document_bytes(),
        }
    }
}

fn default_reranking_api_key_env() -> String {
    "RERANKING_API_KEY".into()
}

fn default_reranking_candidate_limit() -> usize {
    50
}

/// 8192-token window (the documented setup: `gte-reranker-modernbert-base` served
/// by llama.cpp with `--ubatch-size` equal to `--ctx-size`, #307) minus 2048 tokens
/// reserved for the query and special tokens, at the worst case of one token per
/// byte — a byte-level BPE tokenizer cannot emit more tokens than bytes, so this
/// bound holds for any text, not just English prose.
fn default_reranking_max_document_bytes() -> usize {
    6144
}

/// Resolved reranking config — only present when reranking is enabled and all required fields are set.
#[derive(Debug, Clone)]
pub struct ResolvedRerankingConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub candidate_limit: usize,
    /// Per-document byte budget for the rerank request — its own key,
    /// `reranking.max_document_bytes` (default `6144`, #307), sized to the
    /// reranker's context window rather than derived from `chunking.max_chunk_size`.
    /// Chunks get a description and heading breadcrumb prepended *after*
    /// chunking, so enriched chunk text routinely exceeds `max_chunk_size`.
    ///
    /// This exists because the reranker rejects the *whole request* when any
    /// single document exceeds its physical batch size (llama.cpp's
    /// `--ubatch-size`, 512 tokens by default), which cost every candidate its
    /// reranking over one long chunk (#128). Note this is a byte budget, not a
    /// token count — see `truncate_for_rerank` in `rerank.rs`.
    pub max_document_bytes: usize,
}

fn default_collection() -> String {
    "knowledge-base".into()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ValidationConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub strict: bool,
    pub lint_command: Option<Vec<String>>,
    /// Wall-clock timeout for a single `lint_command` invocation. Validation runs
    /// inside `ingest::index_paths`, which is driven one file at a time by the
    /// single background reindex worker (`reindex::run_worker`) — an operator-
    /// configured lint script that hangs (waiting on stdin, a network call with no
    /// timeout of its own, a misconfigured binary) would otherwise stall that
    /// worker forever with no crash and no log line, silently taking indexing down
    /// for the whole KB (#146). Same rationale as `embedding.request_timeout_secs`,
    /// but a much shorter default: lint commands are typically fast static checks
    /// (markdownlint, a small custom script) with nothing like the embedding
    /// service's legitimate multi-second batch latency, so 30s is already generous
    /// for real work while still catching a hang promptly. YAML-only, no env
    /// override — a pure tuning knob like its `validation.*` neighbours.
    #[serde(default = "default_lint_timeout_secs")]
    pub lint_timeout_secs: u64,
}

impl Default for ValidationConfig {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            strict: false,
            lint_command: None,
            lint_timeout_secs: default_lint_timeout_secs(),
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_lint_timeout_secs() -> u64 {
    30
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum WebhookProvider {
    #[default]
    Gitea,
    Github,
    Gitlab,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WebhookConfig {
    #[serde(default = "default_webhook_secret_env")]
    pub secret_env: String,
    #[serde(default)]
    pub provider: WebhookProvider,
}

impl Default for WebhookConfig {
    fn default() -> Self {
        Self {
            secret_env: "WEBHOOK_SECRET".into(),
            provider: WebhookProvider::default(),
        }
    }
}

fn default_webhook_secret_env() -> String {
    "WEBHOOK_SECRET".into()
}

/// `mcp` — YAML side. `port` is a bootstrap binding (the process cannot change
/// which port it is listening on without a restart), so it moved to `MCP_PORT` —
/// see [`ResolvedMcpConfig`]. Everything else here is genuine runtime/tuning
/// behaviour and stays YAML-only.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct McpConfig {
    #[serde(default = "default_bearer_token_env")]
    pub bearer_token_env: String,
    #[serde(default)]
    pub allow_unauthenticated: bool,
    /// Custom narrative for MCP server instructions.
    ///
    /// Deprecated: replaced by a `server.md` file under `mcp.extensions_path`
    /// in the served knowledge base, which is editable through `write_document`
    /// without a restart. Still honored when set — logged once at startup as
    /// deprecated — but a `server.md` extension file, if present, wins.
    pub instructions: Option<String>,
    /// How often (in seconds) to recompose the server instructions (the
    /// top-level areas) and the tool descriptions, including the extension files
    /// under `extensions_path`. Nothing is read from Qdrant.
    #[serde(default = "default_metadata_refresh_secs")]
    pub metadata_refresh_secs: u64,
    /// Hostnames accepted in the inbound `Host` header. Entries may include a
    /// port, e.g. `["kb.example.com", "kb.example.com:8001"]`.
    ///
    /// Empty (the default) disables the check and accepts any `Host`. Most
    /// deployments want that: the check guards against DNS rebinding, where a
    /// browser is tricked into treating this server as same-origin, and a
    /// bearer-authenticated server already refuses those requests at auth. It
    /// earns its keep mainly when `allow_unauthenticated` is set.
    ///
    /// The web UI's `/api/*` routes apply the same list (`web::api_request_guard`),
    /// and there it matters whenever `ui.api_auth` is off: an unlisted `Host` is
    /// refused, and a cross-origin write is accepted only from a listed host.
    ///
    /// Behind a reverse proxy, list the public hostname clients use rather than
    /// the container's address — the proxy forwards the original `Host`.
    #[serde(default)]
    pub allowed_hosts: Vec<String>,
    /// Where per-KB MCP tool/server description extensions live: `server.md`
    /// and `tools/<tool>.md`, appended to the compiled description after any
    /// config-derived sentences — see `descriptions.rs`.
    ///
    /// A RELATIVE value (the default, `"meta/mcp"`) resolves against
    /// `source.data_path`, the served knowledge base root — which is what
    /// makes these files editable through `write_document`. An ABSOLUTE value
    /// is accepted but is not reachable through `write_document`; this is
    /// logged once at startup. Empty disables extension loading entirely.
    #[serde(default = "default_extensions_path")]
    pub extensions_path: String,
    /// OAuth 2.1 resource-server settings (`oauth_resource_server::OAuthConfig`:
    /// verifies JWT access tokens minted by a separate authorization server, never
    /// issues anything itself). Disabled by default, and the whole block is optional
    /// in YAML — an existing `config.yaml` that has never heard of OAuth keeps
    /// parsing and keeps behaving exactly as it did.
    ///
    /// The recommended way to authenticate, and provider-agnostic: every provider
    /// difference (audience value, scope claim name/shape, signing algorithm, `typ`,
    /// username claim) is a key, never a code path. The static bearer token
    /// (`bearer_token_env`) keeps working alongside it unless
    /// `accept_static_bearer: false` — see `server::static_bearer_token`.
    ///
    /// Every key and per-key default is the crate's, plus this application's own
    /// defaults applied on load (see [`apply_mcp_oauth_defaults`]): `required_scope`
    /// is `mcp:read` when neither it nor `required_scopes` is set, and
    /// `scopes_supported` is `[mcp:read, mcp:write]` when omitted.
    #[serde(
        default = "default_mcp_oauth",
        deserialize_with = "deserialize_mcp_oauth"
    )]
    pub oauth: OAuthConfig,
    /// MCP tool names to disable at the server level — hidden from `tools/list`,
    /// `tools/get` returns `None`, and `tools/call` refuses them the same way it
    /// refuses an unknown tool name. Empty (the default) disables nothing.
    ///
    /// Every entry must be one of `descriptions::TOOL_NAMES` (a cross-module edge
    /// from config validation into `descriptions.rs`'s tool-name list — the one
    /// place both this check and `mcp/`'s dispatch agree on which names are
    /// real), duplicate-free, and must not name every tool at once. Mutually
    /// exclusive with `enabled_tools` below — see [`Config::resolve`]'s
    /// validation.
    #[serde(default)]
    pub disabled_tools: Vec<String>,
    /// Allowlist alternative to `disabled_tools` above: when set, every tool NOT
    /// named here is disabled, exactly as if it had been listed in
    /// `disabled_tools`. `None` (the default, and distinct from `Some(vec![])`)
    /// means no allowlist is in effect and `disabled_tools` applies as-is.
    ///
    /// Because the effective set is computed once at resolve time from whichever
    /// list is currently a fixed set of `descriptions::TOOL_NAMES`, a tool added
    /// to this binary in a later release is NOT automatically enabled for a
    /// deployment using this allowlist — it stays disabled until the allowlist
    /// is updated to name it. `disabled_tools`-style configuration does not have
    /// this trap: a newly added tool starts enabled unless named there.
    ///
    /// Setting both this and a non-empty `disabled_tools` is rejected at
    /// validation, as is naming an unknown tool, a duplicate, or an empty list
    /// (which would disable every tool) — see [`Config::resolve`].
    #[serde(default)]
    pub enabled_tools: Option<Vec<String>>,
    /// Named access policies (`policy.<name>`): the tools, directories and operator
    /// routes a principal may use (`crate::policy::PolicyConfig`). Empty (the
    /// default) means no policy is enforced and every authenticated caller keeps
    /// today's full access. Once any policy is defined, a caller no token name or
    /// principal rule maps to is refused everything, and `ui.api_auth` must be on
    /// (the web routes would otherwise have no principal). The legacy
    /// `bearer_token_env` token stays full access. Applied on reload.
    #[serde(default)]
    pub policy: std::collections::BTreeMap<String, crate::policy::PolicyConfig>,
    /// Named static tokens, each acting under a policy (`crate::policy::TokenConfig`).
    /// They are accepted alongside `bearer_token_env` and OAuth. Restart required
    /// (the auth layer is built once).
    #[serde(default)]
    pub tokens: Vec<crate::policy::TokenConfig>,
    /// Rules mapping an OAuth token (by scope, client id or claim) to a policy;
    /// the first match wins and a token that matches none gets no access once a
    /// policy exists. Needs `mcp.oauth`. Applied on reload.
    #[serde(default)]
    pub principals: Vec<crate::policy::PrincipalRule>,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            bearer_token_env: default_bearer_token_env(),
            allow_unauthenticated: false,
            instructions: None,
            metadata_refresh_secs: default_metadata_refresh_secs(),
            allowed_hosts: Vec::new(),
            extensions_path: default_extensions_path(),
            oauth: default_mcp_oauth(),
            disabled_tools: Vec::new(),
            enabled_tools: None,
            policy: std::collections::BTreeMap::new(),
            tokens: Vec::new(),
            principals: Vec::new(),
        }
    }
}

// ── mcp.oauth ────────────────────────────────────────────────────────────────
//
// The block's shape, validation and resolved form are `oauth_resource_server`'s
// (mcp-md-wiki#308): `OAuthConfig` IS the `mcp.oauth` YAML schema, every key and
// per-key default included. What stays here is what is specific to this
// application — the two defaults the crate deliberately does not have (a required
// scope and an advertised scope menu, both MCP-flavoured), the `resource_name`
// published in the metadata document, and the MCP wording of two validation
// messages.

/// How `mcp.oauth` settings are named in validation errors and in the validator's
/// own log lines: `mcp.oauth.issuer`, `mcp.oauth.required_scope`, ...
const MCP_OAUTH_KEYS: KeyNaming<'static> = KeyNaming::Dotted("mcp.oauth");

/// The scope a token must carry when `config.yaml` names none — neither
/// `mcp.oauth.required_scope` nor `mcp.oauth.required_scopes`. The crate itself has
/// no default scope (with none configured it checks none); this application has
/// always required `mcp:read`, so an omitted key keeps meaning exactly that.
const DEFAULT_OAUTH_REQUIRED_SCOPE: &str = "mcp:read";

/// `mcp.oauth.scopes_supported` when the key is omitted. An explicit `[]` stays
/// empty — only an absent key gets this.
fn default_oauth_scopes_supported() -> Vec<String> {
    vec!["mcp:read".to_string(), "mcp:write".to_string()]
}

/// `resource_name` in the RFC 9728 protected-resource metadata document. It names
/// this application, not a deployment, so it is not a config key.
pub const OAUTH_RESOURCE_NAME: &str = "mcp-md-wiki knowledge base (MCP)";

/// Fill in this application's `mcp.oauth` defaults on top of the crate's per-key
/// serde defaults. Idempotent, and applied wherever an `OAuthConfig` enters this
/// program — deserialization ([`deserialize_mcp_oauth`]), [`McpConfig`]'s
/// `Default`, and [`resolve_mcp_oauth`] — so the raw config already reads the way
/// the operator's `config.yaml` behaves.
///
/// `required_scope` defaults to `mcp:read` only when NEITHER scope key is set: an
/// operator who lists `required_scopes` gets exactly that list, with no implicit
/// `mcp:read` added. An explicit `required_scope: ""` is left alone so resolution
/// refuses it — a blank required scope must never silently become "no scope" or
/// "the default".
fn apply_mcp_oauth_defaults(oauth: &mut OAuthConfig) {
    if oauth.required_scope.is_none() && oauth.required_scopes.is_empty() {
        oauth.required_scope = Some(DEFAULT_OAUTH_REQUIRED_SCOPE.to_string());
    }
    oauth
        .scopes_supported
        .get_or_insert_with(default_oauth_scopes_supported);
}

/// [`McpConfig::oauth`] when the whole `mcp.oauth` block is omitted.
fn default_mcp_oauth() -> OAuthConfig {
    let mut oauth = OAuthConfig::default();
    apply_mcp_oauth_defaults(&mut oauth);
    oauth
}

/// Deserialize `mcp.oauth` with the crate's rules (every key optional, unknown keys
/// refused), then apply this application's defaults.
fn deserialize_mcp_oauth<'de, D>(deserializer: D) -> std::result::Result<OAuthConfig, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let mut oauth = OAuthConfig::deserialize(deserializer)?;
    apply_mcp_oauth_defaults(&mut oauth);
    Ok(oauth)
}

/// Validate and resolve `mcp.oauth`: `Ok(None)` when disabled, `Ok(Some(..))` when
/// enabled and usable, `Err` naming every problem at once when enabled and not. A
/// half-usable OAuth config must fail at startup, with the offending key in the
/// message, rather than as a wall of 401s later.
///
/// The validation itself is `OAuthConfig::resolve`; this adds the application
/// defaults, the metadata `resource_name`, and the MCP wording of the error text
/// (see [`mcp_oauth_problem`]).
pub fn resolve_mcp_oauth(mut oauth: OAuthConfig) -> anyhow::Result<Option<ResolvedOAuthConfig>> {
    apply_mcp_oauth_defaults(&mut oauth);
    match oauth.resolve(MCP_OAUTH_KEYS) {
        Ok(Some(mut resolved)) => {
            resolved.resource_name = Some(OAUTH_RESOURCE_NAME.to_string());
            Ok(Some(resolved))
        }
        Ok(None) => Ok(None),
        Err(e) => {
            let problems = e.problems.into_iter().map(mcp_oauth_problem).collect();
            Err(anyhow::Error::new(OAuthConfigError::new(
                MCP_OAUTH_KEYS,
                problems,
            )))
        }
    }
}

/// Reword the two validation problems whose generic crate text lacks what an
/// operator of THIS server needs: `resource` is this server's public MCP URL, and a
/// blank `required_scope` should point at the `mcp:read` default. Every other
/// problem passes through unchanged. The result is the exact text this server has
/// always printed, which `mcp_oauth_validation_messages_are_unchanged` pins.
fn mcp_oauth_problem(problem: String) -> String {
    const BLANK_SETTINGS_PREFIX: &str = "these required settings are empty: ";
    const GENERIC_RESOURCE_HINT: &str = "resource to this server's public URL,";
    const MCP_RESOURCE_HINT: &str = "resource to this server's public MCP URL,";
    const GENERIC_BLANK_SCOPE: &str = "mcp.oauth.required_scope must not be empty — a blank \
         required scope would let any signed token through unscoped. Use a scope your \
         authorization server actually issues";
    const MCP_BLANK_SCOPE: &str = "mcp.oauth.required_scope must not be empty — a blank \
         required scope would let any signed token through unscoped. Use \"mcp:read\" (the \
         default) or a scope your authorization server actually issues";

    if problem == GENERIC_BLANK_SCOPE {
        return MCP_BLANK_SCOPE.to_string();
    }
    if problem.starts_with(BLANK_SETTINGS_PREFIX) {
        return problem.replacen(GENERIC_RESOURCE_HINT, MCP_RESOURCE_HINT, 1);
    }
    problem
}

/// `mcp` — resolved side. `port` is read once from `MCP_PORT` in
/// [`Config::resolve`]; every other field passes through from [`McpConfig`]
/// unchanged.
#[derive(Debug, Clone)]
pub struct ResolvedMcpConfig {
    pub port: u16,
    pub bearer_token_env: String,
    pub allow_unauthenticated: bool,
    pub instructions: Option<String>,
    pub metadata_refresh_secs: u64,
    pub allowed_hosts: Vec<String>,
    pub extensions_path: String,
    /// `Some` exactly when `mcp.oauth.enabled` was true and validation passed.
    pub oauth: Option<ResolvedOAuthConfig>,
    /// The EFFECTIVE disabled-tool set — not necessarily `McpConfig::disabled_tools`
    /// verbatim. When `McpConfig::enabled_tools` is `Some(list)`, this is
    /// `descriptions::TOOL_NAMES` minus `list` (in `TOOL_NAMES` order); otherwise
    /// it is the configured `disabled_tools` unchanged. Every downstream reader
    /// (`KbSearchServer::enabled_tool_router`, `descriptions::tool_enabled`,
    /// `server::build_instructions`) reads this field and needs no knowledge of
    /// `enabled_tools` at all. Validated in [`Config::resolve`], so a live
    /// `ResolvedConfig` never carries an unknown, duplicate, or all-disabling set.
    pub disabled_tools: Vec<String>,
    /// The compiled `mcp.policy` / `mcp.tokens` / `mcp.principals` (validated in
    /// [`Config::resolve`]); not enforcing when no policy is configured.
    pub access: crate::policy::AccessControl,
    /// `mcp.policy` as configured (what `access` was compiled from; kept so a
    /// reload can report a change to it).
    pub policy: std::collections::BTreeMap<String, crate::policy::PolicyConfig>,
    /// `mcp.tokens` as configured, for the startup secret lookup.
    pub tokens: Vec<crate::policy::TokenConfig>,
    /// `mcp.principals` as configured.
    pub principals: Vec<crate::policy::PrincipalRule>,
}

impl Default for ResolvedMcpConfig {
    fn default() -> Self {
        Self {
            port: default_mcp_port(),
            bearer_token_env: default_bearer_token_env(),
            allow_unauthenticated: false,
            instructions: None,
            metadata_refresh_secs: default_metadata_refresh_secs(),
            allowed_hosts: Vec::new(),
            extensions_path: default_extensions_path(),
            oauth: None,
            disabled_tools: Vec::new(),
            access: crate::policy::AccessControl::default(),
            policy: std::collections::BTreeMap::new(),
            tokens: Vec::new(),
            principals: Vec::new(),
        }
    }
}

fn default_metadata_refresh_secs() -> u64 {
    300
}

fn default_extensions_path() -> String {
    "meta/mcp".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RateLimitConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Sustained refill rate, in requests per second, once `burst_size` is spent.
    ///
    /// Named to say what it is. The predecessor key was `per_second`, which read as
    /// a rate but was passed straight to `tower_governor`'s
    /// `GovernorConfigBuilder::per_second` — and *that* method takes the interval
    /// after which one token is replenished, in seconds. `per_second: 25` therefore
    /// meant one request every 25 seconds (0.04 req/s), not 25 req/s: off by 625x in
    /// the restrictive direction, and the docs described the intent, not the
    /// behaviour. `#[serde(alias)]` keeps old configs parsing — deliberately reading
    /// the old number as the rate it was always documented to be — so an image
    /// rollout that lands before its config edit does not fail to boot. See
    /// `replenish_period` for the conversion.
    #[serde(
        default = "default_rate_limit_requests_per_second",
        alias = "per_second"
    )]
    pub requests_per_second: u64,
    #[serde(default = "default_rate_limit_burst_size")]
    pub burst_size: u32,
    /// Where the per-client rate-limit key comes from. See `ClientIpSource`.
    #[serde(default)]
    pub client_ip_source: ClientIpSource,
}

/// Which address keys the rate limiter's per-client bucket (#275).
///
/// Every variant exists because a forwarding header is only as trustworthy as the
/// hop that wrote it: a header a caller can set themselves lets them mint a fresh
/// bucket per request, or drain someone else's. Pick the one that matches the
/// proxy chain actually in front of this server.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientIpSource {
    /// The socket peer address only; every forwarding header is ignored. Safe
    /// anywhere, but behind a reverse proxy every caller shares the proxy's bucket.
    #[default]
    Peer,
    /// `CF-Connecting-IP`, falling back to the peer address. Only safe when
    /// Cloudflare is the outermost hop, since it overwrites the header.
    CfConnectingIp,
    /// The rightmost parseable `X-Forwarded-For` entry (the one the last trusted
    /// proxy appended), falling back to the peer address.
    XForwardedForRightmost,
}

impl RateLimitConfig {
    /// The interval after which the token bucket replenishes one request, which is
    /// the unit `tower_governor`'s builder actually accepts.
    ///
    /// Inverts `requests_per_second`, which `Config::resolve` has already validated
    /// as `>= 1` — so the period is between 1ns and 1s and the division cannot
    /// divide by zero.
    pub fn replenish_period(&self) -> Duration {
        Duration::from_nanos(1_000_000_000 / self.requests_per_second.max(1))
    }
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            requests_per_second: default_rate_limit_requests_per_second(),
            burst_size: default_rate_limit_burst_size(),
            client_ip_source: ClientIpSource::default(),
        }
    }
}

fn default_rate_limit_requests_per_second() -> u64 {
    20
}

fn default_rate_limit_burst_size() -> u32 {
    50
}

fn default_mcp_port() -> u16 {
    8001
}

/// Configuration for write-tool behaviour (create_document / edit_document).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WriteConfig {
    /// If true, creating a new document runs a similarity check against the
    /// existing collection and refuses if a near-duplicate exists. A directory's
    /// schema file's `dedup:` block overrides this (and `dedup_threshold`)
    /// for its subtree; this is the fallback where none sets it (#272).
    #[serde(default = "default_dedup_enabled")]
    pub dedup_enabled: bool,
    /// Cosine similarity at or above which a new document is treated as a
    /// duplicate and the write is refused (unless `force_new = true`).
    ///
    /// Always compared against a *dense* cosine score: the dedup search is
    /// pinned to dense-only with the reranker detached (see
    /// `similarity::dedup_search_opts_with_limit`), so this value is independent of
    /// `search.hybrid` — whose RRF scores top out near 0.03 — and of
    /// `reranking.enabled`, whose relevance scores are not similarities.
    #[serde(default = "default_dedup_threshold")]
    pub dedup_threshold: f32,
    /// Cosine floor for the `related` neighbours a document create returns from the
    /// dedup query (#356): existing documents scoring at least this (but below
    /// `dedup_threshold`, else the create is refused) are listed so the writer can
    /// link to them and check them for conflicts. A schema file's `dedup:` block
    /// overrides it per subtree.
    #[serde(default = "default_related_min_score")]
    pub related_min_score: f32,
    /// Most `related` neighbours a create returns; `0` returns none. Overridable by
    /// a schema file's `dedup:` block. Reuses the dedup query, so costs no extra
    /// embedding call; dedup disabled for a path means no neighbours for it.
    #[serde(default = "default_related_limit")]
    pub related_limit: usize,
    /// Directory an archived document moves under: `write_document` with
    /// `archive: true` relocates `<path>` to `<archive_prefix>/<path>`. A normal,
    /// indexed path (archived documents stay searchable and filterable by
    /// `status`); it must not be excluded by `indexing.exclude`, or the archive
    /// write is refused like any write to an excluded path.
    #[serde(default = "default_archive_prefix")]
    pub archive_prefix: String,
    /// What archiving does to links that point at the archived document:
    /// `repoint` rewrites them to the archived location, `unlink` replaces each
    /// with its plain label. A call can override it with `archive_links`.
    #[serde(default)]
    pub archive_links: ArchiveLinkPolicy,
    /// Git author name used for commits made by the write tools.
    /// Distinguishes tool-authored commits from hand-made commits.
    #[serde(default = "default_commit_author_name")]
    pub commit_author_name: String,
    /// Git author email used for commits made by the write tools.
    /// Distinguishes tool-authored commits from hand-made commits.
    #[serde(default = "default_commit_author_email")]
    pub commit_author_email: String,
}

fn default_dedup_enabled() -> bool {
    true
}

fn default_dedup_threshold() -> f32 {
    0.80
}

fn default_related_min_score() -> f32 {
    0.50
}

fn default_related_limit() -> usize {
    5
}

fn default_archive_prefix() -> String {
    "_archive".to_string()
}

/// How archiving treats inbound links to the archived document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchiveLinkPolicy {
    /// Point each link at the document's archived location.
    #[default]
    Repoint,
    /// Replace each link with plain text (the label stays, the link goes).
    Unlink,
}

/// `prefix` as a clean `a/b` directory path: surrounding slashes dropped, and
/// every segment required to be a plain name (no empty, `.` or `..` segment,
/// no backslash).
pub fn normalize_archive_prefix(prefix: &str) -> Result<String, String> {
    let trimmed = prefix.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Err("must name a directory".to_string());
    }
    if trimmed.contains('\\') {
        return Err("must use `/` separators".to_string());
    }
    if trimmed
        .split('/')
        .any(|s| s.is_empty() || s == "." || s == "..")
    {
        return Err("must not contain empty, `.` or `..` segments".to_string());
    }
    Ok(trimmed.to_string())
}

fn default_commit_author_name() -> String {
    "mcp-md-wiki".to_string()
}

fn default_commit_author_email() -> String {
    "mcp-md-wiki@localhost".to_string()
}

impl Default for WriteConfig {
    fn default() -> Self {
        Self {
            dedup_enabled: default_dedup_enabled(),
            dedup_threshold: default_dedup_threshold(),
            related_min_score: default_related_min_score(),
            related_limit: default_related_limit(),
            archive_prefix: default_archive_prefix(),
            archive_links: ArchiveLinkPolicy::default(),
            commit_author_name: default_commit_author_name(),
            commit_author_email: default_commit_author_email(),
        }
    }
}

fn default_bearer_token_env() -> String {
    "MCP_BEARER_TOKEN".into()
}

/// Configuration for retrieval (search) behaviour.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SearchConfig {
    /// Enable hybrid sparse+dense retrieval with RRF fusion. When `false`, search
    /// uses the dense vector only (legacy behaviour). Toggling this does NOT require
    /// a reindex — both named vectors are always stored.
    #[serde(default = "default_true")]
    pub hybrid: bool,
    /// Number of candidates fetched from each arm (dense + sparse) before RRF fusion.
    /// Higher values improve recall at the cost of latency.
    #[serde(default = "default_rrf_candidates")]
    pub rrf_candidates: usize,
    /// Enable exact-phrase matching for double-quoted spans in a query (e.g.
    /// `"node:ares"`). Adds a phrase-filtered prefetch arm fused via the same RRF
    /// as dense/sparse, independent of `hybrid`. Requires a Qdrant server new
    /// enough to support `phrase_matching` text indexes — `ensure_collection`
    /// degrades gracefully (logs and disables phrase matching for the process)
    /// when an older server rejects it, so this never fails startup. When
    /// `false`, quoted text is treated as literal characters and no phrase index
    /// is created.
    #[serde(default = "default_true")]
    pub phrase: bool,
    /// Global minimum relevance score floor. Results below this threshold are
    /// dropped before returning. `None` (the default) disables the floor.
    ///
    /// Note: RRF scores are ~0.01–0.03 — set accordingly whenever a fused arm
    /// can run, which is NOT gated by `hybrid` alone. `retrieval::search`
    /// dispatches to the fused `hybrid_search` path (RRF score) whenever sparse
    /// is present (`hybrid: true`) OR a query contains a quoted phrase and
    /// `phrase` is enabled — see [`SearchOptions::rrf_candidates`]'s doc comment
    /// for the same "any fused arm" framing. `phrase` defaults to `true`, so a
    /// deployment with `hybrid: false` still fuses (and lands on the RRF scale)
    /// for any query with a `"quoted span"`; only a query with no quoted phrase
    /// at all takes the plain dense-cosine path in that configuration. Setting a
    /// dense-cosine-scale `min_score` (e.g. 0.5) under `hybrid: false` silently
    /// zeroes out results for every phrase query rather than erroring, since the
    /// fused score can never clear a cosine-appropriate floor.
    #[serde(default)]
    pub min_score: Option<f32>,
    /// Per-document result diversity: the maximum number of chunks from a single
    /// document allowed to occupy the final result set (see `retrieval::search`'s
    /// diversity-cap comment for the full funnel-placement reasoning). Chunks
    /// beyond the cap are dropped in favor of the next-best chunk from a
    /// different document, so this bounds monopolization without discarding a
    /// document's top N chunks when several genuinely are the best answer.
    ///
    /// `None` disables diversity entirely, restoring historical behaviour (a
    /// single document may fill every result slot) — same `Option` convention
    /// as `min_score` above: set explicit `null` in YAML to opt out. Defaults to
    /// `Some(3)` rather than `None`: issue #86 established that one prolific
    /// document silently crowding out the rest of the corpus is a real,
    /// observed failure mode, so diversity ships on by default with a value
    /// conservative enough (3 of a default 10-result page) to preserve
    /// legitimate multi-chunk relevance without obviously degrading results
    /// that were never a monoculture in the first place.
    #[serde(default = "default_diversity_max_per_document")]
    pub diversity_max_per_document: Option<usize>,
    /// Results returned when a caller does not specify `limit`.
    #[serde(default = "default_search_limit")]
    pub default_limit: u64,
    /// Ceiling on `limit`. A larger request is clamped to this rather than
    /// rejected, so a caller asking for more simply gets the maximum.
    ///
    /// This bounds MCP response size, not retrieval cost: candidate depth is
    /// governed by `rrf_candidates` and `reranking.candidate_limit`, which are
    /// unaffected by how many of those candidates are ultimately returned.
    /// Raising it makes responses larger, not searches slower.
    #[serde(default = "default_max_search_limit")]
    pub max_limit: u64,
    /// Size cap, in bytes, on the text `get_document`'s section mode returns
    /// for a single resolved section (#286). A section whose byte-exact
    /// slice exceeds this is returned as an outline of its sub-headings
    /// instead (`outline_only: true`) — see `retrieval::resolve_document_view`
    /// — so a caller can narrow into a still-oversized section rather than
    /// receiving a wall of text it didn't ask for. A section with no
    /// sub-headings is returned in full regardless, since there is nothing
    /// smaller to offer instead. Every outline is also capped to roughly this
    /// many bytes of entries.
    #[serde(default = "default_section_max_bytes")]
    pub section_max_bytes: usize,
    /// Which of `chunk`/`document`/`section` this deployment's `search` tool
    /// allows a caller to request at all (#286). Deserialized as
    /// [`Granularity`], so an unknown value fails to parse, naming the
    /// accepted spellings; validated at load for non-empty, no duplicates,
    /// and a non-empty EFFECTIVE set. The YAML value is matched
    /// case-sensitively against the lowercase spellings — unlike
    /// `mcp::parse_granularity`, which lowercases a CALLER's `granularity`
    /// string before matching, so a request of `"Chunk"` still resolves even
    /// though a `granularities: [Chunk]` in this list would not parse.
    ///
    /// This is the CONFIGURED set, not the effective one — `section` is
    /// dropped at read time whenever `chunking.heading_metadata` is off,
    /// since section search has nothing to group by (no `section_key`
    /// payload field) without it. [`ResolvedConfig::effective_granularities`]
    /// is the one helper that applies that rule; every consumer — call-time
    /// validation in `mcp::search`, the `search` tool's schema `enum` and
    /// `granularity` property description (`KbSearchServer::overlay_input_schema`),
    /// and the composed description (`descriptions::granularity_sentence`) —
    /// reads through it rather than re-deriving the subtraction, so they can
    /// never disagree about what is actually enabled.
    ///
    /// Defaults to all three, so an existing deployment's caller-visible
    /// `search` behavior is unchanged. `Applied` classification in
    /// `reload.rs`: restricting or widening this set takes effect on the
    /// very next `search` call — nothing about it requires a reindex.
    #[serde(default = "default_granularities")]
    pub granularities: Vec<Granularity>,
}

/// One `search` result granularity — shared by `search.granularities`
/// (config) and `mcp::search`'s call-time resolution, so both sides model
/// the same closed set. Serialized lowercase (`chunk`/`document`/`section`),
/// which is both the YAML spelling and the caller-facing one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Granularity {
    /// One row per chunk (scored snippet). Requires a query.
    Chunk,
    /// One row per document. Serves both query and no-query (enumeration).
    Document,
    /// One row per heading section (path + line range, no text). Requires a
    /// query and `chunking.heading_metadata`.
    Section,
}

impl Granularity {
    /// Every granularity, in the canonical order used wherever they are
    /// enumerated: the effective set, the schema `enum`, and
    /// `descriptions::granularity_sentence`.
    pub const ALL: [Granularity; 3] = [
        Granularity::Chunk,
        Granularity::Document,
        Granularity::Section,
    ];

    /// The canonical lowercase spelling (identical to the serde form).
    pub fn as_str(self) -> &'static str {
        match self {
            Granularity::Chunk => "chunk",
            Granularity::Document => "document",
            Granularity::Section => "section",
        }
    }

    /// Whether this granularity can serve a `search` call with no query
    /// (enumeration). Only `document` can: `chunk` and `section` rank by a
    /// query and have nothing to rank without one.
    pub fn supports_no_query(self) -> bool {
        matches!(self, Granularity::Document)
    }
}

impl std::fmt::Display for Granularity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `search.granularities` minus `section` when `heading_metadata` is off, in
/// [`Granularity::ALL`]'s canonical order regardless of how the YAML listed
/// them — the single definition behind
/// [`ResolvedConfig::effective_granularities`], also used by load-time
/// validation (which runs before a `ResolvedConfig` exists).
fn effective_granularities(search: &SearchConfig, chunking: &ChunkingConfig) -> Vec<Granularity> {
    Granularity::ALL
        .into_iter()
        .filter(|g| search.granularities.contains(g))
        .filter(|&g| g != Granularity::Section || chunking.heading_metadata)
        .collect()
}

/// Whether `section` is configured in `search.granularities` but dropped
/// from the effective set because `chunking.heading_metadata` is off — as
/// opposed to an operator simply not listing it.
fn section_gated_off(search: &SearchConfig, chunking: &ChunkingConfig) -> bool {
    search.granularities.contains(&Granularity::Section) && !chunking.heading_metadata
}

/// The load-time warning for an operator who listed `section` in
/// `search.granularities` while `chunking.heading_metadata` is off (#286).
/// `None` unless the key was set explicitly: the default set includes
/// `section`, so a config that never mentions `search.granularities` would
/// otherwise warn on every startup and reload about a choice nobody made.
fn section_gated_off_warning(
    search: &SearchConfig,
    chunking: &ChunkingConfig,
    granularities_explicit: bool,
) -> Option<String> {
    if !granularities_explicit || !section_gated_off(search, chunking) {
        return None;
    }
    Some(format!(
        "search.granularities lists section, but chunking.heading_metadata is off, so section \
         is disabled (enabled: {}) — enable chunking.heading_metadata to offer it",
        effective_granularities(search, chunking)
            .iter()
            .map(|g| g.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            hybrid: true,
            rrf_candidates: default_rrf_candidates(),
            phrase: default_true(),
            min_score: None,
            diversity_max_per_document: default_diversity_max_per_document(),
            default_limit: default_search_limit(),
            max_limit: default_max_search_limit(),
            section_max_bytes: default_section_max_bytes(),
            granularities: default_granularities(),
        }
    }
}

fn default_granularities() -> Vec<Granularity> {
    Granularity::ALL.to_vec()
}

fn default_rrf_candidates() -> usize {
    50
}

fn default_diversity_max_per_document() -> Option<usize> {
    Some(3)
}

fn default_search_limit() -> u64 {
    10
}

fn default_max_search_limit() -> u64 {
    50
}

fn default_section_max_bytes() -> usize {
    16000
}

/// `ui` — pure YAML tuning knobs for the knowledge-base web UI (issue #53). No
/// secrets, no bootstrap wiring, so unlike `source`/`embedding` there is no
/// env-only split and no `Resolved*` counterpart: the parsed struct is copied
/// straight onto `ResolvedConfig`, same as `rate_limit` and `search`.
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
#[serde(deny_unknown_fields)]
pub struct UiConfig {
    #[serde(default)]
    pub semantic_edges: SemanticEdgesConfig,
    /// Put the same bearer-auth layer that guards `/mcp` in front of every `/api/*`
    /// route (#297). Off by default: the web UI is normally reached through an
    /// SSO proxy and its routes are open. The static UI shell and assets stay open
    /// either way. Read once at startup, so changing it needs a restart.
    #[serde(default)]
    pub api_auth: bool,
}

/// Precomputed semantic (kNN) graph edges shown alongside markdown-link edges
/// in the web UI's graph view. Off by default: computing them costs a Qdrant
/// `recommend` query per indexed document on every run.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SemanticEdgesConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Number of nearest-neighbor edges to keep per document (after dedup and
    /// the `min_score` filter), highest score first.
    #[serde(default = "default_semantic_edges_k")]
    pub k: u64,
    /// Minimum cosine similarity for a neighbor to be kept as an edge.
    #[serde(default = "default_semantic_edges_min_score")]
    pub min_score: f32,
}

impl Default for SemanticEdgesConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            k: default_semantic_edges_k(),
            min_score: default_semantic_edges_min_score(),
        }
    }
}

fn default_semantic_edges_k() -> u64 {
    5
}

fn default_semantic_edges_min_score() -> f32 {
    0.6
}

/// `formatting` — how the write tools normalise a document before storing it. Pure
/// YAML tuning, no secrets, so the parsed struct is copied straight onto
/// `ResolvedConfig` and read fresh on every write: a reload applies at once.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FormattingConfig {
    #[serde(default)]
    pub markdown: MarkdownFormatConfig,
}

/// `formatting.markdown` — automatic markdown formatting (rumdl's auto-fixes) of every
/// `.md` / `.markdown` document `write_document` stores. See `markdown_fmt.rs`.
///
/// The defaults are the maintainer's own policy: rumdl's `standard` flavor with only
/// `MD013` (line length) switched off, everything else at rumdl's defaults.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MarkdownFormatConfig {
    /// Format documents on write. When off, content is stored exactly as sent.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// rumdl markdown flavor: `standard` (also `gfm`, `commonmark`), `mkdocs`,
    /// `obsidian`, `mdx`, `pandoc`, `quarto`, `kramdown`, `hugo`, `myst`, ...
    #[serde(default = "default_markdown_flavor")]
    pub flavor: String,
    /// Rule ids to switch off (`MD013`, `MD033`, ...).
    #[serde(default = "default_markdown_disable")]
    pub disable: Vec<String>,
    /// Path of a full rumdl config (`.rumdl.toml`), relative to the knowledge-base
    /// root. When set it replaces `flavor` and `disable`: rumdl reads the whole policy
    /// from that file. A file that cannot be loaded leaves the document unformatted
    /// and says so in the write result.
    #[serde(default)]
    pub config_file: Option<String>,
}

#[cfg(test)]
impl FormattingConfig {
    /// Formatting switched off: what every test that asserts the exact bytes a write
    /// stores builds its `ResolvedConfig` with, so a markdown fix never changes them.
    pub fn off() -> Self {
        Self {
            markdown: MarkdownFormatConfig {
                enabled: false,
                ..MarkdownFormatConfig::default()
            },
        }
    }
}

impl Default for MarkdownFormatConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            flavor: default_markdown_flavor(),
            disable: default_markdown_disable(),
            config_file: None,
        }
    }
}

fn default_markdown_flavor() -> String {
    "standard".into()
}

fn default_markdown_disable() -> Vec<String> {
    crate::markdown_fmt::DEFAULT_DISABLED_RULES
        .iter()
        .map(|rule| (*rule).to_string())
        .collect()
}

/// `lint` — which corpus health checks run when none is named (#354), and their
/// thresholds. Pure YAML tuning, no secrets, so like `ui` and `search` the parsed
/// struct is copied straight onto `ResolvedConfig`. Every value is read fresh on
/// each `lint` run / `GET /status/lint` request, so a reload applies at once.
/// Naming a check explicitly (`lint --check X`, `?check=X`) runs it whatever its
/// enable flag says.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LintConfig {
    /// Enable the dead-link check.
    #[serde(default = "default_true")]
    pub dead_links: bool,
    /// Enable the orphan check (documents no other document links to).
    #[serde(default = "default_true")]
    pub orphans: bool,
    /// Enable the stale-document check.
    #[serde(default = "default_true")]
    pub stale: bool,
    /// Enable the oversize-document check.
    #[serde(default = "default_true")]
    pub oversize: bool,
    /// Enable the tag audit (singleton tags and tags outside a declared enum).
    #[serde(default = "default_true")]
    pub tags: bool,
    /// Documents exempt from the orphan check (hubs, indexes, home pages):
    /// KB-relative paths or globs, matched like `indexing.include`.
    #[serde(default)]
    pub orphan_entry_points: Vec<String>,
    /// A document not updated for this many days is stale.
    #[serde(default = "default_lint_stale_after_days")]
    pub stale_after_days: u64,
    /// The shorter threshold for a document whose `status` is `draft`.
    #[serde(default = "default_lint_draft_stale_after_days")]
    pub draft_stale_after_days: u64,
    /// Frontmatter date/timestamp field read for a document's last update. A
    /// document without a parseable value falls back to its file's modification
    /// time as of the last index run, which resets on a fresh clone or pull and is
    /// the weaker signal.
    #[serde(default = "default_lint_stale_field")]
    pub stale_field: String,
    /// A document with more lines than this is oversize.
    #[serde(default = "default_lint_max_lines")]
    pub max_lines: u64,
    /// A document larger than this many bytes is oversize. Unset: use
    /// `search.section_max_bytes`, the size past which a whole-document read
    /// degrades to an outline.
    #[serde(default)]
    pub max_bytes: Option<u64>,
    /// Frontmatter field audited by the tag check.
    #[serde(default = "default_lint_tags_field")]
    pub tags_field: String,
}

impl Default for LintConfig {
    fn default() -> Self {
        Self {
            dead_links: true,
            orphans: true,
            stale: true,
            oversize: true,
            tags: true,
            orphan_entry_points: Vec::new(),
            stale_after_days: default_lint_stale_after_days(),
            draft_stale_after_days: default_lint_draft_stale_after_days(),
            stale_field: default_lint_stale_field(),
            max_lines: default_lint_max_lines(),
            max_bytes: None,
            tags_field: default_lint_tags_field(),
        }
    }
}

fn default_lint_stale_after_days() -> u64 {
    365
}

fn default_lint_draft_stale_after_days() -> u64 {
    90
}

fn default_lint_stale_field() -> String {
    "updated".into()
}

fn default_lint_max_lines() -> u64 {
    2000
}

fn default_lint_tags_field() -> String {
    "tags".into()
}

/// `contradictions` — the scheduled contradiction job (#355): for each document
/// whose content changed since it was last analysed, find its nearest neighbours by
/// stored vector, and (optionally) ask an LLM judge whether each pair conflicts.
/// Report-only: the findings are stored in the state DB and listed by the
/// `contradictions` subcommand and `GET /status/contradictions`; nothing is written
/// to a document.
///
/// Every YAML key here is a tuning knob or a name indirection. The judge's endpoint
/// and model are env-only, like `reranking`'s: `CONTRADICTIONS_JUDGE_MODEL`
/// (required when `judge` is on; no model is defaulted), `CONTRADICTIONS_JUDGE_BASE_URL`
/// (required for `openai`; optional for `anthropic`) and the API key named by
/// `judge_api_key_env` live on [`ResolvedJudgeConfig`]. `enabled`, `interval_secs`,
/// `top_k`, `min_similarity` and `max_pairs_per_run` are read fresh by every run; the
/// judge settings are baked into a client built once at startup.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ContradictionsConfig {
    /// Run the scheduled job. Off by default: it reads document text and, with a
    /// judge, spends model calls.
    #[serde(default)]
    pub enabled: bool,
    /// Seconds between scheduled runs.
    #[serde(default = "default_contradictions_interval_secs")]
    pub interval_secs: u64,
    /// Nearest neighbours considered per changed document.
    #[serde(default = "default_contradictions_top_k")]
    pub top_k: u64,
    /// A neighbour scoring below this dense similarity is not a candidate pair.
    #[serde(default = "default_contradictions_min_similarity")]
    pub min_similarity: f32,
    /// Most pairs one run evaluates; the rest carry over to the next run.
    #[serde(default = "default_contradictions_max_pairs_per_run")]
    pub max_pairs_per_run: usize,
    /// Ask an LLM judge about each candidate pair. Off: pairs are recorded as
    /// `candidate` and nothing leaves the process.
    #[serde(default)]
    pub judge: bool,
    /// Wire format the judge speaks: `openai` (any OpenAI-compatible
    /// `/chat/completions` server) or `anthropic` (the Messages API).
    #[serde(default = "default_contradictions_judge_provider")]
    pub judge_provider: crate::judge::Provider,
    /// Name of the env var containing the judge's API key. Required for
    /// `anthropic`, optional for `openai`. Only read when `judge` is on.
    #[serde(default = "default_contradictions_judge_api_key_env")]
    pub judge_api_key_env: String,
    /// Per-request timeout for a judge call, in seconds.
    #[serde(default = "default_contradictions_judge_timeout_secs")]
    pub judge_timeout_secs: u64,
    /// Per-document byte budget for the judge request.
    #[serde(default = "default_contradictions_judge_max_document_bytes")]
    pub judge_max_document_bytes: usize,
}

impl Default for ContradictionsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            interval_secs: default_contradictions_interval_secs(),
            top_k: default_contradictions_top_k(),
            min_similarity: default_contradictions_min_similarity(),
            max_pairs_per_run: default_contradictions_max_pairs_per_run(),
            judge: false,
            judge_provider: default_contradictions_judge_provider(),
            judge_api_key_env: default_contradictions_judge_api_key_env(),
            judge_timeout_secs: default_contradictions_judge_timeout_secs(),
            judge_max_document_bytes: default_contradictions_judge_max_document_bytes(),
        }
    }
}

/// Shortest `contradictions.interval_secs`: a run reads documents and may call a
/// paid model, so a tight loop is never what was meant.
pub const MIN_CONTRADICTIONS_INTERVAL_SECS: u64 = 60;
/// Largest `contradictions.top_k`.
pub const MAX_CONTRADICTIONS_TOP_K: u64 = 20;

fn default_contradictions_interval_secs() -> u64 {
    86_400
}

fn default_contradictions_top_k() -> u64 {
    5
}

fn default_contradictions_min_similarity() -> f32 {
    0.80
}

fn default_contradictions_max_pairs_per_run() -> usize {
    200
}

fn default_contradictions_judge_provider() -> crate::judge::Provider {
    crate::judge::Provider::OpenAi
}

fn default_contradictions_judge_api_key_env() -> String {
    "CONTRADICTIONS_JUDGE_API_KEY".into()
}

fn default_contradictions_judge_timeout_secs() -> u64 {
    120
}

fn default_contradictions_judge_max_document_bytes() -> usize {
    crate::judge::DEFAULT_JUDGE_DOC_BYTES
}

/// Resolved contradiction-judge wiring — only present when `contradictions.judge`
/// is on and every required environment value is set.
#[derive(Debug, Clone)]
pub struct ResolvedJudgeConfig {
    pub provider: crate::judge::Provider,
    /// `CONTRADICTIONS_JUDGE_BASE_URL`; for `anthropic` an unset variable resolves to
    /// [`crate::judge::ANTHROPIC_DEFAULT_BASE_URL`].
    pub base_url: String,
    /// `CONTRADICTIONS_JUDGE_MODEL`. No default: the operator names the model.
    pub model: String,
    pub api_key: Option<String>,
    pub request_timeout: Duration,
    pub max_document_bytes: usize,
}

/// Resolved embedding config — all required fields are guaranteed present.
#[derive(Debug, Clone)]
pub struct ResolvedEmbeddingConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub vector_size: u64,
    pub batch_size: usize,
    pub request_timeout_secs: u64,
    pub batch_concurrency: usize,
    pub query_prefix: String,
    pub document_prefix: String,
}

/// Resolved Qdrant config — `url` is guaranteed present.
#[derive(Debug, Clone)]
pub struct ResolvedQdrantConfig {
    pub url: String,
    pub collection: String,
}

/// Where a single resolved setting's value came from. Never carries a secret
/// VALUE — for the `*_env` indirection fields (`embedding.api_key`,
/// `reranking.api_key`) this names the env var that was read, not its contents.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum SettingSource {
    /// Read from the named environment variable.
    Env { var: String },
    /// Read from the YAML config file (the setting's top-level section was present
    /// in the parsed document).
    Yaml,
    /// Neither ENV nor the YAML file supplied a value; the built-in default applies
    /// (or, for an optional secret like an API key, none was configured at all).
    Default,
}

impl SettingSource {
    /// Human-readable form for logs and `/status`, e.g. `"env EMBEDDING_BASE_URL"`.
    pub fn describe(&self) -> String {
        match self {
            SettingSource::Env { var } => format!("env {var}"),
            SettingSource::Yaml => "yaml".to_string(),
            SettingSource::Default => "default".to_string(),
        }
    }
}

/// Provenance of every resolved setting, keyed by dotted config path (e.g.
/// `"embedding.base_url"`). Built once in [`Config::resolve`] and carried on
/// [`ResolvedConfig`] so the startup log and `/status` can both report it without
/// re-deriving anything — this is what would have made `RERANKING_CANDIDATE_LIMIT`
/// silently overriding YAML obvious immediately instead of requiring a source read.
///
/// YAML-only settings are tracked at *section* granularity: a setting reports
/// `Yaml` if its top-level YAML section (e.g. `chunking:`) was present in the
/// parsed document, even if that specific leaf relied on its own default within
/// the section. Full leaf-level precision would need a second walk of the parsed
/// document per field; section granularity answers the practically useful question
/// — "is my config.yaml being read at all for this area" — far more cheaply.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct ConfigProvenance(pub BTreeMap<String, SettingSource>);

impl ConfigProvenance {
    /// Log one INFO line summarizing every setting's source. Never logs a secret
    /// VALUE — only which source (env var name, yaml, or default) supplied it.
    pub fn log(&self) {
        use std::fmt::Write as _;
        let mut lines = String::from("Configuration provenance (source of each resolved setting):");
        for (name, source) in &self.0 {
            let _ = write!(lines, "\n  {name}: {}", source.describe());
        }
        info!("{lines}");
    }
}

/// Env var names this project used to honor as overrides and no longer does. A
/// deployment that still sets one of these silently stops applying it — this list
/// is the safety net: [`Config::resolve`] warns once at startup for each one found
/// set, naming it explicitly, rather than leaving the drift to be discovered by
/// reading source.
///
/// `RERANKING_ENABLED` and `RERANKING_CANDIDATE_LIMIT` are pure tuning knobs that
/// moved to YAML-only (`reranking.enabled` / `reranking.candidate_limit`) — this is
/// exactly the incident that motivated this list: a deployed
/// `RERANKING_CANDIDATE_LIMIT` silently overrode a YAML change until someone read
/// the source to find out why.
pub const DEPRECATED_ENV_VARS: &[&str] = &["RERANKING_ENABLED", "RERANKING_CANDIDATE_LIMIT"];

/// Which of [`DEPRECATED_ENV_VARS`] are currently set in the process environment.
/// Pure function (no logging) so tests can assert on detection without capturing
/// tracing output.
fn deprecated_env_vars_present() -> Vec<&'static str> {
    DEPRECATED_ENV_VARS
        .iter()
        .copied()
        .filter(|name| std::env::var(name).is_ok())
        .collect()
}

/// Dotted setting name → the top-level YAML section it lives under, for every
/// YAML-only setting. Drives [`ConfigProvenance`]'s `Yaml`/`Default` split for
/// these fields — see that type's doc comment for the section-granularity caveat.
const YAML_ONLY_SETTINGS: &[(&str, &str)] = &[
    ("source.git_token_env", "source"),
    ("indexing.include", "indexing"),
    ("indexing.exclude", "indexing"),
    ("indexing.exclude_files", "indexing"),
    ("indexing.reconcile_interval_secs", "indexing"),
    ("frontmatter.required", "frontmatter"),
    ("frontmatter.indexed_fields", "frontmatter"),
    ("frontmatter.defaults", "frontmatter"),
    ("frontmatter.allowed", "frontmatter"),
    ("chunking.max_chunk_size", "chunking"),
    ("chunking.target_chunk_size", "chunking"),
    ("chunking.prepend_description", "chunking"),
    ("chunking.prepend_heading_path", "chunking"),
    ("chunking.heading_metadata", "chunking"),
    ("chunking.embedding_prefix_field", "chunking"),
    ("embedding.api_key_env", "embedding"),
    ("embedding.batch_size", "embedding"),
    ("embedding.request_timeout_secs", "embedding"),
    ("embedding.batch_concurrency", "embedding"),
    ("embedding.query_prefix", "embedding"),
    ("embedding.document_prefix", "embedding"),
    ("validation.enabled", "validation"),
    ("validation.strict", "validation"),
    ("validation.lint_command", "validation"),
    ("validation.lint_timeout_secs", "validation"),
    ("webhook.secret_env", "webhook"),
    ("webhook.provider", "webhook"),
    ("mcp.bearer_token_env", "mcp"),
    ("mcp.allow_unauthenticated", "mcp"),
    ("mcp.instructions", "mcp"),
    ("mcp.metadata_refresh_secs", "mcp"),
    ("mcp.allowed_hosts", "mcp"),
    ("mcp.extensions_path", "mcp"),
    ("mcp.disabled_tools", "mcp"),
    ("mcp.enabled_tools", "mcp"),
    ("mcp.policy", "mcp"),
    ("mcp.tokens", "mcp"),
    ("mcp.principals", "mcp"),
    ("mcp.oauth.enabled", "mcp"),
    ("mcp.oauth.issuer", "mcp"),
    ("mcp.oauth.jwks_uri", "mcp"),
    ("mcp.oauth.audience", "mcp"),
    ("mcp.oauth.resource", "mcp"),
    ("mcp.oauth.required_scope", "mcp"),
    ("mcp.oauth.required_scopes", "mcp"),
    ("mcp.oauth.scopes_supported", "mcp"),
    ("mcp.oauth.audiences", "mcp"),
    ("mcp.oauth.scope_claims", "mcp"),
    ("mcp.oauth.principal_claims", "mcp"),
    ("mcp.oauth.algorithms", "mcp"),
    ("mcp.oauth.leeway_secs", "mcp"),
    ("mcp.oauth.max_token_age_secs", "mcp"),
    ("mcp.oauth.allowed_client_ids", "mcp"),
    ("mcp.oauth.required_claims", "mcp"),
    ("mcp.oauth.require_at_jwt", "mcp"),
    ("mcp.oauth.allow_unscoped_tokens", "mcp"),
    ("mcp.oauth.allow_insecure_http", "mcp"),
    ("mcp.oauth.accept_static_bearer", "mcp"),
    ("rate_limit.enabled", "rate_limit"),
    ("rate_limit.requests_per_second", "rate_limit"),
    ("rate_limit.burst_size", "rate_limit"),
    ("rate_limit.client_ip_source", "rate_limit"),
    ("write.dedup_enabled", "write"),
    ("write.dedup_threshold", "write"),
    ("write.related_min_score", "write"),
    ("write.related_limit", "write"),
    ("write.archive_prefix", "write"),
    ("write.archive_links", "write"),
    ("write.commit_author_name", "write"),
    ("write.commit_author_email", "write"),
    ("search.hybrid", "search"),
    ("search.rrf_candidates", "search"),
    ("search.phrase", "search"),
    ("search.min_score", "search"),
    ("search.diversity_max_per_document", "search"),
    ("search.default_limit", "search"),
    ("search.max_limit", "search"),
    ("search.section_max_bytes", "search"),
    ("search.granularities", "search"),
    ("reranking.enabled", "reranking"),
    ("reranking.candidate_limit", "reranking"),
    ("reranking.max_document_bytes", "reranking"),
    ("reranking.api_key_env", "reranking"),
    ("ui.semantic_edges.enabled", "ui"),
    ("ui.semantic_edges.k", "ui"),
    ("ui.semantic_edges.min_score", "ui"),
    ("ui.api_auth", "ui"),
    ("lint.dead_links", "lint"),
    ("lint.orphans", "lint"),
    ("lint.stale", "lint"),
    ("lint.oversize", "lint"),
    ("lint.tags", "lint"),
    ("lint.orphan_entry_points", "lint"),
    ("lint.stale_after_days", "lint"),
    ("lint.draft_stale_after_days", "lint"),
    ("lint.stale_field", "lint"),
    ("lint.max_lines", "lint"),
    ("lint.max_bytes", "lint"),
    ("lint.tags_field", "lint"),
    ("formatting.markdown.enabled", "formatting"),
    ("formatting.markdown.flavor", "formatting"),
    ("formatting.markdown.disable", "formatting"),
    ("formatting.markdown.config_file", "formatting"),
    ("contradictions.enabled", "contradictions"),
    ("contradictions.interval_secs", "contradictions"),
    ("contradictions.top_k", "contradictions"),
    ("contradictions.min_similarity", "contradictions"),
    ("contradictions.max_pairs_per_run", "contradictions"),
    ("contradictions.judge", "contradictions"),
    ("contradictions.judge_provider", "contradictions"),
    ("contradictions.judge_api_key_env", "contradictions"),
    ("contradictions.judge_timeout_secs", "contradictions"),
    ("contradictions.judge_max_document_bytes", "contradictions"),
    ("memory.enabled", "memory"),
    ("memory.root", "memory"),
    ("memory.default_area", "memory"),
    ("memory.default_status", "memory"),
    ("memory.duplicate_threshold", "memory"),
];

/// Recursively flattens a `serde_json::Value` tree into dot-joined leaf paths,
/// mirroring [`YAML_ONLY_SETTINGS`]'s naming convention (e.g. `"ui.semantic_edges.k"`).
/// A non-empty mapping is a sub-struct and is descended into; anything else —
/// including an EMPTY mapping, which is how a `HashMap`-typed field
/// (`frontmatter.defaults`/`allowed`) serializes at its default value — is treated
/// as a leaf, since no real config sub-struct in this file has zero fields.
#[cfg(test)]
fn collect_leaf_paths(value: &serde_json::Value, prefix: String, out: &mut HashSet<String>) {
    match value.as_object() {
        Some(map) if !map.is_empty() => {
            for (k, v) in map {
                let key = k.as_str();
                let path = if prefix.is_empty() {
                    key.to_string()
                } else {
                    format!("{prefix}.{key}")
                };
                collect_leaf_paths(v, path, out);
            }
        }
        _ => {
            out.insert(prefix);
        }
    }
}

/// The dotted leaf-path set of every YAML-deserializable [`Config`] field, derived
/// from `Config::default()`'s own serialization rather than hand-listed a second
/// time. This is the ground truth [`YAML_ONLY_SETTINGS`]'s own bidirectional
/// drift test (below) checks itself against — and, `pub(crate)` so it is not
/// duplicated, the exact same ground truth `reload::diff`'s bidirectional drift
/// test (#226, `reload.rs`) checks its own hand-maintained table against. One
/// derivation, two hand-maintained lists it polices, rather than two ad hoc
/// re-derivations that could themselves drift apart from each other.
#[cfg(test)]
pub(crate) fn config_setting_leaf_paths() -> HashSet<String> {
    let mut config = Config::default();
    // `oauth_resource_server::OAuthConfig` skips an optional key that is `None` when
    // serializing, so a `None` default would drop that key from this ground truth.
    // Give every one of them a value; `required_scope` and `scopes_supported`
    // already have one from this application's defaults (`apply_mcp_oauth_defaults`).
    config.mcp.oauth.jwks_uri.get_or_insert_with(String::new);
    config
        .mcp
        .oauth
        .required_scope
        .get_or_insert_with(String::new);
    config
        .mcp
        .oauth
        .scopes_supported
        .get_or_insert_with(Vec::new);
    let value = serde_json::to_value(config)
        .expect("every Config field type must round-trip through serde_json");
    let mut leaves = HashSet::new();
    collect_leaf_paths(&value, String::new(), &mut leaves);
    leaves
}

/// Every top-level section name [`YAML_ONLY_SETTINGS`] can point at. Used to filter
/// a parsed document's top-level keys down to ones this project actually resolves,
/// so an already-rejected (`deny_unknown_fields`) or renamed section cannot end up
/// looking like a recognized one.
const KNOWN_SECTIONS: &[&str] = &[
    "source",
    "indexing",
    "frontmatter",
    "chunking",
    "embedding",
    "validation",
    "webhook",
    "mcp",
    "rate_limit",
    "write",
    "search",
    "reranking",
    "ui",
    "lint",
    "formatting",
    "contradictions",
];

/// Whether `content` sets `search.granularities` itself, as opposed to leaving it
/// to its default. Leaf-level, unlike [`yaml_top_level_sections`]: a `search:`
/// section that only sets `hybrid` does not count. Best-effort in the same way —
/// unparseable content reports `false`.
fn yaml_sets_search_granularities(content: &str) -> bool {
    crate::yaml::from_str::<serde_json::Value>(content)
        .ok()
        .as_ref()
        .and_then(|v| v.get("search"))
        .and_then(|search| search.get("granularities"))
        .is_some_and(|g| !g.is_null())
}

/// Top-level YAML section keys actually present in `content`, intersected with
/// [`KNOWN_SECTIONS`]. Best-effort: if `content` fails to parse as generic YAML
/// (should not happen — `Config::load` only calls this after already deserializing
/// the same content into a typed `Config`), an empty set is returned, which just
/// makes every YAML-only setting report `Default` provenance rather than failing
/// the whole load over an observability nicety.
fn yaml_top_level_sections(content: &str) -> HashSet<&'static str> {
    let Ok(value) = crate::yaml::from_str::<serde_json::Value>(content) else {
        return HashSet::new();
    };
    let Some(mapping) = value.as_object() else {
        return HashSet::new();
    };
    KNOWN_SECTIONS
        .iter()
        .copied()
        .filter(|section| mapping.contains_key(*section))
        .collect()
}

/// Whether `area` can name a folder under `memory.root`: one path segment, visible
/// ASCII letters, digits, `-` and `_`, not starting with `_` or `.` (which are reserved
/// for archive and hidden directories).
pub(crate) fn valid_memory_area(area: &str) -> bool {
    (1..=64).contains(&area.len())
        && area
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        && !area.starts_with('_')
}

/// Validates a tool-name list — `mcp.disabled_tools` or `mcp.enabled_tools` — against
/// `descriptions::TOOL_NAMES`: bails naming every unknown name at once, then bails on
/// the first duplicate. Shared by both settings' validation in
/// [`Config::resolve_inner`] since this much of the check is identical between a
/// blocklist and an allowlist; each setting's own axis (a blocklist must not disable
/// every tool, an allowlist must not be empty) is checked separately by the caller,
/// since the two mean opposite things for the same edge case.
///
/// Cross-module edge: `descriptions::TOOL_NAMES` is the one place both this check and
/// `mcp/`'s dispatch (`KbSearchServer::enabled_tool_router`) agree on which tool
/// names are real, so a typo here is caught at startup rather than silently doing
/// nothing (an unknown name in `ToolRouter::disable_route` is a no-op) or crashing a
/// live `tools/call`.
fn validate_tool_name_list(names: &[String], setting: &str) -> anyhow::Result<()> {
    let valid: std::collections::HashSet<&str> = crate::descriptions::all_tool_names().collect();
    let mut unknown: Vec<&str> = names
        .iter()
        .map(|t| t.as_str())
        .filter(|t| !valid.contains(t))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        unknown.dedup();
        anyhow::bail!(
            "{setting} names unknown tool(s): {} — valid names are {}",
            unknown.join(", "),
            crate::descriptions::all_tool_names()
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let mut seen = std::collections::HashSet::new();
    let mut duplicates: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|t| !seen.insert(*t))
        .collect();
    if !duplicates.is_empty() {
        duplicates.sort_unstable();
        duplicates.dedup();
        anyhow::bail!(
            "{setting} contains duplicate value(s): {}",
            duplicates.join(", ")
        );
    }
    Ok(())
}

/// Fully resolved configuration — all required fields validated and present.
#[derive(Debug, Clone)]
pub struct ResolvedConfig {
    pub source: ResolvedSourceConfig,
    pub indexing: IndexingConfig,
    pub frontmatter: FrontmatterConfig,
    pub chunking: ChunkingConfig,
    pub embedding: ResolvedEmbeddingConfig,
    pub qdrant: ResolvedQdrantConfig,
    pub validation: ValidationConfig,
    pub webhook: WebhookConfig,
    pub mcp: ResolvedMcpConfig,
    pub rate_limit: RateLimitConfig,
    pub write: WriteConfig,
    pub search: SearchConfig,
    pub reranking: Option<ResolvedRerankingConfig>,
    pub ui: UiConfig,
    pub lint: LintConfig,
    /// How the write tools format a markdown document before storing it.
    pub formatting: FormattingConfig,
    /// The scheduled contradiction job's YAML settings (#355).
    pub contradictions: ContradictionsConfig,
    /// The contradiction judge's wiring — `Some` only when `contradictions.judge` is on.
    pub contradictions_judge: Option<ResolvedJudgeConfig>,
    /// The memory tool group's settings (validated; `enabled` is what turns it on).
    pub memory: MemoryConfig,
    /// Where every resolved setting's value came from — see [`ConfigProvenance`].
    pub provenance: ConfigProvenance,
}

impl Config {
    pub fn load(path: &Path) -> anyhow::Result<ResolvedConfig> {
        let (config, present_sections, granularities_explicit) = if path.exists() {
            let content = std::fs::read_to_string(path)
                .with_context(|| format!("Failed to read config file '{}'", path.display()))?;
            let config: Config = crate::yaml::from_str(&content).with_context(|| {
                format!(
                    "Failed to parse config file '{}'. \
                     If you see 'unknown field', compare your config against \
                     config.example.yaml — fields may have been added or removed.",
                    path.display()
                )
            })?;
            let sections = yaml_top_level_sections(&content);
            let granularities_explicit = yaml_sets_search_granularities(&content);
            (config, sections, granularities_explicit)
        } else {
            warn!("Config file '{}' not found, using defaults", path.display());
            (Config::default(), HashSet::new(), false)
        };
        config.resolve_inner(&present_sections, granularities_explicit)
    }

    /// Apply env var overrides and validate required fields.
    ///
    /// Thin wrapper around [`Self::resolve_inner`] with no section-presence
    /// context, so YAML-only settings conservatively report `Default` provenance.
    /// Real provenance precision comes from [`Self::load`], which does track
    /// section presence; this entry point exists for tests that only have a typed
    /// `Config` (no source text) to work with — [`Self::load`] is the only
    /// non-test caller, and it calls `resolve_inner` directly.
    #[cfg(test)]
    fn resolve(self) -> anyhow::Result<ResolvedConfig> {
        self.resolve_inner(&HashSet::new(), false)
    }

    /// Checks for the `memory` section. Always applied: a reload that turns the group
    /// on must not be the first time a bad value is noticed.
    fn validate_memory(&self) -> anyhow::Result<()> {
        let m = &self.memory;
        if !(0.0..=1.0).contains(&m.duplicate_threshold) {
            anyhow::bail!("memory.duplicate_threshold must be between 0.0 and 1.0");
        }
        if !valid_memory_area(&m.default_area) {
            anyhow::bail!(
                "memory.default_area {:?} must be 1 to 64 characters of letters, digits, '-' \
                 and '_', not starting with '_' or '.' (it becomes a folder name)",
                m.default_area
            );
        }
        let root = crate::policy::normalize_prefix(&m.root)
            .map_err(|e| anyhow::anyhow!("memory.root: {e}"))?;
        if root.is_empty() {
            anyhow::bail!(
                "memory.root must be a directory under the knowledge base root, not the root itself"
            );
        }
        if m.enabled {
            // memory_search and memory_recall rank whole documents.
            if !effective_granularities(&self.search, &self.chunking)
                .contains(&Granularity::Document)
            {
                anyhow::bail!(
                    "memory.enabled needs 'document' in search.granularities: memory_search and \
                     memory_recall search at document granularity"
                );
            }
            let archive = self.write.archive_prefix.trim_matches('/');
            if root == archive || root.starts_with(&format!("{archive}/")) {
                anyhow::bail!(
                    "memory.root '{root}' is inside write.archive_prefix '{archive}': an archived \
                     document would be indistinguishable from a memory"
                );
            }
        }
        Ok(())
    }

    /// Range checks for the `contradictions` section (#355). Always applied, like the
    /// `lint` checks: the keys are plain numbers, and a reload that turns the job on
    /// must not be the first time a bad value is noticed.
    fn validate_contradictions(&self) -> anyhow::Result<()> {
        let c = &self.contradictions;
        if c.interval_secs < MIN_CONTRADICTIONS_INTERVAL_SECS {
            anyhow::bail!(
                "contradictions.interval_secs must be >= {MIN_CONTRADICTIONS_INTERVAL_SECS}"
            );
        }
        if c.top_k == 0 || c.top_k > MAX_CONTRADICTIONS_TOP_K {
            anyhow::bail!("contradictions.top_k must be between 1 and {MAX_CONTRADICTIONS_TOP_K}");
        }
        if !(0.0..=1.0).contains(&c.min_similarity) {
            anyhow::bail!("contradictions.min_similarity must be between 0.0 and 1.0");
        }
        if c.max_pairs_per_run == 0 {
            anyhow::bail!("contradictions.max_pairs_per_run must be >= 1");
        }
        if c.judge_api_key_env.trim().is_empty() {
            anyhow::bail!("contradictions.judge_api_key_env must not be empty");
        }
        if c.judge_timeout_secs == 0 {
            anyhow::bail!("contradictions.judge_timeout_secs must be >= 1");
        }
        if c.judge_max_document_bytes == 0 {
            anyhow::bail!("contradictions.judge_max_document_bytes must be >= 1");
        }
        Ok(())
    }

    /// `granularities_explicit` is whether the YAML itself sets
    /// `search.granularities` (see [`yaml_sets_search_granularities`]); it
    /// only decides whether [`section_gated_off_warning`] fires.
    fn resolve_inner(
        self,
        present_sections: &HashSet<&'static str>,
        granularities_explicit: bool,
    ) -> anyhow::Result<ResolvedConfig> {
        // Safety net for the migration: a deployment that still sets one of these
        // silently stops applying it, since ENV/YAML are now mutually exclusive per
        // setting and these two were dropped rather than migrated. Named explicitly
        // rather than discovered by reading source, which is the whole point.
        for name in deprecated_env_vars_present() {
            warn!(
                "Environment variable {name} is set but no longer honored (it moved to \
                 YAML-only config — see deploy/config.example.yaml). It is currently a \
                 silent no-op; remove it from your deployment."
            );
        }

        let mut provenance: BTreeMap<&'static str, SettingSource> = BTreeMap::new();

        // ── ENV-only settings ───────────────────────────────────────────────────
        // Connection wiring, model identity, and bootstrap bindings each have
        // exactly one legal source: the environment. None of these fields exist on
        // the YAML-deserializable structs any more, so a leftover YAML key for one
        // of them is already caught loudly by `deny_unknown_fields`; what's left
        // here is reading each var (falling back to its built-in default when
        // optional and unset) and recording where the value came from.

        let embedding_base_url = std::env::var("EMBEDDING_BASE_URL").ok();
        if embedding_base_url.is_some() {
            provenance.insert(
                "embedding.base_url",
                SettingSource::Env {
                    var: "EMBEDDING_BASE_URL".into(),
                },
            );
        }

        let embedding_model = std::env::var("EMBEDDING_MODEL").ok();
        if embedding_model.is_some() {
            provenance.insert(
                "embedding.model",
                SettingSource::Env {
                    var: "EMBEDDING_MODEL".into(),
                },
            );
        }

        let embedding_vector_size = match std::env::var("EMBEDDING_VECTOR_SIZE") {
            Ok(val) => {
                provenance.insert(
                    "embedding.vector_size",
                    SettingSource::Env {
                        var: "EMBEDDING_VECTOR_SIZE".into(),
                    },
                );
                val.parse()
                    .map_err(|_| anyhow::anyhow!("EMBEDDING_VECTOR_SIZE must be a valid integer"))?
            }
            Err(_) => {
                provenance.insert("embedding.vector_size", SettingSource::Default);
                default_vector_size()
            }
        };

        let embedding_api_key_env = self.embedding.api_key_env.clone();
        let embedding_api_key = crate::secrets::resolve_secret(&embedding_api_key_env)?;
        provenance.insert(
            "embedding.api_key",
            match &embedding_api_key {
                Some(_) => SettingSource::Env {
                    var: crate::secrets::source_var(&embedding_api_key_env),
                },
                None => SettingSource::Default,
            },
        );

        let qdrant_url = std::env::var("QDRANT_URL").ok();
        if qdrant_url.is_some() {
            provenance.insert(
                "qdrant.url",
                SettingSource::Env {
                    var: "QDRANT_URL".into(),
                },
            );
        }

        let qdrant_collection = match std::env::var("QDRANT_COLLECTION") {
            Ok(val) => {
                provenance.insert(
                    "qdrant.collection",
                    SettingSource::Env {
                        var: "QDRANT_COLLECTION".into(),
                    },
                );
                val
            }
            Err(_) => {
                provenance.insert("qdrant.collection", SettingSource::Default);
                default_collection()
            }
        };

        let reranking_base_url = std::env::var("RERANKING_BASE_URL").ok();
        if reranking_base_url.is_some() {
            provenance.insert(
                "reranking.base_url",
                SettingSource::Env {
                    var: "RERANKING_BASE_URL".into(),
                },
            );
        }

        let reranking_model = std::env::var("RERANKING_MODEL").ok();
        if reranking_model.is_some() {
            provenance.insert(
                "reranking.model",
                SettingSource::Env {
                    var: "RERANKING_MODEL".into(),
                },
            );
        }

        let reranking_api_key_env = self.reranking.api_key_env.clone();
        // Only read when reranking is on: a bad `<NAME>_FILE` for a feature that is off
        // must not refuse to load the config.
        let reranking_api_key = if self.reranking.enabled {
            crate::secrets::resolve_secret(&reranking_api_key_env)?
        } else {
            None
        };
        provenance.insert(
            "reranking.api_key",
            match &reranking_api_key {
                Some(_) => SettingSource::Env {
                    var: crate::secrets::source_var(&reranking_api_key_env),
                },
                None => SettingSource::Default,
            },
        );

        // The contradiction judge (#355): wired like reranking — endpoint and model
        // from the environment only, the key through a name indirection — and read
        // only while `contradictions.judge` is on, so a bad `<NAME>_FILE` for a feature
        // that is off cannot refuse to load the config. A blank value counts as unset.
        let judge_on = self.contradictions.judge;
        let judge_env = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let judge_base_url = if judge_on {
            judge_env("CONTRADICTIONS_JUDGE_BASE_URL")
        } else {
            None
        };
        let judge_model = if judge_on {
            judge_env("CONTRADICTIONS_JUDGE_MODEL")
        } else {
            None
        };
        for (key, var, value) in [
            (
                "contradictions.judge_base_url",
                "CONTRADICTIONS_JUDGE_BASE_URL",
                &judge_base_url,
            ),
            (
                "contradictions.judge_model",
                "CONTRADICTIONS_JUDGE_MODEL",
                &judge_model,
            ),
        ] {
            if value.is_some() {
                provenance.insert(key, SettingSource::Env { var: var.into() });
            }
        }
        let judge_api_key_env = self.contradictions.judge_api_key_env.clone();
        let judge_api_key = if judge_on {
            crate::secrets::resolve_nonempty_secret(&judge_api_key_env)?
        } else {
            None
        };
        provenance.insert(
            "contradictions.judge_api_key",
            match &judge_api_key {
                Some(_) => SettingSource::Env {
                    var: crate::secrets::source_var(&judge_api_key_env),
                },
                None => SettingSource::Default,
            },
        );

        // A blank GIT_URL reads as unset: the Compose files pass `GIT_URL=${GIT_URL:-}`
        // through, so a deployment that never set it hands the container an empty
        // string, and that must mean "no git integration", not a clone of "".
        let source_git_url = std::env::var("GIT_URL")
            .ok()
            .filter(|url| !url.trim().is_empty());
        provenance.insert(
            "source.git_url",
            match &source_git_url {
                Some(_) => SettingSource::Env {
                    var: "GIT_URL".into(),
                },
                None => SettingSource::Default,
            },
        );

        let source_branch = match std::env::var("GIT_BRANCH") {
            Ok(val) => {
                provenance.insert(
                    "source.branch",
                    SettingSource::Env {
                        var: "GIT_BRANCH".into(),
                    },
                );
                val
            }
            Err(_) => {
                provenance.insert("source.branch", SettingSource::Default);
                default_branch()
            }
        };

        let source_data_path = match std::env::var("DATA_PATH") {
            Ok(val) => {
                provenance.insert(
                    "source.data_path",
                    SettingSource::Env {
                        var: "DATA_PATH".into(),
                    },
                );
                Some(val)
            }
            Err(_) => {
                provenance.insert("source.data_path", SettingSource::Default);
                default_data_path()
            }
        };

        let mcp_port = match std::env::var("MCP_PORT") {
            Ok(val) => {
                provenance.insert(
                    "mcp.port",
                    SettingSource::Env {
                        var: "MCP_PORT".into(),
                    },
                );
                val.parse().map_err(|_| {
                    anyhow::anyhow!("MCP_PORT must be a valid port number (0-65535)")
                })?
            }
            Err(_) => {
                provenance.insert("mcp.port", SettingSource::Default);
                default_mcp_port()
            }
        };

        // ── YAML-only settings ──────────────────────────────────────────────────
        // See `YAML_ONLY_SETTINGS`'s doc comment for the section-granularity caveat.
        for (name, section) in YAML_ONLY_SETTINGS {
            let source = if present_sections.contains(section) {
                SettingSource::Yaml
            } else {
                SettingSource::Default
            };
            provenance.insert(*name, source);
        }

        // Validate chunk size config
        if let Some(target) = self.chunking.target_chunk_size
            && target > self.chunking.max_chunk_size
        {
            anyhow::bail!(
                "chunking.target_chunk_size ({}) must be <= chunking.max_chunk_size ({})",
                target,
                self.chunking.max_chunk_size
            );
        }

        // Validate lower bounds
        if embedding_vector_size == 0 {
            anyhow::bail!("embedding.vector_size must be >= 1");
        }
        if self.embedding.batch_size == 0 {
            anyhow::bail!("embedding.batch_size must be >= 1");
        }
        if self.embedding.request_timeout_secs == 0 {
            anyhow::bail!("embedding.request_timeout_secs must be >= 1");
        }
        if self.validation.lint_timeout_secs == 0 {
            anyhow::bail!("validation.lint_timeout_secs must be >= 1");
        }
        if self.embedding.batch_concurrency == 0 {
            anyhow::bail!("embedding.batch_concurrency must be >= 1");
        }
        if self.chunking.max_chunk_size == 0 {
            anyhow::bail!("chunking.max_chunk_size must be >= 1");
        }
        // A name is looked up exactly, as a top-level frontmatter key: one with
        // surrounding whitespace would match nothing while still re-embedding the corpus.
        if let Some(field) = &self.chunking.embedding_prefix_field
            && (field.trim().is_empty() || field.trim() != field)
        {
            anyhow::bail!(
                "chunking.embedding_prefix_field must name a frontmatter field, without \
                 surrounding whitespace (leave it unset for `description`)"
            );
        }
        if self.rate_limit.requests_per_second == 0 {
            anyhow::bail!("rate_limit.requests_per_second must be >= 1");
        }
        if self.rate_limit.burst_size == 0 {
            anyhow::bail!("rate_limit.burst_size must be >= 1");
        }
        if !(0.0..=1.0).contains(&self.write.dedup_threshold) {
            anyhow::bail!("write.dedup_threshold must be between 0.0 and 1.0");
        }
        if !(0.0..=1.0).contains(&self.write.related_min_score) {
            anyhow::bail!("write.related_min_score must be between 0.0 and 1.0");
        }
        if self.write.related_limit > crate::write::MAX_RELATED_LIMIT {
            anyhow::bail!(
                "write.related_limit must be at most {}",
                crate::write::MAX_RELATED_LIMIT
            );
        }
        if let Err(e) = normalize_archive_prefix(&self.write.archive_prefix) {
            anyhow::bail!("write.archive_prefix {e}");
        }
        if self.search.rrf_candidates == 0 {
            anyhow::bail!("search.rrf_candidates must be >= 1");
        }
        if self.search.max_limit == 0 {
            anyhow::bail!("search.max_limit must be >= 1");
        }
        if self.search.default_limit == 0 {
            anyhow::bail!("search.default_limit must be >= 1");
        }
        if self.search.section_max_bytes == 0 {
            anyhow::bail!("search.section_max_bytes must be >= 1");
        }
        if self.search.granularities.is_empty() {
            anyhow::bail!("search.granularities must not be empty");
        }
        {
            // Unknown values never get this far — `Granularity`'s serde
            // derive rejects them at parse time.
            let mut seen = std::collections::HashSet::new();
            for g in &self.search.granularities {
                if !seen.insert(*g) {
                    anyhow::bail!("search.granularities contains duplicate value '{}'", g);
                }
            }
        }
        {
            let effective = effective_granularities(&self.search, &self.chunking);
            if effective.is_empty() {
                anyhow::bail!(
                    "search.granularities leaves no granularity enabled: section requires \
                     chunking.heading_metadata, which is off — enable it, or add chunk or \
                     document to search.granularities"
                );
            }
            if let Some(msg) =
                section_gated_off_warning(&self.search, &self.chunking, granularities_explicit)
            {
                warn!("{msg}");
            }
            if !effective.iter().any(|g| g.supports_no_query()) {
                warn!(
                    "search.granularities enables no granularity that supports search without \
                     a query (only document does) — every search call must carry a query, and \
                     enumeration is unavailable"
                );
            }
        }
        // Caught here rather than silently clamped: a default above the ceiling
        // means every caller who omits `limit` gets the ceiling, so the default
        // they configured never applies and nothing says so.
        if self.search.default_limit > self.search.max_limit {
            anyhow::bail!(
                "search.default_limit ({}) must not exceed search.max_limit ({})",
                self.search.default_limit,
                self.search.max_limit
            );
        }
        if self.search.diversity_max_per_document == Some(0) {
            anyhow::bail!(
                "search.diversity_max_per_document must be >= 1, or null to disable diversity"
            );
        }
        if self.mcp.metadata_refresh_secs < 10 {
            anyhow::bail!("mcp.metadata_refresh_secs must be >= 10");
        }
        {
            // `enabled_tools` (an allowlist) and a non-empty `disabled_tools` (a
            // blocklist) are two ways of saying the same thing from opposite
            // directions — allowing both at once would leave it ambiguous which
            // one the resolved effective set should follow, so exactly one may be
            // set. `enabled_tools: Some([])` is deliberately not "no allowlist";
            // it is checked below.
            if self.mcp.enabled_tools.is_some() && !self.mcp.disabled_tools.is_empty() {
                anyhow::bail!("set one of mcp.enabled_tools / mcp.disabled_tools, not both");
            }
            validate_tool_name_list(&self.mcp.disabled_tools, "mcp.disabled_tools")?;
            // The memory tools count only when the group is on: with it off they are
            // never exposed, so disabling the core tools would leave nothing.
            let available: Vec<&str> =
                crate::descriptions::available_tool_names(self.memory.enabled).collect();
            if available
                .iter()
                .all(|t| self.mcp.disabled_tools.iter().any(|d| d == t))
            {
                anyhow::bail!(
                    "mcp.disabled_tools disables every tool ({}) — the server would have no \
                     usable MCP surface at all",
                    available.join(", ")
                );
            }
            if let Some(enabled) = &self.mcp.enabled_tools {
                validate_tool_name_list(enabled, "mcp.enabled_tools")?;
                if enabled.is_empty() {
                    anyhow::bail!(
                        "mcp.enabled_tools is empty — that would disable every tool ({}); name \
                         at least one, or omit mcp.enabled_tools entirely",
                        crate::descriptions::all_tool_names()
                            .collect::<Vec<_>>()
                            .join(", ")
                    );
                }
            }
        }
        if self.indexing.reconcile_interval_secs == 0 {
            anyhow::bail!("indexing.reconcile_interval_secs must be >= 1");
        }
        if self.lint.stale_after_days == 0 {
            anyhow::bail!("lint.stale_after_days must be >= 1");
        }
        if self.lint.draft_stale_after_days == 0 {
            anyhow::bail!("lint.draft_stale_after_days must be >= 1");
        }
        if self.lint.max_lines == 0 {
            anyhow::bail!("lint.max_lines must be >= 1");
        }
        if self.lint.max_bytes == Some(0) {
            anyhow::bail!(
                "lint.max_bytes must be >= 1 (leave it unset to use search.section_max_bytes)"
            );
        }
        if self.lint.stale_field.trim().is_empty() {
            anyhow::bail!("lint.stale_field must not be empty");
        }
        if self.lint.tags_field.trim().is_empty() {
            anyhow::bail!("lint.tags_field must not be empty");
        }
        crate::markdown_fmt::validate_config(&self.formatting.markdown)
            .map_err(|e| anyhow::anyhow!(e))?;
        self.validate_contradictions()?;
        self.validate_memory()?;
        if self.ui.semantic_edges.k == 0 {
            anyhow::bail!("ui.semantic_edges.k must be >= 1");
        }
        if !(0.0..=1.0).contains(&self.ui.semantic_edges.min_score) {
            anyhow::bail!("ui.semantic_edges.min_score must be between 0.0 and 1.0");
        }
        // OAuth is all-or-nothing: a half-filled block would either fail open (no
        // issuer to pin `iss` against) or fail every request at runtime with a
        // message far from the config that caused it. Every problem is named at
        // once, same reasoning as the missing-env-var block below.
        let oauth = resolve_mcp_oauth(self.mcp.oauth.clone())?;

        // Access policies (`mcp.policy`, `mcp.tokens`, `mcp.principals`). Compiled
        // here so a bad policy is a startup / reload refusal, never a request-time
        // surprise. A policy needs every request to carry an authenticated
        // principal: the unauthenticated pass-through has none, and the web routes
        // only get one through the auth layer (`ui.api_auth`), so either setting
        // alongside a policy would leave a route that enforces nothing.
        let access = crate::policy::AccessControl::compile(
            &self.mcp.policy,
            &self.mcp.tokens,
            &self.mcp.principals,
            &crate::descriptions::all_tool_names().collect::<Vec<_>>(),
            oauth.is_some(),
        )?;
        if access.enforcing() {
            if self.mcp.allow_unauthenticated {
                anyhow::bail!(
                    "mcp.policy is set but mcp.allow_unauthenticated is true: a policy needs an \
                     authenticated principal on every request"
                );
            }
            if !self.ui.api_auth {
                anyhow::bail!(
                    "mcp.policy is set but ui.api_auth is false: the web UI's /api/* routes would \
                     serve every document with no principal to check; set ui.api_auth: true"
                );
            }
        }

        // Validate required env vars — named all at once, not one at a time, so a
        // fresh deployment finds every missing var on the first failed start
        // instead of fixing them one restart at a time.
        let mut missing = Vec::new();
        if embedding_base_url.is_none() {
            missing.push("EMBEDDING_BASE_URL");
        }
        if embedding_model.is_none() {
            missing.push("EMBEDDING_MODEL");
        }
        if qdrant_url.is_none() {
            missing.push("QDRANT_URL");
        }
        let judge_api_key_missing = format!(
            "{judge_api_key_env} (or {judge_api_key_env}_FILE; the anthropic judge needs an API key)"
        );
        if judge_on {
            if judge_model.is_none() {
                missing.push("CONTRADICTIONS_JUDGE_MODEL");
            }
            if self.contradictions.judge_provider == crate::judge::Provider::OpenAi
                && judge_base_url.is_none()
            {
                missing.push("CONTRADICTIONS_JUDGE_BASE_URL");
            }
            if self.contradictions.judge_provider == crate::judge::Provider::Anthropic
                && judge_api_key.is_none()
            {
                missing.push(&judge_api_key_missing);
            }
        }
        if self.reranking.enabled {
            if reranking_base_url.is_none() {
                missing.push("RERANKING_BASE_URL");
            }
            if reranking_model.is_none() {
                missing.push("RERANKING_MODEL");
            }
        }
        // Only meaningful while reranking is on — `ResolvedRerankingConfig` (and
        // therefore this value) is only ever constructed inside the
        // `self.reranking.enabled` branch below, same guard as the env-var checks
        // above. Unlike `search.rrf_candidates`, this had no lower bound at all: a
        // `candidate_limit: 0` loaded successfully and only surfaced at query time
        // as `retrieval.rs`'s `rerank_candidate_limit` silently degrading every
        // reranked search to zero candidates instead of failing loudly at startup.
        if self.reranking.enabled && self.reranking.candidate_limit == 0 {
            anyhow::bail!("reranking.candidate_limit must be >= 1");
        }
        // Same reasoning as candidate_limit above: a 0 budget loaded successfully
        // and only surfaced at query time as `truncate_for_rerank` handing the
        // reranker an empty string for every candidate (#307).
        if self.reranking.enabled && self.reranking.max_document_bytes == 0 {
            anyhow::bail!("reranking.max_document_bytes must be >= 1");
        }
        if !missing.is_empty() {
            anyhow::bail!(
                "Missing required environment variable(s):\n  - {}",
                missing.join("\n  - ")
            );
        }

        // SAFETY: all fields referenced below were checked for None above; bail!
        // prevents reaching here with any of them absent. We use ok_or_else rather
        // than unwrap so the compiler enforces the invariant — if the check block
        // above is ever refactored, this produces a proper error instead of a panic.
        let embedding_base_url = embedding_base_url.ok_or_else(|| {
            anyhow::anyhow!(
                "EMBEDDING_BASE_URL must be set (internal error: missing after validation)"
            )
        })?;
        let embedding_model = embedding_model.ok_or_else(|| {
            anyhow::anyhow!(
                "EMBEDDING_MODEL must be set (internal error: missing after validation)"
            )
        })?;
        let qdrant_url = qdrant_url.ok_or_else(|| {
            anyhow::anyhow!("QDRANT_URL must be set (internal error: missing after validation)")
        })?;

        Ok(ResolvedConfig {
            source: ResolvedSourceConfig {
                git_url: source_git_url,
                branch: source_branch,
                data_path: source_data_path,
                git_token_env: self.source.git_token_env,
            },
            indexing: self.indexing,
            frontmatter: self.frontmatter,
            chunking: self.chunking,
            embedding: ResolvedEmbeddingConfig {
                base_url: embedding_base_url,
                model: embedding_model,
                api_key: embedding_api_key,
                vector_size: embedding_vector_size,
                batch_size: self.embedding.batch_size,
                request_timeout_secs: self.embedding.request_timeout_secs,
                batch_concurrency: self.embedding.batch_concurrency,
                query_prefix: self.embedding.query_prefix.clone(),
                document_prefix: self.embedding.document_prefix.clone(),
            },
            qdrant: ResolvedQdrantConfig {
                url: qdrant_url,
                collection: qdrant_collection,
            },
            validation: self.validation,
            webhook: self.webhook,
            mcp: {
                // `enabled_tools` (an allowlist) resolves to its complement against
                // `descriptions::TOOL_NAMES` — everything not named is what ends up
                // disabled. `Config::resolve_inner`'s validation above has already
                // rejected an unknown/duplicate/empty allowlist and the both-set
                // case, so this is a plain set difference. Absent, the configured
                // `disabled_tools` passes through unchanged — the pre-allowlist
                // behavior. Every downstream reader of `ResolvedMcpConfig::
                // disabled_tools` (`KbSearchServer::enabled_tool_router`,
                // `descriptions::tool_enabled`, `server::build_instructions`) reads
                // this one effective field and needs no knowledge of `enabled_tools`
                // at all.
                let effective_disabled_tools = match &self.mcp.enabled_tools {
                    Some(enabled) => {
                        let enabled_set: std::collections::HashSet<&str> =
                            enabled.iter().map(String::as_str).collect();
                        crate::descriptions::available_tool_names(self.memory.enabled)
                            .filter(|t| !enabled_set.contains(t))
                            .map(|t| t.to_string())
                            .collect()
                    }
                    None => self.mcp.disabled_tools,
                };
                ResolvedMcpConfig {
                    port: mcp_port,
                    bearer_token_env: self.mcp.bearer_token_env,
                    allow_unauthenticated: self.mcp.allow_unauthenticated,
                    instructions: self.mcp.instructions,
                    metadata_refresh_secs: self.mcp.metadata_refresh_secs,
                    allowed_hosts: self.mcp.allowed_hosts,
                    extensions_path: self.mcp.extensions_path,
                    oauth,
                    disabled_tools: effective_disabled_tools,
                    access,
                    policy: self.mcp.policy,
                    tokens: self.mcp.tokens,
                    principals: self.mcp.principals,
                }
            },
            rate_limit: self.rate_limit,
            write: self.write,
            search: self.search,
            reranking: if self.reranking.enabled {
                Some(ResolvedRerankingConfig {
                    base_url: reranking_base_url.unwrap(),
                    model: reranking_model.unwrap(),
                    api_key: reranking_api_key,
                    candidate_limit: self.reranking.candidate_limit,
                    max_document_bytes: self.reranking.max_document_bytes,
                })
            } else {
                None
            },
            ui: self.ui,
            lint: self.lint,
            formatting: self.formatting,
            contradictions_judge: if judge_on {
                Some(ResolvedJudgeConfig {
                    provider: self.contradictions.judge_provider,
                    base_url: judge_base_url
                        .unwrap_or_else(|| crate::judge::ANTHROPIC_DEFAULT_BASE_URL.to_string()),
                    model: judge_model.unwrap(),
                    api_key: judge_api_key,
                    request_timeout: Duration::from_secs(self.contradictions.judge_timeout_secs),
                    max_document_bytes: self.contradictions.judge_max_document_bytes,
                })
            } else {
                None
            },
            contradictions: self.contradictions,
            memory: self.memory,
            provenance: ConfigProvenance(
                provenance
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v))
                    .collect(),
            ),
        })
    }
}

impl ResolvedConfig {
    /// Resolve the data path (source.data_path, or /data as default)
    pub fn data_path(&self) -> &str {
        self.source.data_path.as_deref().unwrap_or("/data")
    }

    /// [`Self::data_path`], canonicalized — falling back to the configured path
    /// unresolved (with a warning) if canonicalization fails, e.g. a fresh clone
    /// whose directory does not exist yet.
    ///
    /// Every consumer of the schema tree (the shared `SchemaCache`, the write
    /// tools' `resolve_safe_write_path`, `ingest`'s own rel-key derivation) needs
    /// to agree on the SAME base path, or a relative path computed against one
    /// silently fails to match a lookup against the other.
    pub fn canonical_data_path(&self) -> std::path::PathBuf {
        let configured = std::path::PathBuf::from(self.data_path());
        configured.canonicalize().unwrap_or_else(|e| {
            warn!(
                "Could not canonicalize data_path '{}': {} — using configured path as-is",
                configured.display(),
                e
            );
            configured
        })
    }

    /// Derive the state DB path from data_path: `{data_path}/state.db`
    pub fn state_db_path(&self) -> String {
        format!("{}/state.db", self.data_path())
    }

    /// Returns the full set of fields to keyword-index in Qdrant.
    ///
    /// Always includes `"file_path"` (required for `delete_by_file` and
    /// filtered searches), in addition to any user-configured
    /// `frontmatter.indexed_fields`.
    pub fn effective_indexed_fields(&self) -> Vec<String> {
        let mut fields = self.frontmatter.indexed_fields.clone();
        if !fields.iter().any(|f| f == "file_path") {
            fields.push("file_path".to_string());
        }
        fields
    }

    /// The `search` granularities this deployment actually allows a caller
    /// to request right now (#286): `search.granularities` minus `section`
    /// whenever `chunking.heading_metadata` is off, in [`Granularity::ALL`]'s
    /// canonical order regardless of how the YAML listed them. This is the
    /// single definition of "effective" shared by call-time validation
    /// (`mcp::search`), the `search` tool's schema (`KbSearchServer::
    /// overlay_input_schema`), and the composed description
    /// (`descriptions::granularity_sentence`) — see
    /// `SearchConfig::granularities`'s doc comment for why those must never
    /// derive this subtraction independently.
    pub fn effective_granularities(&self) -> Vec<Granularity> {
        effective_granularities(&self.search, &self.chunking)
    }

    /// `section` is configured but gated off by `chunking.heading_metadata`
    /// — see the free function of the same name.
    pub fn section_gated_off(&self) -> bool {
        section_gated_off(&self.search, &self.chunking)
    }

    /// Log a startup-time note when git integration is off — see
    /// [`ResolvedSourceConfig::git_integration_disabled`] for why this is worth
    /// surfacing even though it is not an error: a deliberate bind-mount-only
    /// deployment and a migration that dropped `GIT_URL` by accident look
    /// IDENTICAL from the process's point of view (no error, no crash, just a
    /// server that quietly never fetches again), so this is the only place either
    /// case becomes visible. Deliberately worded as informational rather than
    /// alarming — a bind-mount deployment reading this at every startup should
    /// not read it as something broken.
    pub fn log_git_integration_status(&self) {
        if self.source.git_integration_disabled() {
            warn!(
                "Git integration is disabled (GIT_URL is not set): the server will only \
                 ever serve whatever is already present at '{}' — no clone-on-empty, no \
                 webhook-driven pulls. This is expected for a bind-mount-only deployment; \
                 if you meant to track a git remote, set GIT_URL.",
                self.data_path()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Live config handle — backs `POST /admin/reload` (src/reload.rs)
// ---------------------------------------------------------------------------

/// Live handle to the process's resolved configuration, following the same
/// `RwLock<Arc<_>>` idiom as `schema::SharedSchemaCache`: a reader takes the lock,
/// clones the `Arc`, and drops the guard immediately (see [`load_shared_config`]) —
/// a handful of atomic operations, cheap enough for a read-mostly value that a
/// lock-free-swap crate is not justified. `reload::reload_config` is the only
/// writer; every other holder just reads whatever snapshot is current.
///
/// Not every consumer of `ResolvedConfig` holds this type. Plenty of settings are
/// baked into a value or service built once at server startup — a `reqwest::Client`
/// timeout, a compiled `GlobSet`, a `GovernorLayer` — and stay that way for the rest
/// of the process's life by construction, restart or not. `SharedConfig` is only for
/// the subset of consumers that genuinely re-read the config on every use (an MCP
/// tool call, a webhook request, the reindex worker's next drain, a periodic
/// refresh's next tick); see `reload::diff`'s classification table for exactly which
/// setting falls into which category and the file:line evidence behind each one.
pub type SharedConfig = Arc<RwLock<Arc<ResolvedConfig>>>;

/// Wrap an already-resolved config as a fresh `SharedConfig` handle. Used by server
/// startup (building the live view from its initial `Config::load`) and by tests
/// (building one from a one-off `ResolvedConfig`) — anywhere a caller has an owned
/// snapshot and needs a handle other code can later swap.
pub fn shared_config(config: Arc<ResolvedConfig>) -> SharedConfig {
    Arc::new(RwLock::new(config))
}

/// Clone the current config out of `shared`. Cheap: a lock acquisition plus an `Arc`
/// clone, with the guard dropped before returning — never held across an `.await`.
/// Mirrors `schema::load_shared`.
///
/// A poisoned lock (a reader or writer panicked while holding it) is recovered
/// rather than propagated, the same policy already applied to the schema cache and
/// the MCP instructions lock: a panic in one caller must not brick every subsequent
/// config read for the rest of the process's life.
pub fn load_shared_config(shared: &SharedConfig) -> Arc<ResolvedConfig> {
    shared
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

/// Swap a freshly validated `ResolvedConfig` into `shared`, replacing whatever was
/// there. Mirrors `schema::store_shared`.
///
/// Callers of [`load_shared_config`] that are already mid-request hold their own
/// `Arc` clone and are unaffected by a swap landing underneath them — they simply
/// finish using the snapshot they already took, and the next `load_shared_config`
/// call sees the new one. This is what makes the swap atomic from every reader's
/// point of view: there is no instant at which a caller can observe a
/// partially-applied config.
pub fn store_shared_config(shared: &SharedConfig, new: ResolvedConfig) {
    let new = Arc::new(new);
    match shared.write() {
        Ok(mut guard) => *guard = new,
        Err(poisoned) => *poisoned.into_inner() = new,
    }
}

/// Test-only env var helpers shared across modules whose tests exercise
/// `Config::load`/`resolve` (this module and `reload.rs`). Deliberately `pub(crate)`
/// rather than private-to-`mod tests`: a SEPARATE, module-local `Mutex` per test file
/// would not actually serialize anything, since `cargo test` runs every test in this
/// crate in one multi-threaded binary — two different mutexes guarding the same
/// process-global env vars race exactly as if there were no lock at all. Every test
/// anywhere in the crate that sets `EMBEDDING_BASE_URL`/`EMBEDDING_MODEL`/
/// `QDRANT_URL` must go through this single `ENV_MUTEX`.
#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Mutex;

    /// Mutex to serialize tests that modify environment variables.
    pub(crate) static ENV_MUTEX: Mutex<()> = Mutex::new(());

    /// The three env vars every successful `resolve()` needs at minimum
    /// (reranking is disabled by default, so its vars are not required).
    pub(crate) fn set_required_env() {
        // SAFETY: caller holds ENV_MUTEX
        unsafe {
            std::env::set_var("EMBEDDING_BASE_URL", "http://test:8080/v1");
            std::env::set_var("EMBEDDING_MODEL", "test-model");
            std::env::set_var("QDRANT_URL", "http://test:6334");
        }
    }

    pub(crate) fn clear_required_env() {
        // SAFETY: caller holds ENV_MUTEX
        unsafe {
            std::env::remove_var("EMBEDDING_BASE_URL");
            std::env::remove_var("EMBEDDING_MODEL");
            std::env::remove_var("QDRANT_URL");
        }
    }

    /// Removes the named env vars, and the required ones, when dropped — so a failing
    /// assertion cannot leak them into later tests. Declare it right after taking
    /// `ENV_MUTEX`: locals drop in reverse order, so it runs while the lock is held.
    pub(crate) struct EnvCleanup(pub &'static [&'static str]);

    impl Drop for EnvCleanup {
        fn drop(&mut self) {
            // SAFETY: the test holds ENV_MUTEX (see above)
            unsafe {
                for var in self.0 {
                    std::env::remove_var(var);
                }
            }
            clear_required_env();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{ENV_MUTEX, EnvCleanup, clear_required_env, set_required_env};
    use super::*;

    impl Config {
        /// Deserialize + resolve (requires env vars for the required fields)
        fn from_str(yaml: &str) -> anyhow::Result<ResolvedConfig> {
            let config: Config = crate::yaml::from_str(yaml)?;
            config.resolve()
        }

        /// Deserialize only — no env var resolution or validation
        fn from_str_raw(yaml: &str) -> anyhow::Result<Self> {
            Ok(crate::yaml::from_str(yaml)?)
        }
    }

    /// A YAML doc using only settings that are still YAML-settable post-migration.
    const MINIMAL_CONFIG: &str = r#"
indexing:
  include: ["**/*.md"]
frontmatter:
  required: [title, description]
chunking:
  max_chunk_size: 1000
"#;

    #[test]
    fn parse_minimal_config() {
        let cfg = Config::from_str_raw(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.source.git_token_env, "GIT_PULL_TOKEN");
        assert_eq!(cfg.embedding.batch_size, 32);
        assert_eq!(cfg.chunking.max_chunk_size, 1000);
        assert!(cfg.validation.enabled);
        assert!(!cfg.validation.strict);
    }

    #[test]
    fn parse_full_config() {
        let yaml = r#"
source:
  git_token_env: "MY_GIT_TOKEN"
indexing:
  include: ["**/*.md"]
  exclude: [".git/**"]
  exclude_files: ["README.md"]
frontmatter:
  required: [title]
  indexed_fields: [type, domain]
  defaults:
    status: "draft"
chunking:
  max_chunk_size: 2000
  prepend_description: true
embedding:
  api_key_env: "MY_EMBEDDING_KEY"
  batch_size: 16
validation:
  enabled: false
  strict: true
webhook:
  secret_env: "MY_SECRET"
  provider: "github"
mcp:
  bearer_token_env: "MY_TOKEN"
"#;
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert_eq!(cfg.source.git_token_env, "MY_GIT_TOKEN");
        assert_eq!(cfg.embedding.api_key_env, "MY_EMBEDDING_KEY");
        assert_eq!(cfg.embedding.batch_size, 16);
        assert!(!cfg.validation.enabled);
        assert!(cfg.validation.strict);
        assert_eq!(cfg.webhook.provider, WebhookProvider::Github);
        assert_eq!(cfg.frontmatter.defaults.get("status").unwrap(), "draft");
    }

    #[test]
    fn default_data_path() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.data_path(), "/data");
        clear_required_env();
    }

    #[test]
    fn empty_yaml_deserializes_to_defaults() {
        let cfg = Config::from_str_raw("{}").unwrap();
        assert_eq!(cfg.source.git_token_env, "GIT_PULL_TOKEN");
        assert_eq!(cfg.indexing.include, vec!["**/*.md"]);
        assert_eq!(
            cfg.indexing.exclude,
            vec![".git/**", ".claude/**", ".tools/**", "node_modules/**"]
        );
        assert_eq!(cfg.indexing.exclude_files, vec!["CLAUDE.md", "README.md"]);
        assert_eq!(cfg.indexing.reconcile_interval_secs, 600);
        assert!(cfg.frontmatter.required.is_empty());
        assert_eq!(cfg.chunking.max_chunk_size, 1500);
        assert_eq!(cfg.chunking.target_chunk_size, Some(1000));
        assert!(cfg.chunking.prepend_description);
        assert_eq!(cfg.embedding.batch_size, 32);
        assert_eq!(cfg.embedding.api_key_env, "EMBEDDING_API_KEY");
        assert!(cfg.validation.enabled);
        assert_eq!(cfg.rate_limit.requests_per_second, 20);
        assert_eq!(cfg.rate_limit.burst_size, 50);
        assert_eq!(cfg.rate_limit.client_ip_source, ClientIpSource::Peer);
    }

    #[test]
    fn client_ip_source_parses_each_variant_and_rejects_unknown() {
        for (text, want) in [
            ("peer", ClientIpSource::Peer),
            ("cf_connecting_ip", ClientIpSource::CfConnectingIp),
            (
                "x_forwarded_for_rightmost",
                ClientIpSource::XForwardedForRightmost,
            ),
        ] {
            let cfg: RateLimitConfig =
                crate::yaml::from_str(&format!("client_ip_source: {text}")).unwrap();
            assert_eq!(cfg.client_ip_source, want, "{text}");
        }
        assert!(crate::yaml::from_str::<RateLimitConfig>("client_ip_source: smart").is_err());
    }

    #[test]
    fn env_only_settings_are_read_from_env() {
        let _lock = ENV_MUTEX.lock().unwrap();

        // SAFETY: serialized by ENV_MUTEX
        unsafe {
            std::env::set_var("EMBEDDING_BASE_URL", "http://env-embed:9090/v1");
            std::env::set_var("EMBEDDING_MODEL", "env-model");
            std::env::set_var("QDRANT_URL", "http://env-qdrant:6334");
        }

        let cfg = Config::from_str_raw(MINIMAL_CONFIG)
            .unwrap()
            .resolve()
            .unwrap();

        assert_eq!(cfg.embedding.base_url, "http://env-embed:9090/v1");
        assert_eq!(cfg.embedding.model, "env-model");
        assert_eq!(cfg.qdrant.url, "http://env-qdrant:6334");

        unsafe {
            std::env::remove_var("EMBEDDING_BASE_URL");
            std::env::remove_var("EMBEDDING_MODEL");
            std::env::remove_var("QDRANT_URL");
        }
    }

    #[test]
    fn missing_required_env_produces_clear_error_naming_all_of_them() {
        let _lock = ENV_MUTEX.lock().unwrap();
        clear_required_env();

        let result = Config::from_str_raw("{}").unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("EMBEDDING_BASE_URL"),
            "error should mention EMBEDDING_BASE_URL: {err}"
        );
        assert!(
            err.contains("EMBEDDING_MODEL"),
            "error should mention EMBEDDING_MODEL: {err}"
        );
        assert!(
            err.contains("QDRANT_URL"),
            "error should mention QDRANT_URL: {err}"
        );
    }

    #[test]
    fn missing_reranking_env_is_only_required_when_enabled() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::remove_var("RERANKING_BASE_URL");
            std::env::remove_var("RERANKING_MODEL");
        }

        // Disabled: resolves fine even with no reranking env vars set.
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert!(cfg.reranking.is_none());

        // Enabled: now both become required, and both missing ones are named.
        let yaml = format!("{MINIMAL_CONFIG}\nreranking:\n  enabled: true\n");
        let result = Config::from_str_raw(&yaml).unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("RERANKING_BASE_URL"), "{err}");
        assert!(err.contains("RERANKING_MODEL"), "{err}");

        clear_required_env();
    }

    #[test]
    fn write_related_keys_default_and_are_range_checked() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.write.related_limit, 5);
        assert_eq!(cfg.write.related_min_score, 0.5);

        for (line, msg) in [
            ("related_min_score: 1.5", "write.related_min_score"),
            ("related_limit: 21", "write.related_limit"),
        ] {
            let yaml = format!("{MINIMAL_CONFIG}\nwrite:\n  {line}\n");
            let err = Config::from_str(&yaml).unwrap_err();
            assert!(err.to_string().contains(msg), "got: {err}");
        }
        let yaml = format!("{MINIMAL_CONFIG}\nwrite:\n  related_limit: 0\n");
        Config::from_str(&yaml).expect("0 turns the listing off");
        clear_required_env();
    }

    #[test]
    fn reranking_zero_candidate_limit_is_rejected_when_enabled() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("RERANKING_BASE_URL", "http://reranker:8081/v1");
            std::env::set_var("RERANKING_MODEL", "reranker");
        }

        // Enabled with candidate_limit: 0 must fail loudly at load, the same way
        // its sibling search.rrf_candidates already does, rather than silently
        // asking the reranker to score zero candidates at query time (#149).
        let yaml = format!("{MINIMAL_CONFIG}\nreranking:\n  enabled: true\n  candidate_limit: 0\n");
        let err = Config::from_str(&yaml).unwrap_err();
        assert!(
            err.to_string()
                .contains("reranking.candidate_limit must be >= 1"),
            "expected the candidate_limit validation message, got: {err}"
        );

        // Disabled with the same zero value must NOT fail — the check only
        // applies while reranking is actually in use.
        let yaml =
            format!("{MINIMAL_CONFIG}\nreranking:\n  enabled: false\n  candidate_limit: 0\n");
        Config::from_str(&yaml).expect("disabled reranking must ignore candidate_limit");

        unsafe {
            std::env::remove_var("RERANKING_BASE_URL");
            std::env::remove_var("RERANKING_MODEL");
        }
        clear_required_env();
    }

    #[test]
    fn reranking_zero_max_document_bytes_is_rejected_when_enabled() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("RERANKING_BASE_URL", "http://reranker:8081/v1");
            std::env::set_var("RERANKING_MODEL", "reranker");
        }

        // Enabled with max_document_bytes: 0 must fail loudly at load, mirroring
        // reranking.candidate_limit's own zero check (#307).
        let yaml =
            format!("{MINIMAL_CONFIG}\nreranking:\n  enabled: true\n  max_document_bytes: 0\n");
        let err = Config::from_str(&yaml).unwrap_err();
        assert!(
            err.to_string()
                .contains("reranking.max_document_bytes must be >= 1"),
            "expected the max_document_bytes validation message, got: {err}"
        );

        // Disabled with the same zero value must NOT fail — the check only
        // applies while reranking is actually in use.
        let yaml =
            format!("{MINIMAL_CONFIG}\nreranking:\n  enabled: false\n  max_document_bytes: 0\n");
        Config::from_str(&yaml).expect("disabled reranking must ignore max_document_bytes");

        unsafe {
            std::env::remove_var("RERANKING_BASE_URL");
            std::env::remove_var("RERANKING_MODEL");
        }
        clear_required_env();
    }

    #[test]
    fn load_missing_file_returns_defaults() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let cfg = Config::load(Path::new("/nonexistent/config.yaml")).unwrap();
        assert_eq!(cfg.source.branch, "master");
        assert_eq!(cfg.chunking.max_chunk_size, 1500);
        assert_eq!(cfg.qdrant.collection, "knowledge-base");

        clear_required_env();
    }

    #[test]
    fn env_var_vector_size_override() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("EMBEDDING_VECTOR_SIZE", "1024");
        }

        let cfg = Config::from_str_raw("{}").unwrap().resolve().unwrap();
        assert_eq!(cfg.embedding.vector_size, 1024);

        unsafe {
            std::env::remove_var("EMBEDDING_VECTOR_SIZE");
        }
        clear_required_env();
    }

    #[test]
    fn vector_size_defaults_when_env_unset() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::remove_var("EMBEDDING_VECTOR_SIZE");
        }

        let cfg = Config::from_str_raw("{}").unwrap().resolve().unwrap();
        assert_eq!(cfg.embedding.vector_size, 768);

        clear_required_env();
    }

    #[test]
    fn env_var_vector_size_invalid() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("EMBEDDING_VECTOR_SIZE", "not-a-number");
        }

        let result = Config::from_str_raw("{}").unwrap().resolve();
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("EMBEDDING_VECTOR_SIZE"),
            "error should mention EMBEDDING_VECTOR_SIZE"
        );

        unsafe {
            std::env::remove_var("EMBEDDING_VECTOR_SIZE");
        }
        clear_required_env();
    }

    #[test]
    fn mcp_port_defaults_when_env_unset() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::remove_var("MCP_PORT");
        }
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.mcp.port, 8001);
        clear_required_env();
    }

    #[test]
    fn mcp_port_read_from_env() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("MCP_PORT", "9002");
        }
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.mcp.port, 9002);
        unsafe {
            std::env::remove_var("MCP_PORT");
        }
        clear_required_env();
    }

    #[test]
    fn mcp_port_invalid_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("MCP_PORT", "not-a-port");
        }
        let result = Config::from_str(MINIMAL_CONFIG);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("MCP_PORT"));
        unsafe {
            std::env::remove_var("MCP_PORT");
        }
        clear_required_env();
    }

    #[test]
    fn source_bootstrap_bindings_read_from_env() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("GIT_URL", "https://example.com/repo.git");
            std::env::set_var("GIT_BRANCH", "main");
            std::env::set_var("DATA_PATH", "/custom/path");
            std::env::set_var("QDRANT_COLLECTION", "my-kb");
        }

        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(
            cfg.source.git_url.as_deref(),
            Some("https://example.com/repo.git")
        );
        assert_eq!(cfg.source.branch, "main");
        assert_eq!(cfg.source.data_path.as_deref(), Some("/custom/path"));
        assert_eq!(cfg.qdrant.collection, "my-kb");
        assert_eq!(cfg.state_db_path(), "/custom/path/state.db");

        unsafe {
            std::env::remove_var("GIT_URL");
            std::env::remove_var("GIT_BRANCH");
            std::env::remove_var("DATA_PATH");
            std::env::remove_var("QDRANT_COLLECTION");
        }
        clear_required_env();
    }

    #[test]
    fn source_bootstrap_bindings_default_when_env_unset() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::remove_var("GIT_URL");
            std::env::remove_var("GIT_BRANCH");
            std::env::remove_var("DATA_PATH");
            std::env::remove_var("QDRANT_COLLECTION");
        }

        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.source.git_url, None);
        assert_eq!(cfg.source.branch, "master");
        assert_eq!(cfg.source.data_path.as_deref(), Some("/data"));
        assert_eq!(cfg.qdrant.collection, "knowledge-base");

        clear_required_env();
    }

    #[test]
    fn blank_git_url_env_is_treated_as_unset() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("GIT_URL", "  ");
        }

        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.source.git_url, None);
        assert!(cfg.source.git_integration_disabled());

        unsafe {
            std::env::remove_var("GIT_URL");
        }
        clear_required_env();
    }

    #[test]
    fn git_integration_disabled_when_git_url_absent() {
        let source = ResolvedSourceConfig {
            git_url: None,
            ..Default::default()
        };
        assert!(source.git_integration_disabled());
    }

    #[test]
    fn git_integration_not_disabled_when_git_url_present() {
        let source = ResolvedSourceConfig {
            git_url: Some("https://example.com/repo.git".into()),
            ..Default::default()
        };
        assert!(!source.git_integration_disabled());
    }

    #[test]
    fn git_integration_disabled_via_full_resolve_when_env_unset() {
        // End-to-end through Config::resolve, not just the predicate in isolation
        // — confirms GIT_URL unset really does propagate to the disabled state.
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::remove_var("GIT_URL");
        }

        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert!(cfg.source.git_integration_disabled());

        unsafe {
            std::env::set_var("GIT_URL", "https://example.com/repo.git");
        }
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert!(!cfg.source.git_integration_disabled());

        unsafe {
            std::env::remove_var("GIT_URL");
        }
        clear_required_env();
    }

    #[test]
    fn resolved_config_usable_without_raw_config() {
        // Construct ResolvedConfig directly — proves no Option unwrapping needed at use sites.
        let cfg = ResolvedConfig {
            source: ResolvedSourceConfig::default(),
            indexing: IndexingConfig::default(),
            frontmatter: FrontmatterConfig::default(),
            chunking: ChunkingConfig::default(),
            embedding: ResolvedEmbeddingConfig {
                base_url: "http://embed:8080/v1".into(),
                model: "test-model".into(),
                api_key: None,
                vector_size: 768,
                batch_size: 32,
                request_timeout_secs: 60,
                batch_concurrency: 4,
                query_prefix: String::new(),
                document_prefix: String::new(),
            },
            qdrant: ResolvedQdrantConfig {
                url: "http://qdrant:6334".into(),
                collection: "test-collection".into(),
            },
            validation: ValidationConfig::default(),
            webhook: WebhookConfig::default(),
            mcp: ResolvedMcpConfig::default(),
            rate_limit: RateLimitConfig::default(),
            write: WriteConfig::default(),
            search: SearchConfig::default(),
            reranking: None,
            ui: UiConfig::default(),
            lint: LintConfig::default(),
            formatting: FormattingConfig::default(),
            contradictions: ContradictionsConfig::default(),
            contradictions_judge: None,
            memory: MemoryConfig::default(),
            provenance: ConfigProvenance::default(),
        };

        // All fields are directly accessible — no unwrap, no panic path.
        assert_eq!(cfg.embedding.base_url, "http://embed:8080/v1");
        assert_eq!(cfg.embedding.model, "test-model");
        assert_eq!(cfg.qdrant.url, "http://qdrant:6334");
        assert_eq!(cfg.qdrant.collection, "test-collection");
        assert_eq!(cfg.data_path(), "/data");
        assert_eq!(cfg.state_db_path(), "/data/state.db");
    }

    #[test]
    fn load_returns_resolved_config() {
        let _lock = ENV_MUTEX.lock().unwrap();
        unsafe {
            std::env::set_var("EMBEDDING_BASE_URL", "http://load-test:8080/v1");
            std::env::set_var("EMBEDDING_MODEL", "load-model");
            std::env::set_var("QDRANT_URL", "http://load-qdrant:6334");
        }

        let cfg = Config::load(Path::new("/nonexistent/config.yaml")).unwrap();

        assert_eq!(cfg.embedding.base_url, "http://load-test:8080/v1");
        assert_eq!(cfg.embedding.model, "load-model");
        assert_eq!(cfg.qdrant.url, "http://load-qdrant:6334");

        unsafe {
            std::env::remove_var("EMBEDDING_BASE_URL");
            std::env::remove_var("EMBEDDING_MODEL");
            std::env::remove_var("QDRANT_URL");
        }
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let yaml = r#"
source:
  git_token_env: "X"
unknown_top_level: true
"#;
        let result: Result<Config, _> = crate::yaml::from_str(yaml);
        assert!(
            result.is_err(),
            "top-level unknown field should be rejected"
        );
    }

    #[test]
    fn unknown_fields_in_nested_struct_are_rejected() {
        let yaml = r#"
mcp:
  bearer_token_env: "X"
  unknown_nested: "oops"
"#;
        let result: Result<Config, _> = crate::yaml::from_str(yaml);
        assert!(result.is_err(), "nested unknown field should be rejected");
    }

    #[test]
    fn removed_bootstrap_fields_are_rejected_in_yaml() {
        // source.git_url / branch / data_path, embedding.base_url / model /
        // vector_size, and qdrant.url / collection all moved to ENV-only. A
        // deployed config.yaml that still sets any of them must fail loudly at
        // parse time rather than have the setting silently stop applying.
        for yaml in [
            "source:\n  git_url: \"https://example.com/repo.git\"\n",
            "source:\n  branch: \"main\"\n",
            "source:\n  data_path: \"/data\"\n",
            "embedding:\n  base_url: \"http://embed:8080/v1\"\n",
            "embedding:\n  model: \"nomic\"\n",
            "embedding:\n  vector_size: 768\n",
            "embedding:\n  api_key: \"sk-leaked\"\n",
            "reranking:\n  base_url: \"http://rerank:8081/v1\"\n",
            "reranking:\n  model: \"reranker\"\n",
            "reranking:\n  api_key: \"sk-leaked\"\n",
            "mcp:\n  port: 9002\n",
        ] {
            let result: Result<Config, _> = crate::yaml::from_str(yaml);
            assert!(
                result.is_err(),
                "expected '{yaml}' to be rejected as an unknown field"
            );
        }
    }

    #[test]
    fn state_db_path_derived_from_data_path() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("DATA_PATH", "/custom/path");
        }

        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.state_db_path(), "/custom/path/state.db");

        unsafe {
            std::env::remove_var("DATA_PATH");
        }
        clear_required_env();
    }

    #[test]
    fn state_db_path_uses_default_data_path() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.state_db_path(), "/data/state.db");
        clear_required_env();
    }

    #[test]
    fn mcp_config_defaults_for_new_fields() {
        let cfg = Config::from_str_raw("{}").unwrap();
        assert!(cfg.mcp.instructions.is_none());
        assert_eq!(cfg.mcp.metadata_refresh_secs, 300);
        assert_eq!(cfg.mcp.extensions_path, "meta/mcp");
    }

    #[test]
    fn mcp_config_custom_instructions() {
        let yaml = r#"
mcp:
  instructions: "My custom KB description."
  metadata_refresh_secs: 60
  extensions_path: "meta/mcp-ext"
"#;
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert_eq!(
            cfg.mcp.instructions.as_deref(),
            Some("My custom KB description.")
        );
        assert_eq!(cfg.mcp.metadata_refresh_secs, 60);
        assert_eq!(cfg.mcp.extensions_path, "meta/mcp-ext");
    }

    #[test]
    fn mcp_extensions_path_empty_string_parses_fine() {
        // Empty disables extension loading entirely (descriptions::resolve_extensions_dir);
        // this only checks that config parsing itself accepts it.
        let yaml = "mcp:\n  extensions_path: \"\"\n";
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert_eq!(cfg.mcp.extensions_path, "");
    }

    #[test]
    fn mcp_extensions_path_passes_through_to_resolved_config() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let yaml = "mcp:\n  extensions_path: \"custom/ext\"\n";
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("config.yaml");
        std::fs::write(&path, yaml).unwrap();
        let resolved = Config::load(&path).unwrap();
        assert_eq!(resolved.mcp.extensions_path, "custom/ext");
        clear_required_env();
    }

    #[test]
    fn example_config_deserializes() {
        let yaml = include_str!("../deploy/config.example.yaml");
        let cfg: Config = crate::yaml::from_str(yaml).expect("config.example.yaml should parse");
        // Spot-check a few values to catch drift between example and struct
        assert_eq!(cfg.chunking.max_chunk_size, 1500);
        assert_eq!(cfg.chunking.target_chunk_size, Some(1000));
        assert!(cfg.chunking.prepend_description);
        assert_eq!(cfg.embedding.batch_size, 32);
        assert!(cfg.validation.enabled);
        assert!(!cfg.validation.strict);
        assert_eq!(cfg.webhook.provider, WebhookProvider::Gitea);
        // Verify new write identity fields round-trip from the example config
        assert_eq!(cfg.write.commit_author_name, "mcp-md-wiki");
        assert_eq!(cfg.write.commit_author_email, "mcp-md-wiki@localhost");
        // Verify search section round-trips from the example config
        assert!(cfg.search.hybrid);
        assert_eq!(cfg.search.rrf_candidates, 50);
        assert!(cfg.search.phrase);
        assert_eq!(cfg.search.diversity_max_per_document, Some(3));
        // The example's reranking.max_document_bytes must stay in sync with the
        // compiled default (#307).
        assert_eq!(cfg.reranking.max_document_bytes, 6144);
        // The example's lint section must stay in sync with the compiled defaults
        // (#354); `max_bytes` is left unset there.
        assert!(cfg.lint.dead_links && cfg.lint.orphans && cfg.lint.stale);
        assert!(cfg.lint.oversize && cfg.lint.tags);
        assert!(cfg.lint.orphan_entry_points.is_empty());
        assert_eq!(cfg.lint.stale_after_days, 365);
        assert_eq!(cfg.lint.draft_stale_after_days, 90);
        assert_eq!(cfg.lint.stale_field, "updated");
        assert_eq!(cfg.lint.max_lines, 2000);
        assert_eq!(cfg.lint.max_bytes, None);
        assert_eq!(cfg.lint.tags_field, "tags");
        // The example's contradictions section must match the compiled defaults (#355).
        let defaults = ContradictionsConfig::default();
        let c = &cfg.contradictions;
        assert!(!c.enabled && !c.judge);
        assert_eq!(c.interval_secs, defaults.interval_secs);
        assert_eq!(c.top_k, defaults.top_k);
        assert_eq!(c.min_similarity, defaults.min_similarity);
        assert_eq!(c.max_pairs_per_run, defaults.max_pairs_per_run);
        assert_eq!(c.judge_provider, defaults.judge_provider);
        assert_eq!(c.judge_api_key_env, defaults.judge_api_key_env);
        assert_eq!(c.judge_timeout_secs, defaults.judge_timeout_secs);
        assert_eq!(
            c.judge_max_document_bytes,
            defaults.judge_max_document_bytes
        );
    }

    #[test]
    fn lint_config_defaults_and_validation() {
        let cfg = Config::from_str_raw("{}").unwrap();
        assert!(cfg.lint.dead_links && cfg.lint.orphans && cfg.lint.stale);
        assert_eq!(cfg.lint.stale_after_days, 365);
        assert_eq!(cfg.lint.max_bytes, None);
        // An unknown key is a schema error like every other section.
        assert!(Config::from_str_raw("lint:\n  nope: 1\n").is_err());

        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        for (yaml, needle) in [
            ("lint:\n  stale_after_days: 0\n", "lint.stale_after_days"),
            (
                "lint:\n  draft_stale_after_days: 0\n",
                "lint.draft_stale_after_days",
            ),
            ("lint:\n  max_lines: 0\n", "lint.max_lines"),
            ("lint:\n  max_bytes: 0\n", "lint.max_bytes"),
            ("lint:\n  stale_field: ''\n", "lint.stale_field"),
            ("lint:\n  tags_field: ''\n", "lint.tags_field"),
        ] {
            let err = Config::from_str(&format!("{MINIMAL_CONFIG}\n{yaml}"))
                .unwrap_err()
                .to_string();
            assert!(err.contains(needle), "{yaml}: {err}");
        }
        let ok = format!("{MINIMAL_CONFIG}\nlint:\n  max_bytes: 5000\n  orphans: false\n");
        let cfg = Config::from_str(&ok).unwrap();
        assert_eq!(cfg.lint.max_bytes, Some(5000));
        assert!(!cfg.lint.orphans);
        clear_required_env();
    }

    #[test]
    fn contradictions_config_defaults_and_validation() {
        let cfg = Config::from_str_raw("{}").unwrap();
        let c = &cfg.contradictions;
        assert!(!c.enabled && !c.judge);
        assert_eq!(c.interval_secs, 86_400);
        assert_eq!(c.top_k, 5);
        assert_eq!(c.min_similarity, 0.80);
        assert_eq!(c.max_pairs_per_run, 200);
        assert_eq!(c.judge_provider, crate::judge::Provider::OpenAi);
        assert_eq!(c.judge_api_key_env, "CONTRADICTIONS_JUDGE_API_KEY");
        assert_eq!(c.judge_timeout_secs, 120);
        assert_eq!(
            c.judge_max_document_bytes,
            crate::judge::DEFAULT_JUDGE_DOC_BYTES
        );
        // An unknown key and an unknown provider are schema errors.
        assert!(Config::from_str_raw("contradictions:\n  nope: 1\n").is_err());
        assert!(Config::from_str_raw("contradictions:\n  judge_provider: gemini\n").is_err());
        // The judge's endpoint and model are env-only.
        for key in ["judge_model", "judge_base_url", "judge_api_key"] {
            let yaml = format!("contradictions:\n  {key}: x\n");
            assert!(Config::from_str_raw(&yaml).is_err(), "{key}");
        }

        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        for (yaml, needle) in [
            ("interval_secs: 59", "contradictions.interval_secs"),
            ("top_k: 0", "contradictions.top_k"),
            ("top_k: 21", "contradictions.top_k"),
            ("min_similarity: 1.5", "contradictions.min_similarity"),
            ("min_similarity: -0.1", "contradictions.min_similarity"),
            ("max_pairs_per_run: 0", "contradictions.max_pairs_per_run"),
            ("judge_api_key_env: ''", "contradictions.judge_api_key_env"),
            ("judge_timeout_secs: 0", "contradictions.judge_timeout_secs"),
            (
                "judge_max_document_bytes: 0",
                "contradictions.judge_max_document_bytes",
            ),
        ] {
            let err = Config::from_str(&format!("{MINIMAL_CONFIG}\ncontradictions:\n  {yaml}\n"))
                .unwrap_err()
                .to_string();
            assert!(err.contains(needle), "{yaml}: {err}");
        }
        let ok = format!(
            "{MINIMAL_CONFIG}\ncontradictions:\n  enabled: true\n  interval_secs: 60\n  top_k: 20\n  \
             min_similarity: 0.0\n  max_pairs_per_run: 1\n"
        );
        let cfg = Config::from_str(&ok).unwrap();
        assert!(cfg.contradictions.enabled);
        // Judge off: no wiring is resolved and no env var is required.
        assert!(cfg.contradictions_judge.is_none());
        clear_required_env();
    }

    fn clear_judge_env() {
        // SAFETY: callers hold ENV_MUTEX
        unsafe {
            for var in [
                "CONTRADICTIONS_JUDGE_MODEL",
                "CONTRADICTIONS_JUDGE_BASE_URL",
                "CONTRADICTIONS_JUDGE_API_KEY",
                "CONTRADICTIONS_JUDGE_API_KEY_FILE",
            ] {
                std::env::remove_var(var);
            }
        }
    }

    #[test]
    fn contradictions_judge_env_is_only_required_when_the_judge_is_on() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        clear_judge_env();

        // Off: a broken key file for the feature must not refuse to load the config.
        unsafe {
            std::env::set_var("CONTRADICTIONS_JUDGE_API_KEY_FILE", "/nonexistent/key");
        }
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert!(cfg.contradictions_judge.is_none());
        clear_judge_env();

        // openai: model and base URL are both named at once; the key is optional.
        let yaml = format!("{MINIMAL_CONFIG}\ncontradictions:\n  judge: true\n");
        let err = Config::from_str_raw(&yaml)
            .unwrap()
            .resolve()
            .unwrap_err()
            .to_string();
        assert!(err.contains("CONTRADICTIONS_JUDGE_MODEL"), "{err}");
        assert!(err.contains("CONTRADICTIONS_JUDGE_BASE_URL"), "{err}");
        assert!(!err.contains("CONTRADICTIONS_JUDGE_API_KEY"), "{err}");

        // anthropic: model and key are required, the base URL is not.
        let yaml = format!(
            "{MINIMAL_CONFIG}\ncontradictions:\n  judge: true\n  judge_provider: anthropic\n"
        );
        let err = Config::from_str_raw(&yaml)
            .unwrap()
            .resolve()
            .unwrap_err()
            .to_string();
        assert!(err.contains("CONTRADICTIONS_JUDGE_MODEL"), "{err}");
        assert!(err.contains("CONTRADICTIONS_JUDGE_API_KEY"), "{err}");
        assert!(!err.contains("CONTRADICTIONS_JUDGE_BASE_URL"), "{err}");

        // Everything set: wiring resolves, the anthropic base URL defaulting.
        unsafe {
            std::env::set_var("CONTRADICTIONS_JUDGE_MODEL", "some-model");
            std::env::set_var("CONTRADICTIONS_JUDGE_API_KEY", "k");
        }
        let cfg = Config::from_str_raw(&yaml).unwrap().resolve().unwrap();
        let judge = cfg.contradictions_judge.expect("judge resolved");
        assert_eq!(judge.provider, crate::judge::Provider::Anthropic);
        assert_eq!(judge.model, "some-model");
        assert_eq!(judge.base_url, crate::judge::ANTHROPIC_DEFAULT_BASE_URL);
        assert_eq!(judge.api_key.as_deref(), Some("k"));
        assert_eq!(judge.request_timeout, Duration::from_secs(120));
        assert_eq!(
            judge.max_document_bytes,
            crate::judge::DEFAULT_JUDGE_DOC_BYTES
        );
        // The key's value never reaches provenance, only where it came from.
        assert_eq!(
            cfg.provenance.0["contradictions.judge_api_key"],
            SettingSource::Env {
                var: "CONTRADICTIONS_JUDGE_API_KEY".into()
            }
        );

        // openai with a base URL and no key: key stays None.
        unsafe {
            std::env::remove_var("CONTRADICTIONS_JUDGE_API_KEY");
            std::env::set_var("CONTRADICTIONS_JUDGE_BASE_URL", "http://llm:8080/v1");
        }
        let yaml = format!("{MINIMAL_CONFIG}\ncontradictions:\n  judge: true\n");
        let cfg = Config::from_str_raw(&yaml).unwrap().resolve().unwrap();
        let judge = cfg.contradictions_judge.expect("judge resolved");
        assert_eq!(judge.provider, crate::judge::Provider::OpenAi);
        assert_eq!(judge.base_url, "http://llm:8080/v1");
        assert!(judge.api_key.is_none());

        clear_judge_env();
        clear_required_env();
    }

    #[test]
    fn search_config_defaults() {
        // A config with no `search` section gets hybrid=true, rrf_candidates=50,
        // phrase=true, diversity_max_per_document=Some(3) — issue #86's
        // default-on diversity cap.
        let cfg = Config::from_str_raw("{}").unwrap();
        assert!(cfg.search.hybrid);
        assert_eq!(cfg.search.rrf_candidates, 50);
        assert!(cfg.search.phrase);
        assert_eq!(cfg.search.diversity_max_per_document, Some(3));
    }

    #[test]
    fn search_config_phrase_explicit_false() {
        let yaml = "search:\n  phrase: false\n";
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert!(!cfg.search.phrase);
        // Untouched siblings keep their own defaults.
        assert!(cfg.search.hybrid);
    }

    #[test]
    fn search_config_diversity_explicit_null_disables() {
        // The same Option convention as search.min_score: an explicit `null`
        // overrides the non-None default and disables the feature.
        let yaml = "search:\n  diversity_max_per_document: null\n";
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert_eq!(cfg.search.diversity_max_per_document, None);
    }

    #[test]
    fn search_config_diversity_custom_value() {
        let yaml = "search:\n  diversity_max_per_document: 7\n";
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert_eq!(cfg.search.diversity_max_per_document, Some(7));
    }

    #[test]
    fn search_config_diversity_zero_rejected_at_resolve() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let yaml = "search:\n  diversity_max_per_document: 0\n";
        let err = Config::from_str(yaml).unwrap_err();
        assert!(
            err.to_string()
                .contains("search.diversity_max_per_document must be >= 1"),
            "expected the diversity validation message, got: {err}"
        );
        clear_required_env();
    }

    #[test]
    fn search_limits_default_to_the_historical_hardcoded_values() {
        let cfg = Config::from_str_raw("").unwrap();
        assert_eq!(cfg.search.default_limit, 10);
        assert_eq!(cfg.search.max_limit, 50);
    }

    #[test]
    fn search_limits_round_trip_from_yaml() {
        let yaml = "search:\n  default_limit: 25\n  max_limit: 200\n";
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert_eq!(cfg.search.default_limit, 25);
        assert_eq!(cfg.search.max_limit, 200);
    }

    #[test]
    fn search_default_limit_above_max_limit_is_rejected_at_resolve() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        // Rejected rather than silently clamped: a default above the ceiling means
        // every caller omitting `limit` gets the ceiling, so the configured default
        // never applies and nothing would say so.
        let yaml = "search:\n  default_limit: 100\n  max_limit: 50\n";
        let err = Config::from_str(yaml).unwrap_err();
        assert!(
            err.to_string()
                .contains("search.default_limit (100) must not exceed search.max_limit (50)"),
            "expected the default-exceeds-max message, got: {err}"
        );
        clear_required_env();
    }

    #[test]
    fn search_zero_limits_are_rejected_at_resolve() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("search:\n  max_limit: 0\n").unwrap_err();
        assert!(
            err.to_string().contains("search.max_limit must be >= 1"),
            "expected the max_limit validation message, got: {err}"
        );
        let err = Config::from_str("search:\n  default_limit: 0\n").unwrap_err();
        assert!(
            err.to_string()
                .contains("search.default_limit must be >= 1"),
            "expected the default_limit validation message, got: {err}"
        );
        clear_required_env();
    }

    // --- search.granularities (#286) ---------------------------------------

    #[test]
    fn search_granularities_default_is_all_three_in_canonical_order() {
        let cfg = Config::from_str_raw("{}").unwrap();
        assert_eq!(cfg.search.granularities, Granularity::ALL.to_vec());
    }

    #[test]
    fn search_granularities_empty_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("search:\n  granularities: []\n").unwrap_err();
        assert!(
            err.to_string()
                .contains("search.granularities must not be empty"),
            "expected the empty-granularities validation message, got: {err}"
        );
        clear_required_env();
    }

    #[test]
    fn search_granularities_unknown_value_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("search:\n  granularities: [chunk, paragraph]\n").unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("unknown variant `paragraph`") && msg.contains("chunk, document, section"),
            "expected serde's unknown-variant message naming the accepted values, got: {msg}"
        );
        clear_required_env();
    }

    #[test]
    fn search_granularities_unknown_value_is_rejected_by_config_load_with_its_location() {
        // The production path (`Config::load`) — the message must say WHERE the bad value
        // is (line and column; the YAML library reports no key path), not just that some
        // enum somewhere failed to parse.
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("config.yaml");
        std::fs::write(&path, "search:\n  granularities: [chunk, paragraph]\n").unwrap();
        let err = Config::load(&path).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("line 2") && msg.contains("unknown variant `paragraph`"),
            "got: {msg}"
        );
    }

    #[test]
    fn search_granularities_with_an_empty_effective_set_is_rejected() {
        // `[section]` alone with heading_metadata off parses, but leaves nothing
        // a caller could ever request — a deploy-time error, not a call-time one.
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("search:\n  granularities: [section]\n").unwrap_err();
        assert!(
            err.to_string()
                .contains("search.granularities leaves no granularity enabled"),
            "got: {err}"
        );
        // The same set with heading_metadata on is fine.
        Config::from_str(
            "chunking:\n  heading_metadata: true\nsearch:\n  granularities: [section]\n",
        )
        .expect("section with heading_metadata on is a valid (query-only) set");
        clear_required_env();
    }

    #[test]
    fn embedding_prefix_field_is_unset_by_default_and_must_name_a_field() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::from_str("{}").unwrap();
        assert_eq!(cfg.chunking.embedding_prefix_field, None);
        let cfg = Config::from_str("chunking:\n  embedding_prefix_field: summary\n").unwrap();
        assert_eq!(
            cfg.chunking.embedding_prefix_field.as_deref(),
            Some("summary")
        );
        for blank in ["\"\"", "\"  \"", "\" summary\"", "\"summary \""] {
            let err = Config::from_str(&format!("chunking:\n  embedding_prefix_field: {blank}\n"))
                .unwrap_err();
            assert!(
                err.to_string()
                    .contains("chunking.embedding_prefix_field must name a frontmatter field"),
                "got: {err}"
            );
        }
        clear_required_env();
    }

    #[test]
    fn section_gated_off_warning_is_silent_for_the_default_granularities() {
        for yaml in [
            "",
            "search:\n  hybrid: true\n",
            "chunking:\n  max_chunk_size: 1000\n",
        ] {
            let cfg = Config::from_str_raw(yaml).unwrap();
            let explicit = yaml_sets_search_granularities(yaml);
            assert!(!explicit, "{yaml:?} does not set search.granularities");
            assert!(section_gated_off(&cfg.search, &cfg.chunking));
            assert_eq!(
                section_gated_off_warning(&cfg.search, &cfg.chunking, explicit),
                None,
                "default granularities must not warn for {yaml:?}"
            );
        }
    }

    #[test]
    fn section_gated_off_warning_fires_when_section_is_listed_explicitly() {
        let yaml = "search:\n  granularities: [chunk, section]\n";
        let cfg = Config::from_str_raw(yaml).unwrap();
        let explicit = yaml_sets_search_granularities(yaml);
        assert!(explicit);
        let msg = section_gated_off_warning(&cfg.search, &cfg.chunking, explicit)
            .expect("an explicit section with heading_metadata off warns");
        assert!(msg.contains("enabled: chunk"), "{msg}");

        let on =
            "chunking:\n  heading_metadata: true\nsearch:\n  granularities: [chunk, section]\n";
        let cfg = Config::from_str_raw(on).unwrap();
        assert_eq!(
            section_gated_off_warning(
                &cfg.search,
                &cfg.chunking,
                yaml_sets_search_granularities(on)
            ),
            None,
            "section is not gated off when heading_metadata is on"
        );
    }

    #[test]
    fn search_granularities_duplicate_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("search:\n  granularities: [chunk, chunk]\n").unwrap_err();
        assert!(
            err.to_string()
                .contains("search.granularities contains duplicate value 'chunk'"),
            "expected the duplicate-value validation message, got: {err}"
        );
        clear_required_env();
    }

    #[test]
    fn search_granularities_custom_subset_round_trips() {
        let cfg = Config::from_str_raw("search:\n  granularities: [document]\n").unwrap();
        assert_eq!(cfg.search.granularities, vec![Granularity::Document]);
    }

    const POLICY_YAML: &str =
        "mcp:\n  policy:\n    agent:\n      tools: [search]\n      read: [memory]\n";

    #[test]
    fn memory_is_off_unless_the_section_turns_it_on() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let off = Config::from_str("").unwrap();
        assert!(!off.memory.enabled);
        // A section that only sets values does not enable it either.
        let still_off = Config::from_str("memory:\n  root: notes-memory\n").unwrap();
        assert!(!still_off.memory.enabled);

        let on = Config::from_str("memory:\n  enabled: true\n").unwrap();
        assert!(on.memory.enabled);
        assert_eq!(on.memory.root, "memory");
        assert_eq!(on.memory.default_area, "general");
        assert_eq!(on.memory.default_status, MemoryDefaultStatus::Proposed);
        assert_eq!(on.memory.duplicate_threshold, 0.85);
        clear_required_env();
    }

    #[test]
    fn disabling_every_tool_that_exists_is_refused_with_memory_on_too() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let all = crate::descriptions::all_tool_names()
            .collect::<Vec<_>>()
            .join(", ");
        let e = Config::from_str(&format!(
            "memory:\n  enabled: true\nmcp:\n  disabled_tools: [{all}]\n"
        ))
        .unwrap_err()
        .to_string();
        assert!(e.contains("disables every tool"), "{e}");
        clear_required_env();
    }

    #[test]
    fn memory_mistakes_name_the_setting() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        for (yaml, needle) in [
            (
                "memory:\n  duplicate_threshold: 1.5\n",
                "memory.duplicate_threshold",
            ),
            ("memory:\n  default_area: \"../x\"\n", "memory.default_area"),
            ("memory:\n  default_area: _hidden\n", "memory.default_area"),
            ("memory:\n  default_area: \"\"\n", "memory.default_area"),
            ("memory:\n  root: \"/\"\n", "memory.root"),
            ("memory:\n  root: \"a/../b\"\n", "memory.root"),
            (
                "memory:\n  enabled: true\n  root: _archive/m\n",
                "write.archive_prefix",
            ),
            ("memory:\n  default_status: maybe\n", "unknown variant"),
            (
                "memory:\n  enabled: true\nsearch:\n  granularities: [chunk]\n",
                "search.granularities",
            ),
            ("memory:\n  surprise: 1\n", "unknown field"),
        ] {
            let e = Config::from_str(yaml).unwrap_err().to_string();
            assert!(e.contains(needle), "{yaml:?}: {e}");
        }
        clear_required_env();
    }

    #[test]
    fn the_memory_tool_names_are_valid_in_every_tool_list_but_only_exist_while_enabled() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        // Valid names even with the group off: a policy may be written ahead of it.
        Config::from_str("mcp:\n  disabled_tools: [memory_forget]\n").unwrap();
        // An allowlist's complement is taken over the tools that exist.
        let off = Config::from_str("mcp:\n  enabled_tools: [search]\n").unwrap();
        assert!(
            off.mcp
                .disabled_tools
                .iter()
                .all(|t| !t.starts_with("memory_")),
            "{:?}",
            off.mcp.disabled_tools
        );
        let on = Config::from_str("memory:\n  enabled: true\nmcp:\n  enabled_tools: [search]\n")
            .unwrap();
        for tool in crate::descriptions::MEMORY_TOOL_NAMES {
            assert!(on.mcp.disabled_tools.iter().any(|t| t == tool), "{tool}");
        }
        // Disabling every core tool leaves the memory tools as the surface.
        let all_core = crate::descriptions::TOOL_NAMES.join(", ");
        assert!(Config::from_str(&format!("mcp:\n  disabled_tools: [{all_core}]\n")).is_err());
        Config::from_str(&format!(
            "memory:\n  enabled: true\nmcp:\n  disabled_tools: [{all_core}]\n"
        ))
        .unwrap();
        clear_required_env();
    }
    #[test]
    fn mcp_policy_absent_means_nothing_is_enforced() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::from_str("").unwrap();
        assert!(!cfg.mcp.access.enforcing());
        assert!(cfg.mcp.policy.is_empty() && cfg.mcp.tokens.is_empty());
        clear_required_env();
    }

    #[test]
    fn mcp_policy_needs_api_auth_and_an_authenticated_caller() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        // The web routes only get a principal through the auth layer.
        let err = Config::from_str(POLICY_YAML).unwrap_err().to_string();
        assert!(err.contains("ui.api_auth"), "{err}");
        let ok = format!("{POLICY_YAML}ui:\n  api_auth: true\n");
        assert!(Config::from_str(&ok).unwrap().mcp.access.enforcing());
        // No principal exists on the unauthenticated pass-through.
        let open = format!("{POLICY_YAML}  allow_unauthenticated: true\nui:\n  api_auth: true\n");
        let err = Config::from_str(&open).unwrap_err().to_string();
        assert!(err.contains("allow_unauthenticated"), "{err}");
        clear_required_env();
    }

    #[test]
    fn mcp_policy_mistakes_name_the_setting() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let ui = "ui:\n  api_auth: true\n";
        for (yaml, needle) in [
            (
                format!("mcp:\n  policy:\n    a:\n      tools: [nope]\n{ui}"),
                "mcp.policy.a.tools",
            ),
            (
                format!("mcp:\n  policy:\n    a:\n      read: [\"../x\"]\n{ui}"),
                "mcp.policy.a.read",
            ),
            (
                format!(
                    "mcp:\n  policy:\n    a: {{}}\n  tokens:\n    - name: t\n      secret_env: S\n      policy: b\n{ui}"
                ),
                "not defined under mcp.policy",
            ),
            (
                format!("mcp:\n  policy:\n    a: {{}}\n  unknown_key: 1\n{ui}"),
                "unknown_key",
            ),
        ] {
            let err = Config::from_str(&yaml).unwrap_err().to_string();
            assert!(err.contains(needle), "{needle}: {err}");
        }
        clear_required_env();
    }

    #[test]
    fn mcp_disabled_tools_unknown_names_are_all_named_at_once() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("mcp:\n  disabled_tools: [bogus_tool, search, another_bogus]\n")
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("bogus_tool"), "{msg}");
        assert!(msg.contains("another_bogus"), "{msg}");
        assert!(
            msg.contains("mcp.disabled_tools names unknown tool(s)"),
            "{msg}"
        );
        clear_required_env();
    }

    #[test]
    fn mcp_disabled_tools_duplicate_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("mcp:\n  disabled_tools: [search, search]\n").unwrap_err();
        assert!(
            err.to_string()
                .contains("mcp.disabled_tools contains duplicate value(s): search"),
            "got: {err}"
        );
        clear_required_env();
    }

    #[test]
    fn mcp_disabled_tools_disabling_every_tool_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let all = crate::descriptions::TOOL_NAMES.join(", ");
        let err = Config::from_str(&format!("mcp:\n  disabled_tools: [{all}]\n")).unwrap_err();
        assert!(
            err.to_string()
                .contains("mcp.disabled_tools disables every tool"),
            "got: {err}"
        );
        clear_required_env();
    }

    #[test]
    fn mcp_disabled_tools_valid_subset_is_accepted() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::from_str("mcp:\n  disabled_tools: [write_document, delete_document]\n")
            .expect("a valid, non-exhaustive subset must be accepted");
        assert_eq!(
            cfg.mcp.disabled_tools,
            vec!["write_document".to_string(), "delete_document".to_string()]
        );
        clear_required_env();
    }

    #[test]
    fn mcp_disabled_tools_absent_enabled_tools_falls_back_to_disabled_tools() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::from_str("mcp:\n  disabled_tools: [search]\n")
            .expect("disabled_tools alone, with no enabled_tools, must resolve unchanged");
        assert_eq!(cfg.mcp.disabled_tools, vec!["search".to_string()]);
        clear_required_env();
    }

    #[test]
    fn mcp_enabled_tools_resolves_to_the_complement() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::from_str("mcp:\n  enabled_tools: [search, get_document]\n")
            .expect("a valid allowlist must be accepted");
        // Complement of {search, get_document} within TOOL_NAMES, in TOOL_NAMES order.
        assert_eq!(
            cfg.mcp.disabled_tools,
            vec![
                "changes_since".to_string(),
                "write_document".to_string(),
                "delete_document".to_string(),
                "get_schema".to_string(),
                "update_schema".to_string(),
            ]
        );
        clear_required_env();
    }

    #[test]
    fn mcp_enabled_tools_naming_every_tool_disables_nothing() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let all = crate::descriptions::TOOL_NAMES.join(", ");
        let cfg = Config::from_str(&format!("mcp:\n  enabled_tools: [{all}]\n"))
            .expect("naming every tool in the allowlist must be accepted");
        assert!(
            cfg.mcp.disabled_tools.is_empty(),
            "got: {:?}",
            cfg.mcp.disabled_tools
        );
        clear_required_env();
    }

    #[test]
    fn mcp_enabled_tools_and_disabled_tools_both_set_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str(
            "mcp:\n  enabled_tools: [search]\n  disabled_tools: [write_document]\n",
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("set one of mcp.enabled_tools / mcp.disabled_tools, not both"),
            "got: {err}"
        );
        clear_required_env();
    }

    #[test]
    fn mcp_enabled_tools_unknown_names_are_all_named_at_once() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("mcp:\n  enabled_tools: [bogus_tool, search, another_bogus]\n")
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("bogus_tool"), "{msg}");
        assert!(msg.contains("another_bogus"), "{msg}");
        assert!(
            msg.contains("mcp.enabled_tools names unknown tool(s)"),
            "{msg}"
        );
        clear_required_env();
    }

    #[test]
    fn mcp_enabled_tools_duplicate_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("mcp:\n  enabled_tools: [search, search]\n").unwrap_err();
        assert!(
            err.to_string()
                .contains("mcp.enabled_tools contains duplicate value(s): search"),
            "got: {err}"
        );
        clear_required_env();
    }

    #[test]
    fn mcp_enabled_tools_empty_list_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("mcp:\n  enabled_tools: []\n").unwrap_err();
        assert!(
            err.to_string().contains("mcp.enabled_tools is empty"),
            "got: {err}"
        );
        clear_required_env();
    }

    /// A minimal but fully-populated `ResolvedConfig` for tests that need to
    /// mutate individual fields (e.g. `search.granularities`,
    /// `chunking.heading_metadata`) — same struct-literal pattern as
    /// `resolved_config_usable_without_raw_config` above, factored out since
    /// the `effective_granularities` tests below need several variants.
    fn test_resolved_config() -> ResolvedConfig {
        ResolvedConfig {
            source: ResolvedSourceConfig::default(),
            indexing: IndexingConfig::default(),
            frontmatter: FrontmatterConfig::default(),
            chunking: ChunkingConfig::default(),
            embedding: ResolvedEmbeddingConfig {
                base_url: "http://embed:8080/v1".into(),
                model: "test-model".into(),
                api_key: None,
                vector_size: 768,
                batch_size: 32,
                request_timeout_secs: 60,
                batch_concurrency: 4,
                query_prefix: String::new(),
                document_prefix: String::new(),
            },
            qdrant: ResolvedQdrantConfig {
                url: "http://qdrant:6334".into(),
                collection: "test-collection".into(),
            },
            validation: ValidationConfig::default(),
            webhook: WebhookConfig::default(),
            mcp: ResolvedMcpConfig::default(),
            rate_limit: RateLimitConfig::default(),
            write: WriteConfig::default(),
            search: SearchConfig::default(),
            reranking: None,
            ui: UiConfig::default(),
            lint: LintConfig::default(),
            formatting: FormattingConfig::default(),
            contradictions: ContradictionsConfig::default(),
            contradictions_judge: None,
            memory: MemoryConfig::default(),
            provenance: ConfigProvenance::default(),
        }
    }

    #[test]
    fn effective_granularities_drops_section_when_heading_metadata_is_off() {
        let mut config = test_resolved_config();
        config.search.granularities = Granularity::ALL.to_vec();
        config.chunking.heading_metadata = false;
        assert_eq!(
            config.effective_granularities(),
            vec![Granularity::Chunk, Granularity::Document]
        );
    }

    #[test]
    fn effective_granularities_keeps_section_when_heading_metadata_is_on() {
        let mut config = test_resolved_config();
        // Listed out of canonical order on purpose — the result is canonical.
        config.search.granularities = vec![
            Granularity::Section,
            Granularity::Chunk,
            Granularity::Document,
        ];
        config.chunking.heading_metadata = true;
        assert_eq!(config.effective_granularities(), Granularity::ALL.to_vec());
    }

    #[test]
    fn effective_granularities_respects_administrative_restriction_regardless_of_heading_metadata()
    {
        let mut config = test_resolved_config();
        config.search.granularities = vec![Granularity::Document];
        config.chunking.heading_metadata = true;
        assert_eq!(
            config.effective_granularities(),
            vec![Granularity::Document]
        );
    }

    #[test]
    fn search_config_custom_values() {
        let yaml = r#"
search:
  hybrid: false
  rrf_candidates: 100
"#;
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert!(!cfg.search.hybrid);
        assert_eq!(cfg.search.rrf_candidates, 100);
    }

    #[test]
    fn search_config_partial_uses_defaults_for_missing() {
        // Only hybrid specified — rrf_candidates falls back to the default.
        let yaml = r#"
search:
  hybrid: false
"#;
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert!(!cfg.search.hybrid);
        assert_eq!(cfg.search.rrf_candidates, 50);
    }

    #[test]
    fn write_config_commit_author_defaults() {
        // Config without a write section should still produce the default bot identity.
        let cfg = Config::from_str_raw("{}").unwrap();
        assert_eq!(cfg.write.commit_author_name, "mcp-md-wiki");
        assert_eq!(cfg.write.commit_author_email, "mcp-md-wiki@localhost");
    }

    #[test]
    fn write_config_without_commit_author_fields_still_loads() {
        // A config that has a write section but omits the new identity fields must
        // still deserialize successfully (serde defaults fill them in).
        let yaml = r#"
write:
  dedup_enabled: false
  dedup_threshold: 0.90
"#;
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert!(!cfg.write.dedup_enabled);
        assert_eq!(cfg.write.commit_author_name, "mcp-md-wiki");
        assert_eq!(cfg.write.commit_author_email, "mcp-md-wiki@localhost");
    }

    #[test]
    fn write_config_custom_commit_author() {
        let yaml = r#"
write:
  commit_author_name: "kb-bot"
  commit_author_email: "kb-bot@example.com"
"#;
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert_eq!(cfg.write.commit_author_name, "kb-bot");
        assert_eq!(cfg.write.commit_author_email, "kb-bot@example.com");
    }

    #[test]
    fn invalid_provider_rejected_at_parse_time() {
        let yaml = r#"
webhook:
  provider: "bitbucket"
"#;
        let result: Result<Config, _> = crate::yaml::from_str(yaml);
        assert!(
            result.is_err(),
            "unknown provider should be rejected at parse time"
        );
    }

    #[test]
    fn target_exceeds_max_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let yaml = r#"
chunking:
  target_chunk_size: 1500
  max_chunk_size: 1000
"#;
        let result = Config::from_str_raw(yaml).unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("target_chunk_size"),
            "error should mention target_chunk_size: {err}"
        );
        assert!(
            err.contains("max_chunk_size"),
            "error should mention max_chunk_size: {err}"
        );

        clear_required_env();
    }

    #[test]
    fn zero_batch_size_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let yaml = r#"
embedding:
  batch_size: 0
"#;
        let result = Config::from_str_raw(yaml).unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("batch_size"),
            "error should mention batch_size: {err}"
        );

        clear_required_env();
    }

    #[test]
    fn zero_lint_timeout_secs_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let yaml = r#"
validation:
  lint_timeout_secs: 0
"#;
        let result = Config::from_str_raw(yaml).unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("lint_timeout_secs"),
            "error should mention lint_timeout_secs: {err}"
        );

        clear_required_env();
    }

    #[test]
    fn zero_max_chunk_size_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let yaml = r#"
chunking:
  max_chunk_size: 0
"#;
        let result = Config::from_str_raw(yaml).unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("max_chunk_size"),
            "error should mention max_chunk_size: {err}"
        );

        clear_required_env();
    }

    #[test]
    fn zero_vector_size_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("EMBEDDING_VECTOR_SIZE", "0");
        }

        let result = Config::from_str_raw("{}").unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("vector_size"),
            "error should mention vector_size: {err}"
        );

        unsafe {
            std::env::remove_var("EMBEDDING_VECTOR_SIZE");
        }
        clear_required_env();
    }

    #[test]
    fn effective_indexed_fields_always_includes_file_path() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        // When indexed_fields is empty, file_path is injected.
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert!(cfg.frontmatter.indexed_fields.is_empty());
        let fields = cfg.effective_indexed_fields();
        assert!(
            fields.contains(&"file_path".to_string()),
            "effective_indexed_fields must include file_path"
        );

        clear_required_env();
    }

    #[test]
    fn unknown_field_gives_helpful_error() {
        let dir = std::env::temp_dir().join("mcp-md-wiki-test-unknown-field");
        std::fs::create_dir_all(&dir).unwrap();
        let config_path = dir.join("config.yaml");
        std::fs::write(&config_path, "chunking:\n  strategy: \"markdown\"\n").unwrap();

        let result = Config::load(&config_path);
        assert!(result.is_err());
        let err = format!("{:#}", result.unwrap_err());
        assert!(
            err.contains("config.example.yaml"),
            "error should mention config.example.yaml: {err}"
        );
        assert!(
            err.contains("unknown field"),
            "error should mention 'unknown field': {err}"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn effective_indexed_fields_no_duplicate_file_path() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        // When indexed_fields already contains file_path, it should not be duplicated.
        let yaml = r#"
indexing:
  include: ["**/*.md"]
frontmatter:
  required: [title]
  indexed_fields: [file_path, domain]
chunking:
  max_chunk_size: 1000
"#;
        let cfg = Config::from_str(yaml).unwrap();
        let fields = cfg.effective_indexed_fields();
        let count = fields.iter().filter(|f| f.as_str() == "file_path").count();
        assert_eq!(count, 1, "file_path should appear exactly once");
        assert!(fields.contains(&"domain".to_string()));

        clear_required_env();
    }

    #[test]
    fn zero_requests_per_second_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let yaml = r#"
rate_limit:
  requests_per_second: 0
"#;
        let result = Config::from_str_raw(yaml).unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("rate_limit.requests_per_second"),
            "error should mention rate_limit.requests_per_second: {err}"
        );

        clear_required_env();
    }

    /// The pre-rename key still parses, so a new image booting against a config that
    /// has not been migrated yet does not die on `deny_unknown_fields`.
    #[test]
    fn legacy_per_second_key_is_accepted_as_the_rate() {
        let yaml = r#"
rate_limit:
  per_second: 25
"#;
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert_eq!(cfg.rate_limit.requests_per_second, 25);
    }

    /// Pins the inversion that the old code got backwards: the value is a rate, and
    /// what the governor wants is the interval between replenished tokens.
    #[test]
    fn replenish_period_inverts_the_rate() {
        let cfg = RateLimitConfig {
            enabled: true,
            requests_per_second: 25,
            burst_size: 100,
            client_ip_source: ClientIpSource::Peer,
        };
        assert_eq!(cfg.replenish_period(), Duration::from_millis(40));

        let one_per_second = RateLimitConfig {
            enabled: true,
            requests_per_second: 1,
            burst_size: 1,
            client_ip_source: ClientIpSource::Peer,
        };
        assert_eq!(one_per_second.replenish_period(), Duration::from_secs(1));
    }

    #[test]
    fn reconcile_interval_secs_custom_value() {
        let yaml = r#"
indexing:
  reconcile_interval_secs: 120
"#;
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert_eq!(cfg.indexing.reconcile_interval_secs, 120);
    }

    #[test]
    fn zero_reconcile_interval_secs_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let yaml = r#"
indexing:
  reconcile_interval_secs: 0
"#;
        let result = Config::from_str_raw(yaml).unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("reconcile_interval_secs"),
            "error should mention reconcile_interval_secs: {err}"
        );

        clear_required_env();
    }

    #[test]
    fn zero_burst_size_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let yaml = r#"
rate_limit:
  burst_size: 0
"#;
        let result = Config::from_str_raw(yaml).unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("rate_limit.burst_size"),
            "error should mention rate_limit.burst_size: {err}"
        );

        clear_required_env();
    }

    #[test]
    fn low_metadata_refresh_secs_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let yaml = r#"
mcp:
  metadata_refresh_secs: 5
"#;
        let result = Config::from_str_raw(yaml).unwrap().resolve();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("mcp.metadata_refresh_secs"),
            "error should mention mcp.metadata_refresh_secs: {err}"
        );

        clear_required_env();
    }

    #[test]
    fn api_key_env_absent_defaults_to_none() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::remove_var("EMBEDDING_API_KEY");
        }

        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert!(
            cfg.embedding.api_key.is_none(),
            "api_key should be None when the named env var is unset"
        );

        clear_required_env();
    }

    #[test]
    fn api_key_read_from_default_named_env_var() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("EMBEDDING_API_KEY", "sk-from-env");
        }

        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.embedding.api_key.as_deref(), Some("sk-from-env"));

        unsafe {
            std::env::remove_var("EMBEDDING_API_KEY");
        }
        clear_required_env();
    }

    #[test]
    fn api_key_env_indirection_uses_custom_var_name() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("MY_CUSTOM_EMBED_KEY", "sk-custom");
        }

        let yaml =
            format!("{MINIMAL_CONFIG}\nembedding:\n  api_key_env: \"MY_CUSTOM_EMBED_KEY\"\n");
        let cfg = Config::from_str(&yaml).unwrap();
        assert_eq!(cfg.embedding.api_key.as_deref(), Some("sk-custom"));

        unsafe {
            std::env::remove_var("MY_CUSTOM_EMBED_KEY");
        }
        clear_required_env();
    }

    /// `<api_key_env>_FILE` feeds the resolved key (trimmed), and setting both forms
    /// refuses to load (#332).
    #[test]
    fn api_key_file_variant_is_read_and_conflicts_with_the_plain_variable() {
        let _lock = ENV_MUTEX.lock().unwrap();
        let _cleanup = EnvCleanup(&[
            "EMBEDDING_API_KEY",
            "EMBEDDING_API_KEY_FILE",
            "RERANKING_API_KEY",
            "RERANKING_API_KEY_FILE",
            "RERANKING_BASE_URL",
            "RERANKING_MODEL",
        ]);
        set_required_env();
        let dir = tempfile::tempdir().unwrap();
        let embed_file = dir.path().join("embed_key");
        let rerank_file = dir.path().join("rerank_key");
        std::fs::write(&embed_file, "sk-embed\n").unwrap();
        std::fs::write(&rerank_file, "sk-rerank\n").unwrap();
        unsafe {
            std::env::set_var("EMBEDDING_API_KEY_FILE", &embed_file);
            std::env::set_var("RERANKING_API_KEY_FILE", &rerank_file);
            std::env::set_var("RERANKING_BASE_URL", "http://reranker:8081/v1");
            std::env::set_var("RERANKING_MODEL", "reranker");
        }

        let yaml = format!("{MINIMAL_CONFIG}\nreranking:\n  enabled: true\n");
        let cfg = Config::from_str(&yaml).unwrap();
        assert_eq!(cfg.embedding.api_key.as_deref(), Some("sk-embed"));
        let reranking = cfg.reranking.expect("reranking should be resolved");
        assert_eq!(reranking.api_key.as_deref(), Some("sk-rerank"));
        // Provenance names the `_FILE` variable the key really came from.
        assert_eq!(
            cfg.provenance.0.get("embedding.api_key"),
            Some(&SettingSource::Env {
                var: "EMBEDDING_API_KEY_FILE".into()
            })
        );

        // A bad `_FILE` for a disabled reranker does not refuse to load the config.
        unsafe {
            std::env::set_var("RERANKING_API_KEY", "x");
        }
        assert!(Config::from_str(MINIMAL_CONFIG).is_ok());
        unsafe {
            std::env::remove_var("RERANKING_API_KEY");
        }

        unsafe {
            std::env::set_var("EMBEDDING_API_KEY", "sk-plain");
        }
        let err = Config::from_str(&yaml).unwrap_err().to_string();
        assert!(err.contains("EMBEDDING_API_KEY"), "{err}");
    }

    #[test]
    fn reranking_config_defaults() {
        let cfg = Config::from_str_raw("{}").unwrap();
        assert!(!cfg.reranking.enabled);
        assert_eq!(cfg.reranking.candidate_limit, 50);
        assert_eq!(cfg.reranking.api_key_env, "RERANKING_API_KEY");
        assert_eq!(cfg.reranking.max_document_bytes, 6144);
    }

    #[test]
    fn reranking_config_full() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("RERANKING_BASE_URL", "http://reranker:8081/v1");
            std::env::set_var("RERANKING_MODEL", "reranker");
            std::env::set_var("RERANKING_API_KEY", "sk-rerank");
        }

        // chunking.max_chunk_size is deliberately different from
        // reranking.max_document_bytes here, pinning that the two no longer derive
        // from one another (#307).
        let yaml = r#"
chunking:
  max_chunk_size: 1000
reranking:
  enabled: true
  candidate_limit: 100
  max_document_bytes: 20000
"#;
        let cfg = Config::from_str(yaml).unwrap();
        let reranking = cfg.reranking.expect("reranking should be resolved");
        assert_eq!(reranking.base_url, "http://reranker:8081/v1");
        assert_eq!(reranking.model, "reranker");
        assert_eq!(reranking.api_key.as_deref(), Some("sk-rerank"));
        assert_eq!(reranking.candidate_limit, 100);
        assert_eq!(reranking.max_document_bytes, 20000);

        unsafe {
            std::env::remove_var("RERANKING_BASE_URL");
            std::env::remove_var("RERANKING_MODEL");
            std::env::remove_var("RERANKING_API_KEY");
        }
        clear_required_env();
    }

    #[test]
    fn resolved_reranking_is_none_when_disabled() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert!(cfg.reranking.is_none());
        clear_required_env();
    }

    // ── ui.semantic_edges ────────────────────────────────────────────────────────

    #[test]
    fn ui_semantic_edges_config_defaults() {
        // A config with no `ui` section at all: off by default, k=5, min_score=0.6.
        let cfg = Config::from_str_raw("{}").unwrap();
        assert!(!cfg.ui.semantic_edges.enabled);
        assert_eq!(cfg.ui.semantic_edges.k, 5);
        assert_eq!(cfg.ui.semantic_edges.min_score, 0.6);
    }

    #[test]
    fn ui_semantic_edges_config_round_trips_from_yaml() {
        let yaml = r#"
ui:
  semantic_edges:
    enabled: true
    k: 8
    min_score: 0.75
"#;
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert!(cfg.ui.semantic_edges.enabled);
        assert_eq!(cfg.ui.semantic_edges.k, 8);
        assert_eq!(cfg.ui.semantic_edges.min_score, 0.75);
    }

    // ── mcp.oauth ────────────────────────────────────────────────────────────

    #[test]
    fn mcp_oauth_is_absent_and_disabled_by_default() {
        // The property that matters most: an existing config.yaml with no `oauth`
        // key keeps parsing, and resolves to no OAuth at all.
        let cfg = Config::from_str_raw(MINIMAL_CONFIG).unwrap();
        assert!(!cfg.mcp.oauth.enabled);
        assert_eq!(cfg.mcp.oauth.required_scope.as_deref(), Some("mcp:read"));
        assert_eq!(
            cfg.mcp.oauth.scopes_supported,
            Some(vec!["mcp:read".to_string(), "mcp:write".to_string()])
        );
    }

    #[test]
    fn mcp_oauth_disabled_resolves_to_none() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert!(
            cfg.mcp.oauth.is_none(),
            "the resolved Option IS the enabled flag — nothing downstream should have \
             to re-check a boolean"
        );
        clear_required_env();
    }

    #[test]
    fn mcp_oauth_round_trips_from_yaml() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let yaml = format!(
            "{MINIMAL_CONFIG}
mcp:
  oauth:
    enabled: true
    issuer: \"https://authentik.example.test/application/o/mcp-kb-rag/\"
    jwks_uri: \"https://authentik.example.test/application/o/mcp-kb-rag/jwks/\"
    audience: \"some-client-id\"
    resource: \"https://kb.example.test/mcp\"
"
        );
        let cfg = Config::from_str(&yaml).unwrap();
        let oauth = cfg.mcp.oauth.expect("oauth should resolve when enabled");
        // The trailing slash must survive verbatim: it is compared byte-exactly
        // against the `iss` claim, and Authentik's issuer has one.
        assert_eq!(
            oauth.issuer,
            "https://authentik.example.test/application/o/mcp-kb-rag/"
        );
        assert_eq!(oauth.audience, "some-client-id");
        assert_eq!(oauth.resource, "https://kb.example.test/mcp");
        // Unspecified keys fall back to their defaults — and every newer key's
        // default reproduces the original behaviour for this older block.
        assert_eq!(oauth.required_scopes, ["mcp:read"]);
        assert_eq!(oauth.scopes_supported, ["mcp:read", "mcp:write"]);
        assert_eq!(oauth.accepted_audiences(), ["some-client-id"]);
        assert_eq!(oauth.scope_claims, ["scope", "scp"]);
        assert_eq!(oauth.principal_claims, ["preferred_username", "sub"]);
        assert!(
            oauth
                .algorithms
                .contains(&oauth_resource_server::Algorithm::RS256)
        );
        assert_eq!(oauth.leeway_secs, 60);
        assert!(!oauth.require_at_jwt);
        assert!(oauth.accept_static_bearer);
        clear_required_env();
    }

    #[test]
    fn mcp_oauth_enabled_with_blank_required_settings_is_rejected_naming_all_of_them() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let yaml = format!("{MINIMAL_CONFIG}\nmcp:\n  oauth:\n    enabled: true\n");
        let err = Config::from_str(&yaml).unwrap_err().to_string();
        clear_required_env();
        // All at once, not one restart at a time — same reasoning as the
        // missing-env-var block.
        for setting in [
            "mcp.oauth.issuer",
            "mcp.oauth.audience",
            "mcp.oauth.resource",
        ] {
            assert!(err.contains(setting), "{setting} missing from: {err}");
        }
        // Optional: an empty jwks_uri means "discover it".
        assert!(!err.contains("mcp.oauth.jwks_uri"), "{err}");
    }

    /// An enabled block with every required key set, for the rejection tests
    /// below to break one key at a time.
    fn oauth_yaml(extra: &str) -> String {
        format!(
            "{MINIMAL_CONFIG}
mcp:
  oauth:
    enabled: true
    issuer: \"https://idp.example.test/\"
    resource: \"https://kb.example.test/mcp\"
{extra}"
        )
    }

    fn oauth_resolve_err(extra: &str) -> String {
        let cfg = Config::from_str_raw(&oauth_yaml(extra)).unwrap();
        format!("{:#}", resolve_mcp_oauth(cfg.mcp.oauth).unwrap_err())
    }

    #[test]
    fn mcp_oauth_accepts_audiences_without_audience_and_omitted_jwks_uri() {
        let cfg = Config::from_str_raw(&oauth_yaml(
            "    audiences: [\"https://kb.example.test/mcp\"]\n",
        ))
        .unwrap();
        let oauth = resolve_mcp_oauth(cfg.mcp.oauth).unwrap().unwrap();
        assert_eq!(oauth.accepted_audiences(), ["https://kb.example.test/mcp"]);
        assert!(oauth.jwks_uri.is_none(), "empty means discover");
    }

    #[test]
    fn mcp_oauth_refuses_hmac_and_none_algorithms() {
        for alg in ["HS256", "none"] {
            let err = oauth_resolve_err(&format!(
                "    audience: \"c\"\n    algorithms: [\"RS256\", \"{alg}\"]\n"
            ));
            assert!(err.contains("mcp.oauth.algorithms"), "{err}");
            assert!(err.contains(alg), "{err}");
        }
        let err = oauth_resolve_err("    audience: \"c\"\n    algorithms: []\n");
        assert!(err.contains("at least one algorithm"), "{err}");
    }

    #[test]
    fn mcp_oauth_refuses_malformed_urls_naming_the_key() {
        for (extra, key) in [
            (
                "    audience: \"c\"\n    jwks_uri: \"idp.example.test/jwks\"\n",
                "mcp.oauth.jwks_uri",
            ),
            (
                "    audience: \"c\"\n    jwks_uri: \"ftp://idp.example.test/jwks\"\n",
                "mcp.oauth.jwks_uri",
            ),
        ] {
            let err = oauth_resolve_err(extra);
            assert!(err.contains(key), "{key} not named in: {err}");
        }
        let cfg = Config::from_str_raw(&format!(
            "{MINIMAL_CONFIG}
mcp:
  oauth:
    enabled: true
    issuer: \"https://idp.example.test/?x=1\"
    resource: \"kb.example.test/mcp\"
    audience: \"c\"
"
        ))
        .unwrap();
        let err = format!("{:#}", resolve_mcp_oauth(cfg.mcp.oauth).unwrap_err());
        assert!(err.contains("mcp.oauth.issuer"), "{err}");
        assert!(err.contains("mcp.oauth.resource"), "{err}");
    }

    #[test]
    fn mcp_oauth_refuses_bad_scope_and_leeway_settings() {
        for (extra, needle) in [
            (
                "    required_scope: \"mcp:read mcp:write\"\n",
                "single scope",
            ),
            ("    scope_claims: []\n", "mcp.oauth.scope_claims"),
            (
                "    principal_claims: [\"\"]\n",
                "mcp.oauth.principal_claims",
            ),
            ("    leeway_secs: 3600\n", "mcp.oauth.leeway_secs"),
            ("    audiences: [\"\"]\n", "mcp.oauth.audiences"),
        ] {
            let err = oauth_resolve_err(&format!("    audience: \"c\"\n{extra}"));
            assert!(err.contains(needle), "{needle} not in: {err}");
        }
    }

    #[test]
    fn mcp_oauth_with_a_blank_required_scope_is_rejected() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let yaml = format!(
            "{MINIMAL_CONFIG}
mcp:
  oauth:
    enabled: true
    issuer: \"https://idp.example.test/\"
    jwks_uri: \"https://idp.example.test/jwks/\"
    audience: \"client\"
    resource: \"https://kb.example.test/mcp\"
    required_scope: \"\"
"
        );
        let err = Config::from_str(&yaml).unwrap_err().to_string();
        assert!(
            err.contains("mcp.oauth.required_scope"),
            "an empty required scope lets any signed token through unscoped: {err}"
        );
        clear_required_env();
    }

    fn oauth_resolve_ok(extra: &str) -> ResolvedOAuthConfig {
        let cfg = Config::from_str_raw(&oauth_yaml(extra)).unwrap();
        resolve_mcp_oauth(cfg.mcp.oauth)
            .unwrap()
            .expect("an enabled block resolves to Some")
    }

    /// The validation text an operator sees is byte-for-byte what this server
    /// printed before the OAuth code moved into `oauth_resource_server`
    /// (mcp-md-wiki#308), including the two MCP-specific rewordings
    /// `mcp_oauth_problem` restores. The expected strings are the pre-extraction
    /// format strings, expanded.
    #[test]
    fn mcp_oauth_validation_messages_are_unchanged() {
        let header = "mcp.oauth.enabled is true but the OAuth config is not usable:\n  - ";
        let footer = "\nFix these, or set mcp.oauth.enabled: false.";

        // Every required setting blank.
        let cfg = Config::from_str_raw(&format!(
            "{MINIMAL_CONFIG}\nmcp:\n  oauth:\n    enabled: true\n"
        ))
        .unwrap();
        let err = format!("{:#}", resolve_mcp_oauth(cfg.mcp.oauth).unwrap_err());
        assert_eq!(
            err,
            format!(
                "{header}these required settings are empty: mcp.oauth.issuer, \
                 mcp.oauth.resource, mcp.oauth.audience (or mcp.oauth.audiences). Set \
                 issuer to the authorization server's issuer (byte-exact, including any \
                 trailing slash), resource to this server's public MCP URL, and audience \
                 to what that server puts in an access token's `aud` — the resource URL \
                 if it honours RFC 8707 or lets you configure an audience (e.g. \
                 Authelia), or the OAuth client_id if it stamps that (e.g. Authentik, \
                 Kanidm){footer}"
            )
        );

        // An explicitly blank required scope.
        let err = oauth_resolve_err("    audience: \"c\"\n    required_scope: \"\"\n");
        assert_eq!(
            err,
            format!(
                "{header}mcp.oauth.required_scope must not be empty — a blank required \
                 scope would let any signed token through unscoped. Use \"mcp:read\" (the \
                 default) or a scope your authorization server actually issues{footer}"
            )
        );

        // Everything else at once, in the order it has always been reported.
        let cfg = Config::from_str_raw(&format!(
            "{MINIMAL_CONFIG}
mcp:
  oauth:
    enabled: true
    issuer: \"https://idp.example.test/?x=1\"
    resource: \"kb.example.test/mcp\"
    jwks_uri: \"ftp://idp.example.test/jwks\"
    audience: \"c\"
    audiences: [\"\"]
    required_scope: \"mcp:read mcp:write\"
    scope_claims: []
    principal_claims: [\"\"]
    algorithms: [\"HS256\"]
    leeway_secs: 3600
"
        ))
        .unwrap();
        let err = format!("{:#}", resolve_mcp_oauth(cfg.mcp.oauth).unwrap_err());
        let url_err = reqwest::Url::parse("kb.example.test/mcp").unwrap_err();
        let problems = [
            // The crate masks a query value in the issuer it echoes back (it may carry
            // a credential), so `?x=1` reads `?***` since oauth-resource-server 0.4.
            "mcp.oauth.issuer \"https://idp.example.test/?***\" (shown normalized, credential \
             masked) must not contain a query or fragment"
                .to_string(),
            format!(
                "mcp.oauth.resource \"kb.example.test/mcp\" is not an absolute URL ({url_err})"
            ),
            "mcp.oauth.jwks_uri \"ftp://idp.example.test/jwks\" must be an http(s) URL".to_string(),
            "mcp.oauth.audiences contains an empty entry".to_string(),
            "mcp.oauth.required_scope \"mcp:read mcp:write\" must be a single scope (no \
             spaces) — scopes are matched one token at a time"
                .to_string(),
            "mcp.oauth.scope_claims must list at least one non-empty claim name (default: \
             [\"scope\", \"scp\"])"
                .to_string(),
            "mcp.oauth.principal_claims contains an empty entry".to_string(),
            "mcp.oauth.algorithms has unacceptable entries: \"HS256\" — HMAC algorithms \
             verify with a shared secret, which a resource server must never hold, and \
             accepting one alongside a public key set is the classic key-confusion attack \
             (a token signed with the PUBLIC key as the HMAC secret)"
                .to_string(),
            "mcp.oauth.leeway_secs 3600 is over the 300-second cap — leeway is for clock \
             drift, not for extending token lifetimes"
                .to_string(),
        ];
        assert_eq!(err, format!("{header}{}{footer}", problems.join("\n  - ")));
    }

    #[test]
    fn mcp_oauth_required_scope_defaults_to_mcp_read_when_no_scope_is_configured() {
        // No scope key at all: the pre-extraction default, applied by this
        // application rather than the crate.
        let oauth = oauth_resolve_ok("    audience: \"c\"\n");
        assert_eq!(oauth.required_scopes, ["mcp:read"]);
        assert_eq!(oauth.scopes_supported, ["mcp:read", "mcp:write"]);
        assert_eq!(oauth.resource_name.as_deref(), Some(OAUTH_RESOURCE_NAME));
        // An explicit empty `required_scopes` is still "no scope key set".
        let oauth = oauth_resolve_ok("    audience: \"c\"\n    required_scopes: []\n");
        assert_eq!(oauth.required_scopes, ["mcp:read"]);
        // The whole block omitted: the raw config already carries the default.
        let cfg = Config::from_str_raw(MINIMAL_CONFIG).unwrap();
        assert_eq!(cfg.mcp.oauth.required_scope.as_deref(), Some("mcp:read"));
        assert_eq!(
            McpConfig::default().oauth.required_scope.as_deref(),
            Some("mcp:read")
        );
    }

    #[test]
    fn mcp_oauth_required_scopes_replaces_the_implicit_mcp_read() {
        // `required_scopes` alone: exactly that list, no implicit `mcp:read`.
        let cfg = Config::from_str_raw(&oauth_yaml(
            "    audience: \"c\"\n    required_scopes: [\"mcp:write\"]\n",
        ))
        .unwrap();
        assert_eq!(cfg.mcp.oauth.required_scope, None);
        let oauth = resolve_mcp_oauth(cfg.mcp.oauth).unwrap().unwrap();
        assert_eq!(oauth.required_scopes, ["mcp:write"]);

        // Both keys: the union, `required_scope` first, deduplicated.
        let oauth = oauth_resolve_ok(
            "    audience: \"c\"\n    required_scope: \"mcp:read\"\n    \
             required_scopes: [\"mcp:write\", \"mcp:read\"]\n",
        );
        assert_eq!(oauth.required_scopes, ["mcp:read", "mcp:write"]);
    }

    #[test]
    fn mcp_oauth_blank_required_scope_is_rejected_even_alongside_required_scopes() {
        // An explicit `required_scope: ""` is never defaulted away — with or without
        // `required_scopes` next to it.
        for extra in [
            "    required_scope: \"\"\n",
            "    required_scope: \"\"\n    required_scopes: [\"mcp:write\"]\n",
        ] {
            let err = oauth_resolve_err(&format!("    audience: \"c\"\n{extra}"));
            assert!(
                err.contains(
                    "mcp.oauth.required_scope must not be empty — a blank required scope \
                     would let any signed token through unscoped. Use \"mcp:read\" (the \
                     default) or a scope your authorization server actually issues"
                ),
                "{err}"
            );
        }
        // A blank `required_scopes` entry is refused too, naming that key.
        let err = oauth_resolve_err("    audience: \"c\"\n    required_scopes: [\"\"]\n");
        assert!(err.contains("mcp.oauth.required_scopes"), "{err}");
    }

    #[test]
    fn mcp_oauth_explicit_empty_scopes_supported_stays_empty() {
        // Only an OMITTED key gets the `[mcp:read, mcp:write]` default.
        let oauth = oauth_resolve_ok("    audience: \"c\"\n    scopes_supported: []\n");
        assert!(oauth.scopes_supported.is_empty());
    }

    #[test]
    fn ui_semantic_edges_config_partial_uses_defaults_for_missing() {
        // Only `enabled` specified — k and min_score fall back to their defaults.
        let yaml = "ui:\n  semantic_edges:\n    enabled: true\n";
        let cfg = Config::from_str_raw(yaml).unwrap();
        assert!(cfg.ui.semantic_edges.enabled);
        assert_eq!(cfg.ui.semantic_edges.k, 5);
        assert_eq!(cfg.ui.semantic_edges.min_score, 0.6);
    }

    #[test]
    fn ui_semantic_edges_resolves_end_to_end() {
        // Full round trip through `resolve()`, not just deserialization — proves
        // the section survives into `ResolvedConfig` (the `ui: self.ui` copy).
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let yaml = "ui:\n  semantic_edges:\n    enabled: true\n    k: 3\n    min_score: 0.9\n";
        let cfg = Config::from_str(yaml).unwrap();
        assert!(cfg.ui.semantic_edges.enabled);
        assert_eq!(cfg.ui.semantic_edges.k, 3);
        assert_eq!(cfg.ui.semantic_edges.min_score, 0.9);
        clear_required_env();
    }

    #[test]
    fn ui_semantic_edges_unknown_field_is_rejected() {
        let yaml = "ui:\n  semantic_edges:\n    bogus: true\n";
        let result: Result<Config, _> = crate::yaml::from_str(yaml);
        assert!(
            result.is_err(),
            "unknown field under ui.semantic_edges should be rejected"
        );

        let yaml_top = "ui:\n  bogus: true\n";
        let result: Result<Config, _> = crate::yaml::from_str(yaml_top);
        assert!(result.is_err(), "unknown field under ui should be rejected");
    }

    #[test]
    fn ui_semantic_edges_zero_k_is_rejected_at_resolve() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("ui:\n  semantic_edges:\n    k: 0\n").unwrap_err();
        assert!(
            err.to_string().contains("ui.semantic_edges.k must be >= 1"),
            "expected the k validation message, got: {err}"
        );
        clear_required_env();
    }

    #[test]
    fn ui_semantic_edges_out_of_range_min_score_is_rejected_at_resolve() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let err = Config::from_str("ui:\n  semantic_edges:\n    min_score: 1.5\n").unwrap_err();
        assert!(
            err.to_string()
                .contains("ui.semantic_edges.min_score must be between 0.0 and 1.0"),
            "expected the min_score validation message, got: {err}"
        );
        let err = Config::from_str("ui:\n  semantic_edges:\n    min_score: -0.1\n").unwrap_err();
        assert!(
            err.to_string()
                .contains("ui.semantic_edges.min_score must be between 0.0 and 1.0"),
            "expected the min_score validation message, got: {err}"
        );
        clear_required_env();
    }

    #[test]
    fn ui_semantic_edges_provenance_reports_default_when_absent() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        let cfg = Config::load(Path::new("/nonexistent/config.yaml")).unwrap();
        assert_eq!(
            cfg.provenance.0.get("ui.semantic_edges.enabled"),
            Some(&SettingSource::Default)
        );
        clear_required_env();
    }

    #[test]
    fn ui_semantic_edges_provenance_reports_yaml_when_section_present_in_loaded_file() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let dir = std::env::temp_dir().join("mcp-md-wiki-test-provenance-ui");
        std::fs::create_dir_all(&dir).unwrap();
        let config_path = dir.join("config.yaml");
        std::fs::write(&config_path, "ui:\n  semantic_edges:\n    enabled: true\n").unwrap();

        let cfg = Config::load(&config_path).unwrap();
        assert_eq!(
            cfg.provenance.0.get("ui.semantic_edges.enabled"),
            Some(&SettingSource::Yaml)
        );

        std::fs::remove_dir_all(&dir).ok();
        clear_required_env();
    }

    // ── Migration-specific coverage ─────────────────────────────────────────────
    // The three behaviors this migration is required to prove: a removed env
    // override no longer takes effect, a recognized-but-unhonored var triggers the
    // deprecation warning path, and fail-fast names every missing required var at
    // once (already covered above by
    // `missing_required_env_produces_clear_error_naming_all_of_them`, which now
    // asserts on env var names instead of dotted YAML paths).

    #[test]
    fn removed_reranking_env_overrides_no_longer_apply() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("RERANKING_BASE_URL", "http://reranker:8081/v1");
            std::env::set_var("RERANKING_MODEL", "reranker");
            // Both of these used to override the YAML value; now they must be
            // fully inert. RERANKING_ENABLED=false previously would have disabled
            // reranking despite `enabled: true` in YAML — here it does nothing.
            std::env::set_var("RERANKING_ENABLED", "false");
            std::env::set_var("RERANKING_CANDIDATE_LIMIT", "999");
        }

        let yaml = r#"
reranking:
  enabled: true
  candidate_limit: 25
"#;
        let cfg = Config::from_str(yaml).unwrap();
        let reranking = cfg
            .reranking
            .expect("YAML enabled=true must win — RERANKING_ENABLED=false must be ignored");
        assert_eq!(
            reranking.candidate_limit, 25,
            "YAML candidate_limit must win — RERANKING_CANDIDATE_LIMIT must be ignored"
        );

        unsafe {
            std::env::remove_var("RERANKING_BASE_URL");
            std::env::remove_var("RERANKING_MODEL");
            std::env::remove_var("RERANKING_ENABLED");
            std::env::remove_var("RERANKING_CANDIDATE_LIMIT");
        }
        clear_required_env();
    }

    #[test]
    fn deprecated_env_var_is_detected_when_set() {
        let _lock = ENV_MUTEX.lock().unwrap();
        unsafe {
            std::env::remove_var("RERANKING_ENABLED");
            std::env::remove_var("RERANKING_CANDIDATE_LIMIT");
        }
        assert!(deprecated_env_vars_present().is_empty());

        unsafe {
            std::env::set_var("RERANKING_CANDIDATE_LIMIT", "999");
        }
        let present = deprecated_env_vars_present();
        assert_eq!(present, vec!["RERANKING_CANDIDATE_LIMIT"]);

        unsafe {
            std::env::set_var("RERANKING_ENABLED", "false");
        }
        let present = deprecated_env_vars_present();
        assert_eq!(
            present,
            vec!["RERANKING_ENABLED", "RERANKING_CANDIDATE_LIMIT"]
        );

        unsafe {
            std::env::remove_var("RERANKING_ENABLED");
            std::env::remove_var("RERANKING_CANDIDATE_LIMIT");
        }
    }

    // ── Provenance ───────────────────────────────────────────────────────────

    #[test]
    fn provenance_reports_env_source_with_var_name() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(
            cfg.provenance.0.get("embedding.base_url"),
            Some(&SettingSource::Env {
                var: "EMBEDDING_BASE_URL".into()
            })
        );
        assert_eq!(
            cfg.provenance.0.get("qdrant.url"),
            Some(&SettingSource::Env {
                var: "QDRANT_URL".into()
            })
        );

        clear_required_env();
    }

    #[test]
    fn provenance_reports_default_for_unset_env_only_settings() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::remove_var("MCP_PORT");
            std::env::remove_var("DATA_PATH");
        }

        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        assert_eq!(
            cfg.provenance.0.get("mcp.port"),
            Some(&SettingSource::Default)
        );
        assert_eq!(
            cfg.provenance.0.get("source.data_path"),
            Some(&SettingSource::Default)
        );

        clear_required_env();
    }

    #[test]
    fn provenance_never_carries_a_secret_value() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();
        unsafe {
            std::env::set_var("EMBEDDING_API_KEY", "sk-super-secret-value");
        }

        let cfg = Config::from_str(MINIMAL_CONFIG).unwrap();
        let source = cfg.provenance.0.get("embedding.api_key").unwrap();
        let described = source.describe();
        assert!(!described.contains("sk-super-secret-value"), "{described}");
        assert_eq!(described, "env EMBEDDING_API_KEY");

        unsafe {
            std::env::remove_var("EMBEDDING_API_KEY");
        }
        clear_required_env();
    }

    #[test]
    fn provenance_reports_yaml_for_a_present_section() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        // MINIMAL_CONFIG sets `chunking:` and `frontmatter:` but not `search:`.
        let cfg = Config::load(Path::new("/nonexistent/config.yaml")).unwrap();
        // No file at all: every YAML-only setting must report Default.
        assert_eq!(
            cfg.provenance.0.get("search.hybrid"),
            Some(&SettingSource::Default)
        );

        clear_required_env();
    }

    #[test]
    fn provenance_reports_yaml_when_section_present_in_loaded_file() {
        let _lock = ENV_MUTEX.lock().unwrap();
        set_required_env();

        let dir = std::env::temp_dir().join("mcp-md-wiki-test-provenance-yaml");
        std::fs::create_dir_all(&dir).unwrap();
        let config_path = dir.join("config.yaml");
        std::fs::write(&config_path, "search:\n  hybrid: false\n").unwrap();

        let cfg = Config::load(&config_path).unwrap();
        assert_eq!(
            cfg.provenance.0.get("search.hybrid"),
            Some(&SettingSource::Yaml)
        );
        assert_eq!(
            cfg.provenance.0.get("chunking.max_chunk_size"),
            Some(&SettingSource::Default),
            "a section absent from the file must still report Default"
        );

        std::fs::remove_dir_all(&dir).ok();
        clear_required_env();
    }

    #[test]
    fn yaml_only_settings_matches_every_config_struct_field() {
        // Regression test for #144: `YAML_ONLY_SETTINGS` is a hand-maintained
        // second source of truth parallel to the actual `Config` struct fields,
        // and it drifted exactly this way once already (`search.default_limit`/
        // `search.max_limit` were added to `SearchConfig` — and validated at
        // `resolve()` — without ever being added here, so `ConfigProvenance` had
        // no entry for either and silently omitted them from `/status` and the
        // startup log).
        //
        // Rather than hand-list every field a second time in the test too (the
        // same drift-prone pattern, just moved), this derives the real leaf-field
        // set straight from `Config`'s own `Default` impl via serialization
        // (`config_setting_leaf_paths`, shared with reload.rs's own #226 drift
        // test over `reload::diff`'s table), so ANY future field added to ANY
        // YAML-deserializable config struct without a matching
        // `YAML_ONLY_SETTINGS` entry fails this test — and any entry left behind
        // after a field is renamed or removed fails it too.
        let leaves = config_setting_leaf_paths();

        let documented: HashSet<String> = YAML_ONLY_SETTINGS
            .iter()
            .map(|(name, _)| name.to_string())
            .collect();

        let undocumented: Vec<&String> = leaves.difference(&documented).collect();
        assert!(
            undocumented.is_empty(),
            "Config field(s) present on the struct but missing from YAML_ONLY_SETTINGS — \
             config provenance will silently omit them (see #144): {undocumented:?}"
        );

        let stale: Vec<&String> = documented.difference(&leaves).collect();
        assert!(
            stale.is_empty(),
            "YAML_ONLY_SETTINGS entr(y/ies) with no matching Config field — renamed or \
             removed without updating the table: {stale:?}"
        );
    }
}
