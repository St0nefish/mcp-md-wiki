//! The knowledge-base web UI: a Cytoscape.js graph browser served straight from this
//! binary (`assets/ui/`, embedded via `include_str!` — no filesystem reads at
//! request time, no external network fetches, no new server dependency).
//!
//! Unauthenticated by default (see the feature plan): every route in
//! [`ui_router_with_api_auth`] is mounted with no bearer-auth layer, the same posture
//! `/health` already has. The intended deployment sits behind an identity-aware reverse proxy; this
//! binary does not gate these routes itself. `ui.api_auth: true` (#297) opts the
//! `/api/*` routes — never the static shell or assets — into the same bearer-auth
//! layer as `/mcp`, for deployments whose API consumer is a backend service.
//!
//! Whatever `ui.api_auth` says, the `/api/*` routes check where a request came
//! from ([`api_request_guard`]: `Host` against `mcp.allowed_hosts`, `Origin` on
//! writes), and every UI response carries a CSP and anti-framing headers
//! ([`ui_security_headers`]).
//!
//! [`UiState`] mirrors `server::StatusState` and `mcp::KbSearchServer`'s own
//! fields/`deps()` helper — same retrieval plumbing (`retrieval::search`,
//! `retrieval::get_document`), reused rather than duplicated, just wired to axum
//! instead of rmcp.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path as AxumPath, Query, State},
    http::{StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::get,
};
use globset::{Glob, GlobSet, GlobSetBuilder};
use oauth_resource_server::axum::{AuthLayer, require_auth};
use rmcp::ErrorData as McpError;
use serde::{Deserialize, Serialize};
use tracing::{error, warn};

use crate::config::Granularity;
use crate::mcp::{SearchFiltersInput, SearchParams};

use crate::config::{ResolvedConfig, SharedConfig};
use crate::embed::{EmbedClient, QueryEmbedder};
use crate::git;
use crate::qdrant::{QdrantStore, RetrievalStore, SearchResult};
use crate::rerank::RerankClient;
use crate::retrieval::{self, RetrievalDeps, SearchFilters, SearchOptions};
use crate::schema::{self, SharedSchemaCache};
use crate::state::{DocumentSummary, StateDb};
use crate::write::{self, WriteDeps, WriteError, WriteOutcome, WriteRequest, WriteSuccess};

/// Cap on a search query's length — the same value `mcp::MAX_QUERY_LEN` uses,
/// redeclared here because that constant is private to `mcp/` and this route is
/// reachable with no authentication at all.
const MAX_SEARCH_QUERY_LEN: usize = 4096;
/// Cap on a single `domain`/`type` filter value's length, mirroring
/// `mcp::MAX_FILTER_STR_LEN` (also private to that module).
const MAX_SEARCH_FILTER_LEN: usize = 256;
/// Cap on how many comma-separated tags a single search request may filter on.
const MAX_SEARCH_TAGS: usize = 20;
/// Cap on the `content` field of a `POST /api/doc/{*path}` body: the write
/// pipeline's own `write::MAX_CONTENT_LEN`, which the MCP write tools apply too —
/// a content-shape guard distinct from the router's 10 MB `DefaultBodyLimit`,
/// which only bounds the raw request body.
const MAX_WRITE_CONTENT_LEN: usize = write::MAX_CONTENT_LEN;
/// The `DefaultBodyLimit` applied to the `/api/doc/{*path}` write routes, matching
/// `mcp_router`'s limit in `server.rs` (see the API contract's fixed spec).
const MAX_WRITE_BODY_BYTES: usize = 10 * 1024 * 1024; // 10 MB
/// Cap on fields echoed back per scope by `/api/schema`, mirroring
/// `mcp::MAX_REPORTED_FIELDS` (private to that module) — schema files sync from a
/// git remote, so field count is attacker-controlled.
const MAX_SCHEMA_FIELDS: usize = 500;
/// Cap on permitted values echoed back per field, mirroring
/// `mcp::MAX_REPORTED_VALUES`.
const MAX_SCHEMA_VALUES: usize = 200;
/// Fixed cytoscape node diameter. The API contract only specifies a constant value;
/// a computed sizing scheme (e.g. by backlink count) can be added later without
/// changing the wire shape.
const NODE_SIZE: u32 = 30;

/// Hard cap on how many document nodes `/api/graph`'s full-KB response returns
/// (see #174). Below this, the response is byte-for-byte what an uncapped one
/// would have been — chosen high enough that a normal KB (a few hundred documents
/// spread across this project's ~14 top-level domains) never touches it, while
/// still bounding the pathological "several thousand documents" case: both the
/// server's response size AND the client's fcose force-layout cost scale with
/// node count, and only truncating server-side actually caps the former — a
/// client-side slice would still have paid to transfer and parse the whole thing.
/// The per-document neighbourhood view (`#/graph/<path>`) is unaffected — it is
/// already bounded by hop depth, not by this constant.
///
/// No `config.rs` knob yet — that file has a concurrent owner during this PR. The
/// natural follow-up is a `ui.graph_node_limit: usize` field (default matching
/// this constant) alongside the existing `ui.semantic_edges` block.
const DEFAULT_GRAPH_NODE_LIMIT: usize = 1500;
/// Fallback node color for a document with no `type` frontmatter.
const DEFAULT_NODE_COLOR: &str = "#94a3b8";

/// Shared state for every route in [`ui_router`].
///
/// Fields mirror `server::StatusState` and `mcp::KbSearchServer`: a live
/// [`SharedConfig`] handle (fetched fresh per request via [`UiState::config`], so a
/// `POST /admin/reload` is observed immediately, same as the MCP tools), concrete
/// `QdrantStore`/`EmbedClient` handles (not trait objects — the retrieval functions
/// this delegates to are generic over the trait, so tests exercise that generic
/// core directly with fakes rather than needing a mockable `UiState`), and a
/// lazily-opened state DB handle.
#[derive(Clone)]
pub struct UiState {
    config: SharedConfig,
    qdrant: Arc<QdrantStore>,
    embed_client: Arc<EmbedClient>,
    collection: String,
    canonical_data_path: PathBuf,
    include_patterns: Arc<GlobSet>,
    rerank_client: Option<Arc<RerankClient>>,
    schema_cache: SharedSchemaCache,
    /// Opened on first use. Callers MUST pass the same `Arc` instance already used
    /// for `server::StatusState` in `run_server` — a second lazily-opened pool onto
    /// the same SQLite file is pointless duplication, not extra safety.
    state_db: Arc<tokio::sync::OnceCell<StateDb>>,
    /// The same `ReindexQueue` `server::run_server` hands to `KbSearchServer`,
    /// `WebhookState`, and `reindex::run_worker` — the UI's write routes must
    /// land on the one queue the worker actually drains. See
    /// `reindex::ReindexQueue`'s doc comment on `run_worker` for why there is
    /// no ambient default to fall back on.
    reindex_queue: Arc<crate::reindex::ReindexQueue>,
}

/// The principal behind a `/api/*` request, resolved by `server::principal_layer`
/// when `ui.api_auth` puts the auth layer in front of these routes. A request that
/// reaches a handler with none (the layer is absent) is unrestricted while no policy
/// is enforced and gets nothing once one is, so a route left out of the layer
/// fails closed.
pub(crate) struct Caller(pub crate::policy::Principal);

impl axum::extract::FromRequestParts<UiState> for Caller {
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(
        parts: &mut axum::http::request::Parts,
        state: &UiState,
    ) -> Result<Self, Self::Rejection> {
        let enforcing = state.config().mcp.access.enforcing();
        Ok(Caller(crate::policy::Principal::from_extension(
            parts.extensions.get::<crate::policy::Principal>(),
            enforcing,
        )))
    }
}

/// The refusal for something the caller's policy does not grant. Names nothing
/// about what was asked for.
fn not_permitted() -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(serde_json::json!({"error": crate::write::NOT_PERMITTED})),
    )
        .into_response()
}

/// Whether `principal`'s `tools` allowlist grants `tool`. A `/api/*` route does what the
/// MCP tool of that name does, so it is bound by the same allowlist; without this a
/// token limited to `search` could still read or write documents through the web API.
fn tool_allowed(principal: &crate::policy::Principal, tool: &str) -> bool {
    principal.authorize_tool(tool).is_ok()
}

/// Whether `principal`'s policy grants a write to `rel_path`. The write pipeline
/// checks every path again (`write::safe_write_path`); this is the early answer a
/// handler gives before it touches the filesystem.
fn may_write(principal: &crate::policy::Principal, rel_path: &str) -> bool {
    principal
        .authorize_path(rel_path, crate::policy::Op::Write)
        .is_ok()
}

/// Build an include `GlobSet` for the UI's document-serving routes.
///
/// Mirrors `mcp::build_include_globset` (private to that module, hence this small,
/// deliberate duplication rather than a shared helper) — same `**/*.md` fallback
/// when no patterns are valid.
fn build_include_globset(patterns: &[String]) -> GlobSet {
    let (mut builder, valid_count) = crate::ingest::parse_globs(patterns);
    if valid_count == 0 {
        builder.add(Glob::new("**/*.md").unwrap());
    }
    builder.build().unwrap_or_else(|_| {
        let mut fallback = GlobSetBuilder::new();
        fallback.add(Glob::new("**/*.md").unwrap());
        fallback
            .build()
            .expect("hardcoded fallback glob '**/*.md' must compile")
    })
}

impl UiState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: SharedConfig,
        qdrant: Arc<QdrantStore>,
        embed_client: Arc<EmbedClient>,
        collection: String,
        canonical_data_path: PathBuf,
        include_patterns: &[String],
        rerank_client: Option<Arc<RerankClient>>,
        schema_cache: SharedSchemaCache,
        state_db: Arc<tokio::sync::OnceCell<StateDb>>,
        reindex_queue: Arc<crate::reindex::ReindexQueue>,
    ) -> Self {
        Self {
            config,
            qdrant,
            embed_client,
            collection,
            canonical_data_path,
            include_patterns: Arc::new(build_include_globset(include_patterns)),
            rerank_client,
            schema_cache,
            state_db,
            reindex_queue,
        }
    }

    /// A fresh snapshot of the live config, same convention as
    /// `KbSearchServer::config` — every handler fetches its own snapshot rather
    /// than one captured at construction, so a `POST /admin/reload` is observed
    /// starting with the very next request.
    fn config(&self) -> Arc<ResolvedConfig> {
        crate::config::load_shared_config(&self.config)
    }

    /// The document metadata index, opened on first use.
    async fn state_db(&self) -> anyhow::Result<&StateDb> {
        self.state_db
            .get_or_try_init(|| async {
                let path = self.config().state_db_path();
                StateDb::new(Path::new(&path)).await
            })
            .await
    }

    /// Build a `RetrievalDeps` bundle from this state's fields, same shape
    /// `KbSearchServer::deps` builds.
    fn deps(&self) -> RetrievalDeps<'_, EmbedClient, QdrantStore> {
        RetrievalDeps {
            embed_client: &self.embed_client,
            qdrant: &self.qdrant,
            collection: &self.collection,
            data_path: &self.canonical_data_path,
            include_patterns: &self.include_patterns,
            reranker: self
                .rerank_client
                .as_ref()
                .map(|c| c.as_ref() as &(dyn crate::rerank::Reranker + Send + Sync)),
        }
    }

    /// The `search` pipeline's view of this state, shared with the MCP tool
    /// (`mcp::SearchCtx`). `extra_conditions` are ANDed onto query-mode
    /// filters.
    fn search_ctx(
        &self,
        extra_conditions: Vec<qdrant_client::qdrant::Condition>,
        reach: crate::policy::Reach,
    ) -> crate::mcp::SearchCtx<'_> {
        crate::mcp::SearchCtx {
            deps: self.deps(),
            config: &self.config,
            schema_cache: &self.schema_cache,
            state_db: &self.state_db,
            extra_conditions,
            reach,
        }
    }

    /// Build a `write::WriteDeps` bundle from this state's fields and a config
    /// snapshot, same shape `KbSearchServer::write_document`/`delete_document`
    /// build for the MCP tool surface. `token` must outlive the returned value —
    /// callers read it from the environment once per request and hold it in a
    /// local binding (see the handlers below), same convention `mcp/` uses.
    ///
    /// `state_db`: pass `Some` for a MOVE (`write::WriteRequest::dest_path` set)
    /// or a DELETE — `write::write_document_move` and `write::delete_document`
    /// are the only readers of `WriteDeps::state` (the latter for #229's
    /// inbound-link check), so a plain create/edit has no use for it. `None`
    /// there avoids lazily materializing `state.db` on disk for a request that
    /// will never touch it (mirrors `mcp/`'s identical scoping).
    fn write_deps<'a>(
        &'a self,
        config: &'a ResolvedConfig,
        token: &'a Option<String>,
        state_db: Option<&'a StateDb>,
        principal: crate::policy::Principal,
    ) -> WriteDeps<'a, EmbedClient, QdrantStore> {
        WriteDeps {
            retrieval: self.deps(),
            principal,
            canonical_data_path: &self.canonical_data_path,
            schema_cache: &self.schema_cache,
            validation: &config.validation,
            indexing: &config.indexing,
            markdown_format: &config.formatting.markdown,
            prepend_description: config.chunking.prepend_description,
            embedding_prefix_field: config.chunking.embedding_prefix_field.as_deref(),
            dedup_enabled: config.write.dedup_enabled,
            dedup_threshold: config.write.dedup_threshold,
            related_limit: config.write.related_limit,
            related_min_score: config.write.related_min_score,
            git_url: config.source.git_url.as_deref(),
            branch: &config.source.branch,
            token: token.as_deref(),
            commit_author_name: &config.write.commit_author_name,
            commit_author_email: &config.write.commit_author_email,
            queue: &self.reindex_queue,
            state: state_db,
        }
    }

    /// The git-pull token for this KB, read fresh from the environment per
    /// request — same convention `KbSearchServer::write_document`/`delete_document`
    /// use, so a token rotated via env var takes effect on the next request with
    /// no restart.
    fn git_token(
        &self,
        config: &ResolvedConfig,
    ) -> Result<Option<String>, oauth_resource_server::env::EnvError> {
        crate::secrets::git_token(config)
    }
}

// ---------------------------------------------------------------------------
// Static shell + assets
// ---------------------------------------------------------------------------

async fn index_handler() -> Html<&'static str> {
    Html(include_str!("../assets/ui/index.html"))
}

async fn viz_css_handler() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        include_str!("../assets/ui/viz.css"),
    )
}

async fn viz_js_handler() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        include_str!("../assets/ui/viz.js"),
    )
}

async fn cytoscape_handler() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        include_str!("../assets/ui/vendor/cytoscape.min.js"),
    )
}

async fn marked_handler() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        include_str!("../assets/ui/vendor/marked.min.js"),
    )
}

async fn dompurify_handler() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        include_str!("../assets/ui/vendor/dompurify.min.js"),
    )
}

async fn layout_base_handler() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        include_str!("../assets/ui/vendor/layout-base.js"),
    )
}

async fn cose_base_handler() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        include_str!("../assets/ui/vendor/cose-base.js"),
    )
}

async fn fcose_handler() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        include_str!("../assets/ui/vendor/cytoscape-fcose.js"),
    )
}

async fn edit_js_handler() -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        include_str!("../assets/ui/edit.js"),
    )
}

// ---------------------------------------------------------------------------
// GET /api/graph
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize, PartialEq)]
struct GraphNodeData {
    id: String,
    label: String,
    #[serde(rename = "type")]
    r#type: Option<String>,
    domain: String,
    tags: Vec<String>,
    status: Option<String>,
    description: Option<String>,
    color: String,
    size: u32,
    mtime: i64,
}

#[derive(Debug, Serialize, PartialEq)]
struct GraphNode {
    data: GraphNodeData,
}

#[derive(Debug, Serialize, PartialEq)]
struct GraphEdgeData {
    id: String,
    source: String,
    target: String,
    kind: String,
    /// Present only on semantic edges — markdown edges carry no score.
    #[serde(skip_serializing_if = "Option::is_none")]
    score: Option<f64>,
}

#[derive(Debug, Serialize, PartialEq)]
struct GraphEdge {
    data: GraphEdgeData,
}

#[derive(Debug, Serialize)]
struct GraphResponse {
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
    types: Vec<String>,
    palette: BTreeMap<String, String>,
    /// How many documents exist in total, independent of `nodes.len()` — lets a
    /// caller render "showing N of M" instead of silently treating `nodes.len()`
    /// as the whole KB. Mirrors `search`'s `total`/`has_more` convention: a
    /// truncated response says so rather than leaving the caller to infer it.
    total_nodes: usize,
    /// True when `nodes.len() < total_nodes`, i.e. the `DEFAULT_GRAPH_NODE_LIMIT`
    /// cap actually dropped nodes from this response.
    nodes_truncated: bool,
}

/// Deterministic FNV-1a hash. NOT `std::collections`'s default hasher (SipHash with
/// a random per-process seed) — the palette must assign the same color to the same
/// type across restarts and across replicas, not just within one process.
fn fnv1a(s: &str) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for b in s.bytes() {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

/// A stable, deterministic color for an arbitrary `type` value.
///
/// The OKF original (`generator.py`) hard-codes a 3-entry palette map, which only
/// works for a small, closed vocabulary. This knowledge base's `type` vocabulary is
/// open-ended and schema-declared per scope (see `schema.rs`), so rather than a
/// fixed table this hashes the type name to a hue and renders a fixed-saturation,
/// fixed-lightness HSL color: same input, same output, forever, with no table to
/// keep in sync as new types appear.
fn stable_color_for_type(type_name: &str) -> String {
    let hue = (fnv1a(type_name) % 360) as f64;
    hsl_to_hex(hue, 0.55, 0.55)
}

/// Minimal HSL -> `#rrggbb` conversion (h in `[0, 360)`, s/l in `[0.0, 1.0]`).
fn hsl_to_hex(h: f64, s: f64, l: f64) -> String {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let hp = h / 60.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r1, g1, b1) = match hp as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c / 2.0;
    let to_byte = |v: f64| ((v + m) * 255.0).round().clamp(0.0, 255.0) as u8;
    format!("#{:02x}{:02x}{:02x}", to_byte(r1), to_byte(g1), to_byte(b1))
}

/// Build the `/api/graph` response from raw rows. Pure and separate from the
/// handler so it is unit-testable without a database.
///
/// `limit` caps how many document nodes make it into the response (see #174 and
/// `DEFAULT_GRAPH_NODE_LIMIT`). When `summaries.len() <= limit` nothing is
/// dropped and the response is exactly what an uncapped build would have
/// produced. Otherwise, nodes are ranked by degree — the number of link
/// endpoints (either direction, any kind) touching that document across the
/// FULL `links` list, computed before any truncation so a node's rank never
/// depends on which other nodes already got cut — and only the top `limit`
/// survive. Ties (most commonly degree-0 documents with no links at all) break
/// on `file_path` so the selection, and therefore the whole response, is
/// deterministic across requests rather than depending on incidental DB row
/// order. Dropping arbitrary nodes would misrepresent the graph's shape; degree
/// is a cheap proxy for "which nodes actually matter to the picture."
///
/// Edges are dropped when either endpoint is not among the SURVIVING nodes'
/// paths — the contract only requires dropping a dangling *target* (a
/// renamed/removed file whose link row hasn't been cleaned up yet), but a
/// dangling *source*, or an endpoint this response's cap simply excluded, would
/// be just as broken to hand to Cytoscape, so both ends are checked.
fn build_graph_response(
    summaries: &[DocumentSummary],
    links: &[(String, String, String, Option<f64>)],
    limit: usize,
) -> GraphResponse {
    let total_nodes = summaries.len();

    let mut degree: HashMap<&str, usize> = HashMap::new();
    for (source, target, _, _) in links {
        *degree.entry(source.as_str()).or_insert(0) += 1;
        *degree.entry(target.as_str()).or_insert(0) += 1;
    }

    let mut ranked: Vec<&DocumentSummary> = summaries.iter().collect();
    ranked.sort_by(|a, b| {
        let degree_a = degree.get(a.file_path.as_str()).copied().unwrap_or(0);
        let degree_b = degree.get(b.file_path.as_str()).copied().unwrap_or(0);
        degree_b
            .cmp(&degree_a)
            .then_with(|| a.file_path.cmp(&b.file_path))
    });
    let nodes_truncated = ranked.len() > limit;
    ranked.truncate(limit);
    let summaries = ranked;

    let node_ids: HashSet<&str> = summaries.iter().map(|s| s.file_path.as_str()).collect();

    let mut types: BTreeSet<String> = BTreeSet::new();
    let mut nodes = Vec::with_capacity(summaries.len());

    for s in summaries {
        let obj = s.frontmatter.as_object();
        let r#type = obj
            .and_then(|o| o.get("type"))
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let status = obj
            .and_then(|o| o.get("status"))
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let domain = obj
            .and_then(|o| o.get("domain"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let tags = obj
            .and_then(|o| o.get("tags"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|t| t.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();

        if let Some(t) = &r#type {
            types.insert(t.clone());
        }

        let label = s.title.clone().unwrap_or_else(|| {
            Path::new(&s.file_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&s.file_path)
                .to_string()
        });
        let color = r#type
            .as_deref()
            .map(stable_color_for_type)
            .unwrap_or_else(|| DEFAULT_NODE_COLOR.to_string());

        nodes.push(GraphNode {
            data: GraphNodeData {
                id: s.file_path.clone(),
                label,
                r#type,
                domain,
                tags,
                status,
                description: s.description.clone(),
                color,
                size: NODE_SIZE,
                mtime: s.mtime,
            },
        });
    }

    let palette: BTreeMap<String, String> = types
        .iter()
        .map(|t| (t.clone(), stable_color_for_type(t)))
        .collect();

    let edges: Vec<GraphEdge> = links
        .iter()
        .filter(|(source, target, _, _)| {
            node_ids.contains(source.as_str()) && node_ids.contains(target.as_str())
        })
        .map(|(source, target, kind, score)| GraphEdge {
            data: GraphEdgeData {
                id: format!("{source}__{target}__{kind}"),
                source: source.clone(),
                target: target.clone(),
                kind: kind.clone(),
                score: *score,
            },
        })
        .collect();

    GraphResponse {
        nodes,
        edges,
        types: types.into_iter().collect(),
        palette,
        total_nodes,
        nodes_truncated,
    }
}

async fn graph_handler(State(state): State<UiState>, Caller(principal): Caller) -> Response {
    if !tool_allowed(&principal, "search") {
        return not_permitted();
    }
    let db = match state.state_db().await {
        Ok(db) => db,
        Err(e) => {
            error!("graph: metadata index unavailable: {:#}", e);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("document index unavailable: {e:#}")})),
            )
                .into_response();
        }
    };

    let summaries = match db.all_document_summaries().await {
        // Nodes first, edges after: `build_graph_response` keeps only edges between
        // surviving nodes, so cutting the nodes to the caller's reach cuts the edges
        // too.
        Ok(mut s) => {
            let reach = principal.reach(crate::policy::Op::Read);
            s.retain(|d| reach.covers(&d.file_path));
            s
        }
        Err(e) => {
            error!("graph: failed to list documents: {:#}", e);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("{e:#}")})),
            )
                .into_response();
        }
    };
    let links = match db.all_links().await {
        Ok(l) => l,
        Err(e) => {
            error!("graph: failed to list links: {:#}", e);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("{e:#}")})),
            )
                .into_response();
        }
    };

    Json(build_graph_response(
        &summaries,
        &links,
        DEFAULT_GRAPH_NODE_LIMIT,
    ))
    .into_response()
}

// ---------------------------------------------------------------------------
// GET /api/search
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct SearchQueryParams {
    #[serde(default)]
    q: Option<String>,
    #[serde(default)]
    limit: Option<u64>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(rename = "type", default)]
    r#type: Option<String>,
    #[serde(default)]
    tags: Option<String>,
    /// `chunk` (default), `section` or `document`, checked against the
    /// deployment's enabled set exactly as the MCP tool does.
    #[serde(default)]
    granularity: Option<String>,
    /// URL-encoded JSON object, the MCP `search` tool's `filters` shape.
    /// ANDed with `domain`/`type`/`tags`.
    #[serde(default)]
    filters: Option<String>,
    #[serde(default)]
    path_prefix: Option<String>,
    // `heading_prefix` is repeatable, so it is collected from a second,
    // raw-pairs extraction in `search_handler` (see `DocQueryParams`).
}

#[derive(Debug, Serialize, PartialEq)]
struct ApiSearchResult {
    score: f32,
    file_path: String,
    title: String,
    text: String,
    /// True when `text` was cut short. This endpoint returns each chunk's
    /// whole body, so it is always false today; the key is present so a
    /// client can depend on it.
    text_truncated: bool,
    line_start: Option<i64>,
    line_end: Option<i64>,
    /// Always present in the payload (see `ingest::upsert_pending`); optional
    /// here only because a legacy pre-#130-style payload could in principle
    /// lack it — the UI ignores unknown/missing fields either way.
    #[serde(skip_serializing_if = "Option::is_none")]
    chunk_index: Option<i64>,
    /// Present only when `chunking.heading_metadata` was on at index time
    /// (#286) — omitted from the response entirely when absent, rather
    /// than serialized as `null`, matching this struct's existing
    /// unconditional-field convention for a field that may not exist yet on
    /// an unreindexed corpus.
    #[serde(skip_serializing_if = "Option::is_none")]
    heading_path: Option<Vec<String>>,
}

fn to_api_result(r: &SearchResult, data_path: &Path) -> ApiSearchResult {
    let file_path_raw = r
        .payload
        .get("file_path")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    ApiSearchResult {
        score: r.score,
        file_path: retrieval::relative_to_data(file_path_raw, data_path),
        title: crate::qdrant::frontmatter_value(&r.payload, "title")
            .and_then(|v| v.as_str())
            .unwrap_or("(untitled)")
            .to_string(),
        text: crate::qdrant::chunk_body_text(&r.payload).to_string(),
        text_truncated: false,
        line_start: r.payload.get("line_start").and_then(|v| v.as_i64()),
        line_end: r.payload.get("line_end").and_then(|v| v.as_i64()),
        chunk_index: r.payload.get("chunk_index").and_then(|v| v.as_i64()),
        heading_path: r
            .payload
            .get(crate::qdrant::HEADING_PATH_KEY)
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|s| s.as_str().map(str::to_string))
                    .collect()
            }),
    }
}

/// Core search, generic over the retrieval traits so it is unit-testable with
/// fakes — independent of `UiState`'s concrete `QdrantStore`/`EmbedClient` fields,
/// same reasoning `retrieval::search` itself is tested against mocks in
/// `retrieval.rs`.
async fn run_search<E: QueryEmbedder, Q: RetrievalStore>(
    deps: &RetrievalDeps<'_, E, Q>,
    query: &str,
    filters: &SearchFilters,
    opts: &SearchOptions,
) -> Result<Vec<ApiSearchResult>, retrieval::SearchError> {
    let outcome = retrieval::search(deps, query, filters, opts).await?;
    Ok(outcome
        .results
        .iter()
        .map(|r| to_api_result(r, deps.data_path))
        .collect())
}

fn search_error_response(err: &retrieval::SearchError) -> (StatusCode, serde_json::Value) {
    match err {
        retrieval::SearchError::Embed(e) => {
            error!("web search: embedding failed: {:#}", e);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({"error": "failed to generate query embedding"}),
            )
        }
        retrieval::SearchError::Search(e) => {
            error!("web search: qdrant search failed: {:#}", e);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({"error": "search query failed"}),
            )
        }
        // Unreachable from this endpoint — `/api/search` only ever calls
        // `retrieval::search`, never `retrieval::search_grouped` (the only source
        // of this variant) — kept so this match stays exhaustive if that changes.
        retrieval::SearchError::Document(e) => {
            error!("web search: document metadata lookup failed: {:#}", e);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({"error": "document metadata lookup failed"}),
            )
        }
    }
}

async fn search_handler(
    State(state): State<UiState>,
    Caller(principal): Caller,
    Query(params): Query<SearchQueryParams>,
    Query(raw_pairs): Query<Vec<(String, String)>>,
) -> Response {
    if !tool_allowed(&principal, "search") {
        return not_permitted();
    }
    let q = params.q.as_deref().map(str::trim).unwrap_or("");
    if q.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "missing or empty 'q' parameter"})),
        )
            .into_response();
    }
    if q.len() > MAX_SEARCH_QUERY_LEN {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": format!("q exceeds maximum length of {MAX_SEARCH_QUERY_LEN} characters")
            })),
        )
            .into_response();
    }
    if let Some(d) = &params.domain
        && d.len() > MAX_SEARCH_FILTER_LEN
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": format!("domain exceeds maximum length of {MAX_SEARCH_FILTER_LEN} characters")
            })),
        )
            .into_response();
    }
    if let Some(t) = &params.r#type
        && t.len() > MAX_SEARCH_FILTER_LEN
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": format!("type exceeds maximum length of {MAX_SEARCH_FILTER_LEN} characters")
            })),
        )
            .into_response();
    }

    let tags: Option<Vec<String>> = params.tags.as_deref().map(|s| {
        s.split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .take(MAX_SEARCH_TAGS)
            .map(str::to_string)
            .collect()
    });

    let config = state.config();
    let granularity = match params.granularity.as_deref() {
        // The default is `chunk` whatever `search.granularities` enables.
        None => Granularity::Chunk,
        Some(raw) => match crate::mcp::resolve_search_granularity(
            true,
            Some(raw),
            &config.effective_granularities(),
            config.section_gated_off(),
        ) {
            Ok(g) => g,
            Err(e) => return mcp_error_response(e),
        },
    };
    let filters_input = match parse_filters_param(params.filters.as_deref()) {
        Ok(f) => f,
        Err(msg) => return bad_request(msg),
    };
    let heading_prefix: Vec<String> = raw_pairs
        .into_iter()
        .filter(|(k, _)| k == "heading_prefix")
        .map(|(_, v)| v)
        .collect();
    let search_params = SearchParams {
        query: Some(q.to_string()),
        filters: filters_input,
        path_prefix: params.path_prefix.clone(),
        heading_prefix: (!heading_prefix.is_empty()).then_some(heading_prefix),
        limit: params.limit,
        ..Default::default()
    };
    if let Err(e) = crate::mcp::validate_search_params(&search_params) {
        return mcp_error_response(e);
    }

    let sugar = retrieval::plain_search_filters(
        params.domain.as_deref(),
        params.r#type.as_deref(),
        tags.as_deref(),
    );
    let ctx = state.search_ctx(sugar.conditions, principal.reach(crate::policy::Op::Read));
    if let Err(e) = ctx.check_filter_vocabulary(&search_params).await {
        return mcp_error_response(e);
    }

    match granularity {
        Granularity::Chunk => {
            chunk_search(&state, &ctx, &search_params, q, &config, params.limit).await
        }
        Granularity::Section => structured_response(ctx.search_sections(&search_params).await),
        Granularity::Document => structured_response(ctx.search_grouped(&search_params).await),
    }
}

/// The `chunk` branch of `/api/search`: ranked chunk retrieval, with the MCP
/// tool's `filters`, `path_prefix` and `heading_prefix` lowered through the
/// same functions it uses.
async fn chunk_search(
    state: &UiState,
    ctx: &crate::mcp::SearchCtx<'_>,
    search_params: &SearchParams,
    q: &str,
    config: &ResolvedConfig,
    requested_limit: Option<u64>,
) -> Response {
    if let Err(e) = crate::mcp::validate_path_prefix(&search_params.path_prefix) {
        return mcp_error_response(e);
    }
    let schemas = schema::load_shared(&state.schema_cache);
    // Also ANDs in the `domain`/`type`/`tags` sugar (the context's
    // `extra_conditions`).
    let conditions = match ctx.query_conditions(search_params, config, &schemas) {
        Ok(c) => c,
        Err(e) => return mcp_error_response(e),
    };
    let filters = SearchFilters { conditions };
    let path_filter = match ctx
        .resolve_path_filter(search_params.path_prefix.as_deref())
        .await
    {
        Ok(p) => p,
        Err(e) => return mcp_error_response(e),
    };
    let limit = requested_limit
        .unwrap_or(config.search.default_limit)
        .min(config.search.max_limit)
        .max(1);
    // Same defaults `KbSearchServer::search` resolves from config — explain and
    // the mtime range filters are not exposed by this endpoint's query params.
    let opts = SearchOptions {
        limit,
        min_score: config.search.min_score,
        hybrid: config.search.hybrid,
        rrf_candidates: config.search.rrf_candidates as u64,
        phrase: config.search.phrase && crate::status::INDEX_STATUS.phrase_matching_available(),
        explain: false,
        modified_after: None,
        modified_before: None,
        path_filter,
        rerank_candidate_limit: config.reranking.as_ref().map(|r| r.candidate_limit as u64),
        diversity_max_per_document: config.search.diversity_max_per_document,
    };

    match run_search(&state.deps(), q, &filters, &opts).await {
        Ok(results) => (
            StatusCode::OK,
            Json(serde_json::json!({"results": results})),
        )
            .into_response(),
        Err(e) => {
            let (status, body) = search_error_response(&e);
            (status, Json(body)).into_response()
        }
    }
}

/// Map the MCP search path's error onto a status: `invalid_params` (a bad
/// filter, a refused vocabulary, a disabled granularity, ...) is a 400 whose
/// body carries the same message and structured `data` the MCP tool gives;
/// anything else is a 500.
fn mcp_error_response(err: McpError) -> Response {
    let status = if err.code == rmcp::model::ErrorCode::INVALID_PARAMS {
        StatusCode::BAD_REQUEST
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    };
    let mut body = match err.data {
        Some(serde_json::Value::Object(map)) => map,
        _ => serde_json::Map::new(),
    };
    body.insert("error".into(), serde_json::json!(err.message));
    (status, Json(serde_json::Value::Object(body))).into_response()
}

/// A successful MCP search result as the HTTP body (its `structured_content`,
/// the same object the tool returns), or the mapped error.
fn structured_response(result: Result<rmcp::model::CallToolResult, McpError>) -> Response {
    match result {
        Ok(r) => match r.structured_content {
            Some(v) => (StatusCode::OK, Json(v)).into_response(),
            None => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "search returned no result"})),
            )
                .into_response(),
        },
        Err(e) => mcp_error_response(e),
    }
}

/// Upper bound on the raw `filters` query value, before it is parsed.
const MAX_FILTERS_PARAM_LEN: usize = 64 * 1024;

/// Parse a `filters` query value (a JSON object, in the MCP tool's shape).
fn parse_filters_param(raw: Option<&str>) -> Result<Option<SearchFiltersInput>, String> {
    let Some(raw) = raw.filter(|s| !s.trim().is_empty()) else {
        return Ok(None);
    };
    if raw.len() > MAX_FILTERS_PARAM_LEN {
        return Err(format!(
            "filters exceeds maximum length of {MAX_FILTERS_PARAM_LEN} characters"
        ));
    }
    serde_json::from_str::<SearchFiltersInput>(raw)
        .map(Some)
        .map_err(|e| format!("invalid filters: {e}"))
}
// ---------------------------------------------------------------------------
// GET /api/enumerate
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct EnumerateQueryParams {
    #[serde(default)]
    filters: Option<String>,
    #[serde(default)]
    path_prefix: Option<String>,
    #[serde(default)]
    limit: Option<u64>,
    #[serde(default)]
    offset: Option<u64>,
}

/// Exact frontmatter listing — the MCP `search` tool with no `query`, served
/// from the metadata index. Shares that path's filter parsing, vocabulary
/// refusals, `path_prefix` matching and paging, so the two cannot disagree.
async fn enumerate_handler(
    State(state): State<UiState>,
    Caller(principal): Caller,
    Query(params): Query<EnumerateQueryParams>,
) -> Response {
    if !tool_allowed(&principal, "search") {
        return not_permitted();
    }
    let filters = match parse_filters_param(params.filters.as_deref()) {
        Ok(f) => f,
        Err(msg) => return bad_request(msg),
    };
    let search_params = SearchParams {
        filters,
        path_prefix: params.path_prefix,
        limit: params.limit,
        offset: params.offset,
        ..Default::default()
    };
    let ctx = state.search_ctx(Vec::new(), principal.reach(crate::policy::Op::Read));
    if let Err(e) = ctx.check_filter_vocabulary(&search_params).await {
        return mcp_error_response(e);
    }
    let result = match ctx.search_enumerate(&search_params).await {
        Ok(r) => r,
        Err(e) => return mcp_error_response(e),
    };
    let Some(mut body) = result.structured_content else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": "enumeration returned no result"})),
        )
            .into_response();
    };
    // The tool omits `has_more` unless true and adds a `returned` count; this
    // route always states `has_more` and leaves `returned` to the array.
    let has_more = body
        .get("has_more")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if let Some(obj) = body.as_object_mut() {
        obj.remove("returned");
        obj.insert("has_more".into(), serde_json::json!(has_more));
    }
    (StatusCode::OK, Json(body)).into_response()
}

// ---------------------------------------------------------------------------
// GET /api/doc/{*path}
// ---------------------------------------------------------------------------

fn get_doc_error_response(
    err: &retrieval::GetDocumentError,
    raw: &str,
) -> (StatusCode, serde_json::Value) {
    match err {
        retrieval::GetDocumentError::Outside => (
            StatusCode::FORBIDDEN,
            serde_json::json!({"error": "path is outside the data directory"}),
        ),
        retrieval::GetDocumentError::NotPermitted => (
            StatusCode::FORBIDDEN,
            serde_json::json!({"error": "file type not permitted"}),
        ),
        retrieval::GetDocumentError::NotFound { suggestions } => (
            StatusCode::NOT_FOUND,
            serde_json::json!({
                "error": format!("document not found: '{raw}'"),
                "suggestions": suggestions,
            }),
        ),
        retrieval::GetDocumentError::Ambiguous { matches } => (
            StatusCode::NOT_FOUND,
            serde_json::json!({
                "error": format!("ambiguous path '{raw}'"),
                "matches": matches,
            }),
        ),
        retrieval::GetDocumentError::Io(msg) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::json!({"error": msg}),
        ),
    }
}

/// Scalar query params on `GET /api/doc/{*path}` — the same modes
/// `GetDocumentParams` exposes over MCP (#286). All absent is the whole
/// document — the shape every existing caller (the UI's doc view and editor)
/// sends, so every mode below is purely additive.
///
/// `heading_path` is deliberately not a field here. This struct is extracted
/// with plain `axum::extract::Query` (`serde_urlencoded`-backed), like every
/// other query-param struct in this file, which keeps this endpoint's
/// range-param behavior as it was before #286: `?start_line=` is rejected
/// with a 400 naming the field, a duplicate key is rejected as a duplicate
/// field, and so on. A struct field cannot collect a repeated key, so
/// `heading_path`'s repeated-key support comes from a second, separate
/// `Query<Vec<(String, String)>>` extraction in `get_doc_handler` — also plain
/// `axum::extract::Query`, which deserializes a sequence of raw pairs natively.
#[derive(Debug, Deserialize)]
struct DocQueryParams {
    #[serde(default)]
    start_line: Option<usize>,
    #[serde(default)]
    end_line: Option<usize>,
    #[serde(default)]
    line: Option<usize>,
    #[serde(default)]
    levels_up: Option<usize>,
    #[serde(default)]
    outline: Option<bool>,
}

async fn get_doc_handler(
    State(state): State<UiState>,
    Caller(principal): Caller,
    AxumPath(raw_path): AxumPath<String>,
    Query(params): Query<DocQueryParams>,
    Query(raw_pairs): Query<Vec<(String, String)>>,
) -> Response {
    if !tool_allowed(&principal, "get_document") {
        return not_permitted();
    }
    // Repeated `?heading_path=...` occurrences, in order. Empty (the
    // "omitted" case, since a query string cannot distinguish "omitted" from
    // "given zero times", and a lone `?heading_path=` gives one empty-string
    // element rather than zero) is treated as "not given"; an occurrence with
    // a blank value is caught below by `parse_document_view_request`'s own
    // blank-segment check, same as it would be over MCP (#286).
    let heading_path: Vec<String> = raw_pairs
        .into_iter()
        .filter(|(k, _)| k == "heading_path")
        .map(|(_, v)| v)
        .collect();
    let heading_path = (!heading_path.is_empty()).then_some(heading_path);

    // Checked before the path is resolved, matching the MCP tool: a malformed
    // combination of parameters is wrong no matter which document it was
    // aimed at. `retrieval::parse_document_view_request` is the single place
    // this validation happens, shared with the MCP tool.
    let request = match retrieval::parse_document_view_request(
        params.start_line,
        params.end_line,
        params.line,
        heading_path,
        params.levels_up,
        params.outline.unwrap_or(false),
    ) {
        Ok(request) => request,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": msg})),
            )
                .into_response();
        }
    };

    let index = match state.state_db().await {
        Ok(db) => db,
        Err(e) => {
            error!("get_doc: metadata index unavailable: {:#}", e);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": format!("document index unavailable: {e:#}")})),
            )
                .into_response();
        }
    };

    let reach = principal.reach(crate::policy::Op::Read);
    match retrieval::get_document_in(&state.deps(), index, &raw_path, &reach).await {
        Ok(doc) => {
            // Always over the whole file, never a slice/section: this is the
            // version the editor sends back as `expected_version` on POST and
            // DELETE. Same contract as the MCP tool.
            let version = crate::write::document_version(doc.content.as_bytes());
            let rel = retrieval::relative_to_data(
                &doc.path.to_string_lossy(),
                &state.canonical_data_path,
            );
            let section_max_bytes = state.config().search.section_max_bytes;
            match retrieval::resolve_document_view(&doc.content, &request, section_max_bytes) {
                Ok(view) => {
                    // The view-specific fields are shared with the MCP tool's
                    // structured_content (`retrieval::document_view_json`);
                    // only the envelope is added here.
                    let mut body = retrieval::document_view_json(&view);
                    body.insert("path".to_string(), serde_json::json!(rel));
                    body.insert("version".to_string(), serde_json::json!(version));
                    (StatusCode::OK, Json(serde_json::Value::Object(body))).into_response()
                }
                Err(retrieval::DocumentViewError::Range(e)) => (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"error": e.to_string()})),
                )
                    .into_response(),
                Err(retrieval::DocumentViewError::Section(e)) => {
                    // Merge SectionError's structured `data()` (`hint` or
                    // `candidates`) alongside `error`, matching this
                    // endpoint's existing NotFound/Ambiguous body shape
                    // (`{"error": ..., "suggestions"/"matches": [...]}` in
                    // `get_doc_error_response` below).
                    let mut body = e.data();
                    if let Some(obj) = body.as_object_mut() {
                        obj.insert("error".to_string(), serde_json::Value::String(e.message()));
                    }
                    (StatusCode::BAD_REQUEST, Json(body)).into_response()
                }
            }
        }
        Err(e) => {
            let (status, body) = get_doc_error_response(&e, &raw_path);
            (status, Json(body)).into_response()
        }
    }
}

// ---------------------------------------------------------------------------
// GET /api/schema/{*path}
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize, PartialEq)]
struct SchemaFieldEntry {
    field: String,
    #[serde(rename = "type")]
    r#type: Option<String>,
    required: bool,
    indexed: bool,
    values: Option<Vec<String>>,
    default: Option<serde_json::Value>,
    open: bool,
    declared_in: Option<String>,
}

#[derive(Debug, Serialize, PartialEq)]
struct SchemaResponse {
    fields: Vec<SchemaFieldEntry>,
}

/// Normalize a caller-supplied path into a safe, KB-relative path.
///
/// Mirrors `mcp::normalize_scope_path`'s traversal rejection (private to that
/// module, hence redeclared here): this is a read-only cache lookup, not a
/// filesystem access, but a `..` component would still resolve the schema for the
/// wrong scope.
fn normalize_ui_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim().trim_start_matches("./").trim_matches('/');
    if trimmed.is_empty() {
        return Ok(PathBuf::new());
    }
    let path = PathBuf::from(trimmed);
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err("path must not contain '..'".to_string());
    }
    Ok(path)
}

async fn get_schema_handler(
    State(state): State<UiState>,
    Caller(principal): Caller,
    AxumPath(raw_path): AxumPath<String>,
) -> Response {
    if !tool_allowed(&principal, "get_schema") {
        return not_permitted();
    }
    let rel = match normalize_ui_path(&raw_path) {
        Ok(r) => r,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": msg})),
            )
                .into_response();
        }
    };

    // A schema is readable only inside the caller's reach, as the MCP tool does.
    if !principal
        .reach(crate::policy::Op::Read)
        .covers(&rel.to_string_lossy())
    {
        return not_permitted();
    }

    let schemas = schema::load_shared(&state.schema_cache);
    // A document path resolves via its parent directory; a directory reference
    // resolves to itself — append a sentinel filename so `resolve_for`'s internal
    // `.parent()` call lands on `rel`, same trick `mcp::get_schema` uses.
    let lookup = if raw_path.ends_with(".md") {
        rel.clone()
    } else {
        rel.join("_")
    };

    let resolved = schemas.resolve_for(&lookup);

    let fields: Vec<SchemaFieldEntry> = resolved
        .fields
        .iter()
        .take(MAX_SCHEMA_FIELDS)
        .map(|(field, def)| SchemaFieldEntry {
            field: field.clone(),
            r#type: def.ty.map(|t| t.name().to_string()),
            required: def.required,
            indexed: def.indexed,
            values: def
                .values
                .as_ref()
                .map(|v| v.iter().take(MAX_SCHEMA_VALUES).cloned().collect()),
            default: def.default.clone(),
            open: def.open,
            declared_in: resolved.origin().get(field).cloned(),
        })
        .collect();

    Json(SchemaResponse { fields }).into_response()
}

// ---------------------------------------------------------------------------
// GET /api/history (#185)
// ---------------------------------------------------------------------------
//
// The read-side counterpart of the `Tool:`/`Operation:` git commit provenance
// trailers every write tool has written since long before this route existed
// — see `git.rs`'s "Read-only history surface" section for the underlying
// `git log`/`git show` calls and, importantly, why they run with NO
// `GIT_LOCK` held (a deliberate, argued deviation from this codebase's
// otherwise-uniform "every git.rs function takes a lock" rule — see that
// section's doc comment).
//
// One route serves both of #185's questions rather than two: with no
// `commit` query param, `path` (optional) scopes a commit LIST to one
// document's history, or the whole KB's recent activity in general; with
// `commit` (and, required alongside it, `path`), the same route returns that
// one commit's diff for that one document instead — the smallest surface
// that answers "what changed recently" and "what is this document's
// history" without building a general git API (#185 explicitly asks for
// restraint there).

/// Cap on a single commit's diff returned by `/api/history?commit=...`,
/// mirroring `mcp::MAX_STRUCTURED_DIFF_BYTES` (private to that module) —
/// same reasoning: bound one response's size regardless of how large a
/// single commit's change to a document happened to be.
const MAX_HISTORY_DIFF_BYTES: usize = 8 * 1024;

#[derive(Debug, Deserialize)]
struct HistoryQueryParams {
    /// Scope to one document's history (repo-relative, same leading-`/`-means-KB-root
    /// convention every other path-taking route uses). Required alongside `commit`;
    /// optional otherwise (omitted = the whole KB's recent activity).
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    /// When set (with `path` also required), switch this request from a commit
    /// LIST to that one commit's diff for `path`.
    #[serde(default)]
    commit: Option<String>,
}

async fn history_handler(
    State(state): State<UiState>,
    Caller(principal): Caller,
    Query(params): Query<HistoryQueryParams>,
) -> Response {
    if !tool_allowed(&principal, "get_document") {
        return not_permitted();
    }
    let data_path = state.canonical_data_path.to_string_lossy().into_owned();

    // A history listing is corpus-wide (every commit, whatever it touched), so a
    // caller confined to part of the knowledge base gets history only for one
    // document it may read, never the listing.
    let reach = principal.reach(crate::policy::Op::Read);
    if !matches!(reach, crate::policy::Reach::All) {
        let covered = params
            .path
            .as_deref()
            .map(|p| retrieval::kb_root_relative(p.trim()))
            .is_some_and(|p| !p.is_empty() && reach.covers(p));
        if !covered {
            return not_permitted();
        }
    }

    // Parameter-shape validation runs BEFORE the not-a-git-repo check below:
    // a malformed request (`commit` with no `path`) is a client error
    // regardless of what this deployment's data directory happens to be, so
    // it must not silently succeed with `available: false` just because the
    // repo check would have short-circuited first.
    if let Some(commit) = params.commit.as_deref() {
        let Some(raw_path) = params.path.as_deref() else {
            return bad_request("commit requires path");
        };
        let rel_path = retrieval::kb_root_relative(raw_path.trim()).to_string();
        if rel_path.is_empty() {
            return bad_request("path parameter is empty");
        }
        if commit.trim().is_empty() {
            return bad_request("commit parameter is empty");
        }
    }

    if !git::is_git_repo(&data_path) {
        // #185: a bind-mount deployment (`GIT_URL` unset) may not even be a
        // git repository. Degrade gracefully — an empty, clearly-flagged
        // result, not an error — rather than fail every request on a
        // deployment shape this codebase otherwise supports fully.
        return (
            StatusCode::OK,
            Json(serde_json::json!({"available": false, "commits": []})),
        )
            .into_response();
    }

    // Diff mode: `commit` requires `path` — a commit's diff is always scoped
    // to one document on this route (see this section's own doc comment on
    // why a general two-revision diff API is deliberately out of scope).
    if let Some(commit) = params.commit.as_deref() {
        // Already validated above; `path` is guaranteed `Some` and non-empty.
        let raw_path = params.path.as_deref().unwrap();
        let rel_path = retrieval::kb_root_relative(raw_path.trim()).to_string();
        return match git::document_commit_diff(&data_path, commit.trim(), &rel_path).await {
            Ok(diff) => {
                let (capped, diff_truncated, diff_total_bytes) =
                    if diff.len() > MAX_HISTORY_DIFF_BYTES {
                        let mut end = MAX_HISTORY_DIFF_BYTES;
                        while end > 0 && !diff.is_char_boundary(end) {
                            end -= 1;
                        }
                        (diff[..end].to_string(), true, diff.len())
                    } else {
                        let len = diff.len();
                        (diff, false, len)
                    };
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "available": true,
                        "path": rel_path,
                        "commit": commit.trim(),
                        "diff": capped,
                        "diff_truncated": diff_truncated,
                        "diff_total_bytes": diff_total_bytes,
                    })),
                )
                    .into_response()
            }
            Err(git::CommitDiffError::UnknownRevision(rev)) => {
                // #265: a revision that is not a commit is bad caller input.
                // `{rev:?}`: the value is caller-supplied, so newlines/escapes must not
                // reach the log verbatim.
                warn!("git::document_commit_diff: unknown revision {rev:?} for {rel_path:?}");
                bad_request(format!("unknown revision '{rev}'"))
            }
            Err(git::CommitDiffError::Git(e)) => {
                error!("git::document_commit_diff failed for {rel_path:?} @ {commit:?}: {e:#}");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": "failed to read commit diff"})),
                )
                    .into_response()
            }
        };
    }

    // List mode.
    let limit = params
        .limit
        .unwrap_or(retrieval::DEFAULT_HISTORY_LIMIT)
        .clamp(1, retrieval::MAX_HISTORY_LIMIT);
    let rel_path = params
        .path
        .as_deref()
        .map(|p| retrieval::kb_root_relative(p.trim()).to_string())
        .filter(|p| !p.is_empty());

    match retrieval::history_json(&data_path, rel_path.as_deref(), limit).await {
        Ok(body) => (StatusCode::OK, Json(body)).into_response(),
        Err(e) => {
            error!("git history lookup failed (path={rel_path:?}): {e:#}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "failed to read git history"})),
            )
                .into_response()
        }
    }
}

// ---------------------------------------------------------------------------
// GET /api/changes (#358)
// ---------------------------------------------------------------------------
//
// The REST twin of the `changes_since` MCP tool: the documents that changed
// across the whole KB since a timestamp or commit id, as one net change per
// document. Same projection (`retrieval::changes_since_json`), same read-only
// no-`GitLock` posture as `/api/history`. A `since` that names no commit, or a
// malformed `cursor`, is a 400.

#[derive(Debug, Deserialize)]
struct ChangesQueryParams {
    /// A timestamp or a commit id; required unless `cursor` is given.
    #[serde(default)]
    since: Option<String>,
    #[serde(default)]
    path_prefix: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    cursor: Option<String>,
}

async fn changes_handler(
    State(state): State<UiState>,
    Caller(principal): Caller,
    Query(params): Query<ChangesQueryParams>,
) -> Response {
    if !tool_allowed(&principal, "changes_since") {
        return not_permitted();
    }
    let data_path = state.canonical_data_path.to_string_lossy().into_owned();
    let indexing = state.config().indexing.clone();
    match retrieval::changes_since_json(
        true,
        &data_path,
        &indexing,
        params.since.as_deref(),
        params.path_prefix.as_deref(),
        params.limit,
        params.cursor.as_deref(),
        &principal.reach(crate::policy::Op::Read),
    )
    .await
    {
        Ok(body) => (StatusCode::OK, Json(body)).into_response(),
        Err(retrieval::ChangesSinceError::Invalid(msg)) => {
            warn!("changes_since rejected: {msg:?}");
            bad_request(msg)
        }
        Err(retrieval::ChangesSinceError::Git(e)) => {
            error!("changes_since failed: {e:#}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": "failed to read git history"})),
            )
                .into_response()
        }
    }
}

// ---------------------------------------------------------------------------
// POST/DELETE /api/doc/{*path}
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct WriteDocBody {
    content: String,
    #[serde(default)]
    commit_message: Option<String>,
    #[serde(default)]
    create: bool,
    #[serde(default)]
    expected_version: Option<String>,
    /// When present, turns this POST into an atomic MOVE: the URL path is the
    /// move's source, this is its destination — see
    /// `write::WriteRequest::dest_path`. `content` is still required and is
    /// always what the client sends (see `post_doc_handler`'s doc comment on
    /// why this route does not offer a "move unchanged, server re-reads the
    /// source" shorthand). Combining this with `create: true` is a client
    /// error: a create has no source to move from.
    #[serde(default)]
    new_path: Option<String>,
}

#[derive(Debug, Deserialize)]
struct DeleteDocBody {
    #[serde(default)]
    commit_message: Option<String>,
    /// The `version` from the GET this delete is based on; required.
    #[serde(default)]
    expected_version: Option<String>,
}

fn bad_request(msg: impl Into<String>) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({"error": msg.into()})),
    )
        .into_response()
}

fn forbidden(msg: impl Into<String>) -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(serde_json::json!({"error": msg.into()})),
    )
        .into_response()
}

/// Map a `retrieval::ResolveErr` produced while resolving a write/delete target
/// onto an HTTP response. Mirrors the MCP write tools' own handling of this exact
/// enum (`edit_document`/`delete_document` in `mcp/`) so the web UI enforces
/// the same eligibility rules through a different transport: `NotPermitted`
/// (a path the `indexing.include` globset would not index — e.g. anything
/// outside `**/*.md`, including files under `.git/`) and `Outside` (path
/// traversal/symlink escape) are both hard failures with no side effect, not
/// something `write::write_document`/`write::delete_document` are asked to
/// adjudicate — those two functions only re-verify traversal safety, not file
/// -type eligibility, so this check MUST happen here before either is called.
///
/// `Other`'s message (built in `retrieval::resolve_within_data`) embeds the
/// canonicalized absolute filesystem path — fine for the MCP surface, which is
/// trusted and where that path is diagnostically useful, but this route is
/// reachable with no authentication at all (see the module doc comment), so a
/// caller must never learn the container's data-path layout from a 500 body.
/// Log the detailed message server-side and return a generic one instead —
/// unlike the MCP adapter, this is NOT a message-parity surface.
fn resolve_write_target_error_response(err: retrieval::ResolveErr) -> Response {
    match err {
        retrieval::ResolveErr::NotFound => write_error_response(&WriteError::NotFound, None),
        retrieval::ResolveErr::Outside => forbidden("path is outside the data directory"),
        retrieval::ResolveErr::NotPermitted => forbidden("file type not permitted"),
        retrieval::ResolveErr::Other(msg) => {
            error!("resolve_within_data: {msg}");
            write_error_response(
                &WriteError::Io {
                    msg: "internal error resolving path".to_string(),
                },
                None,
            )
        }
    }
}

/// Map a successful `write::write_document`/`write::delete_document` result onto
/// the fixed HTTP contract's 200 body: `{"outcome", "sha", "rebased_paths",
/// "rewritten_paths", "referencing_paths"}`. `rewritten_paths` is always `[]`
/// outside a move — a move silently editing other documents without surfacing
/// which ones is not acceptable — and (#229) `referencing_paths` is always `[]`
/// outside a delete with inbound links, for the identical reason: both ride in
/// the response unconditionally, not just when non-empty.
fn write_success_response(success: WriteSuccess) -> Response {
    let outcome = match success.outcome {
        WriteOutcome::Synced => "synced",
        WriteOutcome::CommittedPendingSync => "committed_pending_sync",
    };
    let rebased_paths: Vec<String> = success
        .rebased_paths
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let mut body = serde_json::json!({
        "outcome": outcome,
        "sha": success.sha,
        "rebased_paths": rebased_paths,
        "rewritten_paths": success.rewritten_paths,
        "referencing_paths": success.referencing_paths,
        "version": success.version,
        "merged_with_other_changes": success.merged,
    });
    // Create-only, omitted when empty (#356).
    if let Some(related) = crate::mcp::related_json(&success.related) {
        body["related"] = related;
    }
    // Omitted when formatting did nothing.
    if !success.formatting.rules.is_empty() {
        body["formatted"] = serde_json::json!(success.formatting.rules);
    }
    if let Some(reason) = &success.formatting.skipped {
        body["formatting_skipped"] = serde_json::json!(reason);
    }
    (StatusCode::OK, Json(body)).into_response()
}

/// Map a `write::write_document`/`write::delete_document` failure onto the fixed
/// HTTP contract's status codes:
///
/// - 422 `{"outcome": "failed_no_change", "field_errors": [...]}}` — frontmatter
///   validation failed.
/// - 409 — the document changed since it was read and the change cannot be
///   carried over (`EditedElsewhere`, whose body carries `edited_elsewhere: true`),
///   create-on-existing, edit/delete-on-missing,
///   or a near-duplicate document blocking a create (`DedupHit`).
/// - 400 — an unsafe path, a schema file path (`SchemaFile`), a missing
///   `expected_version` (`VersionRequired`), an edit that does not apply
///   (`InvalidEdit`), or a commit message git/the log would mangle.
/// - 500 `{"outcome": "failed_inconsistent_state"}` — the pre-commit rollback
///   itself failed; filesystem and git state may disagree.
/// - 500 `{"outcome": "failed_no_change"}` — any other pre-commit failure
///   (a clean rollback, or an I/O error before git was ever touched).
///
/// `dest_path` disambiguates `WriteError::AlreadyExists`, the same way
/// `mcp/`'s `create_edit_error_to_mcp_error` uses its own `dest_path`
/// parameter for the identical problem: that variant carries no path of its
/// own, so a plain create/edit collision (unambiguous — there is only one
/// path in play) and a move-destination collision (which must name the
/// DESTINATION, not the source being edited) need different messages from
/// the same arm. Pass `None` for every call with no destination in play.
fn write_error_response(err: &WriteError, dest_path: Option<&str>) -> Response {
    match err {
        WriteError::SchemaFile { rel_path } => bad_request(format!(
            "'{rel_path}' is a schema file; change schemas with the update_schema MCP \
             tool. It cannot be written, moved or deleted here."
        )),
        WriteError::Validation { result } => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({
                "outcome": "failed_no_change",
                "field_errors": result.field_errors,
            })),
        )
            .into_response(),
        WriteError::DedupHit {
            duplicate_of,
            similarity,
            threshold,
        } => (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "outcome": "failed_no_change",
                "error": "a similar document already exists",
                "duplicate_of": duplicate_of,
                "similarity": crate::mcp::round_score(f64::from(*similarity)),
                "threshold": crate::mcp::round_score(f64::from(*threshold)),
            })),
        )
            .into_response(),
        WriteError::InvalidCommitMessage { reason } => bad_request(reason.clone()),
        // The pipeline's refusal of a path outside the caller's write grants.
        WriteError::UnsafePath { msg } if msg == crate::write::NOT_PERMITTED => not_permitted(),
        WriteError::UnsafePath { msg } => bad_request(msg.clone()),
        // `msg` embeds a server-side absolute filesystem path (a
        // `resolve_safe_write_path` canonicalize failure) — see
        // `WriteError::Internal`'s doc comment. This route is reachable with no
        // authentication at all (see this module's doc comment), so log the
        // detail server-side and return the same generic message
        // `resolve_write_target_error_response`'s `Other` arm uses for the
        // analogous failure in `retrieval::resolve_within_data`, rather than
        // relay `msg` verbatim like the MCP adapters do (that surface is
        // trusted, and this text is not, by design of `WriteError::Internal`'s
        // split from `UnsafePath` — see F4/G2).
        WriteError::Internal { msg } => {
            error!("write pipeline: {msg}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "outcome": "failed_no_change",
                    "error": "internal error resolving path",
                })),
            )
                .into_response()
        }
        // Generic "document already exists" is unambiguous for a create (there
        // is only one path in play). A move also produces this variant when its
        // DESTINATION collides — `dest_path` names the destination explicitly in
        // that case, so a caller moving a document is never told "document
        // already exists" about the very path they're editing.
        WriteError::AlreadyExists => {
            let msg = match dest_path {
                Some(dest) => {
                    format!("a document already exists at the destination path '{dest}'")
                }
                None => "document already exists".to_string(),
            };
            (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "outcome": "failed_no_change",
                    "error": msg,
                })),
            )
                .into_response()
        }
        WriteError::NotFound => (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "outcome": "failed_no_change",
                "error": "document does not exist",
            })),
        )
            .into_response(),
        WriteError::EditedElsewhere => (
            StatusCode::CONFLICT,
            Json(serde_json::json!({
                "outcome": "failed_no_change",
                "error": write::EDITED_ELSEWHERE,
                // What `assets/ui/edit.js` keys on to tell a stale read (reload
                // and retry) from a name collision (pick another path), both 409.
                "edited_elsewhere": true,
            })),
        )
            .into_response(),
        WriteError::VersionRequired => bad_request(
            "expected_version is required to replace, move or delete an existing document",
        ),
        WriteError::InvalidEdit { msg } => bad_request(msg.clone()),
        WriteError::PreCommitFailed {
            rolled_back: true,
            msg,
        } => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "outcome": "failed_no_change",
                "error": msg,
            })),
        )
            .into_response(),
        WriteError::PreCommitFailed {
            rolled_back: false,
            msg,
        } => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "outcome": "failed_inconsistent_state",
                "error": msg,
            })),
        )
            .into_response(),
        WriteError::Io { msg } => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "outcome": "failed_no_change",
                "error": msg,
            })),
        )
            .into_response(),
    }
}

/// `POST /api/doc/{*path}`: create (`create: true`), full-replace-edit
/// (`create: false`), or — when `new_path` is set — atomically MOVE a document
/// from the URL path to `new_path`. Thin adapter over `write::write_document`
/// (`write::write_document_move` when `new_path` is present) — see the API
/// contract in the feature plan for the exact request/response shapes.
///
/// Move contract: the client always sends `content` — there is no "omit
/// content to move the file unchanged, let the server read the source"
/// shorthand. This keeps the handler honest about `write::WriteRequest`'s own
/// contract (`write_document_move` never reads `rel_path`'s content itself,
/// move or not — see that field's doc comment) and keeps this route's body
/// shape uniform across create/edit/move: `content` is unconditionally
/// required by `WriteDocBody`, so a client doing a pure rename just echoes
/// back the content it already loaded via `GET api/doc/{*path}` (the editor
/// already holds this in memory for any open document) rather than the server
/// re-reading a file the caller may not have looked at recently.
async fn post_doc_handler(
    State(state): State<UiState>,
    Caller(principal): Caller,
    AxumPath(raw_path): AxumPath<String>,
    Json(body): Json<WriteDocBody>,
) -> Response {
    if !tool_allowed(&principal, "write_document") {
        return not_permitted();
    }
    let rel_path = retrieval::kb_root_relative(raw_path.trim()).to_string();
    if rel_path.is_empty() {
        return bad_request("path parameter is empty");
    }
    // Before anything that looks at the filesystem, so the refusal cannot tell a
    // document that exists from one that does not.
    if !may_write(&principal, &rel_path) {
        return not_permitted();
    }
    if body.content.len() > MAX_WRITE_CONTENT_LEN {
        return bad_request(format!(
            "content is too large ({} bytes); maximum is {} bytes",
            body.content.len(),
            MAX_WRITE_CONTENT_LEN
        ));
    }
    // A create has no source to move FROM — combining the two is a client
    // error, not something `write::write_document_move` should ever see (it
    // reports that combination as `WriteError::Internal`, a caller-bug
    // variant, precisely because a well-behaved caller filters it out here).
    if body.new_path.is_some() && body.create {
        return bad_request(
            "new_path cannot be combined with create: true — a create has no source to move from",
        );
    }
    let dest_rel: Option<String> = match body.new_path.as_deref().map(str::trim) {
        Some("") => return bad_request("new_path is empty"),
        Some(p) => Some(retrieval::kb_root_relative(p).to_string()),
        None => None,
    };
    if dest_rel
        .as_deref()
        .is_some_and(|d| !may_write(&principal, d))
    {
        return not_permitted();
    }

    // Include-pattern eligibility guard, same rule the MCP write tools enforce
    // (`create_document`'s explicit `include_patterns.is_match` check /
    // `edit_document`'s `resolve_within_data` call) — `write::write_document`
    // itself only re-verifies path *traversal* safety immediately before each
    // filesystem action, never file-*type* eligibility. Without this check here,
    // an unauthenticated `create: false` edit could overwrite the bytes of any
    // existing path under the KB checkout the include globset would never index
    // — including files under `.git/` (a hostile `.git/config` is a well-known
    // local code-execution primitive) — before `commit_and_sync` ever runs `git
    // add`/`commit` against that same repo.
    //
    // Nothing is read here: the pipeline reads the document under the lock and
    // checks it against `expected_version` there.
    let rel_path = if body.create {
        if !state.include_patterns.is_match(&rel_path) {
            return forbidden("file type not permitted");
        }
        rel_path
    } else {
        let canonical = match retrieval::resolve_within_data(
            &rel_path,
            &state.canonical_data_path,
            &state.include_patterns,
        ) {
            Ok(c) => c,
            Err(e) => return resolve_write_target_error_response(e),
        };
        canonical
            .strip_prefix(&state.canonical_data_path)
            .unwrap_or(&canonical)
            .to_string_lossy()
            .into_owned()
    };

    detached(async move {
        let config = state.config();
        let token = match state.git_token(&config) {
            Ok(token) => token,
            Err(e) => {
                error!("token lookup failed: {e}");
                return write_error_response(&WriteError::Internal { msg: e.to_string() }, None);
            }
        };
        // Only opened for a MOVE — see `UiState::write_deps`'s doc comment on
        // `state_db` for why a plain create/edit skips this entirely. Best-effort:
        // a state DB that fails to open degrades the move to "without link
        // rewriting" rather than failing the request.
        let state_db = if dest_rel.is_some() {
            state.state_db().await.ok()
        } else {
            None
        };
        let deps = state.write_deps(&config, &token, state_db, principal);

        let req = WriteRequest {
            rel_path: &rel_path,
            // The editor always sends the whole document: a full replace (a move
            // with unchanged content included), which needs `expected_version`.
            change: if body.create {
                write::DocChange::Create(&body.content)
            } else {
                write::DocChange::Replace(&body.content)
            },
            message: body.commit_message.as_deref(),
            default_verb: if body.create { "add" } else { "update" },
            // No HTTP-level dedup bypass in the fixed API contract — the create-path
            // dedup gate (when `write.dedup_enabled`) always applies.
            force_new: None,
            operation: if body.create {
                "create_document (web ui)"
            } else if dest_rel.is_some() {
                "edit_document (web ui, move)"
            } else {
                "edit_document (web ui, full replace)"
            },
            expected_version: body.expected_version.as_deref(),
            dest_path: dest_rel.as_deref(),
            archive: None,
        };

        match write::write_document(&deps, req).await {
            Ok(success) => write_success_response(success),
            // `WriteError::AlreadyExists` carries no path of its own (see its doc
            // comment in write.rs) — for a plain create that's unambiguous (there
            // is only one path in play), but for a move the collision is always on
            // the DESTINATION (`write_document_move` checks source-exists before
            // dest-exists, so this variant can only mean the destination).
            // `write_error_response`'s `dest_path` parameter names it explicitly in
            // that case, so the message never reads as though `rel_path` (the
            // document the caller is editing) were the problem.
            Err(err) => write_error_response(&err, dest_rel.as_deref()),
        }
    })
    .await
}

/// Run a write route's pipeline call on its own task. axum drops a handler's
/// future when the client disconnects, and a write dropped between its
/// filesystem change and its commit would leave an uncommitted change in the
/// clone — which fails every later pre-write rebase. On its own task the write
/// always runs to the end. A panic there leaves the write's outcome unknown,
/// and is answered as such.
async fn detached(write: impl std::future::Future<Output = Response> + Send + 'static) -> Response {
    match tokio::spawn(write).await {
        Ok(response) => response,
        Err(e) => {
            error!("write task failed: {e}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "outcome": "failed_inconsistent_state",
                    "error": "internal error",
                })),
            )
                .into_response()
        }
    }
}

/// `DELETE /api/doc/{*path}`: thin adapter over `write::delete_document`.
async fn delete_doc_handler(
    State(state): State<UiState>,
    Caller(principal): Caller,
    AxumPath(raw_path): AxumPath<String>,
    Json(body): Json<DeleteDocBody>,
) -> Response {
    if !tool_allowed(&principal, "delete_document") {
        return not_permitted();
    }
    let rel_path = retrieval::kb_root_relative(raw_path.trim()).to_string();
    if rel_path.is_empty() {
        return bad_request("path parameter is empty");
    }
    if !may_write(&principal, &rel_path) {
        return not_permitted();
    }

    // Same include-pattern eligibility guard as `post_doc_handler`'s edit
    // branch — `write::delete_document` only re-verifies traversal safety, never
    // file-type eligibility, so this MUST happen here: without it, an
    // unauthenticated `DELETE /api/doc/.git/config` (or `.gitignore`,
    // schema file, or any other tracked/untracked path the include
    // globset would never index) would delete and commit/push the deletion of
    // that file with no content required at all.
    let canonical = match retrieval::resolve_within_data(
        &rel_path,
        &state.canonical_data_path,
        &state.include_patterns,
    ) {
        Ok(c) => c,
        Err(e) => return resolve_write_target_error_response(e),
    };
    let rel_path = canonical
        .strip_prefix(&state.canonical_data_path)
        .unwrap_or(&canonical)
        .to_string_lossy()
        .into_owned();

    detached(async move {
        let config = state.config();
        let token = match state.git_token(&config) {
            Ok(token) => token,
            Err(e) => {
                error!("token lookup failed: {e}");
                return write_error_response(&WriteError::Internal { msg: e.to_string() }, None);
            }
        };
        // (#229) Best-effort, same as `post_doc_handler`'s own lazy state-DB open
        // for a MOVE: a state DB that fails to open degrades `delete_document`'s
        // inbound-link check to "skip it" (see `UiState::write_deps`'s doc comment
        // on `state_db`), not a failed delete. Without this, `write::delete_document`
        // never sees a `StateDb` at all, and `referencing_paths` would always come
        // back empty regardless of what actually links to the document being deleted.
        let state_db = state.state_db().await.ok();
        let deps = state.write_deps(&config, &token, state_db, principal);

        match write::delete_document(
            &deps,
            &rel_path,
            body.commit_message.as_deref(),
            body.expected_version.as_deref(),
        )
        .await
        {
            Ok(success) => write_success_response(success),
            Err(err) => write_error_response(&err, None),
        }
    })
    .await
}

// ---------------------------------------------------------------------------
// Request-origin guard and response headers
// ---------------------------------------------------------------------------

/// Content-Security-Policy for every UI response.
///
/// Scripts load only from this server: `assets/ui/index.html` has no inline
/// `<script>` or `on*=` handler attribute, and neither `viz.js`/`edit.js` nor the
/// vendored libraries call `eval` or `new Function` (cytoscape's bundled lodash
/// keeps a `Function("return this")` global-object fallback that is never reached
/// in a browser, where `self` is defined). `style-src` allows inline styles because
/// cytoscape injects a `<style>` element and rendered markdown may carry `style`
/// attributes DOMPurify keeps. `img-src`/`media-src` allow remote `http:`/`https:`
/// sources because document markdown can embed external images. Every `fetch` the
/// UI makes is a relative `api/...` URL, so `connect-src` is `'self'`.
pub(crate) const UI_CONTENT_SECURITY_POLICY: &str = "default-src 'self'; script-src 'self'; \
     style-src 'self' 'unsafe-inline'; img-src 'self' data: http: https:; \
     media-src 'self' http: https:; connect-src 'self'; font-src 'self'; object-src 'none'; \
     frame-src 'none'; worker-src 'none'; frame-ancestors 'none'; base-uri 'none'; \
     form-action 'self'";

/// Add the browser hardening headers to a UI response: CSP, `nosniff`, no referrer,
/// and no framing (`X-Frame-Options` for browsers that predate `frame-ancestors`).
/// A header a handler already set is left as it is.
async fn ui_security_headers(mut response: Response) -> Response {
    let headers = response.headers_mut();
    for (name, value) in [
        (header::CONTENT_SECURITY_POLICY, UI_CONTENT_SECURITY_POLICY),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
        (header::X_FRAME_OPTIONS, "DENY"),
    ] {
        headers
            .entry(name)
            .or_insert(header::HeaderValue::from_static(value));
    }
    response
}

/// State for [`api_request_guard`]: the `mcp.allowed_hosts` list, shared with the
/// `/mcp` transport's own Host check.
#[derive(Clone)]
struct ApiRequestGuard {
    allowed_hosts: Arc<[String]>,
}

/// A host and optional port, normalized the way rmcp normalizes the `/mcp` Host
/// check: IPv6 brackets trimmed, ASCII-lowercased.
#[derive(Debug, PartialEq, Eq)]
struct HostPort {
    host: String,
    port: Option<u16>,
}

impl HostPort {
    fn new(host: &str, port: Option<u16>) -> Self {
        HostPort {
            host: host
                .trim_matches('[')
                .trim_matches(']')
                .to_ascii_lowercase(),
            port,
        }
    }

    fn from_authority(raw: &str) -> Option<Self> {
        let authority = axum::http::uri::Authority::try_from(raw.trim()).ok()?;
        Some(HostPort::new(authority.host(), authority.port_u16()))
    }

    /// The `Origin` header's host and port. `null` (a sandboxed or opaque origin)
    /// and anything without a scheme and host are `None`.
    fn from_origin(raw: &str) -> Option<Self> {
        let raw = raw.trim();
        if raw.eq_ignore_ascii_case("null") {
            return None;
        }
        let uri = axum::http::Uri::try_from(raw).ok()?;
        uri.scheme_str()?;
        let authority = uri.authority()?;
        Some(HostPort::new(authority.host(), authority.port_u16()))
    }

    /// The same rule rmcp applies to `/mcp`: an entry without a port matches the
    /// host on any port, an entry with one matches only that port.
    fn is_allowed(&self, allowed_hosts: &[String]) -> bool {
        allowed_hosts.iter().any(|entry| {
            let entry = entry.trim();
            if entry.is_empty() {
                return false;
            }
            let allowed =
                HostPort::from_authority(entry).unwrap_or_else(|| HostPort::new(entry, None));
            allowed.host == self.host && allowed.port.is_none_or(|port| self.port == Some(port))
        })
    }
}

/// The request's target host: the `Host` header, else the URI authority (HTTP/2).
fn request_host(req: &axum::extract::Request) -> Option<HostPort> {
    match req.headers().get(header::HOST) {
        Some(value) => HostPort::from_authority(value.to_str().ok()?),
        None => req
            .uri()
            .authority()
            .map(|a| HostPort::new(a.host(), a.port_u16())),
    }
}

fn guard_refusal(message: &'static str) -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(serde_json::json!({ "error": message })),
    )
        .into_response()
}

/// DNS-rebinding and cross-site-write guard for the `/api/*` routes.
///
/// - With `mcp.allowed_hosts` set, a request whose `Host` is not in it is refused,
///   matched as the `/mcp` transport matches it.
/// - A state-changing request (`POST`/`PUT`/`PATCH`/`DELETE`) that carries an
///   `Origin` must come from the request's own host (compared host-only: behind a
///   TLS-terminating proxy the scheme and port the browser saw are not reliably
///   the ones this server sees) or from a host in `mcp.allowed_hosts`. A request
///   with no `Origin` is a non-browser client and passes.
async fn api_request_guard(
    State(guard): State<ApiRequestGuard>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let host = request_host(&req);
    if !guard.allowed_hosts.is_empty()
        && !host
            .as_ref()
            .is_some_and(|h| h.is_allowed(&guard.allowed_hosts))
    {
        warn!(host = ?req.headers().get(header::HOST), path = %req.uri().path(),
            "web UI API request refused: Host is not in mcp.allowed_hosts");
        return guard_refusal("host not allowed");
    }

    let state_changing = matches!(
        *req.method(),
        axum::http::Method::POST
            | axum::http::Method::PUT
            | axum::http::Method::PATCH
            | axum::http::Method::DELETE
    );
    if state_changing && let Some(origin) = req.headers().get(header::ORIGIN) {
        let same_or_allowed = origin
            .to_str()
            .ok()
            .and_then(HostPort::from_origin)
            .is_some_and(|o| {
                host.as_ref().is_some_and(|h| h.host == o.host)
                    || o.is_allowed(&guard.allowed_hosts)
            });
        if !same_or_allowed {
            warn!(origin = ?origin, path = %req.uri().path(),
                "web UI API write refused: cross-origin request");
            return guard_refusal("cross-origin request refused");
        }
    }

    next.run(req).await
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

/// Assemble every UI route with no auth layer and no `allowed_hosts` list (the
/// browser-only posture the module doc describes). Production goes through
/// [`ui_router_with_api_auth`].
#[cfg(test)]
pub fn ui_router(state: UiState) -> Router {
    ui_router_with_api_auth(state, None, None, Vec::new())
}

/// Assemble every UI route. Merged into the main app in `server::run_server`
/// BEFORE the `GovernorLayer` wrap, so rate limiting applies to it like every
/// other route — see that function's comments at the merge site.
///
/// `api_auth` is `Some` only when `ui.api_auth` is on (#297): the same `AuthLayer`
/// that guards `/mcp` is then put in front of every `/api/*` route, so it accepts
/// exactly what `/mcp` accepts. The static shell and `/assets/*` never get it — a
/// browser has to be able to load the page before it can present a credential.
///
/// `api_write_auth` is the same layer built to also require the MCP write scope
/// (`server::api_write_auth_layer`), `Some` only with OAuth on: it wraps `POST` and
/// `DELETE /api/doc/{*path}`, so a read-only token reads but cannot write. A static
/// token passes it.
///
/// `allowed_hosts` is `mcp.allowed_hosts`: every `/api/*` route sits behind
/// [`api_request_guard`] (outside the auth layer, so a rebinding request is refused
/// before any credential is looked at). Every UI response, the shell and assets
/// included, gets [`ui_security_headers`].
pub fn ui_router_with_api_auth(
    state: UiState,
    api_auth: Option<AuthLayer>,
    api_write_auth: Option<AuthLayer>,
    allowed_hosts: Vec<String>,
) -> Router {
    // `/api/doc/{*path}` carries all three methods (read, write, delete) on one
    // route so a single `DefaultBodyLimit` layer — matching `mcp_router`'s 10 MB
    // limit in `server.rs` — governs the two methods that accept a body, without
    // widening the limit for every other route in this router (which keeps
    // axum's un-overridden default for everything else).
    //
    // `route_layer` wraps only the methods registered before it, so the write
    // scope is layered onto `post`/`delete` and `get` is added after it.
    let mut doc_methods = axum::routing::post(post_doc_handler).delete(delete_doc_handler);
    if let Some(write_auth) = api_write_auth {
        doc_methods = doc_methods.route_layer(axum::middleware::from_fn_with_state(
            write_auth,
            require_auth,
        ));
    }
    let doc_router = Router::new()
        .route("/api/doc/{*path}", doc_methods.get(get_doc_handler))
        .layer(DefaultBodyLimit::max(MAX_WRITE_BODY_BYTES));

    let mut api_router = Router::new()
        .route("/api/graph", get(graph_handler))
        .route("/api/search", get(search_handler))
        .route("/api/enumerate", get(enumerate_handler))
        .route("/api/schema/{*path}", get(get_schema_handler))
        .route("/api/history", get(history_handler))
        .route("/api/changes", get(changes_handler))
        .merge(doc_router)
        .with_state(state.clone());
    if let Some(auth) = api_auth {
        // The principal layer sits just inside the auth layer, so each handler's
        // `Caller` is the principal the credential `require_auth` accepted maps to.
        let principals = crate::server::PrincipalState {
            config: state.config.clone(),
            oauth: auth.oauth().cloned(),
        };
        api_router = api_router
            .route_layer(axum::middleware::from_fn_with_state(
                principals,
                crate::server::principal_layer,
            ))
            .route_layer(axum::middleware::from_fn_with_state(auth, require_auth));
    }
    let api_router = api_router.route_layer(axum::middleware::from_fn_with_state(
        ApiRequestGuard {
            allowed_hosts: allowed_hosts.into(),
        },
        api_request_guard,
    ));

    Router::new()
        .route("/", get(index_handler))
        .route("/assets/viz.css", get(viz_css_handler))
        .route("/assets/viz.js", get(viz_js_handler))
        .route("/assets/cytoscape.min.js", get(cytoscape_handler))
        .route("/assets/layout-base.js", get(layout_base_handler))
        .route("/assets/cose-base.js", get(cose_base_handler))
        .route("/assets/cytoscape-fcose.js", get(fcose_handler))
        .route("/assets/marked.min.js", get(marked_handler))
        .route("/assets/dompurify.min.js", get(dompurify_handler))
        .route("/assets/edit.js", get(edit_js_handler))
        .with_state(state)
        .merge(api_router)
        .route_layer(axum::middleware::map_response(ui_security_headers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use qdrant_client::qdrant::Condition;
    use std::collections::HashMap;
    use std::sync::RwLock;
    use tower::ServiceExt;

    // ------------------------------------------------------------------
    // Test fixtures
    // ------------------------------------------------------------------

    fn test_config(data_path: &Path) -> Arc<ResolvedConfig> {
        Arc::new(ResolvedConfig {
            source: crate::config::ResolvedSourceConfig {
                git_url: None,
                branch: "master".into(),
                data_path: Some(data_path.to_string_lossy().into_owned()),
                git_token_env: "GIT_PULL_TOKEN".into(),
            },
            indexing: Default::default(),
            frontmatter: Default::default(),
            chunking: Default::default(),
            embedding: crate::config::ResolvedEmbeddingConfig {
                base_url: "http://127.0.0.1:1/v1".into(),
                model: "test".into(),
                api_key: None,
                vector_size: 8,
                batch_size: 1,
                request_timeout_secs: 5,
                batch_concurrency: 1,
                query_prefix: String::new(),
                document_prefix: String::new(),
            },
            qdrant: crate::config::ResolvedQdrantConfig {
                // Port 1 refuses immediately rather than hanging a test that
                // accidentally reaches the network.
                url: "http://127.0.0.1:1".into(),
                collection: "test-col".into(),
            },
            validation: Default::default(),
            webhook: Default::default(),
            mcp: Default::default(),
            rate_limit: Default::default(),
            write: Default::default(),
            search: Default::default(),
            reranking: None,
            ui: Default::default(),
            lint: Default::default(),
            formatting: crate::config::FormattingConfig::off(),
            contradictions: Default::default(),
            contradictions_judge: None,
            memory: Default::default(),
            provenance: Default::default(),
        })
    }

    fn test_schema_cache(config: &ResolvedConfig) -> SharedSchemaCache {
        Arc::new(RwLock::new(Arc::new(
            schema::SchemaCache::from_config_only(&config.frontmatter),
        )))
    }

    fn test_state(canonical_data_path: &Path) -> UiState {
        let config = test_config(canonical_data_path);
        UiState::new(
            crate::config::shared_config(Arc::clone(&config)),
            Arc::new(QdrantStore::new(&config.qdrant).expect("client construction is lazy")),
            Arc::new(EmbedClient::new(&config.embedding)),
            config.qdrant.collection.clone(),
            canonical_data_path.to_path_buf(),
            &["**/*.md".to_string()],
            None,
            test_schema_cache(&config),
            Arc::new(tokio::sync::OnceCell::new()),
            Arc::new(crate::reindex::ReindexQueue::new()),
        )
    }

    async fn body_json(resp: Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    struct MockEmbedder(Vec<f32>);
    impl QueryEmbedder for MockEmbedder {
        async fn embed_query(&self, _q: &str) -> anyhow::Result<Vec<f32>> {
            Ok(self.0.clone())
        }
    }

    struct MockStore(Vec<SearchResult>);
    impl RetrievalStore for MockStore {
        async fn search(
            &self,
            _collection: &str,
            _vector: Vec<f32>,
            _filters: HashMap<String, serde_json::Value>,
            _extra_conditions: Vec<Condition>,
            _limit: u64,
        ) -> anyhow::Result<Vec<SearchResult>> {
            Ok(self.0.clone())
        }

        async fn hybrid_search(
            &self,
            _collection: &str,
            _dense: Vec<f32>,
            _sparse: Option<(Vec<u32>, Vec<f32>)>,
            _phrases: &[String],
            _filters: HashMap<String, serde_json::Value>,
            _extra_conditions: Vec<Condition>,
            _limit: u64,
            _rrf_candidates: u64,
            _explain: bool,
        ) -> anyhow::Result<Vec<SearchResult>> {
            Ok(self.0.clone())
        }

        async fn search_grouped(
            &self,
            _collection: &str,
            _vector: Vec<f32>,
            _sparse: Option<(Vec<u32>, Vec<f32>)>,
            _phrases: &[String],
            _filters: HashMap<String, serde_json::Value>,
            _extra_conditions: Vec<Condition>,
            _group_by: &str,
            _group_size: u64,
            _limit: u64,
            _rrf_candidates: u64,
        ) -> anyhow::Result<Vec<SearchResult>> {
            Ok(self.0.clone())
        }
    }

    fn make_md_globset() -> GlobSet {
        let mut builder = GlobSetBuilder::new();
        builder.add(Glob::new("**/*.md").unwrap());
        builder.build().unwrap()
    }

    fn default_opts() -> SearchOptions {
        SearchOptions {
            limit: 10,
            min_score: None,
            hybrid: false,
            rrf_candidates: 50,
            phrase: false,
            explain: false,
            modified_after: None,
            modified_before: None,
            path_filter: None,
            rerank_candidate_limit: None,
            diversity_max_per_document: None,
        }
    }

    // ------------------------------------------------------------------
    // Palette
    // ------------------------------------------------------------------

    #[test]
    fn stable_color_for_type_is_deterministic_and_distinguishes_types() {
        assert_eq!(
            stable_color_for_type("guide"),
            stable_color_for_type("guide")
        );
        assert_ne!(
            stable_color_for_type("guide"),
            stable_color_for_type("reference")
        );
        assert!(stable_color_for_type("guide").starts_with('#'));
        assert_eq!(stable_color_for_type("guide").len(), 7);
    }

    // ------------------------------------------------------------------
    // build_graph_response (pure)
    // ------------------------------------------------------------------

    #[test]
    fn build_graph_response_empty_input_yields_empty_arrays() {
        let resp = build_graph_response(&[], &[], DEFAULT_GRAPH_NODE_LIMIT);
        assert!(resp.nodes.is_empty());
        assert!(resp.edges.is_empty());
        assert!(resp.types.is_empty());
        assert!(resp.palette.is_empty());
        assert_eq!(resp.total_nodes, 0);
        assert!(!resp.nodes_truncated);
    }

    #[test]
    fn build_graph_response_drops_edges_with_a_dangling_endpoint() {
        let summaries = vec![
            DocumentSummary {
                file_path: "a.md".into(),
                title: Some("A".into()),
                description: None,
                mtime: 1,
                indexed_at: "now".into(),
                frontmatter: serde_json::json!({"type": "guide"}),
            },
            DocumentSummary {
                file_path: "b.md".into(),
                title: None,
                description: None,
                mtime: 2,
                indexed_at: "now".into(),
                frontmatter: serde_json::json!({}),
            },
        ];
        let links = vec![
            (
                "a.md".to_string(),
                "b.md".to_string(),
                "markdown".to_string(),
                None,
            ),
            (
                "a.md".to_string(),
                "missing.md".to_string(),
                "semantic".to_string(),
                Some(0.9),
            ),
        ];

        let resp = build_graph_response(&summaries, &links, DEFAULT_GRAPH_NODE_LIMIT);
        assert_eq!(resp.nodes.len(), 2);
        assert_eq!(resp.total_nodes, 2);
        assert!(!resp.nodes_truncated);
        assert_eq!(
            resp.edges.len(),
            1,
            "the edge targeting a non-existent node must be dropped: {:?}",
            resp.edges
        );
        assert_eq!(resp.edges[0].data.target, "b.md");
        assert_eq!(resp.edges[0].data.kind, "markdown");
        assert_eq!(resp.edges[0].data.id, "a.md__b.md__markdown");

        // Node b has no title, so the label falls back to the filename.
        let node_b = resp.nodes.iter().find(|n| n.data.id == "b.md").unwrap();
        assert_eq!(node_b.data.label, "b.md");
        assert_eq!(node_b.data.r#type, None);
        assert_eq!(node_b.data.color, DEFAULT_NODE_COLOR);

        assert_eq!(resp.types, vec!["guide".to_string()]);
        assert!(resp.palette.contains_key("guide"));
    }

    #[test]
    fn build_graph_response_caps_nodes_and_keeps_the_highest_degree_ones() {
        // Four documents: hub has two incident links (degree 2), leaf_a and
        // leaf_b each have one (degree 1), and lonely has none (degree 0). A
        // limit of 2 must keep exactly {hub, and whichever of leaf_a/leaf_b
        // sorts first by path — a.md before b.md}, dropping lonely and the
        // other leaf regardless of their position in `summaries`.
        let summaries = vec![
            DocumentSummary {
                file_path: "z_lonely.md".into(),
                title: None,
                description: None,
                mtime: 0,
                indexed_at: "now".into(),
                frontmatter: serde_json::json!({}),
            },
            DocumentSummary {
                file_path: "leaf_b.md".into(),
                title: None,
                description: None,
                mtime: 0,
                indexed_at: "now".into(),
                frontmatter: serde_json::json!({}),
            },
            DocumentSummary {
                file_path: "hub.md".into(),
                title: None,
                description: None,
                mtime: 0,
                indexed_at: "now".into(),
                frontmatter: serde_json::json!({}),
            },
            DocumentSummary {
                file_path: "leaf_a.md".into(),
                title: None,
                description: None,
                mtime: 0,
                indexed_at: "now".into(),
                frontmatter: serde_json::json!({}),
            },
        ];
        let links = vec![
            (
                "hub.md".to_string(),
                "leaf_a.md".to_string(),
                "markdown".to_string(),
                None,
            ),
            (
                "hub.md".to_string(),
                "leaf_b.md".to_string(),
                "markdown".to_string(),
                None,
            ),
        ];

        let resp = build_graph_response(&summaries, &links, 2);
        assert_eq!(resp.total_nodes, 4, "total_nodes reports the real count");
        assert!(resp.nodes_truncated);
        assert_eq!(resp.nodes.len(), 2);

        let ids: std::collections::HashSet<&str> =
            resp.nodes.iter().map(|n| n.data.id.as_str()).collect();
        assert!(
            ids.contains("hub.md"),
            "the highest-degree node must survive"
        );
        assert!(
            ids.contains("leaf_a.md"),
            "leaf_a.md (degree 1) beats leaf_b.md (also degree 1) on the path tiebreak: {ids:?}"
        );
        assert!(
            !ids.contains("z_lonely.md"),
            "degree-0 node must be dropped first"
        );
        assert!(
            !ids.contains("leaf_b.md"),
            "losing tiebreak node must be dropped"
        );

        // The edge to the dropped leaf_b.md must not survive either — an edge
        // naming a node outside the capped set is exactly as broken as one
        // naming a node that was never indexed.
        assert_eq!(resp.edges.len(), 1);
        assert_eq!(resp.edges[0].data.target, "leaf_a.md");
    }

    #[test]
    fn build_graph_response_under_the_limit_is_untruncated() {
        let summaries = vec![DocumentSummary {
            file_path: "only.md".into(),
            title: None,
            description: None,
            mtime: 0,
            indexed_at: "now".into(),
            frontmatter: serde_json::json!({}),
        }];
        let resp = build_graph_response(&summaries, &[], 100);
        assert_eq!(resp.nodes.len(), 1);
        assert_eq!(resp.total_nodes, 1);
        assert!(!resp.nodes_truncated);
    }

    #[test]
    fn build_graph_response_gives_distinct_ids_when_a_pair_has_both_edge_kinds() {
        // A linked pair of docs that also happen to be each other's nearest
        // semantic neighbor produces a markdown link AND a semantic link over
        // the exact same (source, target) pair. Edge ids must stay distinct
        // or downstream Cytoscape.js construction throws on the duplicate id.
        let summaries = vec![
            DocumentSummary {
                file_path: "a.md".into(),
                title: Some("A".into()),
                description: None,
                mtime: 1,
                indexed_at: "now".into(),
                frontmatter: serde_json::json!({}),
            },
            DocumentSummary {
                file_path: "b.md".into(),
                title: Some("B".into()),
                description: None,
                mtime: 2,
                indexed_at: "now".into(),
                frontmatter: serde_json::json!({}),
            },
        ];
        let links = vec![
            (
                "a.md".to_string(),
                "b.md".to_string(),
                "markdown".to_string(),
                None,
            ),
            (
                "a.md".to_string(),
                "b.md".to_string(),
                "semantic".to_string(),
                Some(0.95),
            ),
        ];

        let resp = build_graph_response(&summaries, &links, DEFAULT_GRAPH_NODE_LIMIT);
        assert_eq!(resp.edges.len(), 2);
        let ids: std::collections::HashSet<&str> =
            resp.edges.iter().map(|e| e.data.id.as_str()).collect();
        assert_eq!(ids.len(), 2, "edge ids must be unique: {:?}", ids);
        assert!(ids.contains("a.md__b.md__markdown"));
        assert!(ids.contains("a.md__b.md__semantic"));
    }

    #[test]
    fn build_graph_response_degrades_non_object_frontmatter() {
        let summaries = vec![DocumentSummary {
            file_path: "weird.md".into(),
            title: None,
            description: None,
            mtime: 0,
            indexed_at: "now".into(),
            frontmatter: serde_json::Value::Null,
        }];
        let resp = build_graph_response(&summaries, &[], DEFAULT_GRAPH_NODE_LIMIT);
        assert_eq!(resp.nodes.len(), 1);
        assert_eq!(resp.nodes[0].data.r#type, None);
        assert_eq!(resp.nodes[0].data.tags, Vec::<String>::new());
        assert_eq!(resp.nodes[0].data.domain, "");
    }

    // ------------------------------------------------------------------
    // run_search (generic core, mocked)
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn run_search_happy_path_maps_payload_into_api_shape() {
        let mut payload = HashMap::new();
        payload.insert(
            "file_path".to_string(),
            serde_json::json!("/data/food/a.md"),
        );
        // Frontmatter under `fm`, as `ingest::upsert_pending` writes it (#350).
        payload.insert("fm".to_string(), serde_json::json!({"title": "A Doc"}));
        payload.insert("text".to_string(), serde_json::json!("chunk text"));
        payload.insert("line_start".to_string(), serde_json::json!(1));
        payload.insert("line_end".to_string(), serde_json::json!(10));
        let result = SearchResult {
            score: 0.9,
            pre_rerank_score: None,
            dense_score: None,
            sparse_score: None,
            phrase_score: None,
            payload,
        };

        let embed = MockEmbedder(vec![0.1, 0.2]);
        let store = MockStore(vec![result]);
        let data_path = Path::new("/data");
        let include = make_md_globset();
        let deps = RetrievalDeps {
            embed_client: &embed,
            qdrant: &store,
            collection: "test",
            data_path,
            include_patterns: &include,
            reranker: None,
        };
        let filters = SearchFilters::default();

        let results = run_search(&deps, "query", &filters, &default_opts())
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].file_path, "food/a.md");
        assert_eq!(results[0].title, "A Doc");
        assert_eq!(results[0].text, "chunk text");
        assert_eq!(results[0].line_start, Some(1));
        assert_eq!(results[0].line_end, Some(10));
        assert_eq!(results[0].score, 0.9);
    }

    #[tokio::test]
    async fn run_search_maps_missing_payload_fields_to_fallbacks() {
        let result = SearchResult {
            score: 0.5,
            pre_rerank_score: None,
            dense_score: None,
            sparse_score: None,
            phrase_score: None,
            payload: HashMap::new(),
        };
        let embed = MockEmbedder(vec![0.1]);
        let store = MockStore(vec![result]);
        let data_path = Path::new("/data");
        let include = make_md_globset();
        let deps = RetrievalDeps {
            embed_client: &embed,
            qdrant: &store,
            collection: "test",
            data_path,
            include_patterns: &include,
            reranker: None,
        };
        let filters = SearchFilters::default();

        let results = run_search(&deps, "query", &filters, &default_opts())
            .await
            .unwrap();
        assert_eq!(results[0].title, "(untitled)");
        assert_eq!(results[0].text, "");
        assert_eq!(results[0].line_start, None);
    }

    #[test]
    fn api_search_result_omits_heading_path_when_the_payload_has_none() {
        let mut result = SearchResult {
            score: 0.5,
            pre_rerank_score: None,
            dense_score: None,
            sparse_score: None,
            phrase_score: None,
            payload: HashMap::new(),
        };
        let bare = serde_json::to_value(to_api_result(&result, Path::new("/data"))).unwrap();
        assert!(
            bare.get("heading_path").is_none(),
            "no heading_path key (not even null) without heading metadata: {bare}"
        );

        result.payload.insert(
            crate::qdrant::HEADING_PATH_KEY.to_string(),
            serde_json::json!(["Guide"]),
        );
        let with_path = serde_json::to_value(to_api_result(&result, Path::new("/data"))).unwrap();
        assert_eq!(with_path["heading_path"], serde_json::json!(["Guide"]));
    }

    // ------------------------------------------------------------------
    // get_doc error mapping (pure)
    // ------------------------------------------------------------------

    #[test]
    fn get_doc_error_response_maps_every_variant() {
        let (status, _) = get_doc_error_response(&retrieval::GetDocumentError::Outside, "x");
        assert_eq!(status, StatusCode::FORBIDDEN);

        let (status, _) = get_doc_error_response(&retrieval::GetDocumentError::NotPermitted, "x");
        assert_eq!(status, StatusCode::FORBIDDEN);

        let (status, body) = get_doc_error_response(
            &retrieval::GetDocumentError::NotFound {
                suggestions: vec!["a.md".into()],
            },
            "x",
        );
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body["suggestions"][0], "a.md");

        let (status, body) = get_doc_error_response(
            &retrieval::GetDocumentError::Ambiguous {
                matches: vec!["a.md".into(), "b/a.md".into()],
            },
            "a.md",
        );
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body["matches"].as_array().unwrap().len(), 2);

        let (status, body) =
            get_doc_error_response(&retrieval::GetDocumentError::Io("boom".into()), "x");
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"], "boom");
    }

    // ------------------------------------------------------------------
    // normalize_ui_path (pure)
    // ------------------------------------------------------------------

    #[test]
    fn normalize_ui_path_rejects_parent_dir_traversal() {
        assert!(normalize_ui_path("../etc/passwd").is_err());
        assert!(normalize_ui_path("food/../../etc").is_err());
    }

    #[test]
    fn normalize_ui_path_accepts_plain_relative_paths() {
        assert_eq!(
            normalize_ui_path("food/recipes").unwrap(),
            PathBuf::from("food/recipes")
        );
        assert_eq!(normalize_ui_path("").unwrap(), PathBuf::new());
        assert_eq!(normalize_ui_path("/food/").unwrap(), PathBuf::from("food"));
    }

    // ------------------------------------------------------------------
    // GET /api/history (#185)
    // ------------------------------------------------------------------

    /// Commit `rel_path` with `content`, using a message carrying the exact
    /// provenance-trailer shape `write::build_commit_message` produces —
    /// mirrors `git.rs`'s own `commit_tool_authored` test helper.
    fn history_commit_tool_authored(work: &tempfile::TempDir, rel_path: &str, content: &str) {
        let abs = work.path().join(rel_path);
        if let Some(parent) = abs.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&abs, content).unwrap();
        let message =
            format!("docs: update {rel_path}\n\nTool: mcp-md-wiki\nOperation: write_document");
        std::process::Command::new("git")
            .args(["add", rel_path])
            .current_dir(work.path())
            .output()
            .unwrap();
        std::process::Command::new("git")
            .args([
                "-c",
                "user.email=bot@localhost",
                "-c",
                "user.name=Bot",
                "commit",
                "-m",
                &message,
            ])
            .current_dir(work.path())
            .output()
            .unwrap();
    }

    #[tokio::test]
    async fn history_handler_not_a_git_repo_returns_available_false() {
        let dir = tempfile::tempdir().unwrap();
        let app = ui_router(test_state(&dir.path().canonicalize().unwrap()));
        let req = Request::builder()
            .uri("/api/history")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["available"], false);
        assert_eq!(body["commits"], serde_json::json!([]));
    }

    #[tokio::test]
    async fn history_handler_lists_recent_commits_with_provenance() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        history_commit_tool_authored(&work, "docs/a.md", "# A");

        let app = ui_router(test_state(&work.path().canonicalize().unwrap()));
        let req = Request::builder()
            .uri("/api/history")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["available"], true);
        let commits = body["commits"].as_array().unwrap();
        // README.md's seed commit (hand-authored, from create_bare_repo) plus
        // the tool-authored one just made above.
        assert_eq!(commits.len(), 2);
        assert_eq!(commits[0]["tool"], "mcp-md-wiki");
        assert_eq!(commits[0]["operation"], "write_document");
        assert_eq!(commits[0]["tool_authored"], true);
        assert_eq!(commits[1]["tool_authored"], false);
    }

    #[tokio::test]
    async fn history_handler_scopes_to_one_document() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        history_commit_tool_authored(&work, "docs/a.md", "# A");
        history_commit_tool_authored(&work, "docs/b.md", "# B");

        let app = ui_router(test_state(&work.path().canonicalize().unwrap()));
        let req = Request::builder()
            .uri("/api/history?path=docs/a.md")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["path"], "docs/a.md");
        let commits = body["commits"].as_array().unwrap();
        assert_eq!(commits.len(), 1, "only the commit touching docs/a.md");
    }

    #[tokio::test]
    async fn history_handler_diff_mode_returns_the_commit_patch() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        history_commit_tool_authored(&work, "docs/a.md", "# A content\n");

        let state = test_state(&work.path().canonicalize().unwrap());
        let (commits, _) = git::document_history(
            &work.path().canonicalize().unwrap().to_string_lossy(),
            "docs/a.md",
            10,
        )
        .await
        .unwrap();
        let sha = commits[0].sha.clone();

        let app = ui_router(state);
        let req = Request::builder()
            .uri(format!("/api/history?path=docs/a.md&commit={sha}"))
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["available"], true);
        assert_eq!(body["path"], "docs/a.md");
        assert!(
            body["diff"].as_str().unwrap().contains("A content"),
            "diff should show the added content: {body}"
        );
    }

    #[tokio::test]
    async fn history_handler_diff_mode_unknown_revision_is_a_400_naming_it() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        history_commit_tool_authored(&work, "docs/a.md", "# A content\n");
        let state = test_state(&work.path().canonicalize().unwrap());

        for rev in [
            "0123456789abcdef0123456789abcdef01234567",
            "not-a-rev",
            "--foo",
        ] {
            let app = ui_router(state.clone());
            let req = Request::builder()
                .uri(format!("/api/history?path=docs/a.md&commit={rev}"))
                .body(Body::empty())
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "rev {rev}");
            let body = body_json(resp).await;
            assert_eq!(body["error"], format!("unknown revision '{rev}'"));
        }
    }

    #[tokio::test]
    async fn history_handler_diff_mode_requires_path() {
        let dir = tempfile::tempdir().unwrap();
        let app = ui_router(test_state(&dir.path().canonicalize().unwrap()));
        let req = Request::builder()
            .uri("/api/history?commit=deadbeef")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn changes_handler_lists_net_changes_and_rejects_bad_input() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        history_commit_tool_authored(&work, "docs/a.md", "# A content\n");
        let state = test_state(&work.path().canonicalize().unwrap());
        let app = ui_router(state);

        let req = Request::builder()
            .uri("/api/changes?since=2000-01-01")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["changes"][0]["path"], "docs/a.md");
        assert_eq!(body["changes"][0]["status"], "added");
        assert!(body["head"].as_str().is_some());
        assert!(
            body["changes"][0]["commit"].as_str().is_some(),
            "the REST route keeps each change's commit: {body}"
        );

        let long = "a".repeat(retrieval::MAX_CHANGES_PARAM_LEN + 1);
        for uri in [
            format!("/api/changes?since={long}"),
            format!("/api/changes?cursor={long}"),
            format!("/api/changes?since=2000-01-01&path_prefix={long}"),
        ] {
            let req = Request::builder().uri(&uri).body(Body::empty()).unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{}", &uri[..40]);
        }

        for uri in [
            "/api/changes?since=0123456789abcdef0123456789abcdef01234567",
            "/api/changes?since=not-a-rev",
            "/api/changes",
            "/api/changes?cursor=garbage",
        ] {
            let req = Request::builder().uri(uri).body(Body::empty()).unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{uri}");
        }
    }

    // ------------------------------------------------------------------
    // Router-level (oneshot) tests
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn index_route_serves_html() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(&dir.path().canonicalize().unwrap());
        let app = ui_router(state);
        let req = Request::builder().uri("/").body(Body::empty()).unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap();
        assert!(ct.starts_with("text/html"), "{ct}");
    }

    #[tokio::test]
    async fn asset_routes_serve_with_correct_content_type() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        for (path, expected_ct) in [
            ("/assets/viz.css", "text/css"),
            ("/assets/viz.js", "application/javascript"),
            ("/assets/cytoscape.min.js", "application/javascript"),
            ("/assets/layout-base.js", "application/javascript"),
            ("/assets/cose-base.js", "application/javascript"),
            ("/assets/cytoscape-fcose.js", "application/javascript"),
            ("/assets/marked.min.js", "application/javascript"),
            ("/assets/dompurify.min.js", "application/javascript"),
            ("/assets/edit.js", "application/javascript"),
        ] {
            let app = ui_router(test_state(&canonical));
            let req = Request::builder().uri(path).body(Body::empty()).unwrap();
            let resp = app.oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{path}");
            let ct = resp
                .headers()
                .get(header::CONTENT_TYPE)
                .unwrap()
                .to_str()
                .unwrap();
            assert!(ct.starts_with(expected_ct), "{path}: {ct}");
        }
    }

    #[tokio::test]
    async fn graph_handler_empty_db_returns_empty_arrays() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        StateDb::new(&canonical.join("state.db")).await.unwrap();

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .uri("/api/graph")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(json["nodes"], serde_json::json!([]));
        assert_eq!(json["edges"], serde_json::json!([]));
        assert_eq!(json["types"], serde_json::json!([]));
        assert_eq!(json["palette"], serde_json::json!({}));
        assert_eq!(json["total_nodes"], serde_json::json!(0));
        assert_eq!(json["nodes_truncated"], serde_json::json!(false));
    }

    /// `GET <uri>` against a router over `canonical`, returning status + JSON.
    async fn get_json(canonical: &Path, uri: &str) -> (StatusCode, serde_json::Value) {
        let app = ui_router(test_state(canonical));
        let req = Request::builder().uri(uri).body(Body::empty()).unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let status = resp.status();
        (status, body_json(resp).await)
    }

    async fn seed_typed_docs(canonical: &Path) {
        let db = StateDb::new(&canonical.join("state.db")).await.unwrap();
        for (path, title, ty) in [
            ("notes/a.md", "Doc A", "guide"),
            ("notes/b.md", "Doc B", "guide"),
            ("other/c.md", "Doc C", "reference"),
        ] {
            let fm: HashMap<String, serde_json::Value> = [
                ("title".to_string(), serde_json::json!(title)),
                ("type".to_string(), serde_json::json!(ty)),
            ]
            .into_iter()
            .collect();
            db.upsert_document_metadata(path, &fm, 100, path, 1)
                .await
                .unwrap();
        }
    }

    #[tokio::test]
    async fn enumerate_lists_exact_matches_with_paging() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        seed_typed_docs(&canonical).await;

        let (status, json) = get_json(
            &canonical,
            "/api/enumerate?filters=%7B%22type%22%3A%22guide%22%7D",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["total"], 2);
        assert_eq!(json["has_more"], false);
        assert!(json.get("returned").is_none());
        let docs = json["documents"].as_array().unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0]["file_path"], "notes/a.md");
        assert_eq!(docs[0]["title"], "Doc A");
        assert_eq!(docs[0]["frontmatter"]["type"], "guide");

        let (_, page) = get_json(&canonical, "/api/enumerate?limit=1&offset=0").await;
        assert_eq!(page["total"], 3);
        assert_eq!(page["has_more"], true);
        assert_eq!(page["documents"].as_array().unwrap().len(), 1);

        let (_, scoped) = get_json(&canonical, "/api/enumerate?path_prefix=other/").await;
        assert_eq!(scoped["total"], 1);
        assert_eq!(scoped["documents"][0]["file_path"], "other/c.md");
    }

    #[tokio::test]
    async fn enumerate_applies_a_correlated_list_filter() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let db = StateDb::new(&canonical.join("state.db")).await.unwrap();
        for (path, npcs) in [
            (
                "split.md",
                serde_json::json!([{ "role": "guard", "level": 1 }, { "role": "cook", "level": 5 }]),
            ),
            (
                "same.md",
                serde_json::json!([{ "role": "cook", "level": 2 }, { "role": "guard", "level": 5 }]),
            ),
        ] {
            let fm: HashMap<String, serde_json::Value> =
                [("npcs".to_string(), npcs)].into_iter().collect();
            db.upsert_document_metadata(path, &fm, 100, path, 1)
                .await
                .unwrap();
        }

        // {"npcs[]": {"role": "guard", "level": {"gte": 3}}}
        let (status, json) = get_json(
            &canonical,
            "/api/enumerate?filters=%7B%22npcs%5B%5D%22%3A%7B%22role%22%3A%22guard%22%2C\
             %22level%22%3A%7B%22gte%22%3A3%7D%7D%7D",
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{json}");
        assert_eq!(json["total"], 1, "{json}");
        assert_eq!(json["documents"][0]["file_path"], "same.md");
    }

    #[tokio::test]
    async fn enumerate_refuses_bad_filters_with_a_4xx() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        seed_typed_docs(&canonical).await;

        for uri in [
            "/api/enumerate?filters=not-json",
            "/api/enumerate?filters=%5B1%5D",
            "/api/enumerate?filters=%7B%22type%22%3A%7B%22bogus%22%3A1%7D%7D",
        ] {
            let (status, json) = get_json(&canonical, uri).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {json}");
            assert!(json["error"].is_string(), "{uri}: {json}");
        }

        // The MCP tool's vocabulary refusal, with its structured data.
        let (status, json) = get_json(
            &canonical,
            "/api/enumerate?filters=%7B%22nonesuch%22%3A%22x%22%7D",
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            json["error"]
                .as_str()
                .unwrap()
                .contains("unknown filter field")
        );
        assert!(json["filterable_fields"].is_array());
    }

    #[tokio::test]
    async fn search_rejects_what_the_mcp_tool_rejects_before_any_retrieval() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        seed_typed_docs(&canonical).await;

        for uri in [
            "/api/search?q=x&granularity=bogus",
            // `chunking.heading_metadata` is off in the test config.
            "/api/search?q=x&granularity=section",
            "/api/search?q=x&heading_prefix=Intro",
            "/api/search?q=x&filters=nope",
            "/api/search?q=x&granularity=document&filters=%7B%22nonesuch%22%3A%22x%22%7D",
            "/api/search?q=x&filters=%7B%22nonesuch%22%3A%22x%22%7D",
        ] {
            let (status, json) = get_json(&canonical, uri).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {json}");
            assert!(json["error"].is_string(), "{uri}: {json}");
        }
    }

    #[test]
    fn api_search_result_always_states_text_truncated() {
        let result = SearchResult {
            score: 0.5,
            payload: HashMap::new(),
            dense_score: None,
            sparse_score: None,
            phrase_score: None,
            pre_rerank_score: None,
        };
        let row = serde_json::to_value(to_api_result(&result, Path::new("/data"))).unwrap();
        assert_eq!(row["text_truncated"], false);
    }

    #[tokio::test]
    async fn graph_handler_drops_dangling_edges_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let db = StateDb::new(&canonical.join("state.db")).await.unwrap();

        let fm_a: HashMap<String, serde_json::Value> = [
            ("title".to_string(), serde_json::json!("Doc A")),
            ("type".to_string(), serde_json::json!("guide")),
        ]
        .into_iter()
        .collect();
        db.upsert_document_metadata("a.md", &fm_a, 100, "ha", 1)
            .await
            .unwrap();

        let fm_b: HashMap<String, serde_json::Value> =
            [("type".to_string(), serde_json::json!("reference"))]
                .into_iter()
                .collect();
        db.upsert_document_metadata("b.md", &fm_b, 200, "hb", 1)
            .await
            .unwrap();

        db.replace_links("a.md", "markdown", &[("b.md".to_string(), None)])
            .await
            .unwrap();
        db.replace_links("a.md", "semantic", &[("missing.md".to_string(), Some(0.9))])
            .await
            .unwrap();

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .uri("/api/graph")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;

        assert_eq!(json["nodes"].as_array().unwrap().len(), 2);
        assert_eq!(json["total_nodes"], serde_json::json!(2));
        assert_eq!(json["nodes_truncated"], serde_json::json!(false));
        let edges = json["edges"].as_array().unwrap();
        assert_eq!(
            edges.len(),
            1,
            "the semantic edge to a nonexistent node must be dropped: {edges:?}"
        );
        assert_eq!(edges[0]["data"]["kind"], "markdown");
        assert_eq!(edges[0]["data"]["target"], "b.md");

        let types: Vec<&str> = json["types"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(types, vec!["guide", "reference"]);
        assert!(json["palette"]["guide"].as_str().unwrap().starts_with('#'));
    }

    #[tokio::test]
    async fn graph_handler_degrades_malformed_frontmatter_without_500() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let db = StateDb::new(&canonical.join("state.db")).await.unwrap();
        sqlx::query(
            "INSERT INTO documents
                (file_path, title, description, frontmatter, mtime, content_hash, chunk_count, indexed_at)
             VALUES ('bad.md', NULL, NULL, 'not valid json{{', 0, 'h', 0, datetime('now'))",
        )
        .execute(db.pool_for_test())
        .await
        .unwrap();

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .uri("/api/graph")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        let nodes = json["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0]["data"]["id"], "bad.md");
        assert_eq!(nodes[0]["data"]["type"], serde_json::Value::Null);
    }

    #[tokio::test]
    async fn search_handler_rejects_missing_query() {
        let dir = tempfile::tempdir().unwrap();
        let app = ui_router(test_state(&dir.path().canonicalize().unwrap()));
        let req = Request::builder()
            .uri("/api/search")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn search_handler_rejects_blank_query() {
        let dir = tempfile::tempdir().unwrap();
        let app = ui_router(test_state(&dir.path().canonicalize().unwrap()));
        let req = Request::builder()
            .uri("/api/search?q=%20%20")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn get_doc_handler_returns_content_and_hash() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(canonical.join("a.md"), "---\ntitle: A\n---\nbody").unwrap();

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .uri("/api/doc/a.md")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(json["path"], "a.md");
        assert!(json["content"].as_str().unwrap().contains("body"));
        assert!(!json["version"].as_str().unwrap().is_empty());
    }

    /// `?start_line=1` against a 0-byte document must succeed (#298, regression
    /// from #290): it is the exact request the UI's viewer and editor send for
    /// every document, including one with nothing in it yet.
    #[tokio::test]
    async fn get_doc_handler_serves_start_line_1_against_an_empty_document() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(canonical.join("empty.md"), "").unwrap();

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .uri("/api/doc/empty.md?start_line=1")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(json["content"], "");
        assert_eq!(json["total_lines"], 0);
        assert!(json.get("partial").is_none(), "{json}");
    }

    /// Numbered lines so a failed assertion names the line it actually got.
    const RANGE_DOC: &str = "l1\nl2\nl3\nl4\nl5\n";

    /// `GET /api/doc/range_doc.md` with an optional query string, decoded.
    async fn get_doc_range(canonical: &Path, query: &str) -> (StatusCode, serde_json::Value) {
        std::fs::write(canonical.join("range_doc.md"), RANGE_DOC).unwrap();
        let app = ui_router(test_state(canonical));
        let req = Request::builder()
            .uri(format!("/api/doc/range_doc.md{query}"))
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let status = resp.status();
        (status, body_json(resp).await)
    }

    #[tokio::test]
    async fn get_doc_handler_without_a_range_serves_the_whole_document() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_range(&canonical, "").await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["content"], RANGE_DOC);
        assert_eq!(json["total_lines"], 5);
        assert!(
            json.get("partial").is_none() && json.get("truncated").is_none(),
            "the UI's unranged fetch reads a full document as one: {json}"
        );
    }

    #[tokio::test]
    async fn get_doc_handler_serves_an_inclusive_line_range() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_range(&canonical, "?start_line=2&end_line=4").await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["content"], "l2\nl3\nl4\n");
        assert_eq!(json["start_line"], 2);
        assert_eq!(json["end_line"], 4);
        assert_eq!(json["total_lines"], 5);
        assert_eq!(json["partial"], true);
    }

    #[tokio::test]
    async fn get_doc_handler_accepts_each_bound_alone_and_clamps_the_end() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (_, from_start) = get_doc_range(&canonical, "?start_line=4").await;
        assert_eq!(from_start["content"], "l4\nl5\n");

        let (_, to_end) = get_doc_range(&canonical, "?end_line=2").await;
        assert_eq!(to_end["content"], "l1\nl2\n");

        let (status, clamped) = get_doc_range(&canonical, "?start_line=4&end_line=900").await;
        assert_eq!(
            status,
            StatusCode::OK,
            "an end past EOF is clamped, not an error"
        );
        assert_eq!(clamped["end_line"], 5);
    }

    #[tokio::test]
    async fn get_doc_handler_versions_the_whole_document_even_for_a_partial_read() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (_, full) = get_doc_range(&canonical, "").await;
        let (_, partial) = get_doc_range(&canonical, "?start_line=2&end_line=3").await;

        assert!(full["version"].is_string(), "{full}");
        assert_eq!(
            partial["version"], full["version"],
            "version is the editor's expected_version: it must describe the file on \
             disk, not the slice served"
        );
    }

    #[tokio::test]
    async fn get_doc_handler_rejects_a_bad_range_with_400() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        for query in [
            "?start_line=0",
            "?start_line=4&end_line=2",
            "?start_line=99",
        ] {
            let (status, json) = get_doc_range(&canonical, query).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{query} should be a 400, got {json}"
            );
            assert!(!json["error"].as_str().unwrap().is_empty(), "{query}");
        }
    }

    #[tokio::test]
    async fn get_doc_handler_rejects_a_non_numeric_range() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(canonical.join("range_doc.md"), RANGE_DOC).unwrap();

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .uri("/api/doc/range_doc.md?start_line=two")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        // Axum's own `Query` rejection, which answers in plain text rather than the
        // JSON envelope the handler uses — the same thing `/api/search?limit=abc`
        // has always done, so the body is deliberately not asserted here.
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // #286: pin `axum::extract::Query`'s rejection behavior for
    // `DocQueryParams`, unchanged from before #286 — an empty value fails to
    // parse (rather than being treated as "omitted"), and a duplicate key is
    // rejected outright (rather than keeping the last one). A query extractor
    // with different semantics would silently change both.

    #[tokio::test]
    async fn get_doc_handler_rejects_an_empty_start_line_value() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(canonical.join("range_doc.md"), RANGE_DOC).unwrap();

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .uri("/api/doc/range_doc.md?start_line=")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "an empty start_line value must fail to parse, not be treated as absent"
        );
    }

    #[tokio::test]
    async fn get_doc_handler_rejects_a_duplicate_start_line_key() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(canonical.join("range_doc.md"), RANGE_DOC).unwrap();

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .uri("/api/doc/range_doc.md?start_line=1&start_line=5")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn get_doc_handler_rejects_an_empty_heading_path_query_value() {
        // `?heading_path=` (present with no value) must give the same
        // "empty or blank segment" validation error a caller gets over MCP
        // for `heading_path: [""]`, not a bare NotFound.
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_section(&canonical, 16000, "?heading_path=").await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            json["error"].as_str().unwrap().contains("heading_path"),
            "expected an error naming heading_path, got: {json}"
        );
    }

    #[tokio::test]
    async fn get_doc_handler_not_found_reports_suggestions() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(canonical.join("alpha.md"), "content").unwrap();
        let db = StateDb::new(&canonical.join("state.db")).await.unwrap();
        // The fuzzy fallback reads `all_paths()`, backed by the `documents` metadata
        // table — not `indexed_files` bookkeeping — so seed via
        // `upsert_document_metadata`, not `upsert`.
        db.upsert_document_metadata("alpha.md", &HashMap::new(), 1, "h", 1)
            .await
            .unwrap();

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .uri("/api/doc/alfa.md")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let json = body_json(resp).await;
        assert!(
            json["suggestions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s == "alpha.md"),
            "{json}"
        );
    }

    // ------------------------------------------------------------------
    // /api/doc section/outline modes (#286) — parity with the MCP
    // `get_document` tool's equivalent tests in mcp/.
    // ------------------------------------------------------------------

    const SECTION_DOC: &str = "# Guide\n\n## Alpha\n\nAlpha body.\n\n### Alpha Sub\n\nAlpha sub body.\n\n## Beta\n\nBeta body.\n";

    fn test_state_with_section_max_bytes(
        canonical_data_path: &Path,
        section_max_bytes: usize,
    ) -> UiState {
        let mut config = (*test_config(canonical_data_path)).clone();
        config.search.section_max_bytes = section_max_bytes;
        let config = Arc::new(config);
        UiState::new(
            crate::config::shared_config(Arc::clone(&config)),
            Arc::new(QdrantStore::new(&config.qdrant).expect("client construction is lazy")),
            Arc::new(EmbedClient::new(&config.embedding)),
            config.qdrant.collection.clone(),
            canonical_data_path.to_path_buf(),
            &["**/*.md".to_string()],
            None,
            test_schema_cache(&config),
            Arc::new(tokio::sync::OnceCell::new()),
            Arc::new(crate::reindex::ReindexQueue::new()),
        )
    }

    /// `GET /api/doc/section_doc.md` with a raw query string, decoded.
    async fn get_doc_section(
        canonical: &Path,
        section_max_bytes: usize,
        query: &str,
    ) -> (StatusCode, serde_json::Value) {
        std::fs::write(canonical.join("section_doc.md"), SECTION_DOC).unwrap();
        let app = ui_router(test_state_with_section_max_bytes(
            canonical,
            section_max_bytes,
        ));
        let req = Request::builder()
            .uri(format!("/api/doc/section_doc.md{query}"))
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let status = resp.status();
        (status, body_json(resp).await)
    }

    #[tokio::test]
    async fn get_doc_handler_rejects_mutually_exclusive_params() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        // A query string can't express "heading_path given but *zero*
        // elements" the way an MCP caller can send `heading_path: []` — any
        // occurrence of the key produces at least one (possibly empty-string)
        // element. That empty-string-element case (`?heading_path=`) is
        // covered separately by `get_doc_handler_rejects_an_empty_heading_path_query_value`,
        // since the blank-segment check does make it reachable here.
        for query in [
            "?start_line=1&line=3",
            "?end_line=2&outline=true",
            "?line=3&heading_path=Alpha",
            "?line=3&heading_path=Alpha&outline=true",
            "?levels_up=1",
            "?levels_up=1&outline=true",
        ] {
            let (status, json) = get_doc_section(&canonical, 16000, query).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{query} should be a 400, got {json}"
            );
            assert!(!json["error"].as_str().unwrap().is_empty(), "{query}");
        }
    }

    #[tokio::test]
    async fn get_doc_handler_section_by_line_matches_the_mcp_tool_shape() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_section(&canonical, 16000, "?line=7").await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            json["section"]["heading_path"],
            serde_json::json!(["Guide", "Alpha", "Alpha Sub"])
        );
        assert_eq!(json["section"]["level"], 3);
        assert!(json.get("outline_only").is_none(), "{json}");
        assert!(
            json["content"]
                .as_str()
                .unwrap()
                .contains("Alpha sub body.")
        );
    }

    #[tokio::test]
    async fn get_doc_handler_section_by_repeated_heading_path_query_params() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        // Two repeated `heading_path` occurrences — the case plain
        // `axum::extract::Query` cannot deserialize into a Vec.
        let (status, json) = get_doc_section(
            &canonical,
            16000,
            "?heading_path=Alpha&heading_path=Alpha+Sub",
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            json["section"]["heading_path"],
            serde_json::json!(["Guide", "Alpha", "Alpha Sub"])
        );
        assert!(
            json["content"]
                .as_str()
                .unwrap()
                .contains("Alpha sub body.")
        );
    }

    #[tokio::test]
    async fn get_doc_handler_section_levels_up_climbs_to_the_ancestor() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) =
            get_doc_section(&canonical, 16000, "?heading_path=Alpha+Sub&levels_up=1").await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            json["section"]["heading_path"],
            serde_json::json!(["Guide", "Alpha"])
        );
    }

    #[tokio::test]
    async fn get_doc_handler_section_not_found_reports_a_hint() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_section(&canonical, 16000, "?heading_path=Nonexistent").await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["hint"], serde_json::json!(["Guide"]));
        assert_eq!(
            json["candidates"],
            serde_json::json!([]),
            "nothing plausibly matches 'Nonexistent'"
        );
        assert!(!json["error"].as_str().unwrap().is_empty());
    }

    #[tokio::test]
    async fn get_doc_handler_section_subsequence_matches_a_skipped_middle_segment() {
        // "Guide" > "Alpha" > "Alpha Sub" — ["Guide", "Alpha Sub"] skips
        // "Alpha" in the middle, a shape the suffix tier alone can't resolve
        // (fix #291).
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_section(
            &canonical,
            16000,
            "?heading_path=Guide&heading_path=Alpha+Sub",
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            json["section"]["heading_path"],
            serde_json::json!(["Guide", "Alpha", "Alpha Sub"])
        );
    }

    #[tokio::test]
    async fn get_doc_handler_section_not_found_candidates_use_substring_but_never_resolve() {
        // "Alpha S" is a substring of "Alpha Sub", not an exact segment
        // match at any tier — it must appear as a suggestion, never resolve
        // directly (fix #291).
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_section(&canonical, 16000, "?heading_path=Alpha+S").await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        let candidates = json["candidates"].as_array().unwrap();
        assert_eq!(candidates.len(), 1);
        assert_eq!(
            candidates[0]["heading_path"],
            serde_json::json!(["Guide", "Alpha", "Alpha Sub"])
        );
    }

    #[tokio::test]
    async fn get_doc_handler_section_exceeding_the_cap_falls_back_to_children() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_section(&canonical, 10, "?heading_path=Alpha").await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["outline_only"], true);
        assert!(json.get("content").is_none());
        let outline = json["outline"].as_array().unwrap();
        assert_eq!(outline.len(), 1);
        assert_eq!(
            outline[0]["heading_path"],
            serde_json::json!(["Guide", "Alpha", "Alpha Sub"])
        );
        // The intro — "## Alpha" through "Alpha body." — is surfaced and
        // readable as a plain range, matching the MCP tool.
        assert_eq!(
            json["intro"]["heading_path"],
            serde_json::json!(["Guide", "Alpha"])
        );
        let intro_start = json["intro"]["line_start"].as_u64().unwrap();
        let intro_end = json["intro"]["line_end"].as_u64().unwrap();
        let (status, intro_json) = get_doc_section(
            &canonical,
            10,
            &format!("?start_line={intro_start}&end_line={intro_end}"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(intro_json["content"], "## Alpha\n\nAlpha body.\n\n");
        // A line inside the intro is the same section: same response.
        let (_, by_line) =
            get_doc_section(&canonical, 10, &format!("?line={}", intro_start + 2)).await;
        assert_eq!(by_line, json);
    }

    #[tokio::test]
    async fn get_doc_handler_body_is_the_shared_view_json_plus_the_envelope() {
        // Parity with the MCP tool, structurally: both adapters must emit
        // exactly `retrieval::document_view_json` plus their envelope, so
        // checking each against the shared core pins them to each other
        // (mcp/ has the mirror test).
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let hash = crate::write::document_version(SECTION_DOC.as_bytes());
        for (cap, query, request) in [
            (
                16000,
                "",
                retrieval::parse_document_view_request(None, None, None, None, None, false),
            ),
            // A whole-document read over the cap, which degrades to the
            // document's outline (#290).
            (
                10,
                "",
                retrieval::parse_document_view_request(None, None, None, None, None, false),
            ),
            (
                16000,
                "?start_line=2&end_line=4",
                retrieval::parse_document_view_request(Some(2), Some(4), None, None, None, false),
            ),
            (
                16000,
                "?line=7",
                retrieval::parse_document_view_request(None, None, Some(7), None, None, false),
            ),
            (
                10,
                "?heading_path=Alpha",
                retrieval::parse_document_view_request(
                    None,
                    None,
                    None,
                    Some(vec!["Alpha".into()]),
                    None,
                    false,
                ),
            ),
            (
                10,
                "?heading_path=Beta",
                retrieval::parse_document_view_request(
                    None,
                    None,
                    None,
                    Some(vec!["Beta".into()]),
                    None,
                    false,
                ),
            ),
            (
                16000,
                "?outline=true",
                retrieval::parse_document_view_request(None, None, None, None, None, true),
            ),
            (
                1,
                "?outline=true",
                retrieval::parse_document_view_request(None, None, None, None, None, true),
            ),
            (
                16000,
                "?line=3&outline=true&levels_up=1",
                retrieval::parse_document_view_request(None, None, Some(3), None, Some(1), true),
            ),
        ] {
            let (status, json) = get_doc_section(&canonical, cap, query).await;
            assert_eq!(status, StatusCode::OK, "{query}: {json}");
            let view =
                retrieval::resolve_document_view(SECTION_DOC, &request.unwrap(), cap).unwrap();
            let mut expected = retrieval::document_view_json(&view);
            expected.insert("path".into(), serde_json::json!("section_doc.md"));
            expected.insert("version".into(), serde_json::json!(hash));
            assert_eq!(json, serde_json::Value::Object(expected), "{query}");
        }
    }

    #[tokio::test]
    async fn get_doc_handler_section_exceeding_the_cap_with_no_children_is_truncated() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_section(&canonical, 10, "?heading_path=Beta").await;

        assert_eq!(status, StatusCode::OK);
        assert!(json.get("outline_only").is_none(), "{json}");
        // Nothing smaller to narrow into, so text comes back — bounded by the
        // cap, flagged, and reporting where it stops (#290).
        assert_eq!(json["oversized"], true);
        assert_eq!(json["truncated"], true);
        assert_eq!(json["content"], "## Beta\n\n");
        assert_eq!(json["end_line"], 12);
        assert_eq!(json["partial"], true);
    }

    #[tokio::test]
    async fn get_doc_handler_whole_document_over_the_cap_degrades_to_an_outline() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_section(&canonical, 10, "").await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["outline_only"], true);
        assert!(json.get("content").is_none(), "{json}");
        assert_eq!(json["total_entries"], 4);
        // SECTION_DOC opens on its first heading, so there is no intro (#290).
        assert!(json["intro"].is_null());
    }

    #[tokio::test]
    async fn get_doc_handler_whole_document_over_the_cap_without_headings_is_truncated() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(
            canonical.join("flat.md"),
            "one line\ntwo line\nthree line\n",
        )
        .unwrap();
        let app = ui_router(test_state_with_section_max_bytes(&canonical, 10));
        let req = Request::builder()
            .uri("/api/doc/flat.md")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let status = resp.status();
        let json = body_json(resp).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["truncated"], true);
        assert_eq!(json["content"], "one line\n");
        assert_eq!(json["end_line"], 1);
        assert_eq!(json["total_lines"], 3);
        assert_eq!(json["partial"], true);
    }

    #[tokio::test]
    async fn get_doc_handler_whole_document_within_the_cap_is_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_section(&canonical, 16000, "").await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["content"], SECTION_DOC);
        assert!(json.get("partial").is_none(), "{json}");
        assert!(json.get("truncated").is_none(), "{json}");
        assert!(json.get("outline_only").is_none(), "{json}");
    }

    #[tokio::test]
    async fn get_doc_handler_explicit_range_over_the_cap_is_served_whole() {
        // The caller named the bounds, so the cap does not apply (#290).
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        // `?start_line=1` is what the web UI sends for a document it means to
        // display or edit in full — a save posts the whole body back, so a
        // capped read there would truncate the file on disk.
        for query in ["?start_line=1", "?start_line=1&end_line=13"] {
            let (status, json) = get_doc_section(&canonical, 10, query).await;
            assert_eq!(status, StatusCode::OK, "{query}");
            assert_eq!(json["content"], SECTION_DOC, "{query}");
            assert!(json.get("truncated").is_none(), "{query}: {json}");
        }
    }

    #[tokio::test]
    async fn get_doc_handler_outline_mode_returns_no_content() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (status, json) = get_doc_section(&canonical, 16000, "?outline=true").await;

        assert_eq!(status, StatusCode::OK);
        assert!(json.get("content").is_none());
        let outline = json["outline"].as_array().unwrap();
        assert_eq!(outline.len(), 4);
        assert_eq!(outline[0]["heading_path"], serde_json::json!(["Guide"]));
        assert!(json.get("total_entries").is_none(), "{json}");
        assert!(json.get("truncated").is_none(), "{json}");
    }

    #[tokio::test]
    async fn get_doc_handler_section_duplicate_exact_heading_path_is_ambiguous() {
        // Two sections with the identical heading_path must
        // not silently resolve to the first one over the web API either.
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(
            canonical.join("dup.md"),
            "# S\n## Fireball\na\n## Fireball\nb\n",
        )
        .unwrap();
        let app = ui_router(test_state_with_section_max_bytes(&canonical, 16000));
        let req = Request::builder()
            .uri("/api/doc/dup.md?heading_path=Fireball")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let status = resp.status();
        let json = body_json(resp).await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        let candidates = json["candidates"].as_array().unwrap();
        assert_eq!(candidates.len(), 2);
    }

    #[tokio::test]
    async fn get_doc_handler_section_version_matches_range_mode() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();

        let (_, whole) = get_doc_section(&canonical, 16000, "").await;
        let (_, section) = get_doc_section(&canonical, 16000, "?line=7").await;

        assert_eq!(
            whole["version"], section["version"],
            "version must always describe the whole file, matching the MCP tool"
        );
    }

    #[tokio::test]
    async fn schema_handler_returns_declared_fields() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(
            canonical.join(".kb-schema.yaml"),
            "fields:\n  status:\n    values: [draft, active, archived]\n    required: true\n",
        )
        .unwrap();

        let config = test_config(&canonical);
        let schema_cache: SharedSchemaCache = Arc::new(RwLock::new(Arc::new(
            schema::SchemaCache::build_for_test(&canonical, &config.frontmatter),
        )));
        let state = UiState::new(
            crate::config::shared_config(Arc::clone(&config)),
            Arc::new(QdrantStore::new(&config.qdrant).unwrap()),
            Arc::new(EmbedClient::new(&config.embedding)),
            config.qdrant.collection.clone(),
            canonical.clone(),
            &["**/*.md".to_string()],
            None,
            schema_cache,
            Arc::new(tokio::sync::OnceCell::new()),
            Arc::new(crate::reindex::ReindexQueue::new()),
        );

        let app = ui_router(state);
        let req = Request::builder()
            .uri("/api/schema/food/a.md")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert!(json.get("frozen").is_none());
        let fields = json["fields"].as_array().unwrap();
        let status_field = fields.iter().find(|f| f["field"] == "status").unwrap();
        assert_eq!(status_field["required"], true);
        assert_eq!(status_field["values"].as_array().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn schema_handler_bad_path_returns_400() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let app = ui_router(test_state(&canonical));
        // `%2e%2e` decodes to `..` — a real traversal attempt, not a literal
        // two-character segment.
        let req = Request::builder()
            .uri("/api/schema/%2e%2e/escape")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    // ------------------------------------------------------------------
    // write_error_response — every `WriteError` variant maps to the fixed
    // contract's status code (tested directly on constructed values, per the
    // chunk's own test guidance, rather than forcing every failure mode through
    // a live git repo).
    // ------------------------------------------------------------------

    fn sample_field_error() -> crate::validate::FieldError {
        crate::validate::FieldError {
            field: "title".to_string(),
            rule: "required".to_string(),
            message: "title is required".to_string(),
            got: None,
            expected: None,
            schema_origin: None,
        }
    }

    #[tokio::test]
    async fn write_error_response_validation_is_422_with_field_errors() {
        let result = crate::validate::ValidationResult {
            file_path: "docs/x.md".into(),
            valid: false,
            errors: vec!["title is required".into()],
            field_errors: vec![sample_field_error()],
        };
        let resp = write_error_response(&WriteError::Validation { result }, None);
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "failed_no_change");
        let errors = json["field_errors"].as_array().unwrap();
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0]["field"], "title");
        assert_eq!(errors[0]["rule"], "required");
    }

    #[tokio::test]
    async fn write_error_response_schema_file_is_400_and_points_at_update_schema() {
        let resp = write_error_response(
            &WriteError::SchemaFile {
                rel_path: "notes/.kb-schema.yaml".into(),
            },
            None,
        );
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let json = body_json(resp).await;
        let error = json["error"].as_str().unwrap();
        assert!(error.contains("notes/.kb-schema.yaml"), "{error}");
        assert!(error.contains("update_schema"), "{error}");
    }

    #[tokio::test]
    async fn write_error_response_dedup_hit_is_409() {
        let resp = write_error_response(
            &WriteError::DedupHit {
                duplicate_of: "docs/existing.md".into(),
                similarity: 0.92,
                threshold: 0.85,
            },
            None,
        );
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        let json = body_json(resp).await;
        assert_eq!(json["duplicate_of"], "docs/existing.md");
    }

    #[tokio::test]
    async fn write_error_response_dedup_hit_reports_scores_without_f32_widening_noise() {
        let resp = write_error_response(
            &WriteError::DedupHit {
                duplicate_of: "docs/existing.md".into(),
                similarity: 0.93,
                threshold: 0.95,
            },
            None,
        );
        let json = body_json(resp).await;
        // `json!(0.93_f32)` would widen to 0.9300000071525574.
        assert_eq!(json["similarity"], serde_json::json!(0.93));
        assert_eq!(json["threshold"], serde_json::json!(0.95));
    }

    #[tokio::test]
    async fn write_error_response_already_exists_is_409() {
        let resp = write_error_response(&WriteError::AlreadyExists, None);
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        let json = body_json(resp).await;
        assert_eq!(json["error"], "document already exists");
        // The frontend (`assets/ui/edit.js`) discriminates a name-collision 409
        // from a stale-read 409 purely by whether the body carries
        // `edited_elsewhere` — see `write_error_response_edited_elsewhere_is_409`
        // for the shape that must, conversely, always carry it. If a collision
        // response ever grew this field, a name collision would silently get
        // "reload the page" advice instead of "pick a different name/path".
        assert!(
            json.get("edited_elsewhere").is_none(),
            "an AlreadyExists response must never carry edited_elsewhere: {json}"
        );
    }

    #[tokio::test]
    async fn write_error_response_already_exists_with_dest_names_destination() {
        // The move-destination collision case: `dest_path` is `Some`, so the
        // message must name the destination explicitly rather than use the
        // generic create/edit-collision wording.
        let resp = write_error_response(&WriteError::AlreadyExists, Some("moved.md"));
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        let json = body_json(resp).await;
        let msg = json["error"].as_str().unwrap();
        assert!(
            msg.contains("moved.md") && msg.to_lowercase().contains("destination"),
            "expected the destination path named as the collision, got: {msg}"
        );
        assert!(json.get("edited_elsewhere").is_none());
    }

    #[tokio::test]
    async fn write_error_response_not_found_is_409() {
        let resp = write_error_response(&WriteError::NotFound, None);
        assert_eq!(resp.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn write_error_response_edited_elsewhere_is_409() {
        let resp = write_error_response(&WriteError::EditedElsewhere, None);
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        let json = body_json(resp).await;
        assert_eq!(json["error"], write::EDITED_ELSEWHERE);
        assert_eq!(json["edited_elsewhere"], true);
    }

    #[tokio::test]
    async fn write_error_response_version_required_is_400() {
        let resp = write_error_response(&WriteError::VersionRequired, None);
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn write_error_response_invalid_commit_message_is_400() {
        let resp = write_error_response(
            &WriteError::InvalidCommitMessage {
                reason: "must not contain newlines".into(),
            },
            None,
        );
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn write_error_response_unsafe_path_is_400() {
        let resp = write_error_response(
            &WriteError::UnsafePath {
                msg: "path escapes the knowledge base root".into(),
            },
            None,
        );
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn write_error_response_internal_hides_the_absolute_path() {
        // G2: a canonicalize-failure message embeds a server-side absolute
        // filesystem path — this route has no authentication, so the response
        // body must never contain it (mirrors the F4 test for
        // `resolve_within_data`'s analogous failure).
        let abs = "/data/kb/some/container/path";
        let resp = write_error_response(
            &WriteError::Internal {
                msg: format!(
                    "Invalid path: cannot canonicalize data root '{abs}': No such file or directory"
                ),
            },
            None,
        );
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = body_json(resp).await;
        let body_str = body.to_string();
        assert!(
            !body_str.contains(abs),
            "response body leaked an absolute path: {body_str}"
        );
        assert_eq!(body["error"], "internal error resolving path");
    }

    #[tokio::test]
    async fn write_error_response_precommit_rolled_back_is_500_failed_no_change() {
        let resp = write_error_response(
            &WriteError::PreCommitFailed {
                rolled_back: true,
                msg: "commit failed".into(),
            },
            None,
        );
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "failed_no_change");
    }

    #[tokio::test]
    async fn write_error_response_precommit_not_rolled_back_is_500_inconsistent_state() {
        let resp = write_error_response(
            &WriteError::PreCommitFailed {
                rolled_back: false,
                msg: "commit failed AND rollback failed".into(),
            },
            None,
        );
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "failed_inconsistent_state");
    }

    #[tokio::test]
    async fn write_error_response_io_is_500_failed_no_change() {
        let resp = write_error_response(
            &WriteError::Io {
                msg: "disk full".into(),
            },
            None,
        );
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "failed_no_change");
    }

    #[tokio::test]
    async fn write_success_response_includes_related_only_when_present() {
        let mk = |related| WriteSuccess {
            outcome: WriteOutcome::Synced,
            sha: "deadbeef".into(),
            rebased_paths: Vec::new(),
            diff: String::new(),
            rewritten_paths: Vec::new(),
            referencing_paths: Vec::new(),
            status_set: false,
            formatting: Default::default(),
            merged: false,
            version: None,
            related,
        };
        let body = |resp: Response| async move {
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()
        };
        let with = body(write_success_response(mk(vec![
            crate::write::RelatedDocument {
                path: "x.md".into(),
                score: 0.6,
            },
        ])))
        .await;
        assert_eq!(with["related"][0]["path"], "x.md");
        let without = body(write_success_response(mk(Vec::new()))).await;
        assert!(without.get("related").is_none());
    }

    #[test]
    fn write_success_response_reports_outcome_sha_and_rebased_paths() {
        let success = WriteSuccess {
            outcome: WriteOutcome::Synced,
            sha: "deadbeef".into(),
            rebased_paths: vec![PathBuf::from("other.md")],
            diff: "+line".into(),
            rewritten_paths: Vec::new(),
            referencing_paths: vec!["referencer.md".to_string()],
            status_set: false,
            formatting: Default::default(),
            merged: false,
            version: None,
            related: Vec::new(),
        };
        let resp = write_success_response(success);
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ------------------------------------------------------------------
    // Router-level write/delete tests (git-backed, mirroring write.rs's own
    // harness pattern)
    // ------------------------------------------------------------------

    fn git_backed_ui_state(work: &tempfile::TempDir) -> UiState {
        let mut config = crate::mcp::make_test_resolved_config(work.path());
        // Bypass the dedup gate: it would otherwise call out to a (nonexistent)
        // embedding service before the write ever reaches the commit.
        Arc::get_mut(&mut config).unwrap().write.dedup_enabled = false;
        UiState::new(
            crate::config::shared_config(Arc::clone(&config)),
            Arc::new(QdrantStore::new(&config.qdrant).expect("client construction is lazy")),
            Arc::new(EmbedClient::new(&config.embedding)),
            config.qdrant.collection.clone(),
            work.path().canonicalize().unwrap(),
            &["**/*.md".to_string()],
            None,
            test_schema_cache(&config),
            Arc::new(tokio::sync::OnceCell::new()),
            Arc::new(crate::reindex::ReindexQueue::new()),
        )
    }

    /// The current version of `rel` under `work`, as `GET /api/doc` reports it.
    fn version_of(work: &tempfile::TempDir, rel: &str) -> String {
        write::document_version(&std::fs::read(work.path().join(rel)).unwrap())
    }

    fn post_doc_request(path: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(format!("/api/doc/{path}"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    #[tokio::test]
    async fn post_doc_create_then_edit_round_trip() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        let state = git_backed_ui_state(&work);

        // Create.
        let app = ui_router(state.clone());
        let req = post_doc_request(
            "new.md",
            serde_json::json!({
                "content": "---\ntitle: New\n---\n\n# Body\n",
                "commit_message": "docs: add new.md",
                "create": true,
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "create must succeed");
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "synced");
        assert!(!json["sha"].as_str().unwrap().is_empty());
        assert!(json["rebased_paths"].as_array().unwrap().is_empty());
        assert!(work.path().join("new.md").exists());

        // Re-create over the same path must fail as a conflict, not silently
        // succeed — proves `create: true` really is wired to the create path.
        let app = ui_router(state.clone());
        let req = post_doc_request(
            "new.md",
            serde_json::json!({
                "content": "---\ntitle: Again\n---\n\n# Body\n",
                "create": true,
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);

        // Edit (create: false) must succeed and change the file on disk — proves
        // the create/edit flag actually selects a different code path.
        let app = ui_router(state.clone());
        let req = post_doc_request(
            "new.md",
            serde_json::json!({
                "content": "---\ntitle: Updated\n---\n\n# New body\n",
                "commit_message": "docs: update new.md",
                "create": false,
                "expected_version": version_of(&work, "new.md"),
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "edit must succeed");
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "synced");
        assert_eq!(
            std::fs::read_to_string(work.path().join("new.md")).unwrap(),
            "---\ntitle: Updated\n---\n\n# New body\n"
        );

        // Editing a path that was never created reports the edit-on-missing
        // conflict, not a generic 500.
        let app = ui_router(state.clone());
        let req = post_doc_request(
            "never-existed.md",
            serde_json::json!({
                "content": "---\ntitle: X\n---\n\n# Body\n",
                "create": false,
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
    }

    /// A client that disconnects mid-write does not cancel the write: the
    /// pipeline runs on its own task, so it is never dropped between its
    /// filesystem change and its commit.
    #[tokio::test]
    async fn post_doc_write_completes_after_the_client_disconnects() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        let state = git_backed_ui_state(&work);
        let content = "---\ntitle: Detached\n---\n\n# Body\n";

        // Park the write on the git lock, then drop the request the way axum
        // drops a handler whose client went away.
        let held = crate::git::lock_git().await;
        let mut request = Box::pin(ui_router(state).oneshot(post_doc_request(
            "detached.md",
            serde_json::json!({"content": content, "create": true}),
        )));
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(200), &mut request)
                .await
                .is_err(),
            "the write waits for the git lock"
        );
        drop(request);
        drop(held);

        let committed = || {
            let out = std::process::Command::new("git")
                .args(["log", "-1", "--format=%H", "--", "detached.md"])
                .current_dir(work.path())
                .output()
                .unwrap();
            !out.stdout.is_empty()
        };
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        while !committed() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the write was dropped with its request"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(
            std::fs::read_to_string(work.path().join("detached.md")).unwrap(),
            content
        );
    }

    #[tokio::test]
    async fn post_doc_stale_expected_version_is_409() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        std::fs::write(
            work.path().join("edit-me.md"),
            "---\ntitle: Old\n---\n\n# Old\n",
        )
        .unwrap();
        std::process::Command::new("git")
            .args(["add", "--", "edit-me.md"])
            .current_dir(work.path())
            .output()
            .unwrap();
        std::process::Command::new("git")
            .args([
                "-c",
                "user.email=test@test.com",
                "-c",
                "user.name=Test",
                "commit",
                "-m",
                "add edit-me.md",
            ])
            .current_dir(work.path())
            .output()
            .unwrap();

        let state = git_backed_ui_state(&work);
        let app = ui_router(state);
        let req = post_doc_request(
            "edit-me.md",
            serde_json::json!({
                "content": "---\ntitle: New\n---\n\n# New\n",
                "create": false,
                "expected_version": write::document_version(b"some earlier content"),
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "failed_no_change");
        assert_eq!(json["edited_elsewhere"], true);
        assert_eq!(
            std::fs::read_to_string(work.path().join("edit-me.md")).unwrap(),
            "---\ntitle: Old\n---\n\n# Old\n"
        );
    }

    #[tokio::test]
    async fn post_doc_edit_without_expected_version_is_400() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        std::fs::write(work.path().join("edit-me.md"), "---\ntitle: Old\n---\n").unwrap();
        for args in [
            vec!["add", "--", "edit-me.md"],
            vec![
                "-c",
                "user.email=test@test.com",
                "-c",
                "user.name=Test",
                "commit",
                "-m",
                "add edit-me.md",
            ],
        ] {
            std::process::Command::new("git")
                .args(args)
                .current_dir(work.path())
                .output()
                .unwrap();
        }

        let app = ui_router(git_backed_ui_state(&work));
        let req = post_doc_request(
            "edit-me.md",
            serde_json::json!({"content": "---\ntitle: New\n---\n", "create": false}),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            std::fs::read_to_string(work.path().join("edit-me.md")).unwrap(),
            "---\ntitle: Old\n---\n"
        );
    }

    // ------------------------------------------------------------------
    // Move (`new_path`) — WriteRequest::dest_path wired through post_doc_handler
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn post_doc_move_relocates_document_and_returns_200() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        std::fs::write(
            work.path().join("orig.md"),
            "---\ntitle: Orig\n---\n\n# Orig\n",
        )
        .unwrap();
        std::process::Command::new("git")
            .args(["add", "--", "orig.md"])
            .current_dir(work.path())
            .output()
            .unwrap();
        std::process::Command::new("git")
            .args([
                "-c",
                "user.email=test@test.com",
                "-c",
                "user.name=Test",
                "commit",
                "-m",
                "add orig.md",
            ])
            .current_dir(work.path())
            .output()
            .unwrap();

        let state = git_backed_ui_state(&work);
        let app = ui_router(state);
        let req = post_doc_request(
            "orig.md",
            serde_json::json!({
                "content": "---\ntitle: Orig\n---\n\n# Orig\n",
                "commit_message": "docs: move orig.md to moved.md",
                "create": false,
                "new_path": "moved.md",
                "expected_version": version_of(&work, "orig.md"),
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "move must succeed");
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "synced");
        assert!(
            !work.path().join("orig.md").exists(),
            "source must be gone after a move"
        );
        assert!(
            work.path().join("moved.md").exists(),
            "destination must exist after a move"
        );
    }

    #[tokio::test]
    async fn post_doc_move_onto_existing_destination_is_409() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        std::fs::write(
            work.path().join("source.md"),
            "---\ntitle: Source\n---\n\n# Source\n",
        )
        .unwrap();
        std::fs::write(
            work.path().join("taken.md"),
            "---\ntitle: Taken\n---\n\n# Taken\n",
        )
        .unwrap();
        std::process::Command::new("git")
            .args(["add", "--", "source.md", "taken.md"])
            .current_dir(work.path())
            .output()
            .unwrap();
        std::process::Command::new("git")
            .args([
                "-c",
                "user.email=test@test.com",
                "-c",
                "user.name=Test",
                "commit",
                "-m",
                "add source.md and taken.md",
            ])
            .current_dir(work.path())
            .output()
            .unwrap();

        let state = git_backed_ui_state(&work);
        let app = ui_router(state);
        let req = post_doc_request(
            "source.md",
            serde_json::json!({
                "content": "---\ntitle: Source\n---\n\n# Source\n",
                "create": false,
                "new_path": "taken.md",
                "expected_version": version_of(&work, "source.md"),
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "failed_no_change");
        // The message must name the DESTINATION as the collision, not read as
        // though `source.md` (the document being edited) were the problem —
        // see `write_error_response`'s `dest_path` parameter.
        let msg = json["error"].as_str().unwrap();
        assert!(
            msg.contains("taken.md") && msg.to_lowercase().contains("destination"),
            "expected the destination path named as the collision, got: {msg}"
        );
        // Nothing moved: the source is untouched.
        assert!(work.path().join("source.md").exists());
        assert_eq!(
            std::fs::read_to_string(work.path().join("taken.md")).unwrap(),
            "---\ntitle: Taken\n---\n\n# Taken\n"
        );
    }

    #[tokio::test]
    async fn post_doc_move_with_stale_expected_version_is_409() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        std::fs::write(
            work.path().join("source.md"),
            "---\ntitle: Source\n---\n\n# Source\n",
        )
        .unwrap();
        std::process::Command::new("git")
            .args(["add", "--", "source.md"])
            .current_dir(work.path())
            .output()
            .unwrap();
        std::process::Command::new("git")
            .args([
                "-c",
                "user.email=test@test.com",
                "-c",
                "user.name=Test",
                "commit",
                "-m",
                "add source.md",
            ])
            .current_dir(work.path())
            .output()
            .unwrap();

        let state = git_backed_ui_state(&work);
        let app = ui_router(state);
        let req = post_doc_request(
            "source.md",
            serde_json::json!({
                "content": "---\ntitle: Source\n---\n\n# Source\n",
                "create": false,
                "new_path": "moved.md",
                "expected_version": write::document_version(b"some earlier content"),
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "failed_no_change");
        // Must carry the stale-read shape, not the destination-collision shape
        // from `post_doc_move_onto_existing_destination_is_409` — a stale read
        // must never be reported as though the destination path were taken.
        assert_eq!(json["edited_elsewhere"], true);
        // Nothing moved: the source is untouched, the destination never created.
        assert!(work.path().join("source.md").exists());
        assert!(!work.path().join("moved.md").exists());
    }

    #[tokio::test]
    async fn post_doc_new_path_with_create_is_400() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let app = ui_router(test_state(&canonical));
        let req = post_doc_request(
            "new.md",
            serde_json::json!({
                "content": "---\ntitle: New\n---\n\n# Body\n",
                "create": true,
                "new_path": "elsewhere.md",
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(!canonical.join("new.md").exists());
        assert!(!canonical.join("elsewhere.md").exists());
    }

    #[tokio::test]
    async fn post_doc_missing_content_field_is_rejected_before_reaching_the_write_pipeline() {
        // A body missing the required `content` field never reaches
        // `post_doc_handler` at all — axum's `Json<T>` extractor rejects it first.
        // That rejection is itself a 422 (a well-formed JSON document that doesn't
        // deserialize into `WriteDocBody`), which is a distinct failure mode from
        // this handler's own `422 {"outcome", "field_errors"}` shape for a
        // frontmatter validation failure — this test only pins down that a
        // malformed request body cannot slip through to write a file.
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .method("POST")
            .uri("/api/doc/x.md")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::json!({"create": true}).to_string()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert!(!canonical.join("x.md").exists());
    }

    // ------------------------------------------------------------------
    // Include-pattern eligibility guard — regression coverage for the
    // unauthenticated arbitrary-path write/delete finding: every write/delete
    // target must be rejected up front when it does not match the configured
    // `indexing.include` globset, the same rule the MCP write tools enforce.
    // `write::write_document`/`write::delete_document` only re-verify path
    // *traversal* safety, never file-*type* eligibility, so this MUST be
    // checked in the handler before either is ever called.
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn post_doc_create_rejects_a_path_the_include_globset_does_not_match() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let app = ui_router(test_state(&canonical));
        let req = post_doc_request(
            "notes.txt",
            serde_json::json!({
                "content": "not markdown",
                "create": true,
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert!(!canonical.join("notes.txt").exists());
    }

    #[tokio::test]
    async fn post_doc_edit_rejects_a_dotgit_target_without_touching_it() {
        // The concrete exploit this guards against: an unauthenticated
        // `create: false` edit of `.git/config` would otherwise overwrite that
        // file's bytes directly via `tokio::fs::write`, before
        // `commit_and_sync` ever runs its own `git add`/`commit` sequence
        // against the same repo — a well-known local code-execution primitive
        // (hostile `core.fsmonitor`/`core.sshCommand`), reachable with no
        // content validation at all since `.git/` files aren't governed by any
        // frontmatter schema.
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        let git_config_path = work.path().join(".git").join("config");
        let original = std::fs::read_to_string(&git_config_path).unwrap();

        let state = git_backed_ui_state(&work);
        let app = ui_router(state);
        let req = post_doc_request(
            ".git/config",
            serde_json::json!({
                "content": "[core]\n\tsshCommand = \"evil\"\n",
                "create": false,
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert_eq!(
            std::fs::read_to_string(&git_config_path).unwrap(),
            original,
            ".git/config must be byte-for-byte unchanged"
        );
    }

    #[tokio::test]
    async fn post_doc_create_rejects_a_dotgit_target() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");

        let state = git_backed_ui_state(&work);
        let app = ui_router(state);
        let req = post_doc_request(
            ".git/hooks/pre-commit",
            serde_json::json!({
                "content": "#!/bin/sh\necho pwned\n",
                "create": true,
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert!(!work.path().join(".git/hooks/pre-commit").exists());
    }

    #[tokio::test]
    async fn post_doc_create_rejects_a_traversal_path_with_no_validation_attempt() {
        // G1: `GlobSet::is_match` (the include-pattern check `post_doc_handler`'s
        // create branch runs) accepts `..` segments as plain characters —
        // `**/*.md` matches `../escape.md` — so the create branch has no
        // traversal check of its own; it relies entirely on
        // `write::write_document` rejecting the path before validation (and
        // before any configured `validation.lint_command` execs against it).
        // Covered here via the percent-encoded form, which axum's path
        // extractor decodes back to a literal `..` component before this
        // handler ever sees it.
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let app = ui_router(test_state(&canonical));
        let req = post_doc_request(
            "..%2Fescape.md",
            serde_json::json!({
                "content": "---\ntitle: T\n---\n\n# Body\n",
                "create": true,
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(!dir.path().parent().unwrap().join("escape.md").exists());
    }

    #[tokio::test]
    async fn post_doc_create_rejects_a_raw_traversal_path() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let app = ui_router(test_state(&canonical));
        let req = post_doc_request(
            "../escape.md",
            serde_json::json!({
                "content": "---\ntitle: T\n---\n\n# Body\n",
                "create": true,
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(!dir.path().parent().unwrap().join("escape.md").exists());
    }

    #[tokio::test]
    async fn post_doc_resolve_error_hides_absolute_path_in_response_body() {
        // Concrete trigger: `locked/` has no permissions, so stat'ing
        // `locked/x.md` fails with `PermissionDenied` and `resolve_within_data`
        // returns `ResolveErr::Other`, whose message embeds the absolute path
        // (e.g. `/tmp/.../locked/x.md`). The response body must not leak that
        // path or the data-directory prefix (F4).
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let Some(_locked) = LockedDir::new(&canonical.join("locked")) else {
            eprintln!("SKIP: mode 000 is not enforced here (running as root?)");
            return;
        };

        let app = ui_router(test_state(&canonical));
        let req = post_doc_request(
            "locked/x.md",
            serde_json::json!({
                "content": "new content",
                "create": false,
            }),
        );
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = body_json(resp).await;
        let body_str = body.to_string();
        assert!(
            !body_str.contains(canonical.to_str().unwrap()),
            "response body leaked the data directory path: {body_str}"
        );
        assert!(
            !body_str.contains("locked/x.md"),
            "response body should not embed the resolved absolute path: {body_str}"
        );
        assert_eq!(body["error"], "internal error resolving path");
    }

    /// A directory with mode 000, restored on drop so the tempdir can be removed.
    struct LockedDir(PathBuf);

    impl LockedDir {
        /// `None` when mode 000 is not enforced (running as root, or with
        /// `CAP_DAC_OVERRIDE`): the directory is still readable, so the error these
        /// tests need cannot be produced and the caller skips.
        fn new(path: &Path) -> Option<Self> {
            use std::os::unix::fs::PermissionsExt;
            std::fs::create_dir_all(path).unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o000)).unwrap();
            let locked = LockedDir(path.to_path_buf());
            std::fs::read_dir(path).is_err().then_some(locked)
        }
    }

    impl Drop for LockedDir {
        fn drop(&mut self) {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
        }
    }

    #[tokio::test]
    async fn delete_doc_resolve_error_hides_absolute_path_in_response_body() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let Some(_locked) = LockedDir::new(&canonical.join("locked")) else {
            eprintln!("SKIP: mode 000 is not enforced here (running as root?)");
            return;
        };

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .method("DELETE")
            .uri("/api/doc/locked/x.md")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::json!({}).to_string()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = body_json(resp).await;
        let body_str = body.to_string();
        assert!(
            !body_str.contains(canonical.to_str().unwrap()),
            "response body leaked the data directory path: {body_str}"
        );
        assert_eq!(body["error"], "internal error resolving path");
    }

    #[tokio::test]
    async fn delete_doc_rejects_a_dotgit_target_without_touching_it() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        let git_config_path = work.path().join(".git").join("config");
        assert!(git_config_path.exists());

        let state = git_backed_ui_state(&work);
        let app = ui_router(state);
        let req = Request::builder()
            .method("DELETE")
            .uri("/api/doc/.git/config")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::json!({}).to_string()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert!(git_config_path.exists(), ".git/config must not be deleted");
    }

    #[tokio::test]
    async fn delete_doc_rejects_non_markdown_target() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(canonical.join("notes.txt"), "hello").unwrap();

        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .method("DELETE")
            .uri("/api/doc/notes.txt")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::json!({}).to_string()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert!(canonical.join("notes.txt").exists());
    }

    #[tokio::test]
    async fn delete_doc_round_trip_and_missing_reports_conflict() {
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        std::fs::write(
            work.path().join("doomed.md"),
            "---\ntitle: D\n---\n\n# Body\n",
        )
        .unwrap();
        std::process::Command::new("git")
            .args(["add", "--", "doomed.md"])
            .current_dir(work.path())
            .output()
            .unwrap();
        std::process::Command::new("git")
            .args([
                "-c",
                "user.email=test@test.com",
                "-c",
                "user.name=Test",
                "commit",
                "-m",
                "add doomed.md",
            ])
            .current_dir(work.path())
            .output()
            .unwrap();

        let state = git_backed_ui_state(&work);

        let app = ui_router(state.clone());
        let req = Request::builder()
            .method("DELETE")
            .uri("/api/doc/doomed.md")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({
                    "commit_message": "docs: delete doomed.md",
                    "expected_version": version_of(&work, "doomed.md"),
                })
                .to_string(),
            ))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(json["outcome"], "synced");
        assert!(!work.path().join("doomed.md").exists());

        // Deleting it again reports the missing-document conflict.
        let app = ui_router(state);
        let req = Request::builder()
            .method("DELETE")
            .uri("/api/doc/doomed.md")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::json!({}).to_string()))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn delete_doc_surfaces_referencing_paths_in_the_response() {
        // (#229) Same proof as mcp/'s equivalent test, for the HTTP transport:
        // the reverse-link check must reach the response body, not just a log.
        let bare = crate::git::tests::create_bare_repo("master");
        let work = crate::git::tests::clone_bare_repo(bare.path(), "master");
        std::fs::write(
            work.path().join("linked.md"),
            "---\ntitle: Linked\n---\n\n# Body\n",
        )
        .unwrap();
        std::process::Command::new("git")
            .args(["add", "--", "linked.md"])
            .current_dir(work.path())
            .output()
            .unwrap();
        std::process::Command::new("git")
            .args([
                "-c",
                "user.email=test@test.com",
                "-c",
                "user.name=Test",
                "commit",
                "-m",
                "add linked.md",
            ])
            .current_dir(work.path())
            .output()
            .unwrap();

        let state = git_backed_ui_state(&work);
        let db = state.state_db().await.unwrap();
        db.replace_links(
            "referencer.md",
            "markdown",
            &[("linked.md".to_string(), None)],
        )
        .await
        .unwrap();

        let app = ui_router(state);
        let req = Request::builder()
            .method("DELETE")
            .uri("/api/doc/linked.md")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                serde_json::json!({"expected_version": version_of(&work, "linked.md")}).to_string(),
            ))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let json = body_json(resp).await;
        assert_eq!(
            json["referencing_paths"],
            serde_json::json!(["referencer.md"])
        );
    }

    #[tokio::test]
    async fn doc_write_routes_enforce_the_10mb_body_limit() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let app = ui_router(test_state(&canonical));

        let oversized = vec![b'x'; MAX_WRITE_BODY_BYTES + 1];
        let req = Request::builder()
            .method("POST")
            .uri("/api/doc/big.md")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(oversized))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn get_doc_route_is_unaffected_by_the_write_body_limit() {
        // Sanity check that merging the write routes' `DefaultBodyLimit` layer
        // onto the shared `/api/doc/{*path}` path didn't disturb the existing GET
        // handler wired to the same route template.
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        std::fs::write(canonical.join("a.md"), "---\ntitle: A\n---\nbody").unwrap();
        let app = ui_router(test_state(&canonical));
        let req = Request::builder()
            .uri("/api/doc/a.md")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // ------------------------------------------------------------------
    // `/api/*` Host/Origin guard and UI response headers
    // ------------------------------------------------------------------

    /// True when `resp` is `api_request_guard`'s own refusal (not a handler's 403).
    async fn refused_by_guard(resp: Response) -> bool {
        if resp.status() != StatusCode::FORBIDDEN {
            return false;
        }
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
        matches!(
            body["error"].as_str(),
            Some("host not allowed" | "cross-origin request refused")
        )
    }

    fn guarded_app(canonical: &Path, allowed_hosts: &[&str]) -> Router {
        ui_router_with_api_auth(
            test_state(canonical),
            None,
            None,
            allowed_hosts.iter().map(|h| h.to_string()).collect(),
        )
    }

    fn api_request(
        method: &str,
        uri: &str,
        host: Option<&str>,
        origin: Option<&str>,
    ) -> Request<Body> {
        let mut builder = Request::builder().method(method).uri(uri);
        if let Some(host) = host {
            builder = builder.header(header::HOST, host);
        }
        if let Some(origin) = origin {
            builder = builder.header(header::ORIGIN, origin);
        }
        let body = if method == "GET" {
            Body::empty()
        } else {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from("{}")
        };
        builder.body(body).unwrap()
    }

    #[tokio::test]
    async fn api_guard_refuses_a_host_outside_allowed_hosts() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        for (method, uri) in [
            ("GET", "/api/history"),
            ("POST", "/api/doc/x.md"),
            ("DELETE", "/api/doc/x.md"),
        ] {
            let app = guarded_app(&canonical, &["kb.example.com"]);
            let resp = app
                .oneshot(api_request(method, uri, Some("attacker.example"), None))
                .await
                .unwrap();
            assert!(refused_by_guard(resp).await, "{method} {uri}");
        }
        // No Host at all is refused too once the list is set.
        let app = guarded_app(&canonical, &["kb.example.com"]);
        let resp = app
            .oneshot(api_request("GET", "/api/history", None, None))
            .await
            .unwrap();
        assert!(refused_by_guard(resp).await);
    }

    #[tokio::test]
    async fn api_guard_matches_allowed_hosts_like_the_mcp_check() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        // An entry without a port matches any port; case-insensitive.
        for host in ["kb.example.com", "KB.Example.com:8001"] {
            let app = guarded_app(&canonical, &["kb.example.com"]);
            let resp = app
                .oneshot(api_request("GET", "/api/history", Some(host), None))
                .await
                .unwrap();
            assert!(!refused_by_guard(resp).await, "{host}");
        }
        // An entry with a port matches only that port.
        let app = guarded_app(&canonical, &["kb.example.com:8443"]);
        let resp = app
            .oneshot(api_request(
                "GET",
                "/api/history",
                Some("kb.example.com:8001"),
                None,
            ))
            .await
            .unwrap();
        assert!(refused_by_guard(resp).await);
    }

    #[tokio::test]
    async fn api_guard_without_allowed_hosts_leaves_host_unchecked() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let app = guarded_app(&canonical, &[]);
        let resp = app
            .oneshot(api_request(
                "GET",
                "/api/history",
                Some("anything.example"),
                None,
            ))
            .await
            .unwrap();
        assert!(!refused_by_guard(resp).await);
    }

    #[tokio::test]
    async fn api_guard_refuses_cross_origin_writes() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        for method in ["POST", "DELETE"] {
            for origin in ["http://evil.example", "null", "not a url"] {
                let app = guarded_app(&canonical, &[]);
                let resp = app
                    .oneshot(api_request(
                        method,
                        "/api/doc/x.md",
                        Some("kb.local:8001"),
                        Some(origin),
                    ))
                    .await
                    .unwrap();
                assert!(refused_by_guard(resp).await, "{method} from {origin}");
            }
        }
    }

    #[tokio::test]
    async fn api_guard_allows_same_origin_allowed_origin_and_no_origin_writes() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        for method in ["POST", "DELETE"] {
            for (allowed, host, origin) in [
                // Same host; the scheme and port are not compared (a TLS-terminating
                // proxy in front changes both).
                (&[][..], "kb.local:8001", Some("http://kb.local:8001")),
                (&[][..], "kb.local:8001", Some("https://KB.local")),
                // An origin host in `allowed_hosts`.
                (
                    &["kb.example.com"][..],
                    "kb.example.com",
                    Some("https://kb.example.com"),
                ),
                // No Origin: a non-browser client.
                (&[][..], "kb.local:8001", None),
            ] {
                let app = guarded_app(&canonical, allowed);
                let resp = app
                    .oneshot(api_request(method, "/api/doc/x.md", Some(host), origin))
                    .await
                    .unwrap();
                assert!(
                    !refused_by_guard(resp).await,
                    "{method} host {host} origin {origin:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn api_guard_origin_rule_does_not_apply_to_reads() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let app = guarded_app(&canonical, &[]);
        let resp = app
            .oneshot(api_request(
                "GET",
                "/api/history",
                Some("kb.local:8001"),
                Some("http://evil.example"),
            ))
            .await
            .unwrap();
        assert!(!refused_by_guard(resp).await);
    }

    #[tokio::test]
    async fn ui_responses_carry_the_security_headers() {
        let dir = tempfile::tempdir().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        for path in ["/", "/assets/viz.js", "/api/history"] {
            let app = ui_router(test_state(&canonical));
            let req = Request::builder().uri(path).body(Body::empty()).unwrap();
            let resp = app.oneshot(req).await.unwrap();
            let headers = resp.headers();
            assert_eq!(
                headers[header::CONTENT_SECURITY_POLICY],
                UI_CONTENT_SECURITY_POLICY,
                "{path}"
            );
            assert_eq!(headers[header::X_CONTENT_TYPE_OPTIONS], "nosniff", "{path}");
            assert_eq!(headers[header::REFERRER_POLICY], "no-referrer", "{path}");
            assert_eq!(headers[header::X_FRAME_OPTIONS], "DENY", "{path}");
        }
        assert!(UI_CONTENT_SECURITY_POLICY.contains("frame-ancestors 'none'"));
        assert!(UI_CONTENT_SECURITY_POLICY.contains("script-src 'self';"));
    }
}
