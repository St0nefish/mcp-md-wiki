# Contributing to mcp-md-wiki

Thanks for helping. This page walks through everything you need to build, run, test and
submit a change. For what the project does and how to deploy it, read the
[README](README.md); for how it is put together internally, read
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security
problems privately, as described in [SECURITY.md](SECURITY.md), not in a public issue.

This repository is hosted on GitHub: issues, pull requests and CI all live here. The
knowledge bases the server indexes are separate git repositories on whatever forge you
use. When `deploy/` or the webhook config mentions a git host, it means the *indexed
knowledge base's* host, never this repository's.

## Quick start for a code change

```bash
git clone https://github.com/St0nefish/mcp-md-wiki.git
cd mcp-md-wiki
./scripts/setup-dev.sh        # one-time: activates the pre-commit hook
cargo build
cargo test
```

Then branch, change, run the checks under [Checks](#checks-before-you-push), and open a
pull request against `master`.

## Prerequisites

| Need | Why |
|---|---|
| Rust via [rustup](https://rustup.rs) | `rust-toolchain.toml` pins the toolchain; rustup installs it on first `cargo` use. Do not bump it as a side effect of another change. |
| A C toolchain, `pkg-config`, OpenSSL development headers (`libssl-dev` on Debian/Ubuntu) | The binary links OpenSSL through `native-tls`. |
| `git` | The server shells out to `git`, and many tests build throwaway repositories. |
| Docker with Compose (optional) | Qdrant and the embeddings service for running the server and the live-Qdrant tests. |
| Python 3 (optional) | Only for the client plugins under `clients/`. |

## Running the server locally

The server needs a Qdrant instance and an OpenAI-compatible embeddings endpoint. The
repository's Compose file provides both. Only Qdrant publishes host ports, so to reach
the embeddings service from `cargo run` add a local override (Compose reads
`docker-compose.override.yml` automatically; it is gitignored):

```yaml
# docker-compose.override.yml
services:
  embeddings:
    ports:
      - "127.0.0.1:8080:8080"
```

Download the embedding model as described under "Embedding Models" in the
[README](README.md) and set `MODEL_PATH`/`MODEL_FILE` in a `.env` (copy
[`deploy/.env.example`](deploy/.env.example)). Then:

```bash
docker compose up -d qdrant embeddings

export EMBEDDING_BASE_URL=http://localhost:8080/v1
export EMBEDDING_MODEL=nomic-embed-text-v2-moe
export EMBEDDING_VECTOR_SIZE=768
export QDRANT_URL=http://localhost:6334
export DATA_PATH=$PWD/data/repo       # a directory of markdown; the default is /data
export MCP_BEARER_TOKEN=dev-token
cargo run -- serve                    # MCP + webhook + web UI on http://127.0.0.1:8001
```

`docs/sample-document.md` shows a document with frontmatter. Set `GIT_URL`
(and `GIT_BRANCH`) to point the server at a knowledge-base repository instead of a plain
directory; unset, it runs with no git integration. Runtime settings live in
`config.yaml` (start from [`deploy/config.example.yaml`](deploy/config.example.yaml)); the
bootstrap values above are environment-only. Other subcommands (`index`, `validate`,
`search`, `lint`, ...) are listed in the README and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Project layout

```text
src/            the binary: one crate, modules per concern (see the module table in
                docs/ARCHITECTURE.md)
src/mcp/        the MCP tool handlers, with their tests under src/mcp/tests/
assets/mcp/     tool and server descriptions compiled into the binary
assets/ui/      the web UI (HTML/JS/CSS, embedded with include_str!)
migrations/     SQLite state-DB migrations
deploy/         compose templates, example config, deployment and troubleshooting guides
docs/           architecture, OAuth, memory and other reference docs
clients/        optional memory-plugin clients (Python)
.github/        CI workflows and the scripts they call
```

## Tests

Most tests are inline in the module they cover, in a `#[cfg(test)] mod tests`; the MCP
handlers' tests live in `src/mcp/tests/`. Add tests next to the code they cover.

```bash
cargo test                                  # everything except #[ignore]d tests
cargo fmt -- --check
cargo clippy --all-targets -- -D warnings   # --all-targets lints test code too
```

A few tests are `#[ignore]`d because they need a real Qdrant server rather than the
in-memory `VectorStore` the rest of the suite uses. Run them against the Compose
Qdrant (they read `QDRANT_GRPC_URL`, default `http://localhost:6334`):

```bash
docker compose up -d qdrant
cargo test -- --ignored
```

The client plugins have stdlib-only Python tests (no pytest, no pip):

```bash
.github/scripts/clients-test.sh
```

CI does not run that script yet, so run it yourself when you touch `clients/`.

## Checks before you push

The pre-commit hook installed by `./scripts/setup-dev.sh` (`core.hooksPath` pointing at
`.githooks/`) runs on every commit and blocks it on failure:

- `cargo fmt` on the staged `.rs` files, re-staging the result;
- `cargo clippy --all-targets -- -D warnings`;
- if `deploy/config.example.yaml` changed,
  `cargo test config::tests::example_config_deserializes`, which parses the example
  against the real `Config` struct so the file cannot drift from `src/config.rs`.

You can bypass it with `git commit --no-verify`, but everything it checks still has to
pass in CI before the PR can merge.

Also run `cargo test` and, before opening a PR, `cargo audit` and
`cargo deny check` (see [Dependency advisories](#dependency-advisories)).

## Submitting a change

`master` is protected: nobody pushes to it directly, and three required checks
(`ci-fast`, `ci-slow` and `pr-gate/approval`) must pass before a PR merges.

1. **Branch** from `master` with a descriptive name (`fix/reranking-timeout`,
   `docs/backup-recovery`). Fork the repository if you do not have write access.
2. **Commit** with a short imperative subject (`fix(qdrant): wait for writes to be
   applied`). Conventional-commit prefixes (`fix:`, `feat:`, `docs:`) are used but not
   enforced. Commits land on `master` as written, because PRs merge with a merge commit.
3. **Open a pull request** against `master` and fill in the template. Put `Fixes #N` (or
   `Closes #N`) in the description to close the issue it resolves when it merges.
4. **CI.** CI runs on self-hosted runners. `ci-fast` runs on every PR from a branch of this
   repository; for a PR from a fork it runs once a maintainer arms the PR. It always runs
   workflow and shell lint (actionlint, zizmor, shellcheck). When the diff touches a code path (`.github/scripts/code-paths.sh` is the
   list; a docs-only PR skips it) it also runs `cargo fmt --check`,
   `cargo clippy --all-targets -- -D warnings`, `cargo test`, `cargo audit` and
   `cargo deny check`.
5. **Merge.** After review a maintainer arms GitHub auto-merge. That starts `ci-slow`,
   which merges your branch onto current `master` and runs the live-Qdrant suite plus
   the image build and smoke test on exactly that tree. When `ci-fast`, `ci-slow` and
   `pr-gate/approval` (the maintainer's arm or APPROVE review after your last push) are
   all green, GitHub merges the PR. If `ci-slow` reports a conflict or failure, push a
   fix: the new head is re-tested automatically. You do not need to rebase just because
   `master` moved.
6. Branches are deleted automatically after merge. Maintainers cut releases; a
   contribution never has to bump the version.

Bugs, features and enhancements are tracked as GitHub issues (there are no in-repo TODO
files). For anything non-trivial, opening or commenting on an issue before you start
saves rework.

## Changelog and docs: part of the change

User-visible behaviour is documented in the same PR that changes it, and again each time
review reshapes it. A change to behaviour, a tool parameter or response field, a config
key or default, or a reload effect updates every place that describes it:

- `CHANGELOG.md`, under `[Unreleased]`, including any upgrade or reindex consequence
  (a release moves it under its version heading);
- `README.md` and the relevant page under `docs/` or `deploy/`;
- `deploy/config.example.yaml`: every config key, with its real default;
- `assets/mcp/**/*.md` and `src/descriptions.rs`: the text the model sees, which is the
  highest-stakes copy;
- `docs/ARCHITECTURE.md` and its module table when you add or reshape a module;
- `docs/oauth.md` for anything touching the `mcp.oauth` keys.

Check each claim against the code rather than against the plan that preceded it. In
code comments and docs, refer to files and symbols by name rather than by line number,
and cite issue numbers (`#286`) rather than local plan or review labels.

### Tool descriptions

Claude Code truncates each tool description and the server instructions at 2048
characters (observed client behaviour, not an MCP limit); input-schema parameter
descriptions are not truncated. So each rule has one home: a tool description says what
the tool does and the cross-parameter workflow a model would otherwise get wrong;
per-parameter rules live on the parameter's doc comment; responses describe themselves;
the server instructions repeat nothing a tool description says. Tests hold the compiled
and config-derived text to 600 characters per description, which leaves room for a
per-knowledge-base extension file; the server logs a warning when a composed description
exceeds 2048. If you change `assets/mcp/` or `src/descriptions.rs`, the tests tell you
when you are over budget.

## Dependency advisories

CI runs `cargo audit` and `cargo deny check`. The advisory database updates
independently of this repository, so a new advisory can turn a PR red without any change
to it. Before opening a PR run both against your `Cargo.lock`, and if an advisory is
present deal with it in this order:

1. Update the dependency to the patched version the advisory names. For a transitive
   crate that is a `Cargo.lock`-only change: `cargo update -p <crate> --precise <patched>`.
2. If no patched release exists yet, check whether an open issue or PR already fixes it.
3. Only then ignore it, with a tracking issue filed first and the ignore entry in
   `.cargo/audit.toml` (and `deny.toml` if needed) carrying a comment that says why it is
   unreachable or unfixable and names the issue.

## Rust toolchain and MSRV

The toolchain version lives in one place, `rust-toolchain.toml`, and everything else
derives from it:

- Local `cargo` invocations pick it up through rustup.
- CI reads it through `.github/scripts/rust-version.sh`, so every job compiles with the
  same version.
- The Docker build takes it as `--build-arg RUST_VERSION=...` from the same script.
- `rust-version` in `Cargo.toml` carries the same number, so an older local toolchain
  fails fast with a clear message.

Bumping it means changing `channel` in `rust-toolchain.toml`, `rust-version` in
`Cargo.toml` and the `ARG RUST_VERSION` default in `Dockerfile` together. Do that in its
own PR, not as part of a feature change: a newer stable's clippy can add lints that fail
the `-D warnings` gate.

## Style

Read a few functions in `src/schema.rs`, `src/ingest.rs` or `src/server.rs` before
writing new code. The house style leans on explanatory comments that say *why* a piece of
logic exists: the failure mode it prevents, the issue it traces to, the tradeoff it made
and the alternative it rejected. A one-line "what" comment on a non-obvious function
usually means more context belongs there. The same goes for config field doc comments and
`deploy/config.example.yaml`, which explain the reasoning behind a default, not just
name it.

Formatting and lints are enforced mechanically, so there is nothing further to memorize.

## License

mcp-md-wiki is licensed under the [GNU AGPL-3.0-or-later](LICENSE). By submitting a
contribution you agree that it is licensed under the same terms. Third-party code that
ships in the web UI is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
