## Summary

What changed and why. Link the issue(s) this addresses — use `Fixes #N` (or `fix #N`)
for each one you want auto-closed when this merges; commit messages inside the PR
land on master as they are, so a keyword there closes the issue too.

## Test plan

How you verified this. For a code change: which tests you added/ran
(`cargo test`, and `cargo test -- --ignored` against a live Qdrant if you touched
`src/qdrant.rs`). For a doc-only change: what you checked the prose against (source
file path and symbol name, an actual command's output, an existing test) — "read it over" isn't
enough for anything making a factual claim about behavior.

## Checklist

- [ ] `cargo fmt -- --check` and `cargo clippy --all-targets -- -D warnings` pass
      (the pre-commit hook from `./scripts/setup-dev.sh` runs both automatically)
- [ ] `cargo test` passes
- [ ] `cargo audit` and `cargo deny check` are clean, or the PR deals with the advisory
      (see "Dependency advisories" in `CONTRIBUTING.md`)
- [ ] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
      (behaviour, a tool parameter or response field, a config key or default, an
      upgrade or reindex consequence)
- [ ] Docs updated in the same change: whichever of `README.md`, `docs/`, `deploy/`,
      `deploy/config.example.yaml` and `assets/mcp/` describe what changed (the full
      list is in `CONTRIBUTING.md`)
- [ ] If `deploy/config.example.yaml` changed, it still deserializes against
      `src/config.rs` (the pre-commit hook checks this for you)
