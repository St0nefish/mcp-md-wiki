# Third-party notices

mcp-md-wiki is licensed under the [GNU AGPL-3.0-or-later](LICENSE). The web UI
embeds the third-party code below; each keeps its own license and copyright.

## Web UI

| Component | License | Where |
|---|---|---|
| Open Knowledge Format reference viewer (`index.html`, `viz.css`, `viz.js` are adapted from it; originally by Google) | Apache-2.0 | [`assets/ui/LICENSE-okf.md`](assets/ui/LICENSE-okf.md) carries the full text |
| Cytoscape.js | MIT | `assets/ui/vendor/cytoscape.min.js` |
| layout-base, cose-base, cytoscape-fcose (i-Vis Research Group, Bilkent University) | MIT (upstream repositories); `layout-base.js` also embeds an Apache-2.0 notice for part of its code | `assets/ui/vendor/` |
| marked | MIT | `assets/ui/vendor/marked.min.js` |
| DOMPurify | Apache-2.0 or MPL-2.0 (at your option) | `assets/ui/vendor/dompurify.min.js` |

[`assets/ui/vendor/README.md`](assets/ui/vendor/README.md) lists the exact version of
each vendored file (where the file states one), its upstream repository, and how to
update it. The licenses above are read from each file's own banner where it has one,
and from the upstream repository's license otherwise.

## Rust dependencies

The binary links Rust crates under their own licenses. `deny.toml` holds the
allowed-license list that CI enforces with `cargo deny check licenses`; run
`cargo tree` or `cargo deny list` for the full set in a given build.
