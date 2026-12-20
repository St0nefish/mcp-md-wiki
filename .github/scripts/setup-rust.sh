#!/usr/bin/env bash
# Installs the toolchain pinned in rust-toolchain.toml on the self-hosted runner, which has
# no Rust: rustup if missing, then `rustup toolchain install` (it reads the pin, channel
# and components, from rust-toolchain.toml in the working directory). The version is never
# named here. Puts cargo on PATH for the later steps of the job.
# Usage: setup-rust.sh   (from the repo root)
set -euo pipefail

"$(dirname "$0")/ensure-tools.sh" cc curl

export PATH="${HOME}/.cargo/bin:${PATH}"
if ! command -v rustup >/dev/null; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
    sh -s -- -y --default-toolchain none --profile minimal --no-modify-path
fi
if [[ -n "${GITHUB_PATH:-}" ]]; then
  echo "${HOME}/.cargo/bin" >> "$GITHUB_PATH"
fi

rustup toolchain install
rustc --version
cargo --version
