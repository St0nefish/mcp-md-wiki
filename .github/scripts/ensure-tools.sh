#!/usr/bin/env bash
# Installs, with apt, any of the named commands the self-hosted runner image lacks.
# GitHub-hosted runners shipped these; the ephemeral runner image does not guarantee them.
# Usage: ensure-tools.sh <cc|curl|git|jq|gh|shellcheck|docker>...
set -euo pipefail

sudo=()
if [[ $EUID -ne 0 ]]; then sudo=(sudo); fi

packages=()
for tool in "$@"; do
  case "$tool" in
    cc) command -v cc >/dev/null || packages+=(build-essential) ;;
    curl) command -v curl >/dev/null || packages+=(curl ca-certificates) ;;
    git) command -v git >/dev/null || packages+=(git) ;;
    jq) command -v jq >/dev/null || packages+=(jq) ;;
    gh) command -v gh >/dev/null || packages+=(gh) ;;
    shellcheck) command -v shellcheck >/dev/null || packages+=(shellcheck) ;;
    # The CLI and the buildx plugin only; the daemon is the dind sidecar (DOCKER_HOST).
    docker) docker buildx version >/dev/null 2>&1 || packages+=(docker.io docker-buildx) ;;
    *) echo "::error::ensure-tools.sh: unknown tool '${tool}'"; exit 1 ;;
  esac
done

if [[ ${#packages[@]} -gt 0 ]]; then
  echo "installing: ${packages[*]}"
  export DEBIAN_FRONTEND=noninteractive
  "${sudo[@]}" apt-get update
  "${sudo[@]}" apt-get install -y --no-install-recommends "${packages[@]}"
fi
