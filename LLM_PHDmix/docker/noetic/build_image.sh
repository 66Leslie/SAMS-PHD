#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

docker build \
  -t sphd:noetic \
  -f "${LLM_ROOT}/docker/noetic/Dockerfile" \
  "${LLM_ROOT}"
