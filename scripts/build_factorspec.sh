#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/bin"
g++ -O3 -std=c++20 -march=native -pthread \
  "$ROOT/cpp/rigai_factorspec_server.cpp" \
  -o "$ROOT/bin/rigai_factorspec_server" \
  -lllama -lggml
"$ROOT/bin/rigai_factorspec_server" --self-test
