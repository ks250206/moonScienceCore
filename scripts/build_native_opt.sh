#!/usr/bin/env bash
# Build, test, or benchmark moonScienceCore with:
#   1. native-opt: `--target native --release` + `-O3 -march=native` (AVX2/AVX-512/NEON)
#      via MOON_CC_WRAPPER=scripts/cc_native_opt.sh
#   2. llvm:       `--target llvm --release` (requires MoonBit nightly toolchain)
#
# Usage:
#   ./scripts/build_native_opt.sh [build|test|bench] [extra moon args...]
#   ./scripts/build_native_opt.sh llvm [build|test|bench] [extra moon args...]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.moon/bin:/usr/bin:/bin:$PATH"
export AR="${AR:-/usr/bin/ar}"
export CC="${CC:-/usr/bin/cc}"

MODE="native-opt"
if [[ "${1:-}" == "llvm" ]]; then
  MODE="llvm"
  shift
fi

SUBCMD="${1:-build}"
shift || true

if [[ "$MODE" == "llvm" ]]; then
  echo "[moonScienceCore] Running moon ${SUBCMD} --target llvm --release $*"
  TMP_LOG="$(mktemp)"
  trap 'rm -f "$TMP_LOG"' EXIT
  if ! moon "$SUBCMD" --target llvm --release "$@" 2>&1 | tee "$TMP_LOG"; then
    if grep -q "LLVM backend is disabled" "$TMP_LOG"; then
      echo ""
      echo "[moonScienceCore] NOTE: Installed moonc ($(moonc -v)) has the LLVM backend disabled."
      echo "  MoonBit's --target llvm backend requires the nightly toolchain:"
      echo "    moon upgrade --nightly"
      echo "  All packages (including blas/) are already configured with [\"native\", \"llvm\"] target support."
      exit 2
    fi
    exit 1
  fi
  exit 0
fi

# native-opt mode: use a separate target dir so -O3/-march=native artifacts never pollute default _build
export MOON_CC_WRAPPER="$REPO_ROOT/scripts/cc_native_opt.sh"
TARGET_DIR="${MOONSCI_OPT_TARGET_DIR:-$REPO_ROOT/_build_native_opt}"
echo "[moonScienceCore] Running moon ${SUBCMD} --target native --release (-O3 -march=native) -> ${TARGET_DIR}"
exec moon "$SUBCMD" --target native --release --target-dir "$TARGET_DIR" "$@"
