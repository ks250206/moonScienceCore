#!/usr/bin/env bash
# MOON_CC_WRAPPER that upgrades MoonBit's default `-O2 -ffp-contract=off`
# on `--target native --release` to `-O3 -march=native` (auto-vectorizing
# Pure MoonBit FixedArray[Double] loops with AVX2 / AVX-512 / NEON + FMA).
#
# Set MOONSCI_STRICT_FP=1 to keep `-ffp-contract=off` (strict IEEE-754 rounding).
# Set MOONSCI_STATIC_BLAS=1 to also define -DMOONSCI_STATIC_BLAS and link -lopenblas.

set -euo pipefail

compiler="$1"
shift

is_compile=0
has_o2=0
args=()

for arg in "$@"; do
  if [[ "$arg" == "-c" ]]; then
    is_compile=1
  fi
  if [[ "$arg" == "-O2" ]]; then
    has_o2=1
    args+=("-O3" "-march=native")
    continue
  fi
  if [[ "$arg" == "-ffp-contract=off" && "${MOONSCI_STRICT_FP:-0}" != "1" ]]; then
    args+=("-ffp-contract=fast")
    continue
  fi
  args+=("$arg")
done

if [[ "$is_compile" == "1" && "$has_o2" == "1" ]]; then
  if [[ "${MOONSCI_STATIC_BLAS:-0}" == "1" ]]; then
    args+=("-DMOONSCI_STATIC_BLAS")
  fi
elif [[ "$is_compile" == "0" && "${MOONSCI_STATIC_BLAS:-0}" == "1" ]]; then
  args+=("-lopenblas")
fi

exec "$compiler" "${args[@]}"
