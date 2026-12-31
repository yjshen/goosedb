#!/usr/bin/env bash
set -euo pipefail
rustup toolchain install 1.100.1 --profile minimal --no-self-update
rustc -Vv
lscpu | grep -E '^(Architecture|Model name|Thread|Core|CPU\(s\))'
export CARGO_TARGET_DIR="$RUNNER_TEMP/target"
bin="$RUNNER_TEMP/ssa"
work="$RUNNER_TEMP/versions"
mkdir -p "$bin" "$work"
head -4 /sys/fs/cgroup/cpu.max || true
core=$(python3 -c 'import os; print(max(os.sched_getaffinity(0)))')
echo "PAIR base=$BASE_REV head=$HEAD_REV core=$core"
for side in base head; do
  if [[ $side = base ]]; then rev=$BASE_REV; else rev=$HEAD_REV; fi
  if [[ $side = base ]]; then
    git worktree add --detach "$work/version" "$rev"
  else
    git -C "$work/version" switch --detach "$rev"
  fi
  mkdir -p "$work/version/crates/goose-exec/examples"
  cp .ssa-measure/probe.rs "$work/version/crates/goose-exec/examples/ssa_probe.rs"
  (
    cd "$work/version"
    test "$(git rev-parse HEAD)" = "$rev"
    if [[ $side = head ]]; then
      cargo clean --release -p goose-exec
    fi
    cargo build -j 3 -p goose-exec --locked --features test-utils --release --example ssa_probe
    cp "$CARGO_TARGET_DIR/release/examples/ssa_probe" "$bin/$side"
  )
done
for side in base head; do
  echo "VALIDATE $side"
  taskset -c "$core" "$bin/$side" check | tee "$bin/$side-check"
  awk '/^CHECK / {for(i=3; i<=NF; i++) if ($i ~ /^checksum=/) print $2,$i}' "$bin/$side-check" > "$bin/$side-signatures"
  test -s "$bin/$side-signatures"
done
diff -u "$bin/base-signatures" "$bin/head-signatures"
for i in {1..8}; do
  order=(base head)
  if ((i % 2 == 0)); then order=(head base); fi
  for side in "${order[@]}"; do
    echo "SAMPLE $i $side"
    for name in spill64_8192 spill128_8192 spill64_256 spill128_256 spill64_512 spill128_512; do
      ONLY_CASE=$name taskset -c "$core" "$bin/$side" time
    done
  done
done


cd "$work/version"
test "$(git rev-parse HEAD)" = "$HEAD_REV"
echo "Checking packed state and the ordinary partial decoders"
cargo test --release --locked -j 3 -p goose-exec --features test-utils --test unit -- hash_agg::numeric:: hash_agg::slot:: spill_arbiter:: --test-threads 2
