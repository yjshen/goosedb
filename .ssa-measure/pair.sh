#!/usr/bin/env bash
set -euo pipefail
rustup toolchain install 1.100.1 --profile minimal --no-self-update
git worktree add --detach "$RUNNER_TEMP/version" "$BASE_REV"
cd "$RUNNER_TEMP/version"
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 RUSTFLAGS="-D warnings"
test_file=crates/goose-exec/tests/unit/operators/hash_agg/numeric.rs
git show "$HEAD_REV:$test_file" >"$test_file"
rc=0
cargo test --locked -j3 -p goose-exec --features test-utils --test unit -- fused_agg_reports_expression_errors_before_charging_for_migration --test-threads 1 2>&1 | tee "$RUNNER_TEMP/ablated.log" || rc=$?
if [[ $rc -ne 0 ]] && grep -q 'test result: FAILED. 0 passed; 1 failed' "$RUNNER_TEMP/ablated.log" && grep -qE 'MemoryLimitExceeded|memory limit|Memory limit|Memory budget' "$RUNNER_TEMP/ablated.log"; then
  echo "Ablation reproduced the second reservation"
else
  echo "Ablation inconclusive, rc=$rc"
fi
git restore -- "$test_file"
git switch --detach "$HEAD_REV"
echo "Verifying $HEAD_REV"
cargo check --locked -j3 -p goose-exec --lib
cargo check --locked -j3 -p goose-exec --all-targets --all-features
cargo test --locked -j3 -p goose-exec --features test-utils --test unit --test behavior -- --test-threads 2
cargo test --locked -j3 -p goose-test-utils --test primitives_test -- --test-threads 2
cargo test --locked -j3 -p goose-distributed --test primitives_track1a_test -- --test-threads 2
