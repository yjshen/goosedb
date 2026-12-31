// Copyright 2026 GooseDB Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use goose_exec::test_utils::operators::hash_agg::HashAggExec;
use goose_exec::{ExecutionConfig, ExecutionContext, HashAggMode, MemoryPool, OperatorMetrics};
use goose_ir::{DataType, Field, GlobalContext, ScalarValue, Schema, col_ref, count_star};
use goose_vector::{AlignedBuffer, FlatVector, RowVector, Vector};
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let time = match std::env::args().nth(1).as_deref() {
        Some("check") => false,
        Some("time") => true,
        _ => panic!(),
    };
    let host = GlobalContext::isolated()
        .independent_runtime()
        .parallelism(1)
        .cgroup_memory_limit_bytes(None)
        .build();
    let _guard = host.enter();
    let config = ExecutionConfig::for_host(&host)
        .with_num_drivers(1)
        .with_batch_size(256);
    let catalog = Default::default();
    let schema = Arc::new(
        Schema::from_fields([
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ])
        .with_global_ids(),
    );
    let input = |start: usize, n: usize| {
        let col = |scale: i64| {
            Vector::Flat(FlatVector::Int64 {
                values: AlignedBuffer::from_fn(n, |i| (((start + i) % 8192) as i64) * scale),
                nulls: None,
            })
        };
        RowVector::new(schema.clone(), vec![col(1), col(-7)]).unwrap()
    };
    for width in [1_usize, 2] {
        for (kib, loops) in [(8192usize, 128_usize), (256, 24), (512, 96)] {
            let name = format!("spill{}_{}", width * 64, kib);
            if let Ok(selected) = std::env::var("ONLY_CASE")
                && selected != name
            {
                continue;
            }
            let groups = 8192usize;
            let n = 4 * groups;
            let inputs = [input(0, n)];
            let keys = schema.fields[..width].iter().map(col_ref).collect();
            let mut fields = schema.fields[..width].to_vec();
            fields.push(Field::new("n", DataType::Int64, false));
            fields.push(Field::new("s", DataType::Int64, true));
            let op = HashAggExec::new(
                keys,
                &[count_star(), goose_ir::sum(col_ref(schema.field(1)))],
                &schema,
                HashAggMode::Single,
                Arc::new(Schema::new(fields)),
                1,
                OperatorMetrics::new_arc(),
            )
            .unwrap();
            let mut elapsed = 0;
            for round in 0..=if time { loops } else { 0 } {
                let pool = MemoryPool::for_host(kib << 10, host.clone());
                let mut agg = op.clone().with_memory_pool(Some(&pool));
                agg.metrics = OperatorMetrics::new_arc();
                let agg = Arc::new(agg);
                let dir = tempfile::tempdir().unwrap();
                let disk = Arc::new(goose_io::DiskSpillRuntime::new(dir.path()));
                let ctx = ExecutionContext::local(&config, &catalog)
                    .with_memory_pool(pool.clone())
                    .with_spill_runtime(disk.clone());
                let batches = inputs.to_vec();
                let start = Instant::now();
                let out = black_box(agg.fused_merge(black_box(batches), &ctx).unwrap());
                let ns = start.elapsed().as_nanos();
                if round > 0 {
                    elapsed += ns;
                }
                assert_eq!(
                    out.iter().map(RowVector::active_rows).sum::<usize>(),
                    groups
                );
                if round == 0 {
                    let mut actual = vec![0; groups];
                    for batch in &out {
                        for row in batch.active_indices() {
                            let ScalarValue::Int64(k) = batch.column(0).get_scalar(row) else {
                                panic!()
                            };
                            if width == 2 {
                                assert_eq!(
                                    batch.column(1).get_scalar(row),
                                    ScalarValue::Int64(-7 * k)
                                );
                            }
                            let ScalarValue::Int64(count) = batch.column(width).get_scalar(row)
                            else {
                                panic!()
                            };
                            assert_eq!(
                                batch.column(width + 1).get_scalar(row),
                                ScalarValue::Int64(-28 * k)
                            );
                            assert_eq!(std::mem::replace(&mut actual[k as usize], count), 0);
                        }
                    }
                    let mut h = 0xcbf29ce484222325u64;
                    for (k, count) in actual.iter().enumerate() {
                        assert_eq!(*count, 4);
                        h = (h ^ (k as u64 * 3 + *count as u64)).wrapping_mul(0x100000001b3);
                    }
                    let bytes = goose_vector::SpillRuntime::bytes_spilled(&*disk);
                    if kib == 256 {
                        assert!(bytes > 0);
                    }
                    if !time {
                        println!(
                            "CHECK {name} rows={groups} checksum={h:016x} peak_bytes={} inputs={} spill_bytes={bytes} batches={}",
                            pool.peak_bytes(),
                            n,
                            agg.metrics
                                .batches_in
                                .load(std::sync::atomic::Ordering::Relaxed)
                        );
                    }
                }
                drop((agg, out, ctx));
                assert_eq!(pool.reserved_bytes(), 0);
            }
            if time {
                println!("TIME {name} ns={} loops={loops}", elapsed / loops as u128);
            }
        }
    }
}
