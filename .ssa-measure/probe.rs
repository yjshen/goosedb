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

use goose_exec::HashAggMode;
use goose_exec::test_utils::operators::hash_agg::{slot::AggSpec, table::I64AggTable};
use goose_ir::{DataType, Field, ScalarValue, Schema, col_ref, hash::hash_u64};
use goose_vector::{AlignedBuffer, FlatVector, Vector};
use std::{hint::black_box, sync::Arc, time::Instant};

fn run(n: usize, distinct: bool, sparse: bool, time: bool) {
    let name = format!(
        "{}_{}_{}",
        if sparse { "sparse" } else { "dense" },
        if distinct { "distinct" } else { "sum" },
        n
    );
    let schema = Schema::from_fields([Field::new("v", DataType::Int64, false)]);
    let arg = col_ref(schema.field(0));
    let mut exprs = vec![goose_ir::sum(arg.clone())];
    if distinct {
        exprs.push(goose_ir::count_distinct(arg));
    }
    let specs = Arc::new(
        exprs
            .iter()
            .map(|expr| AggSpec::from_expr(expr, &schema).unwrap())
            .collect::<Vec<_>>(),
    );
    let lookup = |t: &mut I64AggTable, k| {
        if k == 0 {
            t.find_or_insert_null()
        } else {
            t.find_or_insert(k as i64, hash_u64(k as u64))
        }
    };
    let choose = |k: usize| {
        if k == 0 {
            0
        } else {
            (hash_u64(k as u64) >> 48) as usize & 63
        }
    };
    let args = Vector::Flat(FlatVector::Int64 {
        values: AlignedBuffer::from_fn(2 * n, |i| (i % n) as i64 + 1),
        nulls: None,
    });
    let gids = (0..2 * n).map(|i| (i % n) as u32).collect::<Vec<_>>();
    let loops = if time {
        if n < 1024 { 256 } else { 16 }
    } else {
        1
    };
    let mut elapsed = 0u128;
    for round in 0..=loops {
        let mut table = I64AggTable::with_config(&DataType::Int64, specs.clone(), 2 * n);
        for k in 0..n {
            assert_eq!(lookup(&mut table, k) as usize, k);
        }
        for (col, spec) in table.accs.cols.iter_mut().zip(specs.iter()) {
            col.update_grouped(spec, &gids, &[], Some(&args));
        }
        let table = black_box(table);
        let start = Instant::now();
        let mut parts = if sparse {
            table.split_into_partitions_nonempty(64)
        } else {
            table
                .split_into_partitions(64)
                .into_iter()
                .enumerate()
                .collect::<Vec<_>>()
        };
        black_box(&parts);
        let dt = start.elapsed().as_nanos();
        if round > 0 {
            elapsed += dt;
            continue;
        }
        assert_eq!(parts.iter().map(|(_, t)| t.num_groups).sum::<usize>(), n);
        let mut h = 0xcbf29ce484222325u64;
        let mut seen = 0;
        for (id, t) in &mut parts {
            if t.num_groups == 0 {
                assert!(!sparse);
                continue;
            }
            let rows = t.num_groups;
            let values = t.accs.emit_columns(0, rows, HashAggMode::Single).unwrap();
            for k in (0..n).filter(|&k| choose(k) == *id) {
                let gid = lookup(t, k) as usize;
                assert_eq!(t.num_groups, rows);
                let expected = 2 * (k as i64 + 1);
                assert_eq!(values[0].get_scalar(gid), ScalarValue::Int64(expected));
                if distinct {
                    assert_eq!(values[1].get_scalar(gid), ScalarValue::Int64(1));
                }
                h = (h ^ expected as u64 ^ (*id as u64)).wrapping_mul(0x100000001b3);
                seen += 1;
            }
        }
        assert_eq!(seen, n);
        if !time {
            println!(
                "CHECK {name} rows={n} checksum={h:016x} partitions={}",
                parts.len()
            );
        }
    }
    if time {
        println!("TIME {name} ns={} loops={loops}", elapsed / loops as u128);
    }
}
fn main() {
    let mode = std::env::args().nth(1).unwrap();
    assert!(matches!(mode.as_str(), "time" | "check"));
    for sparse in [false, true] {
        for distinct in [false, true] {
            for n in [64, 8192] {
                run(n, distinct, sparse, mode == "time");
            }
        }
    }
}
