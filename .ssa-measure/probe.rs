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

use std::hash::{DefaultHasher, Hasher};
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use goose_exec::test_utils::operators::hash_agg::HashAggExec;
use goose_exec::test_utils::primitives::AggregateOutcome;
use goose_exec::{ExecutionConfig, ExecutionContext, HashAggMode, MemoryPool, OperatorMetrics};
use goose_ir::{
    DataType, Expr, Field, GlobalContext, ScalarValue, Schema, avg, col_ref, count, count_star, sum,
};
use goose_vector::{AlignedBuffer, Bitmap, FlatVector, RowVector, SpillRuntime, Vector};

const ROWS: usize = 32_768;
const BUDGET: usize = 32 << 20;

#[derive(Clone, Copy)]
enum Query {
    Integer,
    DecimalSums,
    DecimalAverage(u8),
}

impl Query {
    fn name(self) -> &'static str {
        match self {
            Self::Integer => "i64_counts_sum",
            Self::DecimalSums => "dec18_dec38_sums",
            Self::DecimalAverage(18) => "dec18_sum_avg",
            Self::DecimalAverage(38) => "dec38_sum_avg",
            _ => unreachable!(),
        }
    }
}

// Coefficients are integer multiples of a quarter at scale 2. Power-of-two
// widening exercises the high limb and keeps the float reference exact.
fn factor(precision: u8) -> i128 {
    match precision {
        18 => 1,
        38 => 1i128 << 72,
        _ => unreachable!(),
    }
}

#[derive(Default, Clone)]
struct Expected {
    rows: i64,
    live: i64,
    total: i128,
}

impl Expected {
    fn result(&self, query: Query) -> Vec<ScalarValue> {
        let value = |v: ScalarValue| {
            if self.live == 0 {
                ScalarValue::Null(v.data_type())
            } else {
                v
            }
        };
        let decimal = |precision| {
            value(ScalarValue::Decimal128(
                self.total * 25 * factor(precision),
                38,
                2,
            ))
        };
        match query {
            Query::Integer => vec![
                ScalarValue::Int64(self.rows),
                ScalarValue::Int64(self.live),
                value(ScalarValue::Int64(self.total.try_into().unwrap())),
            ],
            Query::DecimalSums => vec![decimal(18), decimal(38)],
            Query::DecimalAverage(precision) => {
                // Both integers are exactly representable. The division is the
                // only rounding step, and the scaling is an exact binary shift.
                assert!(self.total.unsigned_abs() < 1 << 53);
                let avg = if self.live == 0 {
                    ScalarValue::Null(DataType::Float64)
                } else {
                    ScalarValue::Float64(
                        (self.total as f64 / self.live as f64) * (factor(precision) as f64 * 0.25),
                    )
                };
                vec![decimal(precision), avg]
            }
        }
    }
}

fn single_aggregate(schema: &Schema, keys: Vec<Expr>, exprs: &[Expr]) -> HashAggExec {
    let output = Schema::from_fields(
        keys.iter()
            .chain(exprs)
            .enumerate()
            .map(|(i, e)| Field::nullable(format!("a{i}"), e.get_type())),
    );
    HashAggExec::new(
        keys,
        exprs,
        schema,
        HashAggMode::Single,
        Arc::new(output),
        1,
        OperatorMetrics::new_arc(),
    )
    .unwrap()
}

fn prepare(
    query: Query,
    groups: usize,
    clustered: bool,
) -> (HashAggExec, RowVector, Vec<Vec<ScalarValue>>) {
    let nullable = groups == 8192;
    let group_key = |g: usize| {
        if nullable && g == groups - 1 {
            ScalarValue::Null(DataType::Int64)
        } else {
            ScalarValue::Int64(g as i64)
        }
    };
    let mut expected = vec![Expected::default(); groups];
    let mut keys = Vec::with_capacity(ROWS);
    let mut key_valid = Vec::with_capacity(ROWS);
    let mut values = Vec::with_capacity(ROWS);
    let mut valid = Vec::with_capacity(ROWS);
    for i in 0..ROWS {
        // Both layouts contain identical logical rows. At 8192 groups the
        // clustered form has 16 runs of four keys in every 64-lane tile.
        let (g, rep) = if clustered {
            (i / (ROWS / groups), i % (ROWS / groups))
        } else {
            (i % groups, i / groups)
        };
        let live = !nullable || (g != 0 && (g + rep) % 5 != 0);
        let mut x = ((g * 17 + rep * 31) % 8191) as i64 - 4095;
        if matches!(query, Query::Integer) {
            x += if rep % 2 == 0 {
                1i64 << 54
            } else {
                -(1i64 << 54)
            };
        }
        let state = &mut expected[g];
        state.rows += 1;
        if live {
            state.live += 1;
            state.total += i128::from(x);
        }
        keys.push(g as i64);
        key_valid.push(!nullable || g != groups - 1);
        values.push(x);
        valid.push(live);
    }
    let mut fields = vec![Field::new("k", DataType::Int64, nullable)];
    let mut cols = vec![Vector::Flat(FlatVector::Int64 {
        values: AlignedBuffer::from_slice(&keys),
        nulls: nullable.then(|| Bitmap::from_bools(&key_valid)),
    })];
    let nulls = nullable.then(|| Bitmap::from_bools(&valid));
    if matches!(query, Query::Integer) {
        fields.push(Field::new("x", DataType::Int64, nullable));
        cols.push(Vector::Flat(FlatVector::Int64 {
            values: AlignedBuffer::from_slice(&values),
            nulls,
        }));
    } else {
        let mut push = |precision| {
            fields.push(Field::new(
                format!("x{precision}"),
                DataType::Decimal(precision, 2),
                nullable,
            ));
            cols.push(Vector::Flat(FlatVector::Decimal128 {
                values: AlignedBuffer::from_fn(ROWS, |i| {
                    i128::from(values[i]) * 25 * factor(precision)
                }),
                precision,
                scale: 2,
                nulls: nulls.clone(),
            }));
        };
        if let Query::DecimalAverage(precision) = query {
            push(precision);
        } else {
            push(18);
            push(38);
        }
    }
    let schema = Arc::new(Schema::new(fields).with_global_ids());
    let x = col_ref(schema.field(1));
    let exprs = match query {
        Query::Integer => vec![count_star(), count(x.clone()), sum(x)],
        Query::DecimalSums => vec![sum(x), sum(col_ref(schema.field(2)))],
        Query::DecimalAverage(_) => vec![sum(x.clone()), avg(x)],
    };
    let group_by = if groups == 1 {
        vec![]
    } else {
        vec![col_ref(schema.field(0))]
    };
    let op = single_aggregate(&schema, group_by, &exprs);
    let input = RowVector::new(schema, cols).unwrap();
    let expected = expected
        .iter()
        .enumerate()
        .map(|(g, state)| {
            assert_eq!(state.rows as usize, ROWS / groups);
            assert_eq!(state.live == 0, nullable && g == 0);
            let mut row = state.result(query);
            if groups > 1 {
                row.insert(0, group_key(g));
            }
            row
        })
        .collect();
    (op, input, expected)
}

fn validate(out: &[RowVector], expected: &[Vec<ScalarValue>]) -> u64 {
    let mut digest = vec![None; expected.len()];
    for batch in out {
        for row in batch.active_indices() {
            let actual = batch.get_row(row);
            let g = if expected.len() == 1 {
                0
            } else {
                match &actual[0] {
                    ScalarValue::Int64(key) => usize::try_from(*key).unwrap(),
                    ScalarValue::Null(DataType::Int64) => expected.len() - 1,
                    key => panic!("unexpected key {key:?}"),
                }
            };
            assert!(digest[g].is_none(), "duplicate group {g}");
            assert_eq!(actual.len(), expected[g].len());
            let mut hash = DefaultHasher::new();
            for (value, want) in actual.iter().zip(&expected[g]) {
                assert_eq!(value.data_type(), want.data_type());
                assert!(value.bitwise_eq(want), "group {g}: {value:?} != {want:?}");
                value.bitwise_hash(&mut hash);
            }
            digest[g] = Some(hash.finish());
        }
    }
    digest.into_iter().fold(0xcbf29ce484222325, |h, row| {
        (h ^ row.expect("missing group")).wrapping_mul(0x100000001b3)
    })
}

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
    let mut cases = 0;
    for query in [
        Query::Integer,
        Query::DecimalSums,
        Query::DecimalAverage(18),
        Query::DecimalAverage(38),
    ] {
        let mut scatter = [None; 2];
        for (layout, groups, clustered, loops) in [
            ("global", 1, false, 512usize),
            ("scatter8", 8, false, 160),
            ("scatter8192", 8192, false, 64),
            ("runs8", 8, true, 256),
            ("runs8192", 8192, true, 96),
        ] {
            // AVG does not select segmented reduction on these revisions.
            if clustered && matches!(query, Query::DecimalAverage(_)) {
                continue;
            }
            cases += 1;
            let name = format!("{}_{}", query.name(), layout);
            let (op, input, expected) = prepare(query, groups, clustered);
            let pool = MemoryPool::for_host(BUDGET, host.clone());
            let route = Arc::new(op.clone().with_memory_pool(Some(&pool)));
            let mut sink = route
                .fused_sink(&input.schema, pool.clone())
                .expect("fusible");
            sink.ingest(input.clone(), None).unwrap();
            assert!(
                matches!(sink.finish().unwrap(), AggregateOutcome::Primitive(..)),
                "{name}"
            );
            drop(route);
            assert_eq!(pool.reserved_bytes(), 0);
            let dir = tempfile::tempdir().unwrap();
            let disk = Arc::new(goose_io::DiskSpillRuntime::new(dir.path()));
            let mut elapsed = 0u128;
            for round in 0..=if time { loops } else { 0 } {
                let pool = MemoryPool::for_host(BUDGET, host.clone());
                let mut agg = op.clone().with_memory_pool(Some(&pool));
                agg.metrics = OperatorMetrics::new_arc();
                let agg = Arc::new(agg);
                let ctx = ExecutionContext::local(&config, &catalog)
                    .with_memory_pool(pool.clone())
                    .with_spill_runtime(disk.clone());
                let batches = vec![input.clone()];
                let start = Instant::now();
                let out = black_box(agg.fused_merge(black_box(batches), &ctx).unwrap());
                let ns = start.elapsed().as_nanos();
                assert_eq!(
                    out.iter().map(RowVector::active_rows).sum::<usize>(),
                    groups
                );
                assert_eq!(disk.bytes_spilled(), 0);
                if round == 0 {
                    let h = validate(&out, &expected);
                    if groups != 1 {
                        let slot = &mut scatter[usize::from(groups == 8192)];
                        if clustered {
                            assert_eq!(*slot, Some(h));
                        } else {
                            *slot = Some(h);
                        }
                    }
                    let batches = agg.metrics.batches_in.load(Ordering::Relaxed);
                    assert_eq!(batches, 1);
                    if !time {
                        println!(
                            "CHECK {name} rows={groups} checksum={h:016x} peak_bytes={} inputs={ROWS} spill_bytes={} batches={batches}",
                            pool.peak_bytes(),
                            disk.bytes_spilled()
                        );
                    }
                } else {
                    elapsed += ns;
                }
                drop((agg, out, ctx));
                assert_eq!(pool.reserved_bytes(), 0);
            }
            if time {
                println!("TIME {name} ns={} loops={loops}", elapsed / loops as u128);
            }
        }
    }
    assert_eq!(cases, 16);
}
