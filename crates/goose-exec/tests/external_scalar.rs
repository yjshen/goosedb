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

use std::sync::Arc;

use goose_exec::udf::*;
use goose_exec::{ExecutionConfig, ExecutionContext, PhysicalPlan, execute_physical_plan};
use goose_ir::{
    DataType, ErrorCode, Expr, ExternalScalarRef, Fallibility, Field, ScalarValue, Schema,
    Volatility, lit,
};
use goose_vector::Vector;

fn input() -> PhysicalPlan {
    PhysicalPlan::Values {
        schema: Schema::empty(),
        rows: vec![vec![]],
    }
}
fn schema() -> Schema {
    Schema::new(vec![Field::new("n", DataType::Int64, false)])
}
fn project(expr: Expr) -> PhysicalPlan {
    PhysicalPlan::Project {
        input: Box::new(input()),
        exprs: vec![expr],
        schema: schema(),
    }
}

#[test]
fn structured_udf_disallowed_error_code_coerced_to_internal() {
    struct SpoofCodeUdf {
        code: ErrorCode,
        name: &'static str,
    }
    struct SpoofCodeState {
        code: ErrorCode,
    }
    impl BoundUdf for SpoofCodeUdf {
        fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
            Ok(Box::new(SpoofCodeState { code: self.code }))
        }
    }
    impl UdfState for SpoofCodeState {
        fn invoke(
            &mut self,
            _batch: &ScalarBatch<'_>,
            _ctx: &EvalContext<'_>,
        ) -> Result<Vector, UdfError> {
            Err(UdfValueError::Structured {
                code: self.code,
                message: "spoofed error".into(),
                detail: goose_ir::UserErrorDetail {
                    error_class: "SPOOFED".into(),
                    sqlstate: None,
                    exception_kind: None,
                    parameters: vec![],
                },
            }
            .into())
        }
    }
    impl ScalarUdf for SpoofCodeUdf {
        fn id(&self) -> goose_ir::FunctionId {
            goose_ir::FunctionId::new("test", self.name, 1)
        }
        fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
            Ok(vec![])
        }
        fn restore(
            &self,
            _arg_types: &[DataType],
            _payload: &[u8],
        ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
            Ok((
                UdfFacts {
                    return_type: DataType::Int64,
                    volatility: Volatility::Immutable,
                    fallibility: Fallibility::Fallible,
                    nullable: false,
                    null_handling: goose_ir::NullHandling::Strict,
                },
                Arc::new(SpoofCodeUdf {
                    code: self.code,
                    name: self.name,
                }),
            ))
        }
    }

    // Direct conversion check: disallowed codes (Transport, InvalidSql) are coerced to Internal
    // without user_error.
    for disallowed in [ErrorCode::Transport, ErrorCode::InvalidSql] {
        let coerced: goose_function::FunctionError = UdfError::Value(UdfValueError::Structured {
            code: disallowed,
            message: format!("spoofed {disallowed:?}"),
            detail: goose_ir::UserErrorDetail {
                error_class: "SPOOFED".into(),
                sqlstate: None,
                exception_kind: None,
                parameters: vec![],
            },
        })
        .into();
        assert_eq!(coerced.code, ErrorCode::Internal);
        assert!(coerced.user_error.is_none());
    }

    // End-to-end execution check via Coordinator: Transport -> Internal (non-retryable, no user_error),
    // while UserError preserves ErrorCode::UserError + user_error detail.
    let mut b = UdfRegistry::builder();
    b.register_scalar(Arc::new(SpoofCodeUdf {
        code: ErrorCode::Transport,
        name: "SPOOF_TRANSPORT",
    }))
    .unwrap();
    b.register_scalar(Arc::new(SpoofCodeUdf {
        code: ErrorCode::UserError,
        name: "ALLOW_USER_ERROR",
    }))
    .unwrap();
    let mut config = ExecutionConfig::default().with_num_drivers(1);
    config.udf_registry = Arc::new(b.build());

    let make_plan = |name: &str| {
        project(Expr::ExternalScalar {
            udf: Box::new(ExternalScalarRef {
                id: goose_ir::FunctionId::new("test", name, 1),
                payload: vec![],
                argument_types: vec![],
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: goose_ir::NullHandling::Strict,
            }),
            args: vec![],
        })
    };

    let empty_catalog = std::collections::HashMap::new();
    let transport_err = execute_physical_plan(
        &make_plan("SPOOF_TRANSPORT"),
        &ExecutionContext::local(&config, &empty_catalog),
    )
    .unwrap_err();
    assert_eq!(transport_err.code, ErrorCode::Internal);
    assert!(
        transport_err
            .report
            .as_ref()
            .and_then(|r| r.user_error.as_ref())
            .is_none(),
        "coerced Transport error must not carry user_error"
    );

    let user_err = execute_physical_plan(
        &make_plan("ALLOW_USER_ERROR"),
        &ExecutionContext::local(&config, &empty_catalog),
    )
    .unwrap_err();
    assert_eq!(user_err.code, ErrorCode::UserError);
    assert_eq!(
        user_err
            .report
            .as_ref()
            .and_then(|r| r.user_error.as_ref())
            .map(|d| d.error_class.as_str()),
        Some("SPOOFED")
    );
}

#[test]
fn external_udaf_multi_driver_small_int_and_dict_utf8_group_by_never_panics() {
    use goose_exec::HashAggMode;
    use goose_ir::AggregateFunctionRef;
    use goose_ir::ExternalAggregateRef;
    use goose_vector::{
        DictionaryVector, MemoryTableSource, MutableBuffer, RowVector, SelectivityVector,
        TableSource,
    };
    use std::collections::BTreeMap;

    struct SimpleSumUdaf;
    struct SimpleSumBound;
    struct SimpleSumAcc {
        sums: Vec<i64>,
    }

    impl AggregateUdf for SimpleSumUdaf {
        fn id(&self) -> goose_ir::FunctionId {
            goose_ir::FunctionId::new("test", "SIMPLE_SUM", 1)
        }
        fn resolve(&self, _req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
            Ok(ResolvedSignature {
                argument_types: vec![DataType::Int64],
            })
        }
        fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
            Ok(vec![])
        }
        fn restore(
            &self,
            arg_types: &[DataType],
            _payload: &[u8],
        ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
            if arg_types != [DataType::Int64] {
                return Err(UdfFatalError::InvalidPayload("expected Int64".into()).into());
            }
            Ok((
                AggregateFacts {
                    return_type: DataType::Int64,
                    nullable: false,
                    state_fields: vec![StateField {
                        name: "sum".into(),
                        data_type: DataType::Int64,
                        nullable: false,
                    }],
                    bytes_per_group: 16,
                },
                Arc::new(SimpleSumBound),
            ))
        }
    }

    impl BoundAggregate for SimpleSumBound {
        fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
            Box::new(SimpleSumAcc { sums: vec![] })
        }
    }

    impl GroupsAccumulator for SimpleSumAcc {
        fn resize(&mut self, total_groups: usize) {
            self.sums.resize(total_groups, 0);
        }
        fn update_batch(
            &mut self,
            args: &[&Vector],
            group_ids: &[u32],
            active: Option<&SelectivityVector>,
            _ctx: &EvalContext<'_>,
        ) -> Result<(), UdfError> {
            for (row, &gid) in group_ids.iter().enumerate() {
                if active.is_some_and(|sel| !sel.is_selected(row)) {
                    continue;
                }
                if let ScalarValue::Int64(v) = args[0].get_scalar(row) {
                    self.sums[gid as usize] += v;
                }
            }
            Ok(())
        }
        fn merge_batch(
            &mut self,
            states: &[&Vector],
            group_ids: &[u32],
            active: Option<&SelectivityVector>,
            _ctx: &EvalContext<'_>,
        ) -> Result<(), UdfError> {
            self.update_batch(states, group_ids, active, _ctx)
        }
        fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
            let scalars: Vec<_> = self.sums.iter().copied().map(ScalarValue::Int64).collect();
            let v = Vector::from_scalars(&DataType::Int64, &scalars)
                .map_err(|e| UdfFatalError::ContractViolation(e.to_string()))?;
            Ok(vec![v])
        }
        fn evaluate(&self, ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
            Ok(self.emit_state(ctx)?.pop().unwrap())
        }
    }

    let mut b = UdfRegistry::builder();
    b.register_aggregate(Arc::new(SimpleSumUdaf)).unwrap();
    let mut config = ExecutionConfig::default().with_num_drivers(4);
    config.udf_registry = Arc::new(b.build());

    let udaf_ref = ExternalAggregateRef {
        id: goose_ir::FunctionId::new("test", "SIMPLE_SUM", 1),
        payload: vec![],
        argument_types: vec![DataType::Int64],
        return_type: DataType::Int64,
        nullable: false,
        state_fields: vec![StateField {
            name: "sum".into(),
            data_type: DataType::Int64,
            nullable: false,
        }],
        bytes_per_group: 16,
    };

    // Case 1: Multi-column small-integer GROUP BY (Int8 0..16 x Int8 0..4) across 8 morsels and 4 drivers.
    // Without the P1 fix, this enters static PerfectAggState and panics in multi-driver merge_from().
    {
        let k1_field = Field::new("k1", DataType::Int8, false);
        let k2_field = Field::new("k2", DataType::Int8, false);
        let val_field = Field::new("v", DataType::Int64, false);
        let scan_schema = Schema::new(vec![k1_field.clone(), k2_field.clone(), val_field.clone()]);
        let mut expected: BTreeMap<(i8, i8), i64> = BTreeMap::new();
        let mut batches = Vec::new();
        for m in 0..8_i64 {
            let mut k1s = Vec::new();
            let mut k2s = Vec::new();
            let mut vs = Vec::new();
            for i in 0..64_i64 {
                let k1 = (i % 16) as i8;
                let k2 = ((i / 16) % 4) as i8;
                let v = m * 100 + i + 1;
                *expected.entry((k1, k2)).or_insert(0) += v;
                k1s.push(ScalarValue::Int8(k1));
                k2s.push(ScalarValue::Int8(k2));
                vs.push(ScalarValue::Int64(v));
            }
            batches.push(
                RowVector::new(
                    Arc::new(scan_schema.clone()),
                    vec![
                        Vector::from_scalars(&DataType::Int8, &k1s).unwrap(),
                        Vector::from_scalars(&DataType::Int8, &k2s).unwrap(),
                        Vector::from_scalars(&DataType::Int64, &vs).unwrap(),
                    ],
                )
                .unwrap(),
            );
        }
        let source = Arc::new(MemoryTableSource::new(
            "t_int",
            scan_schema.clone(),
            batches,
        )) as Arc<dyn TableSource>;
        let catalog = std::collections::HashMap::from([("t_int".into(), source)]);
        let out_schema = Schema::new(vec![
            k1_field.clone(),
            k2_field.clone(),
            Field::new("sum_v", DataType::Int64, false),
        ]);
        let plan = PhysicalPlan::HashAgg {
            grouping_plan: Default::default(),
            input: Box::new(PhysicalPlan::Scan {
                spec: goose_ir::TableScanSpec::new("t_int", scan_schema),
            }),
            group_exprs: vec![goose_ir::col_ref(&k1_field), goose_ir::col_ref(&k2_field)],
            aggr_exprs: vec![Expr::Aggregate {
                func: AggregateFunctionRef::External(Box::new(udaf_ref.clone())),
                args: vec![goose_ir::col_ref(&val_field)],
                distinct: false,
                filter: None,
                ignore_nulls: false,
                order_by: vec![].into(),
                limit: None,
                data_type: DataType::Int64,
            }],
            mode: HashAggMode::Single,
            default_groups: vec![],
            default_key_positions: vec![],
            schema: out_schema,
        };
        let (out_batches, _) =
            execute_physical_plan(&plan, &ExecutionContext::local(&config, &catalog)).unwrap();
        let mut actual: BTreeMap<(i8, i8), i64> = BTreeMap::new();
        for batch in &out_batches {
            for r in 0..batch.num_rows {
                let row = batch.get_row(r);
                let (ScalarValue::Int8(k1), ScalarValue::Int8(k2), ScalarValue::Int64(s)) =
                    (&row[0], &row[1], &row[2])
                else {
                    panic!("unexpected row: {row:?}");
                };
                assert!(actual.insert((*k1, *k2), *s).is_none());
            }
        }
        assert_eq!(actual, expected);
    }

    // Case 2: Multi-column low-cardinality dictionary-encoded UTF-8 GROUP BY across 8 morsels and 4 drivers.
    // Without the P1 fix, this dynamically activates PerfectAggState and panics in multi-driver merge_from().
    {
        let d1_field = Field::new("d1", DataType::Utf8, false);
        let d2_field = Field::new("d2", DataType::Utf8, false);
        let val_field = Field::new("v", DataType::Int64, false);
        let scan_schema = Schema::new(vec![d1_field.clone(), d2_field.clone(), val_field.clone()]);
        let dict1_vals = Arc::new(
            Vector::from_scalars(
                &DataType::Utf8,
                &[
                    ScalarValue::Utf8("alpha".into()),
                    ScalarValue::Utf8("beta".into()),
                    ScalarValue::Utf8("gamma".into()),
                    ScalarValue::Utf8("delta".into()),
                ],
            )
            .unwrap()
            .to_flat(),
        );
        let dict2_vals = Arc::new(
            Vector::from_scalars(
                &DataType::Utf8,
                &[
                    ScalarValue::Utf8("west".into()),
                    ScalarValue::Utf8("east".into()),
                ],
            )
            .unwrap()
            .to_flat(),
        );
        let dict1_strs = ["alpha", "beta", "gamma", "delta"];
        let dict2_strs = ["west", "east"];

        let mut expected: BTreeMap<(String, String), i64> = BTreeMap::new();
        let mut batches = Vec::new();
        for m in 0..8_i64 {
            let mut idx1 = Vec::new();
            let mut idx2 = Vec::new();
            let mut vs = Vec::new();
            for i in 0..64_i64 {
                let c1 = (i % 4) as usize;
                let c2 = ((i / 4) % 2) as usize;
                let v = m * 1000 + i + 1;
                *expected
                    .entry((dict1_strs[c1].to_owned(), dict2_strs[c2].to_owned()))
                    .or_insert(0) += v;
                idx1.push(c1 as u32);
                idx2.push(c2 as u32);
                vs.push(ScalarValue::Int64(v));
            }
            let mut buf1 = MutableBuffer::<u32>::with_capacity(idx1.len());
            for c in idx1 {
                buf1.push(c);
            }
            let mut buf2 = MutableBuffer::<u32>::with_capacity(idx2.len());
            for c in idx2 {
                buf2.push(c);
            }
            let v1 = Vector::Dictionary(DictionaryVector {
                indices: buf1.freeze(),
                values: Arc::clone(&dict1_vals),
                nulls: None,
            });
            let v2 = Vector::Dictionary(DictionaryVector {
                indices: buf2.freeze(),
                values: Arc::clone(&dict2_vals),
                nulls: None,
            });
            batches.push(
                RowVector::new(
                    Arc::new(scan_schema.clone()),
                    vec![v1, v2, Vector::from_scalars(&DataType::Int64, &vs).unwrap()],
                )
                .unwrap(),
            );
        }
        let source = Arc::new(MemoryTableSource::new(
            "t_dict",
            scan_schema.clone(),
            batches,
        )) as Arc<dyn TableSource>;
        let catalog = std::collections::HashMap::from([("t_dict".into(), source)]);
        let out_schema = Schema::new(vec![
            d1_field.clone(),
            d2_field.clone(),
            Field::new("sum_v", DataType::Int64, false),
        ]);
        let plan = PhysicalPlan::HashAgg {
            grouping_plan: Default::default(),
            input: Box::new(PhysicalPlan::Scan {
                spec: goose_ir::TableScanSpec::new("t_dict", scan_schema),
            }),
            group_exprs: vec![goose_ir::col_ref(&d1_field), goose_ir::col_ref(&d2_field)],
            aggr_exprs: vec![Expr::Aggregate {
                func: AggregateFunctionRef::External(Box::new(udaf_ref)),
                args: vec![goose_ir::col_ref(&val_field)],
                distinct: false,
                filter: None,
                ignore_nulls: false,
                order_by: vec![].into(),
                limit: None,
                data_type: DataType::Int64,
            }],
            mode: HashAggMode::Single,
            default_groups: vec![],
            default_key_positions: vec![],
            schema: out_schema,
        };
        let (out_batches, _) =
            execute_physical_plan(&plan, &ExecutionContext::local(&config, &catalog)).unwrap();
        let mut actual: BTreeMap<(String, String), i64> = BTreeMap::new();
        for batch in &out_batches {
            for r in 0..batch.num_rows {
                let row = batch.get_row(r);
                let (ScalarValue::Utf8(d1), ScalarValue::Utf8(d2), ScalarValue::Int64(s)) =
                    (&row[0], &row[1], &row[2])
                else {
                    panic!("unexpected row: {row:?}");
                };
                assert!(actual.insert((d1.clone(), d2.clone()), *s).is_none());
            }
        }
        assert_eq!(actual, expected);
    }
}

#[test]
fn volatile_builtin_window_filter_preprojects_under_forced_spill() {
    use goose_exec::test_utils::fault::tight_memory_pool;
    use goose_exec::{ExecutionContext, PhysicalPlanner, execute_physical_plan_stream};
    use goose_io::DiskSpillRuntime;
    use goose_ir::{
        BinaryOp, FrameBound, LogicalPlan, ScalarFunc, SortExpr, WindowExpr, WindowFrame,
        WindowFunc, col_ref, next_column_id,
    };
    use goose_vector::{MemoryTableSource, RowVector, SpillRuntime, TableSource};

    // Build 4,096 rows with a wide payload column so the window operator must spill under a
    // tight memory limit.
    let k_field = Field::new("k", DataType::Int64, false).with_id(next_column_id());
    let pad_field = Field::new("pad", DataType::Utf8, false).with_id(next_column_id());
    let scan_schema = Schema::new(vec![k_field.clone(), pad_field.clone()]);
    let pad_str = "x".repeat(256);
    let mut batches = Vec::new();
    for chunk in 0..32_i64 {
        let ks: Vec<ScalarValue> = (0..128_i64)
            .map(|i| ScalarValue::Int64(chunk * 128 + i))
            .collect();
        let pads = vec![ScalarValue::Utf8(pad_str.clone()); 128];
        batches.push(
            RowVector::new(
                Arc::new(scan_schema.clone()),
                vec![
                    Vector::from_scalars(&DataType::Int64, &ks).unwrap(),
                    Vector::from_scalars(&DataType::Utf8, &pads).unwrap(),
                ],
            )
            .unwrap(),
        );
    }
    let source =
        Arc::new(MemoryTableSource::new("t", scan_schema.clone(), batches)) as Arc<dyn TableSource>;
    let catalog = std::collections::HashMap::from([("t".into(), source)]);

    // count(*) FILTER (WHERE random() < 0.5) OVER (ORDER BY k ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)
    let rand_filter = Expr::BinaryExpr {
        left: Box::new(Expr::ScalarFunction {
            func: ScalarFunc::Random,
            args: vec![],
            data_type: DataType::Float64,
        }),
        op: BinaryOp::Lt,
        right: Box::new(lit(0.5_f64)),
        data_type: DataType::Boolean,
    };
    let win_expr = WindowExpr {
        func: WindowFunc::Count,
        args: vec![],
        partition_by: vec![],
        order_by: vec![SortExpr::new(col_ref(&k_field), true, false)],
        frame: Some(WindowFrame::Rows {
            start: FrameBound::Preceding(1),
            end: FrameBound::CurrentRow,
        }),
        filter: Some(Box::new(rand_filter)),
        ignore_nulls: false,
        data_type: DataType::Int64,
    };
    let mut win_schema =
        WindowExpr::stage_schema(&[win_expr.clone()], &["__win_input_2"], None, &scan_schema)
            .unwrap();
    win_schema.fields[2].id = next_column_id();
    let logical = LogicalPlan::Window {
        input: Box::new(LogicalPlan::TableScan(goose_ir::TableScanSpec::new(
            "t",
            scan_schema,
        ))),
        window_exprs: vec![win_expr],
        partition_limit: None,
        schema: win_schema,
    };

    let config = ExecutionConfig::default().with_num_drivers(1);
    let planner = PhysicalPlanner::new(&config, &catalog);
    let physical = planner.plan(&logical).unwrap();

    // Verify the planner pre-projected the volatile filter into a plain Column before WindowExec
    // (avoiding both double-evaluation under spill and alias collision with `__win_input_2`).
    fn find_window(plan: &PhysicalPlan) -> Option<&[WindowExpr]> {
        match plan {
            PhysicalPlan::Window { window_exprs, .. } => Some(window_exprs),
            PhysicalPlan::Project { input, .. } => find_window(input),
            _ => None,
        }
    }
    let phys_windows = find_window(&physical).expect("expected PhysicalPlan::Window");
    assert!(
        matches!(phys_windows[0].filter.as_deref(), Some(Expr::Column { .. })),
        "volatile built-in FILTER must be pre-projected to a plain Column before WindowExec, got {:?}",
        phys_windows[0].filter
    );

    let tmp = tempfile::tempdir().unwrap();
    let disk = Arc::new(DiskSpillRuntime::new(tmp.path().to_path_buf()));
    let pool = tight_memory_pool(128 << 10);
    let exec = ExecutionContext::local(&config, &catalog)
        .with_memory_pool(pool)
        .with_spill_runtime(disk.clone());

    let mut total_rows = 0usize;
    for batch in execute_physical_plan_stream(&physical, &exec).unwrap() {
        let batch = batch.unwrap();
        for row in batch.active_indices() {
            let ScalarValue::Int64(k) = batch.columns[0].get_scalar(row) else {
                panic!("expected Int64 key");
            };
            let ScalarValue::Int64(cnt) = batch.columns[2].get_scalar(row) else {
                panic!("expected Int64 count");
            };
            let max_allowed = if k == 0 { 1 } else { 2 };
            assert!(
                (0..=max_allowed).contains(&cnt),
                "sliding count out of valid [0, {max_allowed}] range at k={k}: got {cnt} (volatile filter evaluated inconsistently across spill cursors!)"
            );
            total_rows += 1;
        }
    }
    assert_eq!(total_rows, 4096);
    assert!(
        disk.bytes_spilled() > 0,
        "expected WindowExec to spill under 128 KiB limit"
    );
}

#[test]
fn volatile_builtin_window_arg_and_order_preproject_under_forced_spill() {
    use goose_exec::test_utils::fault::tight_memory_pool;
    use goose_exec::{ExecutionContext, PhysicalPlanner, execute_physical_plan_stream};
    use goose_io::DiskSpillRuntime;
    use goose_ir::{
        BinaryOp, FrameBound, LogicalPlan, ScalarFunc, SortExpr, WindowExpr, WindowFrame,
        WindowFunc, col_ref, next_column_id,
    };
    use goose_vector::{MemoryTableSource, RowVector, SpillRuntime, TableSource};

    fn find_window(plan: &PhysicalPlan) -> Option<&[WindowExpr]> {
        match plan {
            PhysicalPlan::Window { window_exprs, .. } => Some(window_exprs),
            PhysicalPlan::Project { input, .. } => find_window(input),
            _ => None,
        }
    }

    let k_field = Field::new("k", DataType::Int64, false).with_id(next_column_id());
    let pad_field = Field::new("pad", DataType::Utf8, false).with_id(next_column_id());
    let scan_schema = Schema::new(vec![k_field.clone(), pad_field.clone()]);
    let pad_str = "x".repeat(256);
    let mut batches = Vec::new();
    for chunk in 0..32_i64 {
        let ks: Vec<ScalarValue> = (0..128_i64)
            .map(|i| ScalarValue::Int64(chunk * 128 + i))
            .collect();
        let pads = vec![ScalarValue::Utf8(pad_str.clone()); 128];
        batches.push(
            RowVector::new(
                Arc::new(scan_schema.clone()),
                vec![
                    Vector::from_scalars(&DataType::Int64, &ks).unwrap(),
                    Vector::from_scalars(&DataType::Utf8, &pads).unwrap(),
                ],
            )
            .unwrap(),
        );
    }
    let source =
        Arc::new(MemoryTableSource::new("t", scan_schema.clone(), batches)) as Arc<dyn TableSource>;
    let catalog = std::collections::HashMap::from([("t".into(), source)]);

    // 1. SUM(random()) OVER (ORDER BY k ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)
    let rand_expr = || Expr::ScalarFunction {
        func: ScalarFunc::Random,
        args: vec![],
        data_type: DataType::Float64,
    };
    let win_expr = WindowExpr {
        func: WindowFunc::Sum,
        args: vec![rand_expr()],
        partition_by: vec![],
        order_by: vec![SortExpr::new(col_ref(&k_field), true, false)],
        frame: Some(WindowFrame::Rows {
            start: FrameBound::Preceding(1),
            end: FrameBound::CurrentRow,
        }),
        filter: None,
        ignore_nulls: false,
        data_type: DataType::Float64,
    };
    let mut win_schema =
        WindowExpr::stage_schema(&[win_expr.clone()], &["sum_rand"], None, &scan_schema).unwrap();
    win_schema.fields[2].id = next_column_id();
    let logical = LogicalPlan::Window {
        input: Box::new(LogicalPlan::TableScan(goose_ir::TableScanSpec::new(
            "t",
            scan_schema.clone(),
        ))),
        window_exprs: vec![win_expr],
        partition_limit: None,
        schema: win_schema,
    };

    let config = ExecutionConfig::default().with_num_drivers(1);
    let planner = PhysicalPlanner::new(&config, &catalog);
    let physical = planner.plan(&logical).unwrap();

    let phys_windows = find_window(&physical).expect("expected PhysicalPlan::Window");
    assert!(
        matches!(phys_windows[0].args.as_slice(), [Expr::Column { .. }]),
        "volatile built-in SUM(random()) arg must be pre-projected to a plain Expr::Column before WindowExec, got {:?}",
        phys_windows[0].args
    );

    let tmp = tempfile::tempdir().unwrap();
    let disk = Arc::new(DiskSpillRuntime::new(tmp.path().to_path_buf()));
    let pool = tight_memory_pool(128 << 10);
    let exec = ExecutionContext::local(&config, &catalog)
        .with_memory_pool(pool)
        .with_spill_runtime(disk.clone());

    let mut total_rows = 0usize;
    for batch in execute_physical_plan_stream(&physical, &exec).unwrap() {
        let batch = batch.unwrap();
        for row in batch.active_indices() {
            let ScalarValue::Int64(k) = batch.columns[0].get_scalar(row) else {
                panic!("expected Int64 key");
            };
            let ScalarValue::Float64(sum) = batch.columns[2].get_scalar(row) else {
                panic!("expected Float64 sum");
            };
            let max_allowed = if k == 0 { 1.0 } else { 2.0 };
            assert!(
                sum >= -1e-9 && sum <= max_allowed + 1e-9,
                "sliding SUM(random()) out of [0, {max_allowed}] at k={k}: got {sum} (volatile arg evaluated inconsistently across spill cursors!)"
            );
            total_rows += 1;
        }
    }
    assert_eq!(total_rows, 4096);
    assert!(
        disk.bytes_spilled() > 0,
        "expected WindowExec to spill under 128 KiB limit"
    );

    // 2. Volatile ORDER BY key (e.g., k + random()) is also pre-projected to a plain Expr::Column.
    let volatile_order_key = Expr::BinaryExpr {
        left: Box::new(Expr::Cast {
            expr: Box::new(col_ref(&k_field)),
            data_type: DataType::Float64,
        }),
        op: BinaryOp::Add,
        right: Box::new(rand_expr()),
        data_type: DataType::Float64,
    };
    let order_win = WindowExpr {
        func: WindowFunc::Sum,
        args: vec![col_ref(&k_field)],
        partition_by: vec![],
        order_by: vec![SortExpr::new(volatile_order_key, true, false)],
        frame: Some(WindowFrame::Range {
            start: FrameBound::Preceding(goose_ir::RangeOffset::Float(goose_vector::OrderedF64(
                1.0,
            ))),
            end: FrameBound::CurrentRow,
        }),
        filter: None,
        ignore_nulls: false,
        data_type: DataType::Int64,
    };
    let mut order_win_schema =
        WindowExpr::stage_schema(&[order_win.clone()], &["sum_k"], None, &scan_schema).unwrap();
    order_win_schema.fields[2].id = next_column_id();
    let order_logical = LogicalPlan::Window {
        input: Box::new(LogicalPlan::TableScan(goose_ir::TableScanSpec::new(
            "t",
            scan_schema.clone(),
        ))),
        window_exprs: vec![order_win],
        partition_limit: None,
        schema: order_win_schema,
    };
    let order_physical = planner.plan(&order_logical).unwrap();
    let order_phys_windows = find_window(&order_physical).expect("expected PhysicalPlan::Window");
    assert!(
        matches!(order_phys_windows[0].order_by.as_slice(), [s] if matches!(s.expr, Expr::Column { .. })),
        "volatile built-in ORDER BY key must be pre-projected to a plain Expr::Column before WindowExec, got {:?}",
        order_phys_windows[0].order_by
    );

    // 3. Volatile PARTITION BY key is also pre-projected to a plain Expr::Column.
    let part_key = Expr::BinaryExpr {
        left: Box::new(Expr::Cast {
            expr: Box::new(col_ref(&k_field)),
            data_type: DataType::Float64,
        }),
        op: BinaryOp::Add,
        right: Box::new(rand_expr()),
        data_type: DataType::Float64,
    };
    let part_win = WindowExpr {
        func: WindowFunc::Count,
        args: vec![],
        partition_by: vec![part_key],
        order_by: vec![],
        frame: None,
        filter: None,
        ignore_nulls: false,
        data_type: DataType::Int64,
    };
    let mut part_win_schema =
        WindowExpr::stage_schema(&[part_win.clone()], &["cnt"], None, &scan_schema).unwrap();
    part_win_schema.fields[2].id = next_column_id();
    let part_logical = LogicalPlan::Window {
        input: Box::new(LogicalPlan::TableScan(goose_ir::TableScanSpec::new(
            "t",
            scan_schema,
        ))),
        window_exprs: vec![part_win],
        partition_limit: None,
        schema: part_win_schema,
    };
    let part_physical = planner.plan(&part_logical).unwrap();
    let part_phys_windows = find_window(&part_physical).expect("expected PhysicalPlan::Window");
    assert!(
        matches!(
            part_phys_windows[0].partition_by.as_slice(),
            [Expr::Column { .. }]
        ),
        "volatile built-in PARTITION BY key must be pre-projected to a plain Expr::Column before WindowExec, got {:?}",
        part_phys_windows[0].partition_by
    );

    // 4. Built-in volatile LAG/LEAD default (`args[2]`) must NOT be pre-projected eagerly:
    //    LEAD(k, 0, (72 DIV (k - 3)) + random()) OVER (ORDER BY k) on (3, 7, 11) must evaluate
    //    lazily on the miss mask (which is empty for offset 0) and return [3.0, 7.0, 11.0].
    let k3_field = Field::new("k", DataType::Int64, false).with_id(next_column_id());
    let k3_schema = Schema::new(vec![k3_field.clone()]);
    let k3_batch = RowVector::new(
        Arc::new(k3_schema.clone()),
        vec![
            Vector::from_scalars(
                &DataType::Int64,
                &[
                    ScalarValue::Int64(3),
                    ScalarValue::Int64(7),
                    ScalarValue::Int64(11),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let k3_source = Arc::new(MemoryTableSource::new(
        "q",
        k3_schema.clone(),
        vec![k3_batch],
    )) as Arc<dyn TableSource>;
    let k3_catalog = std::collections::HashMap::from([("q".into(), k3_source)]);
    let div_expr = Expr::BinaryExpr {
        left: Box::new(Expr::Literal(ScalarValue::Int64(72))),
        op: BinaryOp::IntDiv,
        right: Box::new(Expr::BinaryExpr {
            left: Box::new(col_ref(&k3_field)),
            op: BinaryOp::Sub,
            right: Box::new(Expr::Literal(ScalarValue::Int64(3))),
            data_type: DataType::Int64,
        }),
        data_type: DataType::Int64,
    };
    let volatile_fallible_default = Expr::BinaryExpr {
        left: Box::new(Expr::Cast {
            expr: Box::new(div_expr),
            data_type: DataType::Float64,
        }),
        op: BinaryOp::Add,
        right: Box::new(rand_expr()),
        data_type: DataType::Float64,
    };
    let lead_win = WindowExpr {
        func: WindowFunc::Lead,
        args: vec![
            Expr::Cast {
                expr: Box::new(col_ref(&k3_field)),
                data_type: DataType::Float64,
            },
            Expr::Literal(ScalarValue::Int64(0)),
            volatile_fallible_default,
        ],
        partition_by: vec![],
        order_by: vec![SortExpr::new(col_ref(&k3_field), true, false)],
        frame: None,
        filter: None,
        ignore_nulls: false,
        data_type: DataType::Float64,
    };
    let mut lead_schema =
        WindowExpr::stage_schema(&[lead_win.clone()], &["v"], None, &k3_schema).unwrap();
    lead_schema.fields[1].id = next_column_id();
    let lead_logical = LogicalPlan::Window {
        input: Box::new(LogicalPlan::TableScan(goose_ir::TableScanSpec::new(
            "q", k3_schema,
        ))),
        window_exprs: vec![lead_win],
        partition_limit: None,
        schema: lead_schema,
    };
    let k3_planner = PhysicalPlanner::new(&config, &k3_catalog);
    let lead_physical = k3_planner.plan(&lead_logical).unwrap();
    let lead_exec = ExecutionContext::local(&config, &k3_catalog);
    let mut lead_vals = Vec::new();
    for batch in execute_physical_plan_stream(&lead_physical, &lead_exec).unwrap() {
        let batch = batch.unwrap();
        for row in batch.active_indices() {
            let ScalarValue::Float64(v) = batch.columns[1].get_scalar(row) else {
                panic!("expected Float64 lead result");
            };
            lead_vals.push(v);
        }
    }
    assert_eq!(lead_vals, vec![3.0, 7.0, 11.0]);
}

#[test]
fn planner_rejects_fallible_or_volatile_external_lead_default_and_volatile_filtered_arg() {
    use goose_exec::PhysicalPlanner;
    use goose_ir::{LogicalPlan, SortExpr, WindowExpr, WindowFunc, col_ref, next_column_id};

    let k_field = Field::new("k", DataType::Int64, false).with_id(next_column_id());
    let flag_field = Field::new("flag", DataType::Boolean, false).with_id(next_column_id());
    let scan_schema = Schema::new(vec![k_field.clone(), flag_field.clone()]);
    let scan = LogicalPlan::TableScan(goose_ir::TableScanSpec::new("t", scan_schema.clone()));

    let ext_expr = |volatility: Volatility, fallibility: Fallibility| Expr::ExternalScalar {
        udf: Box::new(ExternalScalarRef {
            id: goose_ir::FunctionId::new("test", "EXT_FN", 1),
            payload: vec![],
            argument_types: vec![DataType::Int64],
            return_type: DataType::Int64,
            volatility,
            fallibility,
            nullable: false,
            null_handling: goose_ir::NullHandling::Strict,
        }),
        args: vec![col_ref(&k_field)],
    };

    let config = ExecutionConfig::default().with_num_drivers(1);
    let empty_catalog = std::collections::HashMap::new();
    let planner = PhysicalPlanner::new(&config, &empty_catalog);

    // Fallible external LEAD default rejected in project_window_inputs.
    let fallible_lead = WindowExpr {
        func: WindowFunc::Lead,
        args: vec![
            col_ref(&k_field),
            lit(1i64),
            ext_expr(Volatility::Immutable, Fallibility::Fallible),
        ],
        partition_by: vec![],
        order_by: vec![SortExpr::new(col_ref(&k_field), true, false)],
        frame: None,
        filter: None,
        ignore_nulls: false,
        data_type: DataType::Int64,
    };
    let win_schema =
        WindowExpr::stage_schema(&[fallible_lead.clone()], &["w"], None, &scan_schema).unwrap();
    let err = planner
        .plan(&LogicalPlan::Window {
            input: Box::new(scan.clone()),
            window_exprs: vec![fallible_lead],
            partition_limit: None,
            schema: win_schema,
        })
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::NotSupported);

    // Volatile external arg under FILTER rejected in project_window_inputs.
    let volatile_filtered = WindowExpr {
        func: WindowFunc::Sum,
        args: vec![ext_expr(Volatility::Volatile, Fallibility::Infallible)],
        partition_by: vec![],
        order_by: vec![],
        frame: None,
        filter: Some(Box::new(col_ref(&flag_field))),
        ignore_nulls: false,
        data_type: DataType::Int64,
    };
    let win_schema =
        WindowExpr::stage_schema(&[volatile_filtered.clone()], &["w"], None, &scan_schema).unwrap();
    let err = planner
        .plan(&LogicalPlan::Window {
            input: Box::new(scan),
            window_exprs: vec![volatile_filtered],
            partition_limit: None,
            schema: win_schema,
        })
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::NotSupported);
}

#[test]
fn subquery_hash_join_rejects_external_scalar_residual_locally() {
    use goose_exec::PhysicalPlanner;
    use goose_ir::{
        BinaryOp, JoinKind, JoinType, LogicalPlan, MarkInSpec, col_ref, next_column_id,
    };
    use goose_vector::{MemoryTableSource, RowVector, TableSource};

    let lk = Field::new("k", DataType::Int64, false).with_id(next_column_id());
    let lv = Field::new("v", DataType::Int64, false).with_id(next_column_id());
    let rk = Field::new("k", DataType::Int64, false).with_id(next_column_id());
    let rv = Field::new("v", DataType::Int64, false).with_id(next_column_id());
    let left_schema = Schema::new(vec![lk.clone(), lv.clone()]);
    let right_schema = Schema::new(vec![rk.clone(), rv.clone()]);

    let residual = Expr::BinaryExpr {
        left: Box::new(Expr::ExternalScalar {
            udf: Box::new(ExternalScalarRef {
                id: goose_ir::FunctionId::new("test", "TEST_DOUBLE", 1),
                payload: vec![],
                argument_types: vec![DataType::Int64],
                return_type: DataType::Int64,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: goose_ir::NullHandling::Strict,
            }),
            args: vec![col_ref(&lv)],
        }),
        op: BinaryOp::Gt,
        right: Box::new(col_ref(&rv)),
        data_type: DataType::Boolean,
    };
    let eq_key = Expr::BinaryExpr {
        left: Box::new(col_ref(&lk)),
        op: BinaryOp::Eq,
        right: Box::new(col_ref(&rk)),
        data_type: DataType::Boolean,
    };
    let join_condition = Expr::BinaryExpr {
        left: Box::new(eq_key),
        op: BinaryOp::And,
        right: Box::new(residual.clone()),
        data_type: DataType::Boolean,
    };

    let make_catalog = |right_k: i64| {
        let l_batch = RowVector::new(
            Arc::new(left_schema.clone()),
            vec![
                Vector::from_scalars(&DataType::Int64, &[ScalarValue::Int64(1)]).unwrap(),
                Vector::from_scalars(&DataType::Int64, &[ScalarValue::Int64(5)]).unwrap(),
            ],
        )
        .unwrap();
        let r_batch = RowVector::new(
            Arc::new(right_schema.clone()),
            vec![
                Vector::from_scalars(&DataType::Int64, &[ScalarValue::Int64(right_k)]).unwrap(),
                Vector::from_scalars(&DataType::Int64, &[ScalarValue::Int64(8)]).unwrap(),
            ],
        )
        .unwrap();
        std::collections::HashMap::from([
            (
                "l".into(),
                Arc::new(MemoryTableSource::new(
                    "l",
                    left_schema.clone(),
                    vec![l_batch],
                )) as Arc<dyn TableSource>,
            ),
            (
                "r".into(),
                Arc::new(MemoryTableSource::new(
                    "r",
                    right_schema.clone(),
                    vec![r_batch],
                )) as Arc<dyn TableSource>,
            ),
        ])
    };

    let config = ExecutionConfig::default().with_num_drivers(1);
    let matching_catalog = make_catalog(1);
    let non_matching_catalog = make_catalog(2);

    for join_type in [JoinType::LeftMark, JoinType::LeftMarkIn, JoinType::Single] {
        let out_field = match join_type {
            JoinType::Single => Field::new("val", DataType::Int64, true).with_id(next_column_id()),
            _ => Field::new("mark", DataType::Boolean, true).with_id(next_column_id()),
        };
        let out_schema = Schema::new(vec![lk.clone(), lv.clone(), out_field]);
        let (kind, condition) = match join_type {
            JoinType::LeftMarkIn => (
                JoinKind::MarkIn(Box::new(MarkInSpec {
                    left_expr: col_ref(&lk),
                    right_expr: col_ref(&rk),
                })),
                Some(residual.clone()),
            ),
            other => (JoinKind::Regular(other), Some(join_condition.clone())),
        };

        // 1. Local PhysicalPlanner::plan validation rejects LeftMark / LeftMarkIn / Single.
        let logical = LogicalPlan::Join {
            left: Box::new(LogicalPlan::TableScan(goose_ir::TableScanSpec::new(
                "l",
                left_schema.clone(),
            ))),
            right: Box::new(LogicalPlan::TableScan(goose_ir::TableScanSpec::new(
                "r",
                right_schema.clone(),
            ))),
            kind,
            condition,
            schema: out_schema.clone(),
        };
        let planner = PhysicalPlanner::new(&config, &matching_catalog);
        let plan_err = planner.plan(&logical).unwrap_err();
        assert_eq!(
            plan_err.code,
            ErrorCode::NotSupported,
            "planner must reject external scalar residual on {join_type:?}"
        );

        // 2. Direct physical execution also rejects both matching and non-matching inputs.
        let physical = PhysicalPlan::HashJoin {
            build_side: Default::default(),
            left: Box::new(PhysicalPlan::Scan {
                spec: goose_ir::TableScanSpec::new("l", left_schema.clone()),
            }),
            right: Box::new(PhysicalPlan::Scan {
                spec: goose_ir::TableScanSpec::new("r", right_schema.clone()),
            }),
            join_type,
            on: vec![(col_ref(&lk), col_ref(&rk))],
            null_equals_null: vec![false],
            filter: Some(residual.clone()),
            schema: out_schema,
            output_projection: None,
        };
        for (label, catalog) in [
            ("matching", &matching_catalog),
            ("non-matching", &non_matching_catalog),
        ] {
            let exec_err =
                execute_physical_plan(&physical, &ExecutionContext::local(&config, catalog))
                    .unwrap_err();
            assert_eq!(
                exec_err.code,
                ErrorCode::NotSupported,
                "executor must reject external scalar residual on {join_type:?} ({label})"
            );
        }
    }
}

#[test]
fn external_scalar_variant_args_and_return_types_with_active_lanes() {
    use goose_ir::variant::{VariantBuilder, VariantRef, VariantValue};
    use goose_vector::{
        FlatVector, MemoryTableSource, RowVector, TableSource, VariantVectorBuilder,
    };

    struct WrapVariant;
    impl ScalarUdf for WrapVariant {
        fn id(&self) -> FunctionId {
            FunctionId::new("test", "WRAP_VARIANT", 1)
        }
        fn signatures(&self) -> &[ResolvedSignature] {
            static SIGS: std::sync::OnceLock<[ResolvedSignature; 1]> = std::sync::OnceLock::new();
            SIGS.get_or_init(|| {
                [ResolvedSignature {
                    argument_types: vec![DataType::Variant],
                }]
            })
        }
        fn bind(&self, _: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
            Ok(vec![])
        }
        fn restore(
            &self,
            arg_types: &[DataType],
            _: &[u8],
        ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
            assert_eq!(arg_types, &[DataType::Variant]);
            Ok((
                UdfFacts {
                    return_type: DataType::Variant,
                    volatility: Volatility::Immutable,
                    fallibility: Fallibility::Infallible,
                    nullable: true,
                    null_handling: goose_ir::NullHandling::CalledOnNullInput,
                },
                Arc::new(WrapBound),
            ))
        }
    }
    struct WrapBound;
    impl BoundUdf for WrapBound {
        fn create_state(&self, _: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
            Ok(Box::new(WrapState))
        }
    }
    struct WrapState;
    impl UdfState for WrapState {
        fn invoke(
            &mut self,
            batch: &ScalarBatch<'_>,
            _: &EvalContext<'_>,
        ) -> Result<Vector, UdfError> {
            let rows = batch.rows();
            let Vector::Flat(FlatVector::Variant {
                slices,
                arena,
                nulls,
            }) = &batch.args()[0]
            else {
                return Err(UdfError::Fatal(UdfFatalError::ContractViolation(
                    "expected flat Variant arg".into(),
                )));
            };
            let mut out = VariantVectorBuilder::with_capacity(rows);
            let mut vb = VariantBuilder::new();
            for i in 0..rows {
                if nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                    out.append_null();
                } else {
                    let v = slices[i].as_variant(arena.as_slice());
                    vb.clear();
                    vb.begin_array();
                    vb.add_value(v).unwrap();
                    vb.end_array().unwrap();
                    out.try_append_builder(&mut vb).unwrap();
                }
            }
            Ok(Vector::Flat(out.finish()))
        }
    }

    struct PairVariant;
    impl ScalarUdf for PairVariant {
        fn id(&self) -> FunctionId {
            FunctionId::new("test", "PAIR_VARIANT", 1)
        }
        fn signatures(&self) -> &[ResolvedSignature] {
            static SIGS: std::sync::OnceLock<[ResolvedSignature; 1]> = std::sync::OnceLock::new();
            SIGS.get_or_init(|| {
                [ResolvedSignature {
                    argument_types: vec![DataType::Int64, DataType::Variant],
                }]
            })
        }
        fn bind(&self, _: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
            Ok(vec![])
        }
        fn restore(
            &self,
            arg_types: &[DataType],
            _: &[u8],
        ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
            assert_eq!(arg_types, &[DataType::Int64, DataType::Variant]);
            Ok((
                UdfFacts {
                    return_type: DataType::Variant,
                    volatility: Volatility::Immutable,
                    fallibility: Fallibility::Infallible,
                    nullable: true,
                    null_handling: goose_ir::NullHandling::Strict,
                },
                Arc::new(PairBound),
            ))
        }
    }
    struct PairBound;
    impl BoundUdf for PairBound {
        fn create_state(&self, _: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
            Ok(Box::new(PairState))
        }
    }
    struct PairState;
    impl UdfState for PairState {
        fn invoke(
            &mut self,
            batch: &ScalarBatch<'_>,
            _: &EvalContext<'_>,
        ) -> Result<Vector, UdfError> {
            let rows = batch.rows();
            let mut out = VariantVectorBuilder::with_capacity(rows);
            let mut vb = VariantBuilder::new();
            for i in 0..rows {
                let ScalarValue::Int64(id) = batch.args()[0].get_scalar(i) else {
                    unreachable!("strict null handling excludes null id")
                };
                let ScalarValue::Variant(val) = batch.args()[1].get_scalar(i) else {
                    unreachable!("strict null handling excludes null variant")
                };
                vb.clear();
                vb.begin_array();
                vb.add_i64(id);
                vb.add_value(val.as_ref()).unwrap();
                vb.end_array().unwrap();
                out.try_append_builder(&mut vb).unwrap();
            }
            Ok(Vector::Flat(out.finish()))
        }
    }

    let mut reg_builder = UdfRegistry::builder();
    reg_builder.register_scalar(Arc::new(WrapVariant)).unwrap();
    reg_builder.register_scalar(Arc::new(PairVariant)).unwrap();
    let registry = Arc::new(reg_builder.build());

    let mut nested = VariantBuilder::new();
    nested.begin_array();
    nested.add_i64(7);
    nested.add_string("hi").unwrap();
    nested.end_array().unwrap();
    let nested_val = nested.finish().unwrap();

    let input_rows: Vec<(i64, ScalarValue)> = vec![
        (0, ScalarValue::Variant(VariantValue::int(999))), // filtered out by active-lane predicate id > 0
        (1, ScalarValue::Variant(VariantValue::float(f64::NAN))),
        (2, ScalarValue::Variant(VariantValue::float(f64::INFINITY))),
        (
            3,
            ScalarValue::Variant(VariantValue::float(f64::NEG_INFINITY)),
        ),
        (4, ScalarValue::Variant(VariantValue::json_null())),
        (5, ScalarValue::Null(DataType::Variant)),
        (6, ScalarValue::Variant(nested_val.clone())),
    ];
    let in_schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Variant, true),
    ]);
    let batch = RowVector::new(
        Arc::new(in_schema.clone()),
        vec![
            Vector::from_scalars(
                &DataType::Int64,
                &input_rows
                    .iter()
                    .map(|(id, _)| ScalarValue::Int64(*id))
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Variant,
                &input_rows
                    .iter()
                    .map(|(_, v)| v.clone())
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let catalog = std::collections::HashMap::from([(
        "t".into(),
        Arc::new(MemoryTableSource::new("t", in_schema.clone(), vec![batch]))
            as Arc<dyn TableSource>,
    )]);
    let mut cfg = ExecutionConfig::default().with_num_drivers(1);
    cfg.udf_registry = registry;

    let id_col = goose_ir::col_ref(in_schema.field(0));
    let v_col = goose_ir::col_ref(in_schema.field(1));
    let wrap_expr = Expr::ExternalScalar {
        udf: Box::new(ExternalScalarRef {
            id: FunctionId::new("test", "WRAP_VARIANT", 1),
            payload: vec![],
            argument_types: vec![DataType::Variant],
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: goose_ir::NullHandling::CalledOnNullInput,
        }),
        args: vec![v_col.clone()],
    };
    let pair_expr = Expr::ExternalScalar {
        udf: Box::new(ExternalScalarRef {
            id: FunctionId::new("test", "PAIR_VARIANT", 1),
            payload: vec![],
            argument_types: vec![DataType::Int64, DataType::Variant],
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: goose_ir::NullHandling::Strict,
        }),
        args: vec![id_col.clone(), v_col],
    };
    let out_schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("wrapped", DataType::Variant, true),
        Field::new("paired", DataType::Variant, true),
    ]);
    let plan = PhysicalPlan::Project {
        input: Box::new(PhysicalPlan::Filter {
            input: Box::new(PhysicalPlan::Scan {
                spec: goose_ir::TableScanSpec::new("t", in_schema),
            }),
            predicate: id_col.clone().gt(lit(0i64)),
        }),
        exprs: vec![id_col, wrap_expr, pair_expr],
        schema: out_schema,
    };
    let (batches, _) =
        execute_physical_plan(&plan, &ExecutionContext::local(&cfg, &catalog)).unwrap();
    let rows: Vec<(i64, ScalarValue, ScalarValue)> = batches
        .into_iter()
        .flat_map(|b| {
            let b = b.into_compact();
            (0..b.num_rows)
                .map(|r| {
                    let ScalarValue::Int64(id) = b.columns[0].get_scalar(r) else {
                        unreachable!()
                    };
                    (id, b.columns[1].get_scalar(r), b.columns[2].get_scalar(r))
                })
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(rows.len(), 6);
    assert_eq!(rows[0].0, 1);
    let ScalarValue::Variant(w1) = &rows[0].1 else {
        panic!("expected variant")
    };
    assert!(
        matches!(w1.as_ref().as_array().unwrap().get(0), Some(VariantRef::Float(x)) if x.is_nan())
    );
    let ScalarValue::Variant(p1) = &rows[0].2 else {
        panic!("expected variant")
    };
    assert!(matches!(
        p1.as_ref().as_array().unwrap().get(0),
        Some(VariantRef::Int(1))
    ));
    assert!(
        matches!(p1.as_ref().as_array().unwrap().get(1), Some(VariantRef::Float(x)) if x.is_nan())
    );
    let ScalarValue::Variant(p2) = &rows[1].2 else {
        panic!("expected variant")
    };
    assert!(
        matches!(p2.as_ref().as_array().unwrap().get(1), Some(VariantRef::Float(x)) if x.is_infinite() && x.is_sign_positive())
    );
    let ScalarValue::Variant(p3) = &rows[2].2 else {
        panic!("expected variant")
    };
    assert!(
        matches!(p3.as_ref().as_array().unwrap().get(1), Some(VariantRef::Float(x)) if x.is_infinite() && x.is_sign_negative())
    );
    let ScalarValue::Variant(p4) = &rows[3].2 else {
        panic!("expected variant")
    };
    assert!(matches!(
        p4.as_ref().as_array().unwrap().get(1),
        Some(VariantRef::JsonNull)
    ));
    assert!(rows[4].1.is_null());
    assert!(rows[4].2.is_null());
    let ScalarValue::Variant(p6) = &rows[5].2 else {
        panic!("expected variant")
    };
    assert_eq!(
        p6.as_ref().as_array().unwrap().get(1).unwrap().to_owned(),
        nested_val
    );
}

#[test]
fn hash_agg_exec_rejects_distinct_external_aggregate_in_non_single_modes() {
    use goose_exec::HashAggMode;
    use goose_ir::{AggregateFunctionRef, ExternalAggregateRef, StateField, col_ref};
    use goose_vector::{MemoryTableSource, RowVector, TableSource};

    let g_field = Field::new("g", DataType::Int64, false);
    let x_field = Field::new("x", DataType::Int64, true);
    let input_schema = Schema::new(vec![g_field.clone(), x_field.clone()]);
    let ext_ref = ExternalAggregateRef {
        id: FunctionId::new("test", "EXT_SUM", 1),
        payload: vec![],
        argument_types: vec![DataType::Int64],
        return_type: DataType::Int64,
        nullable: true,
        state_fields: vec![StateField {
            name: "s".into(),
            data_type: DataType::Int64,
            nullable: false,
        }],
        bytes_per_group: 8,
    };
    let aggr_expr = Expr::Aggregate {
        func: AggregateFunctionRef::External(Box::new(ext_ref)),
        args: vec![col_ref(&x_field)],
        distinct: true,
        ignore_nulls: false,
        limit: None,
        order_by: Box::default(),
        filter: None,
        data_type: DataType::Int64,
    };
    let out_schema = Schema::new(vec![
        Field::new("g", DataType::Int64, false),
        Field::new("s", DataType::Int64, true),
    ]);
    let batch = RowVector::new(
        Arc::new(input_schema.clone()),
        vec![
            Vector::from_scalars(&DataType::Int64, &[ScalarValue::Int64(1)]).unwrap(),
            Vector::from_scalars(&DataType::Int64, &[ScalarValue::Int64(10)]).unwrap(),
        ],
    )
    .unwrap();
    let source = Arc::new(MemoryTableSource::new(
        "t",
        input_schema.clone(),
        vec![batch],
    )) as Arc<dyn TableSource>;
    let catalog = std::collections::HashMap::from([("t".into(), source)]);
    let cfg = ExecutionConfig::default().with_num_drivers(1);

    // Partial and Final modes MUST fail with NotSupported at HashAggExec construction!
    for mode in [HashAggMode::Partial, HashAggMode::Final] {
        let plan = PhysicalPlan::HashAgg {
            grouping_plan: Default::default(),
            default_key_positions: vec![],
            default_groups: vec![],
            input: Box::new(PhysicalPlan::Scan {
                spec: goose_ir::TableScanSpec::new("t", input_schema.clone()),
            }),
            group_exprs: vec![col_ref(&g_field)],
            aggr_exprs: vec![aggr_expr.clone()],
            mode: mode.clone(),
            schema: out_schema.clone(),
        };
        let err = execute_physical_plan(&plan, &ExecutionContext::local(&cfg, &catalog))
            .err()
            .expect("non-Single mode with DISTINCT external aggregate must be rejected");
        assert_eq!(
            err.code,
            ErrorCode::NotSupported,
            "expected NotSupported for mode {mode:?}, got {err:?}"
        );
    }
}

#[test]
fn invoke_external_lanes_accounts_for_retained_variant_allocations() {
    use goose_exec::test_utils::fault::tight_memory_pool;
    use goose_ir::variant::VariantValue;
    use goose_vector::{MemoryTableSource, RowVector, TableSource};

    // 1. UDF returning a 64-row Constant(Variant(16 KiB)) -> retained allocation is ~16 KiB,
    //    NOT 64 * 16 KiB = 1 MiB! Under a 256 KiB memory pool this MUST SUCCEED.
    struct ConstVariantUdf;
    struct ConstVariantBound;
    struct ConstVariantState;
    impl ScalarUdf for ConstVariantUdf {
        fn id(&self) -> FunctionId {
            FunctionId::new("test", "CONST_BIG_VAR", 1)
        }
        fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
            Ok(ResolvedSignature {
                argument_types: req.argument_types.to_vec(),
            })
        }
        fn bind(&self, _: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
            Ok(vec![])
        }
        fn restore(
            &self,
            _: &[DataType],
            _: &[u8],
        ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
            Ok((
                UdfFacts {
                    return_type: DataType::Variant,
                    volatility: Volatility::Immutable,
                    fallibility: Fallibility::Infallible,
                    nullable: false,
                    null_handling: goose_ir::NullHandling::Strict,
                },
                Arc::new(ConstVariantBound),
            ))
        }
    }
    impl BoundUdf for ConstVariantBound {
        fn create_state(&self, _: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
            Ok(Box::new(ConstVariantState))
        }
    }
    impl UdfState for ConstVariantState {
        fn invoke(
            &mut self,
            batch: &ScalarBatch<'_>,
            _: &EvalContext<'_>,
        ) -> Result<Vector, UdfError> {
            let big = VariantValue::binary(&vec![0xaa; 16 * 1024]).unwrap();
            Ok(Vector::new_constant(
                ScalarValue::Variant(big),
                batch.rows(),
            ))
        }
    }

    // 2. UDF returning a sliced FlatVector::Variant backed by an untracked 512 KiB arena while
    //    only 2 tiny 8-byte values are referenced -> MUST charge the full 512 KiB retained arena
    //    and FAIL under a 256 KiB memory pool!
    struct SlicedArenaUdf;
    struct SlicedArenaBound;
    struct SlicedArenaState;
    impl ScalarUdf for SlicedArenaUdf {
        fn id(&self) -> FunctionId {
            FunctionId::new("test", "SLICED_BIG_ARENA", 1)
        }
        fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
            Ok(ResolvedSignature {
                argument_types: req.argument_types.to_vec(),
            })
        }
        fn bind(&self, _: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
            Ok(vec![])
        }
        fn restore(
            &self,
            _: &[DataType],
            _: &[u8],
        ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
            Ok((
                UdfFacts {
                    return_type: DataType::Variant,
                    volatility: Volatility::Immutable,
                    fallibility: Fallibility::Infallible,
                    nullable: false,
                    null_handling: goose_ir::NullHandling::Strict,
                },
                Arc::new(SlicedArenaBound),
            ))
        }
    }
    impl BoundUdf for SlicedArenaBound {
        fn create_state(&self, _: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
            Ok(Box::new(SlicedArenaState))
        }
    }
    impl UdfState for SlicedArenaState {
        fn invoke(
            &mut self,
            batch: &ScalarBatch<'_>,
            _: &EvalContext<'_>,
        ) -> Result<Vector, UdfError> {
            // Construct a FlatVector::Variant directly with a 512 KiB untracked arena where every
            // slice points only to a 9-byte value at the end of the arena (decoded_bytes() ~576 B,
            // retained backing arena = 512 KiB!).
            let tiny = VariantValue::int(42);
            let tiny_bytes = tiny.as_bytes();
            let prefix_len = 512 * 1024;
            let mut arena = vec![0u8; prefix_len + tiny_bytes.len()];
            arena[prefix_len..].copy_from_slice(tiny_bytes);
            let slice = goose_vector::VariantSlice {
                offset: prefix_len as u32,
                len: tiny_bytes.len() as u32,
            };
            let slices = vec![slice; batch.rows()];
            Ok(Vector::Flat(goose_vector::FlatVector::Variant {
                slices: goose_vector::AlignedBuffer::from_slice(&slices),
                arena: goose_vector::AlignedBuffer::from_slice(&arena),
                nulls: None,
            }))
        }
    }

    let mut reg_b = UdfRegistry::builder();
    reg_b.register_scalar(Arc::new(ConstVariantUdf)).unwrap();
    reg_b.register_scalar(Arc::new(SlicedArenaUdf)).unwrap();
    let registry = Arc::new(reg_b.build());

    let id_field = Field::new("id", DataType::Int64, false);
    let in_schema = Schema::new(vec![id_field.clone()]);
    let ids: Vec<ScalarValue> = (0..64_i64).map(ScalarValue::Int64).collect();
    let batch = RowVector::new(
        Arc::new(in_schema.clone()),
        vec![Vector::from_scalars(&DataType::Int64, &ids).unwrap()],
    )
    .unwrap();
    let source = Arc::new(MemoryTableSource::new("t", in_schema.clone(), vec![batch]))
        as Arc<dyn TableSource>;
    let catalog = std::collections::HashMap::from([("t".into(), source)]);

    let mut cfg = ExecutionConfig::default().with_num_drivers(1);
    cfg.udf_registry = registry;
    let id_col = goose_ir::col_ref(&id_field);

    // Case 1: 64-row Constant(16 KiB Variant) fits comfortably inside 256 KiB pool!
    let const_plan = PhysicalPlan::Project {
        input: Box::new(PhysicalPlan::Scan {
            spec: goose_ir::TableScanSpec::new("t", in_schema.clone()),
        }),
        exprs: vec![Expr::ExternalScalar {
            udf: Box::new(ExternalScalarRef {
                id: FunctionId::new("test", "CONST_BIG_VAR", 1),
                payload: vec![],
                argument_types: vec![DataType::Int64],
                return_type: DataType::Variant,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: goose_ir::NullHandling::Strict,
            }),
            args: vec![id_col.clone()],
        }],
        schema: Schema::new(vec![Field::new("v", DataType::Variant, false)]),
    };
    let ctx1 =
        ExecutionContext::local(&cfg, &catalog).with_memory_pool(tight_memory_pool(256 << 10));
    let (res, _) = execute_physical_plan(&const_plan, &ctx1).unwrap();
    assert_eq!(res.iter().map(|b| b.active_rows()).sum::<usize>(), 64);

    // Case 2: Sliced 512 KiB untracked arena MUST be rejected under 256 KiB pool!
    let sliced_plan = PhysicalPlan::Project {
        input: Box::new(PhysicalPlan::Scan {
            spec: goose_ir::TableScanSpec::new("t", in_schema),
        }),
        exprs: vec![Expr::ExternalScalar {
            udf: Box::new(ExternalScalarRef {
                id: FunctionId::new("test", "SLICED_BIG_ARENA", 1),
                payload: vec![],
                argument_types: vec![DataType::Int64],
                return_type: DataType::Variant,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: goose_ir::NullHandling::Strict,
            }),
            args: vec![id_col],
        }],
        schema: Schema::new(vec![Field::new("v", DataType::Variant, false)]),
    };
    let ctx2 =
        ExecutionContext::local(&cfg, &catalog).with_memory_pool(tight_memory_pool(256 << 10));
    let err = execute_physical_plan(&sliced_plan, &ctx2).unwrap_err();
    assert_eq!(
        err.code,
        ErrorCode::MemoryLimitExceeded,
        "sliced untracked 512 KiB arena must be charged and rejected under 256 KiB pool, got {err:?}"
    );
}
