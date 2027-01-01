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

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use goose_distributed::cluster::{StageMembership, StageRoster};
use goose_distributed::protocol::*;
use goose_distributed::transport::{
    TUNNEL_FRAME_REPLY, TUNNEL_FRAME_REQUEST, TunnelSession, decode_tunnel_frame,
    register_worker_tunnel, unregister_worker_tunnel,
};
use goose_distributed::{Coordinator, DistributedError, WorkerNode};
use goose_exec::config::ExecutionMode;
use goose_exec::planner::PhysicalCteDef;
use goose_exec::udf::*;
use goose_exec::{ExecutionConfig, PhysicalPlan};
use goose_ir::{
    DataType, ErrorCode, Expr, ExternalScalarRef, Fallibility, Field, Partitioning, ScalarValue,
    Schema, Volatility, lit,
};
use goose_vector::Vector;

fn call(volatility: Volatility) -> Expr {
    Expr::ExternalScalar {
        udf: Box::new(ExternalScalarRef {
            id: goose_ir::FunctionId::new("test", "TEST_COUNTER", 1),
            payload: vec![4],
            argument_types: vec![],
            return_type: DataType::Int64,
            volatility,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: goose_ir::NullHandling::Strict,
        }),
        args: vec![],
    }
}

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

fn round_trip(plan: &PhysicalPlan) -> exn::Result<PhysicalPlan, DistributedError> {
    let mut w = BufWriter::new();
    encode_physical_plan(&mut w, plan);
    decode_physical_plan(&mut BufReader::new(&w.buf))
}

#[test]
fn wire_limits_and_placement() {
    assert_eq!(PROTOCOL_VERSION, 6);
    let valid = call(Volatility::Volatile);
    round_trip(&project(valid.clone())).unwrap();
    for case in 0..7 {
        let mut bad = valid.clone();
        let Expr::ExternalScalar { udf, .. } = &mut bad else {
            unreachable!()
        };
        match case {
            0 => udf.payload.resize(4097, 0),
            1 => udf.id.name = "A".repeat(65),
            2 => udf.id.name = "bad.".into(),
            3 => udf.id.namespace.clear(),
            4 => udf.argument_types = vec![DataType::Int32; 17],
            5 => udf.argument_types = vec![DataType::Int64],
            _ => udf.return_type = DataType::Null,
        }
        assert_eq!(
            round_trip(&project(bad)).unwrap_err().code,
            ErrorCode::DataCorruption
        );
    }
    // Variant arguments and return type are allowed on ExternalScalar.
    let mut variant_scalar = valid.clone();
    if let Expr::ExternalScalar { udf, .. } = &mut variant_scalar {
        udf.return_type = DataType::Variant;
    }
    round_trip(&PhysicalPlan::Project {
        input: Box::new(input()),
        exprs: vec![variant_scalar],
        schema: Schema::new(vec![Field::new("v", DataType::Variant, true)]),
    })
    .unwrap();
    let filter = |expr: Expr| PhysicalPlan::Filter {
        input: Box::new(input()),
        predicate: expr.gt(lit(0i64)),
    };
    round_trip(&filter(call(Volatility::Stable))).unwrap();
    let hash_join_residual = |expr: Expr| PhysicalPlan::HashJoin {
        build_side: Default::default(),
        left: Box::new(input()),
        right: Box::new(input()),
        join_type: goose_ir::JoinType::Inner,
        on: vec![],
        null_equals_null: vec![],
        filter: Some(expr.gt(lit(0i64))),
        schema: Schema::empty(),
        output_projection: None,
    };
    round_trip(&hash_join_residual(call(Volatility::Immutable))).unwrap();
    round_trip(&hash_join_residual(call(Volatility::Stable))).unwrap();
    let scalar = || call(Volatility::Immutable);
    let mut spec = goose_ir::TableScanSpec::new("t", schema());
    spec.filters.push(scalar().gt(lit(0i64)));
    for plan in [
        PhysicalPlan::Scan { spec },
        PhysicalPlan::Sort {
            input: Box::new(input()),
            exprs: vec![goose_ir::SortExpr::new(scalar(), true, false)],
        },
        PhysicalPlan::Window {
            input: Box::new(input()),
            partition_limit: None,
            partial: false,
            schema: schema(),
            window_exprs: vec![goose_ir::WindowExpr {
                func: goose_ir::WindowFunc::RowNumber,
                args: vec![],
                partition_by: vec![scalar()],
                order_by: vec![].into(),
                frame: None,
                filter: None,
                ignore_nulls: false,
                data_type: DataType::Int64,
            }],
        },
        hash_join_residual(valid.clone()),
        PhysicalPlan::HashJoin {
            build_side: Default::default(),
            left: Box::new(input()),
            right: Box::new(input()),
            join_type: goose_ir::JoinType::Inner,
            on: vec![(scalar(), scalar())],
            null_equals_null: vec![],
            filter: None,
            schema: Schema::empty(),
            output_projection: None,
        },
        filter(valid.clone()),
        project(Expr::Try(Box::new(valid.clone()))),
    ] {
        assert_eq!(round_trip(&plan).unwrap_err().code, ErrorCode::NotSupported);
    }
    let mut w = BufWriter::new();
    encode_partitioning(
        &mut w,
        &Partitioning::Hash(vec![call(Volatility::Immutable)], 2),
    );
    assert_eq!(
        decode_partitioning(&mut BufReader::new(&w.buf))
            .unwrap_err()
            .code,
        ErrorCode::NotSupported
    );
}

struct Counter([ResolvedSignature; 1], u32);

fn worker_registry() -> Arc<UdfRegistry> {
    let mut builder = UdfRegistry::builder();
    for version in [1, 2] {
        builder
            .register_scalar(Arc::new(Counter(
                [ResolvedSignature {
                    argument_types: vec![],
                }],
                version,
            )))
            .unwrap();
    }
    Arc::new(builder.build())
}

impl ScalarUdf for Counter {
    fn id(&self) -> FunctionId {
        FunctionId::new("test", "TEST_COUNTER", self.1)
    }
    fn signatures(&self) -> &[ResolvedSignature] {
        &self.0
    }
    fn bind(&self, _: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(vec![4])
    }
    fn restore(
        &self,
        _: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if payload != [4] {
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
                "expected test payload".into(),
            )));
        }
        Ok((
            UdfFacts {
                return_type: DataType::Int64,
                volatility: Volatility::Volatile,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: goose_ir::NullHandling::Strict,
            },
            Arc::new(Bound(self.1)),
        ))
    }
}

struct Bound(u32);
impl BoundUdf for Bound {
    fn create_state(&self, ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(State(
            ctx.partition_index() as i64 + i64::from(self.0) - 1,
        )))
    }
}

struct State(i64);
impl UdfState for State {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let rows = batch.rows();
        let values = (0..rows)
            .map(|_| {
                self.0 += 1;
                ScalarValue::Int64(self.0)
            })
            .collect::<Vec<_>>();
        Vector::from_scalars(&DataType::Int64, &values)
            .map_err(|e| UdfError::Fatal(UdfFatalError::ContractViolation(e.to_string())))
    }
}

#[test]
fn initial_and_replacement_admission_and_recovery() {
    let addr = "tunnel://test-udf-worker".to_owned();
    let mut cfg = ExecutionConfig::default().with_num_drivers(1);
    cfg.worker_id = Some("worker-a".into());
    cfg.udf_registry = worker_registry();
    let worker = WorkerNode::start_tunnel_only(
        cfg,
        Arc::new(goose_lakehouse::IoStorageProvider::default()),
        None,
        None,
    )
    .unwrap();
    let session = Arc::new(OnceLock::<Weak<TunnelSession>>::new());
    let reply = session.clone();
    let dispatcher = worker.tunnel_dispatcher(Arc::new(move |frame| {
        let (id, kind, bytes) = decode_tunnel_frame(&frame).unwrap();
        assert_eq!(kind, TUNNEL_FRAME_REPLY);
        let Some(tunnel) = reply.get().unwrap().upgrade() else {
            return false;
        };
        tunnel.deliver_reply_slice(id, bytes);
        true
    }));
    let opens = Arc::new(AtomicUsize::new(0));
    let observed = opens.clone();
    let last_open = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let captured = last_open.clone();
    let tunnel = TunnelSession::new(Arc::new(move |frame| {
        let (_, kind, bytes) = decode_tunnel_frame(&frame).unwrap();
        if kind == TUNNEL_FRAME_REQUEST
            && let WireMessage::OpenJob { required_udfs, .. } = WireMessage::decode(bytes).unwrap()
        {
            *captured.lock() = required_udfs;
            observed.fetch_add(1, Ordering::SeqCst);
        }
        dispatcher.dispatch_frame(&frame).unwrap();
        true
    }));
    session.set(Arc::downgrade(&tunnel)).unwrap();
    register_worker_tunnel(addr.clone(), tunnel.clone());
    let cfg = ExecutionConfig::default()
        .with_num_drivers(1)
        .with_execution_mode(ExecutionMode::DistributedTcp {
            worker_addrs: vec![addr.clone()],
        });
    let execute = |plan: &PhysicalPlan, config: &ExecutionConfig| {
        Coordinator::execute(plan, config, &Default::default())
    };
    for (name, version, available) in [("TEST_COUNTER", 3, "1, 2"), ("TEST_MISSING", 1, "missing")]
    {
        let mut expr = call(Volatility::Volatile);
        let Expr::ExternalScalar { udf, .. } = &mut expr else {
            unreachable!()
        };
        udf.id.name = name.into();
        udf.id.version = version;
        let required = Arc::from([udf.id.clone()]);
        let before = opens.load(Ordering::SeqCst);
        let error = execute(&project(expr), &cfg).unwrap_err();
        assert_eq!(error.code, ErrorCode::Conflict, "{error:?}");
        assert_eq!(opens.load(Ordering::SeqCst), before + 1);
        for part in [
            name,
            "worker-a",
            &format!("required version {version}"),
            &format!("available version {available}"),
        ] {
            assert!(error.message.contains(part), "{error:?}");
        }
        let discover = || vec![(addr.clone(), 2, "worker-a".into())];
        let roster = StageRoster::new(
            &[],
            Some(StageMembership {
                capacity: 1,
                discover: &discover,
            }),
        )
        .with_required_udfs(required);
        assert_eq!(
            roster.workers(123, None).unwrap_err().code,
            ErrorCode::Conflict
        );
        assert_eq!(opens.load(Ordering::SeqCst), before + 2);
        assert!(roster.opened().is_empty());
    }
    // Admission must see both the nested filter and projection before any fragment runs.
    let mut missing = call(Volatility::Immutable);
    let Expr::ExternalScalar { udf, .. } = &mut missing else {
        unreachable!()
    };
    udf.id.namespace = "other".into();
    let plan = PhysicalPlan::Project {
        input: Box::new(PhysicalPlan::Filter {
            input: Box::new(input()),
            predicate: Expr::Try(Box::new(missing.clone())).gt(lit(0i64)),
        }),
        exprs: vec![call(Volatility::Volatile)],
        schema: schema(),
    };
    assert_eq!(execute(&plan, &cfg).unwrap_err().code, ErrorCode::Conflict);
    assert_eq!(
        *last_open.lock(),
        vec![
            FunctionId::new("other", "TEST_COUNTER", 1),
            FunctionId::new("test", "TEST_COUNTER", 1),
        ]
    );
    // HashJoin residual filters also propagate their required UDF IDs into OpenJob.
    let join_plan = PhysicalPlan::HashJoin {
        build_side: Default::default(),
        left: Box::new(input()),
        right: Box::new(input()),
        join_type: goose_ir::JoinType::Inner,
        on: vec![],
        null_equals_null: vec![],
        filter: Some(missing.gt(lit(0i64))),
        schema: Schema::empty(),
        output_projection: None,
    };
    assert_eq!(
        execute(&join_plan, &cfg).unwrap_err().code,
        ErrorCode::Conflict
    );
    assert_eq!(
        *last_open.lock(),
        vec![FunctionId::new("other", "TEST_COUNTER", 1)]
    );
    // The second gate checks the descriptor after a successful version handshake.
    for code in [ErrorCode::Conflict, ErrorCode::DataCorruption] {
        let mut expr = call(Volatility::Volatile);
        let Expr::ExternalScalar { udf, .. } = &mut expr else {
            unreachable!()
        };
        if code == ErrorCode::Conflict {
            udf.nullable = true;
        } else {
            udf.payload.clear();
        }
        let before = opens.load(Ordering::SeqCst);
        let error = execute(&project(expr), &cfg).unwrap_err();
        assert_eq!(error.code, code, "{error:?}");
        assert_eq!(opens.load(Ordering::SeqCst), before + 1);
    }
    for expr in [lit(1i64), call(Volatility::Volatile)] {
        let result = execute(&project(expr), &cfg).unwrap();
        assert_eq!(result.0[0].get_row(0), vec![ScalarValue::Int64(1)]);
    }
    // No SQL bindings exist on this worker. Alternate exact versions on one node.
    for version in [2, 1, 2] {
        let mut expr = call(Volatility::Volatile);
        let Expr::ExternalScalar { udf, .. } = &mut expr else {
            unreachable!()
        };
        udf.id.version = version;
        let result = execute(&project(expr), &cfg).unwrap();
        assert_eq!(
            result.0[0].get_row(0),
            vec![ScalarValue::Int64(version.into())]
        );
    }
    unregister_worker_tunnel(&addr, &tunnel);
}

#[test]
fn worker_shards_seed_disjoint_driver_states() {
    use goose_vector::{MemoryTableSource, RowVector, TableSource};
    let mut config = ExecutionConfig::default()
        .with_num_drivers(1)
        .with_execution_mode(ExecutionMode::DistributedInProcess { num_workers: 2 });
    config.udf_registry = worker_registry();
    let batches = (0..8)
        .map(|i| {
            RowVector::new(
                Arc::new(schema()),
                vec![Vector::new_constant(ScalarValue::Int64(i), 1)],
            )
            .unwrap()
        })
        .collect();
    let source = Arc::new(MemoryTableSource::new("t", schema(), batches)) as Arc<dyn TableSource>;
    let catalog = std::collections::HashMap::from([("t".into(), source)]);
    let plan = PhysicalPlan::Exchange {
        input: Box::new(PhysicalPlan::Project {
            input: Box::new(PhysicalPlan::Scan {
                spec: goose_ir::TableScanSpec::new("t", schema()),
            }),
            exprs: vec![call(Volatility::Volatile)],
            schema: schema(),
        }),
        partitioning: Partitioning::Single,
    };
    for _ in 0..2 {
        let (batches, _) = Coordinator::execute(&plan, &config, &catalog).unwrap();
        let mut values = batches
            .iter()
            .flat_map(|b| (0..b.num_rows).map(move |i| b.get_row(i)[0].clone()))
            .collect::<Vec<_>>();
        values.sort();
        assert_eq!(values, [1, 2, 2, 3, 3, 4, 4, 5].map(ScalarValue::Int64));
    }
}

#[test]
fn deep_linear_external_scalar_plan_round_trips() {
    let mut plan = input();
    for _ in 0..220 {
        plan = PhysicalPlan::Project {
            input: Box::new(plan),
            exprs: vec![call(Volatility::Immutable)],
            schema: schema(),
        };
    }
    let decoded = round_trip(&plan).expect("deep linear Project chain must decode and validate");
    assert_eq!(decoded.schema(), schema());
}

#[test]
fn rejects_external_scalar_in_subquery_join_residuals_and_excessive_plan_depth() {
    for join_type in [
        goose_ir::JoinType::LeftMark,
        goose_ir::JoinType::LeftMarkIn,
        goose_ir::JoinType::Single,
    ] {
        let plan = PhysicalPlan::HashJoin {
            build_side: Default::default(),
            left: Box::new(input()),
            right: Box::new(input()),
            join_type,
            on: vec![],
            null_equals_null: vec![],
            filter: Some(call(Volatility::Immutable).gt(lit(0i64))),
            schema: Schema::empty(),
            output_projection: None,
        };
        assert_eq!(
            round_trip(&plan).unwrap_err().code,
            ErrorCode::NotSupported,
            "{join_type:?} must reject ExternalScalar residual at validation time"
        );
    }

    let mut too_deep = input();
    for _ in 0..514 {
        too_deep = PhysicalPlan::Project {
            input: Box::new(too_deep),
            exprs: vec![lit(1i64)],
            schema: schema(),
        };
    }
    assert_eq!(
        round_trip(&too_deep).unwrap_err().code,
        ErrorCode::DataCorruption,
        "physical plan exceeding MAX_PLAN_DEPTH must be rejected"
    );
}

fn nested_with_ctes_plan(depth: usize) -> PhysicalPlan {
    let schema = Schema::new(vec![Field::new("x", DataType::Int64, false)]);
    let mut plan = PhysicalPlan::EmptyRelation {
        produce_one_row: true,
        schema: schema.clone(),
    };
    for id in 0..depth as u64 {
        plan = PhysicalPlan::WithCtes {
            ctes: vec![PhysicalCteDef { id, plan }],
            body: Box::new(PhysicalPlan::CteRef {
                id,
                schema: schema.clone(),
                partitioning: None,
            }),
        };
    }
    plan
}

#[test]
fn deeply_nested_with_ctes_is_stack_safe_across_rkyv_codec_and_depth_limit() {
    let handle = std::thread::Builder::new()
        .name("with-ctes-stack-safety".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            // 250 nested CTE definitions fit within MAX_PLAN_DEPTH (512) and must round-trip
            // cleanly across serialize, bytecheck, deserialize, and validation on a 2 MiB stack.
            let ok_plan = nested_with_ctes_plan(250);
            let decoded =
                round_trip(&ok_plan).expect("250 nested WithCtes should round-trip cleanly");
            assert_eq!(decoded.schema(), ok_plan.schema());

            // 600 nested CTE definitions exceed MAX_PLAN_DEPTH (512): serialize, bytecheck, and
            // deserialize must stay stack-safe so validation rejects cleanly by depth limit.
            let deep_plan = nested_with_ctes_plan(600);
            let err = round_trip(&deep_plan)
                .expect_err("600 nested WithCtes must be rejected by depth limit");
            assert!(
                err.to_string().contains("depth exceeds the decode limit"),
                "expected plan depth limit error, got {err}"
            );
        })
        .expect("spawn small-stack test thread");

    handle
        .join()
        .expect("small-stack thread must complete without stack overflow or panic");
}

#[test]
fn distributed_two_worker_external_variant_scalar_and_distinct_external_aggregate() {
    use goose_exec::operators::hash_agg::HashAggMode;
    use goose_ir::variant::{VariantBuilder, VariantRef, VariantValue};
    use goose_ir::{AggregateFunctionRef, ExternalAggregateRef, StateField};
    use goose_vector::{MemoryTableSource, RowVector, TableSource, VariantVectorBuilder};

    // 1. Register Variant ExternalScalars (Variant -> Variant, (Int64, Variant) -> Variant)
    //    and a SUM ExternalAggregate for DISTINCT testing across 2 workers.
    struct DistVariantScalar;
    impl ScalarUdf for DistVariantScalar {
        fn id(&self) -> FunctionId {
            FunctionId::new("test", "DIST_TAG_VARIANT", 1)
        }
        fn signatures(&self) -> &[ResolvedSignature] {
            static SIGS: std::sync::OnceLock<[ResolvedSignature; 2]> = std::sync::OnceLock::new();
            SIGS.get_or_init(|| {
                [
                    ResolvedSignature {
                        argument_types: vec![DataType::Variant],
                    },
                    ResolvedSignature {
                        argument_types: vec![DataType::Int64, DataType::Variant],
                    },
                ]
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
            Ok((
                UdfFacts {
                    return_type: DataType::Variant,
                    volatility: Volatility::Immutable,
                    fallibility: Fallibility::Infallible,
                    nullable: true,
                    null_handling: goose_ir::NullHandling::Strict,
                },
                Arc::new(DistVariantBound(arg_types.len())),
            ))
        }
    }
    struct DistVariantBound(usize);
    impl BoundUdf for DistVariantBound {
        fn create_state(&self, _: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
            Ok(Box::new(DistVariantState(self.0)))
        }
    }
    struct DistVariantState(usize);
    impl UdfState for DistVariantState {
        fn invoke(
            &mut self,
            batch: &ScalarBatch<'_>,
            _: &EvalContext<'_>,
        ) -> Result<Vector, UdfError> {
            let rows = batch.rows();
            let mut out = VariantVectorBuilder::with_capacity(rows);
            let mut vb = VariantBuilder::new();
            for i in 0..rows {
                vb.clear();
                vb.begin_array();
                if self.0 == 2 {
                    let ScalarValue::Int64(id) = batch.args()[0].get_scalar(i) else {
                        unreachable!()
                    };
                    let ScalarValue::Variant(v) = batch.args()[1].get_scalar(i) else {
                        unreachable!()
                    };
                    vb.add_i64(id);
                    vb.add_value(v.as_ref()).unwrap();
                } else {
                    let ScalarValue::Variant(v) = batch.args()[0].get_scalar(i) else {
                        unreachable!()
                    };
                    vb.add_value(v.as_ref()).unwrap();
                }
                vb.end_array().unwrap();
                out.try_append_builder(&mut vb).unwrap();
            }
            Ok(Vector::Flat(out.finish()))
        }
    }

    struct DistExtSum;
    impl AggregateUdf for DistExtSum {
        fn id(&self) -> FunctionId {
            FunctionId::new("test", "DIST_EXT_SUM", 1)
        }
        fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
            if req.argument_types == [DataType::Int64] {
                Ok(ResolvedSignature {
                    argument_types: vec![DataType::Int64],
                })
            } else {
                Err(UdfValueError::InvalidCast("expected (Int64)".into()).into())
            }
        }
        fn bind(&self, _: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
            Ok(vec![])
        }
        fn restore(
            &self,
            _: &[DataType],
            _: &[u8],
        ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
            Ok((
                AggregateFacts {
                    return_type: DataType::Int64,
                    nullable: true,
                    state_fields: vec![StateField {
                        name: "sum".into(),
                        data_type: DataType::Int64,
                        nullable: true,
                    }],
                    bytes_per_group: 16,
                },
                Arc::new(DistExtSumBound),
            ))
        }
    }
    struct DistExtSumBound;
    impl BoundAggregate for DistExtSumBound {
        fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
            Box::new(DistExtSumAcc { sums: Vec::new() })
        }
    }
    struct DistExtSumAcc {
        sums: Vec<Option<i64>>,
    }
    impl GroupsAccumulator for DistExtSumAcc {
        fn resize(&mut self, total_groups: usize) {
            self.sums.resize(total_groups, None);
        }
        fn update_batch(
            &mut self,
            args: &[&Vector],
            group_ids: &[u32],
            active: Option<&goose_vector::SelectivityVector>,
            _: &EvalContext<'_>,
        ) -> Result<(), UdfError> {
            for (row, &gid) in group_ids.iter().enumerate() {
                if active.is_some_and(|m| !m.is_selected(row)) {
                    continue;
                }
                if let ScalarValue::Int64(v) = args[0].get_scalar(row) {
                    let slot = &mut self.sums[gid as usize];
                    *slot = Some(slot.unwrap_or(0) + v);
                }
            }
            Ok(())
        }
        fn merge_batch(
            &mut self,
            states: &[&Vector],
            group_ids: &[u32],
            active: Option<&goose_vector::SelectivityVector>,
            ctx: &EvalContext<'_>,
        ) -> Result<(), UdfError> {
            self.update_batch(states, group_ids, active, ctx)
        }
        fn emit_state(&self, _: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
            let vals: Vec<ScalarValue> = self
                .sums
                .iter()
                .map(|s| s.map_or(ScalarValue::Null(DataType::Int64), ScalarValue::Int64))
                .collect();
            Ok(vec![Vector::from_scalars(&DataType::Int64, &vals).unwrap()])
        }
        fn evaluate(&self, ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
            Ok(self.emit_state(ctx)?.pop().unwrap())
        }
    }

    let mut reg = UdfRegistry::builder();
    reg.register_scalar(Arc::new(DistVariantScalar)).unwrap();
    reg.register_aggregate(Arc::new(DistExtSum)).unwrap();
    let registry = Arc::new(reg.build());

    // Start 2 TCP workers sharing the registry.
    let spawn_worker = |name: &str| {
        let mut cfg = ExecutionConfig::default().with_num_drivers(2);
        cfg.worker_id = Some(name.into());
        cfg.udf_registry = registry.clone();
        WorkerNode::start_with_storage(
            "127.0.0.1:0",
            cfg,
            Arc::new(goose_lakehouse::IoStorageProvider::default()),
        )
        .unwrap()
    };
    let w1 = spawn_worker("worker-1");
    let w2 = spawn_worker("worker-2");

    let mut dist_cfg = ExecutionConfig::default()
        .with_num_drivers(2)
        .with_execution_mode(ExecutionMode::DistributedTcp {
            worker_addrs: vec![w1.addr().to_string(), w2.addr().to_string()],
        });
    dist_cfg.udf_registry = registry.clone();

    // Part A: 2-worker distributed ExternalAgg with `distinct: true` on [1, 1, 2, 2, NULL]
    // split across 2 partitions -> MUST yield 3 (NOT 6)!
    let agg_schema = Schema::new(vec![
        Field::new("g", DataType::Int64, false).with_id(goose_ir::next_column_id()),
        Field::new("x", DataType::Int64, true).with_id(goose_ir::next_column_id()),
    ]);
    let part0 = RowVector::new(
        Arc::new(agg_schema.clone()),
        vec![
            Vector::from_scalars(
                &DataType::Int64,
                &[
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(2),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Int64,
                &[
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(2),
                    ScalarValue::Null(DataType::Int64),
                    ScalarValue::Null(DataType::Int64),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let part1 = RowVector::new(
        Arc::new(agg_schema.clone()),
        vec![
            Vector::from_scalars(
                &DataType::Int64,
                &[
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(2),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Int64,
                &[
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(2),
                    ScalarValue::Null(DataType::Int64),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let agg_catalog = std::collections::HashMap::from([(
        "nums".into(),
        Arc::new(MemoryTableSource::new(
            "nums",
            agg_schema.clone(),
            vec![part0, part1],
        )) as Arc<dyn TableSource>,
    )]);
    let ext_sum_ref = ExternalAggregateRef {
        id: FunctionId::new("test", "DIST_EXT_SUM", 1),
        argument_types: vec![DataType::Int64],
        payload: vec![],
        return_type: DataType::Int64,
        nullable: true,
        state_fields: vec![StateField {
            name: "sum".into(),
            data_type: DataType::Int64,
            nullable: true,
        }],
        bytes_per_group: 16,
    };
    let g_col = goose_ir::col_ref(agg_schema.field(0));
    let x_col = goose_ir::col_ref(agg_schema.field(1));
    let distinct_sum_expr = Expr::Aggregate {
        func: AggregateFunctionRef::External(Box::new(ext_sum_ref.clone())),
        args: vec![x_col.clone()],
        order_by: Box::default(),
        distinct: true,
        ignore_nulls: false,
        limit: None,
        filter: None,
        data_type: DataType::Int64,
    };

    // Verify plan_codec rejects Partial mode for DISTINCT external aggregate, but accepts Single.
    let bad_partial = PhysicalPlan::HashAgg {
        grouping_plan: Default::default(),
        input: Box::new(PhysicalPlan::Scan {
            spec: goose_ir::TableScanSpec::new("nums", agg_schema.clone()),
        }),
        group_exprs: vec![],
        aggr_exprs: vec![distinct_sum_expr.clone()],
        default_groups: vec![],
        default_key_positions: vec![],
        mode: HashAggMode::Partial,
        schema: Schema::new(vec![Field::new("s", DataType::Int64, true)]),
    };
    assert_eq!(
        round_trip(&bad_partial).unwrap_err().code,
        ErrorCode::NotSupported
    );

    // Plan and execute global DISTINCT external aggregate across 2 workers.
    let global_logical = goose_ir::LogicalPlan::Aggregate {
        input: Box::new(goose_ir::LogicalPlan::TableScan(
            goose_ir::TableScanSpec::new("nums", agg_schema.clone()),
        )),
        group_exprs: vec![],
        grouping_sets: vec![],
        default_groups: vec![],
        aggr_exprs: vec![distinct_sum_expr.clone()],
        schema: Schema::new(vec![Field::new("s", DataType::Int64, true)]),
    };
    let planner = goose_exec::PhysicalPlanner::new(&dist_cfg, &agg_catalog);
    let global_phys = planner.plan(&global_logical).unwrap();
    let (global_res, _) = Coordinator::execute(&global_phys, &dist_cfg, &agg_catalog).unwrap();
    assert_eq!(global_res.len(), 1);
    assert_eq!(
        global_res[0].columns[0].get_scalar(0),
        ScalarValue::Int64(3)
    );

    // Plan and execute grouped DISTINCT external aggregate across 2 workers.
    let grouped_logical = goose_ir::LogicalPlan::Aggregate {
        input: Box::new(goose_ir::LogicalPlan::TableScan(
            goose_ir::TableScanSpec::new("nums", agg_schema.clone()),
        )),
        group_exprs: vec![g_col],
        grouping_sets: vec![],
        default_groups: vec![],
        aggr_exprs: vec![distinct_sum_expr],
        schema: Schema::new(vec![
            Field::new("g", DataType::Int64, false),
            Field::new("s", DataType::Int64, true),
        ]),
    };
    let grouped_phys = planner.plan(&grouped_logical).unwrap();
    let (grouped_res, _) = Coordinator::execute(&grouped_phys, &dist_cfg, &agg_catalog).unwrap();
    let mut grouped_rows: Vec<(i64, ScalarValue)> = grouped_res
        .into_iter()
        .flat_map(|b| {
            let b = b.into_compact();
            (0..b.num_rows)
                .map(|r| {
                    let ScalarValue::Int64(g) = b.columns[0].get_scalar(r) else {
                        unreachable!()
                    };
                    (g, b.columns[1].get_scalar(r))
                })
                .collect::<Vec<_>>()
        })
        .collect();
    grouped_rows.sort_by_key(|(g, _)| *g);
    assert_eq!(
        grouped_rows,
        vec![
            (1, ScalarValue::Int64(3)),
            (2, ScalarValue::Null(DataType::Int64)),
        ]
    );

    // Part B: 2-worker distributed Variant ExternalScalar (Variant -> Variant & (Int64, Variant) -> Variant)
    let mut nested = VariantBuilder::new();
    nested.begin_array();
    nested.add_i64(42);
    nested.end_array().unwrap();
    let nested_val = nested.finish().unwrap();

    let v_schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false).with_id(goose_ir::next_column_id()),
        Field::new("v", DataType::Variant, true).with_id(goose_ir::next_column_id()),
    ]);
    let mk_vbatch = |pairs: &[(i64, ScalarValue)]| {
        RowVector::new(
            Arc::new(v_schema.clone()),
            vec![
                Vector::from_scalars(
                    &DataType::Int64,
                    &pairs
                        .iter()
                        .map(|(id, _)| ScalarValue::Int64(*id))
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
                Vector::from_scalars(
                    &DataType::Variant,
                    &pairs.iter().map(|(_, v)| v.clone()).collect::<Vec<_>>(),
                )
                .unwrap(),
            ],
        )
        .unwrap()
    };
    let vp0 = mk_vbatch(&[
        (0, ScalarValue::Variant(VariantValue::int(999))), // filtered out
        (1, ScalarValue::Variant(VariantValue::float(f64::NAN))),
        (2, ScalarValue::Variant(VariantValue::float(f64::INFINITY))),
        (3, ScalarValue::Variant(VariantValue::json_null())),
    ]);
    let vp1 = mk_vbatch(&[
        (
            4,
            ScalarValue::Variant(VariantValue::float(f64::NEG_INFINITY)),
        ),
        (5, ScalarValue::Null(DataType::Variant)),
        (6, ScalarValue::Variant(nested_val.clone())),
    ]);
    let v_catalog = std::collections::HashMap::from([(
        "vtab".into(),
        Arc::new(MemoryTableSource::new(
            "vtab",
            v_schema.clone(),
            vec![vp0, vp1],
        )) as Arc<dyn TableSource>,
    )]);
    let id_col = goose_ir::col_ref(v_schema.field(0));
    let v_col = goose_ir::col_ref(v_schema.field(1));
    let unary_var = Expr::ExternalScalar {
        udf: Box::new(ExternalScalarRef {
            id: FunctionId::new("test", "DIST_TAG_VARIANT", 1),
            payload: vec![],
            argument_types: vec![DataType::Variant],
            return_type: DataType::Variant,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: true,
            null_handling: goose_ir::NullHandling::Strict,
        }),
        args: vec![v_col.clone()],
    };
    let binary_var = Expr::ExternalScalar {
        udf: Box::new(ExternalScalarRef {
            id: FunctionId::new("test", "DIST_TAG_VARIANT", 1),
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
    let v_out_schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("u", DataType::Variant, true),
        Field::new("b", DataType::Variant, true),
    ]);
    let v_plan = PhysicalPlan::Project {
        input: Box::new(PhysicalPlan::Filter {
            input: Box::new(PhysicalPlan::Scan {
                spec: goose_ir::TableScanSpec::new("vtab", v_schema),
            }),
            predicate: id_col.clone().gt(lit(0i64)),
        }),
        exprs: vec![id_col, unary_var, binary_var],
        schema: v_out_schema,
    };
    let (v_res, _) = Coordinator::execute(&v_plan, &dist_cfg, &v_catalog).unwrap();
    let mut v_rows: Vec<(i64, ScalarValue, ScalarValue)> = v_res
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
    v_rows.sort_by_key(|(id, _, _)| *id);
    assert_eq!(v_rows.len(), 6);
    assert!(matches!(
        &v_rows[0].2,
        ScalarValue::Variant(v) if matches!(v.as_ref().as_array().unwrap().get(1), Some(VariantRef::Float(x)) if x.is_nan())
    ));
    assert!(matches!(
        &v_rows[1].2,
        ScalarValue::Variant(v) if matches!(v.as_ref().as_array().unwrap().get(1), Some(VariantRef::Float(x)) if x.is_infinite() && x.is_sign_positive())
    ));
    assert!(matches!(
        &v_rows[2].2,
        ScalarValue::Variant(v) if matches!(v.as_ref().as_array().unwrap().get(1), Some(VariantRef::JsonNull))
    ));
    assert!(matches!(
        &v_rows[3].2,
        ScalarValue::Variant(v) if matches!(v.as_ref().as_array().unwrap().get(1), Some(VariantRef::Float(x)) if x.is_infinite() && x.is_sign_negative())
    ));
    assert!(v_rows[4].1.is_null() && v_rows[4].2.is_null());
    assert!(matches!(
        &v_rows[5].2,
        ScalarValue::Variant(v) if v.as_ref().as_array().unwrap().get(1).unwrap().to_owned() == nested_val
    ));

    drop(w1);
    drop(w2);
}
