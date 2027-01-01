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
            _ => udf.return_type = DataType::Variant,
        }
        assert_eq!(
            round_trip(&project(bad)).unwrap_err().code,
            ErrorCode::DataCorruption
        );
    }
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
            let decoded = round_trip(&ok_plan)
                .expect("250 nested WithCtes should round-trip cleanly");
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
