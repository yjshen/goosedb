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

use goose_exec::config::ExecutionMode;
use goose_exec::distributed::cluster::{StageMembership, StageRoster};
use goose_exec::distributed::protocol::*;
use goose_exec::distributed::transport::{
    TUNNEL_FRAME_REPLY, TUNNEL_FRAME_REQUEST, TunnelSession, decode_tunnel_frame,
    register_worker_tunnel, unregister_worker_tunnel,
};
use goose_exec::distributed::{Coordinator, DistributedError, WorkerNode};
use goose_exec::udf::*;
use goose_exec::{ExecutionConfig, PhysicalPlan};
use goose_ir::{
    DataType, ErrorCode, Expr, ExternalScalarRef, Fallibility, Field, Partitioning, ScalarValue,
    Schema, Volatility, lit,
};
use goose_vector::Vector;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};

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
        Arc::new(goose_io::IoStorageProvider::default()),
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

    let transport_err =
        Coordinator::execute(&make_plan("SPOOF_TRANSPORT"), &config, &Default::default())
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

    let user_err =
        Coordinator::execute(&make_plan("ALLOW_USER_ERROR"), &config, &Default::default())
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
        let source = Arc::new(MemoryTableSource::new("t_int", scan_schema.clone(), batches))
            as Arc<dyn TableSource>;
        let catalog = std::collections::HashMap::from([("t_int".into(), source)]);
        let out_schema = Schema::new(vec![
            k1_field.clone(),
            k2_field.clone(),
            Field::new("sum_v", DataType::Int64, false),
        ]);
        let plan = PhysicalPlan::HashAgg {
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
        let (out_batches, _) = Coordinator::execute(&plan, &config, &catalog).unwrap();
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
        let source = Arc::new(MemoryTableSource::new("t_dict", scan_schema.clone(), batches))
            as Arc<dyn TableSource>;
        let catalog = std::collections::HashMap::from([("t_dict".into(), source)]);
        let out_schema = Schema::new(vec![
            d1_field.clone(),
            d2_field.clone(),
            Field::new("sum_v", DataType::Int64, false),
        ]);
        let plan = PhysicalPlan::HashAgg {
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
        let (out_batches, _) = Coordinator::execute(&plan, &config, &catalog).unwrap();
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
    let source = Arc::new(MemoryTableSource::new("t", scan_schema.clone(), batches))
        as Arc<dyn TableSource>;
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
        matches!(
            phys_windows[0].filter.as_deref(),
            Some(Expr::Column { .. })
        ),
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
    let source = Arc::new(MemoryTableSource::new("t", scan_schema.clone(), batches))
        as Arc<dyn TableSource>;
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
            start: FrameBound::Preceding(goose_ir::RangeOffset::Float(
                goose_vector::OrderedF64(1.0),
            )),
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
        matches!(part_phys_windows[0].partition_by.as_slice(), [Expr::Column { .. }]),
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
        vec![Vector::from_scalars(
            &DataType::Int64,
            &[
                ScalarValue::Int64(3),
                ScalarValue::Int64(7),
                ScalarValue::Int64(11),
            ],
        )
        .unwrap()],
    )
    .unwrap();
    let k3_source = Arc::new(MemoryTableSource::new("q", k3_schema.clone(), vec![k3_batch]))
        as Arc<dyn TableSource>;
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
            "q",
            k3_schema,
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
    use goose_ir::{
        LogicalPlan, SortExpr, WindowExpr, WindowFunc, col_ref, next_column_id,
    };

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
        WindowExpr::stage_schema(&[volatile_filtered.clone()], &["w"], None, &scan_schema)
            .unwrap();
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
