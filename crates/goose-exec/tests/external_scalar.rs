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
