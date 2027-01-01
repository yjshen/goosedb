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

#![cfg(feature = "bind")]

use std::sync::Arc;

use goose_common::ErrorCode;
use goose_function::AggregateFacts;
use goose_function::AggregateUdf;
use goose_function::BoundAggregate;
use goose_function::BoundUdf;
use goose_function::DriverContext;
use goose_function::EvalContext;
use goose_function::GroupsAccumulator;
use goose_function::ResolveRequest;
use goose_function::ResolvedSignature;
use goose_function::ScalarBatch;
use goose_function::ScalarUdf;
use goose_function::StateField;
use goose_function::UdfArg;
use goose_function::UdfError;
use goose_function::UdfFacts;
use goose_function::UdfFatalError;
use goose_function::UdfRegistry;
use goose_function::UdfState;
use goose_function::UdfValueError;
use goose_ir::AggregateFunctionRef;
use goose_ir::DataType;
use goose_ir::Expr;
use goose_ir::Fallibility;
use goose_ir::Field;
use goose_ir::FunctionId;
use goose_ir::LogicalPlan;
use goose_ir::NullHandling;
use goose_ir::ScalarValue;
use goose_ir::Schema;
use goose_ir::Volatility;
use goose_plan::ExprId;
use goose_plan::ExprNode;
use goose_plan::MAX_EXPR_VISITS;
use goose_plan::MAX_OUTPUT_FIELDS;
use goose_plan::MAX_PLAN_CTES;
use goose_plan::MAX_PLAN_DEPTH;
use goose_plan::MAX_PLAN_NODES;
use goose_plan::MAX_SUBQUERY_DEPTH;
use goose_plan::MAX_TOTAL_BOUND_FIELDS;
use goose_plan::NodeId;
use goose_plan::PLAN_PROTOCOL_VERSION;
use goose_plan::PlanAggExpr;
use goose_plan::PlanBinaryOp;
use goose_plan::PlanBindContext;
use goose_plan::PlanBindError;
use goose_plan::PlanCteDef;
use goose_plan::PlanCteId;
use goose_plan::PlanEnvelope;
use goose_plan::PlanExternalFunc;
use goose_plan::PlanField;
use goose_plan::PlanFloat32;
use goose_plan::PlanFloat64;
use goose_plan::PlanGroupExpr;
use goose_plan::PlanGroupingSet;
use goose_plan::PlanJoinKind;
use goose_plan::PlanLiteral;
use goose_plan::PlanNode;
use goose_plan::PlanOptions;
use goose_plan::PlanRangeFrameBound;
use goose_plan::PlanRangeOffset;
use goose_plan::PlanRowFrameBound;
use goose_plan::PlanSortExpr;
use goose_plan::PlanType;
use goose_plan::PlanWindowExpr;
use goose_plan::PlanWindowFrame;
use goose_plan::ProjectItem;
use goose_plan::ScanBinding;
use goose_plan::bind_plan;
use goose_vector::SelectivityVector;
use goose_vector::Vector;

struct MockBindCtx {
    registry: UdfRegistry,
    table_schema: Schema,
}

impl Default for MockBindCtx {
    fn default() -> Self {
        Self {
            registry: UdfRegistry::default(),
            table_schema: Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("name", DataType::Utf8, true),
            ]),
        }
    }
}

impl PlanBindContext for MockBindCtx {
    fn resolve_scan(
        &mut self,
        _scan_id: u32,
        binding: &ScanBinding,
    ) -> Result<(String, Schema), PlanBindError> {
        match binding {
            ScanBinding::CatalogTable { name, .. } => Ok((name.clone(), self.table_schema.clone())),
            ScanBinding::Range { .. } => Ok((
                "range".into(),
                Schema::new(vec![Field::new("range", DataType::Int64, false)]),
            )),
            _ => Err(PlanBindError::invalid_request("unexpected scan binding")),
        }
    }

    fn udf_registry(&self) -> &UdfRegistry {
        &self.registry
    }
}

struct StrictTagUdf;

impl ScalarUdf for StrictTagUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new("spark", "TAG_VALUE", 1)
    }

    fn signatures(&self) -> &[ResolvedSignature] {
        static SIGS: &[ResolvedSignature] = &[];
        SIGS
    }

    fn resolve(
        &self,
        req: &goose_function::ResolveRequest<'_>,
    ) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types == [DataType::Int64] {
            Ok(ResolvedSignature {
                argument_types: vec![DataType::Int64],
            })
        } else {
            Err(goose_function::UdfValueError::InvalidArgument("expected (Int64)".into()).into())
        }
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(b"ok".to_vec())
    }

    fn restore(
        &self,
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if payload != b"ok" {
            return Err(UdfFatalError::InvalidPayload("expected payload 'ok'".into()).into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Utf8,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::CalledOnNullInput,
            },
            Arc::new(StrictTagBound),
        ))
    }
}

struct StrictTagBound;
impl BoundUdf for StrictTagBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(StrictTagState))
    }
}

struct StrictTagState;
impl UdfState for StrictTagState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        Ok(Vector::new_constant(
            ScalarValue::Utf8("tagged".into()),
            batch.rows(),
        ))
    }
}

#[test]
fn json_round_trip_special_floats_decimals_and_binary() {
    let envelope = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::Values {
            schema: vec![
                PlanField {
                    name: "f64_nan".into(),
                    data_type: PlanType::Float64,
                    nullable: false,
                },
                PlanField {
                    name: "f64_neg_zero".into(),
                    data_type: PlanType::Float64,
                    nullable: false,
                },
                PlanField {
                    name: "f64_pos_inf".into(),
                    data_type: PlanType::Float64,
                    nullable: false,
                },
                PlanField {
                    name: "f64_neg_inf".into(),
                    data_type: PlanType::Float64,
                    nullable: false,
                },
                PlanField {
                    name: "f32_neg_zero".into(),
                    data_type: PlanType::Float32,
                    nullable: false,
                },
                PlanField {
                    name: "dec".into(),
                    data_type: PlanType::Decimal {
                        precision: 18,
                        scale: 4,
                    },
                    nullable: true,
                },
                PlanField {
                    name: "bin".into(),
                    data_type: PlanType::Binary,
                    nullable: false,
                },
            ],
            rows: vec![vec![
                PlanLiteral::Float64(PlanFloat64::from_f64(f64::NAN)),
                PlanLiteral::Float64(PlanFloat64::from_f64(-0.0)),
                PlanLiteral::Float64(PlanFloat64::from_f64(f64::INFINITY)),
                PlanLiteral::Float64(PlanFloat64::from_f64(f64::NEG_INFINITY)),
                PlanLiteral::Float32(PlanFloat32::from_f32(-0.0)),
                PlanLiteral::Decimal128 {
                    value: "-12345678901234".into(),
                    precision: 18,
                    scale: 4,
                },
                PlanLiteral::Binary(vec![0, 1, 254, 255]),
            ]],
        }],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };

    let json = serde_json::to_string(&envelope).unwrap();
    let decoded: PlanEnvelope = serde_json::from_str(&json).unwrap();
    assert_eq!(envelope, decoded);

    let mut ctx = MockBindCtx::default();
    let plan = bind_plan(&decoded, &mut ctx).unwrap();
    let LogicalPlan::Values { rows, .. } = &plan else {
        panic!("expected Values plan");
    };
    assert_eq!(rows.len(), 1);
    match &rows[0][0] {
        ScalarValue::Float64(v) => assert!(v.is_nan()),
        other => panic!("expected Float64 NaN, got {other:?}"),
    }
    match &rows[0][1] {
        ScalarValue::Float64(v) => assert!(v == &0.0 && v.is_sign_negative()),
        other => panic!("expected Float64 -0.0, got {other:?}"),
    }
    match &rows[0][2] {
        ScalarValue::Float64(v) => assert!(v.is_infinite() && v.is_sign_positive()),
        other => panic!("expected Float64 +Inf, got {other:?}"),
    }
    match &rows[0][3] {
        ScalarValue::Float64(v) => assert!(v.is_infinite() && v.is_sign_negative()),
        other => panic!("expected Float64 -Inf, got {other:?}"),
    }
    match &rows[0][4] {
        ScalarValue::Float32(v) => assert!(v == &0.0 && v.is_sign_negative()),
        other => panic!("expected Float32 -0.0, got {other:?}"),
    }
    assert_eq!(rows[0][5], ScalarValue::Decimal128(-12345678901234, 18, 4));
    assert_eq!(rows[0][6], ScalarValue::Binary(vec![0, 1, 254, 255]));
}

#[test]
fn deep_250_node_linear_chain_binds_without_stack_overflow() {
    let mut nodes = Vec::with_capacity(252);
    let mut exprs = Vec::with_capacity(752);

    nodes.push(PlanNode::TableScan {
        scan_id: 0,
        projection: Some(vec![0]),
        expected_schema: Some(vec![PlanField {
            name: "id".into(),
            data_type: PlanType::Int64,
            nullable: false,
        }]),
    });

    for step in 0..250u32 {
        let input = NodeId(step);
        if step % 2 == 0 {
            let col_e = ExprId(exprs.len() as u32);
            exprs.push(ExprNode::Column { index: 0 });
            let one_e = ExprId(exprs.len() as u32);
            exprs.push(ExprNode::Literal {
                value: PlanLiteral::Int64(1),
            });
            let add_e = ExprId(exprs.len() as u32);
            exprs.push(ExprNode::Binary {
                left: col_e,
                op: PlanBinaryOp::Add,
                right: one_e,
            });
            nodes.push(PlanNode::Project {
                input,
                items: vec![ProjectItem {
                    expr: add_e,
                    alias: format!("c_{step}"),
                }],
            });
        } else {
            let col_e = ExprId(exprs.len() as u32);
            exprs.push(ExprNode::Column { index: 0 });
            let zero_e = ExprId(exprs.len() as u32);
            exprs.push(ExprNode::Literal {
                value: PlanLiteral::Int64(0),
            });
            let gt_e = ExprId(exprs.len() as u32);
            exprs.push(ExprNode::Binary {
                left: col_e,
                op: PlanBinaryOp::Gt,
                right: zero_e,
            });
            nodes.push(PlanNode::Filter {
                input,
                predicate: gt_e,
            });
        }
    }

    let root = NodeId((nodes.len() - 1) as u32);
    let envelope = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root,
        nodes,
        exprs,
        scans: vec![ScanBinding::CatalogTable {
            name: "items".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };

    let json = serde_json::to_string(&envelope).unwrap();
    let parsed: PlanEnvelope = serde_json::from_str(&json).unwrap();
    let mut ctx = MockBindCtx::default();
    let plan = bind_plan(&parsed, &mut ctx).unwrap();
    assert_eq!(plan.schema().len(), 1);
    assert_eq!(plan.schema().field(0).data_type, DataType::Int64);
}

#[test]
fn rejects_malformed_cyclic_oob_and_type_lying_plans_without_panic() {
    let mut ctx = MockBindCtx::default();

    // Wrong protocol version
    let bad_ver = PlanEnvelope {
        protocol_version: 99,
        root: NodeId(0),
        nodes: vec![PlanNode::Values {
            schema: vec![PlanField {
                name: "x".into(),
                data_type: PlanType::Int64,
                nullable: false,
            }],
            rows: vec![],
        }],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&bad_ver, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    // Cyclic PlanNode graph: node 0 -> node 1 -> node 0
    let cyclic_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![
            PlanNode::Limit {
                input: NodeId(1),
                skip: 0,
                fetch: Some(5),
            },
            PlanNode::Limit {
                input: NodeId(0),
                skip: 0,
                fetch: Some(5),
            },
        ],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&cyclic_plan, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    // Shared diamond PlanNode (prevents exponential expansion)
    let shared_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Union {
                inputs: vec![NodeId(0), NodeId(0)],
            },
        ],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&shared_plan, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    // Cyclic ExprNode graph
    let cyclic_expr = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Filter {
                input: NodeId(0),
                predicate: ExprId(0),
            },
        ],
        exprs: vec![ExprNode::Unary {
            op: goose_plan::PlanUnaryOp::Not,
            expr: ExprId(0),
        }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&cyclic_expr, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    // Out-of-bounds column index
    let oob_col = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Sort {
                input: NodeId(0),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
            },
        ],
        exprs: vec![ExprNode::Column { index: 5 }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&oob_col, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    // Type-lying expected_schema on TableScan (claims Utf8 for Int64 column)
    let lying_scan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: Some(vec![0]),
            expected_schema: Some(vec![PlanField {
                name: "id".into(),
                data_type: PlanType::Utf8,
                nullable: false,
            }]),
        }],
        exprs: vec![],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&lying_scan, &mut ctx).unwrap_err().code,
        ErrorCode::TypeMismatch
    );

    // Non-Boolean filter predicate
    let non_bool_filter = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Filter {
                input: NodeId(0),
                predicate: ExprId(0),
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&non_bool_filter, &mut ctx).unwrap_err().code,
        ErrorCode::TypeMismatch
    );

    // Oversized node table (> MAX_PLAN_NODES)
    let too_many_nodes = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            };
            MAX_PLAN_NODES + 1
        ],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&too_many_nodes, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );
}

#[test]
fn external_scalar_is_rebound_authoritatively_via_host_udf_registry() {
    let mut builder = UdfRegistry::builder();
    builder.register_scalar(Arc::new(StrictTagUdf)).unwrap();
    let mut ctx = MockBindCtx {
        registry: builder.build(),
        ..Default::default()
    };

    let make_plan = |payload: Vec<u8>| PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: Some(vec![0]),
                expected_schema: None,
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![ProjectItem {
                    expr: ExprId(1),
                    alias: "tag".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "TAG_VALUE".into(),
                    version: 1,
                    payload,
                },
                args: vec![ExprId(0)],
            },
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };

    // Valid payload derives host return_type=Utf8, nullable=true, fallibility=Fallible.
    let bound = bind_plan(&make_plan(b"ok".to_vec()), &mut ctx).unwrap();
    assert_eq!(bound.schema().field(0).name, "tag");
    assert_eq!(bound.schema().field(0).data_type, DataType::Utf8);
    assert!(bound.schema().field(0).nullable);
    let LogicalPlan::Project { exprs, .. } = &bound else {
        panic!("expected Project");
    };
    let Expr::ExternalScalar { udf, .. } = &exprs[0] else {
        panic!("expected ExternalScalar");
    };
    assert_eq!(udf.fallibility, Fallibility::Fallible);
    assert_eq!(udf.null_handling, NullHandling::CalledOnNullInput);

    // Corrupted payload is rejected by host restore.
    assert_eq!(
        bind_plan(&make_plan(b"bad".to_vec()), &mut ctx)
            .unwrap_err()
            .code,
        ErrorCode::DataCorruption
    );
}

struct StrictLatchSumUdaf;

impl AggregateUdf for StrictLatchSumUdaf {
    fn id(&self) -> FunctionId {
        FunctionId::new("spark", "LATCH_SUM", 1)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() == 1
            && matches!(
                req.argument_types[0],
                DataType::Int32 | DataType::Int64 | DataType::Null
            )
        {
            Ok(ResolvedSignature {
                argument_types: vec![DataType::Int64],
            })
        } else {
            Err(UdfValueError::InvalidCast("expected single integer argument".into()).into())
        }
    }

    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(vec![1])
    }

    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
        if arg_types != [DataType::Int64] || payload.len() != 1 || payload[0] > 1 {
            return Err(UdfFatalError::InvalidPayload("payload must be [0] or [1]".into()).into());
        }
        Ok((
            AggregateFacts {
                return_type: DataType::Int64,
                nullable: true,
                state_fields: vec![
                    StateField {
                        name: "sum".into(),
                        data_type: DataType::Int64,
                        nullable: false,
                    },
                    StateField {
                        name: "has_val".into(),
                        data_type: DataType::Boolean,
                        nullable: false,
                    },
                    StateField {
                        name: "overflow".into(),
                        data_type: DataType::Boolean,
                        nullable: false,
                    },
                ],
                bytes_per_group: 24,
            },
            Arc::new(NoopBoundAgg),
        ))
    }
}

struct NoopBoundAgg;

impl BoundAggregate for NoopBoundAgg {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(NoopAcc)
    }
}

struct NoopAcc;

impl GroupsAccumulator for NoopAcc {
    fn resize(&mut self, _total_groups: usize) {}

    fn update_batch(
        &mut self,
        _args: &[&Vector],
        _group_ids: &[u32],
        _active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        Ok(())
    }

    fn merge_batch(
        &mut self,
        _states: &[&Vector],
        _group_ids: &[u32],
        _active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        Ok(vec![])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        Ok(Vector::new_null(DataType::Int64, 0))
    }
}

#[test]
fn aggregate_json_round_trip_rebind_and_rejections() {
    let mut builder = UdfRegistry::builder();
    builder
        .register_aggregate(Arc::new(StrictLatchSumUdaf))
        .unwrap();
    let mut ctx = MockBindCtx {
        registry: builder.build(),
        table_schema: Schema::new(vec![
            Field::new("grp", DataType::Utf8, true),
            Field::new("val", DataType::Int32, false),
            Field::new("flag", DataType::Boolean, false),
        ]),
    };

    // 1. Grouped aggregate with builtin COUNT/MIN + external UDAF with FILTER + JSON round-trip.
    let grouped = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![PlanGroupExpr {
                    expr: ExprId(0),
                    alias: "grp".into(),
                }],
                aggr_exprs: vec![
                    PlanAggExpr::Builtin {
                        func: "COUNT".into(),
                        args: vec![],
                        distinct: false,
                        filter: None,
                        ignore_nulls: false,
                        alias: "cnt".into(),
                    },
                    PlanAggExpr::Builtin {
                        func: "min".into(),
                        args: vec![ExprId(1)],
                        distinct: false,
                        filter: None,
                        ignore_nulls: false,
                        alias: "min_val".into(),
                    },
                    PlanAggExpr::External {
                        func: PlanExternalFunc {
                            namespace: "spark".into(),
                            name: "LATCH_SUM".into(),
                            version: 1,
                            payload: vec![1],
                        },
                        args: vec![ExprId(1)],
                        distinct: false,
                        filter: Some(ExprId(2)),
                        alias: "latch_sum".into(),
                    },
                ],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 2 },
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };

    let json = serde_json::to_string(&grouped).unwrap();
    let decoded: PlanEnvelope = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, grouped);

    let bound = bind_plan(&decoded, &mut ctx).unwrap();
    let out = bound.schema();
    assert_eq!(out.len(), 4);
    assert_eq!(out.field(0).name, "grp");
    assert_eq!(out.field(1).name, "cnt");
    assert_eq!(out.field(1).data_type, DataType::Int64);
    assert!(!out.field(1).nullable);
    assert_eq!(out.field(2).name, "min_val");
    assert_eq!(out.field(2).data_type, DataType::Int32);
    // Grouped unfiltered MIN over NOT NULL input is non-null.
    assert!(!out.field(2).nullable);
    assert_eq!(out.field(3).name, "latch_sum");
    assert_eq!(out.field(3).data_type, DataType::Int64);
    assert!(out.field(3).nullable);

    // Verify authoritative host re-binding coerced Int32 -> Int64 and attached state_fields.
    let LogicalPlan::Aggregate { aggr_exprs, .. } = &bound else {
        panic!("expected Aggregate");
    };
    let Expr::Aggregate {
        func: AggregateFunctionRef::External(call),
        args,
        filter,
        ..
    } = &aggr_exprs[2]
    else {
        panic!("expected external aggregate");
    };
    assert_eq!(call.argument_types, vec![DataType::Int64]);
    assert_eq!(call.state_fields.len(), 3);
    assert_eq!(call.bytes_per_group, 24);
    assert_eq!(args[0].get_type(), DataType::Int64);
    assert!(filter.is_some());

    // 2. Global aggregate (no group_exprs) + grouping_sets also pass Phase::Bound verification.
    let global = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![],
                aggr_exprs: vec![
                    PlanAggExpr::Builtin {
                        func: "MAX".into(),
                        args: vec![ExprId(0)],
                        distinct: false,
                        filter: None,
                        ignore_nulls: false,
                        alias: "max_v".into(),
                    },
                    PlanAggExpr::External {
                        func: PlanExternalFunc {
                            namespace: "spark".into(),
                            name: "LATCH_SUM".into(),
                            version: 1,
                            payload: vec![0],
                        },
                        args: vec![ExprId(0)],
                        distinct: false,
                        filter: None,
                        alias: "try_sum".into(),
                    },
                ],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![ExprNode::Column { index: 1 }],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let bound_global = bind_plan(&global, &mut ctx).unwrap();
    // Global MAX is nullable because empty input yields NULL.
    assert!(bound_global.schema().field(0).nullable);

    let with_sets = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![PlanGroupExpr {
                    expr: ExprId(0),
                    alias: "grp".into(),
                }],
                aggr_exprs: vec![PlanAggExpr::Builtin {
                    func: "COUNT".into(),
                    args: vec![],
                    distinct: false,
                    filter: None,
                    ignore_nulls: false,
                    alias: "cnt".into(),
                }],
                grouping_sets: vec![
                    PlanGroupingSet {
                        id: 0,
                        keys: vec![0],
                    },
                    PlanGroupingSet {
                        id: 1,
                        keys: vec![],
                    },
                ],
                default_groups: vec![vec![
                    PlanLiteral::Null(PlanType::Utf8),
                    PlanLiteral::Int64(1),
                ]],
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let bound_sets = bind_plan(&with_sets, &mut ctx).unwrap();
    assert_eq!(bound_sets.schema().field(1).name, "grouping_set_id");

    // 3. Rejections: unknown UDAF, bad payload, DISTINCT on external UDAF, unknown builtin.
    let mut unknown_udaf = global.clone();
    if let PlanNode::Aggregate { aggr_exprs, .. } = &mut unknown_udaf.nodes[1] {
        aggr_exprs[1] = PlanAggExpr::External {
            func: PlanExternalFunc {
                namespace: "spark".into(),
                name: "MISSING_UDAF".into(),
                version: 1,
                payload: vec![],
            },
            args: vec![ExprId(0)],
            distinct: false,
            filter: None,
            alias: "bad".into(),
        };
    }
    assert_eq!(
        bind_plan(&unknown_udaf, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidSql
    );

    let mut bad_payload = global.clone();
    if let PlanNode::Aggregate { aggr_exprs, .. } = &mut bad_payload.nodes[1] {
        aggr_exprs[1] = PlanAggExpr::External {
            func: PlanExternalFunc {
                namespace: "spark".into(),
                name: "LATCH_SUM".into(),
                version: 1,
                payload: vec![9, 9],
            },
            args: vec![ExprId(0)],
            distinct: false,
            filter: None,
            alias: "bad".into(),
        };
    }
    assert_eq!(
        bind_plan(&bad_payload, &mut ctx).unwrap_err().code,
        ErrorCode::DataCorruption
    );

    let mut distinct_udaf = global.clone();
    if let PlanNode::Aggregate { aggr_exprs, .. } = &mut distinct_udaf.nodes[1] {
        aggr_exprs[1] = PlanAggExpr::External {
            func: PlanExternalFunc {
                namespace: "spark".into(),
                name: "LATCH_SUM".into(),
                version: 1,
                payload: vec![1],
            },
            args: vec![ExprId(0)],
            distinct: true,
            filter: None,
            alias: "bad".into(),
        };
    }
    let bound_distinct_udaf = bind_plan(&distinct_udaf, &mut ctx).unwrap();
    assert!(matches!(
        &bound_distinct_udaf,
        LogicalPlan::Aggregate { aggr_exprs, .. }
            if matches!(
                &aggr_exprs[1],
                Expr::Aggregate {
                    func: AggregateFunctionRef::External(_),
                    distinct: true,
                    ..
                }
            )
    ));

    let mut unknown_builtin = global;
    if let PlanNode::Aggregate { aggr_exprs, .. } = &mut unknown_builtin.nodes[1] {
        aggr_exprs[0] = PlanAggExpr::Builtin {
            func: "NO_SUCH_AGG".into(),
            args: vec![],
            distinct: false,
            filter: None,
            ignore_nulls: false,
            alias: "bad".into(),
        };
    }
    assert_eq!(
        bind_plan(&unknown_builtin, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );
}

#[test]
fn join_json_round_trip_nullability_and_rejections() {
    let mut ctx = MockBindCtx::default();

    let make_join_env = |kind: PlanJoinKind, op: Option<PlanBinaryOp>| {
        let mut exprs = Vec::new();
        let condition = op.map(|bin_op| {
            exprs.push(ExprNode::Column { index: 0 });
            exprs.push(ExprNode::Column { index: 2 });
            exprs.push(ExprNode::Binary {
                left: ExprId(0),
                op: bin_op,
                right: ExprId(1),
            });
            ExprId(2)
        });
        PlanEnvelope {
            protocol_version: PLAN_PROTOCOL_VERSION,
            root: NodeId(2),
            nodes: vec![
                PlanNode::Values {
                    schema: vec![
                        PlanField {
                            name: "lk".into(),
                            data_type: PlanType::Int64,
                            nullable: false,
                        },
                        PlanField {
                            name: "lv".into(),
                            data_type: PlanType::Utf8,
                            nullable: false,
                        },
                    ],
                    rows: vec![],
                },
                PlanNode::Values {
                    schema: vec![
                        PlanField {
                            name: "rk".into(),
                            data_type: PlanType::Int64,
                            nullable: false,
                        },
                        PlanField {
                            name: "rv".into(),
                            data_type: PlanType::Int32,
                            nullable: false,
                        },
                    ],
                    rows: vec![],
                },
                PlanNode::Join {
                    left: NodeId(0),
                    right: NodeId(1),
                    kind,
                    condition,
                },
            ],
            exprs,
            scans: vec![],
            options: PlanOptions::default(),
        }
    };

    // All 8 PlanJoinKind variants + IsNotDistinctFrom round-trip through JSON and derive
    // authoritative host output schemas and nullability.
    let cases: &[(PlanJoinKind, Option<PlanBinaryOp>, &[(&str, bool)])] = &[
        (
            PlanJoinKind::Inner,
            Some(PlanBinaryOp::Eq),
            &[("lk", false), ("lv", false), ("rk", false), ("rv", false)],
        ),
        (
            PlanJoinKind::Inner,
            Some(PlanBinaryOp::IsNotDistinctFrom),
            &[("lk", false), ("lv", false), ("rk", false), ("rv", false)],
        ),
        (
            PlanJoinKind::Left,
            Some(PlanBinaryOp::Eq),
            &[("lk", false), ("lv", false), ("rk", true), ("rv", true)],
        ),
        (
            PlanJoinKind::Right,
            Some(PlanBinaryOp::Eq),
            &[("lk", true), ("lv", true), ("rk", false), ("rv", false)],
        ),
        (
            PlanJoinKind::Full,
            Some(PlanBinaryOp::IsNotDistinctFrom),
            &[("lk", true), ("lv", true), ("rk", true), ("rv", true)],
        ),
        (
            PlanJoinKind::Cross,
            None,
            &[("lk", false), ("lv", false), ("rk", false), ("rv", false)],
        ),
        (
            PlanJoinKind::LeftSemi,
            Some(PlanBinaryOp::Eq),
            &[("lk", false), ("lv", false)],
        ),
        (
            PlanJoinKind::LeftAnti,
            Some(PlanBinaryOp::Eq),
            &[("lk", false), ("lv", false)],
        ),
        (
            PlanJoinKind::RightSemi,
            Some(PlanBinaryOp::Eq),
            &[("rk", false), ("rv", false)],
        ),
    ];

    for (kind, op, expected_fields) in cases {
        let env = make_join_env(*kind, *op);
        let json = serde_json::to_string(&env).unwrap();
        let decoded: PlanEnvelope = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, env);

        let bound = bind_plan(&decoded, &mut ctx).unwrap();
        let schema = bound.schema();
        let actual: Vec<(&str, bool)> = schema
            .fields
            .iter()
            .map(|f| (f.name.as_str(), f.nullable))
            .collect();
        assert_eq!(actual.as_slice(), *expected_fields, "kind={kind:?}");
    }

    // Self-join referencing the same scan_id twice produces distinct bound ColumnIds.
    let self_join = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Join {
                left: NodeId(0),
                right: NodeId(1),
                kind: PlanJoinKind::Left,
                condition: Some(ExprId(2)),
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 2 },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Eq,
                right: ExprId(1),
            },
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let bound_self = bind_plan(&self_join, &mut ctx).unwrap();
    let self_schema = bound_self.schema();
    assert_eq!(self_schema.len(), 4);
    assert_ne!(
        self_schema.field(0).column_id(),
        self_schema.field(2).column_id()
    );
    assert!(!self_schema.field(0).nullable);
    assert!(self_schema.field(2).nullable);

    // Reject Cross join with a condition.
    let bad_cross = make_join_env(PlanJoinKind::Cross, Some(PlanBinaryOp::Eq));
    assert_eq!(
        bind_plan(&bad_cross, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    // Reject non-Boolean join condition.
    let non_bool_cond = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "b".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Join {
                left: NodeId(0),
                right: NodeId(1),
                kind: PlanJoinKind::Inner,
                condition: Some(ExprId(0)),
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&non_bool_cond, &mut ctx).unwrap_err().code,
        ErrorCode::TypeMismatch
    );

    // Reject out-of-range combined column index in join condition.
    let oob_cond = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Boolean,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "b".into(),
                    data_type: PlanType::Boolean,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Join {
                left: NodeId(0),
                right: NodeId(1),
                kind: PlanJoinKind::Inner,
                condition: Some(ExprId(0)),
            },
        ],
        exprs: vec![ExprNode::Column { index: 2 }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&oob_cond, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    // Reject shared child NodeId across both join inputs.
    let shared_join = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Join {
                left: NodeId(0),
                right: NodeId(0),
                kind: PlanJoinKind::Cross,
                condition: None,
            },
        ],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&shared_join, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );
}

#[test]
fn binds_row_number_variant_literal_statement_clock_and_distinct_aggs() {
    let mut ctx = MockBindCtx::default();

    // 1. PlanNode::Window(row_number) lowers to LogicalPlan::Window with Int64 non-null output column.
    let rn_env = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "k".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(2)], vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![],
                order_by: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
                window_exprs: vec![PlanWindowExpr {
                    func: "row_number".into(),
                    args: vec![],
                    frame: None,
                    filter: None,
                    ignore_nulls: false,
                    alias: "__rn".into(),
                }],
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let rn_roundtrip: PlanEnvelope =
        serde_json::from_str(&serde_json::to_string(&rn_env).unwrap()).unwrap();
    let rn_plan = bind_plan(&rn_roundtrip, &mut ctx).unwrap();
    assert_eq!(rn_plan.schema().len(), 2);
    assert_eq!(rn_plan.schema().field(1).name, "__rn");
    assert_eq!(rn_plan.schema().field(1).data_type, DataType::Int64);
    assert!(!rn_plan.schema().field(1).nullable);

    // Reject conflicting window alias.
    let mut bad_rn = rn_env.clone();
    if let PlanNode::Window { window_exprs, .. } = &mut bad_rn.nodes[1] {
        window_exprs[0].alias = "k".into();
    }
    assert_eq!(
        bind_plan(&bad_rn, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    // 2. PlanLiteral::Variant binds valid JSON and rejects malformed JSON.
    let variant_env = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::Values {
            schema: vec![PlanField {
                name: "v".into(),
                data_type: PlanType::Variant,
                nullable: false,
            }],
            rows: vec![vec![PlanLiteral::Variant(r#"{"a":[1,2]}"#.into())]],
        }],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let bound_var = bind_plan(&variant_env, &mut ctx).unwrap();
    assert_eq!(bound_var.schema().field(0).data_type, DataType::Variant);

    let bad_var = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::Values {
            schema: vec![PlanField {
                name: "v".into(),
                data_type: PlanType::Variant,
                nullable: false,
            }],
            rows: vec![vec![PlanLiteral::Variant("{bad json".into())]],
        }],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&bad_var, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    // 3. PlanOptions statement_timestamp_micros + session_timezone folds CURRENT_TIMESTAMP /
    //    NOW / CURRENT_DATE deterministically.
    //    2026-01-02T01:30:00Z = UTC date 2026-01-02, America/Los_Angeles (UTC-8) date 2026-01-01.
    let ts_micros = 1_767_317_400_000_000_i64;
    let clock_env = |tz: Option<&str>| PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "dummy".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![
                    ProjectItem {
                        expr: ExprId(0),
                        alias: "ts".into(),
                    },
                    ProjectItem {
                        expr: ExprId(1),
                        alias: "d".into(),
                    },
                ],
            },
        ],
        exprs: vec![
            ExprNode::ScalarFunction {
                name: "current_timestamp".into(),
                args: vec![],
            },
            ExprNode::ScalarFunction {
                name: "current_date".into(),
                args: vec![],
            },
        ],
        scans: vec![],
        options: PlanOptions {
            statement_timestamp_micros: Some(ts_micros),
            session_timezone: tz.map(str::to_owned),
            variant_wire_format: None,
        },
    };
    let utc_plan = bind_plan(&clock_env(Some("UTC")), &mut ctx).unwrap();
    let la_plan = bind_plan(&clock_env(Some("America/Los_Angeles")), &mut ctx).unwrap();
    let LogicalPlan::Project {
        exprs: utc_exprs, ..
    } = &utc_plan
    else {
        panic!("expected Project");
    };
    let LogicalPlan::Project {
        exprs: la_exprs, ..
    } = &la_plan
    else {
        panic!("expected Project");
    };
    assert_eq!(
        utc_exprs[0],
        goose_ir::Expr::Literal(ScalarValue::TimestampMicros(ts_micros))
    );
    assert_eq!(
        la_exprs[0],
        goose_ir::Expr::Literal(ScalarValue::TimestampMicros(ts_micros))
    );
    let goose_ir::Expr::Literal(ScalarValue::Date32(utc_day)) = utc_exprs[1] else {
        panic!("expected Date32 literal");
    };
    let goose_ir::Expr::Literal(ScalarValue::Date32(la_day)) = la_exprs[1] else {
        panic!("expected Date32 literal");
    };
    assert_eq!(utc_day - la_day, 1);

    // Invalid timezone fails fast.
    assert!(bind_plan(&clock_env(Some("Mars/Olympus")), &mut ctx).is_err());

    // 4. Multi-arg COUNT(DISTINCT a, b) is cleanly rejected by AggFunc::Count.
    let multi_count_distinct = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![
                    PlanField {
                        name: "a".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "b".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                ],
                rows: vec![],
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![],
                aggr_exprs: vec![PlanAggExpr::Builtin {
                    func: "count".into(),
                    args: vec![ExprId(0), ExprId(1)],
                    distinct: true,
                    filter: None,
                    ignore_nulls: false,
                    alias: "cnt".into(),
                }],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }, ExprNode::Column { index: 1 }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&multi_count_distinct, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidSql
    );
}

#[test]
fn rejects_unknown_fields_in_wire_json() {
    // Typo "condtion" on PlanNode::Join must fail deserialization instead of silently dropping the filter.
    let join_typo = r#"{
        "protocol_version": 2,
        "root": 2,
        "nodes": [
            {"op": "values", "schema": [{"name": "a", "data_type": {"type": "int64"}, "nullable": false}], "rows": []},
            {"op": "values", "schema": [{"name": "b", "data_type": {"type": "int64"}, "nullable": false}], "rows": []},
            {"op": "join", "left": 0, "right": 1, "kind": "inner", "condtion": 0}
        ],
        "exprs": [{"kind": "literal", "value": {"kind": "boolean", "value": true}}],
        "scans": []
    }"#;
    let err = serde_json::from_str::<PlanEnvelope>(join_typo).unwrap_err();
    assert!(
        err.to_string().contains("unknown field `condtion`"),
        "expected unknown field error for Join typo, got: {err}"
    );

    // Typo "negate" on ExprNode::InList must fail deserialization instead of inverting semantics.
    let in_list_typo = r#"{
        "protocol_version": 2,
        "root": 1,
        "nodes": [
            {"op": "values", "schema": [{"name": "a", "data_type": {"type": "int64"}, "nullable": false}], "rows": []},
            {"op": "filter", "input": 0, "predicate": 2}
        ],
        "exprs": [
            {"kind": "column", "index": 0},
            {"kind": "literal", "value": {"kind": "int64", "value": 1}},
            {"kind": "in_list", "expr": 0, "list": [1], "negate": true}
        ],
        "scans": []
    }"#;
    let err = serde_json::from_str::<PlanEnvelope>(in_list_typo).unwrap_err();
    assert!(
        err.to_string().contains("unknown field `negate`"),
        "expected unknown field error for InList typo, got: {err}"
    );

    // Removed PlanOptions field `ansi_mode` must fail deserialization.
    let removed_option = r#"{
        "protocol_version": 2,
        "root": 0,
        "nodes": [{"op": "values", "schema": [{"name": "a", "data_type": {"type": "int64"}, "nullable": false}], "rows": []}],
        "options": {"ansi_mode": true}
    }"#;
    let err = serde_json::from_str::<PlanEnvelope>(removed_option).unwrap_err();
    assert!(
        err.to_string().contains("unknown field `ansi_mode`"),
        "expected unknown field error for removed ansi_mode, got: {err}"
    );

    // Unknown field on top-level PlanEnvelope and PlanType must fail deserialization.
    let top_level_extra = r#"{
        "protocol_version": 2,
        "root": 0,
        "nodes": [{"op": "values", "schema": [{"name": "a", "data_type": {"type": "int64"}, "nullable": false}], "rows": []}],
        "extra": 123
    }"#;
    assert!(serde_json::from_str::<PlanEnvelope>(top_level_extra).is_err());

    let type_extra = r#"{
        "protocol_version": 2,
        "root": 0,
        "nodes": [{"op": "values", "schema": [{"name": "a", "data_type": {"type": "int64", "precision": 10}, "nullable": false}], "rows": []}]
    }"#;
    assert!(serde_json::from_str::<PlanEnvelope>(type_extra).is_err());
}

#[test]
fn rejects_duplicate_table_scan_projection_indices() {
    let mut ctx = MockBindCtx::default();
    let env = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: Some(vec![0, 1, 0]),
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&env, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert!(
        err.message.contains("Duplicate TableScan projection index"),
        "unexpected error message: {}",
        err.message
    );
}

#[test]
fn window_all_funcs_frames_external_scalar_and_rejections() {
    let mut builder = UdfRegistry::builder();
    builder.register_scalar(Arc::new(StrictTagUdf)).unwrap();
    let mut ctx = MockBindCtx {
        registry: builder.build(),
        table_schema: Schema::new(vec![
            Field::new("p", DataType::Int64, false),
            Field::new("o", DataType::Int64, false),
            Field::new("v", DataType::Float64, true),
            Field::new("d", DataType::Date32, false),
            Field::new("flag", DataType::Boolean, false),
        ]),
    };

    // 1. All 21 built-in WindowFunc names (mixed case) + ROWS/RANGE frames + multi-expr stage
    //    preserve input ColumnIds and assign fresh distinct ColumnIds to appended window fields.
    let all_21 = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![ExprId(0)],
                order_by: vec![PlanSortExpr {
                    expr: ExprId(1),
                    asc: true,
                    nulls_first: false,
                }],
                window_exprs: vec![
                    PlanWindowExpr {
                        func: "ROW_NUMBER".into(),
                        args: vec![],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_rn".into(),
                    },
                    PlanWindowExpr {
                        func: "rank".into(),
                        args: vec![],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_rk".into(),
                    },
                    PlanWindowExpr {
                        func: "dense_rank".into(),
                        args: vec![],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_drk".into(),
                    },
                    PlanWindowExpr {
                        func: "ntile".into(),
                        args: vec![ExprId(5)],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_ntile".into(),
                    },
                    PlanWindowExpr {
                        func: "percent_rank".into(),
                        args: vec![],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_prk".into(),
                    },
                    PlanWindowExpr {
                        func: "cume_dist".into(),
                        args: vec![],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_cd".into(),
                    },
                    PlanWindowExpr {
                        func: "sum".into(),
                        args: vec![ExprId(2)],
                        frame: Some(PlanWindowFrame::Rows {
                            start: PlanRowFrameBound::Preceding(2),
                            end: PlanRowFrameBound::Following(1),
                        }),
                        filter: Some(ExprId(4)),
                        ignore_nulls: false,
                        alias: "w_sum".into(),
                    },
                    PlanWindowExpr {
                        func: "avg".into(),
                        args: vec![ExprId(2)],
                        frame: Some(PlanWindowFrame::Range {
                            start: PlanRangeFrameBound::Preceding(PlanRangeOffset::Exact {
                                value: "10".into(),
                                scale: 0,
                            }),
                            end: PlanRangeFrameBound::CurrentRow,
                        }),
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_avg".into(),
                    },
                    PlanWindowExpr {
                        func: "min".into(),
                        args: vec![ExprId(2)],
                        frame: Some(PlanWindowFrame::Range {
                            start: PlanRangeFrameBound::Preceding(PlanRangeOffset::Float(
                                PlanFloat64::from_f64(2.5),
                            )),
                            end: PlanRangeFrameBound::UnboundedFollowing,
                        }),
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_min".into(),
                    },
                    PlanWindowExpr {
                        func: "max".into(),
                        args: vec![ExprId(2)],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_max".into(),
                    },
                    PlanWindowExpr {
                        func: "count".into(),
                        args: vec![ExprId(2)],
                        frame: None,
                        filter: Some(ExprId(4)),
                        ignore_nulls: false,
                        alias: "w_cnt".into(),
                    },
                    PlanWindowExpr {
                        func: "lag".into(),
                        args: vec![ExprId(2), ExprId(5)],
                        frame: None,
                        filter: None,
                        ignore_nulls: true,
                        alias: "w_lag".into(),
                    },
                    PlanWindowExpr {
                        func: "lead".into(),
                        args: vec![ExprId(2)],
                        frame: None,
                        filter: None,
                        ignore_nulls: true,
                        alias: "w_lead".into(),
                    },
                    PlanWindowExpr {
                        func: "first_value".into(),
                        args: vec![ExprId(2)],
                        frame: None,
                        filter: None,
                        ignore_nulls: true,
                        alias: "w_fv".into(),
                    },
                    PlanWindowExpr {
                        func: "last_value".into(),
                        args: vec![ExprId(2)],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_lv".into(),
                    },
                    PlanWindowExpr {
                        func: "nth_value".into(),
                        args: vec![ExprId(2), ExprId(5)],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_nth".into(),
                    },
                    PlanWindowExpr {
                        func: "stddev_samp".into(),
                        args: vec![ExprId(2)],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_std".into(),
                    },
                    PlanWindowExpr {
                        func: "skewness_samp".into(),
                        args: vec![ExprId(2)],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_sks".into(),
                    },
                    PlanWindowExpr {
                        func: "skewness_pop".into(),
                        args: vec![ExprId(2)],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_skp".into(),
                    },
                    PlanWindowExpr {
                        func: "kurtosis_samp".into(),
                        args: vec![ExprId(2)],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_kts".into(),
                    },
                    PlanWindowExpr {
                        func: "kurtosis_pop".into(),
                        args: vec![ExprId(2)],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "w_ktp".into(),
                    },
                ],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 2 },
            ExprNode::Column { index: 3 },
            ExprNode::Column { index: 4 },
            ExprNode::Literal {
                value: PlanLiteral::Int64(2),
            },
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let json = serde_json::to_string(&all_21).unwrap();
    let decoded: PlanEnvelope = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, all_21);
    let bound = bind_plan(&decoded, &mut ctx).unwrap();
    let LogicalPlan::Window {
        input: win_in,
        schema: win_schema,
        ..
    } = &bound
    else {
        panic!("expected Window");
    };
    assert_eq!(win_schema.len(), 5 + 21);
    for (in_f, out_f) in win_in.schema().fields.iter().zip(&win_schema.fields[..5]) {
        assert_eq!(in_f.column_id(), out_f.column_id());
    }
    let mut ids = std::collections::HashSet::new();
    for f in &win_schema.fields {
        assert!(f.column_id().is_bound());
        assert!(ids.insert(f.column_id()));
    }

    // 2. RANGE Interval frame on Date32 order_by binds cleanly and round-trips JSON.
    let interval_win = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![ExprId(0)],
                order_by: vec![PlanSortExpr {
                    expr: ExprId(1),
                    asc: true,
                    nulls_first: false,
                }],
                window_exprs: vec![PlanWindowExpr {
                    func: "sum".into(),
                    args: vec![ExprId(2)],
                    frame: Some(PlanWindowFrame::Range {
                        start: PlanRangeFrameBound::Preceding(PlanRangeOffset::Interval {
                            months: 1,
                            micros: 86_400_000_000,
                        }),
                        end: PlanRangeFrameBound::CurrentRow,
                    }),
                    filter: None,
                    ignore_nulls: false,
                    alias: "rolling_sum".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 3 },
            ExprNode::Column { index: 2 },
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let interval_json = serde_json::to_string(&interval_win).unwrap();
    assert!(interval_json.contains(r#""micros":"86400000000""#));
    let decoded_interval: PlanEnvelope = serde_json::from_str(&interval_json).unwrap();
    bind_plan(&decoded_interval, &mut ctx).unwrap();

    // 3. Single-expr Window with ExternalScalar binds cleanly; multi-expr Window with
    //    ExternalScalar fails can_share_stage() with InvalidRequest.
    let single_ext_win = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![ExprId(1)],
                order_by: vec![PlanSortExpr {
                    expr: ExprId(2),
                    asc: true,
                    nulls_first: false,
                }],
                window_exprs: vec![PlanWindowExpr {
                    func: "first_value".into(),
                    args: vec![ExprId(1)],
                    frame: None,
                    filter: None,
                    ignore_nulls: false,
                    alias: "fv_tag".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "TAG_VALUE".into(),
                    version: 1,
                    payload: b"ok".to_vec(),
                },
                args: vec![ExprId(0)],
            },
            ExprNode::Column { index: 1 },
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    bind_plan(&single_ext_win, &mut ctx).unwrap();

    let mut multi_ext_win = single_ext_win.clone();
    if let PlanNode::Window { window_exprs, .. } = &mut multi_ext_win.nodes[1] {
        window_exprs.push(PlanWindowExpr {
            func: "row_number".into(),
            args: vec![],
            frame: None,
            filter: None,
            ignore_nulls: false,
            alias: "rn".into(),
        });
    }
    let err = bind_plan(&multi_ext_win, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, Some(NodeId(1)));

    // 4. Rejections: empty window_exprs, duplicate sibling alias, negative RANGE offset.
    let empty_win = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![],
                order_by: vec![],
                window_exprs: vec![],
            },
        ],
        exprs: vec![],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&empty_win, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, Some(NodeId(1)));

    let dup_sibling = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![],
                order_by: vec![],
                window_exprs: vec![
                    PlanWindowExpr {
                        func: "row_number".into(),
                        args: vec![],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "dup".into(),
                    },
                    PlanWindowExpr {
                        func: "rank".into(),
                        args: vec![],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "dup".into(),
                    },
                ],
            },
        ],
        exprs: vec![],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&dup_sibling, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    let mut neg_range = interval_win;
    if let PlanNode::Window { window_exprs, .. } = &mut neg_range.nodes[1] {
        window_exprs[0].frame = Some(PlanWindowFrame::Range {
            start: PlanRangeFrameBound::Preceding(PlanRangeOffset::Interval {
                months: -1,
                micros: 0,
            }),
            end: PlanRangeFrameBound::CurrentRow,
        });
    }
    assert_eq!(
        bind_plan(&neg_range, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );
}

#[test]
fn cte_scoping_shadowing_chained_self_join_and_rejections() {
    let mut ctx = MockBindCtx::default();

    // 1. Nested WithCtes with lexical shadowing + chained CTE + self-join + unused CTE.
    let env = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(9),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "u".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(99)]],
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::Project {
                input: NodeId(3),
                items: vec![ProjectItem {
                    expr: ExprId(2),
                    alias: "a".into(),
                }],
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::Join {
                left: NodeId(5),
                right: NodeId(6),
                kind: PlanJoinKind::Inner,
                condition: Some(ExprId(5)),
            },
            PlanNode::WithCtes {
                ctes: vec![PlanCteDef {
                    id: PlanCteId(0),
                    plan: NodeId(4),
                    materialized: true,
                }],
                body: NodeId(7),
            },
            PlanNode::WithCtes {
                ctes: vec![
                    PlanCteDef {
                        id: PlanCteId(0),
                        plan: NodeId(0),
                        materialized: false,
                    },
                    PlanCteDef {
                        id: PlanCteId(1),
                        plan: NodeId(1),
                        materialized: false,
                    },
                    PlanCteDef {
                        id: PlanCteId(2),
                        plan: NodeId(2),
                        materialized: true,
                    },
                ],
                body: NodeId(8),
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Literal {
                value: PlanLiteral::Int64(3),
            },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Add,
                right: ExprId(1),
            },
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Binary {
                left: ExprId(3),
                op: PlanBinaryOp::Eq,
                right: ExprId(4),
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let roundtrip: PlanEnvelope =
        serde_json::from_str(&serde_json::to_string(&env).unwrap()).unwrap();
    let bound = bind_plan(&roundtrip, &mut ctx).unwrap();
    let schema = bound.schema();
    assert_eq!(schema.len(), 2);
    assert_ne!(schema.field(0).column_id(), schema.field(1).column_id());
    let LogicalPlan::WithCtes {
        ctes: outer_ctes,
        body: outer_body,
    } = &bound
    else {
        panic!("expected outer WithCtes");
    };
    let LogicalPlan::WithCtes {
        ctes: inner_ctes, ..
    } = outer_body.as_ref()
    else {
        panic!("expected inner WithCtes");
    };
    assert_ne!(outer_ctes[0].id, inner_ctes[0].id);

    // 2. Reject forward CTE reference.
    let forward_ref = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(3),
        nodes: vec![
            PlanNode::CteRef { id: PlanCteId(1) },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::WithCtes {
                ctes: vec![
                    PlanCteDef {
                        id: PlanCteId(0),
                        plan: NodeId(0),
                        materialized: false,
                    },
                    PlanCteDef {
                        id: PlanCteId(1),
                        plan: NodeId(1),
                        materialized: false,
                    },
                ],
                body: NodeId(2),
            },
        ],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&forward_ref, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, Some(NodeId(0)));

    // 3. Reject self-referencing CTE.
    let self_ref = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::WithCtes {
                ctes: vec![PlanCteDef {
                    id: PlanCteId(0),
                    plan: NodeId(0),
                    materialized: false,
                }],
                body: NodeId(1),
            },
        ],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        bind_plan(&self_ref, &mut ctx).unwrap_err().code,
        ErrorCode::InvalidRequest
    );

    // 4. Reject duplicate PlanCteId within the same WithCtes block.
    let dup_cte = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(3),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::WithCtes {
                ctes: vec![
                    PlanCteDef {
                        id: PlanCteId(0),
                        plan: NodeId(0),
                        materialized: false,
                    },
                    PlanCteDef {
                        id: PlanCteId(0),
                        plan: NodeId(1),
                        materialized: false,
                    },
                ],
                body: NodeId(2),
            },
        ],
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&dup_cte, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, Some(NodeId(3)));

    // 5. Reject exceeding MAX_PLAN_CTES.
    let mut nodes = Vec::with_capacity(MAX_PLAN_CTES + 3);
    let mut defs = Vec::with_capacity(MAX_PLAN_CTES + 1);
    for i in 0..=(MAX_PLAN_CTES as u32) {
        let nid = NodeId(nodes.len() as u32);
        nodes.push(PlanNode::Values {
            schema: vec![PlanField {
                name: "x".into(),
                data_type: PlanType::Int64,
                nullable: false,
            }],
            rows: vec![],
        });
        defs.push(PlanCteDef {
            id: PlanCteId(i),
            plan: nid,
            materialized: false,
        });
    }
    let body_id = NodeId(nodes.len() as u32);
    nodes.push(PlanNode::CteRef { id: PlanCteId(0) });
    let root_id = NodeId(nodes.len() as u32);
    nodes.push(PlanNode::WithCtes {
        ctes: defs,
        body: body_id,
    });
    let too_many_ctes = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: root_id,
        nodes,
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&too_many_ctes, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, Some(root_id));
}

#[test]
fn subqueries_correlated_2_level_outer_column_budgets_and_diagnostics() {
    let mut ctx = MockBindCtx::default();

    // 1. 2-level correlated subquery with OuterColumn(depth=1) and OuterColumn(depth=2).
    let two_level = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(5),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "b".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "c".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Filter {
                input: NodeId(2),
                predicate: ExprId(6),
            },
            PlanNode::Filter {
                input: NodeId(1),
                predicate: ExprId(7),
            },
            PlanNode::Filter {
                input: NodeId(0),
                predicate: ExprId(8),
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::OuterColumn { depth: 2, index: 0 },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Eq,
                right: ExprId(1),
            },
            ExprNode::Column { index: 0 },
            ExprNode::OuterColumn { depth: 1, index: 0 },
            ExprNode::Binary {
                left: ExprId(3),
                op: PlanBinaryOp::Eq,
                right: ExprId(4),
            },
            ExprNode::Binary {
                left: ExprId(2),
                op: PlanBinaryOp::And,
                right: ExprId(5),
            },
            ExprNode::Exists {
                subquery: NodeId(3),
                negated: false,
            },
            ExprNode::Exists {
                subquery: NodeId(4),
                negated: false,
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let rt: PlanEnvelope =
        serde_json::from_str(&serde_json::to_string(&two_level).unwrap()).unwrap();
    let bound = bind_plan(&rt, &mut ctx).unwrap();
    assert_eq!(bound.schema().len(), 1);

    // 2. Reject subquery in Sort key -> NotSupported with node + expr diagnostics.
    let sort_subq = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "b".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Sort {
                input: NodeId(0),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
            },
        ],
        exprs: vec![ExprNode::ScalarSubquery {
            subquery: NodeId(1),
        }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&sort_subq, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::NotSupported);
    assert_eq!(err.node, Some(NodeId(2)));
    assert_eq!(err.expr, Some(ExprId(0)));

    // 3. Reject subquery in RightSemi join condition -> NotSupported with node + expr.
    let rsemi_subq = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(3),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "b".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "c".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Join {
                left: NodeId(0),
                right: NodeId(1),
                kind: PlanJoinKind::RightSemi,
                condition: Some(ExprId(0)),
            },
        ],
        exprs: vec![ExprNode::Exists {
            subquery: NodeId(2),
            negated: false,
        }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&rsemi_subq, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::NotSupported);
    assert_eq!(err.node, Some(NodeId(3)));
    assert_eq!(err.expr, Some(ExprId(0)));

    // 4. Reject cross-table cycle: Filter(node 1) -> Exists(node 1).
    let cross_cycle = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Filter {
                input: NodeId(0),
                predicate: ExprId(0),
            },
        ],
        exprs: vec![ExprNode::Exists {
            subquery: NodeId(1),
            negated: false,
        }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&cross_cycle, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, Some(NodeId(1)));
    assert_eq!(err.expr, Some(ExprId(0)));

    // 4b. Reject indirect cross-table cycle: Filter(node 1) -> Exists(expr 0) -> Project(node 2) -> Filter(node 1).
    let indirect_cross_cycle = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Filter {
                input: NodeId(0),
                predicate: ExprId(0),
            },
            PlanNode::Project {
                input: NodeId(1),
                items: vec![ProjectItem {
                    expr: ExprId(1),
                    alias: "a".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Exists {
                subquery: NodeId(2),
                negated: false,
            },
            ExprNode::Column { index: 0 },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&indirect_cross_cycle, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, Some(NodeId(1)));
    assert_eq!(err.expr, Some(ExprId(0)));

    // 5. Reject shared ExprId containing a subquery across two ProjectItems.
    let shared_subq_expr = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "b".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![
                    ProjectItem {
                        expr: ExprId(0),
                        alias: "s1".into(),
                    },
                    ProjectItem {
                        expr: ExprId(0),
                        alias: "s2".into(),
                    },
                ],
            },
        ],
        exprs: vec![ExprNode::ScalarSubquery {
            subquery: NodeId(1),
        }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&shared_subq_expr, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, Some(NodeId(2)));
    assert_eq!(err.expr, Some(ExprId(0)));

    // 6. Reject ScalarSubquery returning 2 columns.
    let two_col_subq = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Values {
                schema: vec![
                    PlanField {
                        name: "x".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "y".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                ],
                rows: vec![],
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![ProjectItem {
                    expr: ExprId(0),
                    alias: "s".into(),
                }],
            },
        ],
        exprs: vec![ExprNode::ScalarSubquery {
            subquery: NodeId(1),
        }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&two_col_subq, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, Some(NodeId(2)));
    assert_eq!(err.expr, Some(ExprId(0)));

    // 7. Reject OuterColumn crossing a CTE definition boundary inside a subquery.
    let correlated_cte_in_subq = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(5),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "b".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Filter {
                input: NodeId(1),
                predicate: ExprId(2),
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::WithCtes {
                ctes: vec![PlanCteDef {
                    id: PlanCteId(0),
                    plan: NodeId(2),
                    materialized: false,
                }],
                body: NodeId(3),
            },
            PlanNode::Filter {
                input: NodeId(0),
                predicate: ExprId(3),
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::OuterColumn { depth: 1, index: 0 },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Eq,
                right: ExprId(1),
            },
            ExprNode::Exists {
                subquery: NodeId(4),
                negated: false,
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&correlated_cte_in_subq, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::NotSupported);
    assert_eq!(err.node, Some(NodeId(2)));
    assert_eq!(err.expr, Some(ExprId(1)));

    // 8. Reject exceeding MAX_SUBQUERY_DEPTH (> 16) and MAX_PLAN_DEPTH (> 256).
    let mut sq_nodes = vec![PlanNode::Values {
        schema: vec![PlanField {
            name: "x".into(),
            data_type: PlanType::Int64,
            nullable: false,
        }],
        rows: vec![],
    }];
    let mut sq_exprs = Vec::new();
    let mut prev_subq = NodeId(0);
    for _ in 0..=MAX_SUBQUERY_DEPTH {
        let base_id = NodeId(sq_nodes.len() as u32);
        sq_nodes.push(PlanNode::Values {
            schema: vec![PlanField {
                name: "x".into(),
                data_type: PlanType::Int64,
                nullable: false,
            }],
            rows: vec![],
        });
        let ex_id = ExprId(sq_exprs.len() as u32);
        sq_exprs.push(ExprNode::Exists {
            subquery: prev_subq,
            negated: false,
        });
        let filt_id = NodeId(sq_nodes.len() as u32);
        sq_nodes.push(PlanNode::Filter {
            input: base_id,
            predicate: ex_id,
        });
        prev_subq = filt_id;
    }
    let deep_subq = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: prev_subq,
        nodes: sq_nodes,
        exprs: sq_exprs,
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&deep_subq, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert!(err.node.is_some());

    let mut depth_nodes = vec![PlanNode::Values {
        schema: vec![PlanField {
            name: "x".into(),
            data_type: PlanType::Int64,
            nullable: false,
        }],
        rows: vec![],
    }];
    for i in 0..MAX_PLAN_DEPTH {
        depth_nodes.push(PlanNode::Limit {
            input: NodeId(i as u32),
            skip: 0,
            fetch: Some(10),
        });
    }
    let too_deep = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId((depth_nodes.len() - 1) as u32),
        nodes: depth_nodes,
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&too_deep, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert!(err.node.is_some());
}

#[test]
fn cte_exponential_schema_width_and_total_bound_fields_budgets() {
    let mut ctx = MockBindCtx::default();

    // 1. 20-layer doubling self-join CTE: 1 -> 2 -> 4 -> ... -> 2^20 = 1,048,576 columns.
    //    Must be rejected rapidly before merging > MAX_OUTPUT_FIELDS (4096) with `node` populated.
    let mut nodes: Vec<PlanNode> = Vec::new();
    let mut ctes: Vec<PlanCteDef> = Vec::new();
    nodes.push(PlanNode::Values {
        schema: vec![PlanField {
            name: "c0".into(),
            data_type: PlanType::Int64,
            nullable: false,
        }],
        rows: vec![],
    });
    ctes.push(PlanCteDef {
        id: PlanCteId(0),
        plan: NodeId(0),
        materialized: false,
    });
    let mut offending_join_node = None;
    for layer in 1..=20u32 {
        let left_ref = NodeId(nodes.len() as u32);
        nodes.push(PlanNode::CteRef {
            id: PlanCteId(layer - 1),
        });
        let right_ref = NodeId(nodes.len() as u32);
        nodes.push(PlanNode::CteRef {
            id: PlanCteId(layer - 1),
        });
        let join_id = NodeId(nodes.len() as u32);
        nodes.push(PlanNode::Join {
            left: left_ref,
            right: right_ref,
            kind: PlanJoinKind::Cross,
            condition: None,
        });
        if (1usize << layer) > MAX_OUTPUT_FIELDS && offending_join_node.is_none() {
            offending_join_node = Some(join_id);
        }
        ctes.push(PlanCteDef {
            id: PlanCteId(layer),
            plan: join_id,
            materialized: false,
        });
    }
    let body_id = NodeId(nodes.len() as u32);
    nodes.push(PlanNode::CteRef { id: PlanCteId(20) });
    let root_id = NodeId(nodes.len() as u32);
    nodes.push(PlanNode::WithCtes {
        ctes,
        body: body_id,
    });

    let env = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: root_id,
        nodes,
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&env, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, offending_join_node);

    // 2. Cumulative MAX_TOTAL_BOUND_FIELDS budget: a 2048-column CTE referenced 33 times in a
    //    Union exceeds 65536 total bound fields even though every single node is <= MAX_OUTPUT_FIELDS.
    let width = 2048usize;
    let schema: Vec<PlanField> = (0..width)
        .map(|i| PlanField {
            name: format!("c{i}"),
            data_type: PlanType::Int64,
            nullable: false,
        })
        .collect();
    let refs_needed = (MAX_TOTAL_BOUND_FIELDS / width) + 2;
    let mut nodes2 = vec![PlanNode::Values {
        schema,
        rows: vec![],
    }];
    let mut union_inputs = Vec::with_capacity(refs_needed);
    for _ in 0..refs_needed {
        let nid = NodeId(nodes2.len() as u32);
        nodes2.push(PlanNode::CteRef { id: PlanCteId(0) });
        union_inputs.push(nid);
    }
    let union_id = NodeId(nodes2.len() as u32);
    nodes2.push(PlanNode::Union {
        inputs: union_inputs,
    });
    let with_id = NodeId(nodes2.len() as u32);
    nodes2.push(PlanNode::WithCtes {
        ctes: vec![PlanCteDef {
            id: PlanCteId(0),
            plan: NodeId(0),
            materialized: false,
        }],
        body: union_id,
    });
    let env2 = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: with_id,
        nodes: nodes2,
        exprs: vec![],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err2 = bind_plan(&env2, &mut ctx).unwrap_err();
    assert_eq!(err2.code, ErrorCode::InvalidRequest);
    assert!(err2.node.is_some());
    assert!(
        err2.message.contains("Total bound schema fields"),
        "unexpected error: {}",
        err2.message
    );

    // 3. Projected TableScan budget: 17 separate TableScan nodes reading a 4,096-column table
    //    projecting 1 column each retain 17 * 4,096 = 69,632 fields in TableScanSpec -> rejected
    //    cleanly by MAX_TOTAL_BOUND_FIELDS (65,536) at the 17th scan node with `node` populated.
    let wide_fields: Vec<Field> = (0..MAX_OUTPUT_FIELDS)
        .map(|i| Field::new(format!("c{i}"), DataType::Int64, false))
        .collect();
    let mut wide_ctx = MockBindCtx {
        registry: UdfRegistry::default(),
        table_schema: Schema::new(wide_fields),
    };
    let num_scans = (MAX_TOTAL_BOUND_FIELDS / MAX_OUTPUT_FIELDS) + 1;
    assert_eq!(num_scans, 17);
    let mut scan_nodes: Vec<PlanNode> = (0..num_scans)
        .map(|_| PlanNode::TableScan {
            scan_id: 0,
            projection: Some(vec![0]),
            expected_schema: None,
        })
        .collect();
    let union_id = NodeId(scan_nodes.len() as u32);
    scan_nodes.push(PlanNode::Union {
        inputs: (0..num_scans).map(|i| NodeId(i as u32)).collect(),
    });
    let env3 = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: union_id,
        nodes: scan_nodes,
        exprs: vec![],
        scans: vec![ScanBinding::CatalogTable {
            name: "wide_t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let err3 = bind_plan(&env3, &mut wide_ctx).unwrap_err();
    assert_eq!(err3.code, ErrorCode::InvalidRequest);
    assert_eq!(err3.node, Some(NodeId(16)));
    assert!(
        err3.message.contains("Total bound schema fields"),
        "unexpected error: {}",
        err3.message
    );

    // 4. TableScan exceeding MAX_OUTPUT_FIELDS raw width is rejected even when projecting 1 column.
    let too_wide_fields: Vec<Field> = (0..=MAX_OUTPUT_FIELDS)
        .map(|i| Field::new(format!("c{i}"), DataType::Int64, false))
        .collect();
    let mut too_wide_ctx = MockBindCtx {
        registry: UdfRegistry::default(),
        table_schema: Schema::new(too_wide_fields),
    };
    let env4 = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: Some(vec![0]),
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::CatalogTable {
            name: "too_wide_t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let err4 = bind_plan(&env4, &mut too_wide_ctx).unwrap_err();
    assert_eq!(err4.code, ErrorCode::InvalidRequest);
    assert_eq!(err4.node, Some(NodeId(0)));
    let _ = MAX_EXPR_VISITS;
}

#[test]
fn window_external_restrictions_and_error_expr_diagnostics() {
    struct ConfigurableUdf {
        name: &'static str,
        volatility: Volatility,
        fallibility: Fallibility,
    }
    struct DummyBound;
    struct DummyState;
    impl BoundUdf for DummyBound {
        fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
            Ok(Box::new(DummyState))
        }
    }
    impl UdfState for DummyState {
        fn invoke(
            &mut self,
            batch: &ScalarBatch<'_>,
            _ctx: &EvalContext<'_>,
        ) -> Result<Vector, UdfError> {
            Ok(Vector::new_constant(ScalarValue::Int64(1), batch.rows()))
        }
    }
    impl ScalarUdf for ConfigurableUdf {
        fn id(&self) -> FunctionId {
            FunctionId::new("spark", self.name, 1)
        }
        fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
            if req.argument_types == [DataType::Int64] {
                Ok(ResolvedSignature {
                    argument_types: vec![DataType::Int64],
                })
            } else {
                Err(UdfValueError::InvalidArgument("expected (Int64)".into()).into())
            }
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
                    volatility: self.volatility,
                    fallibility: self.fallibility,
                    nullable: false,
                    null_handling: NullHandling::Strict,
                },
                Arc::new(DummyBound),
            ))
        }
    }

    let mut reg = UdfRegistry::builder();
    reg.register_scalar(Arc::new(ConfigurableUdf {
        name: "FALLIBLE_FN",
        volatility: Volatility::Immutable,
        fallibility: Fallibility::Fallible,
    }))
    .unwrap();
    reg.register_scalar(Arc::new(ConfigurableUdf {
        name: "VOLATILE_FN",
        volatility: Volatility::Volatile,
        fallibility: Fallibility::Infallible,
    }))
    .unwrap();
    reg.register_scalar(Arc::new(ConfigurableUdf {
        name: "PURE_FN",
        volatility: Volatility::Immutable,
        fallibility: Fallibility::Infallible,
    }))
    .unwrap();

    let mut ctx = MockBindCtx {
        registry: reg.build(),
        table_schema: Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("s", DataType::Utf8, false),
            Field::new("flag", DataType::Boolean, false),
        ]),
    };

    let make_lead_with_ext_default = |udf_name: &str| PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![],
                order_by: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
                window_exprs: vec![PlanWindowExpr {
                    func: "lead".into(),
                    args: vec![ExprId(0), ExprId(1), ExprId(2)],
                    frame: None,
                    filter: None,
                    ignore_nulls: false,
                    alias: "next_k".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Literal {
                value: PlanLiteral::Int64(1),
            },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: udf_name.into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(0)],
            },
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };

    // 1. Fallible external LEAD default rejected cleanly with NotSupported + node + expr.
    let err = bind_plan(&make_lead_with_ext_default("FALLIBLE_FN"), &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::NotSupported);
    assert_eq!(err.node, Some(NodeId(1)));
    assert_eq!(err.expr, Some(ExprId(2)));

    // 2. Volatile external LEAD default rejected cleanly with NotSupported + node + expr.
    let err = bind_plan(&make_lead_with_ext_default("VOLATILE_FN"), &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::NotSupported);
    assert_eq!(err.node, Some(NodeId(1)));
    assert_eq!(err.expr, Some(ExprId(2)));

    // 3. Infallible non-volatile external LEAD default remains allowed.
    bind_plan(&make_lead_with_ext_default("PURE_FN"), &mut ctx).unwrap();

    // 4. Volatile external arg under FILTER rejected cleanly in bind_plan with NotSupported + node + expr.
    let volatile_filtered_arg = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![],
                order_by: vec![],
                window_exprs: vec![PlanWindowExpr {
                    func: "sum".into(),
                    args: vec![ExprId(1)],
                    frame: None,
                    filter: Some(ExprId(2)),
                    ignore_nulls: false,
                    alias: "s".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "VOLATILE_FN".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(0)],
            },
            ExprNode::Column { index: 2 },
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&volatile_filtered_arg, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::NotSupported);
    assert_eq!(err.node, Some(NodeId(1)));
    assert_eq!(err.expr, Some(ExprId(1)));

    // 5. Window FILTER non-Boolean type error preserves both node and filter ExprId.
    let non_bool_win_filter = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![],
                order_by: vec![],
                window_exprs: vec![PlanWindowExpr {
                    func: "sum".into(),
                    args: vec![ExprId(0)],
                    frame: None,
                    filter: Some(ExprId(1)),
                    ignore_nulls: false,
                    alias: "s".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 0 }, // Int64 (non-Boolean)
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&non_bool_win_filter, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::TypeMismatch);
    assert_eq!(err.node, Some(NodeId(1)));
    assert_eq!(err.expr, Some(ExprId(1)));

    // 6. Window FILTER on non-aggregate window function preserves node + filter ExprId.
    let rank_win_filter = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![],
                order_by: vec![],
                window_exprs: vec![PlanWindowExpr {
                    func: "row_number".into(),
                    args: vec![],
                    frame: None,
                    filter: Some(ExprId(0)),
                    ignore_nulls: false,
                    alias: "rn".into(),
                }],
            },
        ],
        exprs: vec![ExprNode::Column { index: 2 }],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&rank_win_filter, &mut ctx).unwrap_err();
    assert_eq!(err.node, Some(NodeId(1)));
    assert_eq!(err.expr, Some(ExprId(0)));

    // 7. Window argument type error (`SUM(utf8)`) preserves node + arg ExprId.
    let bad_arg_win = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![],
                order_by: vec![],
                window_exprs: vec![PlanWindowExpr {
                    func: "sum".into(),
                    args: vec![ExprId(0)],
                    frame: None,
                    filter: None,
                    ignore_nulls: false,
                    alias: "bad".into(),
                }],
            },
        ],
        exprs: vec![ExprNode::Column { index: 1 }], // Utf8
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&bad_arg_win, &mut ctx).unwrap_err();
    assert_eq!(err.node, Some(NodeId(1)));
    assert_eq!(err.expr, Some(ExprId(0)));

    // 8. Window RANGE order-by type error (`RANGE 5 PRECEDING` on Utf8) preserves node + order ExprId.
    let bad_range_order = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![],
                order_by: vec![PlanSortExpr {
                    expr: ExprId(1),
                    asc: true,
                    nulls_first: false,
                }],
                window_exprs: vec![PlanWindowExpr {
                    func: "sum".into(),
                    args: vec![ExprId(0)],
                    frame: Some(PlanWindowFrame::Range {
                        start: PlanRangeFrameBound::Preceding(PlanRangeOffset::Exact {
                            value: "5".into(),
                            scale: 0,
                        }),
                        end: PlanRangeFrameBound::CurrentRow,
                    }),
                    filter: None,
                    ignore_nulls: false,
                    alias: "bad_range".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 }, // Utf8
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "t".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let err = bind_plan(&bad_range_order, &mut ctx).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidRequest);
    assert_eq!(err.node, Some(NodeId(1)));
    assert_eq!(err.expr, Some(ExprId(1)));
}

#[test]
fn external_aggregate_distinct_binds_and_variant_wire_format_options_round_trip() {
    use goose_plan::PlanVariantWireFormat;

    // 1. PlanOptions.variant_wire_format defaults to None when omitted and parses "binary"/"json".
    let omitted: PlanOptions = serde_json::from_str("{}").unwrap();
    assert_eq!(omitted.variant_wire_format, None);
    let bin: PlanOptions = serde_json::from_str(r#"{"variant_wire_format":"binary"}"#).unwrap();
    assert_eq!(bin.variant_wire_format, Some(PlanVariantWireFormat::Binary));
    let json_opt: PlanOptions = serde_json::from_str(r#"{"variant_wire_format":"json"}"#).unwrap();
    assert_eq!(
        json_opt.variant_wire_format,
        Some(PlanVariantWireFormat::Json)
    );
    assert!(serde_json::from_str::<PlanOptions>(r#"{"variant_wire_format":"unknown"}"#).is_err());

    // 2. PlanAggExpr::External { distinct: true } binds to Expr::Aggregate { distinct: true }.
    struct BindExtSum;
    impl AggregateUdf for BindExtSum {
        fn id(&self) -> FunctionId {
            FunctionId::new("spark", "BIND_EXT_SUM", 1)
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
        ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
            struct EmptyBound;
            impl BoundAggregate for EmptyBound {
                fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
                    unimplemented!()
                }
            }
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
                Arc::new(EmptyBound),
            ))
        }
    }
    let mut b = UdfRegistry::builder();
    b.register_aggregate(Arc::new(BindExtSum)).unwrap();
    let mut ctx = MockBindCtx {
        registry: b.build(),
        ..Default::default()
    };
    let env = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: true,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)], vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![],
                aggr_exprs: vec![PlanAggExpr::External {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "BIND_EXT_SUM".into(),
                        version: 1,
                        payload: vec![],
                    },
                    args: vec![ExprId(0)],
                    distinct: true,
                    filter: None,
                    alias: "dsum".into(),
                }],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }],
        scans: vec![],
        options: PlanOptions {
            variant_wire_format: Some(PlanVariantWireFormat::Binary),
            ..PlanOptions::default()
        },
    };
    let bound = bind_plan(&env, &mut ctx).unwrap();
    let LogicalPlan::Aggregate { aggr_exprs, .. } = &bound else {
        panic!("expected LogicalPlan::Aggregate");
    };
    assert!(matches!(
        &aggr_exprs[0],
        Expr::Aggregate {
            func: AggregateFunctionRef::External(_),
            distinct: true,
            ..
        }
    ));
}
