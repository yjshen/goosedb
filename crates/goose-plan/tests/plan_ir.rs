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
use goose_plan::ExpectedField;
use goose_plan::ExprId;
use goose_plan::ExprNode;
use goose_plan::MAX_PLAN_NODES;
use goose_plan::NodeId;
use goose_plan::PLAN_PROTOCOL_VERSION;
use goose_plan::PlanAggExpr;
use goose_plan::PlanBinaryOp;
use goose_plan::PlanBindContext;
use goose_plan::PlanBindError;
use goose_plan::PlanEnvelope;
use goose_plan::PlanField;
use goose_plan::PlanFloat32;
use goose_plan::PlanFloat64;
use goose_plan::PlanGroupExpr;
use goose_plan::PlanGroupingSet;
use goose_plan::PlanJoinKind;
use goose_plan::PlanLiteral;
use goose_plan::PlanNode;
use goose_plan::PlanOptions;
use goose_plan::PlanSortExpr;
use goose_plan::PlanType;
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
        expected_schema: Some(vec![ExpectedField {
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
            expected_schema: Some(vec![ExpectedField {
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
                namespace: "spark".into(),
                name: "TAG_VALUE".into(),
                version: 1,
                payload,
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
                        namespace: "spark".into(),
                        name: "LATCH_SUM".into(),
                        version: 1,
                        payload: vec![1],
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
                        namespace: "spark".into(),
                        name: "LATCH_SUM".into(),
                        version: 1,
                        payload: vec![0],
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
            namespace: "spark".into(),
            name: "MISSING_UDAF".into(),
            version: 1,
            payload: vec![],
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
            namespace: "spark".into(),
            name: "LATCH_SUM".into(),
            version: 1,
            payload: vec![9, 9],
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
            namespace: "spark".into(),
            name: "LATCH_SUM".into(),
            version: 1,
            payload: vec![1],
            args: vec![ExprId(0)],
            distinct: true,
            filter: None,
            alias: "bad".into(),
        };
    }
    assert_eq!(
        bind_plan(&distinct_udaf, &mut ctx).unwrap_err().code,
        ErrorCode::NotSupported
    );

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

    // 1. PlanNode::RowNumber lowers to LogicalPlan::Window with Int64 non-null output column.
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
            PlanNode::RowNumber {
                input: NodeId(0),
                order_by: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
                alias: "__rn".into(),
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

    // Reject conflicting RowNumber alias.
    let mut bad_rn = rn_env.clone();
    if let PlanNode::RowNumber { alias, .. } = &mut bad_rn.nodes[1] {
        *alias = "k".into();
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
    assert_eq!(utc_exprs[0], goose_ir::Expr::Literal(ScalarValue::TimestampMicros(ts_micros)));
    assert_eq!(la_exprs[0], goose_ir::Expr::Literal(ScalarValue::TimestampMicros(ts_micros)));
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
        "protocol_version": 1,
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
        "protocol_version": 1,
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
        "protocol_version": 1,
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
        "protocol_version": 1,
        "root": 0,
        "nodes": [{"op": "values", "schema": [{"name": "a", "data_type": {"type": "int64"}, "nullable": false}], "rows": []}],
        "extra": 123
    }"#;
    assert!(serde_json::from_str::<PlanEnvelope>(top_level_extra).is_err());

    let type_extra = r#"{
        "protocol_version": 1,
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
