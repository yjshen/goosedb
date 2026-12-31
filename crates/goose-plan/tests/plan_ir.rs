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
use goose_function::BoundUdf;
use goose_function::DriverContext;
use goose_function::EvalContext;
use goose_function::ResolvedSignature;
use goose_function::ScalarBatch;
use goose_function::ScalarUdf;
use goose_function::UdfArg;
use goose_function::UdfError;
use goose_function::UdfFacts;
use goose_function::UdfFatalError;
use goose_function::UdfRegistry;
use goose_function::UdfState;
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
use goose_plan::PlanBinaryOp;
use goose_plan::PlanBindContext;
use goose_plan::PlanBindError;
use goose_plan::PlanEnvelope;
use goose_plan::PlanField;
use goose_plan::PlanFloat32;
use goose_plan::PlanFloat64;
use goose_plan::PlanLiteral;
use goose_plan::PlanNode;
use goose_plan::PlanOptions;
use goose_plan::PlanSortExpr;
use goose_plan::PlanType;
use goose_plan::ProjectItem;
use goose_plan::ScanBinding;
use goose_plan::bind_plan;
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
            ScanBinding::CatalogTable { name } => Ok((name.clone(), self.table_schema.clone())),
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
        options: PlanOptions {
            ansi_mode: Some(true),
        },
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
        scans: vec![ScanBinding::CatalogTable { name: "t".into() }],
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
        scans: vec![ScanBinding::CatalogTable { name: "t".into() }],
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
