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

use goose_dataframe::Database;
use goose_dataframe::DatabaseOptions;
use goose_dataframe::SessionOptions;
use goose_dataframe::internal::encode_batches_to_arrow_ipc;
use goose_exec::udf::*;
use goose_ir::DataType;
use goose_ir::ErrorCode;
use goose_ir::Fallibility;
use goose_ir::Field;
use goose_ir::ScalarValue;
use goose_ir::Schema;
use goose_ir::UserErrorDetail;
use goose_ir::Volatility;
use goose_plan::ExprId;
use goose_plan::ExprNode;
use goose_plan::NodeId;
use goose_plan::PLAN_PROTOCOL_VERSION;
use goose_plan::PlanBinaryOp;
use goose_plan::PlanEnvelope;
use goose_plan::PlanField;
use goose_plan::PlanLiteral;
use goose_plan::PlanNode;
use goose_plan::PlanOptions;
use goose_plan::PlanSortExpr;
use goose_plan::PlanType;
use goose_plan::ProjectItem;
use goose_plan::ScanBinding;
use goose_vector::RowVector;
use goose_vector::Vector;

/// Test UDF simulating `spark.raise_error(x)`: raises non-try-recoverable `ErrorCode::UserError`
/// with structured `UserErrorDetail` whenever evaluated on any active row.
struct RaiseErrorUdf;

impl ScalarUdf for RaiseErrorUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new("spark", "RAISE_ERROR", 1)
    }

    fn signatures(&self) -> &[ResolvedSignature] {
        &[]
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
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(RaiseErrorBound),
        ))
    }
}

struct RaiseErrorBound;
impl BoundUdf for RaiseErrorBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(RaiseErrorState))
    }
}

struct RaiseErrorState;
impl UdfState for RaiseErrorState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let first = match batch.args()[0].get_scalar(0) {
            ScalarValue::Int64(v) => v,
            other => panic!("expected Int64, got {other:?}"),
        };
        Err(UdfValueError::Structured {
            code: ErrorCode::UserError,
            message: format!("[USER_RAISED_EXCEPTION] bad row {first}"),
            detail: UserErrorDetail {
                error_class: "USER_RAISED_EXCEPTION".into(),
                sqlstate: Some("P0001".into()),
                exception_kind: Some("SparkRuntimeException".into()),
                parameters: vec![("rowValue".into(), first.to_string())],
            },
        }
        .into())
    }
}

/// Test UDF simulating ANSI checked arithmetic: raises try-recoverable `ErrorCode::Overflow`
/// carrying a structured `UserErrorDetail`.
struct CheckedDoubleUdf;

impl ScalarUdf for CheckedDoubleUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new("spark", "CHECKED_DOUBLE", 1)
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
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(CheckedDoubleBound),
        ))
    }
}

struct CheckedDoubleBound;
impl BoundUdf for CheckedDoubleBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(CheckedDoubleState))
    }
}

struct CheckedDoubleState;
impl UdfState for CheckedDoubleState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let mut out = Vec::with_capacity(batch.rows());
        for i in 0..batch.rows() {
            let ScalarValue::Int64(v) = batch.args()[0].get_scalar(i) else {
                unreachable!()
            };
            let Some(doubled) = v.checked_mul(2) else {
                return Err(UdfValueError::Structured {
                    code: ErrorCode::Overflow,
                    message: "ARITHMETIC_OVERFLOW: overflow in checked_double".into(),
                    detail: UserErrorDetail {
                        error_class: "ARITHMETIC_OVERFLOW".into(),
                        sqlstate: Some("22003".into()),
                        exception_kind: Some("SparkArithmeticException".into()),
                        parameters: vec![("value".into(), v.to_string())],
                    },
                }
                .into());
            };
            out.push(ScalarValue::Int64(doubled));
        }
        Vector::from_scalars(&DataType::Int64, &out)
            .map_err(|e| UdfFatalError::ContractViolation(e.to_string()).into())
    }
}

fn open_db_with_udfs() -> Arc<Database> {
    let mut builder = UdfRegistry::builder();
    builder.register_scalar(Arc::new(RaiseErrorUdf)).unwrap();
    builder.register_scalar(Arc::new(CheckedDoubleUdf)).unwrap();
    Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_udf_registry(Arc::new(builder.build())),
    )
    .unwrap()
}

fn collect_i64_col(stream: &mut goose_dataframe::QueryStream) -> Vec<Option<i64>> {
    let mut out = Vec::new();
    while let Some(batch) = stream.next_batch().unwrap() {
        let batch = batch.into_compact();
        for row in 0..batch.num_rows {
            match batch.columns[0].get_scalar(row) {
                ScalarValue::Int64(v) => out.push(Some(v)),
                ScalarValue::Null(_) => out.push(None),
                other => panic!("unexpected value {other:?}"),
            }
        }
    }
    out
}

#[test]
fn embedded_plan_streaming_range_values_inline_arrow_and_describe() {
    let db = open_db_with_udfs();
    let session = db.session(SessionOptions::new()).unwrap();

    // Register a table and inspect it via describe_table_schema (no SQL).
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Utf8, true),
    ]));
    let batch = RowVector::new(
        schema.clone(),
        vec![
            Vector::from_scalars(
                &DataType::Int64,
                &[ScalarValue::Int64(10), ScalarValue::Int64(20)],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Utf8,
                &[
                    ScalarValue::Utf8("a".into()),
                    ScalarValue::Null(DataType::Utf8),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    session.register("items", vec![batch.clone()]).unwrap();
    let described = session.describe_table_schema("items").unwrap().unwrap();
    assert_eq!(described.len(), 2);
    assert_eq!(described.field(0).name, "k");
    assert_eq!(described.field(0).data_type, DataType::Int64);
    assert!(session.describe_table_schema("missing_tbl").unwrap().is_none());

    // Execute Range -> Filter -> Project -> Sort -> Limit plan.
    let plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(4),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Filter {
                input: NodeId(0),
                predicate: ExprId(2),
            },
            PlanNode::Project {
                input: NodeId(1),
                items: vec![ProjectItem {
                    expr: ExprId(5),
                    alias: "doubled".into(),
                }],
            },
            PlanNode::Sort {
                input: NodeId(2),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(6),
                    asc: false,
                    nulls_first: false,
                }],
            },
            PlanNode::Limit {
                input: NodeId(3),
                skip: 1,
                fetch: Some(3),
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Literal {
                value: PlanLiteral::Int64(5),
            },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::GtEq,
                right: ExprId(1),
            },
            ExprNode::Column { index: 0 },
            ExprNode::Literal {
                value: PlanLiteral::Int64(2),
            },
            ExprNode::Binary {
                left: ExprId(3),
                op: PlanBinaryOp::Mul,
                right: ExprId(4),
            },
            ExprNode::Column { index: 0 },
        ],
        scans: vec![ScanBinding::Range {
            start: 0,
            end: 10,
            step: 1,
        }],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&plan).unwrap();
    // Range 0..10 -> >= 5 gives [5,6,7,8,9] -> *2 gives [10,12,14,16,18] -> desc skip 1 fetch 3 => [16,14,12]
    assert_eq!(collect_i64_col(&mut stream), vec![Some(16), Some(14), Some(12)]);

    // Execute InlineArrow scan bound from Arrow IPC bytes.
    let ipc = encode_batches_to_arrow_ipc(&schema, &[batch]).unwrap();
    let inline_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: Some(vec![0]),
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::InlineArrow { arrow_ipc: ipc }],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&inline_plan).unwrap();
    assert_eq!(collect_i64_col(&mut stream), vec![Some(10), Some(20)]);
}

#[test]
fn embedded_structured_user_error_try_and_guard_dominance() {
    let db = open_db_with_udfs();
    let session = db.session(SessionOptions::new()).unwrap();

    // 1. Direct raise_error propagates ErrorCode::UserError + full UserErrorDetail through next_batch().
    let direct_raise = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(77)]],
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![ProjectItem {
                    expr: ExprId(1),
                    alias: "out".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                namespace: "spark".into(),
                name: "RAISE_ERROR".into(),
                version: 1,
                payload: vec![],
                args: vec![ExprId(0)],
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&direct_raise).unwrap();
    let err = stream.next_batch().unwrap_err();
    assert_eq!(err.code, ErrorCode::UserError);
    let report = err.error_report();
    let detail = report.user_error.expect("user_error detail must be present");
    assert_eq!(detail.error_class, "USER_RAISED_EXCEPTION");
    assert_eq!(detail.sqlstate.as_deref(), Some("P0001"));
    assert_eq!(
        detail.exception_kind.as_deref(),
        Some("SparkRuntimeException")
    );
    assert_eq!(detail.parameters, vec![("rowValue".into(), "77".into())]);

    // 2. TRY(raise_error(x)) must NOT swallow ErrorCode::UserError!
    let try_raise = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(99)]],
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![ProjectItem {
                    expr: ExprId(2),
                    alias: "out".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                namespace: "spark".into(),
                name: "RAISE_ERROR".into(),
                version: 1,
                payload: vec![],
                args: vec![ExprId(0)],
            },
            ExprNode::Try { expr: ExprId(1) },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&try_raise).unwrap();
    let err = stream.next_batch().unwrap_err();
    assert_eq!(err.code, ErrorCode::UserError);
    assert_eq!(
        err.error_report().user_error.unwrap().error_class,
        "USER_RAISED_EXCEPTION"
    );

    // 3. TRY(checked_double(i64::MAX)) DOES swallow ErrorCode::Overflow -> NULL,
    //    while unwrapped checked_double(i64::MAX) raises Overflow WITH structured UserErrorDetail!
    let overflow_values = PlanNode::Values {
        schema: vec![PlanField {
            name: "x".into(),
            data_type: PlanType::Int64,
            nullable: false,
        }],
        rows: vec![vec![PlanLiteral::Int64(5)], vec![PlanLiteral::Int64(i64::MAX)]],
    };
    let try_overflow = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            overflow_values.clone(),
            PlanNode::Project {
                input: NodeId(0),
                items: vec![ProjectItem {
                    expr: ExprId(2),
                    alias: "out".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                namespace: "spark".into(),
                name: "CHECKED_DOUBLE".into(),
                version: 1,
                payload: vec![],
                args: vec![ExprId(0)],
            },
            ExprNode::Try { expr: ExprId(1) },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&try_overflow).unwrap();
    assert_eq!(collect_i64_col(&mut stream), vec![Some(10), None]);

    let raw_overflow = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            overflow_values,
            PlanNode::Project {
                input: NodeId(0),
                items: vec![ProjectItem {
                    expr: ExprId(1),
                    alias: "out".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                namespace: "spark".into(),
                name: "CHECKED_DOUBLE".into(),
                version: 1,
                payload: vec![],
                args: vec![ExprId(0)],
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&raw_overflow).unwrap();
    let err = stream.next_batch().unwrap_err();
    assert_eq!(err.code, ErrorCode::Overflow);
    assert_eq!(
        err.error_report().user_error.unwrap().error_class,
        "ARITHMETIC_OVERFLOW"
    );

    // 4. Guard dominance & active-row-only:
    //    (a) Filter(x > 100) below Project(raise_error(x)) on rows [1, 2, 3] produces 0 rows, NO error!
    let filtered_out = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![
                    vec![PlanLiteral::Int64(1)],
                    vec![PlanLiteral::Int64(2)],
                    vec![PlanLiteral::Int64(3)],
                ],
            },
            PlanNode::Filter {
                input: NodeId(0),
                predicate: ExprId(2),
            },
            PlanNode::Project {
                input: NodeId(1),
                items: vec![ProjectItem {
                    expr: ExprId(4),
                    alias: "out".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Literal {
                value: PlanLiteral::Int64(100),
            },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Gt,
                right: ExprId(1),
            },
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                namespace: "spark".into(),
                name: "RAISE_ERROR".into(),
                version: 1,
                payload: vec![],
                args: vec![ExprId(3)],
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&filtered_out).unwrap();
    assert_eq!(collect_i64_col(&mut stream), Vec::<Option<i64>>::new());

    //    (b) CASE WHEN x > 100 THEN raise_error(x) ELSE 42 END on rows [1, 2] returns [42, 42], NO error!
    let case_guarded = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)], vec![PlanLiteral::Int64(2)]],
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![ProjectItem {
                    expr: ExprId(6),
                    alias: "out".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Literal {
                value: PlanLiteral::Int64(100),
            },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Gt,
                right: ExprId(1),
            },
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                namespace: "spark".into(),
                name: "RAISE_ERROR".into(),
                version: 1,
                payload: vec![],
                args: vec![ExprId(3)],
            },
            ExprNode::Literal {
                value: PlanLiteral::Int64(42),
            },
            ExprNode::Case {
                operand: None,
                when_then: vec![(ExprId(2), ExprId(4))],
                else_expr: Some(ExprId(5)),
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&case_guarded).unwrap();
    assert_eq!(collect_i64_col(&mut stream), vec![Some(42), Some(42)]);

    //    (c) Filter(x > 100 AND raise_error(x) > 0) on rows [1, 2] short-circuits to 0 rows, NO error!
    let and_guarded = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)], vec![PlanLiteral::Int64(2)]],
            },
            PlanNode::Filter {
                input: NodeId(0),
                predicate: ExprId(7),
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Literal {
                value: PlanLiteral::Int64(100),
            },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Gt,
                right: ExprId(1),
            },
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                namespace: "spark".into(),
                name: "RAISE_ERROR".into(),
                version: 1,
                payload: vec![],
                args: vec![ExprId(3)],
            },
            ExprNode::Literal {
                value: PlanLiteral::Int64(0),
            },
            ExprNode::Binary {
                left: ExprId(4),
                op: PlanBinaryOp::Gt,
                right: ExprId(5),
            },
            ExprNode::Binary {
                left: ExprId(2),
                op: PlanBinaryOp::And,
                right: ExprId(6),
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&and_guarded).unwrap();
    assert_eq!(collect_i64_col(&mut stream), Vec::<Option<i64>>::new());
}
