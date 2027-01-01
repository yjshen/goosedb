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
use goose_plan::PlanAggExpr;
use goose_plan::PlanBinaryOp;
use goose_plan::PlanCteDef;
use goose_plan::PlanCteId;
use goose_plan::PlanEnvelope;
use goose_plan::PlanExternalFunc;
use goose_plan::PlanField;
use goose_plan::PlanGroupExpr;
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
use goose_vector::RowVector;
use goose_vector::SelectivityVector;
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
    assert!(
        session
            .describe_table_schema("missing_tbl")
            .unwrap()
            .is_none()
    );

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
    assert_eq!(
        collect_i64_col(&mut stream),
        vec![Some(16), Some(14), Some(12)]
    );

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
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "RAISE_ERROR".into(),
                    version: 1,
                    payload: vec![],
                },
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
    let detail = report
        .user_error
        .expect("user_error detail must be present");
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
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "RAISE_ERROR".into(),
                    version: 1,
                    payload: vec![],
                },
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
        rows: vec![
            vec![PlanLiteral::Int64(5)],
            vec![PlanLiteral::Int64(i64::MAX)],
        ],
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
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DOUBLE".into(),
                    version: 1,
                    payload: vec![],
                },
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
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DOUBLE".into(),
                    version: 1,
                    payload: vec![],
                },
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
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "RAISE_ERROR".into(),
                    version: 1,
                    payload: vec![],
                },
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
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "RAISE_ERROR".into(),
                    version: 1,
                    payload: vec![],
                },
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
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "RAISE_ERROR".into(),
                    version: 1,
                    payload: vec![],
                },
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

/// Latching i64 sum UDAF: accumulates `(sum, has_val, overflowed)` across `update_batch` and
/// `merge_batch` without failing early, exports state via `emit_state` (including on spill),
/// and only checks the overflow latch in `evaluate`:
/// - `payload = [1]` (strict): raises structured `ARITHMETIC_OVERFLOW` `UserErrorDetail`
/// - `payload = [0]` (try): returns `NULL` for overflowed groups
struct LatchSumUdaf;

impl AggregateUdf for LatchSumUdaf {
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
        let strict = payload[0] == 1;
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
                        name: "overflowed".into(),
                        data_type: DataType::Boolean,
                        nullable: false,
                    },
                ],
                bytes_per_group: 64,
            },
            Arc::new(LatchSumBound { strict }),
        ))
    }
}

struct LatchSumBound {
    strict: bool,
}

impl BoundAggregate for LatchSumBound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(LatchSumAcc {
            strict: self.strict,
            sums: Vec::new(),
            has_val: Vec::new(),
            overflowed: Vec::new(),
        })
    }
}

struct LatchSumAcc {
    strict: bool,
    sums: Vec<i64>,
    has_val: Vec<bool>,
    overflowed: Vec<bool>,
}

impl GroupsAccumulator for LatchSumAcc {
    fn resize(&mut self, total_groups: usize) {
        self.sums.resize(total_groups, 0);
        self.has_val.resize(total_groups, false);
        self.overflowed.resize(total_groups, false);
    }

    fn update_batch(
        &mut self,
        args: &[&Vector],
        group_ids: &[u32],
        active: Option<&SelectivityVector>,
        _ctx: &EvalContext<'_>,
    ) -> Result<(), UdfError> {
        let input = args[0];
        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            if let ScalarValue::Int64(v) = input.get_scalar(row) {
                let g = gid as usize;
                self.has_val[g] = true;
                if !self.overflowed[g] {
                    match self.sums[g].checked_add(v) {
                        Some(s) => self.sums[g] = s,
                        None => self.overflowed[g] = true,
                    }
                }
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
        let sums = states[0];
        let has_vals = states[1];
        let overflows = states[2];
        for (row, &gid) in group_ids.iter().enumerate() {
            if active.is_some_and(|m| !m.is_selected(row)) {
                continue;
            }
            let ScalarValue::Int64(s) = sums.get_scalar(row) else {
                unreachable!()
            };
            let ScalarValue::Boolean(hv) = has_vals.get_scalar(row) else {
                unreachable!()
            };
            let ScalarValue::Boolean(ov) = overflows.get_scalar(row) else {
                unreachable!()
            };
            if !hv {
                continue;
            }
            let g = gid as usize;
            self.has_val[g] = true;
            if self.overflowed[g] || ov {
                self.overflowed[g] = true;
            } else {
                match self.sums[g].checked_add(s) {
                    Some(sum) => self.sums[g] = sum,
                    None => self.overflowed[g] = true,
                }
            }
        }
        Ok(())
    }

    fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
        let sum_scalars: Vec<ScalarValue> =
            self.sums.iter().copied().map(ScalarValue::Int64).collect();
        let hv_scalars: Vec<ScalarValue> = self
            .has_val
            .iter()
            .copied()
            .map(ScalarValue::Boolean)
            .collect();
        let ov_scalars: Vec<ScalarValue> = self
            .overflowed
            .iter()
            .copied()
            .map(ScalarValue::Boolean)
            .collect();
        Ok(vec![
            Vector::from_scalars(&DataType::Int64, &sum_scalars)
                .map_err(|e| UdfFatalError::ContractViolation(e.to_string()))?,
            Vector::from_scalars(&DataType::Boolean, &hv_scalars)
                .map_err(|e| UdfFatalError::ContractViolation(e.to_string()))?,
            Vector::from_scalars(&DataType::Boolean, &ov_scalars)
                .map_err(|e| UdfFatalError::ContractViolation(e.to_string()))?,
        ])
    }

    fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let mut out = Vec::with_capacity(self.sums.len());
        for i in 0..self.sums.len() {
            if self.overflowed[i] {
                if self.strict {
                    return Err(UdfValueError::Structured {
                        code: ErrorCode::Overflow,
                        message: "LATCH_SUM overflow".into(),
                        detail: UserErrorDetail {
                            error_class: "ARITHMETIC_OVERFLOW".into(),
                            sqlstate: Some("22003".into()),
                            exception_kind: Some("SparkArithmeticException".into()),
                            parameters: vec![("op".into(), "LATCH_SUM".into())],
                        },
                    }
                    .into());
                }
                out.push(ScalarValue::Null(DataType::Int64));
            } else if self.has_val[i] {
                out.push(ScalarValue::Int64(self.sums[i]));
            } else {
                out.push(ScalarValue::Null(DataType::Int64));
            }
        }
        Vector::from_scalars(&DataType::Int64, &out)
            .map_err(|e| UdfFatalError::ContractViolation(e.to_string()).into())
    }

    fn memory_bytes(&self) -> usize {
        self.sums.capacity() * size_of::<i64>()
            + self.has_val.capacity()
            + self.overflowed.capacity()
    }
}

fn collect_all_rows(stream: &mut goose_dataframe::QueryStream) -> Vec<Vec<ScalarValue>> {
    let mut rows = Vec::new();
    while let Some(batch) = stream.next_batch().unwrap() {
        let batch = batch.into_compact();
        for r in 0..batch.num_rows {
            rows.push(
                batch
                    .columns
                    .iter()
                    .map(|c| c.get_scalar(r))
                    .collect::<Vec<_>>(),
            );
        }
    }
    rows
}

#[test]
fn embedded_aggregate_udaf_filter_empty_spill_parquet_iceberg_and_deep_plan() {
    let mut builder = UdfRegistry::builder();
    builder.register_scalar(Arc::new(CheckedDoubleUdf)).unwrap();
    builder.register_aggregate(Arc::new(LatchSumUdaf)).unwrap();
    let registry = Arc::new(builder.build());

    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_allow_local_paths(true)
            .with_udf_registry(Arc::clone(&registry)),
    )
    .unwrap();
    let session = db.session(SessionOptions::new()).unwrap();

    // 1. Mixed builtin (COUNT/MIN/MAX) + external UDAF with FILTER, including an all-filtered group.
    let grouped_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![
                    PlanField {
                        name: "grp".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "val".into(),
                        data_type: PlanType::Int64,
                        nullable: true,
                    },
                    PlanField {
                        name: "keep".into(),
                        data_type: PlanType::Boolean,
                        nullable: false,
                    },
                ],
                rows: vec![
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(10),
                        PlanLiteral::Boolean(true),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(25),
                        PlanLiteral::Boolean(true),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(999),
                        PlanLiteral::Boolean(false),
                    ],
                    vec![
                        PlanLiteral::Int64(2),
                        PlanLiteral::Int64(7),
                        PlanLiteral::Boolean(false),
                    ],
                ],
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
                        func: "MIN".into(),
                        args: vec![ExprId(1)],
                        distinct: false,
                        filter: None,
                        ignore_nulls: false,
                        alias: "min_v".into(),
                    },
                    PlanAggExpr::Builtin {
                        func: "MAX".into(),
                        args: vec![ExprId(1)],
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
                            payload: vec![1],
                        },
                        args: vec![ExprId(1)],
                        distinct: false,
                        filter: Some(ExprId(2)),
                        alias: "filtered_sum".into(),
                    },
                ],
                grouping_sets: vec![],
                default_groups: vec![],
            },
            PlanNode::Sort {
                input: NodeId(1),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 2 },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&grouped_plan).unwrap();
    let rows = collect_all_rows(&mut stream);
    assert_eq!(
        rows,
        vec![
            vec![
                ScalarValue::Int64(1),
                ScalarValue::Int64(3),
                ScalarValue::Int64(10),
                ScalarValue::Int64(999),
                ScalarValue::Int64(35),
            ],
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Int64(1),
                ScalarValue::Int64(7),
                ScalarValue::Int64(7),
                ScalarValue::Null(DataType::Int64),
            ],
        ]
    );

    // 2. Empty input: global aggregate emits 1 row; grouped aggregate emits 0 rows.
    let empty_global = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "val".into(),
                    data_type: PlanType::Int64,
                    nullable: true,
                }],
                rows: vec![],
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![],
                aggr_exprs: vec![
                    PlanAggExpr::Builtin {
                        func: "COUNT".into(),
                        args: vec![],
                        distinct: false,
                        filter: None,
                        ignore_nulls: false,
                        alias: "cnt".into(),
                    },
                    PlanAggExpr::External {
                        func: PlanExternalFunc {
                            namespace: "spark".into(),
                            name: "LATCH_SUM".into(),
                            version: 1,
                            payload: vec![1],
                        },
                        args: vec![ExprId(0)],
                        distinct: false,
                        filter: None,
                        alias: "sum_v".into(),
                    },
                ],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&empty_global).unwrap();
    assert_eq!(
        collect_all_rows(&mut stream),
        vec![vec![
            ScalarValue::Int64(0),
            ScalarValue::Null(DataType::Int64),
        ]]
    );

    let empty_grouped = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "val".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![],
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![PlanGroupExpr {
                    expr: ExprId(0),
                    alias: "val".into(),
                }],
                aggr_exprs: vec![PlanAggExpr::External {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "LATCH_SUM".into(),
                        version: 1,
                        payload: vec![1],
                    },
                    args: vec![ExprId(0)],
                    distinct: false,
                    filter: None,
                    alias: "sum_v".into(),
                }],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&empty_grouped).unwrap();
    assert!(collect_all_rows(&mut stream).is_empty());

    // 3. Forced tight-memory spill with latching UDAF:
    //    - TRY mode (payload [0]) spills via emit_state/merge_batch and evaluates overflow to NULL.
    //    - STRICT mode (payload [1]) spills cleanly and raises structured ARITHMETIC_OVERFLOW on evaluate().
    let spill_dir = tempfile::tempdir().unwrap();
    let spill_db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_scratch_dir(spill_dir.path())
            .with_memory_limit_bytes(256 * 1024)
            .with_udf_registry(Arc::clone(&registry)),
    )
    .unwrap();
    let spill_session = spill_db
        .session(
            SessionOptions::new()
                .with_memory_limit_bytes(256 * 1024)
                .with_num_threads(2),
        )
        .unwrap();

    let make_spill_plan = |strict: bool| {
        let mut rows = Vec::with_capacity(4004);
        for g in 0..2000_i64 {
            rows.push(vec![PlanLiteral::Int64(g), PlanLiteral::Int64(g)]);
            rows.push(vec![PlanLiteral::Int64(g), PlanLiteral::Int64(10)]);
        }
        // Group 0 also gets i64::MAX + 10 -> overflows!
        rows.push(vec![PlanLiteral::Int64(0), PlanLiteral::Int64(i64::MAX)]);
        PlanEnvelope {
            protocol_version: PLAN_PROTOCOL_VERSION,
            root: NodeId(2),
            nodes: vec![
                PlanNode::Values {
                    schema: vec![
                        PlanField {
                            name: "g".into(),
                            data_type: PlanType::Int64,
                            nullable: false,
                        },
                        PlanField {
                            name: "v".into(),
                            data_type: PlanType::Int64,
                            nullable: false,
                        },
                    ],
                    rows,
                },
                PlanNode::Aggregate {
                    input: NodeId(0),
                    group_exprs: vec![PlanGroupExpr {
                        expr: ExprId(0),
                        alias: "g".into(),
                    }],
                    aggr_exprs: vec![PlanAggExpr::External {
                        func: PlanExternalFunc {
                            namespace: "spark".into(),
                            name: "LATCH_SUM".into(),
                            version: 1,
                            payload: vec![u8::from(strict)],
                        },
                        args: vec![ExprId(1)],
                        distinct: false,
                        filter: None,
                        alias: "s".into(),
                    }],
                    grouping_sets: vec![],
                    default_groups: vec![],
                },
                PlanNode::Sort {
                    input: NodeId(1),
                    exprs: vec![PlanSortExpr {
                        expr: ExprId(0),
                        asc: true,
                        nulls_first: false,
                    }],
                },
            ],
            exprs: vec![ExprNode::Column { index: 0 }, ExprNode::Column { index: 1 }],
            scans: vec![],
            options: PlanOptions::default(),
        }
    };

    let mut try_stream = spill_session.execute_plan(&make_spill_plan(false)).unwrap();
    let try_rows = collect_all_rows(&mut try_stream);
    assert_eq!(try_rows.len(), 2000);
    assert_eq!(
        try_rows[0],
        vec![ScalarValue::Int64(0), ScalarValue::Null(DataType::Int64)]
    );
    assert_eq!(
        try_rows[1],
        vec![ScalarValue::Int64(1), ScalarValue::Int64(11)]
    );
    assert_eq!(
        try_rows[1999],
        vec![ScalarValue::Int64(1999), ScalarValue::Int64(2009)]
    );

    let mut strict_stream = spill_session.execute_plan(&make_spill_plan(true)).unwrap();
    let mut err = None;
    loop {
        match strict_stream.next_batch() {
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    let err = err.expect("strict LATCH_SUM must fail with overflow");
    assert_eq!(err.code, ErrorCode::Overflow);
    let detail = err
        .error_report()
        .user_error
        .expect("structured UserErrorDetail must survive spill and finalize");
    assert_eq!(detail.error_class, "ARITHMETIC_OVERFLOW");
    assert_eq!(detail.sqlstate.as_deref(), Some("22003"));

    // 4. Multi-file ParquetFiles scan with column projection & expected_schema + IcebergTable scan.
    let tmp = tempfile::tempdir().unwrap();
    let pq_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("grp", DataType::Int64, false),
        Field::new("amount", DataType::Int64, false),
    ]));
    let write_part = |name: &str, ids: &[i64], grps: &[i64], amts: &[i64]| -> String {
        let p = tmp.path().join(name);
        let batch = RowVector::new(
            pq_schema.clone(),
            vec![
                Vector::from_scalars(
                    &DataType::Int64,
                    &ids.iter()
                        .copied()
                        .map(ScalarValue::Int64)
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
                Vector::from_scalars(
                    &DataType::Int64,
                    &grps
                        .iter()
                        .copied()
                        .map(ScalarValue::Int64)
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
                Vector::from_scalars(
                    &DataType::Int64,
                    &amts
                        .iter()
                        .copied()
                        .map(ScalarValue::Int64)
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
            ],
        )
        .unwrap();
        goose_io::write_parquet_file(&p, &pq_schema, &[batch], 1024).unwrap();
        p.to_string_lossy().into_owned()
    };
    let f1 = write_part("part0.parquet", &[1, 2], &[10, 20], &[5, 7]);
    let f2 = write_part("part1.parquet", &[3, 4], &[10, 20], &[15, 23]);

    let pq_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: Some(vec![2, 1]),
                expected_schema: Some(vec![
                    PlanField {
                        name: "amount".into(),
                        data_type: PlanType::Int64,
                        nullable: true,
                    },
                    PlanField {
                        name: "grp".into(),
                        data_type: PlanType::Int64,
                        nullable: true,
                    },
                ]),
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![PlanGroupExpr {
                    expr: ExprId(1),
                    alias: "grp".into(),
                }],
                aggr_exprs: vec![PlanAggExpr::External {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "LATCH_SUM".into(),
                        version: 1,
                        payload: vec![1],
                    },
                    args: vec![ExprId(0)],
                    distinct: false,
                    filter: None,
                    alias: "total".into(),
                }],
                grouping_sets: vec![],
                default_groups: vec![],
            },
            PlanNode::Sort {
                input: NodeId(1),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }, ExprNode::Column { index: 1 }],
        scans: vec![ScanBinding::ParquetFiles {
            locations: vec![f1.clone(), f2.clone()],
        }],
        options: PlanOptions::default(),
    };
    let mut pq_stream = session.execute_plan(&pq_plan).unwrap();
    assert_eq!(
        collect_all_rows(&mut pq_stream),
        vec![
            vec![ScalarValue::Int64(10), ScalarValue::Int64(20)],
            vec![ScalarValue::Int64(20), ScalarValue::Int64(30)],
        ]
    );

    // Create a local Iceberg table via SQL COPY and read it via ScanBinding::IcebergTable with projection.
    let ice_dir = tmp.path().join("iceberg_tbl");
    let copy_sql = format!(
        "COPY (SELECT 1::BIGINT AS id, 10::BIGINT AS grp, 100::BIGINT AS amount \
         UNION ALL SELECT 2::BIGINT, 10::BIGINT, 250::BIGINT) \
         TO '{}' WITH (FORMAT ICEBERG)",
        ice_dir.display()
    );
    let mut copy_stream = session.query(&copy_sql, &[]).unwrap();
    while copy_stream.next_batch().unwrap().is_some() {}

    let ice_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: Some(vec![2, 1]),
                expected_schema: Some(vec![
                    PlanField {
                        name: "amount".into(),
                        data_type: PlanType::Int64,
                        nullable: true,
                    },
                    PlanField {
                        name: "grp".into(),
                        data_type: PlanType::Int64,
                        nullable: true,
                    },
                ]),
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![PlanGroupExpr {
                    expr: ExprId(1),
                    alias: "grp".into(),
                }],
                aggr_exprs: vec![PlanAggExpr::External {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "LATCH_SUM".into(),
                        version: 1,
                        payload: vec![1],
                    },
                    args: vec![ExprId(0)],
                    distinct: false,
                    filter: None,
                    alias: "total".into(),
                }],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }, ExprNode::Column { index: 1 }],
        scans: vec![ScanBinding::IcebergTable {
            location: ice_dir.to_string_lossy().into_owned(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let mut ice_stream = session.execute_plan(&ice_plan).unwrap();
    assert_eq!(
        collect_all_rows(&mut ice_stream),
        vec![vec![ScalarValue::Int64(10), ScalarValue::Int64(350)]]
    );

    // 5. Deep linear chain of 220 Project nodes with ExternalScalar executes cleanly.
    let mut nodes = vec![PlanNode::Values {
        schema: vec![PlanField {
            name: "x".into(),
            data_type: PlanType::Int64,
            nullable: false,
        }],
        rows: vec![vec![PlanLiteral::Int64(0)]],
    }];
    let mut exprs = Vec::new();
    for step in 0..220u32 {
        let col_id = ExprId(exprs.len() as u32);
        exprs.push(ExprNode::Column { index: 0 });
        let udf_id = ExprId(exprs.len() as u32);
        exprs.push(ExprNode::ExternalScalar {
            func: PlanExternalFunc {
                namespace: "spark".into(),
                name: "CHECKED_DOUBLE".into(),
                version: 1,
                payload: vec![],
            },
            args: vec![col_id],
        });
        nodes.push(PlanNode::Project {
            input: NodeId(step),
            items: vec![ProjectItem {
                expr: udf_id,
                alias: "x".into(),
            }],
        });
    }
    let deep_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(220),
        nodes,
        exprs,
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut deep_stream = session.execute_plan(&deep_plan).unwrap();
    assert_eq!(collect_i64_col(&mut deep_stream), vec![Some(0)]);
}

/// Multi-argument test UDF simulating `spark.add(a, b)` with structured overflow errors.
struct CheckedAddUdf;

impl ScalarUdf for CheckedAddUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new("spark", "CHECKED_ADD", 1)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types == [DataType::Int64, DataType::Int64] {
            Ok(ResolvedSignature {
                argument_types: vec![DataType::Int64, DataType::Int64],
            })
        } else {
            Err(UdfValueError::InvalidArgument("expected (Int64, Int64)".into()).into())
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
            Arc::new(CheckedAddBound),
        ))
    }
}

struct CheckedAddBound;
impl BoundUdf for CheckedAddBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(CheckedAddState))
    }
}

struct CheckedAddState;
impl UdfState for CheckedAddState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let mut out = Vec::with_capacity(batch.rows());
        for i in 0..batch.rows() {
            let ScalarValue::Int64(a) = batch.args()[0].get_scalar(i) else {
                unreachable!()
            };
            let ScalarValue::Int64(b) = batch.args()[1].get_scalar(i) else {
                unreachable!()
            };
            let Some(sum) = a.checked_add(b) else {
                return Err(UdfValueError::Structured {
                    code: ErrorCode::Overflow,
                    message: "ARITHMETIC_OVERFLOW: overflow in checked_add".into(),
                    detail: UserErrorDetail {
                        error_class: "ARITHMETIC_OVERFLOW".into(),
                        sqlstate: Some("22003".into()),
                        exception_kind: Some("SparkArithmeticException".into()),
                        parameters: vec![
                            ("lhs".into(), a.to_string()),
                            ("rhs".into(), b.to_string()),
                        ],
                    },
                }
                .into());
            };
            out.push(ScalarValue::Int64(sum));
        }
        Vector::from_scalars(&DataType::Int64, &out)
            .map_err(|e| UdfFatalError::ContractViolation(e.to_string()).into())
    }
}

/// Multi-argument test UDF simulating `spark.div(a, b)` with structured divide-by-zero errors.
struct CheckedDivUdf;

impl ScalarUdf for CheckedDivUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new("spark", "CHECKED_DIV", 1)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types == [DataType::Int64, DataType::Int64] {
            Ok(ResolvedSignature {
                argument_types: vec![DataType::Int64, DataType::Int64],
            })
        } else {
            Err(UdfValueError::InvalidArgument("expected (Int64, Int64)".into()).into())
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
            Arc::new(CheckedDivBound),
        ))
    }
}

struct CheckedDivBound;
impl BoundUdf for CheckedDivBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(CheckedDivState))
    }
}

struct CheckedDivState;
impl UdfState for CheckedDivState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let mut out = Vec::with_capacity(batch.rows());
        for i in 0..batch.rows() {
            let ScalarValue::Int64(a) = batch.args()[0].get_scalar(i) else {
                unreachable!()
            };
            let ScalarValue::Int64(b) = batch.args()[1].get_scalar(i) else {
                unreachable!()
            };
            if b == 0 {
                return Err(UdfValueError::Structured {
                    code: ErrorCode::DivisionByZero,
                    message: "[DIVIDE_BY_ZERO] Division by zero in spark.checked_div".into(),
                    detail: UserErrorDetail {
                        error_class: "DIVIDE_BY_ZERO".into(),
                        sqlstate: Some("22012".into()),
                        exception_kind: Some("SparkArithmeticException".into()),
                        parameters: vec![("numerator".into(), a.to_string())],
                    },
                }
                .into());
            }
            out.push(ScalarValue::Int64(a / b));
        }
        Vector::from_scalars(&DataType::Int64, &out)
            .map_err(|e| UdfFatalError::ContractViolation(e.to_string()).into())
    }
}

/// Volatile test UDF used to verify join residuals reject volatile external scalars.
struct VolatileTickUdf;

impl ScalarUdf for VolatileTickUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new("spark", "VOLATILE_TICK", 1)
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
                volatility: Volatility::Volatile,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(VolatileTickBound),
        ))
    }
}

struct VolatileTickBound;
impl BoundUdf for VolatileTickBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(VolatileTickState))
    }
}

struct VolatileTickState;
impl UdfState for VolatileTickState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        Ok(Vector::new_constant(ScalarValue::Int64(1), batch.rows()))
    }
}

#[test]
fn embedded_plan_joins_nullability_and_external_residual() {
    let mut builder = UdfRegistry::builder();
    builder.register_scalar(Arc::new(CheckedAddUdf)).unwrap();
    builder.register_scalar(Arc::new(CheckedDivUdf)).unwrap();
    builder.register_scalar(Arc::new(VolatileTickUdf)).unwrap();
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_udf_registry(Arc::new(builder.build())),
    )
    .unwrap();
    let session = db.session(SessionOptions::new()).unwrap();

    let tmp = tempfile::tempdir().unwrap();

    // Left source: ParquetFiles [(1, 10), (2, 20), (3, 30)]
    let left_schema = Arc::new(Schema::new(vec![
        Field::new("lk", DataType::Int64, false),
        Field::new("la", DataType::Int64, false),
    ]));
    let pq_path = tmp.path().join("left.parquet");
    let left_batch = RowVector::new(
        left_schema.clone(),
        vec![
            Vector::from_scalars(
                &DataType::Int64,
                &[
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(2),
                    ScalarValue::Int64(3),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Int64,
                &[
                    ScalarValue::Int64(10),
                    ScalarValue::Int64(20),
                    ScalarValue::Int64(30),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    goose_io::write_parquet_file(&pq_path, &left_schema, &[left_batch], 1024).unwrap();

    // Right source 1: IcebergTable [(2, 5), (3, 15), (4, 40)]
    let ice_dir = tmp.path().join("right_iceberg");
    let copy_sql = format!(
        "COPY (SELECT 2::BIGINT AS rk, 5::BIGINT AS rb \
         UNION ALL SELECT 3::BIGINT, 15::BIGINT \
         UNION ALL SELECT 4::BIGINT, 40::BIGINT) \
         TO '{}' WITH (FORMAT ICEBERG)",
        ice_dir.display()
    );
    let mut copy_stream = session.query(&copy_sql, &[]).unwrap();
    while copy_stream.next_batch().unwrap().is_some() {}

    // Right source 2: InlineArrow [(2, 5), (3, 15), (4, 40)]
    let right_schema = Arc::new(Schema::new(vec![
        Field::new("rk", DataType::Int64, false),
        Field::new("rb", DataType::Int64, false),
    ]));
    let right_batch = RowVector::new(
        right_schema.clone(),
        vec![
            Vector::from_scalars(
                &DataType::Int64,
                &[
                    ScalarValue::Int64(2),
                    ScalarValue::Int64(3),
                    ScalarValue::Int64(4),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Int64,
                &[
                    ScalarValue::Int64(5),
                    ScalarValue::Int64(15),
                    ScalarValue::Int64(40),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let inline_ipc = encode_batches_to_arrow_ipc(&right_schema, &[right_batch]).unwrap();

    let pq_scan = ScanBinding::ParquetFiles {
        locations: vec![pq_path.to_string_lossy().into_owned()],
    };
    let ice_scan = ScanBinding::IcebergTable {
        location: ice_dir.to_string_lossy().into_owned(),
        snapshot_id: None,
    };
    let inline_scan = ScanBinding::InlineArrow {
        arrow_ipc: inline_ipc,
    };

    let run_join = |kind: PlanJoinKind,
                    left_binding: ScanBinding,
                    right_binding: ScanBinding,
                    with_cond: bool| {
        let mut exprs = Vec::new();
        let condition = if with_cond {
            exprs.push(ExprNode::Column { index: 0 });
            exprs.push(ExprNode::Column { index: 2 });
            exprs.push(ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Eq,
                right: ExprId(1),
            });
            Some(ExprId(2))
        } else {
            None
        };
        let sort_col_idx = ExprId(exprs.len() as u32);
        exprs.push(ExprNode::Column { index: 0 });
        let sort_exprs = if matches!(
            kind,
            PlanJoinKind::Inner
                | PlanJoinKind::Left
                | PlanJoinKind::Right
                | PlanJoinKind::Full
                | PlanJoinKind::Cross
        ) {
            let sort_col2 = ExprId(exprs.len() as u32);
            exprs.push(ExprNode::Column { index: 2 });
            vec![
                PlanSortExpr {
                    expr: sort_col_idx,
                    asc: true,
                    nulls_first: false,
                },
                PlanSortExpr {
                    expr: sort_col2,
                    asc: true,
                    nulls_first: false,
                },
            ]
        } else {
            vec![PlanSortExpr {
                expr: sort_col_idx,
                asc: true,
                nulls_first: false,
            }]
        };
        let plan = PlanEnvelope {
            protocol_version: PLAN_PROTOCOL_VERSION,
            root: NodeId(3),
            nodes: vec![
                PlanNode::TableScan {
                    scan_id: 0,
                    projection: None,
                    expected_schema: None,
                },
                PlanNode::TableScan {
                    scan_id: 1,
                    projection: None,
                    expected_schema: None,
                },
                PlanNode::Join {
                    left: NodeId(0),
                    right: NodeId(1),
                    kind,
                    condition,
                },
                PlanNode::Sort {
                    input: NodeId(2),
                    exprs: sort_exprs,
                },
            ],
            exprs,
            scans: vec![left_binding, right_binding],
            options: PlanOptions::default(),
        };
        let mut stream = session.execute_plan(&plan).unwrap();
        collect_all_rows(&mut stream)
    };

    // 1. All core join kinds over ParquetFiles x IcebergTable and ParquetFiles x InlineArrow.
    let i64v = ScalarValue::Int64;
    let null64 = ScalarValue::Null(DataType::Int64);

    assert_eq!(
        run_join(PlanJoinKind::Inner, pq_scan.clone(), ice_scan.clone(), true),
        vec![
            vec![i64v(2), i64v(20), i64v(2), i64v(5)],
            vec![i64v(3), i64v(30), i64v(3), i64v(15)],
        ]
    );
    assert_eq!(
        run_join(PlanJoinKind::Left, pq_scan.clone(), ice_scan.clone(), true),
        vec![
            vec![i64v(1), i64v(10), null64.clone(), null64.clone()],
            vec![i64v(2), i64v(20), i64v(2), i64v(5)],
            vec![i64v(3), i64v(30), i64v(3), i64v(15)],
        ]
    );
    assert_eq!(
        run_join(
            PlanJoinKind::Right,
            pq_scan.clone(),
            inline_scan.clone(),
            true
        ),
        vec![
            vec![i64v(2), i64v(20), i64v(2), i64v(5)],
            vec![i64v(3), i64v(30), i64v(3), i64v(15)],
            vec![null64.clone(), null64.clone(), i64v(4), i64v(40)],
        ]
    );
    assert_eq!(
        run_join(
            PlanJoinKind::Full,
            pq_scan.clone(),
            inline_scan.clone(),
            true
        ),
        vec![
            vec![i64v(1), i64v(10), null64.clone(), null64.clone()],
            vec![i64v(2), i64v(20), i64v(2), i64v(5)],
            vec![i64v(3), i64v(30), i64v(3), i64v(15)],
            vec![null64.clone(), null64.clone(), i64v(4), i64v(40)],
        ]
    );
    assert_eq!(
        run_join(
            PlanJoinKind::LeftSemi,
            pq_scan.clone(),
            ice_scan.clone(),
            true
        ),
        vec![vec![i64v(2), i64v(20)], vec![i64v(3), i64v(30)]]
    );
    assert_eq!(
        run_join(
            PlanJoinKind::LeftAnti,
            pq_scan.clone(),
            ice_scan.clone(),
            true
        ),
        vec![vec![i64v(1), i64v(10)]]
    );
    assert_eq!(
        run_join(
            PlanJoinKind::RightSemi,
            pq_scan.clone(),
            inline_scan.clone(),
            true
        ),
        vec![vec![i64v(2), i64v(5)], vec![i64v(3), i64v(15)]]
    );
    assert_eq!(
        run_join(
            PlanJoinKind::Cross,
            pq_scan.clone(),
            inline_scan.clone(),
            false
        )
        .len(),
        9
    );

    // 2. Null-safe `<=>` (IsNotDistinctFrom) join matches NULL == NULL.
    let null_safe_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(3),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "lk".into(),
                    data_type: PlanType::Int64,
                    nullable: true,
                }],
                rows: vec![
                    vec![PlanLiteral::Null(PlanType::Int64)],
                    vec![PlanLiteral::Int64(1)],
                ],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "rk".into(),
                    data_type: PlanType::Int64,
                    nullable: true,
                }],
                rows: vec![
                    vec![PlanLiteral::Null(PlanType::Int64)],
                    vec![PlanLiteral::Int64(2)],
                ],
            },
            PlanNode::Join {
                left: NodeId(0),
                right: NodeId(1),
                kind: PlanJoinKind::Inner,
                condition: Some(ExprId(2)),
            },
            PlanNode::Sort {
                input: NodeId(2),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: true,
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::IsNotDistinctFrom,
                right: ExprId(1),
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut ns_stream = session.execute_plan(&null_safe_plan).unwrap();
    assert_eq!(
        collect_all_rows(&mut ns_stream),
        vec![vec![null64.clone(), null64.clone()]]
    );

    // 3. LEFT JOIN ... WHERE r.k IS NULL over NOT NULL inputs proves host-derived nullability
    //    prevents optimizer folding `r.k IS NULL` to `false`.
    let left_is_null_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(4),
        nodes: vec![
            PlanNode::Values {
                schema: vec![
                    PlanField {
                        name: "lk".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "la".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                ],
                rows: vec![
                    vec![PlanLiteral::Int64(1), PlanLiteral::Int64(10)],
                    vec![PlanLiteral::Int64(2), PlanLiteral::Int64(20)],
                    vec![PlanLiteral::Int64(3), PlanLiteral::Int64(30)],
                ],
            },
            PlanNode::Values {
                schema: vec![
                    PlanField {
                        name: "rk".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "rb".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                ],
                rows: vec![vec![PlanLiteral::Int64(2), PlanLiteral::Int64(200)]],
            },
            PlanNode::Join {
                left: NodeId(0),
                right: NodeId(1),
                kind: PlanJoinKind::Left,
                condition: Some(ExprId(2)),
            },
            PlanNode::Filter {
                input: NodeId(2),
                predicate: ExprId(3),
            },
            PlanNode::Sort {
                input: NodeId(3),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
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
            ExprNode::IsNull { expr: ExprId(1) },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut is_null_stream = session.execute_plan(&left_is_null_plan).unwrap();
    assert_eq!(
        collect_all_rows(&mut is_null_stream),
        vec![
            vec![i64v(1), i64v(10), null64.clone(), null64.clone()],
            vec![i64v(3), i64v(30), null64.clone(), null64.clone()],
        ]
    );

    // 4. Multi-sided ExternalScalar residual on INNER JOIN:
    //    `ON l.k = r.k AND spark.CHECKED_ADD(l.a, r.b) > 25`
    //    For (2,20)+(2,5)=25 (excluded), (3,30)+(3,15)=45 (emitted).
    let inner_ext_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::TableScan {
                scan_id: 1,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Join {
                left: NodeId(0),
                right: NodeId(1),
                kind: PlanJoinKind::Inner,
                condition: Some(ExprId(8)),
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
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 3 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_ADD".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(3), ExprId(4)],
            },
            ExprNode::Literal {
                value: PlanLiteral::Int64(25),
            },
            ExprNode::Binary {
                left: ExprId(5),
                op: PlanBinaryOp::Gt,
                right: ExprId(6),
            },
            ExprNode::Binary {
                left: ExprId(2),
                op: PlanBinaryOp::And,
                right: ExprId(7),
            },
        ],
        scans: vec![pq_scan.clone(), inline_scan.clone()],
        options: PlanOptions::default(),
    };
    let mut inner_ext_stream = session.execute_plan(&inner_ext_plan).unwrap();
    assert_eq!(
        collect_all_rows(&mut inner_ext_stream),
        vec![vec![i64v(3), i64v(30), i64v(3), i64v(15)]]
    );

    // 5. Multi-sided ExternalScalar residual on LEFT OUTER JOIN:
    //    `ON l.k = r.k AND spark.CHECKED_DIV(l.a, r.b) > 1`
    //    - Left row k=1 has no match (r has an unmatched row k=9 with rb=0): residual must NOT
    //      be evaluated on unmatched rows, and k=1 emits NULL-padded right side!
    //    - Left row k=2 (la=20) matches right k=2 (rb=5): 20/5 = 4 > 1 -> emits (2, 20, 2, 5).
    //    - Left row k=3 (la=10) matches right k=3 (rb=10): 10/10 = 1 (not > 1) -> NULL-padded right!
    let make_left_div_plan = |right_rows: Vec<Vec<PlanLiteral>>| PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(3),
        nodes: vec![
            PlanNode::Values {
                schema: vec![
                    PlanField {
                        name: "lk".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "la".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                ],
                rows: vec![
                    vec![PlanLiteral::Int64(1), PlanLiteral::Int64(10)],
                    vec![PlanLiteral::Int64(2), PlanLiteral::Int64(20)],
                    vec![PlanLiteral::Int64(3), PlanLiteral::Int64(10)],
                ],
            },
            PlanNode::Values {
                schema: vec![
                    PlanField {
                        name: "rk".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "rb".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                ],
                rows: right_rows,
            },
            PlanNode::Join {
                left: NodeId(0),
                right: NodeId(1),
                kind: PlanJoinKind::Left,
                condition: Some(ExprId(8)),
            },
            PlanNode::Sort {
                input: NodeId(2),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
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
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 3 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DIV".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(3), ExprId(4)],
            },
            ExprNode::Literal {
                value: PlanLiteral::Int64(1),
            },
            ExprNode::Binary {
                left: ExprId(5),
                op: PlanBinaryOp::Gt,
                right: ExprId(6),
            },
            ExprNode::Binary {
                left: ExprId(2),
                op: PlanBinaryOp::And,
                right: ExprId(7),
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };

    let safe_left_div = make_left_div_plan(vec![
        vec![PlanLiteral::Int64(2), PlanLiteral::Int64(5)],
        vec![PlanLiteral::Int64(3), PlanLiteral::Int64(10)],
        vec![PlanLiteral::Int64(9), PlanLiteral::Int64(0)],
    ]);
    let mut left_div_stream = session.execute_plan(&safe_left_div).unwrap();
    assert_eq!(
        collect_all_rows(&mut left_div_stream),
        vec![
            vec![i64v(1), i64v(10), null64.clone(), null64.clone()],
            vec![i64v(2), i64v(20), i64v(2), i64v(5)],
            vec![i64v(3), i64v(10), null64.clone(), null64.clone()],
        ]
    );

    // Matched pair with rb == 0 triggers structured UserErrorDetail propagation.
    let failing_left_div =
        make_left_div_plan(vec![vec![PlanLiteral::Int64(2), PlanLiteral::Int64(0)]]);
    let mut fail_stream = session.execute_plan(&failing_left_div).unwrap();
    let err = loop {
        match fail_stream.next_batch() {
            Ok(Some(_)) => continue,
            Ok(None) => panic!("expected division by zero error on matched pair"),
            Err(e) => break e,
        }
    };
    assert_eq!(err.code, ErrorCode::DivisionByZero);
    let user_err = err
        .error_report()
        .user_error
        .expect("join residual failure must carry UserErrorDetail");
    assert_eq!(user_err.error_class, "DIVIDE_BY_ZERO");
    assert_eq!(user_err.sqlstate.as_deref(), Some("22012"));
    assert_eq!(
        user_err.exception_kind.as_deref(),
        Some("SparkArithmeticException")
    );

    // 6. Volatile ExternalScalar in join residual is cleanly rejected.
    let volatile_join = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "lk".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "rk".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Join {
                left: NodeId(0),
                right: NodeId(1),
                kind: PlanJoinKind::Inner,
                condition: Some(ExprId(7)),
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Eq,
                right: ExprId(1),
            },
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "VOLATILE_TICK".into(),
                    version: 1,
                    payload: vec![],
                },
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
    let vol_err = match session.execute_plan(&volatile_join) {
        Err(e) => e,
        Ok(mut s) => s.next_batch().unwrap_err(),
    };
    assert_eq!(vol_err.code, ErrorCode::NotSupported);
}

#[test]
fn embedded_plan_inline_arrow_list_row_number_distinct_clock_upload_ref_and_iceberg_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new().with_allow_local_paths(true),
    )
    .unwrap();
    let session = db.session(Default::default()).unwrap();
    let exec_rows = |plan: &PlanEnvelope| {
        let mut stream = session.execute_plan(plan).unwrap();
        collect_all_rows(&mut stream)
    };

    // 1. InlineArrow with Arrow List<Int64> decodes to DataType::Variant cleanly.
    let list_field = Arc::new(arrow_schema::Field::new(
        "item",
        arrow_schema::DataType::Int64,
        true,
    ));
    let arrow_schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("id", arrow_schema::DataType::Int64, false),
        arrow_schema::Field::new("tags", arrow_schema::DataType::List(list_field), true),
    ]));
    let mut list_builder =
        arrow_array::builder::ListBuilder::new(arrow_array::builder::Int64Builder::new());
    list_builder.values().append_value(10);
    list_builder.values().append_value(20);
    list_builder.append(true);
    list_builder.append_null();
    let rb = arrow_array::RecordBatch::try_new(
        Arc::clone(&arrow_schema),
        vec![
            Arc::new(arrow_array::Int64Array::from(vec![1_i64, 2_i64])),
            Arc::new(list_builder.finish()),
        ],
    )
    .unwrap();
    let mut ipc_buf = Vec::new();
    {
        let mut writer =
            arrow_ipc::writer::StreamWriter::try_new(&mut ipc_buf, &arrow_schema).unwrap();
        writer.write(&rb).unwrap();
        writer.finish().unwrap();
    }
    let list_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: None,
            expected_schema: Some(vec![
                PlanField {
                    name: "id".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                },
                PlanField {
                    name: "tags".into(),
                    data_type: PlanType::Variant,
                    nullable: true,
                },
            ]),
        }],
        exprs: vec![],
        scans: vec![ScanBinding::InlineArrow { arrow_ipc: ipc_buf }],
        options: PlanOptions::default(),
    };
    let rows = exec_rows(&list_plan);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0][0], ScalarValue::Int64(1));
    assert_eq!(
        rows[0][1],
        ScalarValue::Variant(goose_ir::variant::parse_json("[10,20]").unwrap())
    );
    assert_eq!(rows[1][0], ScalarValue::Int64(2));
    assert!(rows[1][1].is_null());

    // 2. ScanBinding::UploadRef returns clean NotSupported in embedded mode.
    let upload_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: None,
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::UploadRef {
            upload_id: "upl_1".into(),
        }],
        options: PlanOptions::default(),
    };
    let upload_err = match session.execute_plan(&upload_plan) {
        Err(e) => e,
        Ok(_) => panic!("expected UploadRef to fail in embedded mode"),
    };
    assert_eq!(upload_err.code, ErrorCode::NotSupported);

    // 3. PlanNode::Window(row_number) executes deterministically with ordering.
    let rn_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "v".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![
                    vec![PlanLiteral::Int64(30)],
                    vec![PlanLiteral::Int64(10)],
                    vec![PlanLiteral::Int64(20)],
                ],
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
                    alias: "rn".into(),
                }],
            },
            PlanNode::Sort {
                input: NodeId(1),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(1),
                    asc: true,
                    nulls_first: false,
                }],
            },
        ],
        exprs: vec![ExprNode::Column { index: 0 }, ExprNode::Column { index: 1 }],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        exec_rows(&rn_plan),
        vec![
            vec![ScalarValue::Int64(10), ScalarValue::Int64(1)],
            vec![ScalarValue::Int64(20), ScalarValue::Int64(2)],
            vec![ScalarValue::Int64(30), ScalarValue::Int64(3)],
        ]
    );

    // 4. Builtin COUNT(DISTINCT), SUM(DISTINCT), AVG(DISTINCT) execute cleanly.
    let distinct_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: true,
                }],
                rows: vec![
                    vec![PlanLiteral::Int64(10)],
                    vec![PlanLiteral::Int64(10)],
                    vec![PlanLiteral::Int64(20)],
                    vec![PlanLiteral::Null(PlanType::Int64)],
                ],
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![],
                aggr_exprs: vec![
                    PlanAggExpr::Builtin {
                        func: "count".into(),
                        args: vec![ExprId(0)],
                        distinct: true,
                        filter: None,
                        ignore_nulls: false,
                        alias: "cd".into(),
                    },
                    PlanAggExpr::Builtin {
                        func: "sum".into(),
                        args: vec![ExprId(1)],
                        distinct: true,
                        filter: None,
                        ignore_nulls: false,
                        alias: "sd".into(),
                    },
                    PlanAggExpr::Builtin {
                        func: "avg".into(),
                        args: vec![ExprId(2)],
                        distinct: true,
                        filter: None,
                        ignore_nulls: false,
                        alias: "ad".into(),
                    },
                ],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 0 },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    assert_eq!(
        exec_rows(&distinct_plan),
        vec![vec![
            ScalarValue::Int64(2),
            ScalarValue::Int64(30),
            ScalarValue::Float64(15.0),
        ]]
    );

    // 5. Named Iceberg CatalogTable with snapshot_id time-travel.
    let wh_dir = dir.path().join("wh");
    std::fs::create_dir_all(&wh_dir).unwrap();
    let wh_db = Database::open(
        wh_dir.to_string_lossy().as_ref(),
        DatabaseOptions::new().with_allow_local_paths(true),
    )
    .unwrap();
    let wh_session = wh_db.session(Default::default()).unwrap();
    for sql in [
        "CREATE TABLE ice_named (id BIGINT)",
        "INSERT INTO ice_named VALUES (1)",
        "INSERT INTO ice_named VALUES (2)",
    ] {
        let mut s = wh_session.query(sql, &[]).unwrap();
        while s.next_batch().unwrap().is_some() {}
    }
    let mut snap_stream = wh_session
        .query(
            "SELECT snapshot_id FROM iceberg_snapshots('ice_named') ORDER BY committed_at ASC",
            &[],
        )
        .unwrap();
    let mut snap_ids = Vec::new();
    while let Some(b) = snap_stream.next_batch().unwrap() {
        let b = b.into_compact();
        for r in 0..b.num_rows {
            if let ScalarValue::Int64(id) = b.columns[0].get_scalar(r) {
                snap_ids.push(id);
            }
        }
    }
    assert_eq!(snap_ids.len(), 2);

    let tt_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: None,
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::CatalogTable {
            name: "ice_named".into(),
            snapshot_id: Some(snap_ids[0]),
        }],
        options: PlanOptions::default(),
    };
    let mut tt_stream = wh_session.execute_plan(&tt_plan).unwrap();
    assert_eq!(
        collect_all_rows(&mut tt_stream),
        vec![vec![ScalarValue::Int64(1)]]
    );
}

#[test]
fn embedded_external_udaf_multi_driver_small_int_and_dict_utf8_group_by() {
    use std::collections::BTreeMap;

    let mut builder = UdfRegistry::builder();
    builder.register_aggregate(Arc::new(LatchSumUdaf)).unwrap();
    let registry = Arc::new(builder.build());

    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(4)
            .with_allow_local_paths(true)
            .with_udf_registry(registry),
    )
    .unwrap();
    let session = db
        .session(SessionOptions::new().with_num_threads(4))
        .unwrap();

    // Create a multi-batch Parquet file with small-int (0..16 x 0..4) and low-cardinality UTF-8
    // columns so both static-bounds and dictionary perfect-hash paths would be eligible on 4 drivers.
    let dir = tempfile::tempdir().unwrap();
    let pq_path = dir.path().join("perfect_hash_udaf.parquet");
    let pq_str = pq_path.to_string_lossy().to_string();

    let mut setup_rows = Vec::new();
    let mut expected_int: BTreeMap<(i64, i64), i64> = BTreeMap::new();
    let mut expected_str: BTreeMap<(String, String), i64> = BTreeMap::new();
    let labels_a = ["a", "b", "c", "d"];
    let labels_b = ["x", "y"];
    for i in 0..512_i64 {
        let k1 = i % 16;
        let k2 = (i / 16) % 4;
        let d1 = labels_a[(i % 4) as usize];
        let d2 = labels_b[((i / 4) % 2) as usize];
        let v = i + 1;
        *expected_int.entry((k1, k2)).or_insert(0) += v;
        *expected_str
            .entry((d1.to_owned(), d2.to_owned()))
            .or_insert(0) += v;
        setup_rows.push(format!("({k1}, {k2}, '{d1}', '{d2}', {v})"));
    }
    let mut s = session
        .query(
            &format!(
                "COPY (SELECT CAST(c1 AS TINYINT) AS k1, CAST(c2 AS TINYINT) AS k2, c3 AS d1, c4 AS d2, CAST(c5 AS BIGINT) AS v FROM (VALUES {}) AS t(c1, c2, c3, c4, c5)) TO '{}' WITH (FORMAT PARQUET)",
                setup_rows.join(","),
                pq_str
            ),
            &[],
        )
        .unwrap();
    while s.next_batch().unwrap().is_some() {}

    // 1. Small-integer multi-column GROUP BY (k1, k2) with external UDAF across 4 drivers.
    let int_plan = PlanEnvelope {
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
                group_exprs: vec![
                    PlanGroupExpr {
                        expr: ExprId(0),
                        alias: "k1".into(),
                    },
                    PlanGroupExpr {
                        expr: ExprId(1),
                        alias: "k2".into(),
                    },
                ],
                aggr_exprs: vec![PlanAggExpr::External {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "LATCH_SUM".into(),
                        version: 1,
                        payload: vec![1],
                    },
                    args: vec![ExprId(2)],
                    distinct: false,
                    filter: None,
                    alias: "sum_v".into(),
                }],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 4 },
        ],
        scans: vec![ScanBinding::ParquetFiles {
            locations: vec![pq_str.clone()],
        }],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&int_plan).unwrap();
    let mut actual_int: BTreeMap<(i64, i64), i64> = BTreeMap::new();
    for row in collect_all_rows(&mut stream) {
        let (ScalarValue::Int8(k1), ScalarValue::Int8(k2), ScalarValue::Int64(sum)) =
            (&row[0], &row[1], &row[2])
        else {
            panic!("unexpected row: {row:?}");
        };
        assert!(
            actual_int
                .insert((i64::from(*k1), i64::from(*k2)), *sum)
                .is_none()
        );
    }
    assert_eq!(actual_int, expected_int);

    // 2. Low-cardinality dictionary-encoded UTF-8 multi-column GROUP BY (d1, d2) across 4 drivers.
    let str_plan = PlanEnvelope {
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
                group_exprs: vec![
                    PlanGroupExpr {
                        expr: ExprId(0),
                        alias: "d1".into(),
                    },
                    PlanGroupExpr {
                        expr: ExprId(1),
                        alias: "d2".into(),
                    },
                ],
                aggr_exprs: vec![PlanAggExpr::External {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "LATCH_SUM".into(),
                        version: 1,
                        payload: vec![1],
                    },
                    args: vec![ExprId(2)],
                    distinct: false,
                    filter: None,
                    alias: "sum_v".into(),
                }],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 2 },
            ExprNode::Column { index: 3 },
            ExprNode::Column { index: 4 },
        ],
        scans: vec![ScanBinding::ParquetFiles {
            locations: vec![pq_str],
        }],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&str_plan).unwrap();
    let mut actual_str: BTreeMap<(String, String), i64> = BTreeMap::new();
    for row in collect_all_rows(&mut stream) {
        let (ScalarValue::Utf8(d1), ScalarValue::Utf8(d2), ScalarValue::Int64(sum)) =
            (&row[0], &row[1], &row[2])
        else {
            panic!("unexpected row: {row:?}");
        };
        assert!(actual_str.insert((d1.clone(), d2.clone()), *sum).is_none());
    }
    assert_eq!(actual_str, expected_str);
}

#[test]
fn embedded_plan_internal_scan_alias_does_not_shadow_catalog_table() {
    let db = open_db_with_udfs();
    let session = db.session(SessionOptions::new()).unwrap();

    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let catalog_batch = RowVector::new(
        schema.clone(),
        vec![Vector::from_scalars(&DataType::Int64, &[ScalarValue::Int64(1)]).unwrap()],
    )
    .unwrap();
    let inline_batch = RowVector::new(
        schema.clone(),
        vec![Vector::from_scalars(&DataType::Int64, &[ScalarValue::Int64(2)]).unwrap()],
    )
    .unwrap();

    // Register a real user catalog table whose name collides with the synthetic inline alias.
    session
        .register("__plan_inline_0", vec![catalog_batch])
        .unwrap();

    let arrow_ipc = encode_batches_to_arrow_ipc(&schema, &[inline_batch]).unwrap();

    let plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::TableScan {
                scan_id: 1,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Union {
                inputs: vec![NodeId(0), NodeId(1)],
            },
        ],
        exprs: vec![],
        scans: vec![
            ScanBinding::InlineArrow { arrow_ipc },
            ScanBinding::CatalogTable {
                name: "__plan_inline_0".into(),
                snapshot_id: None,
            },
        ],
        options: PlanOptions::default(),
    };

    let mut stream = session.execute_plan(&plan).unwrap();
    assert_eq!(collect_i64_col(&mut stream), vec![Some(2), Some(1)]);
}

#[test]
fn embedded_plan_internal_alias_allocation_propagates_catalog_errors_without_looping() {
    // Regression for R3 blocker: colliding synthetic aliases increment cleanly, and a
    // restrictive catalog filter / broken catalog lookup never loops forever.
    let db = open_db_with_udfs();
    let session = db.session(SessionOptions::new()).unwrap();

    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    let inline_batch = RowVector::new(
        schema.clone(),
        vec![Vector::from_scalars(&DataType::Int64, &[ScalarValue::Int64(7)]).unwrap()],
    )
    .unwrap();
    let arrow_ipc = encode_batches_to_arrow_ipc(&schema, &[inline_batch]).unwrap();

    // Register 3 colliding names so nonce increments cleanly and succeeds.
    for name in ["__plan_inline_0", "__plan_inline_0_1", "__plan_inline_0_2"] {
        let b = RowVector::new(
            schema.clone(),
            vec![Vector::from_scalars(&DataType::Int64, &[ScalarValue::Int64(1)]).unwrap()],
        )
        .unwrap();
        session.register(name, vec![b]).unwrap();
    }

    let plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: None,
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::InlineArrow { arrow_ipc }],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&plan).unwrap();
    assert_eq!(collect_i64_col(&mut stream), vec![Some(7)]);
}

#[test]
fn embedded_plan_window_frames_and_external_scalar_guarded_filter() {
    let mut builder = UdfRegistry::builder();
    builder.register_scalar(Arc::new(CheckedDoubleUdf)).unwrap();
    builder.register_scalar(Arc::new(CheckedDivUdf)).unwrap();
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_udf_registry(Arc::new(builder.build())),
    )
    .unwrap();
    let session = db.session(SessionOptions::new()).unwrap();

    // 1. Multi-expr Window stage with partition_by, order_by, ROWS + RANGE Exact frames.
    let multi_win = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![
                    PlanField {
                        name: "p".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "o".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "v".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                ],
                rows: vec![
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(10),
                        PlanLiteral::Int64(5),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(20),
                        PlanLiteral::Int64(15),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(25),
                        PlanLiteral::Int64(30),
                    ],
                    vec![
                        PlanLiteral::Int64(2),
                        PlanLiteral::Int64(10),
                        PlanLiteral::Int64(7),
                    ],
                ],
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
                        func: "row_number".into(),
                        args: vec![],
                        frame: None,
                        filter: None,
                        ignore_nulls: false,
                        alias: "rn".into(),
                    },
                    PlanWindowExpr {
                        func: "sum".into(),
                        args: vec![ExprId(2)],
                        frame: Some(PlanWindowFrame::Rows {
                            start: PlanRowFrameBound::Preceding(1),
                            end: PlanRowFrameBound::CurrentRow,
                        }),
                        filter: None,
                        ignore_nulls: false,
                        alias: "rows_sum".into(),
                    },
                    PlanWindowExpr {
                        func: "sum".into(),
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
                        alias: "range_sum".into(),
                    },
                ],
            },
            PlanNode::Sort {
                input: NodeId(1),
                exprs: vec![
                    PlanSortExpr {
                        expr: ExprId(0),
                        asc: true,
                        nulls_first: false,
                    },
                    PlanSortExpr {
                        expr: ExprId(1),
                        asc: true,
                        nulls_first: false,
                    },
                ],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 2 },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&multi_win).unwrap();
    let rows = collect_all_rows(&mut stream);
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0][3], ScalarValue::Int64(1));
    assert_eq!(rows[0][4], ScalarValue::Int64(5));
    assert_eq!(rows[0][5], ScalarValue::Int64(5));
    assert_eq!(rows[1][3], ScalarValue::Int64(2));
    assert_eq!(rows[1][4], ScalarValue::Int64(20));
    assert_eq!(rows[1][5], ScalarValue::Int64(20));
    assert_eq!(rows[2][3], ScalarValue::Int64(3));
    assert_eq!(rows[2][4], ScalarValue::Int64(45));
    assert_eq!(rows[2][5], ScalarValue::Int64(45));
    assert_eq!(rows[3][3], ScalarValue::Int64(1));
    assert_eq!(rows[3][4], ScalarValue::Int64(7));
    assert_eq!(rows[3][5], ScalarValue::Int64(7));

    // 2. Window with ExternalScalar in partition_by, order_by, args, AND guarded filter!
    let make_ext_window = |filter_guard: bool| PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![
                    PlanField {
                        name: "p".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "o".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "b".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                ],
                rows: vec![
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(2),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(2),
                        PlanLiteral::Int64(0),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(3),
                        PlanLiteral::Int64(5),
                    ],
                    vec![
                        PlanLiteral::Int64(2),
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(4),
                    ],
                ],
            },
            PlanNode::Window {
                input: NodeId(0),
                partition_by: vec![ExprId(3)],
                order_by: vec![PlanSortExpr {
                    expr: ExprId(4),
                    asc: true,
                    nulls_first: false,
                }],
                window_exprs: vec![PlanWindowExpr {
                    func: "sum".into(),
                    args: vec![ExprId(6)],
                    frame: Some(PlanWindowFrame::Rows {
                        start: PlanRowFrameBound::UnboundedPreceding,
                        end: PlanRowFrameBound::CurrentRow,
                    }),
                    filter: filter_guard.then_some(ExprId(9)),
                    ignore_nulls: false,
                    alias: "div_sum".into(),
                }],
            },
            PlanNode::Sort {
                input: NodeId(1),
                exprs: vec![
                    PlanSortExpr {
                        expr: ExprId(0),
                        asc: true,
                        nulls_first: false,
                    },
                    PlanSortExpr {
                        expr: ExprId(1),
                        asc: true,
                        nulls_first: false,
                    },
                ],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 2 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DOUBLE".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(0)],
            },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DOUBLE".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(1)],
            },
            ExprNode::Literal {
                value: PlanLiteral::Int64(100),
            },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DIV".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(5), ExprId(2)],
            },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DOUBLE".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(2)],
            },
            ExprNode::Literal {
                value: PlanLiteral::Int64(0),
            },
            ExprNode::Binary {
                left: ExprId(7),
                op: PlanBinaryOp::Gt,
                right: ExprId(8),
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };

    let mut stream = session.execute_plan(&make_ext_window(true)).unwrap();
    let rows = collect_all_rows(&mut stream);
    assert_eq!(
        rows.iter().map(|r| &r[3]).collect::<Vec<_>>(),
        vec![
            &ScalarValue::Int64(50),
            &ScalarValue::Int64(50),
            &ScalarValue::Int64(70),
            &ScalarValue::Int64(25),
        ]
    );

    let mut bad_stream = session.execute_plan(&make_ext_window(false)).unwrap();
    let err = bad_stream.next_batch().unwrap_err();
    assert_eq!(err.code, ErrorCode::DivisionByZero);
    assert_eq!(
        err.error_report().user_error.unwrap().error_class,
        "DIVIDE_BY_ZERO"
    );
}

#[test]
fn embedded_plan_cte_self_join_union_and_nested_shadowing() {
    let db = open_db_with_udfs();
    let session = db.session(SessionOptions::new()).unwrap();

    // 1. Nested WithCtes shadowing => [4].
    let shadow_plan = PlanEnvelope {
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
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::Project {
                input: NodeId(1),
                items: vec![ProjectItem {
                    expr: ExprId(2),
                    alias: "a".into(),
                }],
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::WithCtes {
                ctes: vec![PlanCteDef {
                    id: PlanCteId(0),
                    plan: NodeId(2),
                    materialized: true,
                }],
                body: NodeId(3),
            },
            PlanNode::WithCtes {
                ctes: vec![PlanCteDef {
                    id: PlanCteId(0),
                    plan: NodeId(0),
                    materialized: false,
                }],
                body: NodeId(4),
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
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&shadow_plan).unwrap();
    assert_eq!(collect_i64_col(&mut stream), vec![Some(4)]);

    // 2. Materialized CTE consumed by self-join + Union arms!
    let self_join_union = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(8),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "k".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(10)], vec![PlanLiteral::Int64(20)]],
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::Join {
                left: NodeId(1),
                right: NodeId(2),
                kind: PlanJoinKind::Inner,
                condition: Some(ExprId(2)),
            },
            PlanNode::Project {
                input: NodeId(3),
                items: vec![ProjectItem {
                    expr: ExprId(3),
                    alias: "v".into(),
                }],
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::Union {
                inputs: vec![NodeId(4), NodeId(5)],
            },
            PlanNode::Sort {
                input: NodeId(6),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(4),
                    asc: true,
                    nulls_first: false,
                }],
            },
            PlanNode::WithCtes {
                ctes: vec![PlanCteDef {
                    id: PlanCteId(0),
                    plan: NodeId(0),
                    materialized: true,
                }],
                body: NodeId(7),
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Eq,
                right: ExprId(1),
            },
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 0 },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&self_join_union).unwrap();
    assert_eq!(
        collect_i64_col(&mut stream),
        vec![Some(10), Some(10), Some(20), Some(20)]
    );
}

#[test]
fn embedded_plan_subqueries_scalar_exists_in_correlated_and_errors() {
    let db = open_db_with_udfs();
    let session = db.session(SessionOptions::new()).unwrap();

    // 1. Correlated ScalarSubquery in Project (0 rows -> NULL, 1 row -> value)
    //    with ExternalScalar inside subquery Project!
    let corr_scalar = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(5),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "k".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)], vec![PlanLiteral::Int64(2)]],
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
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                ],
                rows: vec![vec![PlanLiteral::Int64(1), PlanLiteral::Int64(7)]],
            },
            PlanNode::Filter {
                input: NodeId(1),
                predicate: ExprId(2),
            },
            PlanNode::Project {
                input: NodeId(2),
                items: vec![ProjectItem {
                    expr: ExprId(4),
                    alias: "doubled".into(),
                }],
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![
                    ProjectItem {
                        expr: ExprId(5),
                        alias: "k".into(),
                    },
                    ProjectItem {
                        expr: ExprId(6),
                        alias: "sub".into(),
                    },
                ],
            },
            PlanNode::Sort {
                input: NodeId(4),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(7),
                    asc: true,
                    nulls_first: false,
                }],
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
            ExprNode::Column { index: 1 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DOUBLE".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(3)],
            },
            ExprNode::Column { index: 0 },
            ExprNode::ScalarSubquery {
                subquery: NodeId(3),
            },
            ExprNode::Column { index: 0 },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&corr_scalar).unwrap();
    assert_eq!(
        collect_all_rows(&mut stream),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Int64(14)],
            vec![ScalarValue::Int64(2), ScalarValue::Null(DataType::Int64)],
        ]
    );

    // 2. Scalar subquery returning >1 row raises InvalidSql.
    let multi_row_scalar = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "k".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)]],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "v".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(10)], vec![PlanLiteral::Int64(20)]],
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
    let mut stream = session.execute_plan(&multi_row_scalar).unwrap();
    let err = stream.next_batch().unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidSql);
    assert!(
        err.message
            .contains("Scalar subquery returned more than one row"),
        "unexpected error: {}",
        err.message
    );

    // 3. IN / NOT IN 3VL with NULLs.
    let in_not_in = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(4),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: true,
                }],
                rows: vec![
                    vec![PlanLiteral::Int64(1)],
                    vec![PlanLiteral::Int64(2)],
                    vec![PlanLiteral::Null(PlanType::Int64)],
                ],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "y".into(),
                    data_type: PlanType::Int64,
                    nullable: true,
                }],
                rows: vec![
                    vec![PlanLiteral::Int64(1)],
                    vec![PlanLiteral::Null(PlanType::Int64)],
                ],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "y".into(),
                    data_type: PlanType::Int64,
                    nullable: true,
                }],
                rows: vec![
                    vec![PlanLiteral::Int64(1)],
                    vec![PlanLiteral::Null(PlanType::Int64)],
                ],
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![
                    ProjectItem {
                        expr: ExprId(0),
                        alias: "x".into(),
                    },
                    ProjectItem {
                        expr: ExprId(2),
                        alias: "is_in".into(),
                    },
                    ProjectItem {
                        expr: ExprId(4),
                        alias: "not_in".into(),
                    },
                ],
            },
            PlanNode::Sort {
                input: NodeId(3),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(5),
                    asc: true,
                    nulls_first: false,
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 0 },
            ExprNode::InSubquery {
                expr: ExprId(1),
                subquery: NodeId(1),
                negated: false,
            },
            ExprNode::Column { index: 0 },
            ExprNode::InSubquery {
                expr: ExprId(3),
                subquery: NodeId(2),
                negated: true,
            },
            ExprNode::Column { index: 0 },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&in_not_in).unwrap();
    assert_eq!(
        collect_all_rows(&mut stream),
        vec![
            vec![
                ScalarValue::Int64(1),
                ScalarValue::Boolean(true),
                ScalarValue::Boolean(false),
            ],
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Null(DataType::Boolean),
                ScalarValue::Null(DataType::Boolean),
            ],
            vec![
                ScalarValue::Null(DataType::Int64),
                ScalarValue::Null(DataType::Boolean),
                ScalarValue::Null(DataType::Boolean),
            ],
        ]
    );

    // 4. 2-level correlated EXISTS with OuterColumn(depth=2).
    let two_level_exec = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(6),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "a".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![
                    vec![PlanLiteral::Int64(1)],
                    vec![PlanLiteral::Int64(2)],
                    vec![PlanLiteral::Int64(3)],
                ],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "b".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(2)], vec![PlanLiteral::Int64(3)]],
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "c".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(1)], vec![PlanLiteral::Int64(2)]],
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
            PlanNode::Sort {
                input: NodeId(5),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(9),
                    asc: true,
                    nulls_first: false,
                }],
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
            ExprNode::Column { index: 0 },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&two_level_exec).unwrap();
    assert_eq!(collect_i64_col(&mut stream), vec![Some(2)]);
}

#[test]
fn embedded_plan_window_alias_collision_and_external_lead_default_rejection() {
    let mut builder = UdfRegistry::builder();
    builder.register_scalar(Arc::new(CheckedDivUdf)).unwrap();
    builder.register_scalar(Arc::new(CheckedDoubleUdf)).unwrap();
    builder.register_scalar(Arc::new(VolatileTickUdf)).unwrap();
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(1)
            .with_udf_registry(Arc::new(builder.build())),
    )
    .unwrap();
    let session = db.session(SessionOptions::new()).unwrap();

    // 1. Single-column input with window output aliased as `"__win_input_1"` (collides with
    //    naive `format!("__win_input_{}", exprs.len())`) plus an external scalar arg must succeed
    //    and preserve the user's `"__win_input_1"` alias cleanly!
    let alias_collision = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "k".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![
                    vec![PlanLiteral::Int64(1)],
                    vec![PlanLiteral::Int64(2)],
                    vec![PlanLiteral::Int64(3)],
                ],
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
                    func: "sum".into(),
                    args: vec![ExprId(1)],
                    frame: Some(PlanWindowFrame::Rows {
                        start: PlanRowFrameBound::UnboundedPreceding,
                        end: PlanRowFrameBound::CurrentRow,
                    }),
                    filter: None,
                    ignore_nulls: false,
                    alias: "__win_input_1".into(),
                }],
            },
            PlanNode::Sort {
                input: NodeId(1),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DOUBLE".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(0)],
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&alias_collision).unwrap();
    assert_eq!(stream.schema().field(1).name, "__win_input_1");
    assert_eq!(
        collect_all_rows(&mut stream),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Int64(2)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(6)],
            vec![ScalarValue::Int64(3), ScalarValue::Int64(12)],
        ]
    );

    // 2. Fallible external LEAD default is rejected cleanly at bind time (never eagerly evaluated).
    let fallible_lead_default = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "k".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![
                    vec![PlanLiteral::Int64(3)],
                    vec![PlanLiteral::Int64(7)],
                    vec![PlanLiteral::Int64(11)],
                ],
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
                    args: vec![ExprId(0), ExprId(1), ExprId(5)],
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
            ExprNode::Literal {
                value: PlanLiteral::Int64(72),
            },
            ExprNode::Literal {
                value: PlanLiteral::Int64(3),
            },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Sub,
                right: ExprId(3),
            },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DIV".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(2), ExprId(4)],
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err = match session.execute_plan(&fallible_lead_default) {
        Ok(_) => panic!("expected fallible external LEAD default to be rejected"),
        Err(e) => e,
    };
    assert_eq!(err.code, ErrorCode::NotSupported);
}

#[test]
fn embedded_plan_ir_external_aggregate_distinct() {
    let mut b = UdfRegistry::builder();
    b.register_aggregate(Arc::new(LatchSumUdaf)).unwrap();
    let reg = Arc::new(b.build());
    let db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_udf_registry(reg),
    )
    .unwrap();
    let session = db.session(SessionOptions::new()).unwrap();

    // Global DISTINCT over [1, 1, 2, 2, NULL] -> 3 (NOT 6!).
    let global_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "v".into(),
                    data_type: PlanType::Int64,
                    nullable: true,
                }],
                rows: vec![
                    vec![PlanLiteral::Int64(1)],
                    vec![PlanLiteral::Int64(1)],
                    vec![PlanLiteral::Int64(2)],
                    vec![PlanLiteral::Int64(2)],
                    vec![PlanLiteral::Null(PlanType::Int64)],
                ],
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![],
                aggr_exprs: vec![PlanAggExpr::External {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "LATCH_SUM".into(),
                        version: 1,
                        payload: vec![1],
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
        options: PlanOptions::default(),
    };
    let mut stream = session.execute_plan(&global_plan).unwrap();
    assert_eq!(
        collect_all_rows(&mut stream),
        vec![vec![ScalarValue::Int64(3)]]
    );

    // Grouped + filtered DISTINCT over multiple groups including all-NULL group.
    let grouped_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::Values {
                schema: vec![
                    PlanField {
                        name: "g".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "v".into(),
                        data_type: PlanType::Int64,
                        nullable: true,
                    },
                    PlanField {
                        name: "keep".into(),
                        data_type: PlanType::Boolean,
                        nullable: false,
                    },
                ],
                rows: vec![
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(1),
                        PlanLiteral::Boolean(true),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(1),
                        PlanLiteral::Boolean(true),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(2),
                        PlanLiteral::Boolean(true),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(2),
                        PlanLiteral::Boolean(true),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Int64(100),
                        PlanLiteral::Boolean(false),
                    ],
                    vec![
                        PlanLiteral::Int64(1),
                        PlanLiteral::Null(PlanType::Int64),
                        PlanLiteral::Boolean(true),
                    ],
                    vec![
                        PlanLiteral::Int64(2),
                        PlanLiteral::Int64(5),
                        PlanLiteral::Boolean(true),
                    ],
                    vec![
                        PlanLiteral::Int64(2),
                        PlanLiteral::Int64(5),
                        PlanLiteral::Boolean(true),
                    ],
                    vec![
                        PlanLiteral::Int64(3),
                        PlanLiteral::Null(PlanType::Int64),
                        PlanLiteral::Boolean(true),
                    ],
                    vec![
                        PlanLiteral::Int64(3),
                        PlanLiteral::Null(PlanType::Int64),
                        PlanLiteral::Boolean(true),
                    ],
                ],
            },
            PlanNode::Aggregate {
                input: NodeId(0),
                group_exprs: vec![PlanGroupExpr {
                    expr: ExprId(0),
                    alias: "g".into(),
                }],
                aggr_exprs: vec![PlanAggExpr::External {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "LATCH_SUM".into(),
                        version: 1,
                        payload: vec![1],
                    },
                    args: vec![ExprId(1)],
                    distinct: true,
                    filter: Some(ExprId(2)),
                    alias: "dsum".into(),
                }],
                grouping_sets: vec![],
                default_groups: vec![],
            },
            PlanNode::Sort {
                input: NodeId(1),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 2 },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let mut gstream = session.execute_plan(&grouped_plan).unwrap();
    assert_eq!(
        collect_all_rows(&mut gstream),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Int64(3)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(5)],
            vec![ScalarValue::Int64(3), ScalarValue::Null(DataType::Int64)],
        ]
    );
}

#[test]
fn embedded_plan_ir_variant_wire_format_binary_round_trips_losslessly_over_arrow_c_stream() {
    use goose_io::arrow_ffi::import_arrow_stream;
    use goose_ir::variant::{VariantBuilder, VariantValue};
    use goose_plan::PlanVariantWireFormat;

    let mut nested = VariantBuilder::new();
    nested.begin_array();
    nested.add_f64(f64::NAN);
    nested.add_f64(f64::INFINITY);
    nested.add_f64(f64::NEG_INFINITY);
    nested.add_decimal128(12345678901234567890123456789012345678_i128, 10);
    nested.add_date32(19_800);
    nested.add_timestamp_micros(1_700_000_000_123_456);
    nested.add_binary(&[0x00, 0xde, 0xad, 0xbe, 0xef]).unwrap();
    nested.add_json_null();
    nested.end_array().unwrap();
    let nested_val = nested.finish().unwrap();

    let rows: Vec<Option<VariantValue>> = vec![
        Some(VariantValue::float(f64::NAN)),
        Some(VariantValue::float(f64::INFINITY)),
        Some(VariantValue::float(f64::NEG_INFINITY)),
        Some(VariantValue::decimal128(
            12345678901234567890123456789012345678_i128,
            10,
        )),
        Some(VariantValue::date32(19_800)),
        Some(VariantValue::timestamp_micros(1_700_000_000_123_456)),
        Some(VariantValue::binary(&[0x00, 0x01, 0xfe, 0xff]).unwrap()),
        Some(nested_val),
        Some(VariantValue::json_null()),
        None,
    ];
    let expected_bytes: Vec<Option<Vec<u8>>> = rows
        .iter()
        .map(|opt| opt.as_ref().map(|v| v.as_bytes().to_vec()))
        .collect();

    let in_schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Variant, true),
    ]);
    let in_batch = RowVector::new(
        Arc::new(in_schema.clone()),
        vec![
            Vector::from_scalars(
                &DataType::Int64,
                &(0..rows.len() as i64)
                    .map(ScalarValue::Int64)
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Variant,
                &rows
                    .into_iter()
                    .map(|opt| match opt {
                        Some(v) => ScalarValue::Variant(v),
                        None => ScalarValue::Null(DataType::Variant),
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let inline_ipc = goose_io::arrow_ipc::encode_batches_to_arrow_ipc_with_options(
        &in_schema,
        &[in_batch],
        goose_io::VariantWireFormat::Binary,
    )
    .unwrap();

    let db = Database::open(":memory:", DatabaseOptions::new()).unwrap();
    let session = db.session(SessionOptions::new()).unwrap();
    let plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: None,
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::InlineArrow {
            arrow_ipc: inline_ipc,
        }],
        options: PlanOptions {
            variant_wire_format: Some(PlanVariantWireFormat::Binary),
            ..PlanOptions::default()
        },
    };
    let qstream = session.execute_plan(&plan).unwrap();
    assert_eq!(
        qstream.variant_wire_format(),
        goose_io::VariantWireFormat::Binary
    );
    let mut c_stream = qstream.into_arrow_c_stream().unwrap();
    // SAFETY: `c_stream` was just created by `QueryStream::into_arrow_c_stream`.
    let (out_schema, out_batches) = unsafe { import_arrow_stream(&mut c_stream) }.unwrap();
    assert_eq!(out_schema.field(1).data_type, DataType::Variant);
    let mut actual: Vec<Option<Vec<u8>>> = Vec::new();
    for b in out_batches {
        let b = b.into_compact();
        for r in 0..b.num_rows {
            if b.columns[1].is_null(r) {
                actual.push(None);
            } else if let ScalarValue::Variant(v) = b.columns[1].get_scalar(r) {
                actual.push(Some(v.as_bytes().to_vec()));
            } else {
                panic!("expected Variant");
            }
        }
    }
    assert_eq!(actual, expected_bytes);
}

#[test]
fn embedded_plan_ir_external_distinct_real_disk_spill_global_hot_and_multi_group() {
    // Multi-arg external aggregate: sums `(a * 1000 + b)` across distinct `(a, b)` pairs.
    struct PairSumUdaf;
    struct PairSumBound;
    #[derive(Default)]
    struct PairSumAcc {
        sums: Vec<i64>,
        has: Vec<bool>,
    }
    impl AggregateUdf for PairSumUdaf {
        fn id(&self) -> FunctionId {
            FunctionId::new("spark", "PAIR_SUM", 1)
        }
        fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
            if req.argument_types == [DataType::Int64, DataType::Int64] {
                Ok(ResolvedSignature {
                    argument_types: vec![DataType::Int64, DataType::Int64],
                })
            } else {
                Err(UdfValueError::InvalidArgument("expected (Int64, Int64)".into()).into())
            }
        }
        fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
            Ok(vec![])
        }
        fn restore(
            &self,
            _arg_types: &[DataType],
            _payload: &[u8],
        ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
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
                            name: "has".into(),
                            data_type: DataType::Boolean,
                            nullable: false,
                        },
                    ],
                    bytes_per_group: 16,
                },
                Arc::new(PairSumBound),
            ))
        }
    }
    impl BoundAggregate for PairSumBound {
        fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
            Box::new(PairSumAcc::default())
        }
    }
    impl GroupsAccumulator for PairSumAcc {
        fn resize(&mut self, total_groups: usize) {
            self.sums.resize(total_groups, 0);
            self.has.resize(total_groups, false);
        }
        fn update_batch(
            &mut self,
            args: &[&Vector],
            group_ids: &[u32],
            active: Option<&SelectivityVector>,
            _ctx: &EvalContext<'_>,
        ) -> Result<(), UdfError> {
            for (row, &gid) in group_ids.iter().enumerate() {
                if active.is_some_and(|a| !a.is_selected(row)) {
                    continue;
                }
                if let (ScalarValue::Int64(a), ScalarValue::Int64(b)) =
                    (args[0].get_scalar(row), args[1].get_scalar(row))
                {
                    let g = gid as usize;
                    self.sums[g] += a * 1000 + b;
                    self.has[g] = true;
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
            for (row, &gid) in group_ids.iter().enumerate() {
                if active.is_some_and(|a| !a.is_selected(row)) {
                    continue;
                }
                if let (ScalarValue::Int64(s), ScalarValue::Boolean(h)) =
                    (states[0].get_scalar(row), states[1].get_scalar(row))
                    && h
                {
                    let g = gid as usize;
                    self.sums[g] += s;
                    self.has[g] = true;
                }
            }
            Ok(())
        }
        fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
            let s: Vec<_> = self.sums.iter().copied().map(ScalarValue::Int64).collect();
            let h: Vec<_> = self.has.iter().copied().map(ScalarValue::Boolean).collect();
            Ok(vec![
                Vector::from_scalars(&DataType::Int64, &s).unwrap(),
                Vector::from_scalars(&DataType::Boolean, &h).unwrap(),
            ])
        }
        fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
            let vals: Vec<_> = self
                .sums
                .iter()
                .zip(&self.has)
                .map(|(&s, &h)| {
                    if h {
                        ScalarValue::Int64(s)
                    } else {
                        ScalarValue::Null(DataType::Int64)
                    }
                })
                .collect();
            Ok(Vector::from_scalars(&DataType::Int64, &vals).unwrap())
        }
    }

    let mut reg_b = UdfRegistry::builder();
    reg_b.register_aggregate(Arc::new(LatchSumUdaf)).unwrap();
    reg_b.register_aggregate(Arc::new(PairSumUdaf)).unwrap();
    let registry = Arc::new(reg_b.build());

    // Write a Parquet dataset so the table doesn't consume memory_limit_bytes before HashAgg.
    let dir = tempfile::tempdir().unwrap();
    let parquet_path = dir.path().join("distinct_spill.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int64, false),
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, true),
        Field::new("keep", DataType::Boolean, false),
    ]));
    // 6000 rows: group 0 is a hot group with 2000 distinct pairs (each repeated twice = 4000 rows)
    // plus 500 filtered-out rows; groups 1..=50 each have 20 distinct pairs (each repeated twice).
    let mut g_vals = Vec::new();
    let mut a_vals = Vec::new();
    let mut b_vals = Vec::new();
    let mut k_vals = Vec::new();
    for i in 0..2000_i64 {
        for _ in 0..2 {
            g_vals.push(ScalarValue::Int64(0));
            a_vals.push(ScalarValue::Int64(i));
            b_vals.push(ScalarValue::Int64(i % 7));
            k_vals.push(ScalarValue::Boolean(true));
        }
    }
    for i in 0..500_i64 {
        g_vals.push(ScalarValue::Int64(0));
        a_vals.push(ScalarValue::Int64(100_000 + i));
        b_vals.push(ScalarValue::Int64(9));
        k_vals.push(ScalarValue::Boolean(false));
    }
    for grp in 1..=50_i64 {
        for j in 0..20_i64 {
            for _ in 0..2 {
                g_vals.push(ScalarValue::Int64(grp));
                a_vals.push(ScalarValue::Int64(grp * 100 + j));
                b_vals.push(ScalarValue::Int64(j));
                k_vals.push(ScalarValue::Boolean(true));
            }
        }
    }
    let batch = RowVector::new(
        schema.clone(),
        vec![
            Vector::from_scalars(&DataType::Int64, &g_vals).unwrap(),
            Vector::from_scalars(&DataType::Int64, &a_vals).unwrap(),
            Vector::from_scalars(&DataType::Int64, &b_vals).unwrap(),
            Vector::from_scalars(&DataType::Boolean, &k_vals).unwrap(),
        ],
    )
    .unwrap();
    goose_io::write_parquet_file(&parquet_path, &schema, &[batch], 1024).unwrap();
    let loc = parquet_path.to_string_lossy().into_owned();

    let unbounded_db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_udf_registry(Arc::clone(&registry)),
    )
    .unwrap();
    let unbounded_session = unbounded_db.session(SessionOptions::new()).unwrap();

    // Very tight 128 KiB memory limit with scratch dir forces real disk spill into `finish_group()`!
    let spill_dir = tempfile::tempdir().unwrap();
    let spill_db = Database::open(
        ":memory:",
        DatabaseOptions::new()
            .with_num_threads(2)
            .with_scratch_dir(spill_dir.path())
            .with_memory_limit_bytes(128 * 1024)
            .with_udf_registry(Arc::clone(&registry)),
    )
    .unwrap();
    let spill_session = spill_db
        .session(
            SessionOptions::new()
                .with_memory_limit_bytes(128 * 1024)
                .with_num_threads(2),
        )
        .unwrap();

    // 1. Global (no group keys) single-arg DISTINCT external aggregate under forced disk spill!
    let global_plan = PlanEnvelope {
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
                aggr_exprs: vec![PlanAggExpr::External {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "LATCH_SUM".into(),
                        version: 1,
                        payload: vec![1],
                    },
                    args: vec![ExprId(0)],
                    distinct: true,
                    filter: Some(ExprId(1)),
                    alias: "dsum".into(),
                }],
                grouping_sets: vec![],
                default_groups: vec![],
            },
        ],
        exprs: vec![ExprNode::Column { index: 1 }, ExprNode::Column { index: 3 }],
        scans: vec![ScanBinding::ParquetFiles {
            locations: vec![loc.clone()],
        }],
        options: PlanOptions::default(),
    };
    let expected_global =
        collect_all_rows(&mut unbounded_session.execute_plan(&global_plan).unwrap());
    let spilled_global = collect_all_rows(&mut spill_session.execute_plan(&global_plan).unwrap());
    assert_eq!(
        spilled_global, expected_global,
        "global DISTINCT external agg under forced spill must match unbounded in-memory"
    );

    // 2. Single hot group + multi-group multi-arg DISTINCT external agg with FILTER under forced spill!
    let grouped_multi_arg_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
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
                    alias: "g".into(),
                }],
                aggr_exprs: vec![PlanAggExpr::External {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "PAIR_SUM".into(),
                        version: 1,
                        payload: vec![],
                    },
                    args: vec![ExprId(1), ExprId(2)],
                    distinct: true,
                    filter: Some(ExprId(3)),
                    alias: "psum".into(),
                }],
                grouping_sets: vec![],
                default_groups: vec![],
            },
            PlanNode::Sort {
                input: NodeId(1),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(0),
                    asc: true,
                    nulls_first: false,
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Column { index: 1 },
            ExprNode::Column { index: 2 },
            ExprNode::Column { index: 3 },
        ],
        scans: vec![ScanBinding::ParquetFiles {
            locations: vec![loc],
        }],
        options: PlanOptions::default(),
    };
    let expected_grouped = collect_all_rows(
        &mut unbounded_session
            .execute_plan(&grouped_multi_arg_plan)
            .unwrap(),
    );
    let spilled_grouped =
        collect_all_rows(&mut spill_session.execute_plan(&grouped_multi_arg_plan).unwrap());
    assert_eq!(spilled_grouped.len(), 51);
    assert_eq!(
        spilled_grouped, expected_grouped,
        "hot + multi-group multi-arg DISTINCT external agg under forced spill must match unbounded"
    );
}

#[test]
fn embedded_plan_ir_external_distinct_fatal_error_cancel_filter_and_float_canon() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    // Configurable UDAF for testing P2-1 (one-shot fatal ResourceExhausted), P2-2 (4095/4096/4097
    // cancellation & update/evaluate failures), and Minor 1 (-0.0 -> +0.0 canonicalization).
    #[derive(Clone)]
    struct ProbeConfig {
        fail_update_on_call: Option<usize>,
        fail_update_fatal_resource: bool,
        fail_evaluate: bool,
        cancel_on_update_call: Option<(usize, Arc<dyn Fn() + Send + Sync>)>,
        acc_created: Arc<AtomicUsize>,
        update_calls: Arc<AtomicUsize>,
        eval_calls: Arc<AtomicUsize>,
        saw_neg_zero: Arc<AtomicBool>,
        saw_non_canonical_nan: Arc<AtomicBool>,
    }
    struct ProbeUdaf {
        name: &'static str,
        arg_ty: DataType,
        cfg: ProbeConfig,
    }
    struct ProbeBound(ProbeConfig);
    struct ProbeAcc {
        cfg: ProbeConfig,
        count: Vec<i64>,
    }
    impl AggregateUdf for ProbeUdaf {
        fn id(&self) -> FunctionId {
            FunctionId::new("spark", self.name, 1)
        }
        fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
            if req.argument_types == [self.arg_ty.clone()] {
                Ok(ResolvedSignature {
                    argument_types: vec![self.arg_ty.clone()],
                })
            } else {
                Err(UdfValueError::InvalidArgument("type mismatch".into()).into())
            }
        }
        fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
            Ok(vec![])
        }
        fn restore(
            &self,
            _arg_types: &[DataType],
            _payload: &[u8],
        ) -> Result<(AggregateFacts, Arc<dyn BoundAggregate>), UdfError> {
            Ok((
                AggregateFacts {
                    return_type: DataType::Int64,
                    nullable: false,
                    state_fields: vec![StateField {
                        name: "cnt".into(),
                        data_type: DataType::Int64,
                        nullable: false,
                    }],
                    bytes_per_group: 8,
                },
                Arc::new(ProbeBound(self.cfg.clone())),
            ))
        }
    }
    impl BoundAggregate for ProbeBound {
        fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
            self.0.acc_created.fetch_add(1, Ordering::SeqCst);
            Box::new(ProbeAcc {
                cfg: self.0.clone(),
                count: Vec::new(),
            })
        }
    }
    impl GroupsAccumulator for ProbeAcc {
        fn resize(&mut self, total_groups: usize) {
            self.count.resize(total_groups, 0);
        }
        fn update_batch(
            &mut self,
            args: &[&Vector],
            group_ids: &[u32],
            active: Option<&SelectivityVector>,
            _ctx: &EvalContext<'_>,
        ) -> Result<(), UdfError> {
            let call_num = self.cfg.update_calls.fetch_add(1, Ordering::SeqCst) + 1;
            if let Some((target, ref cancel_fn)) = self.cfg.cancel_on_update_call
                && call_num == target
            {
                cancel_fn();
            }
            if self.cfg.fail_update_on_call == Some(call_num) {
                if self.cfg.fail_update_fatal_resource {
                    return Err(UdfError::Fatal(UdfFatalError::ResourceExhausted(
                        "one-shot fatal UDF resource error".into(),
                    )));
                }
                return Err(UdfValueError::InvalidArgument("update failed".into()).into());
            }
            for (row, &gid) in group_ids.iter().enumerate() {
                if active.is_some_and(|a| !a.is_selected(row)) {
                    continue;
                }
                if let ScalarValue::Float64(x) = args[0].get_scalar(row) {
                    if x == 0.0 && x.is_sign_negative() {
                        self.cfg.saw_neg_zero.store(true, Ordering::SeqCst);
                    }
                    if x.is_nan() && x.to_bits() != f64::NAN.to_bits() {
                        self.cfg.saw_non_canonical_nan.store(true, Ordering::SeqCst);
                    }
                }
                self.count[gid as usize] += 1;
            }
            Ok(())
        }
        fn merge_batch(
            &mut self,
            states: &[&Vector],
            group_ids: &[u32],
            _active: Option<&SelectivityVector>,
            _ctx: &EvalContext<'_>,
        ) -> Result<(), UdfError> {
            for (row, &gid) in group_ids.iter().enumerate() {
                if let ScalarValue::Int64(c) = states[0].get_scalar(row) {
                    self.count[gid as usize] += c;
                }
            }
            Ok(())
        }
        fn emit_state(&self, _ctx: &EvalContext<'_>) -> Result<Vec<Vector>, UdfError> {
            let v: Vec<_> = self.count.iter().copied().map(ScalarValue::Int64).collect();
            Ok(vec![Vector::from_scalars(&DataType::Int64, &v).unwrap()])
        }
        fn evaluate(&self, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
            self.cfg.eval_calls.fetch_add(1, Ordering::SeqCst);
            if self.cfg.fail_evaluate {
                return Err(UdfValueError::InvalidArgument("evaluate failed".into()).into());
            }
            let v: Vec<_> = self.count.iter().copied().map(ScalarValue::Int64).collect();
            Ok(Vector::from_scalars(&DataType::Int64, &v).unwrap())
        }
    }

    // Helper: deterministic ExternalScalar over Variant (for P2-4 FILTER pre-projection).
    struct VariantIsValidUdf;
    struct VariantIsValidBound;
    struct VariantIsValidState;
    impl ScalarUdf for VariantIsValidUdf {
        fn id(&self) -> FunctionId {
            FunctionId::new("spark", "EXT_IS_VALID", 1)
        }
        fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
            if req.argument_types == [DataType::Variant] {
                Ok(ResolvedSignature {
                    argument_types: vec![DataType::Variant],
                })
            } else {
                Err(UdfValueError::InvalidArgument("expected (Variant)".into()).into())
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
                    return_type: DataType::Boolean,
                    volatility: Volatility::Immutable,
                    fallibility: Fallibility::Infallible,
                    nullable: false,
                    null_handling: NullHandling::CalledOnNullInput,
                },
                Arc::new(VariantIsValidBound),
            ))
        }
    }
    impl BoundUdf for VariantIsValidBound {
        fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
            Ok(Box::new(VariantIsValidState))
        }
    }
    impl UdfState for VariantIsValidState {
        fn invoke(
            &mut self,
            batch: &ScalarBatch<'_>,
            _ctx: &EvalContext<'_>,
        ) -> Result<Vector, UdfError> {
            let vals: Vec<_> = (0..batch.rows())
                .map(|i| match batch.args()[0].get_scalar(i) {
                    ScalarValue::Variant(v) => ScalarValue::Boolean(!matches!(
                        v.as_ref(),
                        goose_ir::variant::VariantRef::JsonNull
                    )),
                    _ => ScalarValue::Boolean(false),
                })
                .collect();
            Ok(Vector::from_scalars(&DataType::Boolean, &vals).unwrap())
        }
    }

    // 1. P2-1: Multi-driver, multi-batch, 4097 unique tuples: one-shot fatal ResourceExhausted
    //    on the 2nd update_batch chunk MUST abort immediately without serial retry!
    {
        let cfg = ProbeConfig {
            fail_update_on_call: Some(2),
            fail_update_fatal_resource: true,
            fail_evaluate: false,
            cancel_on_update_call: None,
            acc_created: Arc::new(AtomicUsize::new(0)),
            update_calls: Arc::new(AtomicUsize::new(0)),
            eval_calls: Arc::new(AtomicUsize::new(0)),
            saw_neg_zero: Arc::new(AtomicBool::new(false)),
            saw_non_canonical_nan: Arc::new(AtomicBool::new(false)),
        };
        let mut rb = UdfRegistry::builder();
        rb.register_aggregate(Arc::new(ProbeUdaf {
            name: "PROBE_FATAL",
            arg_ty: DataType::Int64,
            cfg: cfg.clone(),
        }))
        .unwrap();
        let db = Database::open(
            ":memory:",
            DatabaseOptions::new()
                .with_num_threads(2)
                .with_memory_limit_bytes(64 * 1024 * 1024)
                .with_udf_registry(Arc::new(rb.build())),
        )
        .unwrap();
        let session = db
            .session(
                SessionOptions::new()
                    .with_num_threads(2)
                    .with_memory_limit_bytes(64 * 1024 * 1024),
            )
            .unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        // Split 4097 unique values across 4 memory batches so aggregate_parallel runs with 2 drivers!
        let mut batches = Vec::new();
        for chunk in (0..4097_i64).collect::<Vec<_>>().chunks(1025) {
            let vals: Vec<_> = chunk.iter().copied().map(ScalarValue::Int64).collect();
            batches.push(
                RowVector::new(
                    schema.clone(),
                    vec![Vector::from_scalars(&DataType::Int64, &vals).unwrap()],
                )
                .unwrap(),
            );
        }
        session.register("t_fatal", batches).unwrap();
        let plan = PlanEnvelope {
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
                    aggr_exprs: vec![PlanAggExpr::External {
                        func: PlanExternalFunc {
                            namespace: "spark".into(),
                            name: "PROBE_FATAL".into(),
                            version: 1,
                            payload: vec![],
                        },
                        args: vec![ExprId(0)],
                        distinct: true,
                        filter: None,
                        alias: "c".into(),
                    }],
                    grouping_sets: vec![],
                    default_groups: vec![],
                },
            ],
            exprs: vec![ExprNode::Column { index: 0 }],
            scans: vec![ScanBinding::CatalogTable {
                name: "t_fatal".into(),
                snapshot_id: None,
            }],
            options: PlanOptions::default(),
        };
        let err = match session.execute_plan(&plan) {
            Ok(mut s) => {
                let mut e = None;
                while let Err(err) = s.next_batch() {
                    e = Some(err);
                    break;
                }
                e.expect("expected fatal ResourceExhausted error")
            }
            Err(e) => e,
        };
        assert_eq!(err.code, ErrorCode::MemoryLimitExceeded);
        assert_eq!(
            cfg.update_calls.load(Ordering::SeqCst),
            2,
            "fatal UDF ResourceExhausted MUST NOT trigger serial retry or extra update_batch calls"
        );
        assert_eq!(cfg.eval_calls.load(Ordering::SeqCst), 0);
    }

    // 2. P2-2: 4095 / 4096 / 4097 unique tuples:
    //    - 4096 with cancellation during the single (last) update_batch -> MUST NOT call evaluate()!
    //    - 4095 / 4096 / 4097 normal, update failure, and evaluate failure!
    for n in [4095_i64, 4096, 4097] {
        let cancel_slot: Arc<std::sync::OnceLock<Arc<goose_dataframe::Session>>> =
            Arc::new(std::sync::OnceLock::new());
        let cancel_slot_cb = Arc::clone(&cancel_slot);
        let last_chunk_call = usize::from(n > 4096) + 1;
        let cfg = ProbeConfig {
            fail_update_on_call: None,
            fail_update_fatal_resource: false,
            fail_evaluate: false,
            cancel_on_update_call: Some((
                last_chunk_call,
                Arc::new(move || {
                    if let Some(s) = cancel_slot_cb.get() {
                        s.cancel();
                    }
                }),
            )),
            acc_created: Arc::new(AtomicUsize::new(0)),
            update_calls: Arc::new(AtomicUsize::new(0)),
            eval_calls: Arc::new(AtomicUsize::new(0)),
            saw_neg_zero: Arc::new(AtomicBool::new(false)),
            saw_non_canonical_nan: Arc::new(AtomicBool::new(false)),
        };
        let mut rb = UdfRegistry::builder();
        rb.register_aggregate(Arc::new(ProbeUdaf {
            name: "PROBE_CANCEL",
            arg_ty: DataType::Int64,
            cfg: cfg.clone(),
        }))
        .unwrap();
        let db = Database::open(
            ":memory:",
            DatabaseOptions::new()
                .with_num_threads(1)
                .with_udf_registry(Arc::new(rb.build())),
        )
        .unwrap();
        let session = Arc::new(db.session(SessionOptions::new()).unwrap());
        let _ = cancel_slot.set(Arc::clone(&session));
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let vals: Vec<_> = (0..n).map(ScalarValue::Int64).collect();
        session
            .register(
                "t_cancel",
                vec![
                    RowVector::new(
                        schema,
                        vec![Vector::from_scalars(&DataType::Int64, &vals).unwrap()],
                    )
                    .unwrap(),
                ],
            )
            .unwrap();
        let plan = PlanEnvelope {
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
                    aggr_exprs: vec![PlanAggExpr::External {
                        func: PlanExternalFunc {
                            namespace: "spark".into(),
                            name: "PROBE_CANCEL".into(),
                            version: 1,
                            payload: vec![],
                        },
                        args: vec![ExprId(0)],
                        distinct: true,
                        filter: None,
                        alias: "c".into(),
                    }],
                    grouping_sets: vec![],
                    default_groups: vec![],
                },
            ],
            exprs: vec![ExprNode::Column { index: 0 }],
            scans: vec![ScanBinding::CatalogTable {
                name: "t_cancel".into(),
                snapshot_id: None,
            }],
            options: PlanOptions::default(),
        };
        let err = match session.execute_plan(&plan) {
            Ok(mut s) => s.next_batch().unwrap_err(),
            Err(e) => e,
        };
        assert_eq!(
            err.code,
            ErrorCode::Cancelled,
            "expected Cancelled for n={n}"
        );
        assert_eq!(
            cfg.eval_calls.load(Ordering::SeqCst),
            0,
            "evaluate() MUST NOT be called after cancellation on n={n}"
        );
    }

    // 2b. Evaluate failure on 4096 unique tuples & update failure on 4097 unique tuples.
    for (n, fail_update, fail_eval) in [(4096_i64, None, true), (4097_i64, Some(2), false)] {
        let cfg = ProbeConfig {
            fail_update_on_call: fail_update,
            fail_update_fatal_resource: false,
            fail_evaluate: fail_eval,
            cancel_on_update_call: None,
            acc_created: Arc::new(AtomicUsize::new(0)),
            update_calls: Arc::new(AtomicUsize::new(0)),
            eval_calls: Arc::new(AtomicUsize::new(0)),
            saw_neg_zero: Arc::new(AtomicBool::new(false)),
            saw_non_canonical_nan: Arc::new(AtomicBool::new(false)),
        };
        let mut rb = UdfRegistry::builder();
        rb.register_aggregate(Arc::new(ProbeUdaf {
            name: "PROBE_FAIL",
            arg_ty: DataType::Int64,
            cfg,
        }))
        .unwrap();
        let db = Database::open(
            ":memory:",
            DatabaseOptions::new()
                .with_num_threads(1)
                .with_udf_registry(Arc::new(rb.build())),
        )
        .unwrap();
        let session = db.session(SessionOptions::new()).unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let vals: Vec<_> = (0..n).map(ScalarValue::Int64).collect();
        session
            .register(
                "t_fail",
                vec![
                    RowVector::new(
                        schema,
                        vec![Vector::from_scalars(&DataType::Int64, &vals).unwrap()],
                    )
                    .unwrap(),
                ],
            )
            .unwrap();
        let plan = PlanEnvelope {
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
                    aggr_exprs: vec![PlanAggExpr::External {
                        func: PlanExternalFunc {
                            namespace: "spark".into(),
                            name: "PROBE_FAIL".into(),
                            version: 1,
                            payload: vec![],
                        },
                        args: vec![ExprId(0)],
                        distinct: true,
                        filter: None,
                        alias: "c".into(),
                    }],
                    grouping_sets: vec![],
                    default_groups: vec![],
                },
            ],
            exprs: vec![ExprNode::Column { index: 0 }],
            scans: vec![ScanBinding::CatalogTable {
                name: "t_fail".into(),
                snapshot_id: None,
            }],
            options: PlanOptions::default(),
        };
        let err = match session.execute_plan(&plan) {
            Ok(mut s) => s.next_batch().unwrap_err(),
            Err(e) => e,
        };
        assert_eq!(err.code, ErrorCode::InvalidSql);
    }

    // 3. P2-4 & Minor 1:
    //    - EXT_SUM(DISTINCT x) FILTER (WHERE EXT_IS_VALID(v)) compiles and executes cleanly!
    //    - Float64 `-0.0` inserted first into DISTINCT set is canonicalized to `+0.0`!
    {
        let f_cfg = ProbeConfig {
            fail_update_on_call: None,
            fail_update_fatal_resource: false,
            fail_evaluate: false,
            cancel_on_update_call: None,
            acc_created: Arc::new(AtomicUsize::new(0)),
            update_calls: Arc::new(AtomicUsize::new(0)),
            eval_calls: Arc::new(AtomicUsize::new(0)),
            saw_neg_zero: Arc::new(AtomicBool::new(false)),
            saw_non_canonical_nan: Arc::new(AtomicBool::new(false)),
        };
        let mut rb = UdfRegistry::builder();
        rb.register_scalar(Arc::new(VariantIsValidUdf)).unwrap();
        rb.register_aggregate(Arc::new(LatchSumUdaf)).unwrap();
        rb.register_aggregate(Arc::new(ProbeUdaf {
            name: "PROBE_F64",
            arg_ty: DataType::Float64,
            cfg: f_cfg.clone(),
        }))
        .unwrap();
        let db = Database::open(
            ":memory:",
            DatabaseOptions::new()
                .with_num_threads(2)
                .with_udf_registry(Arc::new(rb.build())),
        )
        .unwrap();
        let session = db.session(SessionOptions::new()).unwrap();

        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, false),
            Field::new("v", DataType::Variant, true),
            Field::new("f", DataType::Float64, false),
        ]));
        let batch = RowVector::new(
            schema,
            vec![
                Vector::from_scalars(
                    &DataType::Int64,
                    &[
                        ScalarValue::Int64(10),
                        ScalarValue::Int64(10),
                        ScalarValue::Int64(20),
                        ScalarValue::Int64(999),
                    ],
                )
                .unwrap(),
                Vector::from_scalars(
                    &DataType::Variant,
                    &[
                        ScalarValue::Variant(goose_ir::variant::VariantValue::int(1)),
                        ScalarValue::Variant(goose_ir::variant::VariantValue::int(2)),
                        ScalarValue::Variant(goose_ir::variant::VariantValue::int(3)),
                        ScalarValue::Variant(goose_ir::variant::VariantValue::json_null()),
                    ],
                )
                .unwrap(),
                Vector::from_scalars(
                    &DataType::Float64,
                    &[
                        ScalarValue::Float64(-0.0),
                        ScalarValue::Float64(0.0),
                        ScalarValue::Float64(f64::NAN),
                        ScalarValue::Float64(f64::from_bits(0x7ff8_0000_0000_0001)),
                    ],
                )
                .unwrap(),
            ],
        )
        .unwrap();
        session.register("t_filter_float", vec![batch]).unwrap();

        let plan = PlanEnvelope {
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
                        PlanAggExpr::External {
                            func: PlanExternalFunc {
                                namespace: "spark".into(),
                                name: "LATCH_SUM".into(),
                                version: 1,
                                payload: vec![1],
                            },
                            args: vec![ExprId(0)],
                            distinct: true,
                            filter: Some(ExprId(2)),
                            alias: "filtered_dsum".into(),
                        },
                        PlanAggExpr::External {
                            func: PlanExternalFunc {
                                namespace: "spark".into(),
                                name: "PROBE_F64".into(),
                                version: 1,
                                payload: vec![],
                            },
                            args: vec![ExprId(3)],
                            distinct: true,
                            filter: None,
                            alias: "distinct_f64_cnt".into(),
                        },
                    ],
                    grouping_sets: vec![],
                    default_groups: vec![],
                },
            ],
            exprs: vec![
                ExprNode::Column { index: 0 },
                ExprNode::Column { index: 1 },
                ExprNode::ExternalScalar {
                    func: PlanExternalFunc {
                        namespace: "spark".into(),
                        name: "EXT_IS_VALID".into(),
                        version: 1,
                        payload: vec![],
                    },
                    args: vec![ExprId(1)],
                },
                ExprNode::Column { index: 2 },
            ],
            scans: vec![ScanBinding::CatalogTable {
                name: "t_filter_float".into(),
                snapshot_id: None,
            }],
            options: PlanOptions::default(),
        };
        let mut s = session.execute_plan(&plan).unwrap();
        let rows = collect_all_rows(&mut s);
        // 10 (deduped) + 20 = 30 (999 filtered out because Variant::Null -> EXT_IS_VALID=false);
        // distinct_f64_cnt = 2 ({+0.0, NaN}), and UDAF MUST NOT observe `-0.0`!
        assert_eq!(
            rows,
            vec![vec![ScalarValue::Int64(30), ScalarValue::Int64(2)]]
        );
        assert!(
            !f_cfg.saw_neg_zero.load(Ordering::SeqCst),
            "DISTINCT SeenSet must canonicalize -0.0 to +0.0 before passing to UDAF"
        );
    }

    // 4. Round 2 P1-2: Forced disk spill of Float64 DISTINCT external aggregate MUST also
    //    canonicalize `-0.0 -> +0.0` and NaN identically to in-memory execution!
    {
        let mem_cfg = ProbeConfig {
            fail_update_on_call: None,
            fail_update_fatal_resource: false,
            fail_evaluate: false,
            cancel_on_update_call: None,
            acc_created: Arc::new(AtomicUsize::new(0)),
            update_calls: Arc::new(AtomicUsize::new(0)),
            eval_calls: Arc::new(AtomicUsize::new(0)),
            saw_neg_zero: Arc::new(AtomicBool::new(false)),
            saw_non_canonical_nan: Arc::new(AtomicBool::new(false)),
        };
        let spill_cfg = ProbeConfig {
            fail_update_on_call: None,
            fail_update_fatal_resource: false,
            fail_evaluate: false,
            cancel_on_update_call: None,
            acc_created: Arc::new(AtomicUsize::new(0)),
            update_calls: Arc::new(AtomicUsize::new(0)),
            eval_calls: Arc::new(AtomicUsize::new(0)),
            saw_neg_zero: Arc::new(AtomicBool::new(false)),
            saw_non_canonical_nan: Arc::new(AtomicBool::new(false)),
        };
        let dir = tempfile::tempdir().unwrap();
        let pq_path = dir.path().join("float_distinct_spill.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("f", DataType::Float64, false)]));
        // 6000 rows: start with `-0.0` (so a non-canonicalizing SetOperation would pick `-0.0`
        // as representative!), followed by `+0.0`, NaN variants, and 3000 distinct floats to
        // force spill under a 128 KiB pool.
        let mut f_vals = Vec::with_capacity(6004);
        f_vals.push(ScalarValue::Float64(-0.0));
        f_vals.push(ScalarValue::Float64(0.0));
        f_vals.push(ScalarValue::Float64(f64::from_bits(0x7ff8_0000_0000_0001)));
        f_vals.push(ScalarValue::Float64(f64::NAN));
        for i in 1..=3000_i64 {
            f_vals.push(ScalarValue::Float64(i as f64));
            f_vals.push(ScalarValue::Float64(i as f64));
        }
        let batch = RowVector::new(
            schema.clone(),
            vec![Vector::from_scalars(&DataType::Float64, &f_vals).unwrap()],
        )
        .unwrap();
        goose_io::write_parquet_file(&pq_path, &schema, &[batch], 1024).unwrap();
        let loc = pq_path.to_string_lossy().into_owned();

        let run_float_distinct =
            |cfg: ProbeConfig, mem_limit: Option<usize>, scratch: Option<&std::path::Path>| {
                let mut rb = UdfRegistry::builder();
                rb.register_aggregate(Arc::new(ProbeUdaf {
                    name: "PROBE_F64_SPILL",
                    arg_ty: DataType::Float64,
                    cfg,
                }))
                .unwrap();
                let mut db_opts = DatabaseOptions::new()
                    .with_num_threads(2)
                    .with_udf_registry(Arc::new(rb.build()));
                let mut sess_opts = SessionOptions::new().with_num_threads(2);
                if let Some(lim) = mem_limit {
                    db_opts = db_opts.with_memory_limit_bytes(lim);
                    sess_opts = sess_opts.with_memory_limit_bytes(lim);
                }
                if let Some(dir) = scratch {
                    db_opts = db_opts.with_scratch_dir(dir);
                }
                let db = Database::open(":memory:", db_opts).unwrap();
                let session = db.session(sess_opts).unwrap();
                let plan = PlanEnvelope {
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
                            aggr_exprs: vec![PlanAggExpr::External {
                                func: PlanExternalFunc {
                                    namespace: "spark".into(),
                                    name: "PROBE_F64_SPILL".into(),
                                    version: 1,
                                    payload: vec![],
                                },
                                args: vec![ExprId(0)],
                                distinct: true,
                                filter: None,
                                alias: "cnt".into(),
                            }],
                            grouping_sets: vec![],
                            default_groups: vec![],
                        },
                    ],
                    exprs: vec![ExprNode::Column { index: 0 }],
                    scans: vec![ScanBinding::ParquetFiles {
                        locations: vec![loc.clone()],
                    }],
                    options: PlanOptions::default(),
                };
                collect_all_rows(&mut session.execute_plan(&plan).unwrap())
            };

        let scratch_dir = tempfile::tempdir().unwrap();
        let mem_rows = run_float_distinct(mem_cfg.clone(), None, None);
        let spill_rows = run_float_distinct(
            spill_cfg.clone(),
            Some(128 * 1024),
            Some(scratch_dir.path()),
        );
        // 3000 positive floats + 1 canonical zero + 1 canonical NaN = 3002.
        assert_eq!(mem_rows, vec![vec![ScalarValue::Int64(3002)]]);
        assert_eq!(
            spill_rows, mem_rows,
            "forced-spill float DISTINCT count must match in-memory"
        );
        assert!(
            !mem_cfg.saw_neg_zero.load(Ordering::SeqCst),
            "in-memory DISTINCT must canonicalize -0.0"
        );
        assert!(
            !spill_cfg.saw_neg_zero.load(Ordering::SeqCst),
            "forced-spill DISTINCT must canonicalize -0.0 identically to in-memory"
        );
        assert!(
            !mem_cfg.saw_non_canonical_nan.load(Ordering::SeqCst),
            "in-memory DISTINCT must canonicalize NaN bit patterns"
        );
        assert!(
            !spill_cfg.saw_non_canonical_nan.load(Ordering::SeqCst),
            "forced-spill DISTINCT must canonicalize NaN bit patterns identically to in-memory"
        );
    }

    // 5. Round 3 P2-2: Oversized (> 4 MiB) single DISTINCT tuple must reserve 2R (NOT 3R!) during
    //    replay. A 5 MiB Binary tuple retains ~5 MiB in SeenSet + 2R = 10 MiB replay peak (~15 MiB
    //    total), whereas 3R would peak at ~20 MiB -> MUST succeed cleanly under an 18 MiB pool!
    {
        let big_cfg = ProbeConfig {
            fail_update_on_call: None,
            fail_update_fatal_resource: false,
            fail_evaluate: false,
            cancel_on_update_call: None,
            acc_created: Arc::new(AtomicUsize::new(0)),
            update_calls: Arc::new(AtomicUsize::new(0)),
            eval_calls: Arc::new(AtomicUsize::new(0)),
            saw_neg_zero: Arc::new(AtomicBool::new(false)),
            saw_non_canonical_nan: Arc::new(AtomicBool::new(false)),
        };
        let dir = tempfile::tempdir().unwrap();
        let pq_path = dir.path().join("oversized_distinct_tuple.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Binary, false)]));
        let blob = vec![0x42_u8; 5 * 1024 * 1024];
        let batch = RowVector::new(
            schema.clone(),
            vec![
                Vector::from_scalars(
                    &DataType::Binary,
                    &[ScalarValue::Binary(blob.clone()), ScalarValue::Binary(blob)],
                )
                .unwrap(),
            ],
        )
        .unwrap();
        goose_io::write_parquet_file(&pq_path, &schema, &[batch], 1024).unwrap();
        let loc = pq_path.to_string_lossy().into_owned();

        let mut rb = UdfRegistry::builder();
        rb.register_aggregate(Arc::new(ProbeUdaf {
            name: "PROBE_BIG_BIN",
            arg_ty: DataType::Binary,
            cfg: big_cfg,
        }))
        .unwrap();
        let pool_limit = 18 * 1024 * 1024;
        let db = Database::open(
            ":memory:",
            DatabaseOptions::new()
                .with_num_threads(1)
                .with_memory_limit_bytes(pool_limit)
                .with_udf_registry(Arc::new(rb.build())),
        )
        .unwrap();
        let session = db
            .session(
                SessionOptions::new()
                    .with_num_threads(1)
                    .with_memory_limit_bytes(pool_limit),
            )
            .unwrap();
        let plan = PlanEnvelope {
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
                    aggr_exprs: vec![PlanAggExpr::External {
                        func: PlanExternalFunc {
                            namespace: "spark".into(),
                            name: "PROBE_BIG_BIN".into(),
                            version: 1,
                            payload: vec![],
                        },
                        args: vec![ExprId(0)],
                        distinct: true,
                        filter: None,
                        alias: "cnt".into(),
                    }],
                    grouping_sets: vec![],
                    default_groups: vec![],
                },
            ],
            exprs: vec![ExprNode::Column { index: 0 }],
            scans: vec![ScanBinding::ParquetFiles {
                locations: vec![loc],
            }],
            options: PlanOptions::default(),
        };
        let rows = collect_all_rows(&mut session.execute_plan(&plan).unwrap());
        assert_eq!(
            rows,
            vec![vec![ScalarValue::Int64(1)]],
            "5 MiB oversized DISTINCT tuple must succeed under 18 MiB pool (2R, not 3R)"
        );
    }
}

#[test]
fn embedded_plan_ir_inline_arrow_enforces_session_memory_limit_before_allocation() {
    use arrow_array::RecordBatch;
    use arrow_array::builder::BinaryViewBuilder as ArrowBinaryViewBuilder;
    use arrow_ipc::writer::StreamWriter;
    use arrow_schema::{DataType as A, Field as ArrowField, Schema as ArrowSchema};
    use goose_io::arrow_ffi::{
        ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, VARIANT_BIN_EXTENSION_METADATA_V1,
        VARIANT_BIN_EXTENSION_NAME,
    };
    use goose_ir::variant::VariantValue;
    use std::collections::HashMap;

    // 64 BinaryView entries sharing one 1 KiB Variant payload -> ~2 KiB on wire, ~64 KiB expanded.
    let payload = VariantValue::binary(&vec![0xcd; 1024]).unwrap();
    let payload_bytes = payload.as_bytes();
    let mut bv = ArrowBinaryViewBuilder::with_capacity(64);
    let block = bv.append_block(payload_bytes.to_vec().into());
    for _ in 0..64 {
        bv.try_append_view(block, 0, payload_bytes.len() as u32)
            .unwrap();
    }
    let arr: Arc<dyn arrow_array::Array> = Arc::new(bv.finish());
    let meta = HashMap::from([
        (
            ARROW_EXTENSION_NAME_KEY.to_owned(),
            VARIANT_BIN_EXTENSION_NAME.to_owned(),
        ),
        (
            ARROW_EXTENSION_METADATA_KEY.to_owned(),
            VARIANT_BIN_EXTENSION_METADATA_V1.to_owned(),
        ),
    ]);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("v", A::BinaryView, true).with_metadata(meta),
    ]));
    let rb = RecordBatch::try_new(schema.clone(), vec![arr]).unwrap();
    let mut ipc_bytes = Vec::new();
    let mut w = StreamWriter::try_new(&mut ipc_bytes, &schema).unwrap();
    w.write(&rb).unwrap();
    w.finish().unwrap();
    assert!(ipc_bytes.len() < 8 * 1024);

    let db = Database::open(":memory:", DatabaseOptions::new()).unwrap();
    let session = db
        .session(SessionOptions::new().with_memory_limit_bytes(16 * 1024))
        .unwrap();
    let plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: None,
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::InlineArrow {
            arrow_ipc: ipc_bytes,
        }],
        options: PlanOptions::default(),
    };
    let err = match session.execute_plan(&plan) {
        Ok(_) => panic!("InlineArrow exceeding session memory limit must fail before allocating"),
        Err(e) => e,
    };
    assert!(
        err.message
            .contains("materialized batch exceeds byte limit")
            || err.message.contains("exceeds"),
        "expected pre-allocation byte budget error, got {err:?}"
    );

    // Also verify public `session.import_arrow_stream` (C Stream, outside any eval_memory scope)
    // rejects a 64 KiB Variant batch under a 16 KiB session memory limit BEFORE allocating!
    let big_v = VariantValue::binary(&vec![0xef; 1024]).unwrap();
    let v_schema = Schema::new(vec![Field::new("v", DataType::Variant, true)]);
    let v_batch = RowVector::new(
        Arc::new(v_schema.clone()),
        vec![
            Vector::from_scalars(&DataType::Variant, &vec![ScalarValue::Variant(big_v); 64])
                .unwrap(),
        ],
    )
    .unwrap();
    let c_stream = goose_io::arrow_ffi::export_arrow_stream_with_options(
        v_schema,
        vec![v_batch],
        goose_io::VariantWireFormat::Binary,
    );
    // SAFETY: `c_stream` was just exported by `export_arrow_stream_with_options`.
    let c_err = unsafe { session.import_arrow_stream("too_big", c_stream) }.unwrap_err();
    assert_eq!(
        c_err.code,
        ErrorCode::MemoryLimitExceeded,
        "public import_arrow_stream must fail with MemoryLimitExceeded before allocating, got {c_err:?}"
    );
    assert!(
        c_err
            .message
            .contains("Arrow C Stream batch requires at least"),
        "expected pre-allocation budget error message, got {c_err:?}"
    );
}
