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

use asyncband::shutdown as async_shutdown;
use goose_control::ControlPlane;
use goose_control::ControlPlaneConfig;
use goose_control::HttpControlServer;
use goose_control::RoutingMode;
use goose_control::http_request;
use goose_distributed::WorkerNode;
use goose_exec::ExecutionConfig;
use goose_exec::udf::*;
use goose_io::arrow_ipc::decode_batches_from_arrow_ipc;
use goose_io::arrow_ipc::encode_batches_to_arrow_ipc;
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
use serde_json::Value;
use serde_json::json;

struct RaiseOnNegativeUdf;

impl ScalarUdf for RaiseOnNegativeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new("spark", "CHECK_NON_NEG", 1)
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
            Arc::new(RaiseOnNegativeBound),
        ))
    }
}

struct RaiseOnNegativeBound;
impl BoundUdf for RaiseOnNegativeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(RaiseOnNegativeState))
    }
}

struct RaiseOnNegativeState;
impl UdfState for RaiseOnNegativeState {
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
            if v < 0 {
                return Err(UdfValueError::Structured {
                    code: ErrorCode::UserError,
                    message: format!("negative value {v}"),
                    detail: UserErrorDetail {
                        error_class: "NEGATIVE_VALUE_ERROR".into(),
                        sqlstate: Some("22023".into()),
                        exception_kind: Some("SparkIllegalArgumentException".into()),
                        parameters: vec![("input".into(), v.to_string())],
                    },
                }
                .into());
            }
            out.push(ScalarValue::Int64(v * 10));
        }
        Vector::from_scalars(&DataType::Int64, &out)
            .map_err(|e| UdfFatalError::ContractViolation(e.to_string()).into())
    }
}

fn build_udf_registry() -> Arc<UdfRegistry> {
    let mut builder = UdfRegistry::builder();
    builder
        .register_scalar(Arc::new(RaiseOnNegativeUdf))
        .unwrap();
    builder
        .register_scalar(Arc::new(DistCheckedDivUdf))
        .unwrap();
    builder
        .register_aggregate(Arc::new(DistLatchSumUdaf))
        .unwrap();
    Arc::new(builder.build())
}

struct DistCheckedDivUdf;

impl ScalarUdf for DistCheckedDivUdf {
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
            Arc::new(DistCheckedDivBound),
        ))
    }
}

struct DistCheckedDivBound;
impl BoundUdf for DistCheckedDivBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(DistCheckedDivState))
    }
}

struct DistCheckedDivState;
impl UdfState for DistCheckedDivState {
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
                    message: "[DIVIDE_BY_ZERO] Division by zero in distributed join residual"
                        .into(),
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

struct DistLatchSumUdaf;

impl AggregateUdf for DistLatchSumUdaf {
    fn id(&self) -> FunctionId {
        FunctionId::new("spark", "DIST_LATCH_SUM", 1)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() == 1
            && matches!(req.argument_types[0], DataType::Int64 | DataType::Null)
        {
            Ok(ResolvedSignature {
                argument_types: vec![DataType::Int64],
            })
        } else {
            Err(UdfValueError::InvalidCast("expected (Int64)".into()).into())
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
                        name: "overflowed".into(),
                        data_type: DataType::Boolean,
                        nullable: false,
                    },
                ],
                bytes_per_group: 64,
            },
            Arc::new(DistLatchSumBound {
                strict: payload[0] == 1,
            }),
        ))
    }
}

struct DistLatchSumBound {
    strict: bool,
}

impl BoundAggregate for DistLatchSumBound {
    fn create_accumulator(&self) -> Box<dyn GroupsAccumulator> {
        Box::new(DistLatchSumAcc {
            strict: self.strict,
            sums: Vec::new(),
            has_val: Vec::new(),
            overflowed: Vec::new(),
        })
    }
}

struct DistLatchSumAcc {
    strict: bool,
    sums: Vec<i64>,
    has_val: Vec<bool>,
    overflowed: Vec<bool>,
}

impl GroupsAccumulator for DistLatchSumAcc {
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
        let s: Vec<_> = self.sums.iter().copied().map(ScalarValue::Int64).collect();
        let hv: Vec<_> = self
            .has_val
            .iter()
            .copied()
            .map(ScalarValue::Boolean)
            .collect();
        let ov: Vec<_> = self
            .overflowed
            .iter()
            .copied()
            .map(ScalarValue::Boolean)
            .collect();
        Ok(vec![
            Vector::from_scalars(&DataType::Int64, &s)
                .map_err(|e| UdfFatalError::ContractViolation(e.to_string()))?,
            Vector::from_scalars(&DataType::Boolean, &hv)
                .map_err(|e| UdfFatalError::ContractViolation(e.to_string()))?,
            Vector::from_scalars(&DataType::Boolean, &ov)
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
                        message: "DIST_LATCH_SUM overflow".into(),
                        detail: UserErrorDetail {
                            error_class: "ARITHMETIC_OVERFLOW".into(),
                            sqlstate: Some("22003".into()),
                            exception_kind: Some("SparkArithmeticException".into()),
                            parameters: vec![("op".into(), "DIST_LATCH_SUM".into())],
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
}

struct ServerGuard {
    url: String,
    shutdown: async_shutdown::Shutdown,
    handle: Option<tokio::task::JoinHandle<exn::Result<(), goose_control::ControlError>>>,
}

impl ServerGuard {
    async fn start(control: ControlPlane) -> Self {
        let server = HttpControlServer::bind("127.0.0.1:0", control)
            .await
            .unwrap();
        let url = format!("http://{}", server.local_addr());
        let (shutdown, guard) = async_shutdown::new();
        let handle = tokio::spawn(server.serve(guard.watch()));
        Self {
            url,
            shutdown,
            handle: Some(handle),
        }
    }

    async fn stop(mut self) {
        self.shutdown.request_shutdown();
        if let Some(handle) = self.handle.take() {
            handle.await.unwrap().unwrap();
        }
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        self.shutdown.request_shutdown();
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn http_plan_arrow_ipc_user_error_and_catalog_describe() {
    let registry = build_udf_registry();
    let control = ControlPlane::new(ControlPlaneConfig {
        num_threads: 2,
        udf_registry: registry,
        ..Default::default()
    });

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("label", DataType::Utf8, true),
    ]));
    let batch = RowVector::new(
        schema.clone(),
        vec![
            Vector::from_scalars(
                &DataType::Int64,
                &[ScalarValue::Int64(1), ScalarValue::Int64(2)],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Utf8,
                &[
                    ScalarValue::Utf8("one".into()),
                    ScalarValue::Null(DataType::Utf8),
                ],
            )
            .unwrap(),
        ],
    )
    .unwrap();
    control
        .catalog
        .register_memory("metrics", (*schema).clone(), vec![batch]);

    let server = ServerGuard::start(control).await;
    let base = &server.url;

    // 1. POST /api/v1/catalog/describe returns authoritative schema JSON without SQL.
    let desc_body = serde_json::to_vec(&json!({ "table": "metrics" })).unwrap();
    let desc_resp = http_request(
        "POST",
        &format!("{base}/api/v1/catalog/describe"),
        Some(&desc_body),
        &[("Content-Type", "application/json")],
    )
    .await
    .unwrap();
    assert_eq!(desc_resp.status, 200);
    let desc_json: Value = serde_json::from_slice(&desc_resp.body).unwrap();
    assert_eq!(desc_json["table"], "metrics");
    assert_eq!(desc_json["fields"][0]["name"], "id");
    assert_eq!(desc_json["fields"][0]["data_type"]["type"], "int64");
    assert_eq!(desc_json["fields"][0]["nullable"], false);
    assert_eq!(desc_json["fields"][1]["name"], "label");
    assert_eq!(desc_json["fields"][1]["data_type"]["type"], "utf8");
    assert_eq!(desc_json["fields"][1]["nullable"], true);

    // Unknown table returns 404.
    let missing_body = serde_json::to_vec(&json!({ "table": "no_such_table" })).unwrap();
    let missing_resp = http_request(
        "POST",
        &format!("{base}/api/v1/catalog/describe"),
        Some(&missing_body),
        &[("Content-Type", "application/json")],
    )
    .await
    .unwrap();
    assert_eq!(missing_resp.status, 404);

    // 2. POST /api/v1/plan returning direct Arrow IPC stream.
    let plan = PlanEnvelope {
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
                    alias: "scaled".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECK_NON_NEG".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(0)],
            },
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "metrics".into(),
            snapshot_id: None,
        }],
        options: PlanOptions::default(),
    };
    let req_body = serde_json::to_vec(&json!({ "plan": plan, "timeout_ms": 5000 })).unwrap();
    let arrow_resp = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&req_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/vnd.apache.arrow.stream"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(arrow_resp.status, 200);
    let (arrow_schema, batches) =
        decode_batches_from_arrow_ipc(std::io::Cursor::new(&arrow_resp.body)).unwrap();
    assert_eq!(arrow_schema.field(0).name, "scaled");
    let vals: Vec<ScalarValue> = batches
        .into_iter()
        .flat_map(|b| {
            let b = b.into_compact();
            (0..b.num_rows)
                .map(|r| b.columns[0].get_scalar(r))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(vals, vec![ScalarValue::Int64(10), ScalarValue::Int64(20)]);

    // 2b. POST /api/v1/plan in job mode (default JSON) -> GET /api/v1/jobs/{id}/results as Arrow IPC.
    let job_req_body = serde_json::to_vec(&json!({ "plan": plan, "wait_ms": 5000 })).unwrap();
    let job_resp = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&job_req_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/json"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(job_resp.status, 200);
    let job_json: Value = serde_json::from_slice(&job_resp.body).unwrap();
    assert_eq!(job_json["state"], "SUCCEEDED");
    let job_id = job_json["job_id"].as_str().unwrap();
    let job_arrow = http_request(
        "GET",
        &format!("{base}/api/v1/jobs/{job_id}/results"),
        None,
        &[("Accept", "application/vnd.apache.arrow.stream")],
    )
    .await
    .unwrap();
    assert_eq!(job_arrow.status, 200);
    let (_, job_batches) =
        decode_batches_from_arrow_ipc(std::io::Cursor::new(&job_arrow.body)).unwrap();
    let job_vals: Vec<ScalarValue> = job_batches
        .into_iter()
        .flat_map(|b| {
            let b = b.into_compact();
            (0..b.num_rows)
                .map(|r| b.columns[0].get_scalar(r))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(
        job_vals,
        vec![ScalarValue::Int64(10), ScalarValue::Int64(20)]
    );

    // 3. POST /api/v1/plan with failing UDF returns HTTP 400 + structured user_error JSON!
    let err_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "x".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(-5)]],
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![ProjectItem {
                    expr: ExprId(1),
                    alias: "scaled".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECK_NON_NEG".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(0)],
            },
        ],
        scans: vec![],
        options: PlanOptions::default(),
    };
    let err_body = serde_json::to_vec(&json!({ "plan": err_plan, "wait_ms": 5000 })).unwrap();
    let err_resp = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&err_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/vnd.apache.arrow.stream"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(err_resp.status, 400);
    let err_json: Value = serde_json::from_slice(&err_resp.body).unwrap();
    assert_eq!(err_json["error"]["code"], "user_error");
    let user_err = &err_json["error"]["detail"]["user_error"];
    assert_eq!(user_err["error_class"], "NEGATIVE_VALUE_ERROR");
    assert_eq!(user_err["sqlstate"], "22023");
    assert_eq!(user_err["exception_kind"], "SparkIllegalArgumentException");
    assert_eq!(user_err["parameters"]["input"], "-5");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn distributed_multi_worker_plan_execution_and_user_error_propagation() {
    let registry = build_udf_registry();
    let mut cfg = ControlPlaneConfig {
        num_threads: 2,
        mode: "coordinator".into(),
        // Force distributed scale-out even on tiny range scans.
        scale_out_threshold_bytes: 1,
        udf_registry: Arc::clone(&registry),
        ..Default::default()
    };
    cfg.allow_local_paths = true;
    let control = ControlPlane::new(cfg);

    // Start 2 real in-process TCP WorkerNodes sharing the startup UDF registry.
    let make_worker = || {
        let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
        wcfg.udf_registry = Arc::clone(&registry);
        WorkerNode::start_with_storage("127.0.0.1:0", wcfg, goose_lakehouse::io_storage_provider())
            .unwrap()
    };
    let w1 = make_worker();
    let w2 = make_worker();
    control
        .register_worker("w1".into(), w1.addr(), None, 2)
        .unwrap();
    control
        .register_worker("w2".into(), w2.addr(), None, 2)
        .unwrap();

    // 1. Distributed Range -> Filter -> Project(UDF) succeeds across workers.
    let ok_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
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
                    expr: ExprId(4),
                    alias: "scaled".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Literal {
                value: PlanLiteral::Int64(10),
            },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Lt,
                right: ExprId(1),
            },
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECK_NON_NEG".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(3)],
            },
        ],
        scans: vec![ScanBinding::Range {
            start: 0,
            end: 1000,
            step: 1,
        }],
        options: PlanOptions::default(),
    };
    let resp = control.execute_plan(&ok_plan, None).unwrap();
    assert_eq!(resp.routing_mode, RoutingMode::DistributedCluster);
    assert_eq!(resp.total_rows, 10);

    // 2. Distributed Range(-5..1000) -> Project(CHECK_NON_NEG) fails on a remote worker and
    //    propagates ErrorCode::UserError + UserErrorDetail losslessly over RPC v5/XAR6!
    let fail_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![ProjectItem {
                    expr: ExprId(1),
                    alias: "scaled".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECK_NON_NEG".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(0)],
            },
        ],
        scans: vec![ScanBinding::Range {
            start: -5,
            end: 1000,
            step: 1,
        }],
        options: PlanOptions::default(),
    };
    let err = control.execute_plan(&fail_plan, None).unwrap_err();
    assert_eq!(err.code, ErrorCode::UserError);
    let user_err = err
        .error_report()
        .user_error
        .expect("distributed worker user_error must survive RPC");
    assert_eq!(user_err.error_class, "NEGATIVE_VALUE_ERROR");
    assert_eq!(user_err.sqlstate.as_deref(), Some("22023"));
    assert_eq!(
        user_err.exception_kind.as_deref(),
        Some("SparkIllegalArgumentException")
    );

    drop(w1);
    drop(w2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn distributed_and_http_udaf_aggregate_parquet_user_error_and_deep_plan() {
    let registry = build_udf_registry();
    let mut cfg = ControlPlaneConfig {
        num_threads: 2,
        mode: "coordinator".into(),
        scale_out_threshold_bytes: 1,
        udf_registry: Arc::clone(&registry),
        ..Default::default()
    };
    cfg.allow_local_paths = true;
    let control = ControlPlane::new(cfg);

    let make_worker = |reg: Arc<UdfRegistry>| {
        let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
        wcfg.udf_registry = reg;
        WorkerNode::start_with_storage("127.0.0.1:0", wcfg, goose_lakehouse::io_storage_provider())
            .unwrap()
    };
    let w1 = make_worker(Arc::clone(&registry));
    let w2 = make_worker(Arc::clone(&registry));
    control
        .register_worker("w1".into(), w1.addr(), None, 2)
        .unwrap();
    control
        .register_worker("w2".into(), w2.addr(), None, 2)
        .unwrap();

    // Write 2 Parquet files so distributed workers execute Partial -> Exchange -> Final UDAF.
    let tmp = tempfile::tempdir().unwrap();
    let pq_schema = Arc::new(Schema::new(vec![
        Field::new("ignored", DataType::Int64, false),
        Field::new("grp", DataType::Int64, false),
        Field::new("amt", DataType::Int64, false),
    ]));
    let write_part = |name: &str, rows: &[(i64, i64, i64)]| -> String {
        let path = tmp.path().join(name);
        let c0: Vec<_> = rows.iter().map(|r| ScalarValue::Int64(r.0)).collect();
        let c1: Vec<_> = rows.iter().map(|r| ScalarValue::Int64(r.1)).collect();
        let c2: Vec<_> = rows.iter().map(|r| ScalarValue::Int64(r.2)).collect();
        let batch = RowVector::new(
            pq_schema.clone(),
            vec![
                Vector::from_scalars(&DataType::Int64, &c0).unwrap(),
                Vector::from_scalars(&DataType::Int64, &c1).unwrap(),
                Vector::from_scalars(&DataType::Int64, &c2).unwrap(),
            ],
        )
        .unwrap();
        goose_io::write_parquet_file(&path, &pq_schema, &[batch], 1024).unwrap();
        path.to_string_lossy().into_owned()
    };

    let p1 = write_part("part0.parquet", &[(0, 1, 100), (0, 2, 50), (0, 3, 7)]);
    let p2 = write_part("part1.parquet", &[(0, 1, 250), (0, 2, 75), (0, 3, 3)]);

    // 1. Distributed 2-worker multi-file Parquet scan + projection + Partial->Exchange->Final UDAF.
    let dist_agg_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: Some(vec![1, 2]),
                expected_schema: Some(vec![
                    PlanField {
                        name: "grp".into(),
                        data_type: PlanType::Int64,
                        nullable: true,
                    },
                    PlanField {
                        name: "amt".into(),
                        data_type: PlanType::Int64,
                        nullable: true,
                    },
                ]),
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
                    PlanAggExpr::External {
                        func: PlanExternalFunc {
                            namespace: "spark".into(),
                            name: "DIST_LATCH_SUM".into(),
                            version: 1,
                            payload: vec![1],
                        },
                        args: vec![ExprId(1)],
                        distinct: false,
                        filter: None,
                        alias: "total".into(),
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
        exprs: vec![ExprNode::Column { index: 0 }, ExprNode::Column { index: 1 }],
        scans: vec![ScanBinding::ParquetFiles {
            locations: vec![p1, p2],
        }],
        options: PlanOptions::default(),
    };
    let resp = control.execute_plan(&dist_agg_plan, None).unwrap();
    assert_eq!(resp.routing_mode, RoutingMode::DistributedCluster);
    assert_eq!(resp.total_rows, 3);
    let rows: Vec<(ScalarValue, ScalarValue, ScalarValue)> = resp
        .batches
        .into_iter()
        .flat_map(|b| {
            let b = b.into_compact();
            (0..b.num_rows)
                .map(|r| {
                    (
                        b.columns[0].get_scalar(r),
                        b.columns[1].get_scalar(r),
                        b.columns[2].get_scalar(r),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            (
                ScalarValue::Int64(1),
                ScalarValue::Int64(2),
                ScalarValue::Int64(350)
            ),
            (
                ScalarValue::Int64(2),
                ScalarValue::Int64(2),
                ScalarValue::Int64(125)
            ),
            (
                ScalarValue::Int64(3),
                ScalarValue::Int64(2),
                ScalarValue::Int64(10)
            ),
        ]
    );

    // 2. Distributed UDAF overflow in Final evaluate() propagates structured UserErrorDetail
    //    both directly via ControlPlane and over HTTP POST /api/v1/plan!
    let ov1 = write_part("ov0.parquet", &[(0, 1, i64::MAX), (0, 2, 10)]);
    let ov2 = write_part("ov1.parquet", &[(0, 1, 5), (0, 2, 20)]);
    let mut overflow_plan = dist_agg_plan.clone();
    overflow_plan.scans = vec![ScanBinding::ParquetFiles {
        locations: vec![ov1, ov2],
    }];

    let err = control.execute_plan(&overflow_plan, None).unwrap_err();
    assert_eq!(err.code, ErrorCode::Overflow);
    let detail = err
        .error_report()
        .user_error
        .expect("distributed UDAF evaluate() overflow must preserve UserErrorDetail");
    assert_eq!(detail.error_class, "ARITHMETIC_OVERFLOW");
    assert_eq!(detail.sqlstate.as_deref(), Some("22003"));

    // Verify HTTP POST /api/v1/plan serves both the distributed UDAF success and structured error!
    let server = ServerGuard::start(control.clone()).await;
    let base = &server.url;

    let ok_body = serde_json::to_vec(&json!({ "plan": dist_agg_plan, "wait_ms": 5000 })).unwrap();
    let ok_http = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&ok_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/vnd.apache.arrow.stream"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(ok_http.status, 200);
    let (_, http_batches) =
        decode_batches_from_arrow_ipc(std::io::Cursor::new(&ok_http.body)).unwrap();
    let total_rows: usize = http_batches.iter().map(|b| b.num_rows).sum();
    assert_eq!(total_rows, 3);

    let err_body = serde_json::to_vec(&json!({ "plan": overflow_plan, "wait_ms": 5000 })).unwrap();
    let err_http = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&err_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/vnd.apache.arrow.stream"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(err_http.status, 400);
    let err_json: Value = serde_json::from_slice(&err_http.body).unwrap();
    assert_eq!(err_json["error"]["code"], "overflow");
    assert_eq!(
        err_json["error"]["detail"]["user_error"]["error_class"],
        "ARITHMETIC_OVERFLOW"
    );

    // 3. Deep linear chain of 210 Project nodes with ExternalScalar runs across 2 workers!
    let mut nodes = vec![
        PlanNode::TableScan {
            scan_id: 0,
            projection: None,
            expected_schema: None,
        },
        PlanNode::Filter {
            input: NodeId(0),
            predicate: ExprId(2),
        },
    ];
    let mut exprs = vec![
        ExprNode::Column { index: 0 },
        ExprNode::Literal {
            value: PlanLiteral::Int64(5),
        },
        ExprNode::Binary {
            left: ExprId(0),
            op: PlanBinaryOp::Lt,
            right: ExprId(1),
        },
    ];
    for step in 0..210u32 {
        let col_id = ExprId(exprs.len() as u32);
        exprs.push(ExprNode::Column { index: 0 });
        let lit_zero = ExprId(exprs.len() as u32);
        exprs.push(ExprNode::Literal {
            value: PlanLiteral::Int64(0),
        });
        let zeroed = ExprId(exprs.len() as u32);
        exprs.push(ExprNode::Binary {
            left: col_id,
            op: PlanBinaryOp::Mul,
            right: lit_zero,
        });
        let udf_id = ExprId(exprs.len() as u32);
        exprs.push(ExprNode::ExternalScalar {
            func: PlanExternalFunc {
                namespace: "spark".into(),
                name: "CHECK_NON_NEG".into(),
                version: 1,
                payload: vec![],
            },
            args: vec![zeroed],
        });
        nodes.push(PlanNode::Project {
            input: NodeId(1 + step),
            items: vec![ProjectItem {
                expr: udf_id,
                alias: "x".into(),
            }],
        });
    }
    let deep_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(211),
        nodes,
        exprs,
        scans: vec![ScanBinding::Range {
            start: 0,
            end: 1000,
            step: 1,
        }],
        options: PlanOptions::default(),
    };
    let deep_resp = control.execute_plan(&deep_plan, None).unwrap();
    assert_eq!(deep_resp.routing_mode, RoutingMode::DistributedCluster);
    assert_eq!(deep_resp.total_rows, 5);

    server.stop().await;
    drop(w1);
    drop(w2);

    // 4. Worker missing required UDAF is rejected cleanly at OpenJob handshake with Conflict.
    let mut bad_cfg = ControlPlaneConfig {
        num_threads: 2,
        mode: "coordinator".into(),
        scale_out_threshold_bytes: 1,
        udf_registry: Arc::clone(&registry),
        ..Default::default()
    };
    bad_cfg.allow_local_paths = true;
    let bad_control = ControlPlane::new(bad_cfg);
    let empty_worker = make_worker(Arc::new(UdfRegistry::default()));
    bad_control
        .register_worker("empty-w".into(), empty_worker.addr(), None, 2)
        .unwrap();
    let mismatch_err = bad_control.execute_plan(&dist_agg_plan, None).unwrap_err();
    assert_eq!(mismatch_err.code, ErrorCode::Conflict);
    drop(empty_worker);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn distributed_two_worker_joins_inline_arrow_and_external_residual() {
    let registry = build_udf_registry();
    let mut cfg = ControlPlaneConfig {
        num_threads: 2,
        mode: "coordinator".into(),
        scale_out_threshold_bytes: 1,
        udf_registry: Arc::clone(&registry),
        ..Default::default()
    };
    cfg.allow_local_paths = true;
    let control = ControlPlane::new(cfg);

    let make_worker = |reg: Arc<UdfRegistry>| {
        let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
        wcfg.udf_registry = reg;
        WorkerNode::start_with_storage("127.0.0.1:0", wcfg, goose_lakehouse::io_storage_provider())
            .unwrap()
    };
    let w1 = make_worker(Arc::clone(&registry));
    let w2 = make_worker(Arc::clone(&registry));
    control
        .register_worker("w1".into(), w1.addr(), None, 2)
        .unwrap();
    control
        .register_worker("w2".into(), w2.addr(), None, 2)
        .unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let write_pair_parquet = |name: &str, col0: &str, col1: &str, rows: &[(i64, i64)]| -> String {
        let path = tmp.path().join(name);
        let schema = Arc::new(Schema::new(vec![
            Field::new(col0, DataType::Int64, false),
            Field::new(col1, DataType::Int64, false),
        ]));
        let c0: Vec<_> = rows.iter().map(|r| ScalarValue::Int64(r.0)).collect();
        let c1: Vec<_> = rows.iter().map(|r| ScalarValue::Int64(r.1)).collect();
        let batch = RowVector::new(
            schema.clone(),
            vec![
                Vector::from_scalars(&DataType::Int64, &c0).unwrap(),
                Vector::from_scalars(&DataType::Int64, &c1).unwrap(),
            ],
        )
        .unwrap();
        goose_io::write_parquet_file(&path, &schema, &[batch], 1024).unwrap();
        path.to_string_lossy().into_owned()
    };

    let collect_rows = |batches: Vec<RowVector>| -> Vec<Vec<ScalarValue>> {
        batches
            .into_iter()
            .flat_map(|b| {
                let b = b.into_compact();
                (0..b.num_rows)
                    .map(|r| {
                        (0..b.columns.len())
                            .map(|c| b.columns[c].get_scalar(r))
                            .collect()
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    };

    let l0 = write_pair_parquet("l0.parquet", "lk", "la", &[(1, 10), (2, 20)]);
    let l1 = write_pair_parquet("l1.parquet", "lk", "la", &[(2, 40), (3, 30)]);
    let r0 = write_pair_parquet("r0.parquet", "rk", "rb", &[(2, 5), (3, 30)]);
    let r1 = write_pair_parquet("r1.parquet", "rk", "rb", &[(3, 10), (9, 0)]);

    let i64v = ScalarValue::Int64;
    let null64 = ScalarValue::Null(DataType::Int64);

    // 1. Multi-file Parquet INNER & LEFT JOIN + Aggregate (DIST_LATCH_SUM UDAF) across 2 workers.
    for (kind, expected) in [
        (
            PlanJoinKind::Inner,
            vec![
                vec![i64v(2), i64v(2), i64v(10)],
                vec![i64v(3), i64v(2), i64v(40)],
            ],
        ),
        (
            PlanJoinKind::Left,
            vec![
                vec![i64v(1), i64v(1), null64.clone()],
                vec![i64v(2), i64v(2), i64v(10)],
                vec![i64v(3), i64v(2), i64v(40)],
            ],
        ),
    ] {
        let join_agg_plan = PlanEnvelope {
            protocol_version: PLAN_PROTOCOL_VERSION,
            root: NodeId(4),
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
                    condition: Some(ExprId(2)),
                },
                PlanNode::Aggregate {
                    input: NodeId(2),
                    group_exprs: vec![PlanGroupExpr {
                        expr: ExprId(0),
                        alias: "lk".into(),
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
                        PlanAggExpr::External {
                            func: PlanExternalFunc {
                                namespace: "spark".into(),
                                name: "DIST_LATCH_SUM".into(),
                                version: 1,
                                payload: vec![1],
                            },
                            args: vec![ExprId(3)],
                            distinct: false,
                            filter: None,
                            alias: "sum_rb".into(),
                        },
                    ],
                    grouping_sets: vec![],
                    default_groups: vec![],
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
                ExprNode::Column { index: 3 },
            ],
            scans: vec![
                ScanBinding::ParquetFiles {
                    locations: vec![l0.clone(), l1.clone()],
                },
                ScanBinding::ParquetFiles {
                    locations: vec![r0.clone(), r1.clone()],
                },
            ],
            options: PlanOptions::default(),
        };
        let resp = control.execute_plan(&join_agg_plan, None).unwrap();
        assert_eq!(resp.routing_mode, RoutingMode::DistributedCluster);
        assert_eq!(collect_rows(resp.batches), expected, "kind={kind:?}");
    }

    // 2. InlineArrow joined with multi-file ParquetFiles across 2 workers.
    let inline_schema = Arc::new(Schema::new(vec![
        Field::new("ik", DataType::Int64, false),
        Field::new("iv", DataType::Int64, false),
    ]));
    let inline_batch = RowVector::new(
        inline_schema.clone(),
        vec![
            Vector::from_scalars(&DataType::Int64, &[i64v(1), i64v(2)]).unwrap(),
            Vector::from_scalars(&DataType::Int64, &[i64v(100), i64v(200)]).unwrap(),
        ],
    )
    .unwrap();
    let inline_ipc = encode_batches_to_arrow_ipc(&inline_schema, &[inline_batch]).unwrap();

    let inline_join_plan = PlanEnvelope {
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
                kind: PlanJoinKind::Inner,
                condition: Some(ExprId(2)),
            },
            PlanNode::Sort {
                input: NodeId(2),
                exprs: vec![
                    PlanSortExpr {
                        expr: ExprId(0),
                        asc: true,
                        nulls_first: false,
                    },
                    PlanSortExpr {
                        expr: ExprId(3),
                        asc: true,
                        nulls_first: false,
                    },
                ],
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
            ExprNode::Column { index: 3 },
        ],
        scans: vec![
            ScanBinding::InlineArrow {
                arrow_ipc: inline_ipc,
            },
            ScanBinding::ParquetFiles {
                locations: vec![l0.clone(), l1.clone()],
            },
        ],
        options: PlanOptions::default(),
    };
    let inline_resp = control.execute_plan(&inline_join_plan, None).unwrap();
    assert_eq!(inline_resp.routing_mode, RoutingMode::DistributedCluster);
    assert_eq!(
        collect_rows(inline_resp.batches),
        vec![
            vec![i64v(1), i64v(100), i64v(1), i64v(10)],
            vec![i64v(2), i64v(200), i64v(2), i64v(20)],
            vec![i64v(2), i64v(200), i64v(2), i64v(40)],
        ]
    );

    // 3. Multi-sided ExternalScalar residual filter on 2-worker distributed HashJoin:
    //    `LEFT JOIN ... ON l.lk = r.rk AND spark.CHECKED_DIV(l.la, r.rb) > 1`
    //    - k=1 is unmatched (while right has unmatched (9, 0)): emits NULL-padded right, no error!
    //    - k=2 has (20/5=4 > 1) and (40/5=8 > 1): both emit matches!
    //    - k=3 has (30/30=1 not > 1) and (30/10=3 > 1): emits (3, 30, 3, 10)!
    let make_dist_residual_plan = |right_files: Vec<String>| PlanEnvelope {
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
                kind: PlanJoinKind::Left,
                condition: Some(ExprId(8)),
            },
            PlanNode::Sort {
                input: NodeId(2),
                exprs: vec![
                    PlanSortExpr {
                        expr: ExprId(0),
                        asc: true,
                        nulls_first: false,
                    },
                    PlanSortExpr {
                        expr: ExprId(3),
                        asc: true,
                        nulls_first: false,
                    },
                ],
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
        scans: vec![
            ScanBinding::ParquetFiles {
                locations: vec![l0.clone(), l1.clone()],
            },
            ScanBinding::ParquetFiles {
                locations: right_files,
            },
        ],
        options: PlanOptions::default(),
    };

    let ok_res_plan = make_dist_residual_plan(vec![r0.clone(), r1.clone()]);
    let ok_res = control.execute_plan(&ok_res_plan, None).unwrap();
    assert_eq!(ok_res.routing_mode, RoutingMode::DistributedCluster);
    assert_eq!(
        collect_rows(ok_res.batches),
        vec![
            vec![i64v(1), i64v(10), null64.clone(), null64.clone()],
            vec![i64v(2), i64v(20), i64v(2), i64v(5)],
            vec![i64v(2), i64v(40), i64v(2), i64v(5)],
            vec![i64v(3), i64v(30), i64v(3), i64v(10)],
        ]
    );

    // Matched pair with rb == 0 fails on remote worker and propagates structured UserErrorDetail
    // both over RPC and over HTTP POST /api/v1/plan!
    let r_zero = write_pair_parquet("r_zero.parquet", "rk", "rb", &[(2, 0)]);
    let fail_res_plan = make_dist_residual_plan(vec![r0, r_zero]);
    let err = control.execute_plan(&fail_res_plan, None).unwrap_err();
    assert_eq!(err.code, ErrorCode::DivisionByZero);
    let user_err = err
        .error_report()
        .user_error
        .expect("distributed join residual error must preserve UserErrorDetail over RPC");
    assert_eq!(user_err.error_class, "DIVIDE_BY_ZERO");
    assert_eq!(user_err.sqlstate.as_deref(), Some("22012"));
    assert_eq!(
        user_err.exception_kind.as_deref(),
        Some("SparkArithmeticException")
    );

    let server = ServerGuard::start(control.clone()).await;
    let err_body = serde_json::to_vec(&json!({ "plan": fail_res_plan, "wait_ms": 5000 })).unwrap();
    let err_http = http_request(
        "POST",
        &format!("{}/api/v1/plan", server.url),
        Some(&err_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/vnd.apache.arrow.stream"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(err_http.status, 400);
    let err_json: Value = serde_json::from_slice(&err_http.body).unwrap();
    assert_eq!(err_json["error"]["code"], "division_by_zero");
    assert_eq!(
        err_json["error"]["detail"]["user_error"]["error_class"],
        "DIVIDE_BY_ZERO"
    );

    server.stop().await;
    drop(w1);
    drop(w2);

    // 4. Worker missing a scalar UDF used only in a HashJoin residual filter fails OpenJob
    //    handshake with Conflict.
    let mut bad_cfg = ControlPlaneConfig {
        num_threads: 2,
        mode: "coordinator".into(),
        scale_out_threshold_bytes: 1,
        udf_registry: Arc::clone(&registry),
        ..Default::default()
    };
    bad_cfg.allow_local_paths = true;
    let bad_control = ControlPlane::new(bad_cfg);
    let empty_worker = make_worker(Arc::new(UdfRegistry::default()));
    bad_control
        .register_worker("empty-w".into(), empty_worker.addr(), None, 2)
        .unwrap();
    let mismatch = bad_control.execute_plan(&ok_res_plan, None).unwrap_err();
    assert_eq!(mismatch.code, ErrorCode::Conflict);
    drop(empty_worker);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn http_upload_ref_inline_list_and_describe_iceberg_and_policy() {
    let dir = tempfile::tempdir().unwrap();
    let allowed_dir = dir.path().join("allowed");
    let denied_dir = dir.path().join("denied");
    std::fs::create_dir_all(&allowed_dir).unwrap();
    std::fs::create_dir_all(&denied_dir).unwrap();

    // Seed an Iceberg table (2 snapshots) inside allowed_dir and a parquet file inside denied_dir.
    let ice_dir = allowed_dir.join("events_ice");
    let denied_pq = denied_dir.join("secret.parquet");
    {
        let writer_ctrl = ControlPlane::new(ControlPlaneConfig {
            num_threads: 2,
            allow_local_paths: true,
            ..Default::default()
        });
        writer_ctrl
            .execute_sql(
                &format!(
                    "COPY (SELECT 1::BIGINT AS id, CAST(12.34 AS DECIMAL(10, 2)) AS amt, \
                     DATE '2026-01-02' AS d, TIMESTAMP '2026-01-02 03:04:05' AS ts) \
                     TO '{}' WITH (FORMAT ICEBERG)",
                    ice_dir.display()
                ),
                None,
            )
            .unwrap();
        writer_ctrl
            .execute_sql(
                &format!(
                    "COPY (SELECT 2::BIGINT AS id, CAST(56.78 AS DECIMAL(10, 2)) AS amt, \
                     DATE '2026-01-03' AS d, TIMESTAMP '2026-01-03 03:04:05' AS ts) \
                     TO '{}' WITH (FORMAT ICEBERG, OVERWRITE TRUE)",
                    ice_dir.display()
                ),
                None,
            )
            .unwrap();
        writer_ctrl
            .execute_sql(
                &format!(
                    "COPY (SELECT 99::BIGINT AS secret_id) TO '{}' WITH (FORMAT PARQUET)",
                    denied_pq.display()
                ),
                None,
            )
            .unwrap();
    }

    let control = ControlPlane::new(ControlPlaneConfig {
        num_threads: 2,
        allow_local_paths: false,
        allowed_local_roots: vec![allowed_dir.canonicalize().unwrap()],
        ..Default::default()
    });
    control
        .catalog
        .register_iceberg("events", &ice_dir, None)
        .unwrap();
    let snaps = control
        .execute_sql(
            "SELECT snapshot_id FROM iceberg_snapshots('events') ORDER BY committed_at ASC",
            None,
        )
        .unwrap();
    let first_snap = match snaps.batches[0].columns[0].get_scalar(0) {
        ScalarValue::Int64(id) => id,
        other => panic!("expected Int64 snapshot_id, got {other:?}"),
    };

    let server = ServerGuard::start(control).await;
    let base = &server.url;

    // 1. POST /api/v1/catalog/describe with iceberg_uri + snapshot_id returns rich types.
    let desc_ice_body = serde_json::to_vec(&json!({
        "iceberg_uri": ice_dir.to_string_lossy(),
        "snapshot_id": first_snap,
    }))
    .unwrap();
    let desc_ice_resp = http_request(
        "POST",
        &format!("{base}/api/v1/catalog/describe"),
        Some(&desc_ice_body),
        &[("Content-Type", "application/json")],
    )
    .await
    .unwrap();
    assert_eq!(desc_ice_resp.status, 200);
    let desc_ice: Value = serde_json::from_slice(&desc_ice_resp.body).unwrap();
    assert_eq!(desc_ice["fields"][0]["name"], "id");
    assert_eq!(desc_ice["fields"][0]["data_type"]["type"], "int64");
    assert_eq!(desc_ice["fields"][1]["name"], "amt");
    assert_eq!(desc_ice["fields"][1]["data_type"]["type"], "decimal");
    assert_eq!(desc_ice["fields"][1]["data_type"]["precision"], 10);
    assert_eq!(desc_ice["fields"][1]["data_type"]["scale"], 2);
    assert_eq!(desc_ice["fields"][2]["data_type"]["type"], "date32");
    assert_eq!(
        desc_ice["fields"][3]["data_type"]["type"],
        "timestamp_micros"
    );

    // 2. POST /api/v1/catalog/describe enforces LocationPolicy on denied paths (403).
    let denied_body = serde_json::to_vec(&json!({
        "scan": ScanBinding::ParquetFiles {
            locations: vec![denied_pq.to_string_lossy().into_owned()],
        }
    }))
    .unwrap();
    let denied_resp = http_request(
        "POST",
        &format!("{base}/api/v1/catalog/describe"),
        Some(&denied_body),
        &[("Content-Type", "application/json")],
    )
    .await
    .unwrap();
    assert_eq!(denied_resp.status, 403);

    // 3. POST /api/v1/catalog/describe on missing table returns 404 table_not_found.
    let missing_body = serde_json::to_vec(&json!({
        "table": "nonexistent_table",
        "snapshot_id": first_snap,
    }))
    .unwrap();
    let missing_resp = http_request(
        "POST",
        &format!("{base}/api/v1/catalog/describe"),
        Some(&missing_body),
        &[("Content-Type", "application/json")],
    )
    .await
    .unwrap();
    assert_eq!(missing_resp.status, 404);
    let missing_json: Value = serde_json::from_slice(&missing_resp.body).unwrap();
    assert_eq!(missing_json["error"]["code"], "table_not_found");

    // 4. POST /api/v1/uploads?format=arrow (with Arrow List<Int64> column -> Variant)
    //    -> POST /api/v1/plan referencing ScanBinding::UploadRef!
    let list_field = Arc::new(arrow_schema::Field::new(
        "item",
        arrow_schema::DataType::Int64,
        true,
    ));
    let arrow_schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("id", arrow_schema::DataType::Int64, false),
        arrow_schema::Field::new("nums", arrow_schema::DataType::List(list_field), true),
    ]));
    let mut lb = arrow_array::builder::ListBuilder::new(arrow_array::builder::Int64Builder::new());
    lb.values().append_value(7);
    lb.values().append_value(8);
    lb.append(true);
    lb.values().append_value(9);
    lb.append(true);
    let rb = arrow_array::RecordBatch::try_new(
        Arc::clone(&arrow_schema),
        vec![
            Arc::new(arrow_array::Int64Array::from(vec![100_i64, 200_i64])),
            Arc::new(lb.finish()),
        ],
    )
    .unwrap();
    let mut arrow_bytes = Vec::new();
    {
        let mut w =
            arrow_ipc::writer::StreamWriter::try_new(&mut arrow_bytes, &arrow_schema).unwrap();
        w.write(&rb).unwrap();
        w.finish().unwrap();
    }

    let upload_resp = http_request(
        "POST",
        &format!("{base}/api/v1/uploads?format=arrow"),
        Some(&arrow_bytes),
        &[("Content-Type", "application/vnd.apache.arrow.stream")],
    )
    .await
    .unwrap();
    assert_eq!(upload_resp.status, 201);
    let upload_json: Value = serde_json::from_slice(&upload_resp.body).unwrap();
    let upload_id = upload_json["upload_id"].as_str().unwrap().to_owned();

    let upload_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: Some(vec![
                    PlanField {
                        name: "id".into(),
                        data_type: PlanType::Int64,
                        nullable: false,
                    },
                    PlanField {
                        name: "nums".into(),
                        data_type: PlanType::Variant,
                        nullable: true,
                    },
                ]),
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
        exprs: vec![ExprNode::Column { index: 0 }],
        scans: vec![ScanBinding::UploadRef {
            upload_id: upload_id.clone(),
        }],
        options: PlanOptions::default(),
    };
    let plan_body =
        serde_json::to_vec(&json!({ "plan": upload_plan, "timeout_ms": 5000 })).unwrap();
    let plan_resp = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&plan_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/vnd.apache.arrow.stream"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(plan_resp.status, 200);
    let (out_schema, out_batches) =
        decode_batches_from_arrow_ipc(std::io::Cursor::new(&plan_resp.body)).unwrap();
    assert_eq!(out_schema.field(0).name, "id");
    assert_eq!(out_schema.field(1).data_type, DataType::Variant);
    let mut rows = Vec::new();
    for b in out_batches {
        let b = b.into_compact();
        for r in 0..b.num_rows {
            rows.push((b.columns[0].get_scalar(r), b.columns[1].get_scalar(r)));
        }
    }
    assert_eq!(
        rows,
        vec![
            (
                ScalarValue::Int64(100),
                ScalarValue::Variant(goose_ir::variant::parse_json("[7,8]").unwrap())
            ),
            (
                ScalarValue::Int64(200),
                ScalarValue::Variant(goose_ir::variant::parse_json("[9]").unwrap())
            ),
        ]
    );

    // Unknown upload_id returns 404.
    let bad_upload_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: None,
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::UploadRef {
            upload_id: "upl_does_not_exist".into(),
        }],
        options: PlanOptions::default(),
    };
    let bad_body =
        serde_json::to_vec(&json!({ "plan": bad_upload_plan, "timeout_ms": 5000 })).unwrap();
    let bad_resp = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&bad_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/vnd.apache.arrow.stream"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(bad_resp.status, 404);

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn http_plan_internal_scan_alias_does_not_shadow_catalog_table() {
    let control = ControlPlane::new(ControlPlaneConfig {
        num_threads: 2,
        udf_registry: build_udf_registry(),
        ..Default::default()
    });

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
    control
        .catalog
        .register_memory("__plan_inline_0", (*schema).clone(), vec![catalog_batch]);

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

    let server = ServerGuard::start(control).await;
    let body = serde_json::to_vec(&json!({ "plan": plan, "timeout_ms": 5000 })).unwrap();
    let resp = http_request(
        "POST",
        &format!("{}/api/v1/plan", server.url),
        Some(&body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/vnd.apache.arrow.stream"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(resp.status, 200);
    let (_out_schema, out_batches) =
        decode_batches_from_arrow_ipc(std::io::Cursor::new(&resp.body)).unwrap();
    let mut vals = Vec::new();
    for b in out_batches {
        let b = b.into_compact();
        for r in 0..b.num_rows {
            vals.push(b.columns[0].get_scalar(r));
        }
    }
    assert_eq!(vals, vec![ScalarValue::Int64(2), ScalarValue::Int64(1)]);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn distributed_multi_worker_window_cte_and_subqueries() {
    let registry = build_udf_registry();
    let mut cfg = ControlPlaneConfig {
        num_threads: 2,
        mode: "coordinator".into(),
        scale_out_threshold_bytes: 1,
        udf_registry: Arc::clone(&registry),
        ..Default::default()
    };
    cfg.allow_local_paths = true;
    let control = ControlPlane::new(cfg);

    let make_worker = || {
        let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
        wcfg.udf_registry = Arc::clone(&registry);
        WorkerNode::start_with_storage("127.0.0.1:0", wcfg, goose_lakehouse::io_storage_provider())
            .unwrap()
    };
    let w1 = make_worker();
    let w2 = make_worker();
    control
        .register_worker("w1".into(), w1.addr(), None, 2)
        .unwrap();
    control
        .register_worker("w2".into(), w2.addr(), None, 2)
        .unwrap();

    let extract_rows = |batches: Vec<RowVector>| -> Vec<Vec<ScalarValue>> {
        let mut out = Vec::new();
        for b in batches {
            let b = b.into_compact();
            for r in 0..b.num_rows {
                out.push(
                    (0..b.columns.len())
                        .map(|c| b.columns[c].get_scalar(r))
                        .collect(),
                );
            }
        }
        out
    };

    // 1. Distributed Window with ExternalScalar in partition_by, order_by, args, AND guarded
    //    filter over Range(0..6).
    let make_dist_window = |with_filter: bool| PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(2),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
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
                    filter: with_filter.then_some(ExprId(8)),
                    ignore_nulls: false,
                    alias: "running_div".into(),
                }],
            },
            PlanNode::Sort {
                input: NodeId(1),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(9),
                    asc: true,
                    nulls_first: false,
                }],
            },
        ],
        exprs: vec![
            ExprNode::Column { index: 0 },
            ExprNode::Literal {
                value: PlanLiteral::Int64(2),
            },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Mod,
                right: ExprId(1),
            },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECK_NON_NEG".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(2)],
            },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECK_NON_NEG".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(0)],
            },
            ExprNode::Literal {
                value: PlanLiteral::Int64(120),
            },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DIV".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(5), ExprId(0)],
            },
            ExprNode::Literal {
                value: PlanLiteral::Int64(0),
            },
            ExprNode::Binary {
                left: ExprId(0),
                op: PlanBinaryOp::Gt,
                right: ExprId(7),
            },
            ExprNode::Column { index: 0 },
        ],
        scans: vec![ScanBinding::Range {
            start: 0,
            end: 6,
            step: 1,
        }],
        options: PlanOptions::default(),
    };

    let win_resp = control.execute_plan(&make_dist_window(true), None).unwrap();
    assert_eq!(win_resp.routing_mode, RoutingMode::DistributedCluster);
    let win_rows = extract_rows(win_resp.batches);
    assert_eq!(
        win_rows,
        vec![
            vec![ScalarValue::Int64(0), ScalarValue::Null(DataType::Int64),],
            vec![ScalarValue::Int64(1), ScalarValue::Int64(120)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(60)],
            vec![ScalarValue::Int64(3), ScalarValue::Int64(160)],
            vec![ScalarValue::Int64(4), ScalarValue::Int64(90)],
            vec![ScalarValue::Int64(5), ScalarValue::Int64(184)],
        ]
    );

    let win_err = control
        .execute_plan(&make_dist_window(false), None)
        .unwrap_err();
    assert_eq!(win_err.code, ErrorCode::DivisionByZero);
    assert_eq!(
        win_err.error_report().user_error.unwrap().error_class,
        "DIVIDE_BY_ZERO"
    );

    // 2. Distributed CTE: self-join + nested shadowing across 2 workers.
    let dist_cte = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(8),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::Project {
                input: NodeId(1),
                items: vec![ProjectItem {
                    expr: ExprId(2),
                    alias: "v".into(),
                }],
            },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::CteRef { id: PlanCteId(0) },
            PlanNode::Join {
                left: NodeId(3),
                right: NodeId(4),
                kind: PlanJoinKind::Inner,
                condition: Some(ExprId(5)),
            },
            PlanNode::Sort {
                input: NodeId(5),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(6),
                    asc: true,
                    nulls_first: false,
                }],
            },
            PlanNode::WithCtes {
                ctes: vec![PlanCteDef {
                    id: PlanCteId(0),
                    plan: NodeId(2),
                    materialized: true,
                }],
                body: NodeId(6),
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
            ExprNode::Literal {
                value: PlanLiteral::Int64(10),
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
            ExprNode::Column { index: 0 },
        ],
        scans: vec![ScanBinding::Range {
            start: 1,
            end: 4,
            step: 1,
        }],
        options: PlanOptions::default(),
    };
    let cte_resp = control.execute_plan(&dist_cte, None).unwrap();
    assert_eq!(cte_resp.routing_mode, RoutingMode::DistributedCluster);
    assert_eq!(
        extract_rows(cte_resp.batches),
        vec![
            vec![ScalarValue::Int64(11), ScalarValue::Int64(11)],
            vec![ScalarValue::Int64(12), ScalarValue::Int64(12)],
            vec![ScalarValue::Int64(13), ScalarValue::Int64(13)],
        ]
    );

    // 3. Distributed Subqueries: correlated EXISTS + NOT IN across 2 workers!
    let dist_subq = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(6),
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
            PlanNode::Filter {
                input: NodeId(1),
                predicate: ExprId(2),
            },
            PlanNode::Filter {
                input: NodeId(0),
                predicate: ExprId(3),
            },
            PlanNode::Values {
                schema: vec![PlanField {
                    name: "ex".into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                }],
                rows: vec![vec![PlanLiteral::Int64(3)]],
            },
            PlanNode::Filter {
                input: NodeId(3),
                predicate: ExprId(5),
            },
            PlanNode::Sort {
                input: NodeId(5),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(6),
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
            ExprNode::Exists {
                subquery: NodeId(2),
                negated: false,
            },
            ExprNode::Column { index: 0 },
            ExprNode::InSubquery {
                expr: ExprId(4),
                subquery: NodeId(4),
                negated: true,
            },
            ExprNode::Column { index: 0 },
        ],
        scans: vec![
            ScanBinding::Range {
                start: 1,
                end: 5,
                step: 1,
            },
            ScanBinding::Range {
                start: 2,
                end: 6,
                step: 1,
            },
        ],
        options: PlanOptions::default(),
    };
    let subq_resp = control.execute_plan(&dist_subq, None).unwrap();
    assert_eq!(subq_resp.routing_mode, RoutingMode::DistributedCluster);
    assert_eq!(
        extract_rows(subq_resp.batches),
        vec![vec![ScalarValue::Int64(2)], vec![ScalarValue::Int64(4)]]
    );

    // 4. Distributed scalar subquery >1 row error propagates cleanly!
    let dist_scalar_err = PlanEnvelope {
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
        scans: vec![
            ScanBinding::Range {
                start: 0,
                end: 2,
                step: 1,
            },
            ScanBinding::Range {
                start: 0,
                end: 2,
                step: 1,
            },
        ],
        options: PlanOptions::default(),
    };
    let err = control.execute_plan(&dist_scalar_err, None).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidSql);
    assert!(
        err.message
            .contains("Scalar subquery returned more than one row"),
        "unexpected distributed scalar error: {}",
        err.message
    );

    // 5a. Distributed correlated ScalarSubquery containing ExternalScalar inside subquery Project
    //     executes cleanly across 2 workers!
    let dist_subq_ext_proj = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(5),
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
            PlanNode::Filter {
                input: NodeId(1),
                predicate: ExprId(2),
            },
            PlanNode::Project {
                input: NodeId(2),
                items: vec![ProjectItem {
                    expr: ExprId(3),
                    alias: "scaled".into(),
                }],
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![
                    ProjectItem {
                        expr: ExprId(4),
                        alias: "k".into(),
                    },
                    ProjectItem {
                        expr: ExprId(5),
                        alias: "sub_scaled".into(),
                    },
                ],
            },
            PlanNode::Sort {
                input: NodeId(4),
                exprs: vec![PlanSortExpr {
                    expr: ExprId(6),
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
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECK_NON_NEG".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(0)],
            },
            ExprNode::Column { index: 0 },
            ExprNode::ScalarSubquery {
                subquery: NodeId(3),
            },
            ExprNode::Column { index: 0 },
        ],
        scans: vec![
            ScanBinding::Range {
                start: 1,
                end: 4,
                step: 1,
            },
            ScanBinding::Range {
                start: 2,
                end: 4,
                step: 1,
            },
        ],
        options: PlanOptions::default(),
    };
    let subq_ext_resp = control.execute_plan(&dist_subq_ext_proj, None).unwrap();
    assert_eq!(subq_ext_resp.routing_mode, RoutingMode::DistributedCluster);
    assert_eq!(
        extract_rows(subq_ext_resp.batches),
        vec![
            vec![ScalarValue::Int64(1), ScalarValue::Null(DataType::Int64)],
            vec![ScalarValue::Int64(2), ScalarValue::Int64(20)],
            vec![ScalarValue::Int64(3), ScalarValue::Int64(30)],
        ]
    );

    // 5b. Correlated EXISTS whose residual with ExternalScalar lowers into LeftMark join residual
    //     is cleanly rejected by plan_codec with ErrorCode::NotSupported (never panics).
    let dist_subq_ext_mark = PlanEnvelope {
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
            PlanNode::Filter {
                input: NodeId(1),
                predicate: ExprId(4),
            },
            PlanNode::Project {
                input: NodeId(0),
                items: vec![ProjectItem {
                    expr: ExprId(5),
                    alias: "has_match".into(),
                }],
            },
        ],
        exprs: vec![
            ExprNode::OuterColumn { depth: 1, index: 0 },
            ExprNode::Column { index: 0 },
            ExprNode::ExternalScalar {
                func: PlanExternalFunc {
                    namespace: "spark".into(),
                    name: "CHECKED_DIV".into(),
                    version: 1,
                    payload: vec![],
                },
                args: vec![ExprId(0), ExprId(1)],
            },
            ExprNode::Literal {
                value: PlanLiteral::Int64(1),
            },
            ExprNode::Binary {
                left: ExprId(2),
                op: PlanBinaryOp::Gt,
                right: ExprId(3),
            },
            ExprNode::Exists {
                subquery: NodeId(2),
                negated: false,
            },
        ],
        scans: vec![
            ScanBinding::Range {
                start: 1,
                end: 4,
                step: 1,
            },
            ScanBinding::Range {
                start: 1,
                end: 4,
                step: 1,
            },
        ],
        options: PlanOptions::default(),
    };
    let mark_err = control.execute_plan(&dist_subq_ext_mark, None).unwrap_err();
    assert_eq!(mark_err.code, ErrorCode::NotSupported);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_plan_ir_variant_bin_lossless_and_distributed_distinct_external_agg() {
    use goose_ir::variant::{VariantBuilder, VariantValue};
    use goose_plan::PlanVariantWireFormat;

    let registry = build_udf_registry();
    let mut cfg = ControlPlaneConfig {
        num_threads: 2,
        mode: "coordinator".into(),
        scale_out_threshold_bytes: 1,
        udf_registry: Arc::clone(&registry),
        ..Default::default()
    };
    cfg.allow_local_paths = true;
    let control = ControlPlane::new(cfg);

    let make_worker = |reg: Arc<UdfRegistry>| {
        let mut wcfg = ExecutionConfig::default().with_num_drivers(2);
        wcfg.udf_registry = reg;
        WorkerNode::start_with_storage("127.0.0.1:0", wcfg, goose_lakehouse::io_storage_provider())
            .unwrap()
    };
    let w1 = make_worker(Arc::clone(&registry));
    let w2 = make_worker(Arc::clone(&registry));
    control
        .register_worker("w1".into(), w1.addr(), None, 2)
        .unwrap();
    control
        .register_worker("w2".into(), w2.addr(), None, 2)
        .unwrap();
    let server = ServerGuard::start(control.clone()).await;
    let base = server.url.clone();

    // 1. 2-worker Distributed PlanAggExpr::External { distinct: true } over [1, 1, 2, 2, NULL]
    //    split across 2 Parquet files -> MUST yield 3 (NOT 6!).
    let dir = tempfile::tempdir().unwrap();
    let pq_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int64, false),
        Field::new("v", DataType::Int64, true),
    ]));
    let write_part = |name: &str, rows: &[(i64, Option<i64>)]| -> String {
        let path = dir.path().join(name);
        let g: Vec<ScalarValue> = rows.iter().map(|(g, _)| ScalarValue::Int64(*g)).collect();
        let v: Vec<ScalarValue> = rows
            .iter()
            .map(|(_, v)| v.map_or(ScalarValue::Null(DataType::Int64), ScalarValue::Int64))
            .collect();
        let batch = RowVector::new(
            pq_schema.clone(),
            vec![
                Vector::from_scalars(&DataType::Int64, &g).unwrap(),
                Vector::from_scalars(&DataType::Int64, &v).unwrap(),
            ],
        )
        .unwrap();
        goose_io::write_parquet_file(&path, &pq_schema, &[batch], 1024).unwrap();
        path.to_string_lossy().into_owned()
    };
    let p1 = write_part("d0.parquet", &[(1, Some(1)), (1, Some(2)), (1, None)]);
    let p2 = write_part("d1.parquet", &[(1, Some(1)), (1, Some(2))]);
    let distinct_plan = PlanEnvelope {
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
                        name: "DIST_LATCH_SUM".into(),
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
        exprs: vec![ExprNode::Column { index: 1 }],
        scans: vec![ScanBinding::ParquetFiles {
            locations: vec![p1, p2],
        }],
        options: PlanOptions::default(),
    };
    let resp = control.execute_plan(&distinct_plan, None).unwrap();
    assert_eq!(resp.routing_mode, RoutingMode::DistributedCluster);
    assert_eq!(resp.total_rows, 1);
    assert_eq!(
        resp.batches[0].columns[0].get_scalar(0),
        ScalarValue::Int64(3)
    );

    // 2. Remote HTTP POST /api/v1/plan (direct Arrow IPC AND job-mode /api/v1/jobs/{id}/results)
    //    with variant_wire_format = Binary: lossless round-trip of NaN, +Inf, -Inf,
    //    Decimal128(38, 10), Date32, TimestampMicros, Binary, nested Array, JsonNull, SQL NULL!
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
    let v_schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Variant, true),
    ]);
    let v_batch = RowVector::new(
        Arc::new(v_schema.clone()),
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
    let inline_bin_ipc = goose_io::arrow_ipc::encode_batches_to_arrow_ipc_with_options(
        &v_schema,
        &[v_batch],
        goose_io::VariantWireFormat::Binary,
    )
    .unwrap();
    let v_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: None,
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::InlineArrow {
            arrow_ipc: inline_bin_ipc,
        }],
        options: PlanOptions {
            variant_wire_format: Some(PlanVariantWireFormat::Binary),
            ..PlanOptions::default()
        },
    };

    let extract_variant_bytes = |ipc_bytes: &[u8]| -> Vec<Option<Vec<u8>>> {
        let (_, batches) = decode_batches_from_arrow_ipc(std::io::Cursor::new(ipc_bytes)).unwrap();
        let mut out = Vec::new();
        for b in batches {
            let b = b.into_compact();
            for r in 0..b.num_rows {
                if b.columns[1].is_null(r) {
                    out.push(None);
                } else if let ScalarValue::Variant(v) = b.columns[1].get_scalar(r) {
                    out.push(Some(v.as_bytes().to_vec()));
                } else {
                    panic!("expected Variant");
                }
            }
        }
        out
    };

    // 2a. Direct Arrow IPC response from POST /api/v1/plan.
    let direct_body = serde_json::to_vec(&json!({ "plan": v_plan, "timeout_ms": 5000 })).unwrap();
    let direct_resp = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&direct_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/vnd.apache.arrow.stream"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(direct_resp.status, 200);
    assert_eq!(extract_variant_bytes(&direct_resp.body), expected_bytes);

    // 2b. Job-mode POST /api/v1/plan -> GET /api/v1/jobs/{id}/results as Arrow IPC.
    let job_body = serde_json::to_vec(&json!({ "plan": v_plan, "wait_ms": 5000 })).unwrap();
    let job_resp = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&job_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/json"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(job_resp.status, 200);
    let job_json: Value = serde_json::from_slice(&job_resp.body).unwrap();
    assert_eq!(job_json["state"], "SUCCEEDED");
    let job_id = job_json["job_id"].as_str().unwrap();
    let res_resp = http_request(
        "GET",
        &format!("{base}/api/v1/jobs/{job_id}/results"),
        None,
        &[("Accept", "application/vnd.apache.arrow.stream")],
    )
    .await
    .unwrap();
    assert_eq!(res_resp.status, 200);
    assert_eq!(extract_variant_bytes(&res_resp.body), expected_bytes);

    drop(server);
    drop(w1);
    drop(w2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_plan_ir_lossless_variant_across_spill_parquet_and_upload_ref() {
    use goose_control::JobOptions;
    use goose_control::MemoryJobStore;
    use goose_ir::variant::{VariantBuilder, VariantValue};
    use goose_plan::PlanVariantWireFormat;

    let scratch = tempfile::tempdir().unwrap();
    let cfg = ControlPlaneConfig {
        num_threads: 2,
        ..Default::default()
    };
    let control = ControlPlane::new(cfg)
        .with_job_store(
            Arc::new(MemoryJobStore::new(32)),
            JobOptions {
                scratch_dir: Some(scratch.path().to_path_buf()),
                job_store_tier: goose_control::JobStoreTier::Scratch,
                ..JobOptions::default()
            },
        )
        .unwrap();
    let server = ServerGuard::start(control.clone()).await;
    let base = server.url.clone();

    let mut nested = VariantBuilder::new();
    nested.begin_array();
    nested.add_binary(&[0xde]).unwrap();
    nested.add_string("de").unwrap();
    nested.add_f64(f64::NAN);
    nested.add_date32(19_800);
    nested.add_json_null();
    nested.end_array().unwrap();
    let nested_val = nested.finish().unwrap();

    // Includes Binary([0xde]) vs String("de") which MUST stay distinct (not both String),
    // plus NaN, +Inf, -Inf, Date32, TimestampMicros, Decimal128, JsonNull, and SQL NULL.
    let rows: Vec<Option<VariantValue>> = vec![
        Some(VariantValue::binary(&[0xde]).unwrap()),
        Some(VariantValue::string("de").unwrap()),
        Some(VariantValue::float(f64::NAN)),
        Some(VariantValue::float(f64::INFINITY)),
        Some(VariantValue::float(f64::NEG_INFINITY)),
        Some(VariantValue::date32(19_800)),
        Some(VariantValue::timestamp_micros(1_700_000_000_123_456)),
        Some(VariantValue::decimal128(
            12345678901234567890123456789012345678_i128,
            10,
        )),
        Some(nested_val),
        Some(VariantValue::json_null()),
        None,
    ];
    let expected_bytes: Vec<Option<Vec<u8>>> = rows
        .iter()
        .map(|opt| opt.as_ref().map(|v| v.as_bytes().to_vec()))
        .collect();
    let v_schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Variant, true),
    ]);
    let v_batch = RowVector::new(
        Arc::new(v_schema.clone()),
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
    let bin_ipc = goose_io::arrow_ipc::encode_batches_to_arrow_ipc_with_options(
        &v_schema,
        &[v_batch],
        goose_io::VariantWireFormat::Binary,
    )
    .unwrap();

    let extract_variant_bytes = |ipc_bytes: &[u8]| -> Vec<Option<Vec<u8>>> {
        let (_, batches) = decode_batches_from_arrow_ipc(std::io::Cursor::new(ipc_bytes)).unwrap();
        let mut out = Vec::new();
        for b in batches {
            let b = b.into_compact();
            for r in 0..b.num_rows {
                if b.columns[1].is_null(r) {
                    out.push(None);
                } else if let ScalarValue::Variant(v) = b.columns[1].get_scalar(r) {
                    out.push(Some(v.as_bytes().to_vec()));
                } else {
                    panic!("expected Variant");
                }
            }
        }
        out
    };

    // 1. P1-1: InlineArrow -> forced result_mode = "spill_parquet" + variant_wire_format = Binary.
    let spill_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(0),
        nodes: vec![PlanNode::TableScan {
            scan_id: 0,
            projection: None,
            expected_schema: None,
        }],
        exprs: vec![],
        scans: vec![ScanBinding::InlineArrow {
            arrow_ipc: bin_ipc.clone(),
        }],
        options: PlanOptions {
            variant_wire_format: Some(PlanVariantWireFormat::Binary),
            ..PlanOptions::default()
        },
    };
    let job_body = serde_json::to_vec(&json!({
        "plan": spill_plan,
        "result_mode": "spill_parquet",
        "wait_ms": 5000,
    }))
    .unwrap();
    let job_resp = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&job_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/json"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(job_resp.status, 200);
    let job_json: Value = serde_json::from_slice(&job_resp.body).unwrap();
    assert_eq!(job_json["state"], "SUCCEEDED");
    let job_id = job_json["job_id"].as_str().unwrap();
    assert!(
        job_json["result_uri"].as_str().is_some(),
        "expected spilled Parquet result_uri"
    );
    let res_resp = http_request(
        "GET",
        &format!("{base}/api/v1/jobs/{job_id}/results"),
        None,
        &[("Accept", "application/vnd.apache.arrow.stream")],
    )
    .await
    .unwrap();
    assert_eq!(res_resp.status, 200);
    assert_eq!(
        extract_variant_bytes(&res_resp.body),
        expected_bytes,
        "forced spill_parquet MUST preserve exact Variant bytes bit-for-bit"
    );

    // 2. P1-2: UploadRef staged via POST /api/v1/uploads?format=arrow with goose.variant_bin,
    //    queried with BOTH direct Arrow IPC AND forced spill_parquet!
    let upload_resp = http_request(
        "POST",
        &format!("{base}/api/v1/uploads?format=arrow"),
        Some(&bin_ipc),
        &[("Content-Type", "application/vnd.apache.arrow.stream")],
    )
    .await
    .unwrap();
    assert_eq!(upload_resp.status, 201);
    let upload_json: Value = serde_json::from_slice(&upload_resp.body).unwrap();
    let upload_id = upload_json["upload_id"].as_str().unwrap().to_owned();

    let upload_plan = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(1),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: None,
                expected_schema: None,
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
        exprs: vec![ExprNode::Column { index: 0 }],
        scans: vec![ScanBinding::UploadRef {
            upload_id: upload_id.clone(),
        }],
        options: PlanOptions {
            variant_wire_format: Some(PlanVariantWireFormat::Binary),
            ..PlanOptions::default()
        },
    };
    let direct_body =
        serde_json::to_vec(&json!({ "plan": upload_plan, "timeout_ms": 5000 })).unwrap();
    let direct_resp = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&direct_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/vnd.apache.arrow.stream"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(direct_resp.status, 200);
    assert_eq!(
        extract_variant_bytes(&direct_resp.body),
        expected_bytes,
        "UploadRef MUST preserve exact Variant bytes bit-for-bit"
    );

    // Also verify UploadRef -> forced spill_parquet round-trip preserves Binary([0xde]) vs String("de")!
    let upload_spill_body = serde_json::to_vec(&json!({
        "plan": upload_plan,
        "result_mode": "spill_parquet",
        "wait_ms": 5000,
    }))
    .unwrap();
    let upload_spill_resp = http_request(
        "POST",
        &format!("{base}/api/v1/plan"),
        Some(&upload_spill_body),
        &[
            ("Content-Type", "application/json"),
            ("Accept", "application/json"),
        ],
    )
    .await
    .unwrap();
    assert_eq!(upload_spill_resp.status, 200);
    let upload_spill_json: Value = serde_json::from_slice(&upload_spill_resp.body).unwrap();
    assert_eq!(upload_spill_json["state"], "SUCCEEDED");
    let upload_job_id = upload_spill_json["job_id"].as_str().unwrap();
    let upload_res_resp = http_request(
        "GET",
        &format!("{base}/api/v1/jobs/{upload_job_id}/results"),
        None,
        &[("Accept", "application/vnd.apache.arrow.stream")],
    )
    .await
    .unwrap();
    assert_eq!(upload_res_resp.status, 200);
    let actual_upload_spill = extract_variant_bytes(&upload_res_resp.body);
    assert_eq!(actual_upload_spill, expected_bytes);
    assert_ne!(
        actual_upload_spill[0], actual_upload_spill[1],
        "Variant::Binary([0xde]) and Variant::String(\"de\") must remain distinct"
    );

    server.stop().await;
}
