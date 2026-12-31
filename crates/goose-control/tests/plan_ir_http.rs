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
use goose_exec::ExecutionConfig;
use goose_exec::WorkerNode;
use goose_exec::udf::*;
use goose_io::arrow_ipc::decode_batches_from_arrow_ipc;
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
use goose_plan::PlanType;
use goose_plan::ProjectItem;
use goose_plan::ScanBinding;
use goose_vector::RowVector;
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
    Arc::new(builder.build())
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
    control.catalog.register_memory("metrics", (*schema).clone(), vec![batch]);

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
                namespace: "spark".into(),
                name: "CHECK_NON_NEG".into(),
                version: 1,
                payload: vec![],
                args: vec![ExprId(0)],
            },
        ],
        scans: vec![ScanBinding::CatalogTable {
            name: "metrics".into(),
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
                namespace: "spark".into(),
                name: "CHECK_NON_NEG".into(),
                version: 1,
                payload: vec![],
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
        WorkerNode::start_with_storage("127.0.0.1:0", wcfg, goose_io::io_storage_provider())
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
                namespace: "spark".into(),
                name: "CHECK_NON_NEG".into(),
                version: 1,
                payload: vec![],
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
                namespace: "spark".into(),
                name: "CHECK_NON_NEG".into(),
                version: 1,
                payload: vec![],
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
