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

use std::process::ExitCode;
use std::sync::Arc;

use api::cli::Command;
use api::config::ServerConfigFile;
use goose_cli::test_utils as api;
use goose_control::ControlPlane;
use goose_distributed::WorkerNode;
use goose_exec::udf::*;
use goose_ir::DataType;
use goose_ir::Fallibility;
use goose_ir::ScalarValue;
use goose_ir::Volatility;
use goose_vector::Vector;

struct PlusSevenUdf;

impl ScalarUdf for PlusSevenUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new("ext", "PLUS_SEVEN", 1)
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
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(PlusSevenBound),
        ))
    }
}

struct PlusSevenBound;
impl BoundUdf for PlusSevenBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(PlusSevenState))
    }
}

struct PlusSevenState;
impl UdfState for PlusSevenState {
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
            out.push(ScalarValue::Int64(v + 7));
        }
        Vector::from_scalars(&DataType::Int64, &out)
            .map_err(|e| UdfFatalError::ContractViolation(e.to_string()).into())
    }
}

fn custom_registry() -> Arc<UdfRegistry> {
    let mut builder = UdfRegistry::builder();
    let udf = Arc::new(PlusSevenUdf);
    let id = udf.id();
    builder.register_scalar(udf).unwrap();
    builder.bind_sql_name("PLUS_SEVEN", id).unwrap();
    Arc::new(builder.build())
}

#[test]
fn cli_startup_udf_registry_wires_into_control_plane_worker_and_local_sql() {
    let registry = custom_registry();
    let host = goose_ir::GlobalContext::isolated().build();
    let empty_file = ServerConfigFile::default();

    // 1. `goose serve` ControlPlaneConfig receives the exact Arc<UdfRegistry>.
    let serve_cli = api::cli::parse_cli_from(["goose", "serve", "--no-config"]).unwrap();
    let Some(Command::Serve(serve_args)) = serve_cli.command else {
        panic!("expected serve");
    };
    let resolved_serve = api::serve::resolve_serve_config(&host, &serve_args, &empty_file).unwrap();
    let mut cp_cfg = api::serve::build_control_plane_config(
        &host,
        &resolved_serve,
        None,
        None,
        Arc::clone(&registry),
    );
    assert!(Arc::ptr_eq(&cp_cfg.udf_registry, &registry));
    cp_cfg.scale_out_threshold_bytes = 1;

    // 2. `goose worker` ExecutionConfig receives the exact Arc<UdfRegistry>.
    let worker_cli = api::cli::parse_cli_from([
        "goose",
        "worker",
        "--no-config",
        "--join",
        "http://127.0.0.1:8080",
    ])
    .unwrap();
    let Some(Command::Worker(worker_args)) = worker_cli.command else {
        panic!("expected worker");
    };
    let resolved_worker =
        api::worker::resolve_worker_config(&host, &worker_args, &empty_file).unwrap();
    let worker_cfg =
        api::worker::build_worker_execution_config(&host, &resolved_worker, Arc::clone(&registry));
    assert!(Arc::ptr_eq(&worker_cfg.udf_registry, &registry));

    // 3. ControlPlane + WorkerNode built from those CLI configs execute the custom UDF.
    let control = ControlPlane::new(cp_cfg).with_global_context(Arc::clone(&host));
    let worker = WorkerNode::start_with_storage(
        "127.0.0.1:0",
        worker_cfg,
        goose_lakehouse::io_storage_provider(),
    )
    .unwrap();
    control
        .register_worker("cli-w1".into(), worker.addr(), None, 2)
        .unwrap();
    let resp = control
        .execute_sql("SELECT PLUS_SEVEN(35) AS answer", None)
        .unwrap();
    assert_eq!(
        resp.batches[0].columns[0].get_scalar(0),
        ScalarValue::Int64(42)
    );
    drop(worker);

    // 4. `run_cli_from_with_udf_registry` threads the registry into local root SQL execution.
    let code = goose_cli::run_cli_from_with_udf_registry(
        [
            "goose",
            "--no-config",
            "--format",
            "csv",
            "-c",
            "SELECT PLUS_SEVEN(10) AS v",
        ],
        registry,
    );
    assert_eq!(code, ExitCode::SUCCESS);
}
