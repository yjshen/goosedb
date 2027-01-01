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

//! HTTP handlers for `POST /api/v1/plan` and `POST /api/v1/catalog/describe`.

use std::time::Duration;

use goose_plan::PlanField;
use goose_plan::PlanType;
use serde::Deserialize;
use serde_json::json;

use crate::ControlError;
use crate::ControlPlane;
use crate::JobRequest;
use crate::JobState;
use crate::http_server::HttpOut;
use crate::http_server::ParsedHttpRequest;
use crate::http_server::jobs;
use crate::http_server::query;
use crate::http_server::request_timeout_ms;
use crate::http_server::spawn_checked;
use crate::jobs::PlanJobEnvelope;
use crate::jobs::SubmissionOptions;
use crate::jobs::format::Format;

pub(crate) const PLAN_PATH: &str = "/api/v1/plan";
pub(crate) const DESCRIBE_PATH: &str = "/api/v1/catalog/describe";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DescribeRequest {
    #[serde(default)]
    table: Option<String>,
    #[serde(default)]
    iceberg_uri: Option<String>,
    #[serde(default)]
    snapshot_id: Option<i64>,
    #[serde(default)]
    scan: Option<goose_plan::ScanBinding>,
}

fn parse_plan_submission(
    req: &ParsedHttpRequest,
    tenant: goose_ir::TenantTag,
) -> exn::Result<(JobRequest, SubmissionOptions), ControlError> {
    let wire: PlanJobEnvelope = serde_json::from_slice(&req.body)
        .map_err(|e| ControlError::invalid_request(format!("Invalid plan request: {e}")))?;
    let (mut request, options) = wire.into_request()?;
    if let Some(raw_key) = req.headers.get("idempotency-key") {
        let key = raw_key.trim();
        if key.is_empty() {
            exn::bail!(ControlError::invalid_request(
                "Idempotency-Key header must not be empty"
            ));
        }
        if let Some(body_key) = &request.idempotency_key
            && body_key != key
        {
            exn::bail!(ControlError::invalid_request(
                "Conflicting Idempotency-Key header and body idempotency_key"
            ));
        }
        request.idempotency_key = Some(key.to_owned());
    }
    request.limits.timeout_ms = request_timeout_ms(req, request.limits.timeout_ms);
    request.tenant = tenant;
    Ok((request, options))
}

fn wants_direct_arrow(req: &ParsedHttpRequest, request: &JobRequest) -> bool {
    !crate::jobs::is_stream_result_mode(request.result_mode.as_deref())
        && Format::negotiate(req.headers.get("accept")) == Some(Format::Arrow)
}

pub(crate) async fn submit_plan(
    req: &ParsedHttpRequest,
    control: &ControlPlane,
    tenant: goose_ir::TenantTag,
) -> HttpOut {
    let (q, options) = match parse_plan_submission(req, tenant) {
        Ok(parsed) => parsed,
        Err(e) => return HttpOut::error(&e),
    };
    let direct_arrow = wants_direct_arrow(req, &q);
    let default_wait = if crate::jobs::is_stream_result_mode(q.result_mode.as_deref()) {
        0
    } else if direct_arrow {
        query::MAX_WAIT_MS
    } else {
        1_000
    };
    let wait = query::effective_wait_ms(q.wait_ms, default_wait, &q, control);
    let ctrl = control.clone();
    let mut record = match spawn_checked(&control.global, "Plan job submission failed", move || {
        ctrl.jobs.submit(ctrl.clone(), q)
    })
    .await
    {
        Ok(j) => j,
        Err(e) => return HttpOut::error(&e),
    };
    if wait > 0 && !record.state.terminal() {
        let Some(updated) = control
            .jobs
            .wait(&record.job_id, Duration::from_millis(wait))
            .await
        else {
            return HttpOut::error(&ControlError::expired("Job expired"));
        };
        record = updated;
    }
    if direct_arrow {
        match record.state {
            JobState::Succeeded => {
                let rows = options
                    .max_rows
                    .map_or(record.total_rows, |m| m.min(record.total_rows));
                let manager = control.jobs.clone();
                let job_copy = record.clone();
                let source =
                    match spawn_checked(&control.global, "Result fetch failed", move || {
                        manager.data(&job_copy).map_err(|e| exn::Exn::new(e.into()))
                    })
                    .await
                    {
                        Ok(s) => s,
                        Err(e) => return HttpOut::error(&e),
                    };
                let window = jobs::Window {
                    offset: 0,
                    rows,
                    index: 0,
                    count: record.total_rows.div_ceil(crate::jobs::CHUNK_ROWS),
                    next: None,
                };
                let variant_format = record.effective_variant_wire_format();
                let body = jobs::spawn_result_stream(
                    &control.global,
                    source,
                    Format::Arrow,
                    window,
                    None,
                    variant_format,
                );
                return HttpOut::streamed(Format::Arrow.media(), body, None)
                    .with_header("X-Goose-Job-Id", record.job_id);
            }
            JobState::Failed | JobState::Cancelled => {
                return HttpOut::error(&jobs::failed_job_error(&record, "Plan execution failed"));
            }
            JobState::Queued | JobState::Running => {}
        }
    }
    HttpOut::json(
        if record.state.terminal() { 200 } else { 202 },
        &control.jobs.live_record(record),
    )
}

pub(crate) async fn describe_table(req: &ParsedHttpRequest, control: &ControlPlane) -> HttpOut {
    let parsed: DescribeRequest = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(e) => return HttpOut::bad_json(e),
    };
    let target_count = usize::from(parsed.table.is_some())
        + usize::from(parsed.iceberg_uri.is_some())
        + usize::from(parsed.scan.is_some());
    if target_count != 1 {
        return HttpOut::error(&ControlError::invalid_request(
            "Describe request must specify exactly one of 'table', 'iceberg_uri', or 'scan'",
        ));
    }
    if parsed.scan.is_some() && parsed.snapshot_id.is_some() {
        return HttpOut::error(&ControlError::invalid_request(
            "Cannot combine 'scan' with top-level 'snapshot_id'",
        ));
    }
    let (table_label, iceberg_label, schema) = match (parsed.table, parsed.iceberg_uri, parsed.scan)
    {
        (Some(raw_table), None, None) => {
            let table = raw_table.trim().to_owned();
            if table.is_empty() {
                return HttpOut::error(&ControlError::invalid_request(
                    "Table name must not be empty",
                ));
            }
            let ctrl = control.clone();
            let table_for_task = table.clone();
            let snapshot_id = parsed.snapshot_id;
            let schema =
                match spawn_checked(&control.global, "Catalog describe failed", move || {
                    if let Some(sid) = snapshot_id {
                        ctrl.describe_scan_schema(&goose_plan::ScanBinding::CatalogTable {
                            name: table_for_task,
                            snapshot_id: Some(sid),
                        })
                    } else {
                        ctrl.describe_table_schema(&table_for_task)
                    }
                })
                .await
                {
                    Ok(Some(schema)) => schema,
                    Ok(None) => {
                        return HttpOut::error(&ControlError::table_not_found(format!(
                            "Table '{table}' not found"
                        )));
                    }
                    Err(e) => return HttpOut::error(&e),
                };
            (Some(table), None, schema)
        }
        (None, Some(raw_uri), None) => {
            let uri = raw_uri.trim().to_owned();
            if uri.is_empty() {
                return HttpOut::error(&ControlError::invalid_request(
                    "iceberg_uri must not be empty",
                ));
            }
            let ctrl = control.clone();
            let uri_for_task = uri.clone();
            let snapshot_id = parsed.snapshot_id;
            let schema =
                match spawn_checked(&control.global, "Catalog describe failed", move || {
                    ctrl.describe_scan_schema(&goose_plan::ScanBinding::IcebergTable {
                        location: uri_for_task,
                        snapshot_id,
                    })
                })
                .await
                {
                    Ok(Some(schema)) => schema,
                    Ok(None) => {
                        return HttpOut::error(&ControlError::table_not_found(format!(
                            "Iceberg table '{uri}' not found"
                        )));
                    }
                    Err(e) => return HttpOut::error(&e),
                };
            (None, Some(uri), schema)
        }
        (None, None, Some(scan)) => {
            let label = match &scan {
                goose_plan::ScanBinding::CatalogTable { name, .. } => Some(name.clone()),
                _ => None,
            };
            let ctrl = control.clone();
            let schema =
                match spawn_checked(&control.global, "Catalog describe failed", move || {
                    ctrl.describe_scan_schema(&scan)
                })
                .await
                {
                    Ok(Some(schema)) => schema,
                    Ok(None) => {
                        let msg = match &label {
                            Some(name) => format!("Table '{name}' not found"),
                            None => "Table not found".to_owned(),
                        };
                        return HttpOut::error(&ControlError::table_not_found(msg));
                    }
                    Err(e) => return HttpOut::error(&e),
                };
            (label, None, schema)
        }
        _ => unreachable!("target_count == 1"),
    };
    let fields: Vec<PlanField> = match schema
        .fields
        .iter()
        .map(|f| {
            Ok(PlanField {
                name: f.name.clone(),
                data_type: PlanType::try_from_ir(&f.data_type)
                    .map_err(|e| ControlError::new(e.code, e.message))?,
                nullable: f.nullable,
            })
        })
        .collect::<Result<Vec<_>, ControlError>>()
    {
        Ok(fields) => fields,
        Err(e) => return HttpOut::error(&e),
    };
    let body = match (table_label, iceberg_label) {
        (Some(table), _) => json!({
            "table": table,
            "fields": fields,
        }),
        (None, Some(iceberg_uri)) => json!({
            "iceberg_uri": iceberg_uri,
            "fields": fields,
        }),
        (None, None) => json!({
            "fields": fields,
        }),
    };
    HttpOut::json(200, &body)
}
