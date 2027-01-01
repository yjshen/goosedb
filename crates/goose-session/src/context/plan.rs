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

//! Plan-envelope ingestion (`PlanEnvelope -> LogicalPlan`) and table schema inspection shared
//! across embedded (`goose-dataframe`) and remote (`goose-control`) entry points.

use std::collections::HashSet;
use std::sync::Arc;

use goose_exec::UdfRegistry;
use goose_io::MemoryTableSource;
use goose_io::TableSource;
use goose_ir::ErrorCode;
use goose_ir::LogicalPlan;
use goose_ir::Schema;
use goose_plan::PlanBindContext;
use goose_plan::PlanBindError;
use goose_plan::PlanEnvelope;
use goose_plan::ScanBinding;
use goose_sql::SchemaProvider;

use crate::context::SessionContext;
use crate::error::DataFrameError;
use crate::stream::PlannedQuery;
use crate::stream::RecordBatchStream;

const DEFAULT_INLINE_STAGE_BUDGET_BYTES: usize = 64 * 1024 * 1024;

type UploadResolver<'a> =
    &'a mut dyn FnMut(&str, &str) -> Result<Arc<dyn TableSource>, PlanBindError>;

struct SessionPlanBindContext<'a, 'b> {
    session: &'a mut SessionContext,
    stage_budget: usize,
    upload_resolver: Option<UploadResolver<'b>>,
    reserved_names: HashSet<String>,
    allocated_aliases: HashSet<String>,
}

impl SessionPlanBindContext<'_, '_> {
    fn collect_reserved_names(scans: &[ScanBinding]) -> HashSet<String> {
        let mut reserved = HashSet::new();
        for binding in scans {
            if let ScanBinding::CatalogTable { name, .. } = binding {
                reserved.insert(name.clone());
                reserved.insert(name.to_ascii_lowercase());
                if let Some(leaf) = name.rsplit('.').next() {
                    reserved.insert(leaf.to_owned());
                    reserved.insert(leaf.to_ascii_lowercase());
                }
            }
        }
        reserved
    }

    fn alias_collides(&self, candidate: &str) -> Result<bool, PlanBindError> {
        if self.reserved_names.contains(candidate)
            || self
                .reserved_names
                .contains(&candidate.to_ascii_lowercase())
            || self.allocated_aliases.contains(candidate)
        {
            return Ok(true);
        }
        if self.session.registered_source(candidate).is_some()
            || self.session.table_schema(candidate).is_some()
        {
            return Ok(true);
        }
        self.session
            .catalog_table_exists(candidate)
            .map_err(|e| PlanBindError::new(e.code, e.message.clone()))
    }

    fn allocate_internal_alias(
        &mut self,
        prefix: &str,
        scan_id: u32,
    ) -> Result<String, PlanBindError> {
        const MAX_ALIAS_NONCES: u64 = 1024;
        let base = format!("{prefix}_{scan_id}");
        if !self.alias_collides(&base)? {
            self.allocated_aliases.insert(base.clone());
            return Ok(base);
        }
        for nonce in 1..=MAX_ALIAS_NONCES {
            let candidate = format!("{base}_{nonce}");
            if !self.alias_collides(&candidate)? {
                self.allocated_aliases.insert(candidate.clone());
                return Ok(candidate);
            }
        }
        Err(PlanBindError::new(
            ErrorCode::Internal,
            format!("Failed to allocate collision-free internal scan alias for '{base}'"),
        ))
    }

    fn check_location_access(&self, location: &str) -> Result<(), PlanBindError> {
        self.session
            .location_policy()
            .check_read_path(location)
            .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
        if self
            .session
            .catalog_filter
            .as_ref()
            .is_some_and(|filter| !filter(location, None, Some(location), true))
        {
            return Err(PlanBindError::new(
                ErrorCode::AccessDenied,
                "Table access denied",
            ));
        }
        Ok(())
    }
}

impl PlanBindContext for SessionPlanBindContext<'_, '_> {
    fn resolve_scan(
        &mut self,
        scan_id: u32,
        binding: &ScanBinding,
    ) -> Result<(String, Schema), PlanBindError> {
        match binding {
            ScanBinding::CatalogTable { name, snapshot_id } => {
                if let Some(snapshot_id) = snapshot_id {
                    let spec = goose_sql::TableFunctionSpec::IcebergSnapshot {
                        table: name.clone(),
                        time_travel: goose_sql::TimeTravel::SnapshotId(*snapshot_id),
                    };
                    let key = crate::context::scan_uri::encode_table_function_uri(&spec)
                        .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
                    let source = self
                        .session
                        .resolve_adhoc_uri_source_checked(&key)
                        .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?
                        .ok_or_else(|| {
                            PlanBindError::new(
                                ErrorCode::TableNotFound,
                                format!("Table '{name}' not found"),
                            )
                        })?;
                    Ok((key, source.schema().clone()))
                } else {
                    let schema = self
                        .session
                        .describe_table_schema(name)
                        .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?
                        .ok_or_else(|| {
                            PlanBindError::new(
                                ErrorCode::TableNotFound,
                                format!("Table '{name}' not found"),
                            )
                        })?;
                    Ok((name.clone(), schema))
                }
            }
            ScanBinding::Range { start, end, step } => {
                if *step == 0 {
                    return Err(PlanBindError::invalid_request("Range step must be nonzero"));
                }
                let key = format!("goose_scan://range?start={start}&stop={end}&step={step}");
                let source = self
                    .session
                    .resolve_adhoc_uri_source_checked(&key)
                    .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?
                    .ok_or_else(|| {
                        PlanBindError::new(ErrorCode::Internal, "Failed to open range scan source")
                    })?;
                Ok((key, source.schema().clone()))
            }
            ScanBinding::ParquetFiles { locations } => {
                if locations.is_empty() {
                    return Err(PlanBindError::invalid_request(
                        "ParquetFiles scan requires at least one location",
                    ));
                }
                for loc in locations {
                    self.check_location_access(loc)?;
                }
                let creds = self
                    .session
                    .credentials_for_location(&locations[0])
                    .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
                let alias = self.allocate_internal_alias("__plan_parquet", scan_id)?;
                self.session
                    .register_parquet_locations(&alias, locations.clone(), creds)
                    .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
                let schema = self.session.table_schema(&alias).ok_or_else(|| {
                    PlanBindError::new(
                        ErrorCode::Internal,
                        format!("Registered Parquet scan '{alias}' has no schema"),
                    )
                })?;
                Ok((alias, schema))
            }
            ScanBinding::IcebergTable {
                location,
                snapshot_id,
            } => {
                self.check_location_access(location)?;
                let creds = self
                    .session
                    .credentials_for_location(location)
                    .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
                let alias = self.allocate_internal_alias("__plan_iceberg", scan_id)?;
                self.session
                    .register_iceberg_location(&alias, location, *snapshot_id, creds)
                    .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
                let schema = self.session.table_schema(&alias).ok_or_else(|| {
                    PlanBindError::new(
                        ErrorCode::Internal,
                        format!("Registered Iceberg scan '{alias}' has no schema"),
                    )
                })?;
                Ok((alias, schema))
            }
            ScanBinding::InlineArrow { arrow_ipc } => {
                let alias = self.allocate_internal_alias("__plan_inline", scan_id)?;
                let (schema, batches) = match self.session.remaining_table_bytes() {
                    Some(limit) => goose_io::arrow_ipc::decode_batches_from_arrow_ipc_with_limit(
                        std::io::Cursor::new(arrow_ipc),
                        limit,
                    ),
                    None => goose_io::arrow_ipc::decode_batches_from_arrow_ipc(
                        std::io::Cursor::new(arrow_ipc),
                    ),
                }
                .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
                self.session
                    .check_memory_table_size(&alias, &batches)
                    .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
                let source = MemoryTableSource::new(&alias, schema.clone(), batches)
                    .with_stage_budget(&mut self.stage_budget);
                self.session.register_table(&alias, Arc::new(source));
                Ok((alias, schema))
            }
            ScanBinding::UploadRef { upload_id } => {
                if upload_id.trim().is_empty() {
                    return Err(PlanBindError::invalid_request(
                        "UploadRef upload_id must not be empty",
                    ));
                }
                let alias = self.allocate_internal_alias("__plan_upload", scan_id)?;
                let Some(resolver) = self.upload_resolver.as_deref_mut() else {
                    return Err(PlanBindError::new(
                        ErrorCode::NotSupported,
                        "ScanBinding::UploadRef is only supported by the control-plane server",
                    ));
                };
                let source = resolver(&alias, upload_id)?;
                let schema = source.schema().clone();
                self.session.register_table(&alias, source);
                Ok((alias, schema))
            }
        }
    }

    fn udf_registry(&self) -> &UdfRegistry {
        self.session.config.udf_registry.as_ref()
    }

    fn statement_timestamp_micros(&self) -> Result<i64, PlanBindError> {
        let dur = self
            .session
            .global_context()
            .now_system_time()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| PlanBindError::invalid_request("System clock is before Unix epoch"))?;
        i64::try_from(dur.as_micros())
            .map_err(|_| PlanBindError::invalid_request("Statement timestamp out of range"))
    }
}

impl SessionContext {
    /// Resolves a table's authoritative schema using the same visibility and location checks
    /// as SQL binding, without synthesizing `LIMIT 0` queries.
    pub fn describe_table_schema(&self, name: &str) -> exn::Result<Option<Schema>, DataFrameError> {
        let _context = self.enter_context();
        <Self as SchemaProvider>::table_schema_checked(self, name).map_err(DataFrameError::from_sql)
    }

    /// Resolves a [`ScanBinding`]'s authoritative schema using the same location policy and
    /// catalog visibility checks as plan binding.
    pub fn describe_scan_schema(
        &mut self,
        binding: &ScanBinding,
    ) -> exn::Result<Option<Schema>, DataFrameError> {
        self.describe_scan_schema_with_upload_resolver(binding, None)
    }

    /// Same as [`Self::describe_scan_schema`], allowing the control plane to resolve
    /// [`ScanBinding::UploadRef`].
    pub fn describe_scan_schema_with_upload_resolver(
        &mut self,
        binding: &ScanBinding,
        upload_resolver: Option<UploadResolver<'_>>,
    ) -> exn::Result<Option<Schema>, DataFrameError> {
        let _context = self.enter_context();
        if let ScanBinding::CatalogTable {
            name,
            snapshot_id: None,
        } = binding
        {
            return self.describe_table_schema(name);
        }
        let stage_budget = self.default_inline_stage_budget();
        let mut bind_ctx = SessionPlanBindContext {
            session: self,
            stage_budget,
            upload_resolver,
            reserved_names: SessionPlanBindContext::collect_reserved_names(std::slice::from_ref(
                binding,
            )),
            allocated_aliases: HashSet::new(),
        };
        match bind_ctx.resolve_scan(0, binding) {
            Ok((_, schema)) => Ok(Some(schema)),
            Err(err) if err.code == ErrorCode::TableNotFound => Ok(None),
            Err(err) => Err(exn::Exn::new(DataFrameError::new(err.code, err.message))),
        }
    }

    /// Resolves all scan bindings in `envelope` on this session context, binds the plan
    /// authoritatively via `goose-plan`, and returns a `Phase::Bound`-verified [`LogicalPlan`].
    pub fn prepare_plan_envelope(
        &mut self,
        envelope: &PlanEnvelope,
    ) -> exn::Result<LogicalPlan, DataFrameError> {
        self.prepare_plan_envelope_with_stage_budget(envelope, self.default_inline_stage_budget())
    }

    /// Same as [`Self::prepare_plan_envelope`] with an explicit byte budget for inline Arrow
    /// scan payloads distributed to remote workers.
    pub fn prepare_plan_envelope_with_stage_budget(
        &mut self,
        envelope: &PlanEnvelope,
        stage_budget: usize,
    ) -> exn::Result<LogicalPlan, DataFrameError> {
        self.prepare_plan_envelope_with_upload_resolver(envelope, stage_budget, None)
    }

    /// Same as [`Self::prepare_plan_envelope_with_stage_budget`], allowing the control plane
    /// to resolve [`ScanBinding::UploadRef`] against staged uploads.
    pub fn prepare_plan_envelope_with_upload_resolver(
        &mut self,
        envelope: &PlanEnvelope,
        stage_budget: usize,
        upload_resolver: Option<UploadResolver<'_>>,
    ) -> exn::Result<LogicalPlan, DataFrameError> {
        let _context = self.enter_context();
        let reserved_names = SessionPlanBindContext::collect_reserved_names(&envelope.scans);
        let mut bind_ctx = SessionPlanBindContext {
            session: self,
            stage_budget,
            upload_resolver,
            reserved_names,
            allocated_aliases: HashSet::new(),
        };
        goose_plan::bind_plan(envelope, &mut bind_ctx)
            .map_err(|err| exn::Exn::new(DataFrameError::new(err.code, err.message)))
    }

    fn default_inline_stage_budget(&self) -> usize {
        self.config
            .memory_limit_bytes
            .map(|limit| (limit / 8).clamp(16 << 20, DEFAULT_INLINE_STAGE_BUDGET_BYTES))
            .unwrap_or(DEFAULT_INLINE_STAGE_BUDGET_BYTES)
    }

    /// Prepares a lazy streaming execution pipeline for an already-bound [`LogicalPlan`].
    pub fn prepare_logical_plan_stream(
        &self,
        plan: LogicalPlan,
        on_cancel: impl FnOnce(goose_exec::StreamCancelHandle) + Send + 'static,
    ) -> exn::Result<RecordBatchStream, DataFrameError> {
        PlannedQuery {
            ctx: self,
            plan,
            sink: None,
        }
        .prepare_lazy_stream(on_cancel)
    }
}
