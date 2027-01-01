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

//! Iterative, host-authoritative validation and binding from [`PlanEnvelope`] to a verified
//! [`LogicalPlan`].

use std::collections::HashSet;
use std::fmt;

use goose_common::ErrorCode;
use goose_function::FuncRegistry;
use goose_function::UdfRegistry;
use goose_ir::AggFunc;
use goose_ir::AggregateFunctionRef;
use goose_ir::DataType;
use goose_ir::Expr;
use goose_ir::Field;
use goose_ir::FunctionId;
use goose_ir::GroupingSet;
use goose_ir::JoinKind;
use goose_ir::LogicalPlan;
use goose_ir::ScalarFunc;
use goose_ir::ScalarValue;
use goose_ir::Schema;
use goose_ir::SortExpr;
use goose_ir::TableScanSpec;
use goose_ir::UntypedExpr;
use goose_ir::WindowExpr;
use goose_ir::WindowFunc;
use goose_ir::next_column_id;
use goose_optimizer::verify::Phase;
use goose_optimizer::verify::verify_plan;

use crate::wire::ExpectedField;
use crate::wire::ExprId;
use crate::wire::ExprNode;
use crate::wire::MAX_PLAN_EXPRS;
use crate::wire::MAX_PLAN_NODES;
use crate::wire::MAX_PLAN_SCANS;
use crate::wire::MAX_VALUES_CELLS;
use crate::wire::MAX_VALUES_ROWS;
use crate::wire::NodeId;
use crate::wire::PLAN_PROTOCOL_VERSION;
use crate::wire::PlanAggExpr;
use crate::wire::PlanEnvelope;
use crate::wire::PlanGroupExpr;
use crate::wire::PlanGroupingSet;
use crate::wire::PlanJoinKind;
use crate::wire::PlanLiteral;
use crate::wire::PlanNode;
use crate::wire::ScanBinding;

/// Error returned while validating or binding a [`PlanEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanBindError {
    pub code: ErrorCode,
    pub message: String,
}

impl PlanBindError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::InvalidRequest, message)
    }

    pub fn type_mismatch(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::TypeMismatch, message)
    }
}

impl fmt::Display for PlanBindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PlanBindError {}

/// Host callbacks required during [`bind_plan`].
pub trait PlanBindContext {
    /// Resolves a scan binding after host authorization and returns `(table_name, schema)`.
    fn resolve_scan(
        &mut self,
        scan_id: u32,
        binding: &ScanBinding,
    ) -> Result<(String, Schema), PlanBindError>;

    /// Startup-loaded external scalar registry used to re-bind `ExternalScalar` calls.
    fn udf_registry(&self) -> &UdfRegistry;

    /// Wall-clock statement timestamp in microseconds since Unix epoch, consulted lazily when
    /// binding `CURRENT_TIMESTAMP`, `NOW`, or `CURRENT_DATE` and
    /// `PlanOptions::statement_timestamp_micros` is unset.
    fn statement_timestamp_micros(&self) -> Result<i64, PlanBindError> {
        let dur = goose_ir::GlobalContext::current()
            .now_system_time()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| PlanBindError::invalid_request("System clock is before Unix epoch"))?;
        i64::try_from(dur.as_micros())
            .map_err(|_| PlanBindError::invalid_request("Statement timestamp out of range"))
    }
}

/// Validates and binds `envelope` into a host-verified [`LogicalPlan`].
///
/// All graph validation, cycle detection, and operator binding execute iteratively without
/// Rust call-stack recursion, so deep linear plan chains cannot overflow the stack.
pub fn bind_plan(
    envelope: &PlanEnvelope,
    ctx: &mut dyn PlanBindContext,
) -> Result<LogicalPlan, PlanBindError> {
    if envelope.protocol_version != PLAN_PROTOCOL_VERSION {
        return Err(PlanBindError::invalid_request(format!(
            "Unsupported plan protocol_version {}, expected {PLAN_PROTOCOL_VERSION}",
            envelope.protocol_version
        )));
    }
    if envelope.nodes.is_empty() {
        return Err(PlanBindError::invalid_request(
            "Plan envelope must contain at least one node",
        ));
    }
    if envelope.nodes.len() > MAX_PLAN_NODES {
        return Err(PlanBindError::invalid_request(format!(
            "Plan node count {} exceeds limit {MAX_PLAN_NODES}",
            envelope.nodes.len()
        )));
    }
    if envelope.exprs.len() > MAX_PLAN_EXPRS {
        return Err(PlanBindError::invalid_request(format!(
            "Plan expression count {} exceeds limit {MAX_PLAN_EXPRS}",
            envelope.exprs.len()
        )));
    }
    if envelope.scans.len() > MAX_PLAN_SCANS {
        return Err(PlanBindError::invalid_request(format!(
            "Plan scan count {} exceeds limit {MAX_PLAN_SCANS}",
            envelope.scans.len()
        )));
    }

    if let Some(tz) = envelope.options.session_timezone.as_deref() {
        goose_function::temporal::validate_time_zone(tz)
            .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
    }

    let root_idx = node_index(envelope.root, envelope.nodes.len())?;
    let topo = plan_postorder(&envelope.nodes, root_idx)?;

    // Resolve each referenced scan binding at most once.
    let mut resolved_scans: Vec<Option<(String, Schema)>> = vec![None; envelope.scans.len()];
    let mut bound_nodes: Vec<Option<LogicalPlan>> = vec![None; envelope.nodes.len()];
    let mut expr_scratch = ExprScratch::new(
        envelope.exprs.len(),
        StatementClock {
            explicit_micros: envelope.options.statement_timestamp_micros,
            cached_micros: None,
            session_timezone: envelope.options.session_timezone.as_deref(),
        },
    );

    for node_idx in topo {
        let plan = match &envelope.nodes[node_idx] {
            PlanNode::TableScan {
                scan_id,
                projection,
                expected_schema,
            } => {
                let scan_idx = usize::try_from(*scan_id).map_err(|_| {
                    PlanBindError::invalid_request(format!("Invalid scan_id {scan_id}"))
                })?;
                let binding = envelope.scans.get(scan_idx).ok_or_else(|| {
                    PlanBindError::invalid_request(format!(
                        "scan_id {scan_id} out of range (scans len {})",
                        envelope.scans.len()
                    ))
                })?;
                if resolved_scans[scan_idx].is_none() {
                    let resolved = ctx.resolve_scan(*scan_id, binding)?;
                    resolved_scans[scan_idx] = Some(resolved);
                }
                let (table_name, raw_schema) = resolved_scans[scan_idx]
                    .as_ref()
                    .expect("scan just resolved");
                bind_table_scan(
                    table_name,
                    raw_schema,
                    projection.as_deref(),
                    expected_schema.as_deref(),
                )?
            }
            PlanNode::Values { schema, rows } => bind_values(schema, rows)?,
            PlanNode::Filter { input, predicate } => {
                let input_plan = take_bound_node(&mut bound_nodes, *input)?;
                let input_schema = input_plan.schema();
                let mut pred = bind_expr(
                    &envelope.exprs,
                    *predicate,
                    &input_schema,
                    ctx,
                    &mut expr_scratch,
                )?;
                match pred.get_type() {
                    DataType::Boolean => {}
                    DataType::Null => {
                        pred = goose_function::coerce_to(pred, &DataType::Boolean);
                    }
                    other => {
                        return Err(PlanBindError::type_mismatch(format!(
                            "Filter predicate must be Boolean, got {other}"
                        )));
                    }
                }
                LogicalPlan::Filter {
                    input: Box::new(input_plan),
                    predicate: pred,
                }
            }
            PlanNode::Project { input, items } => {
                if items.is_empty() {
                    return Err(PlanBindError::invalid_request(
                        "Project must contain at least one item",
                    ));
                }
                let input_plan = take_bound_node(&mut bound_nodes, *input)?;
                let input_schema = input_plan.schema();
                let mut exprs = Vec::with_capacity(items.len());
                let mut fields = Vec::with_capacity(items.len());
                for item in items {
                    let typed = bind_expr(
                        &envelope.exprs,
                        item.expr,
                        &input_schema,
                        ctx,
                        &mut expr_scratch,
                    )?;
                    let data_type = typed.get_type();
                    let nullable = typed.nullable(&input_schema);
                    fields.push(
                        Field::new(&item.alias, data_type, nullable).with_id(next_column_id()),
                    );
                    exprs.push(typed);
                }
                LogicalPlan::Project {
                    input: Box::new(input_plan),
                    exprs,
                    schema: Schema::new(fields),
                }
            }
            PlanNode::Aggregate {
                input,
                group_exprs,
                aggr_exprs,
                grouping_sets,
                default_groups,
            } => {
                let input_plan = take_bound_node(&mut bound_nodes, *input)?;
                bind_aggregate(
                    input_plan,
                    group_exprs,
                    aggr_exprs,
                    grouping_sets,
                    default_groups,
                    &envelope.exprs,
                    ctx,
                    &mut expr_scratch,
                )?
            }
            PlanNode::Join {
                left,
                right,
                kind,
                condition,
            } => {
                let left_plan = take_bound_node(&mut bound_nodes, *left)?;
                let right_plan = take_bound_node(&mut bound_nodes, *right)?;
                bind_join(
                    left_plan,
                    right_plan,
                    *kind,
                    *condition,
                    &envelope.exprs,
                    ctx,
                    &mut expr_scratch,
                )?
            }
            PlanNode::Limit { input, skip, fetch } => {
                let input_plan = take_bound_node(&mut bound_nodes, *input)?;
                LogicalPlan::Limit {
                    input: Box::new(input_plan),
                    skip: *skip,
                    fetch: *fetch,
                }
            }
            PlanNode::Sort { input, exprs } => {
                let input_plan = take_bound_node(&mut bound_nodes, *input)?;
                let input_schema = input_plan.schema();
                let mut sort_exprs = Vec::with_capacity(exprs.len());
                for key in exprs {
                    let typed = bind_expr(
                        &envelope.exprs,
                        key.expr,
                        &input_schema,
                        ctx,
                        &mut expr_scratch,
                    )?;
                    sort_exprs.push(SortExpr::new(typed, key.asc, key.nulls_first));
                }
                LogicalPlan::Sort {
                    input: Box::new(input_plan),
                    exprs: sort_exprs,
                }
            }
            PlanNode::RowNumber {
                input,
                order_by,
                alias,
            } => {
                if alias.is_empty() {
                    return Err(PlanBindError::invalid_request(
                        "RowNumber alias must not be empty",
                    ));
                }
                let input_plan = take_bound_node(&mut bound_nodes, *input)?;
                let input_schema = input_plan.schema();
                if input_schema.index_of(alias).is_some() {
                    return Err(PlanBindError::invalid_request(format!(
                        "RowNumber alias '{alias}' conflicts with existing input column"
                    )));
                }
                let mut sort_exprs = Vec::with_capacity(order_by.len());
                for key in order_by {
                    let typed = bind_expr(
                        &envelope.exprs,
                        key.expr,
                        &input_schema,
                        ctx,
                        &mut expr_scratch,
                    )?;
                    sort_exprs.push(SortExpr::new(typed, key.asc, key.nulls_first));
                }
                let rn_field =
                    Field::new(alias, DataType::Int64, false).with_id(next_column_id());
                let mut win_schema = input_schema;
                win_schema.fields.push(rn_field);
                let window = WindowExpr {
                    func: WindowFunc::RowNumber,
                    args: Vec::new(),
                    partition_by: Vec::new(),
                    order_by: sort_exprs,
                    frame: None,
                    filter: None,
                    ignore_nulls: false,
                    data_type: DataType::Int64,
                };
                LogicalPlan::Window {
                    input: Box::new(input_plan),
                    window_exprs: vec![window],
                    partition_limit: None,
                    schema: win_schema,
                }
            }
            PlanNode::Union { inputs } => {
                if inputs.is_empty() {
                    return Err(PlanBindError::invalid_request(
                        "Union requires at least one input",
                    ));
                }
                let mut children = Vec::with_capacity(inputs.len());
                for &child_id in inputs {
                    children.push(take_bound_node(&mut bound_nodes, child_id)?);
                }
                bind_union(children)?
            }
        };
        bound_nodes[node_idx] = Some(plan);
    }

    let logical = bound_nodes[root_idx]
        .take()
        .ok_or_else(|| PlanBindError::invalid_request("Root plan node was not bound"))?;

    verify_plan(&logical, Phase::Bound).map_err(|err| {
        PlanBindError::new(
            ErrorCode::InvalidRequest,
            format!("Bound plan failed verification: {err}"),
        )
    })?;

    Ok(logical)
}

fn node_index(id: NodeId, len: usize) -> Result<usize, PlanBindError> {
    let idx = usize::try_from(id.0)
        .map_err(|_| PlanBindError::invalid_request(format!("Invalid node id {}", id.0)))?;
    if idx >= len {
        return Err(PlanBindError::invalid_request(format!(
            "NodeId({}) out of range (nodes len {len})",
            id.0
        )));
    }
    Ok(idx)
}

fn expr_index(id: ExprId, len: usize) -> Result<usize, PlanBindError> {
    let idx = usize::try_from(id.0)
        .map_err(|_| PlanBindError::invalid_request(format!("Invalid expr id {}", id.0)))?;
    if idx >= len {
        return Err(PlanBindError::invalid_request(format!(
            "ExprId({}) out of range (exprs len {len})",
            id.0
        )));
    }
    Ok(idx)
}

fn take_bound_node(
    bound: &mut [Option<LogicalPlan>],
    id: NodeId,
) -> Result<LogicalPlan, PlanBindError> {
    let idx = node_index(id, bound.len())?;
    bound[idx].take().ok_or_else(|| {
        PlanBindError::invalid_request(format!("NodeId({}) referenced more than once", id.0))
    })
}

/// Iterative post-order traversal of the relational operator table.
/// Rejects cycles, out-of-range indices, and shared (multi-parent) relational subtrees so
/// materialization cannot blow up exponentially.
fn plan_postorder(nodes: &[PlanNode], root: usize) -> Result<Vec<usize>, PlanBindError> {
    // 0 = unvisited, 1 = on stack (visiting), 2 = finished
    let mut state = vec![0u8; nodes.len()];
    let mut order = Vec::new();
    let mut stack: Vec<(usize, bool)> = vec![(root, false)];

    while let Some((idx, expanded)) = stack.pop() {
        if expanded {
            state[idx] = 2;
            order.push(idx);
            continue;
        }
        match state[idx] {
            1 => {
                return Err(PlanBindError::invalid_request(format!(
                    "Cycle detected at NodeId({idx})"
                )));
            }
            2 => {
                return Err(PlanBindError::invalid_request(format!(
                    "Shared relational NodeId({idx}) is not allowed in tree plans"
                )));
            }
            _ => {}
        }
        state[idx] = 1;
        stack.push((idx, true));

        let mut push_child = |child: NodeId| -> Result<(), PlanBindError> {
            let child_idx = node_index(child, nodes.len())?;
            match state[child_idx] {
                1 => {
                    return Err(PlanBindError::invalid_request(format!(
                        "Cycle detected at NodeId({child_idx})"
                    )));
                }
                2 => {
                    return Err(PlanBindError::invalid_request(format!(
                        "Shared relational NodeId({child_idx}) is not allowed in tree plans"
                    )));
                }
                _ => {}
            }
            stack.push((child_idx, false));
            Ok(())
        };

        match &nodes[idx] {
            PlanNode::TableScan { .. } | PlanNode::Values { .. } => {}
            PlanNode::Filter { input, .. }
            | PlanNode::Project { input, .. }
            | PlanNode::Aggregate { input, .. }
            | PlanNode::Limit { input, .. }
            | PlanNode::Sort { input, .. }
            | PlanNode::RowNumber { input, .. } => {
                push_child(*input)?;
            }
            PlanNode::Join { left, right, .. } => {
                push_child(*right)?;
                push_child(*left)?;
            }
            PlanNode::Union { inputs } => {
                for &child in inputs.iter().rev() {
                    push_child(child)?;
                }
            }
        }
    }
    Ok(order)
}

fn bind_table_scan(
    table_name: &str,
    raw_schema: &Schema,
    projection: Option<&[usize]>,
    expected_schema: Option<&[ExpectedField]>,
) -> Result<LogicalPlan, PlanBindError> {
    let mut fields = Vec::with_capacity(raw_schema.len());
    for field in &raw_schema.fields {
        let mut bound = field.clone().with_id(next_column_id());
        if bound.qualifier.is_none() {
            bound.qualifier = Some(table_name.to_owned());
        }
        fields.push(bound);
    }
    let bound_schema = Schema::new(fields);

    if let Some(proj) = projection {
        let mut seen = HashSet::with_capacity(proj.len());
        for &col_idx in proj {
            if col_idx >= bound_schema.len() {
                return Err(PlanBindError::invalid_request(format!(
                    "TableScan projection index {col_idx} out of range for table '{table_name}' (width {})",
                    bound_schema.len()
                )));
            }
            if !seen.insert(col_idx) {
                return Err(PlanBindError::invalid_request(format!(
                    "Duplicate TableScan projection index {col_idx} for table '{table_name}'"
                )));
            }
        }
    }

    let spec = TableScanSpec {
        table_name: table_name.to_owned(),
        schema: bound_schema,
        projection: projection.map(ToOwned::to_owned),
        filters: Vec::new(),
        key_sets: Vec::new(),
        limit: None,
    };

    let output_schema = spec
        .try_projected_schema()
        .map_err(|e| PlanBindError::invalid_request(e.to_string()))?;

    if let Some(expected) = expected_schema {
        if expected.len() != output_schema.len() {
            return Err(PlanBindError::type_mismatch(format!(
                "TableScan '{table_name}' expected {} columns, resolved {}",
                expected.len(),
                output_schema.len()
            )));
        }
        for (idx, (exp, actual)) in expected.iter().zip(&output_schema.fields).enumerate() {
            let exp_ty = exp.data_type.to_ir()?;
            if exp.name != actual.name {
                return Err(PlanBindError::type_mismatch(format!(
                    "TableScan '{table_name}' column {idx} expected name '{}', resolved '{}'",
                    exp.name, actual.name
                )));
            }
            if exp_ty != actual.data_type {
                return Err(PlanBindError::type_mismatch(format!(
                    "TableScan '{table_name}' column {idx} ('{}') expected type {exp_ty}, resolved {}",
                    exp.name, actual.data_type
                )));
            }
            if !exp.nullable && actual.nullable {
                return Err(PlanBindError::type_mismatch(format!(
                    "TableScan '{table_name}' column {idx} ('{}') expected NOT NULL, resolved nullable",
                    exp.name
                )));
            }
        }
    }

    Ok(LogicalPlan::TableScan(spec))
}

fn bind_values(
    plan_fields: &[crate::wire::PlanField],
    plan_rows: &[Vec<PlanLiteral>],
) -> Result<LogicalPlan, PlanBindError> {
    if plan_fields.is_empty() {
        return Err(PlanBindError::invalid_request(
            "Values schema must contain at least one field",
        ));
    }
    if plan_rows.len() > MAX_VALUES_ROWS {
        return Err(PlanBindError::invalid_request(format!(
            "Values row count {} exceeds limit {MAX_VALUES_ROWS}",
            plan_rows.len()
        )));
    }
    let total_cells = plan_rows.len().saturating_mul(plan_fields.len());
    if total_cells > MAX_VALUES_CELLS {
        return Err(PlanBindError::invalid_request(format!(
            "Values cell count {total_cells} exceeds limit {MAX_VALUES_CELLS}"
        )));
    }
    let mut fields = Vec::with_capacity(plan_fields.len());
    for pf in plan_fields {
        let dt = pf.data_type.to_ir()?;
        fields.push(Field::new(&pf.name, dt, pf.nullable).with_id(next_column_id()));
    }
    let schema = Schema::new(fields);
    let mut rows = Vec::with_capacity(plan_rows.len());
    for (row_idx, plan_row) in plan_rows.iter().enumerate() {
        if plan_row.len() != schema.len() {
            return Err(PlanBindError::invalid_request(format!(
                "Values row {row_idx} width {} does not match schema width {}",
                plan_row.len(),
                schema.len()
            )));
        }
        let mut row = Vec::with_capacity(schema.len());
        for (col_idx, (lit, field)) in plan_row.iter().zip(&schema.fields).enumerate() {
            let mut val = literal_to_ir(lit)?;
            if val.is_null() {
                if !field.nullable {
                    return Err(PlanBindError::type_mismatch(format!(
                        "Values row {row_idx} column {col_idx} ('{}') is NULL in a NOT NULL field",
                        field.name
                    )));
                }
                if matches!(val, ScalarValue::Null(DataType::Null)) {
                    val = ScalarValue::Null(field.data_type.clone());
                }
            }
            if val.data_type() != field.data_type {
                return Err(PlanBindError::type_mismatch(format!(
                    "Values row {row_idx} column {col_idx} ('{}') has type {}, expected {}",
                    field.name,
                    val.data_type(),
                    field.data_type
                )));
            }
            row.push(val);
        }
        rows.push(row);
    }
    Ok(LogicalPlan::Values { schema, rows })
}

fn bind_union(mut inputs: Vec<LogicalPlan>) -> Result<LogicalPlan, PlanBindError> {
    let first_schema = inputs[0].schema();
    let width = first_schema.len();
    let mut common_types: Vec<DataType> = first_schema
        .fields
        .iter()
        .map(|f| f.data_type.clone())
        .collect();
    let mut nullable: Vec<bool> = first_schema.fields.iter().map(|f| f.nullable).collect();

    for (input_idx, plan) in inputs.iter().enumerate().skip(1) {
        let s = plan.schema();
        if s.len() != width {
            return Err(PlanBindError::type_mismatch(format!(
                "Union input {input_idx} width {} does not match first input width {width}",
                s.len()
            )));
        }
        for (col_idx, field) in s.fields.iter().enumerate() {
            nullable[col_idx] |= field.nullable;
            if common_types[col_idx] != field.data_type {
                let super_ty = DataType::super_type(&common_types[col_idx], &field.data_type)
                    .ok_or_else(|| {
                        PlanBindError::type_mismatch(format!(
                            "Union input {input_idx} column {col_idx} type {} is incompatible with {}",
                            field.data_type, common_types[col_idx]
                        ))
                    })?;
                common_types[col_idx] = super_ty;
            }
        }
    }

    for plan in &mut inputs {
        let s = plan.schema();
        let needs_cast = s
            .fields
            .iter()
            .zip(&common_types)
            .any(|(f, target)| f.data_type != *target);
        if needs_cast {
            let mut exprs = Vec::with_capacity(width);
            let mut fields = Vec::with_capacity(width);
            for (field, target) in s.fields.iter().zip(&common_types) {
                let col = goose_ir::col_ref(field);
                let expr = goose_function::coerce_to(col, target);
                let null = expr.nullable(&s);
                fields.push(Field::new(&field.name, expr.get_type(), null).with_id(next_column_id()));
                exprs.push(expr);
            }
            let child = std::mem::replace(
                plan,
                LogicalPlan::Values {
                    schema: Schema::empty(),
                    rows: Vec::new(),
                },
            );
            *plan = LogicalPlan::Project {
                input: Box::new(child),
                exprs,
                schema: Schema::new(fields),
            };
        }
    }

    let out_fields: Vec<Field> = first_schema
        .fields
        .iter()
        .enumerate()
        .map(|(idx, f)| {
            let out_nullable = inputs
                .iter()
                .any(|p| p.schema().field(idx).nullable)
                || nullable[idx];
            Field::new(&f.name, common_types[idx].clone(), out_nullable).with_id(next_column_id())
        })
        .collect();

    Ok(LogicalPlan::Union {
        inputs,
        schema: Schema::new(out_fields),
    })
}

fn bind_join(
    left_plan: LogicalPlan,
    right_plan: LogicalPlan,
    kind: PlanJoinKind,
    condition: Option<ExprId>,
    exprs: &[ExprNode],
    ctx: &dyn PlanBindContext,
    scratch: &mut ExprScratch<'_>,
) -> Result<LogicalPlan, PlanBindError> {
    if kind == PlanJoinKind::Cross && condition.is_some() {
        return Err(PlanBindError::invalid_request(
            "Cross join must not specify a join condition",
        ));
    }

    let left_schema = left_plan.schema();
    let right_schema = right_plan.schema();
    let combined_schema = left_schema.merge(&right_schema);

    let bound_condition = condition
        .map(|cond_id| {
            let pred = bind_expr(exprs, cond_id, &combined_schema, ctx, scratch)?;
            match pred.get_type() {
                DataType::Boolean => Ok(pred),
                DataType::Null => Ok(goose_function::coerce_to(pred, &DataType::Boolean)),
                other => Err(PlanBindError::type_mismatch(format!(
                    "Join condition must be Boolean, got {other}"
                ))),
            }
        })
        .transpose()?;

    let join_type = kind.to_ir();
    let out_fields = join_type.output_columns(
        left_schema.fields,
        right_schema.fields.iter().cloned(),
        |f| f.nullable = true,
    );

    Ok(LogicalPlan::Join {
        left: Box::new(left_plan),
        right: Box::new(right_plan),
        kind: JoinKind::Regular(join_type),
        condition: bound_condition,
        schema: Schema::new(out_fields),
    })
}

#[allow(clippy::too_many_arguments)]
fn bind_aggregate(
    input_plan: LogicalPlan,
    group_exprs: &[PlanGroupExpr],
    aggr_exprs: &[PlanAggExpr],
    grouping_sets: &[PlanGroupingSet],
    default_groups: &[Vec<PlanLiteral>],
    exprs: &[ExprNode],
    ctx: &dyn PlanBindContext,
    scratch: &mut ExprScratch<'_>,
) -> Result<LogicalPlan, PlanBindError> {
    if group_exprs.is_empty() && aggr_exprs.is_empty() {
        return Err(PlanBindError::invalid_request(
            "Aggregate must contain at least one group_expr or aggr_expr",
        ));
    }
    if default_groups.len() > MAX_VALUES_ROWS {
        return Err(PlanBindError::invalid_request(format!(
            "Aggregate default_groups count {} exceeds limit {MAX_VALUES_ROWS}",
            default_groups.len()
        )));
    }
    let input_schema = input_plan.schema();
    let udf_registry = ctx.udf_registry();

    let mut bound_groups = Vec::with_capacity(group_exprs.len());
    for g in group_exprs {
        let typed = bind_expr(exprs, g.expr, &input_schema, ctx, scratch)?;
        bound_groups.push(typed);
    }

    let ir_sets: Vec<GroupingSet> = grouping_sets
        .iter()
        .map(|s| GroupingSet {
            id: s.id,
            keys: s.keys.clone(),
        })
        .collect();

    let mut bound_aggrs = Vec::with_capacity(aggr_exprs.len());
    for agg in aggr_exprs {
        let typed = match agg {
            PlanAggExpr::Builtin {
                func,
                args,
                distinct,
                filter,
                ignore_nulls,
                ..
            } => {
                let desc = FuncRegistry::get().lookup_sql_aggregate(func).ok_or_else(|| {
                    PlanBindError::invalid_request(format!(
                        "Unknown builtin aggregate function '{func}'"
                    ))
                })?;
                let mut bound_args = Vec::with_capacity(args.len());
                for &arg_id in args {
                    let arg = bind_expr(exprs, arg_id, &input_schema, ctx, scratch)?;
                    bound_args.push(UntypedExpr::from(arg));
                }
                let bound_filter = filter
                    .map(|f_id| {
                        bind_expr(exprs, f_id, &input_schema, ctx, scratch)
                            .map(|e| Box::new(UntypedExpr::from(e)))
                    })
                    .transpose()?;
                let untyped = UntypedExpr::Aggregate {
                    func: AggregateFunctionRef::Builtin(desc.func),
                    args: bound_args,
                    order_by: Vec::new(),
                    distinct: *distinct,
                    ignore_nulls: *ignore_nulls,
                    limit: None,
                    filter: bound_filter,
                };
                goose_function::type_check_with(untyped, &input_schema, udf_registry)
                    .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?
            }
            PlanAggExpr::External {
                namespace,
                name,
                version,
                payload,
                args,
                distinct,
                filter,
                ..
            } => {
                if *distinct {
                    return Err(PlanBindError::new(
                        ErrorCode::NotSupported,
                        "DISTINCT is not supported for external aggregates",
                    ));
                }
                let id = FunctionId::new(namespace, name, *version);
                let mut typed_args = Vec::with_capacity(args.len());
                for &arg_id in args {
                    typed_args.push(bind_expr(exprs, arg_id, &input_schema, ctx, scratch)?);
                }
                let call = udf_registry
                    .bind_agg_payload(&id, &mut typed_args, payload.clone())
                    .map_err(|e| PlanBindError::new(e.code, e.message))?;
                let bound_filter = filter
                    .map(|f_id| {
                        bind_expr(exprs, f_id, &input_schema, ctx, scratch)
                            .map(|e| Box::new(UntypedExpr::from(e)))
                    })
                    .transpose()?;
                let untyped = UntypedExpr::Aggregate {
                    func: AggregateFunctionRef::External(Box::new(call)),
                    args: typed_args.into_iter().map(UntypedExpr::from).collect(),
                    order_by: Vec::new(),
                    distinct: false,
                    ignore_nulls: false,
                    limit: None,
                    filter: bound_filter,
                };
                goose_function::type_check_with(untyped, &input_schema, udf_registry)
                    .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?
            }
        };
        bound_aggrs.push(typed);
    }

    let mut key_fields = Vec::with_capacity(bound_groups.len() + usize::from(!ir_sets.is_empty()));
    for (i, (expr, g)) in bound_groups.iter().zip(group_exprs).enumerate() {
        let rolled_up = !ir_sets.is_empty() && ir_sets.iter().any(|s| !s.keys.contains(&i));
        let nullable = expr.nullable(&input_schema) || rolled_up;
        key_fields.push(Field::new(&g.alias, expr.get_type(), nullable).with_id(next_column_id()));
    }
    if !ir_sets.is_empty() {
        key_fields.push(Field::new("grouping_set_id", DataType::Int64, false).with_id(next_column_id()));
    }

    let mut bound_defaults = Vec::with_capacity(default_groups.len());
    for (row_idx, row) in default_groups.iter().enumerate() {
        if row.len() != key_fields.len() {
            return Err(PlanBindError::invalid_request(format!(
                "Aggregate default_groups row {row_idx} width {} does not match key width {}",
                row.len(),
                key_fields.len()
            )));
        }
        let mut ir_row = Vec::with_capacity(row.len());
        for (col_idx, (lit, field)) in row.iter().zip(&key_fields).enumerate() {
            let mut val = literal_to_ir(lit)?;
            if val.is_null() {
                if !field.nullable {
                    return Err(PlanBindError::type_mismatch(format!(
                        "Aggregate default_groups row {row_idx} col {col_idx} is NULL in a NOT NULL key field"
                    )));
                }
                if matches!(val, ScalarValue::Null(DataType::Null)) {
                    val = ScalarValue::Null(field.data_type.clone());
                }
            }
            if val.data_type() != field.data_type {
                return Err(PlanBindError::type_mismatch(format!(
                    "Aggregate default_groups row {row_idx} col {col_idx} has type {}, expected {}",
                    val.data_type(),
                    field.data_type
                )));
            }
            ir_row.push(val);
        }
        bound_defaults.push(ir_row);
    }

    let grouped = !bound_groups.is_empty()
        && bound_defaults.is_empty()
        && ir_sets.iter().all(|s| !s.keys.is_empty());

    let mut out_fields = Vec::with_capacity(key_fields.len() + bound_aggrs.len());
    out_fields.extend(key_fields);
    for (expr, agg) in bound_aggrs.iter().zip(aggr_exprs) {
        let nullable = match expr {
            Expr::Aggregate {
                func:
                    AggregateFunctionRef::Builtin(
                        AggFunc::Sum
                        | AggFunc::Min
                        | AggFunc::Max
                        | AggFunc::Avg
                        | AggFunc::AnyValue,
                    ),
                args,
                filter: None,
                ..
            } if grouped => args.iter().any(|arg| arg.nullable(&input_schema)),
            _ => expr.nullable(&input_schema),
        };
        out_fields.push(Field::new(agg.alias(), expr.get_type(), nullable).with_id(next_column_id()));
    }
    let out_schema = Schema::new(out_fields);

    goose_ir::plan::validate_default_groups_with_sets(
        &bound_defaults,
        &bound_groups,
        &ir_sets,
        &input_schema,
        &out_schema,
    )
    .map_err(|e| PlanBindError::invalid_request(e.to_string()))?;

    Ok(LogicalPlan::Aggregate {
        default_groups: bound_defaults,
        input: Box::new(input_plan),
        group_exprs: bound_groups,
        grouping_sets: ir_sets,
        aggr_exprs: bound_aggrs,
        schema: out_schema,
    })
}

fn literal_to_ir(lit: &PlanLiteral) -> Result<ScalarValue, PlanBindError> {
    match lit {
        PlanLiteral::Null(ty) => {
            let dt = ty.to_ir()?;
            Ok(ScalarValue::Null(dt))
        }
        PlanLiteral::Boolean(v) => Ok(ScalarValue::Boolean(*v)),
        PlanLiteral::Int8(v) => Ok(ScalarValue::Int8(*v)),
        PlanLiteral::Int16(v) => Ok(ScalarValue::Int16(*v)),
        PlanLiteral::Int32(v) => Ok(ScalarValue::Int32(*v)),
        PlanLiteral::Int64(v) => Ok(ScalarValue::Int64(*v)),
        PlanLiteral::UInt8(v) => Ok(ScalarValue::UInt8(*v)),
        PlanLiteral::UInt16(v) => Ok(ScalarValue::UInt16(*v)),
        PlanLiteral::UInt32(v) => Ok(ScalarValue::UInt32(*v)),
        PlanLiteral::UInt64(v) => Ok(ScalarValue::UInt64(*v)),
        PlanLiteral::Float32(v) => Ok(ScalarValue::Float32(v.to_f32()?)),
        PlanLiteral::Float64(v) => Ok(ScalarValue::Float64(v.to_f64()?)),
        PlanLiteral::Decimal128 {
            value,
            precision,
            scale,
        } => {
            let dt = goose_ir::decimal::decimal_type(i32::from(*precision), i32::from(*scale))
                .map_err(|e| PlanBindError::invalid_request(e.to_string()))?;
            let DataType::Decimal(p, s) = dt else {
                unreachable!("decimal_type returns Decimal");
            };
            let unscaled = value.parse::<i128>().map_err(|e| {
                PlanBindError::invalid_request(format!("Invalid decimal value '{value}': {e}"))
            })?;
            goose_ir::decimal::checked_coefficient(unscaled, p, s)
                .map_err(|e| PlanBindError::invalid_request(e.to_string()))?;
            Ok(ScalarValue::Decimal128(unscaled, p, s))
        }
        PlanLiteral::Utf8(v) => Ok(ScalarValue::Utf8(v.clone())),
        PlanLiteral::Binary(v) => Ok(ScalarValue::Binary(v.clone())),
        PlanLiteral::Date32(v) => Ok(ScalarValue::Date32(*v)),
        PlanLiteral::TimestampMicros(v) => Ok(ScalarValue::TimestampMicros(*v)),
        PlanLiteral::Variant(json) => {
            let val = goose_ir::variant::parse_json(json).map_err(|e| {
                PlanBindError::invalid_request(format!("Invalid Variant JSON literal: {e}"))
            })?;
            Ok(ScalarValue::Variant(val))
        }
    }
}

struct StatementClock<'a> {
    explicit_micros: Option<i64>,
    cached_micros: Option<i64>,
    session_timezone: Option<&'a str>,
}

impl StatementClock<'_> {
    fn resolve_micros(&mut self, ctx: &dyn PlanBindContext) -> Result<i64, PlanBindError> {
        if let Some(ts) = self.explicit_micros {
            return Ok(ts);
        }
        if let Some(ts) = self.cached_micros {
            return Ok(ts);
        }
        let ts = ctx.statement_timestamp_micros()?;
        self.cached_micros = Some(ts);
        Ok(ts)
    }
}

/// Reusable O(visited) scratch state for binding expressions without per-expression
/// full-table allocation.
struct ExprScratch<'a> {
    state: Vec<u8>,
    built: Vec<Option<UntypedExpr>>,
    order: Vec<usize>,
    stack: Vec<(usize, bool)>,
    clock: StatementClock<'a>,
}

impl<'a> ExprScratch<'a> {
    fn new(len: usize, clock: StatementClock<'a>) -> Self {
        Self {
            state: vec![0u8; len],
            built: vec![None; len],
            order: Vec::new(),
            stack: Vec::new(),
            clock,
        }
    }

    fn reset(&mut self) {
        for &idx in &self.order {
            self.state[idx] = 0;
            self.built[idx] = None;
        }
        for &(idx, _) in &self.stack {
            self.state[idx] = 0;
            self.built[idx] = None;
        }
        self.order.clear();
        self.stack.clear();
    }
}

/// Validates and lowers one root [`ExprId`] iteratively into a host-typed [`Expr`].
fn bind_expr(
    exprs: &[ExprNode],
    root: ExprId,
    schema: &Schema,
    ctx: &dyn PlanBindContext,
    scratch: &mut ExprScratch<'_>,
) -> Result<Expr, PlanBindError> {
    scratch.reset();
    let root_idx = expr_index(root, exprs.len())?;
    let res = bind_expr_inner(exprs, root_idx, schema, ctx, scratch);
    scratch.reset();
    res
}

fn bind_expr_inner(
    exprs: &[ExprNode],
    root_idx: usize,
    schema: &Schema,
    ctx: &dyn PlanBindContext,
    scratch: &mut ExprScratch<'_>,
) -> Result<Expr, PlanBindError> {
    let udf_registry = ctx.udf_registry();
    expr_postorder(exprs, root_idx, scratch)?;

    for i in 0..scratch.order.len() {
        let idx = scratch.order[i];
        let untyped = match &exprs[idx] {
            ExprNode::Column { index } => {
                let field = schema.fields.get(*index).ok_or_else(|| {
                    PlanBindError::invalid_request(format!(
                        "Column index {index} out of range (schema width {})",
                        schema.len()
                    ))
                })?;
                UntypedExpr::Column {
                    id: field.column_id(),
                    qualifier: field.qualifier.clone(),
                    name: field.name.clone(),
                }
            }
            ExprNode::Literal { value: lit } => UntypedExpr::Literal(literal_to_ir(lit)?),
            ExprNode::Binary { left, op, right } => UntypedExpr::BinaryExpr {
                left: Box::new(take_expr(&mut scratch.built, *left)?),
                op: op.to_ir(),
                right: Box::new(take_expr(&mut scratch.built, *right)?),
            },
            ExprNode::Unary { op, expr } => UntypedExpr::UnaryExpr {
                op: op.to_ir(),
                expr: Box::new(take_expr(&mut scratch.built, *expr)?),
            },
            ExprNode::Cast {
                expr,
                data_type,
                try_cast,
            } => {
                let target = data_type.to_ir()?;
                let child = Box::new(take_expr(&mut scratch.built, *expr)?);
                if *try_cast {
                    UntypedExpr::TryCast {
                        expr: child,
                        data_type: target,
                    }
                } else {
                    UntypedExpr::Cast {
                        expr: child,
                        data_type: target,
                    }
                }
            }
            ExprNode::Try { expr } => {
                UntypedExpr::Try(Box::new(take_expr(&mut scratch.built, *expr)?))
            }
            ExprNode::Case {
                operand,
                when_then,
                else_expr,
            } => {
                if when_then.is_empty() {
                    return Err(PlanBindError::invalid_request(
                        "Case expression requires at least one WHEN branch",
                    ));
                }
                let op = operand
                    .map(|id| take_expr(&mut scratch.built, id).map(Box::new))
                    .transpose()?;
                let mut pairs = Vec::with_capacity(when_then.len());
                for &(w, t) in when_then {
                    pairs.push((
                        take_expr(&mut scratch.built, w)?,
                        take_expr(&mut scratch.built, t)?,
                    ));
                }
                let el = else_expr
                    .map(|id| take_expr(&mut scratch.built, id).map(Box::new))
                    .transpose()?;
                UntypedExpr::Case {
                    operand: op,
                    when_then: pairs,
                    else_expr: el,
                }
            }
            ExprNode::IsNull { expr } => {
                UntypedExpr::IsNull(Box::new(take_expr(&mut scratch.built, *expr)?))
            }
            ExprNode::IsNotNull { expr } => {
                UntypedExpr::IsNotNull(Box::new(take_expr(&mut scratch.built, *expr)?))
            }
            ExprNode::Between {
                expr,
                negated,
                low,
                high,
            } => UntypedExpr::Between {
                expr: Box::new(take_expr(&mut scratch.built, *expr)?),
                negated: *negated,
                low: Box::new(take_expr(&mut scratch.built, *low)?),
                high: Box::new(take_expr(&mut scratch.built, *high)?),
            },
            ExprNode::InList {
                expr,
                list,
                negated,
            } => {
                let target = Box::new(take_expr(&mut scratch.built, *expr)?);
                let mut items = Vec::with_capacity(list.len());
                for &item_id in list {
                    items.push(take_expr(&mut scratch.built, item_id)?);
                }
                UntypedExpr::InList {
                    expr: target,
                    list: items,
                    negated: *negated,
                }
            }
            ExprNode::ScalarFunction { name, args } => {
                if name.eq_ignore_ascii_case("CURRENT_TIMESTAMP")
                    || name.eq_ignore_ascii_case("NOW")
                    || name.eq_ignore_ascii_case("CURRENT_DATE")
                {
                    if !args.is_empty() {
                        return Err(PlanBindError::invalid_request(format!(
                            "Scalar function '{name}' expects 0 arguments, got {}",
                            args.len()
                        )));
                    }
                    let ts = scratch.clock.resolve_micros(ctx)?;
                    if name.eq_ignore_ascii_case("CURRENT_DATE") {
                        let day = goose_function::temporal::date32_in_time_zone(
                            ts,
                            scratch.clock.session_timezone,
                        )
                        .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
                        UntypedExpr::Literal(ScalarValue::Date32(day))
                    } else {
                        UntypedExpr::Literal(ScalarValue::TimestampMicros(ts))
                    }
                } else {
                    let func = ScalarFunc::from_name(name)
                        .or_else(|| ScalarFunc::from_name(&name.to_ascii_uppercase()))
                        .ok_or_else(|| {
                            PlanBindError::invalid_request(format!(
                                "Unknown scalar function '{name}'"
                            ))
                        })?;
                    if matches!(
                        func,
                        ScalarFunc::Unnest
                            | ScalarFunc::SamplePriority
                            | ScalarFunc::Range
                            | ScalarFunc::GenerateSeries
                    ) {
                        return Err(PlanBindError::invalid_request(format!(
                            "Scalar function '{name}' is not allowed in scalar expression position"
                        )));
                    }
                    let mut bound_args = Vec::with_capacity(args.len());
                    for &arg_id in args {
                        bound_args.push(take_expr(&mut scratch.built, arg_id)?);
                    }
                    UntypedExpr::ScalarFunction {
                        func,
                        args: bound_args,
                    }
                }
            }
            ExprNode::ExternalScalar {
                namespace,
                name,
                version,
                payload,
                args,
            } => {
                let id = FunctionId::new(namespace, name, *version);
                let mut typed_args = Vec::with_capacity(args.len());
                for &arg_id in args {
                    let arg_untyped = take_expr(&mut scratch.built, arg_id)?;
                    let typed = goose_function::type_check_with(arg_untyped, schema, udf_registry)
                        .map_err(|e| PlanBindError::new(e.code, e.message.clone()))?;
                    typed_args.push(typed);
                }
                let bound = udf_registry
                    .bind_payload(&id, typed_args, payload.clone())
                    .map_err(|e| PlanBindError::new(e.code, e.message))?;
                UntypedExpr::from(bound)
            }
        };
        scratch.built[idx] = Some(untyped);
    }

    let root_untyped = scratch.built[root_idx]
        .take()
        .ok_or_else(|| PlanBindError::invalid_request("Root expression node was not built"))?;

    goose_function::type_check_with(root_untyped, schema, udf_registry)
        .map_err(|e| PlanBindError::new(e.code, e.message.clone()))
}

fn take_expr(built: &mut [Option<UntypedExpr>], id: ExprId) -> Result<UntypedExpr, PlanBindError> {
    let idx = expr_index(id, built.len())?;
    built[idx].take().ok_or_else(|| {
        PlanBindError::invalid_request(format!(
            "ExprId({}) referenced more than once within one expression",
            id.0
        ))
    })
}

/// Iterative post-order traversal for one expression root.
/// Rejects cycles, out-of-range indices, and shared sub-DAGs within one expression to prevent
/// exponential tree expansion.
fn expr_postorder(
    exprs: &[ExprNode],
    root: usize,
    scratch: &mut ExprScratch<'_>,
) -> Result<(), PlanBindError> {
    scratch.stack.push((root, false));

    while let Some((idx, expanded)) = scratch.stack.pop() {
        if expanded {
            scratch.state[idx] = 2;
            scratch.order.push(idx);
            continue;
        }
        match scratch.state[idx] {
            1 => {
                return Err(PlanBindError::invalid_request(format!(
                    "Cycle detected at ExprId({idx})"
                )));
            }
            2 => {
                return Err(PlanBindError::invalid_request(format!(
                    "Shared ExprId({idx}) within one expression is not allowed"
                )));
            }
            _ => {}
        }
        scratch.state[idx] = 1;
        scratch.stack.push((idx, true));

        let mut push_child = |child: ExprId| -> Result<(), PlanBindError> {
            let child_idx = expr_index(child, exprs.len())?;
            match scratch.state[child_idx] {
                1 => {
                    return Err(PlanBindError::invalid_request(format!(
                        "Cycle detected at ExprId({child_idx})"
                    )));
                }
                2 => {
                    return Err(PlanBindError::invalid_request(format!(
                        "Shared ExprId({child_idx}) within one expression is not allowed"
                    )));
                }
                _ => {}
            }
            scratch.stack.push((child_idx, false));
            Ok(())
        };

        match &exprs[idx] {
            ExprNode::Column { .. } | ExprNode::Literal { .. } => {}
            ExprNode::Binary { left, right, .. } => {
                push_child(*right)?;
                push_child(*left)?;
            }
            ExprNode::Unary { expr, .. }
            | ExprNode::Cast { expr, .. }
            | ExprNode::Try { expr }
            | ExprNode::IsNull { expr }
            | ExprNode::IsNotNull { expr } => {
                push_child(*expr)?;
            }
            ExprNode::Case {
                operand,
                when_then,
                else_expr,
            } => {
                if let Some(el) = else_expr {
                    push_child(*el)?;
                }
                for &(w, t) in when_then.iter().rev() {
                    push_child(t)?;
                    push_child(w)?;
                }
                if let Some(op) = operand {
                    push_child(*op)?;
                }
            }
            ExprNode::Between {
                expr, low, high, ..
            } => {
                push_child(*high)?;
                push_child(*low)?;
                push_child(*expr)?;
            }
            ExprNode::InList { expr, list, .. } => {
                for &item in list.iter().rev() {
                    push_child(item)?;
                }
                push_child(*expr)?;
            }
            ExprNode::ScalarFunction { args, .. } | ExprNode::ExternalScalar { args, .. } => {
                for &arg in args.iter().rev() {
                    push_child(arg)?;
                }
            }
        }
    }
    Ok(())
}
