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

mod expr;
mod rel;
mod schedule;

use self::expr::ExprScratch;
use self::expr::StatementClock;
use self::expr::bind_expr;
use self::rel::bind_aggregate;
use self::rel::bind_join;
use self::rel::bind_table_scan;
use self::rel::bind_union;
use self::rel::bind_values;
use self::rel::bind_window;
use self::schedule::BindStep;
use self::schedule::build_bind_schedule;

use std::fmt;

use goose_common::ErrorCode;
use goose_function::UdfRegistry;
use goose_ir::BinaryOp;
use goose_ir::CteDef;
use goose_ir::DataType;
use goose_ir::Field;
use goose_ir::JoinType;
use goose_ir::LogicalPlan;
use goose_ir::PERMISSION_CTE_ID_BIT;
use goose_ir::Schema;
use goose_ir::SortExpr;
use goose_ir::UnaryOp;
use goose_ir::next_column_id;
use goose_ir::next_cte_id;
use goose_optimizer::verify::Phase;
use goose_optimizer::verify::verify_plan;

use crate::wire::ExprId;
use crate::wire::ExprNode;
use crate::wire::MAX_OUTPUT_FIELDS;
use crate::wire::MAX_PLAN_EXPRS;
use crate::wire::MAX_PLAN_NODES;
use crate::wire::MAX_PLAN_SCANS;
use crate::wire::MAX_TOTAL_BOUND_FIELDS;
use crate::wire::NodeId;
use crate::wire::PLAN_PROTOCOL_VERSION;
use crate::wire::PlanBinaryOp;
use crate::wire::PlanCteId;
use crate::wire::PlanEnvelope;
use crate::wire::PlanFloat32;
use crate::wire::PlanFloat64;
use crate::wire::PlanJoinKind;
use crate::wire::PlanNode;
use crate::wire::PlanType;
use crate::wire::PlanUnaryOp;
use crate::wire::ScanBinding;

/// Error returned while validating or binding a [`PlanEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanBindError {
    pub code: ErrorCode,
    pub message: String,
    pub node: Option<NodeId>,
    pub expr: Option<ExprId>,
}

impl PlanBindError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            node: None,
            expr: None,
        }
    }

    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::InvalidRequest, message)
    }

    pub fn type_mismatch(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::TypeMismatch, message)
    }

    pub fn not_supported(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::NotSupported, message)
    }

    /// Attaches the offending relational [`NodeId`] if one is not already recorded.
    pub fn with_node(mut self, node: NodeId) -> Self {
        self.node.get_or_insert(node);
        self
    }

    /// Attaches the offending expression [`ExprId`] if one is not already recorded.
    pub fn with_expr(mut self, expr: ExprId) -> Self {
        self.expr.get_or_insert(expr);
        self
    }
}

impl fmt::Display for PlanBindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PlanBindError {}

impl PlanType {
    pub fn try_from_ir(dt: &DataType) -> Result<Self, PlanBindError> {
        match dt {
            DataType::Null => Ok(Self::Null),
            DataType::Boolean => Ok(Self::Boolean),
            DataType::Int8 => Ok(Self::Int8),
            DataType::Int16 => Ok(Self::Int16),
            DataType::Int32 => Ok(Self::Int32),
            DataType::Int64 => Ok(Self::Int64),
            DataType::UInt8 => Ok(Self::UInt8),
            DataType::UInt16 => Ok(Self::UInt16),
            DataType::UInt32 => Ok(Self::UInt32),
            DataType::UInt64 => Ok(Self::UInt64),
            DataType::Float32 => Ok(Self::Float32),
            DataType::Float64 => Ok(Self::Float64),
            DataType::Decimal(precision, scale) => Ok(Self::Decimal {
                precision: *precision,
                scale: *scale,
            }),
            DataType::Utf8 => Ok(Self::Utf8),
            DataType::Binary => Ok(Self::Binary),
            DataType::Date32 => Ok(Self::Date32),
            DataType::TimestampMicros => Ok(Self::TimestampMicros),
            DataType::Variant => Ok(Self::Variant),
            other => Err(PlanBindError::not_supported(format!(
                "Unsupported plan DataType: {other}"
            ))),
        }
    }

    pub fn to_ir(&self) -> Result<DataType, PlanBindError> {
        match self {
            Self::Null => Ok(DataType::Null),
            Self::Boolean => Ok(DataType::Boolean),
            Self::Int8 => Ok(DataType::Int8),
            Self::Int16 => Ok(DataType::Int16),
            Self::Int32 => Ok(DataType::Int32),
            Self::Int64 => Ok(DataType::Int64),
            Self::UInt8 => Ok(DataType::UInt8),
            Self::UInt16 => Ok(DataType::UInt16),
            Self::UInt32 => Ok(DataType::UInt32),
            Self::UInt64 => Ok(DataType::UInt64),
            Self::Float32 => Ok(DataType::Float32),
            Self::Float64 => Ok(DataType::Float64),
            Self::Decimal { precision, scale } => {
                goose_ir::decimal::decimal_type(i32::from(*precision), i32::from(*scale))
                    .map_err(|e| PlanBindError::invalid_request(e.to_string()))
            }
            Self::Utf8 => Ok(DataType::Utf8),
            Self::Binary => Ok(DataType::Binary),
            Self::Date32 => Ok(DataType::Date32),
            Self::TimestampMicros => Ok(DataType::TimestampMicros),
            Self::Variant => Ok(DataType::Variant),
        }
    }
}

impl PlanFloat32 {
    pub fn to_f32(self) -> Result<f32, PlanBindError> {
        match self {
            Self::Finite(v) if v == 0.0 && v.is_sign_negative() => Err(
                PlanBindError::invalid_request(
                    "PlanFloat32::Finite(-0.0) is non-canonical; use NegZero",
                ),
            ),
            Self::Finite(v) if v.is_finite() => Ok(v),
            Self::Finite(_) => Err(PlanBindError::invalid_request(
                "PlanFloat32::Finite must contain a finite number",
            )),
            Self::NegZero => Ok(-0.0_f32),
            Self::NaN => Ok(f32::NAN),
            Self::PosInf => Ok(f32::INFINITY),
            Self::NegInf => Ok(f32::NEG_INFINITY),
        }
    }
}

impl PlanFloat64 {
    pub fn to_f64(self) -> Result<f64, PlanBindError> {
        match self {
            Self::Finite(v) if v == 0.0 && v.is_sign_negative() => Err(
                PlanBindError::invalid_request(
                    "PlanFloat64::Finite(-0.0) is non-canonical; use NegZero",
                ),
            ),
            Self::Finite(v) if v.is_finite() => Ok(v),
            Self::Finite(_) => Err(PlanBindError::invalid_request(
                "PlanFloat64::Finite must contain a finite number",
            )),
            Self::NegZero => Ok(-0.0_f64),
            Self::NaN => Ok(f64::NAN),
            Self::PosInf => Ok(f64::INFINITY),
            Self::NegInf => Ok(f64::NEG_INFINITY),
        }
    }
}

impl PlanBinaryOp {
    pub const fn to_ir(self) -> BinaryOp {
        match self {
            Self::Add => BinaryOp::Add,
            Self::Sub => BinaryOp::Sub,
            Self::Mul => BinaryOp::Mul,
            Self::Div => BinaryOp::Div,
            Self::IntDiv => BinaryOp::IntDiv,
            Self::Mod => BinaryOp::Mod,
            Self::Eq => BinaryOp::Eq,
            Self::NotEq => BinaryOp::NotEq,
            Self::Lt => BinaryOp::Lt,
            Self::LtEq => BinaryOp::LtEq,
            Self::Gt => BinaryOp::Gt,
            Self::GtEq => BinaryOp::GtEq,
            Self::IsDistinctFrom => BinaryOp::IsDistinctFrom,
            Self::IsNotDistinctFrom => BinaryOp::IsNotDistinctFrom,
            Self::And => BinaryOp::And,
            Self::Or => BinaryOp::Or,
            Self::BitAnd => BinaryOp::BitAnd,
            Self::BitOr => BinaryOp::BitOr,
            Self::BitXor => BinaryOp::BitXor,
            Self::ShiftLeft => BinaryOp::ShiftLeft,
            Self::ShiftRight => BinaryOp::ShiftRight,
        }
    }
}

impl PlanUnaryOp {
    pub const fn to_ir(self) -> UnaryOp {
        match self {
            Self::Not => UnaryOp::Not,
            Self::Neg => UnaryOp::Neg,
            Self::BitNot => UnaryOp::BitNot,
        }
    }
}

impl PlanJoinKind {
    pub const fn to_ir(self) -> JoinType {
        match self {
            Self::Inner => JoinType::Inner,
            Self::Left => JoinType::Left,
            Self::Right => JoinType::Right,
            Self::Full => JoinType::Full,
            Self::Cross => JoinType::Cross,
            Self::LeftSemi => JoinType::LeftSemi,
            Self::LeftAnti => JoinType::LeftAnti,
            Self::RightSemi => JoinType::RightSemi,
        }
    }
}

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
    /// `PlanOptions::statement_timestamp_micros` is unset. Providers bound to an explicit
    /// [`goose_ir::GlobalContext`] should override this to read that host directly.
    fn statement_timestamp_micros(&self) -> Result<i64, PlanBindError> {
        let dur = goose_ir::GlobalContext::builder_from_host()
            .build()
            .now_system_time()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| PlanBindError::invalid_request("System clock is before Unix epoch"))?;
        i64::try_from(dur.as_micros())
            .map_err(|_| PlanBindError::invalid_request("Statement timestamp out of range"))
    }
}

struct CteBinding {
    wire_id: PlanCteId,
    host_id: u64,
    schema: Schema,
}

struct CteFrame {
    bindings: Vec<CteBinding>,
    defs: Vec<CteDef>,
}

/// Tracks per-node output schema width and cumulative bound schema fields to prevent exponential
/// schema-width blowups (e.g., layered self-joining CTEs) before schemas are cloned or merged.
pub(super) struct FieldBudget {
    total_bound_fields: usize,
}

impl FieldBudget {
    const fn new() -> Self {
        Self {
            total_bound_fields: 0,
        }
    }

    fn check_width(width: usize) -> Result<(), PlanBindError> {
        if width > MAX_OUTPUT_FIELDS {
            return Err(PlanBindError::invalid_request(format!(
                "Node output schema width {width} exceeds limit {MAX_OUTPUT_FIELDS}"
            )));
        }
        Ok(())
    }

    fn reserve(&mut self, output_width: usize) -> Result<(), PlanBindError> {
        Self::check_width(output_width)?;
        let next = self
            .total_bound_fields
            .checked_add(output_width)
            .ok_or_else(|| {
                PlanBindError::invalid_request(format!(
                    "Total bound schema fields exceed limit {MAX_TOTAL_BOUND_FIELDS}"
                ))
            })?;
        if next > MAX_TOTAL_BOUND_FIELDS {
            return Err(PlanBindError::invalid_request(format!(
                "Total bound schema fields {next} exceed limit {MAX_TOTAL_BOUND_FIELDS}"
            )));
        }
        self.total_bound_fields = next;
        Ok(())
    }
}

/// Validates and binds `envelope` into a host-verified [`LogicalPlan`].
///
/// Pass 1 walks the unified `Node -> Node`, `Node -> Expr`, `Expr -> Expr`, and
/// `Expr -> Subquery Node` graph iteratively with explicit budgets and emits a linear
/// [`BindStep`] schedule. Pass 2 executes that schedule linearly without Rust call-stack
/// recursion or `ExprScratch` re-entrancy.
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

    let root_idx =
        node_index(envelope.root, envelope.nodes.len()).map_err(|e| e.with_node(envelope.root))?;
    let schedule = build_bind_schedule(&envelope.nodes, &envelope.exprs, root_idx)?;

    // Resolve each referenced scan binding at most once.
    let mut resolved_scans: Vec<Option<(String, Schema)>> = vec![None; envelope.scans.len()];
    let mut bound_nodes: Vec<Option<LogicalPlan>> = vec![None; envelope.nodes.len()];
    let mut outer_scopes: Vec<Schema> = Vec::new();
    let mut cte_def_outer_depths: Vec<usize> = Vec::new();
    let mut cte_frames: Vec<CteFrame> = Vec::new();
    let mut field_budget = FieldBudget::new();
    let mut expr_scratch = ExprScratch::new(
        envelope.exprs.len(),
        StatementClock {
            explicit_micros: envelope.options.statement_timestamp_micros,
            cached_micros: None,
            session_timezone: envelope.options.session_timezone.as_deref(),
        },
    );

    for step in schedule {
        match step {
            BindStep::EnterCteScope => {
                cte_frames.push(CteFrame {
                    bindings: Vec::new(),
                    defs: Vec::new(),
                });
            }
            BindStep::EnterCteDefBoundary => {
                cte_def_outer_depths.push(outer_scopes.len());
            }
            BindStep::LeaveCteDefBoundary => {
                cte_def_outer_depths.pop();
            }
            BindStep::PublishCte {
                wire_id,
                plan_idx,
                materialized,
                owner_node,
            } => {
                let host_id = next_cte_id();
                if host_id >= PERMISSION_CTE_ID_BIT {
                    return Err(PlanBindError::new(
                        ErrorCode::Internal,
                        "Host CTE identifier space exhausted",
                    )
                    .with_node(owner_node));
                }
                let plan = bound_nodes[plan_idx].take().ok_or_else(|| {
                    PlanBindError::invalid_request(format!(
                        "NodeId({plan_idx}) referenced more than once"
                    ))
                    .with_node(owner_node)
                })?;
                let schema = plan.schema();
                let frame = cte_frames
                    .last_mut()
                    .expect("PublishCte must run inside EnterCteScope");
                frame.bindings.push(CteBinding {
                    wire_id,
                    host_id,
                    schema,
                });
                frame.defs.push(CteDef {
                    materialized,
                    id: host_id,
                    plan,
                });
            }
            BindStep::FinishWithCtes { node_idx } => {
                let node_id = NodeId(node_idx as u32);
                let frame = cte_frames
                    .pop()
                    .expect("FinishWithCtes must match EnterCteScope");
                let PlanNode::WithCtes { body, .. } = &envelope.nodes[node_idx] else {
                    unreachable!("FinishWithCtes targets PlanNode::WithCtes");
                };
                let body_plan =
                    take_bound_node(&mut bound_nodes, *body).map_err(|e| e.with_node(node_id))?;
                bound_nodes[node_idx] = Some(LogicalPlan::WithCtes {
                    ctes: frame.defs,
                    body: Box::new(body_plan),
                });
            }
            BindStep::PushSubqueryScope { node_idx } => {
                let node_id = NodeId(node_idx as u32);
                let scope =
                    compute_subquery_scope(&envelope.nodes[node_idx], &bound_nodes)
                        .map_err(|e| e.with_node(node_id))?;
                outer_scopes.push(scope);
            }
            BindStep::PopSubqueryScope => {
                outer_scopes.pop();
            }
            BindStep::BindNode { node_idx } => {
                let node_id = NodeId(node_idx as u32);
                let plan = bind_one_node(
                    &envelope.nodes[node_idx],
                    &envelope.exprs,
                    &envelope.scans,
                    &mut resolved_scans,
                    &mut bound_nodes,
                    &outer_scopes,
                    &cte_def_outer_depths,
                    &cte_frames,
                    &mut field_budget,
                    ctx,
                    &mut expr_scratch,
                )
                .map_err(|e| e.with_node(node_id))?;
                bound_nodes[node_idx] = Some(plan);
            }
        }
    }

    let logical = bound_nodes[root_idx].take().ok_or_else(|| {
        PlanBindError::invalid_request("Root plan node was not bound").with_node(envelope.root)
    })?;

    verify_plan(&logical, Phase::Bound).map_err(|err| {
        PlanBindError::new(
            ErrorCode::InvalidRequest,
            format!("Bound plan failed verification: {err}"),
        )
    })?;

    Ok(logical)
}

fn compute_subquery_scope(
    node: &PlanNode,
    bound_nodes: &[Option<LogicalPlan>],
) -> Result<Schema, PlanBindError> {
    let peek_schema = |id: NodeId| -> Result<Schema, PlanBindError> {
        let idx = node_index(id, bound_nodes.len())?;
        let plan = bound_nodes[idx].as_ref().ok_or_else(|| {
            PlanBindError::invalid_request(format!(
                "NodeId({}) not available when computing subquery scope",
                id.0
            ))
        })?;
        Ok(plan.schema())
    };
    match node {
        PlanNode::Filter { input, .. }
        | PlanNode::Project { input, .. }
        | PlanNode::Aggregate { input, .. }
        | PlanNode::Window { input, .. } => peek_schema(*input),
        PlanNode::Join { left, right, .. } => {
            let l_idx = node_index(*left, bound_nodes.len())?;
            let r_idx = node_index(*right, bound_nodes.len())?;
            let l_plan = bound_nodes[l_idx].as_ref().ok_or_else(|| {
                PlanBindError::invalid_request(format!(
                    "NodeId({}) not available when computing subquery scope",
                    left.0
                ))
            })?;
            let r_plan = bound_nodes[r_idx].as_ref().ok_or_else(|| {
                PlanBindError::invalid_request(format!(
                    "NodeId({}) not available when computing subquery scope",
                    right.0
                ))
            })?;
            let combined_width = l_plan
                .schema_ref()
                .len()
                .checked_add(r_plan.schema_ref().len())
                .ok_or_else(|| {
                    PlanBindError::invalid_request(format!(
                        "Join scope width exceeds limit {MAX_OUTPUT_FIELDS}"
                    ))
                })?;
            FieldBudget::check_width(combined_width)?;
            Ok(l_plan.schema().merge(&r_plan.schema()))
        }
        _ => Err(PlanBindError::invalid_request(
            "Operator does not support subquery scope",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn bind_one_node(
    node: &PlanNode,
    exprs: &[ExprNode],
    scans: &[ScanBinding],
    resolved_scans: &mut [Option<(String, Schema)>],
    bound_nodes: &mut [Option<LogicalPlan>],
    outer_scopes: &[Schema],
    cte_def_outer_depths: &[usize],
    cte_frames: &[CteFrame],
    field_budget: &mut FieldBudget,
    ctx: &mut dyn PlanBindContext,
    expr_scratch: &mut ExprScratch<'_>,
) -> Result<LogicalPlan, PlanBindError> {
    match node {
        PlanNode::TableScan {
            scan_id,
            projection,
            expected_schema,
        } => {
            let scan_idx = usize::try_from(*scan_id).map_err(|_| {
                PlanBindError::invalid_request(format!("Invalid scan_id {scan_id}"))
            })?;
            let binding = scans.get(scan_idx).ok_or_else(|| {
                PlanBindError::invalid_request(format!(
                    "scan_id {scan_id} out of range (scans len {})",
                    scans.len()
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
                field_budget,
            )
        }
        PlanNode::Values { schema, rows } => bind_values(schema, rows, field_budget),
        PlanNode::Filter { input, predicate } => {
            let input_plan = take_bound_node(bound_nodes, *input)?;
            let input_schema = input_plan.schema();
            let mut pred = bind_expr(
                exprs,
                *predicate,
                &input_schema,
                outer_scopes,
                cte_def_outer_depths,
                bound_nodes,
                ctx,
                expr_scratch,
            )?;
            match pred.get_type() {
                DataType::Boolean => {}
                DataType::Null => {
                    pred = goose_function::coerce_to(pred, &DataType::Boolean);
                }
                other => {
                    return Err(PlanBindError::type_mismatch(format!(
                        "Filter predicate must be Boolean, got {other}"
                    ))
                    .with_expr(*predicate));
                }
            }
            Ok(LogicalPlan::Filter {
                input: Box::new(input_plan),
                predicate: pred,
            })
        }
        PlanNode::Project { input, items } => {
            if items.is_empty() {
                return Err(PlanBindError::invalid_request(
                    "Project must contain at least one item",
                ));
            }
            field_budget.reserve(items.len())?;
            let input_plan = take_bound_node(bound_nodes, *input)?;
            let input_schema = input_plan.schema();
            let mut bound_exprs = Vec::with_capacity(items.len());
            let mut fields = Vec::with_capacity(items.len());
            for item in items {
                let typed = bind_expr(
                    exprs,
                    item.expr,
                    &input_schema,
                    outer_scopes,
                    cte_def_outer_depths,
                    bound_nodes,
                    ctx,
                    expr_scratch,
                )?;
                let data_type = typed.get_type();
                let nullable = typed.nullable(&input_schema);
                fields.push(Field::new(&item.alias, data_type, nullable).with_id(next_column_id()));
                bound_exprs.push(typed);
            }
            Ok(LogicalPlan::Project {
                input: Box::new(input_plan),
                exprs: bound_exprs,
                schema: Schema::new(fields),
            })
        }
        PlanNode::Aggregate {
            input,
            group_exprs,
            aggr_exprs,
            grouping_sets,
            default_groups,
        } => {
            let input_plan = take_bound_node(bound_nodes, *input)?;
            bind_aggregate(
                input_plan,
                group_exprs,
                aggr_exprs,
                grouping_sets,
                default_groups,
                exprs,
                outer_scopes,
                cte_def_outer_depths,
                bound_nodes,
                field_budget,
                ctx,
                expr_scratch,
            )
        }
        PlanNode::Join {
            left,
            right,
            kind,
            condition,
        } => {
            let left_plan = take_bound_node(bound_nodes, *left)?;
            let right_plan = take_bound_node(bound_nodes, *right)?;
            bind_join(
                left_plan,
                right_plan,
                *kind,
                *condition,
                exprs,
                outer_scopes,
                cte_def_outer_depths,
                bound_nodes,
                field_budget,
                ctx,
                expr_scratch,
            )
        }
        PlanNode::Limit { input, skip, fetch } => {
            let input_plan = take_bound_node(bound_nodes, *input)?;
            let skip_usize = usize::try_from(*skip).map_err(|_| {
                PlanBindError::invalid_request(format!("Limit skip {skip} exceeds host usize"))
            })?;
            let fetch_usize = fetch
                .map(|f| {
                    usize::try_from(f).map_err(|_| {
                        PlanBindError::invalid_request(format!(
                            "Limit fetch {f} exceeds host usize"
                        ))
                    })
                })
                .transpose()?;
            Ok(LogicalPlan::Limit {
                input: Box::new(input_plan),
                skip: skip_usize,
                fetch: fetch_usize,
            })
        }
        PlanNode::Sort { input, exprs: keys } => {
            let input_plan = take_bound_node(bound_nodes, *input)?;
            let input_schema = input_plan.schema();
            let mut sort_exprs = Vec::with_capacity(keys.len());
            for key in keys {
                let typed = bind_expr(
                    exprs,
                    key.expr,
                    &input_schema,
                    outer_scopes,
                    cte_def_outer_depths,
                    bound_nodes,
                    ctx,
                    expr_scratch,
                )?;
                sort_exprs.push(SortExpr::new(typed, key.asc, key.nulls_first));
            }
            Ok(LogicalPlan::Sort {
                input: Box::new(input_plan),
                exprs: sort_exprs,
            })
        }
        PlanNode::Window {
            input,
            partition_by,
            order_by,
            window_exprs,
        } => {
            let input_plan = take_bound_node(bound_nodes, *input)?;
            bind_window(
                input_plan,
                partition_by,
                order_by,
                window_exprs,
                exprs,
                outer_scopes,
                cte_def_outer_depths,
                bound_nodes,
                field_budget,
                ctx,
                expr_scratch,
            )
        }
        PlanNode::Union { inputs } => {
            if inputs.is_empty() {
                return Err(PlanBindError::invalid_request(
                    "Union requires at least one input",
                ));
            }
            let mut children = Vec::with_capacity(inputs.len());
            for &child_id in inputs {
                children.push(take_bound_node(bound_nodes, child_id)?);
            }
            bind_union(children, field_budget)
        }
        PlanNode::CteRef { id } => {
            for frame in cte_frames.iter().rev() {
                for binding in frame.bindings.iter().rev() {
                    if binding.wire_id == *id {
                        field_budget.reserve(binding.schema.len())?;
                        return Ok(LogicalPlan::CteRef {
                            id: binding.host_id,
                            schema: binding.schema.with_global_ids(),
                        });
                    }
                }
            }
            Err(PlanBindError::invalid_request(format!(
                "Unresolved CTE reference PlanCteId({})",
                id.0
            )))
        }
        PlanNode::WithCtes { .. } => {
            unreachable!("WithCtes is bound via EnterCteScope/PublishCte/FinishWithCtes")
        }
    }
}

pub(super) fn node_index(id: NodeId, len: usize) -> Result<usize, PlanBindError> {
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

pub(super) fn expr_index(id: ExprId, len: usize) -> Result<usize, PlanBindError> {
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

pub(super) fn take_bound_node(
    bound: &mut [Option<LogicalPlan>],
    id: NodeId,
) -> Result<LogicalPlan, PlanBindError> {
    let idx = node_index(id, bound.len())?;
    bound[idx].take().ok_or_else(|| {
        PlanBindError::invalid_request(format!("NodeId({}) referenced more than once", id.0))
    })
}
