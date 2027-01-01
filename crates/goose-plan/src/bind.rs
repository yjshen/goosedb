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
use goose_ir::BinaryOp;
use goose_ir::CteDef;
use goose_ir::DataType;
use goose_ir::Expr;
use goose_ir::Field;
use goose_ir::FrameBound;
use goose_ir::FunctionId;
use goose_ir::GroupingSet;
use goose_ir::JoinKind;
use goose_ir::JoinType;
use goose_ir::LogicalPlan;
use goose_ir::PERMISSION_CTE_ID_BIT;
use goose_ir::RangeOffset;
use goose_ir::ScalarFunc;
use goose_ir::ScalarValue;
use goose_ir::Schema;
use goose_ir::SortExpr;
use goose_ir::TableScanSpec;
use goose_ir::UnaryOp;
use goose_ir::UntypedExpr;
use goose_ir::UntypedSortExpr;
use goose_ir::UntypedWindowExpr;
use goose_ir::Volatility;
use goose_ir::WindowExpr;
use goose_ir::WindowFrame;
use goose_ir::WindowFunc;
use goose_ir::next_column_id;
use goose_ir::next_cte_id;
use goose_optimizer::verify::Phase;
use goose_optimizer::verify::verify_plan;

use crate::wire::ExprId;
use crate::wire::ExprNode;
use crate::wire::MAX_EXPR_VISITS;
use crate::wire::MAX_OUTPUT_FIELDS;
use crate::wire::MAX_PLAN_CTES;
use crate::wire::MAX_PLAN_DEPTH;
use crate::wire::MAX_PLAN_EXPRS;
use crate::wire::MAX_PLAN_NODES;
use crate::wire::MAX_PLAN_SCANS;
use crate::wire::MAX_SUBQUERY_DEPTH;
use crate::wire::MAX_TOTAL_BOUND_FIELDS;
use crate::wire::MAX_VALUES_CELLS;
use crate::wire::MAX_VALUES_ROWS;
use crate::wire::NodeId;
use crate::wire::PLAN_PROTOCOL_VERSION;
use crate::wire::PlanAggExpr;
use crate::wire::PlanBinaryOp;
use crate::wire::PlanCteId;
use crate::wire::PlanEnvelope;
use crate::wire::PlanField;
use crate::wire::PlanFloat32;
use crate::wire::PlanFloat64;
use crate::wire::PlanGroupExpr;
use crate::wire::PlanGroupingSet;
use crate::wire::PlanJoinKind;
use crate::wire::PlanLiteral;
use crate::wire::PlanNode;
use crate::wire::PlanRangeFrameBound;
use crate::wire::PlanRangeOffset;
use crate::wire::PlanRowFrameBound;
use crate::wire::PlanSortExpr;
use crate::wire::PlanType;
use crate::wire::PlanUnaryOp;
use crate::wire::PlanWindowExpr;
use crate::wire::PlanWindowFrame;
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

/// Linear execution schedule produced by Pass 1 so Pass 2 binds relational operators,
/// lexically scoped CTEs, and correlated subqueries iteratively with zero `ExprScratch`
/// re-entrancy.
enum BindStep {
    EnterCteScope,
    EnterCteDefBoundary,
    LeaveCteDefBoundary,
    PublishCte {
        wire_id: PlanCteId,
        plan_idx: usize,
        materialized: bool,
        owner_node: NodeId,
    },
    FinishWithCtes {
        node_idx: usize,
    },
    PushSubqueryScope {
        node_idx: usize,
    },
    PopSubqueryScope,
    BindNode {
        node_idx: usize,
    },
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
struct FieldBudget {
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

enum WalkFrame {
    EnterNode {
        node_idx: usize,
        plan_depth: usize,
        subquery_depth: usize,
        via_expr: Option<ExprId>,
    },
    Emit(BindStep),
    FinishNode {
        node_idx: usize,
    },
}

struct Pass1ExprWalker {
    /// Per-root-expression state: 0 = unvisited, 1 = on stack, 2 = finished.
    state: Vec<u8>,
    /// Per-root-expression flag: whether this ExprId's subtree contains a subquery.
    has_subquery: Vec<bool>,
    /// Plan-wide flag: whether this ExprId (whose subtree contains a subquery) has already been
    /// consumed by a root expression.
    subquery_expr_used: Vec<bool>,
    order: Vec<usize>,
    stack: Vec<(usize, bool)>,
    total_visits: usize,
}

impl Pass1ExprWalker {
    fn new(expr_len: usize) -> Self {
        Self {
            state: vec![0u8; expr_len],
            has_subquery: vec![false; expr_len],
            subquery_expr_used: vec![false; expr_len],
            order: Vec::new(),
            stack: Vec::new(),
            total_visits: 0,
        }
    }

    fn reset_local(&mut self) {
        for &idx in &self.order {
            self.state[idx] = 0;
            self.has_subquery[idx] = false;
        }
        for &(idx, _) in &self.stack {
            self.state[idx] = 0;
            self.has_subquery[idx] = false;
        }
        self.order.clear();
        self.stack.clear();
    }

    /// Walks one root expression iteratively, validating indices/cycles/intra-expression sharing,
    /// enforcing `MAX_EXPR_VISITS`, rejecting cross-root sharing of subquery-containing exprs,
    /// and appending every direct subquery `(expr_id, node_idx)` to `direct_subqueries`.
    /// Returns `(visited_count, contains_subquery, first_subquery_expr)`.
    fn walk_root(
        &mut self,
        owner_node: NodeId,
        root: ExprId,
        exprs: &[ExprNode],
        nodes_len: usize,
        direct_subqueries: &mut Vec<(ExprId, usize)>,
    ) -> Result<(usize, bool, Option<ExprId>), PlanBindError> {
        self.reset_local();
        let res = self.walk_root_inner(owner_node, root, exprs, nodes_len, direct_subqueries);
        self.reset_local();
        res
    }

    fn walk_root_inner(
        &mut self,
        owner_node: NodeId,
        root: ExprId,
        exprs: &[ExprNode],
        nodes_len: usize,
        direct_subqueries: &mut Vec<(ExprId, usize)>,
    ) -> Result<(usize, bool, Option<ExprId>), PlanBindError> {
        let root_idx = expr_index(root, exprs.len())
            .map_err(|e| e.with_node(owner_node).with_expr(root))?;
        self.stack.push((root_idx, false));
        let mut first_subq_expr: Option<ExprId> = None;

        while let Some((idx, expanded)) = self.stack.pop() {
            let eid = ExprId(idx as u32);
            if expanded {
                self.state[idx] = 2;
                self.order.push(idx);
                let subq = match &exprs[idx] {
                    ExprNode::ScalarSubquery { subquery }
                    | ExprNode::Exists { subquery, .. } => {
                        let subq_idx = node_index(*subquery, nodes_len)
                            .map_err(|e| e.with_node(owner_node).with_expr(eid))?;
                        direct_subqueries.push((eid, subq_idx));
                        first_subq_expr.get_or_insert(eid);
                        true
                    }
                    ExprNode::InSubquery { subquery, .. } => {
                        let subq_idx = node_index(*subquery, nodes_len)
                            .map_err(|e| e.with_node(owner_node).with_expr(eid))?;
                        direct_subqueries.push((eid, subq_idx));
                        first_subq_expr.get_or_insert(eid);
                        true
                    }
                    ExprNode::Column { .. }
                    | ExprNode::OuterColumn { .. }
                    | ExprNode::Literal { .. } => false,
                    ExprNode::Binary { left, right, .. } => {
                        self.has_subquery[left.0 as usize] || self.has_subquery[right.0 as usize]
                    }
                    ExprNode::Unary { expr, .. }
                    | ExprNode::Cast { expr, .. }
                    | ExprNode::Try { expr }
                    | ExprNode::IsNull { expr }
                    | ExprNode::IsNotNull { expr } => self.has_subquery[expr.0 as usize],
                    ExprNode::Case {
                        operand,
                        when_then,
                        else_expr,
                    } => {
                        operand.is_some_and(|id| self.has_subquery[id.0 as usize])
                            || when_then.iter().any(|&(w, t)| {
                                self.has_subquery[w.0 as usize] || self.has_subquery[t.0 as usize]
                            })
                            || else_expr.is_some_and(|id| self.has_subquery[id.0 as usize])
                    }
                    ExprNode::Between {
                        expr, low, high, ..
                    } => {
                        self.has_subquery[expr.0 as usize]
                            || self.has_subquery[low.0 as usize]
                            || self.has_subquery[high.0 as usize]
                    }
                    ExprNode::InList { expr, list, .. } => {
                        self.has_subquery[expr.0 as usize]
                            || list.iter().any(|id| self.has_subquery[id.0 as usize])
                    }
                    ExprNode::ScalarFunction { args, .. }
                    | ExprNode::ExternalScalar { args, .. } => {
                        args.iter().any(|id| self.has_subquery[id.0 as usize])
                    }
                };
                self.has_subquery[idx] = subq;
                if subq {
                    if self.subquery_expr_used[idx] {
                        return Err(PlanBindError::invalid_request(format!(
                            "Shared ExprId({idx}) containing a subquery is not allowed"
                        ))
                        .with_node(owner_node)
                        .with_expr(eid));
                    }
                    self.subquery_expr_used[idx] = true;
                }
                continue;
            }

            match self.state[idx] {
                1 => {
                    return Err(PlanBindError::invalid_request(format!(
                        "Cycle detected at ExprId({idx})"
                    ))
                    .with_node(owner_node)
                    .with_expr(eid));
                }
                2 => {
                    return Err(PlanBindError::invalid_request(format!(
                        "Shared ExprId({idx}) within one expression is not allowed"
                    ))
                    .with_node(owner_node)
                    .with_expr(eid));
                }
                _ => {}
            }
            self.total_visits = self.total_visits.saturating_add(1);
            if self.total_visits > MAX_EXPR_VISITS {
                return Err(PlanBindError::invalid_request(format!(
                    "Total expression visits exceed limit {MAX_EXPR_VISITS}"
                ))
                .with_node(owner_node)
                .with_expr(eid));
            }
            self.state[idx] = 1;
            self.stack.push((idx, true));

            let mut push_child = |child: ExprId| -> Result<(), PlanBindError> {
                let child_idx = expr_index(child, exprs.len())
                    .map_err(|e| e.with_node(owner_node).with_expr(child))?;
                match self.state[child_idx] {
                    1 => {
                        return Err(PlanBindError::invalid_request(format!(
                            "Cycle detected at ExprId({child_idx})"
                        ))
                        .with_node(owner_node)
                        .with_expr(child));
                    }
                    2 => {
                        return Err(PlanBindError::invalid_request(format!(
                            "Shared ExprId({child_idx}) within one expression is not allowed"
                        ))
                        .with_node(owner_node)
                        .with_expr(child));
                    }
                    _ => {}
                }
                self.stack.push((child_idx, false));
                Ok(())
            };

            match &exprs[idx] {
                ExprNode::Column { .. }
                | ExprNode::OuterColumn { .. }
                | ExprNode::Literal { .. }
                | ExprNode::ScalarSubquery { .. }
                | ExprNode::Exists { .. } => {}
                ExprNode::InSubquery { expr, .. } => {
                    push_child(*expr)?;
                }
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

        let visited = self.order.len();
        let contains_subq = self.has_subquery[root_idx];
        Ok((visited, contains_subq, first_subq_expr))
    }
}

/// Pass 1: iterative unified graph validation + linear [`BindStep`] schedule generation.
fn build_bind_schedule(
    nodes: &[PlanNode],
    exprs: &[ExprNode],
    root: usize,
) -> Result<Vec<BindStep>, PlanBindError> {
    // 0 = unvisited, 1 = on stack (visiting), 2 = finished
    let mut node_state = vec![0u8; nodes.len()];
    let mut expr_walker = Pass1ExprWalker::new(exprs.len());
    let mut total_ctes: usize = 0;
    let mut steps = Vec::with_capacity(nodes.len());
    let mut stack = vec![WalkFrame::EnterNode {
        node_idx: root,
        plan_depth: 1,
        subquery_depth: 0,
        via_expr: None,
    }];

    while let Some(frame) = stack.pop() {
        match frame {
            WalkFrame::Emit(step) => {
                steps.push(step);
            }
            WalkFrame::FinishNode { node_idx } => {
                node_state[node_idx] = 2;
            }
            WalkFrame::EnterNode {
                node_idx,
                plan_depth,
                subquery_depth,
                via_expr,
            } => {
                let node_id = NodeId(node_idx as u32);
                let attach_loc = |mut err: PlanBindError| {
                    err = err.with_node(node_id);
                    if let Some(eid) = via_expr {
                        err = err.with_expr(eid);
                    }
                    err
                };
                if plan_depth > MAX_PLAN_DEPTH {
                    return Err(attach_loc(PlanBindError::invalid_request(format!(
                        "Plan nesting depth {plan_depth} exceeds limit {MAX_PLAN_DEPTH}"
                    ))));
                }
                if subquery_depth > MAX_SUBQUERY_DEPTH {
                    return Err(attach_loc(PlanBindError::invalid_request(format!(
                        "Subquery nesting depth {subquery_depth} exceeds limit {MAX_SUBQUERY_DEPTH}"
                    ))));
                }
                match node_state[node_idx] {
                    1 => {
                        return Err(attach_loc(PlanBindError::invalid_request(format!(
                            "Cycle detected at NodeId({node_idx})"
                        ))));
                    }
                    2 => {
                        return Err(attach_loc(PlanBindError::invalid_request(format!(
                            "Shared relational NodeId({node_idx}) is not allowed in tree plans"
                        ))));
                    }
                    _ => {}
                }
                node_state[node_idx] = 1;
                stack.push(WalkFrame::FinishNode { node_idx });

                if let PlanNode::WithCtes { ctes, body } = &nodes[node_idx] {
                    if ctes.is_empty() {
                        return Err(PlanBindError::invalid_request(
                            "WithCtes must contain at least one CTE definition",
                        )
                        .with_node(node_id));
                    }
                    total_ctes = total_ctes.saturating_add(ctes.len());
                    if total_ctes > MAX_PLAN_CTES {
                        return Err(PlanBindError::invalid_request(format!(
                            "Plan CTE count {total_ctes} exceeds limit {MAX_PLAN_CTES}"
                        ))
                        .with_node(node_id));
                    }
                    let mut seen_ids = HashSet::with_capacity(ctes.len());
                    let mut def_indices = Vec::with_capacity(ctes.len());
                    for def in ctes {
                        if !seen_ids.insert(def.id) {
                            return Err(PlanBindError::invalid_request(format!(
                                "Duplicate PlanCteId({}) in WithCtes block",
                                def.id.0
                            ))
                            .with_node(node_id));
                        }
                        let def_idx =
                            node_index(def.plan, nodes.len()).map_err(|e| e.with_node(node_id))?;
                        def_indices.push((def.id, def_idx, def.materialized));
                    }
                    let body_idx =
                        node_index(*body, nodes.len()).map_err(|e| e.with_node(node_id))?;

                    steps.push(BindStep::EnterCteScope);
                    stack.push(WalkFrame::Emit(BindStep::FinishWithCtes { node_idx }));
                    stack.push(WalkFrame::EnterNode {
                        node_idx: body_idx,
                        plan_depth: plan_depth + 1,
                        subquery_depth,
                        via_expr,
                    });
                    for (wire_id, def_idx, materialized) in def_indices.into_iter().rev() {
                        stack.push(WalkFrame::Emit(BindStep::PublishCte {
                            wire_id,
                            plan_idx: def_idx,
                            materialized,
                            owner_node: node_id,
                        }));
                        stack.push(WalkFrame::Emit(BindStep::LeaveCteDefBoundary));
                        stack.push(WalkFrame::EnterNode {
                            node_idx: def_idx,
                            plan_depth: plan_depth + 1,
                            subquery_depth,
                            via_expr,
                        });
                        stack.push(WalkFrame::Emit(BindStep::EnterCteDefBoundary));
                    }
                    continue;
                }

                let mut relational_children: Vec<usize> = Vec::new();
                let mut direct_subqueries: Vec<(ExprId, usize)> = Vec::new();

                let resolve_child = |child: NodeId| -> Result<usize, PlanBindError> {
                    node_index(child, nodes.len()).map_err(|e| e.with_node(node_id))
                };

                match &nodes[node_idx] {
                    PlanNode::TableScan { .. }
                    | PlanNode::Values { .. }
                    | PlanNode::CteRef { .. } => {}
                    PlanNode::Limit { input, .. } => {
                        relational_children.push(resolve_child(*input)?);
                    }
                    PlanNode::Union { inputs } => {
                        for &child in inputs {
                            relational_children.push(resolve_child(child)?);
                        }
                    }
                    PlanNode::Filter { input, predicate } => {
                        relational_children.push(resolve_child(*input)?);
                        expr_walker.walk_root(
                            node_id,
                            *predicate,
                            exprs,
                            nodes.len(),
                            &mut direct_subqueries,
                        )?;
                    }
                    PlanNode::Project { input, items } => {
                        relational_children.push(resolve_child(*input)?);
                        for item in items {
                            expr_walker.walk_root(
                                node_id,
                                item.expr,
                                exprs,
                                nodes.len(),
                                &mut direct_subqueries,
                            )?;
                        }
                    }
                    PlanNode::Aggregate {
                        input,
                        group_exprs,
                        aggr_exprs,
                        ..
                    } => {
                        relational_children.push(resolve_child(*input)?);
                        for g in group_exprs {
                            expr_walker.walk_root(
                                node_id,
                                g.expr,
                                exprs,
                                nodes.len(),
                                &mut direct_subqueries,
                            )?;
                        }
                        for agg in aggr_exprs {
                            let (args, filter) = match agg {
                                PlanAggExpr::Builtin { args, filter, .. }
                                | PlanAggExpr::External { args, filter, .. } => (args, *filter),
                            };
                            for &arg in args {
                                expr_walker.walk_root(
                                    node_id,
                                    arg,
                                    exprs,
                                    nodes.len(),
                                    &mut direct_subqueries,
                                )?;
                            }
                            if let Some(f) = filter {
                                expr_walker.walk_root(
                                    node_id,
                                    f,
                                    exprs,
                                    nodes.len(),
                                    &mut direct_subqueries,
                                )?;
                            }
                        }
                    }
                    PlanNode::Join {
                        left,
                        right,
                        kind,
                        condition,
                    } => {
                        if *kind == PlanJoinKind::Cross && condition.is_some() {
                            return Err(PlanBindError::invalid_request(
                                "Cross join must not specify a join condition",
                            )
                            .with_node(node_id));
                        }
                        relational_children.push(resolve_child(*left)?);
                        relational_children.push(resolve_child(*right)?);
                        if let Some(cond) = condition {
                            let (_, has_subq, first_subq) = expr_walker.walk_root(
                                node_id,
                                *cond,
                                exprs,
                                nodes.len(),
                                &mut direct_subqueries,
                            )?;
                            if has_subq && *kind == PlanJoinKind::RightSemi {
                                let mut err = PlanBindError::not_supported(
                                    "Subqueries in RightSemi join condition are not supported",
                                )
                                .with_node(node_id);
                                if let Some(eid) = first_subq {
                                    err = err.with_expr(eid);
                                }
                                return Err(err);
                            }
                        }
                    }
                    PlanNode::Sort { input, exprs: keys } => {
                        relational_children.push(resolve_child(*input)?);
                        for key in keys {
                            let (_, has_subq, first_subq) = expr_walker.walk_root(
                                node_id,
                                key.expr,
                                exprs,
                                nodes.len(),
                                &mut direct_subqueries,
                            )?;
                            if has_subq {
                                let mut err = PlanBindError::not_supported(
                                    "Subqueries in Sort keys are not supported",
                                )
                                .with_node(node_id);
                                if let Some(eid) = first_subq {
                                    err = err.with_expr(eid);
                                }
                                return Err(err);
                            }
                        }
                    }
                    PlanNode::Window {
                        input,
                        partition_by,
                        order_by,
                        window_exprs,
                    } => {
                        if window_exprs.is_empty() {
                            return Err(PlanBindError::invalid_request(
                                "Window must contain at least one window_expr",
                            )
                            .with_node(node_id));
                        }
                        relational_children.push(resolve_child(*input)?);
                        let mut shared_key_visits = 0usize;
                        let mut shared_key_subq_expr: Option<ExprId> = None;
                        for &p in partition_by {
                            let (visited, has_subq, first_subq) = expr_walker.walk_root(
                                node_id,
                                p,
                                exprs,
                                nodes.len(),
                                &mut direct_subqueries,
                            )?;
                            shared_key_visits = shared_key_visits.saturating_add(visited);
                            if has_subq && shared_key_subq_expr.is_none() {
                                shared_key_subq_expr = first_subq;
                            }
                        }
                        for key in order_by {
                            let (visited, has_subq, first_subq) = expr_walker.walk_root(
                                node_id,
                                key.expr,
                                exprs,
                                nodes.len(),
                                &mut direct_subqueries,
                            )?;
                            shared_key_visits = shared_key_visits.saturating_add(visited);
                            if has_subq && shared_key_subq_expr.is_none() {
                                shared_key_subq_expr = first_subq;
                            }
                        }
                        if window_exprs.len() > 1 {
                            if let Some(subq_eid) = shared_key_subq_expr {
                                return Err(PlanBindError::invalid_request(
                                    "Multi-expression Window stage cannot share partition_by/order_by containing subqueries",
                                )
                                .with_node(node_id)
                                .with_expr(subq_eid));
                            }
                            let replicated = shared_key_visits
                                .saturating_mul(window_exprs.len().saturating_sub(1));
                            expr_walker.total_visits =
                                expr_walker.total_visits.saturating_add(replicated);
                            if expr_walker.total_visits > MAX_EXPR_VISITS {
                                return Err(PlanBindError::invalid_request(format!(
                                    "Total expression visits exceed limit {MAX_EXPR_VISITS}"
                                ))
                                .with_node(node_id));
                            }
                        }
                        for w in window_exprs {
                            for &arg in &w.args {
                                expr_walker.walk_root(
                                    node_id,
                                    arg,
                                    exprs,
                                    nodes.len(),
                                    &mut direct_subqueries,
                                )?;
                            }
                            if let Some(f) = w.filter {
                                expr_walker.walk_root(
                                    node_id,
                                    f,
                                    exprs,
                                    nodes.len(),
                                    &mut direct_subqueries,
                                )?;
                            }
                        }
                    }
                    PlanNode::WithCtes { .. } => unreachable!("handled above"),
                }

                // Schedule in reverse (LIFO stack):
                // 1. BindNode (runs last)
                // 2. PushSubqueryScope -> bind direct subqueries -> PopSubqueryScope
                // 3. Relational children (run first)
                stack.push(WalkFrame::Emit(BindStep::BindNode { node_idx }));
                if !direct_subqueries.is_empty() {
                    stack.push(WalkFrame::Emit(BindStep::PopSubqueryScope));
                    for &(expr_id, subq_idx) in direct_subqueries.iter().rev() {
                        stack.push(WalkFrame::EnterNode {
                            node_idx: subq_idx,
                            plan_depth: plan_depth + 1,
                            subquery_depth: subquery_depth + 1,
                            via_expr: Some(expr_id),
                        });
                    }
                    stack.push(WalkFrame::Emit(BindStep::PushSubqueryScope { node_idx }));
                }
                for child_idx in relational_children.into_iter().rev() {
                    stack.push(WalkFrame::EnterNode {
                        node_idx: child_idx,
                        plan_depth: plan_depth + 1,
                        subquery_depth,
                        via_expr,
                    });
                }
            }
        }
    }

    Ok(steps)
}

fn bind_table_scan(
    table_name: &str,
    raw_schema: &Schema,
    projection: Option<&[u32]>,
    expected_schema: Option<&[PlanField]>,
    field_budget: &mut FieldBudget,
) -> Result<LogicalPlan, PlanBindError> {
    let output_width = projection.map_or(raw_schema.len(), <[u32]>::len);
    FieldBudget::check_width(output_width)?;
    field_budget.reserve(raw_schema.len())?;
    let mut fields = Vec::with_capacity(raw_schema.len());
    for field in &raw_schema.fields {
        let mut bound = field.clone().with_id(next_column_id());
        if bound.qualifier.is_none() {
            bound.qualifier = Some(table_name.to_owned());
        }
        fields.push(bound);
    }
    let bound_schema = Schema::new(fields);

    let ir_projection = if let Some(proj) = projection {
        let mut seen = HashSet::with_capacity(proj.len());
        let mut out = Vec::with_capacity(proj.len());
        for &raw_col_idx in proj {
            let col_idx = usize::try_from(raw_col_idx).map_err(|_| {
                PlanBindError::invalid_request(format!(
                    "Invalid TableScan projection index {raw_col_idx}"
                ))
            })?;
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
            out.push(col_idx);
        }
        Some(out)
    } else {
        None
    };

    let spec = TableScanSpec {
        table_name: table_name.to_owned(),
        schema: bound_schema,
        projection: ir_projection,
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
    plan_fields: &[PlanField],
    plan_rows: &[Vec<PlanLiteral>],
    field_budget: &mut FieldBudget,
) -> Result<LogicalPlan, PlanBindError> {
    if plan_fields.is_empty() {
        return Err(PlanBindError::invalid_request(
            "Values schema must contain at least one field",
        ));
    }
    field_budget.reserve(plan_fields.len())?;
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

fn bind_union(
    mut inputs: Vec<LogicalPlan>,
    field_budget: &mut FieldBudget,
) -> Result<LogicalPlan, PlanBindError> {
    let width = inputs[0].schema_ref().len();
    field_budget.reserve(width)?;
    let first_schema = inputs[0].schema();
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
            field_budget.reserve(width)?;
            let mut exprs = Vec::with_capacity(width);
            let mut fields = Vec::with_capacity(width);
            for (field, target) in s.fields.iter().zip(&common_types) {
                let col = goose_ir::col_ref(field);
                let expr = goose_function::coerce_to(col, target);
                let null = expr.nullable(&s);
                fields
                    .push(Field::new(&field.name, expr.get_type(), null).with_id(next_column_id()));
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
            let out_nullable = inputs.iter().any(|p| p.schema().field(idx).nullable)
                || nullable[idx];
            Field::new(&f.name, common_types[idx].clone(), out_nullable).with_id(next_column_id())
        })
        .collect();

    Ok(LogicalPlan::Union {
        inputs,
        schema: Schema::new(out_fields),
    })
}

#[allow(clippy::too_many_arguments)]
fn bind_join(
    left_plan: LogicalPlan,
    right_plan: LogicalPlan,
    kind: PlanJoinKind,
    condition: Option<ExprId>,
    exprs: &[ExprNode],
    outer_scopes: &[Schema],
    cte_def_outer_depths: &[usize],
    bound_nodes: &mut [Option<LogicalPlan>],
    field_budget: &mut FieldBudget,
    ctx: &dyn PlanBindContext,
    scratch: &mut ExprScratch<'_>,
) -> Result<LogicalPlan, PlanBindError> {
    if kind == PlanJoinKind::Cross && condition.is_some() {
        return Err(PlanBindError::invalid_request(
            "Cross join must not specify a join condition",
        ));
    }

    let join_type = kind.to_ir();
    let left_len = left_plan.schema_ref().len();
    let right_len = right_plan.schema_ref().len();
    let combined_width = left_len.checked_add(right_len).ok_or_else(|| {
        PlanBindError::invalid_request(format!(
            "Join schema width exceeds limit {MAX_OUTPUT_FIELDS}"
        ))
    })?;
    let out_width = match join_type {
        JoinType::LeftSemi | JoinType::LeftAnti => left_len,
        JoinType::RightSemi => right_len,
        _ => combined_width,
    };
    field_budget.reserve(out_width)?;
    if condition.is_some() {
        FieldBudget::check_width(combined_width)?;
    }

    let left_schema = left_plan.schema();
    let right_schema = right_plan.schema();

    let bound_condition = condition
        .map(|cond_id| {
            let combined_schema = left_schema.merge(&right_schema);
            let pred = bind_expr(
                exprs,
                cond_id,
                &combined_schema,
                outer_scopes,
                cte_def_outer_depths,
                bound_nodes,
                ctx,
                scratch,
            )?;
            match pred.get_type() {
                DataType::Boolean => Ok(pred),
                DataType::Null => Ok(goose_function::coerce_to(pred, &DataType::Boolean)),
                other => Err(PlanBindError::type_mismatch(format!(
                    "Join condition must be Boolean, got {other}"
                ))
                .with_expr(cond_id)),
            }
        })
        .transpose()?;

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
    outer_scopes: &[Schema],
    cte_def_outer_depths: &[usize],
    bound_nodes: &mut [Option<LogicalPlan>],
    field_budget: &mut FieldBudget,
    ctx: &dyn PlanBindContext,
    scratch: &mut ExprScratch<'_>,
) -> Result<LogicalPlan, PlanBindError> {
    if group_exprs.is_empty() && aggr_exprs.is_empty() {
        return Err(PlanBindError::invalid_request(
            "Aggregate must contain at least one group_expr or aggr_expr",
        ));
    }
    let out_width = group_exprs
        .len()
        .checked_add(usize::from(!grouping_sets.is_empty()))
        .and_then(|n| n.checked_add(aggr_exprs.len()))
        .ok_or_else(|| {
            PlanBindError::invalid_request(format!(
                "Aggregate output schema width exceeds limit {MAX_OUTPUT_FIELDS}"
            ))
        })?;
    field_budget.reserve(out_width)?;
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
        let typed = bind_expr(
            exprs,
            g.expr,
            &input_schema,
            outer_scopes,
            cte_def_outer_depths,
            bound_nodes,
            ctx,
            scratch,
        )?;
        bound_groups.push(typed);
    }

    let mut ir_sets = Vec::with_capacity(grouping_sets.len());
    for s in grouping_sets {
        let mut keys = Vec::with_capacity(s.keys.len());
        for &k in &s.keys {
            let idx = usize::try_from(k).map_err(|_| {
                PlanBindError::invalid_request(format!("Invalid grouping set key index {k}"))
            })?;
            keys.push(idx);
        }
        ir_sets.push(GroupingSet { id: s.id, keys });
    }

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
                    let arg = bind_expr(
                        exprs,
                        arg_id,
                        &input_schema,
                        outer_scopes,
                        cte_def_outer_depths,
                        bound_nodes,
                        ctx,
                        scratch,
                    )?;
                    bound_args.push(UntypedExpr::from(arg));
                }
                let bound_filter = filter
                    .map(|f_id| {
                        bind_expr(
                            exprs,
                            f_id,
                            &input_schema,
                            outer_scopes,
                            cte_def_outer_depths,
                            bound_nodes,
                            ctx,
                            scratch,
                        )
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
                func,
                args,
                distinct,
                filter,
                ..
            } => {
                if *distinct {
                    return Err(PlanBindError::not_supported(
                        "DISTINCT is not supported for external aggregates",
                    ));
                }
                let id = FunctionId::new(&func.namespace, &func.name, func.version);
                let mut typed_args = Vec::with_capacity(args.len());
                for &arg_id in args {
                    typed_args.push(bind_expr(
                        exprs,
                        arg_id,
                        &input_schema,
                        outer_scopes,
                        cte_def_outer_depths,
                        bound_nodes,
                        ctx,
                        scratch,
                    )?);
                }
                let call = udf_registry
                    .bind_agg_payload(&id, &mut typed_args, func.payload.clone())
                    .map_err(|e| PlanBindError::new(e.code, e.message))?;
                let bound_filter = filter
                    .map(|f_id| {
                        bind_expr(
                            exprs,
                            f_id,
                            &input_schema,
                            outer_scopes,
                            cte_def_outer_depths,
                            bound_nodes,
                            ctx,
                            scratch,
                        )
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
        key_fields
            .push(Field::new("grouping_set_id", DataType::Int64, false).with_id(next_column_id()));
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
        out_fields
            .push(Field::new(agg.alias(), expr.get_type(), nullable).with_id(next_column_id()));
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

fn parse_window_func(name: &str) -> Result<WindowFunc, PlanBindError> {
    match name.to_ascii_lowercase().as_str() {
        "row_number" => Ok(WindowFunc::RowNumber),
        "rank" => Ok(WindowFunc::Rank),
        "dense_rank" => Ok(WindowFunc::DenseRank),
        "ntile" => Ok(WindowFunc::Ntile),
        "percent_rank" => Ok(WindowFunc::PercentRank),
        "cume_dist" => Ok(WindowFunc::CumeDist),
        "sum" => Ok(WindowFunc::Sum),
        "avg" => Ok(WindowFunc::Avg),
        "min" => Ok(WindowFunc::Min),
        "max" => Ok(WindowFunc::Max),
        "count" => Ok(WindowFunc::Count),
        "lag" => Ok(WindowFunc::Lag),
        "lead" => Ok(WindowFunc::Lead),
        "first_value" => Ok(WindowFunc::FirstValue),
        "last_value" => Ok(WindowFunc::LastValue),
        "nth_value" => Ok(WindowFunc::NthValue),
        "stddev_samp" => Ok(WindowFunc::StddevSamp),
        "skewness_samp" => Ok(WindowFunc::SkewnessSamp),
        "skewness_pop" => Ok(WindowFunc::SkewnessPop),
        "kurtosis_samp" => Ok(WindowFunc::KurtosisSamp),
        "kurtosis_pop" => Ok(WindowFunc::KurtosisPop),
        _ => Err(PlanBindError::invalid_request(format!(
            "Unknown builtin window function '{name}'"
        ))),
    }
}

fn row_frame_bound_to_ir(bound: PlanRowFrameBound) -> FrameBound<u64> {
    match bound {
        PlanRowFrameBound::UnboundedPreceding => FrameBound::UnboundedPreceding,
        PlanRowFrameBound::Preceding(n) => FrameBound::Preceding(n),
        PlanRowFrameBound::CurrentRow => FrameBound::CurrentRow,
        PlanRowFrameBound::Following(n) => FrameBound::Following(n),
        PlanRowFrameBound::UnboundedFollowing => FrameBound::UnboundedFollowing,
    }
}

fn range_offset_to_ir(offset: &PlanRangeOffset) -> Result<RangeOffset, PlanBindError> {
    let ir = match offset {
        PlanRangeOffset::Exact { value, scale } => {
            let unscaled = value.parse::<i128>().map_err(|e| {
                PlanBindError::invalid_request(format!(
                    "Invalid RANGE exact offset '{value}': {e}"
                ))
            })?;
            RangeOffset::Exact(unscaled, *scale)
        }
        PlanRangeOffset::Float(f) => {
            return RangeOffset::new(&ScalarValue::Float64(f.to_f64()?))
                .map_err(|e| PlanBindError::invalid_request(e.to_string()));
        }
        PlanRangeOffset::Interval { months, micros } => {
            return RangeOffset::interval(*months, *micros)
                .map_err(|e| PlanBindError::invalid_request(e.to_string()));
        }
    };
    ir.validate()
        .map_err(|e| PlanBindError::invalid_request(e.to_string()))?;
    Ok(ir)
}

fn range_frame_bound_to_ir(
    bound: &PlanRangeFrameBound,
) -> Result<FrameBound<RangeOffset>, PlanBindError> {
    Ok(match bound {
        PlanRangeFrameBound::UnboundedPreceding => FrameBound::UnboundedPreceding,
        PlanRangeFrameBound::Preceding(offset) => {
            FrameBound::Preceding(range_offset_to_ir(offset)?)
        }
        PlanRangeFrameBound::CurrentRow => FrameBound::CurrentRow,
        PlanRangeFrameBound::Following(offset) => {
            FrameBound::Following(range_offset_to_ir(offset)?)
        }
        PlanRangeFrameBound::UnboundedFollowing => FrameBound::UnboundedFollowing,
    })
}

fn window_frame_to_ir(frame: &PlanWindowFrame) -> Result<WindowFrame, PlanBindError> {
    let ir = match frame {
        PlanWindowFrame::Rows { start, end } => WindowFrame::Rows {
            start: row_frame_bound_to_ir(*start),
            end: row_frame_bound_to_ir(*end),
        },
        PlanWindowFrame::Range { start, end } => WindowFrame::Range {
            start: range_frame_bound_to_ir(start)?,
            end: range_frame_bound_to_ir(end)?,
        },
    };
    ir.validate()
        .map_err(|e| PlanBindError::invalid_request(e.to_string()))?;
    Ok(ir)
}

fn contains_direct_aggregate(expr: &Expr) -> bool {
    let mut stack = vec![expr];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Aggregate { .. } => return true,
            // Aggregates inside nested subqueries belong to the subquery, not this window.
            Expr::ScalarSubquery(_)
            | Expr::Exists { .. }
            | Expr::Column { .. }
            | Expr::OuterColumn { .. }
            | Expr::Literal(_) => {}
            Expr::InSubquery { expr, .. }
            | Expr::UnaryExpr { expr, .. }
            | Expr::Cast { expr, .. }
            | Expr::TryCast { expr, .. }
            | Expr::Try(expr)
            | Expr::IsNull(expr)
            | Expr::IsNotNull(expr) => stack.push(expr),
            Expr::BinaryExpr { left, right, .. } => {
                stack.push(left);
                stack.push(right);
            }
            Expr::Between {
                expr, low, high, ..
            } => {
                stack.push(expr);
                stack.push(low);
                stack.push(high);
            }
            Expr::InList { expr, list, .. } => {
                stack.push(expr);
                stack.extend(list);
            }
            Expr::Case {
                operand,
                when_then,
                else_expr,
                ..
            } => {
                if let Some(op) = operand {
                    stack.push(op);
                }
                for (w, t) in when_then {
                    stack.push(w);
                    stack.push(t);
                }
                if let Some(el) = else_expr {
                    stack.push(el);
                }
            }
            Expr::ScalarFunction { args, .. } | Expr::ExternalScalar { args, .. } => {
                stack.extend(args);
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn bind_window(
    input_plan: LogicalPlan,
    partition_by: &[ExprId],
    order_by: &[PlanSortExpr],
    window_exprs: &[PlanWindowExpr],
    exprs: &[ExprNode],
    outer_scopes: &[Schema],
    cte_def_outer_depths: &[usize],
    bound_nodes: &mut [Option<LogicalPlan>],
    field_budget: &mut FieldBudget,
    ctx: &dyn PlanBindContext,
    scratch: &mut ExprScratch<'_>,
) -> Result<LogicalPlan, PlanBindError> {
    if window_exprs.is_empty() {
        return Err(PlanBindError::invalid_request(
            "Window must contain at least one window_expr",
        ));
    }
    let out_width = input_plan
        .schema_ref()
        .len()
        .checked_add(window_exprs.len())
        .ok_or_else(|| {
            PlanBindError::invalid_request(format!(
                "Window output schema width exceeds limit {MAX_OUTPUT_FIELDS}"
            ))
        })?;
    field_budget.reserve(out_width)?;

    let input_schema = input_plan.schema();

    let mut bound_partition_by = Vec::with_capacity(partition_by.len());
    for &p_id in partition_by {
        let typed = bind_expr(
            exprs,
            p_id,
            &input_schema,
            outer_scopes,
            cte_def_outer_depths,
            bound_nodes,
            ctx,
            scratch,
        )?;
        if contains_direct_aggregate(&typed) {
            return Err(PlanBindError::invalid_request(
                "Aggregate expression is not allowed inside window PARTITION BY",
            )
            .with_expr(p_id));
        }
        bound_partition_by.push(typed);
    }

    let mut bound_order_by = Vec::with_capacity(order_by.len());
    for key in order_by {
        let typed = bind_expr(
            exprs,
            key.expr,
            &input_schema,
            outer_scopes,
            cte_def_outer_depths,
            bound_nodes,
            ctx,
            scratch,
        )?;
        if contains_direct_aggregate(&typed) {
            return Err(PlanBindError::invalid_request(
                "Aggregate expression is not allowed inside window ORDER BY",
            )
            .with_expr(key.expr));
        }
        bound_order_by.push(SortExpr::new(typed, key.asc, key.nulls_first));
    }

    let mut bound_windows = Vec::with_capacity(window_exprs.len());
    let mut out_names = Vec::with_capacity(window_exprs.len());

    for w in window_exprs {
        if w.alias.is_empty() {
            return Err(PlanBindError::invalid_request(
                "Window expression alias must not be empty",
            ));
        }
        let func = parse_window_func(&w.func)?;
        if w.ignore_nulls && !func.supports_null_treatment() {
            return Err(PlanBindError::new(
                ErrorCode::InvalidSql,
                format!("IGNORE NULLS is not supported for {func:?}"),
            ));
        }
        let frame = w.frame.as_ref().map(window_frame_to_ir).transpose()?;
        if let Some(ir_frame) = frame {
            ir_frame
                .validate_order(&bound_order_by, &input_schema)
                .map_err(|e| {
                    let mut err = PlanBindError::invalid_request(e.to_string());
                    if order_by.len() == 1 {
                        err = err.with_expr(order_by[0].expr);
                    }
                    err
                })?;
        }

        let mut bound_args = Vec::with_capacity(w.args.len());
        for &arg_id in &w.args {
            let typed = bind_expr(
                exprs,
                arg_id,
                &input_schema,
                outer_scopes,
                cte_def_outer_depths,
                bound_nodes,
                ctx,
                scratch,
            )?;
            if contains_direct_aggregate(&typed) {
                return Err(PlanBindError::invalid_request(
                    "Aggregate expression is not allowed inside window arguments",
                )
                .with_expr(arg_id));
            }
            bound_args.push(UntypedExpr::from(typed));
        }

        let bound_filter = w
            .filter
            .map(|f_id| {
                if func.aggregate().is_none() {
                    return Err(PlanBindError::new(
                        ErrorCode::InvalidSql,
                        "FILTER is only supported on aggregate window functions",
                    )
                    .with_expr(f_id));
                }
                let typed = bind_expr(
                    exprs,
                    f_id,
                    &input_schema,
                    outer_scopes,
                    cte_def_outer_depths,
                    bound_nodes,
                    ctx,
                    scratch,
                )?;
                if contains_direct_aggregate(&typed) {
                    return Err(PlanBindError::invalid_request(
                        "Aggregate expression is not allowed inside window FILTER",
                    )
                    .with_expr(f_id));
                }
                if !matches!(typed.get_type(), DataType::Boolean | DataType::Null) {
                    return Err(PlanBindError::type_mismatch(format!(
                        "Window FILTER predicate must be Boolean, got {}",
                        typed.get_type()
                    ))
                    .with_expr(f_id));
                }
                Ok(Box::new(UntypedExpr::from(typed)))
            })
            .transpose()?;

        let untyped = UntypedWindowExpr {
            func,
            args: bound_args,
            partition_by: bound_partition_by
                .iter()
                .cloned()
                .map(UntypedExpr::from)
                .collect(),
            order_by: bound_order_by
                .iter()
                .cloned()
                .map(UntypedSortExpr::from)
                .collect(),
            frame,
            filter: bound_filter,
            ignore_nulls: w.ignore_nulls,
        };

        let checked = goose_function::type_check_window(untyped, &input_schema).map_err(|e| {
            let mut err = PlanBindError::new(e.code, e.message.clone());
            let lower = e.message.to_ascii_lowercase();
            if func.is_offset() {
                if w.args.len() >= 2 && lower.contains("offset") {
                    err = err.with_expr(w.args[1]);
                } else if w.args.len() == 3 && lower.contains("default") {
                    err = err.with_expr(w.args[2]);
                } else if let Some(&arg_id) = w.args.first() {
                    err = err.with_expr(arg_id);
                }
            } else if func == WindowFunc::NthValue
                && w.args.len() >= 2
                && (e.message.contains("NTH_VALUE")
                    || lower.contains("index")
                    || lower.contains("integer"))
            {
                err = err.with_expr(w.args[1]);
            } else if let Some(&arg_id) = w.args.first() {
                err = err.with_expr(arg_id);
            }
            err
        })?;

        if checked.func.is_offset()
            && let Some(default_arg) = checked.args.get(2)
            && default_arg.contains_external()
        {
            let props = goose_function::expr_properties(default_arg, Some(&input_schema));
            if !props.is_infallible() || props.volatility == Volatility::Volatile {
                return Err(PlanBindError::not_supported(
                    "Fallible or volatile external scalar default in LAG/LEAD is not supported",
                )
                .with_expr(w.args[2]));
            }
        }

        if checked.filter.is_some() {
            for (arg, &arg_id) in checked.args.iter().zip(&w.args) {
                if arg.contains_volatile_external() {
                    return Err(PlanBindError::not_supported(
                        "Volatile external scalar argument in filtered window expression is not supported",
                    )
                    .with_expr(arg_id));
                }
            }
        }

        bound_windows.push(checked);
        out_names.push(w.alias.as_str());
    }

    if bound_windows.len() > 1 {
        for (w, name) in bound_windows.iter().zip(&out_names) {
            if !w.can_share_stage() {
                return Err(PlanBindError::invalid_request(format!(
                    "Window expression '{name}' cannot share a multi-expression Window stage"
                )));
            }
        }
    }

    let mut win_schema = WindowExpr::stage_schema(&bound_windows, &out_names, None, &input_schema)
        .map_err(|e| PlanBindError::invalid_request(e.to_string()))?;

    // Preserve original ColumnIds on all pass-through input fields while assigning fresh
    // ColumnIds to every newly appended window output field.
    for field in &mut win_schema.fields[input_schema.len()..] {
        field.id = next_column_id();
    }

    Ok(LogicalPlan::Window {
        input: Box::new(input_plan),
        window_exprs: bound_windows,
        partition_limit: None,
        schema: win_schema,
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
#[allow(clippy::too_many_arguments)]
fn bind_expr(
    exprs: &[ExprNode],
    root: ExprId,
    schema: &Schema,
    outer_scopes: &[Schema],
    cte_def_outer_depths: &[usize],
    bound_nodes: &mut [Option<LogicalPlan>],
    ctx: &dyn PlanBindContext,
    scratch: &mut ExprScratch<'_>,
) -> Result<Expr, PlanBindError> {
    scratch.reset();
    let root_idx = expr_index(root, exprs.len()).map_err(|e| e.with_expr(root))?;
    let res = bind_expr_inner(
        exprs,
        root_idx,
        schema,
        outer_scopes,
        cte_def_outer_depths,
        bound_nodes,
        ctx,
        scratch,
    )
    .map_err(|e| e.with_expr(root));
    scratch.reset();
    res
}

#[allow(clippy::too_many_arguments)]
fn bind_expr_inner(
    exprs: &[ExprNode],
    root_idx: usize,
    schema: &Schema,
    outer_scopes: &[Schema],
    cte_def_outer_depths: &[usize],
    bound_nodes: &mut [Option<LogicalPlan>],
    ctx: &dyn PlanBindContext,
    scratch: &mut ExprScratch<'_>,
) -> Result<Expr, PlanBindError> {
    let udf_registry = ctx.udf_registry();
    expr_postorder(exprs, root_idx, scratch)?;

    for i in 0..scratch.order.len() {
        let idx = scratch.order[i];
        let eid = ExprId(idx as u32);
        let untyped = match &exprs[idx] {
            ExprNode::Column { index } => {
                let col_idx = usize::try_from(*index).map_err(|_| {
                    PlanBindError::invalid_request(format!("Invalid column index {index}"))
                        .with_expr(eid)
                })?;
                let field = schema.fields.get(col_idx).ok_or_else(|| {
                    PlanBindError::invalid_request(format!(
                        "Column index {index} out of range (schema width {})",
                        schema.len()
                    ))
                    .with_expr(eid)
                })?;
                UntypedExpr::Column {
                    id: field.column_id(),
                    qualifier: field.qualifier.clone(),
                    name: field.name.clone(),
                }
            }
            ExprNode::OuterColumn { depth, index } => {
                let depth_usize = usize::try_from(*depth).map_err(|_| {
                    PlanBindError::invalid_request(format!("Invalid OuterColumn depth {depth}"))
                        .with_expr(eid)
                })?;
                if depth_usize == 0 || depth_usize > outer_scopes.len() {
                    return Err(PlanBindError::invalid_request(format!(
                        "OuterColumn depth {depth} out of range (enclosing subquery depth {})",
                        outer_scopes.len()
                    ))
                    .with_expr(eid));
                }
                let target_scope_idx = outer_scopes.len() - depth_usize;
                if let Some(&boundary_depth) = cte_def_outer_depths.last()
                    && target_scope_idx < boundary_depth
                {
                    return Err(PlanBindError::not_supported(
                        "OuterColumn cannot reference across a CTE definition boundary inside a subquery",
                    )
                    .with_expr(eid));
                }
                let scope = &outer_scopes[target_scope_idx];
                let col_idx = usize::try_from(*index).map_err(|_| {
                    PlanBindError::invalid_request(format!("Invalid OuterColumn index {index}"))
                        .with_expr(eid)
                })?;
                let field = scope.fields.get(col_idx).ok_or_else(|| {
                    PlanBindError::invalid_request(format!(
                        "OuterColumn index {index} out of range at depth {depth} (scope width {})",
                        scope.len()
                    ))
                    .with_expr(eid)
                })?;
                UntypedExpr::OuterColumn {
                    id: field.column_id(),
                    qualifier: field.qualifier.clone(),
                    name: field.name.clone(),
                    data_type: field.data_type.clone(),
                    nullable: field.nullable,
                    depth: depth_usize,
                }
            }
            ExprNode::Literal { value: lit } => {
                UntypedExpr::Literal(literal_to_ir(lit).map_err(|e| e.with_expr(eid))?)
            }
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
                let target = data_type.to_ir().map_err(|e| e.with_expr(eid))?;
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
                    )
                    .with_expr(eid));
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
                        ))
                        .with_expr(eid));
                    }
                    let ts = scratch
                        .clock
                        .resolve_micros(ctx)
                        .map_err(|e| e.with_expr(eid))?;
                    if name.eq_ignore_ascii_case("CURRENT_DATE") {
                        let day = goose_function::temporal::date32_in_time_zone(
                            ts,
                            scratch.clock.session_timezone,
                        )
                        .map_err(|e| PlanBindError::new(e.code, e.message.clone()).with_expr(eid))?;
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
                            .with_expr(eid)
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
                        ))
                        .with_expr(eid));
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
            ExprNode::ExternalScalar { func, args } => {
                let id = FunctionId::new(&func.namespace, &func.name, func.version);
                let mut typed_args = Vec::with_capacity(args.len());
                for &arg_id in args {
                    let arg_untyped = take_expr(&mut scratch.built, arg_id)?;
                    let typed = goose_function::type_check_with(arg_untyped, schema, udf_registry)
                        .map_err(|e| {
                            PlanBindError::new(e.code, e.message.clone()).with_expr(arg_id)
                        })?;
                    typed_args.push(typed);
                }
                let bound = udf_registry
                    .bind_payload(&id, typed_args, func.payload.clone())
                    .map_err(|e| PlanBindError::new(e.code, e.message).with_expr(eid))?;
                UntypedExpr::from(bound)
            }
            ExprNode::ScalarSubquery { subquery } => {
                let subq =
                    take_bound_node(bound_nodes, *subquery).map_err(|e| e.with_expr(eid))?;
                if subq.schema().len() != 1 {
                    return Err(PlanBindError::invalid_request(format!(
                        "ScalarSubquery requires exactly 1 output column, got {}",
                        subq.schema().len()
                    ))
                    .with_expr(eid));
                }
                UntypedExpr::ScalarSubquery(Box::new(subq))
            }
            ExprNode::Exists { subquery, negated } => {
                let subq =
                    take_bound_node(bound_nodes, *subquery).map_err(|e| e.with_expr(eid))?;
                UntypedExpr::Exists {
                    subquery: Box::new(subq),
                    negated: *negated,
                }
            }
            ExprNode::InSubquery {
                expr,
                subquery,
                negated,
            } => {
                let probe = take_expr(&mut scratch.built, *expr)?;
                let subq =
                    take_bound_node(bound_nodes, *subquery).map_err(|e| e.with_expr(eid))?;
                if subq.schema().len() != 1 {
                    return Err(PlanBindError::invalid_request(format!(
                        "InSubquery requires exactly 1 output column, got {}",
                        subq.schema().len()
                    ))
                    .with_expr(eid));
                }
                UntypedExpr::InSubquery {
                    comparison: BinaryOp::Eq,
                    expr: Box::new(probe),
                    subquery: Box::new(subq),
                    negated: *negated,
                }
            }
        };
        scratch.built[idx] = Some(untyped);
    }

    let root_untyped = scratch.built[root_idx].take().ok_or_else(|| {
        PlanBindError::invalid_request("Root expression node was not built")
            .with_expr(ExprId(root_idx as u32))
    })?;

    goose_function::type_check_with(root_untyped, schema, udf_registry)
        .map_err(|e| PlanBindError::new(e.code, e.message.clone()))
}

fn take_expr(built: &mut [Option<UntypedExpr>], id: ExprId) -> Result<UntypedExpr, PlanBindError> {
    let idx = expr_index(id, built.len()).map_err(|e| e.with_expr(id))?;
    built[idx].take().ok_or_else(|| {
        PlanBindError::invalid_request(format!(
            "ExprId({}) referenced more than once within one expression",
            id.0
        ))
        .with_expr(id)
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
        let eid = ExprId(idx as u32);
        match scratch.state[idx] {
            1 => {
                return Err(PlanBindError::invalid_request(format!(
                    "Cycle detected at ExprId({idx})"
                ))
                .with_expr(eid));
            }
            2 => {
                return Err(PlanBindError::invalid_request(format!(
                    "Shared ExprId({idx}) within one expression is not allowed"
                ))
                .with_expr(eid));
            }
            _ => {}
        }
        scratch.state[idx] = 1;
        scratch.stack.push((idx, true));

        let mut push_child = |child: ExprId| -> Result<(), PlanBindError> {
            let child_idx = expr_index(child, exprs.len()).map_err(|e| e.with_expr(child))?;
            match scratch.state[child_idx] {
                1 => {
                    return Err(PlanBindError::invalid_request(format!(
                        "Cycle detected at ExprId({child_idx})"
                    ))
                    .with_expr(child));
                }
                2 => {
                    return Err(PlanBindError::invalid_request(format!(
                        "Shared ExprId({child_idx}) within one expression is not allowed"
                    ))
                    .with_expr(child));
                }
                _ => {}
            }
            scratch.stack.push((child_idx, false));
            Ok(())
        };

        match &exprs[idx] {
            ExprNode::Column { .. }
            | ExprNode::OuterColumn { .. }
            | ExprNode::Literal { .. }
            | ExprNode::ScalarSubquery { .. }
            | ExprNode::Exists { .. } => {}
            ExprNode::InSubquery { expr, .. } => {
                push_child(*expr)?;
            }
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
