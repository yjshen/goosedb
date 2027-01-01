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

use goose_ir::BinaryOp;
use goose_ir::DataType;
use goose_ir::Expr;
use goose_ir::FunctionId;
use goose_ir::LogicalPlan;
use goose_ir::ScalarFunc;
use goose_ir::ScalarValue;
use goose_ir::Schema;
use goose_ir::UntypedExpr;

use crate::wire::ExprId;
use crate::wire::ExprNode;
use crate::wire::PlanLiteral;

use super::PlanBindContext;
use super::PlanBindError;
use super::expr_index;
use super::take_bound_node;

pub(super) fn literal_to_ir(lit: &PlanLiteral) -> Result<ScalarValue, PlanBindError> {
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

pub(super) struct StatementClock<'a> {
    pub(super) explicit_micros: Option<i64>,
    pub(super) cached_micros: Option<i64>,
    pub(super) session_timezone: Option<&'a str>,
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
pub(super) struct ExprScratch<'a> {
    state: Vec<u8>,
    built: Vec<Option<UntypedExpr>>,
    order: Vec<usize>,
    stack: Vec<(usize, bool)>,
    clock: StatementClock<'a>,
}

impl<'a> ExprScratch<'a> {
    pub(super) fn new(len: usize, clock: StatementClock<'a>) -> Self {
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
pub(super) fn bind_expr(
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
