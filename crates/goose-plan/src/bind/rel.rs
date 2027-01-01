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

use std::collections::HashSet;

use goose_common::ErrorCode;
use goose_function::FuncRegistry;
use goose_ir::AggFunc;
use goose_ir::AggregateFunctionRef;
use goose_ir::DataType;
use goose_ir::Expr;
use goose_ir::Field;
use goose_ir::FrameBound;
use goose_ir::FunctionId;
use goose_ir::GroupingSet;
use goose_ir::JoinKind;
use goose_ir::JoinType;
use goose_ir::LogicalPlan;
use goose_ir::RangeOffset;
use goose_ir::ScalarValue;
use goose_ir::Schema;
use goose_ir::SortExpr;
use goose_ir::TableScanSpec;
use goose_ir::UntypedExpr;
use goose_ir::UntypedSortExpr;
use goose_ir::UntypedWindowExpr;
use goose_ir::Volatility;
use goose_ir::WindowExpr;
use goose_ir::WindowFrame;
use goose_ir::WindowFunc;
use goose_ir::next_column_id;

use crate::wire::ExprId;
use crate::wire::ExprNode;
use crate::wire::MAX_OUTPUT_FIELDS;
use crate::wire::MAX_VALUES_CELLS;
use crate::wire::MAX_VALUES_ROWS;
use crate::wire::PlanAggExpr;
use crate::wire::PlanField;
use crate::wire::PlanGroupExpr;
use crate::wire::PlanGroupingSet;
use crate::wire::PlanJoinKind;
use crate::wire::PlanLiteral;
use crate::wire::PlanRangeFrameBound;
use crate::wire::PlanRangeOffset;
use crate::wire::PlanRowFrameBound;
use crate::wire::PlanSortExpr;
use crate::wire::PlanWindowExpr;
use crate::wire::PlanWindowFrame;

use super::FieldBudget;
use super::PlanBindContext;
use super::PlanBindError;
use super::expr::ExprScratch;
use super::expr::bind_expr;
use super::expr::literal_to_ir;

pub(super) fn bind_table_scan(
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
        scan_fields: Vec::new(),
        filter_scan_fields: Vec::new(),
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

pub(super) fn bind_values(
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

pub(super) fn bind_union(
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
pub(super) fn bind_join(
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
pub(super) fn bind_aggregate(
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
pub(super) fn bind_window(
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
