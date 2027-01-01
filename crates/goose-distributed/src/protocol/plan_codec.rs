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

//! Derived `rkyv` wire codecs and post-decode semantic validators for physical plans,
//! expressions, schemas, scalars, data types, sink specs, partitioning, and execution profiles.

use std::collections::BTreeSet;
use std::sync::Arc;

use goose_exec::metrics::ExecutionProfileNode;
use goose_exec::operators::hash_agg::HashAggMode;
use goose_exec::planner::PhysicalPlan;
pub(crate) use goose_exec::wire_buf::decode_rkyv_bytes;
#[cfg(feature = "test-utils")]
use goose_exec::wire_buf::decode_rkyv_from;
#[cfg(feature = "test-utils")]
pub use goose_exec::wire_buf::decode_scalar;
pub(crate) use goose_exec::wire_buf::encode_rkyv_bytes;
#[cfg(feature = "test-utils")]
use goose_exec::wire_buf::encode_rkyv_into;
#[cfg(feature = "test-utils")]
pub use goose_exec::wire_buf::encode_scalar;
use goose_exec::wire_buf::validate_datatype;
use goose_exec::wire_buf::validate_scalar;
pub(crate) use goose_exec::wire_buf::validate_schema;
use goose_ir::FunctionId;
use goose_ir::AsofJoinType;
use goose_ir::DataType;
use goose_ir::Expr;
use goose_ir::PartitionTransform;
use goose_ir::Partitioning;
use goose_ir::Schema;
use goose_ir::SinkFormat;
use goose_ir::SinkOptions;
use goose_ir::SinkSpec;
use goose_ir::WindowExpr;
use goose_ir::WindowFrame;

use crate::DistributedError;
#[cfg(feature = "test-utils")]
use crate::protocol::buf::BufReader;
#[cfg(feature = "test-utils")]
use crate::protocol::buf::BufWriter;
use crate::protocol::wire::KeyRange;

const MAX_TREE_DEPTH: usize = 96;
const MAX_PLAN_DEPTH: usize = 512;
const MAX_PLAN_NODES: usize = 8192;

#[stacksafe::stacksafe]
fn validate_expr(
    expr: &Expr,
    depth: usize,
    mut required: Option<&mut BTreeSet<FunctionId>>,
    allow_volatile: bool,
) -> exn::Result<(), DistributedError> {
    if depth >= MAX_TREE_DEPTH {
        exn::bail!(DistributedError::data_corruption(
            "Wire nesting depth exceeds the decode limit"
        ));
    }
    let next = depth + 1;
    let allow_volatile = allow_volatile && !expr.is_conditional();
    match expr {
        Expr::OuterColumn { .. }
        | Expr::ScalarSubquery(_)
        | Expr::InSubquery { .. }
        | Expr::Exists { .. } => {
            exn::bail!(DistributedError::data_corruption(
                "Unresolved subquery in physical expression"
            ));
        }
        Expr::Column { data_type, .. } => validate_datatype(data_type),
        Expr::Literal(sv) => validate_scalar(sv),
        Expr::ExternalScalar { udf, args } => {
            if !udf.valid() || args.len() != udf.argument_types.len() {
                exn::bail!(DistributedError::data_corruption(
                    "Malformed external scalar descriptor"
                ));
            }
            for arg in args {
                validate_expr(arg, next, required.as_deref_mut(), allow_volatile)?;
            }
            let Some(required) = required else {
                exn::bail!(DistributedError::new(
                    goose_ir::ErrorCode::NotSupported,
                    "External scalar requires ProjectExec, FilterExec, or a non-volatile HashJoin residual filter"
                ));
            };
            if !allow_volatile && udf.volatility == goose_ir::Volatility::Volatile {
                exn::bail!(DistributedError::new(
                    goose_ir::ErrorCode::NotSupported,
                    "Volatile external scalar requires an unconditional projection"
                ));
            }
            required.insert(udf.id.clone());
            if !udf.accepts(args) {
                exn::bail!(DistributedError::data_corruption(
                    "External scalar argument type mismatch"
                ));
            }
            Ok(())
        }
        Expr::BinaryExpr {
            left,
            right,
            data_type,
            ..
        } => {
            validate_expr(left, next, required.as_deref_mut(), allow_volatile)?;
            validate_expr(right, next, required.as_deref_mut(), allow_volatile)?;
            validate_datatype(data_type)
        }
        Expr::UnaryExpr {
            expr, data_type, ..
        }
        | Expr::Cast { expr, data_type }
        | Expr::TryCast { expr, data_type } => {
            validate_expr(expr, next, required.as_deref_mut(), allow_volatile)?;
            validate_datatype(data_type)
        }
        Expr::Try(inner) | Expr::IsNull(inner) | Expr::IsNotNull(inner) => {
            validate_expr(inner, next, required.as_deref_mut(), allow_volatile)
        }
        Expr::Aggregate {
            func,
            args,
            order_by,
            distinct,
            ignore_nulls,
            limit,
            filter,
            data_type,
        } => {
            let goose_ir::AggregateFunctionRef::Builtin(func) = func else {
                exn::bail!(DistributedError::new(
                    goose_ir::ErrorCode::NotSupported,
                    "External aggregate requires HashAggExec"
                ));
            };
            if !order_by.is_empty() && (*distinct || !func.accepts_order_by()) {
                exn::bail!(DistributedError::data_corruption(
                    "Invalid ordered aggregate"
                ));
            }
            if *ignore_nulls && !func.supports_ignore_nulls() {
                exn::bail!(DistributedError::data_corruption(
                    "Invalid IGNORE NULLS aggregate"
                ));
            }
            if limit.is_some() && !func.supports_limit() {
                exn::bail!(DistributedError::data_corruption("Invalid aggregate LIMIT"));
            }
            if !func.valid_ordered_set(args, order_by) {
                exn::bail!(DistributedError::data_corruption(
                    "Invalid ordered-set aggregate"
                ));
            }
            for arg in args {
                validate_expr(arg, next, required.as_deref_mut(), allow_volatile)?;
            }
            for sort in order_by {
                validate_expr(&sort.expr, next, required.as_deref_mut(), allow_volatile)?;
            }
            if let Some(predicate) = filter {
                validate_expr(predicate, next, required.as_deref_mut(), allow_volatile)?;
            }
            validate_datatype(data_type)
        }
        Expr::ScalarFunction {
            args, data_type, ..
        } => {
            for arg in args {
                validate_expr(arg, next, required.as_deref_mut(), allow_volatile)?;
            }
            validate_datatype(data_type)
        }
        Expr::Case {
            operand,
            when_then,
            else_expr,
            data_type,
        } => {
            if let Some(op) = operand {
                validate_expr(op, next, required.as_deref_mut(), allow_volatile)?;
            }
            for (when, then) in when_then {
                validate_expr(when, next, required.as_deref_mut(), allow_volatile)?;
                validate_expr(then, next, required.as_deref_mut(), allow_volatile)?;
            }
            if let Some(els) = else_expr {
                validate_expr(els, next, required.as_deref_mut(), allow_volatile)?;
            }
            validate_datatype(data_type)
        }
        Expr::Between {
            expr, low, high, ..
        } => {
            validate_expr(expr, next, required.as_deref_mut(), allow_volatile)?;
            validate_expr(low, next, required.as_deref_mut(), allow_volatile)?;
            validate_expr(high, next, required.as_deref_mut(), allow_volatile)
        }
        Expr::InList { expr, list, .. } => {
            validate_expr(expr, next, required.as_deref_mut(), allow_volatile)?;
            for item in list {
                validate_expr(item, next, required.as_deref_mut(), allow_volatile)?;
            }
            Ok(())
        }
    }
}

pub(crate) fn validate_builtin_expr(
    expr: &Expr,
    depth: usize,
) -> exn::Result<(), DistributedError> {
    validate_expr(expr, depth, None, false)
}

pub(crate) fn validate_partitioning(p: &Partitioning) -> exn::Result<(), DistributedError> {
    if let Partitioning::Hash(exprs, _) = p {
        for expr in exprs {
            validate_builtin_expr(expr, 0)?;
        }
    }
    Ok(())
}

fn validate_window(w: &WindowExpr, depth: usize) -> exn::Result<(), DistributedError> {
    if w.ignore_nulls && !w.func.supports_null_treatment() {
        exn::bail!(DistributedError::data_corruption(
            "Invalid IGNORE NULLS window function"
        ));
    }
    for arg in &w.args {
        validate_builtin_expr(arg, depth)?;
    }
    for expr in &w.partition_by {
        validate_builtin_expr(expr, depth)?;
    }
    for sort in &w.order_by {
        validate_builtin_expr(&sort.expr, depth)?;
    }
    if let Some(WindowFrame::Range { start, end }) = &w.frame {
        for bound in [start, end] {
            if let Some(n) = bound.offset() {
                n.validate()
                    .map_err(|e| DistributedError::data_corruption(e.to_string()))?;
            }
        }
    }
    validate_datatype(&w.data_type)?;
    if let Some(predicate) = &w.filter {
        validate_builtin_expr(predicate, depth)?;
    }
    Ok(())
}

fn validate_scan_key_sets(
    sets: &[goose_ir::ScanKeySet],
    schema: &Schema,
) -> exn::Result<(), DistributedError> {
    let invalid = || DistributedError::data_corruption("Invalid integer scan membership");
    if sets.len() > KeyRange::MAX_FILTER_KEYS {
        return Err(invalid().into());
    }
    let mut total_words = 0usize;
    for (idx, set) in sets.iter().enumerate() {
        let span = KeyRange::word_count(set.base, set.max);
        let len = set.words.len() as u64;
        total_words = total_words.saturating_add(set.words.len());
        let shape = if set.is_bloom {
            len.is_power_of_two()
        } else {
            len == span || (len < span && len.is_power_of_two())
        };
        if set.base > set.max
            || set.base & 63 != 0
            || !shape
            || total_words > KeyRange::MAX_WORDS
            || sets[..idx].iter().any(|prev| prev.slot == set.slot)
            || !schema
                .fields
                .get(set.slot)
                .is_some_and(|f| match f.data_type {
                    DataType::Int32 | DataType::Date32 => {
                        i32::try_from(set.base).is_ok() && i32::try_from(set.max).is_ok()
                    }
                    DataType::Int64 | DataType::TimestampMicros | DataType::Decimal(..) => true,
                    _ => false,
                })
        {
            return Err(invalid().into());
        }
    }
    Ok(())
}

pub(crate) fn validate_sink_spec(spec: &SinkSpec) -> exn::Result<(), DistributedError> {
    if let SinkFormat::Custom(name) = &spec.format {
        let len = name.len();
        if !(1..=64).contains(&len)
            || SinkFormat::from_str_or_custom(name)
                .ok()
                .filter(|f| f.custom_driver() == Some(name.as_ref()))
                .is_none()
        {
            exn::bail!(DistributedError::data_corruption(
                "Invalid custom sink format name"
            ));
        }
    }
    let opts = &spec.options;
    let has_iceberg_extra = !opts.iceberg_partitions.is_empty()
        || opts.iceberg_base_spec.is_some()
        || !opts.iceberg_temporal_columns.is_empty()
        || opts.iceberg_data_format.is_some()
        || opts.expected_version.is_checked()
        || !opts.commit_properties.is_empty()
        || !opts.sort_order.is_empty();
    if has_iceberg_extra && spec.format != SinkFormat::Iceberg {
        exn::bail!(DistributedError::data_corruption(
            "Iceberg options require an Iceberg sink"
        ));
    }
    if spec.write_mode != goose_ir::SinkWriteMode::Overwrite
        && opts.table_properties.values().any(Option::is_none)
    {
        exn::bail!(DistributedError::data_corruption(
            "Property removal requires overwrite"
        ));
    }
    if opts.table_properties.len() > 1024 {
        exn::bail!(DistributedError::data_corruption(
            "Invalid sink table property count"
        ));
    }
    opts.validate_expected_version()
        .map_err(|e| DistributedError::data_corruption(e.to_string()))?;
    opts.validate_commit_properties()
        .map_err(|e| DistributedError::data_corruption(e.to_string()))?;
    for part in &opts.iceberg_partitions {
        if let PartitionTransform::Bucket(w) | PartitionTransform::Truncate(w) = part.transform
            && (w == 0 || w > i32::MAX as u32)
        {
            exn::bail!(DistributedError::data_corruption(
                "Invalid Iceberg partition transform"
            ));
        }
    }
    if opts.iceberg_catalog.is_some() && spec.format != SinkFormat::Iceberg {
        exn::bail!(DistributedError::data_corruption(
            "Iceberg catalog publication requires an Iceberg sink"
        ));
    }
    if opts.cas_generic_catalog.is_some()
        && (matches!(spec.format, SinkFormat::Iceberg | SinkFormat::Memory)
            || opts.iceberg_catalog.is_some())
    {
        exn::bail!(DistributedError::data_corruption(
            "Generic CAS catalog publication requires a non-Iceberg persistent sink"
        ));
    }
    if opts.goose_table.is_some() && spec.format != SinkFormat::Goose {
        exn::bail!(DistributedError::data_corruption(
            "Goose table option requires a Goose sink"
        ));
    }
    if !opts.column_options.is_empty() {
        if opts.column_options.len() > 4096 {
            exn::bail!(DistributedError::data_corruption(
                "Invalid sink column option count"
            ));
        }
        let mut budget = 1024 * 1024usize;
        for (name, col_opts) in &opts.column_options {
            if !(1..=1024).contains(&name.len()) || name.len() > budget {
                exn::bail!(DistributedError::data_corruption(
                    "Invalid sink column option byte length"
                ));
            }
            budget -= name.len();
            if col_opts.encoding.is_none() && col_opts.compression.is_none() {
                exn::bail!(DistributedError::data_corruption(
                    "Empty sink column options"
                ));
            }
            for val in [&col_opts.encoding, &col_opts.compression]
                .into_iter()
                .flatten()
            {
                if !(1..=128).contains(&val.len()) || val.len() > budget {
                    exn::bail!(DistributedError::data_corruption(
                        "Invalid sink column option byte length"
                    ));
                }
                budget -= val.len();
            }
        }
    }
    if !opts.format_options.is_empty() {
        if opts.format_options.len() > SinkOptions::MAX_FORMAT_OPTIONS {
            exn::bail!(DistributedError::data_corruption(
                "Invalid sink format option count"
            ));
        }
        let mut remaining_bytes = SinkOptions::MAX_FORMAT_OPTION_TOTAL_BYTES;
        for (key, value) in &opts.format_options {
            if !(1..=SinkOptions::MAX_FORMAT_OPTION_KEY_BYTES).contains(&key.len())
                || key.len() > remaining_bytes
            {
                exn::bail!(DistributedError::data_corruption(
                    "Invalid sink format option byte length"
                ));
            }
            remaining_bytes -= key.len();
            if value.len() > SinkOptions::MAX_FORMAT_OPTION_VALUE_BYTES
                || value.len() > remaining_bytes
            {
                exn::bail!(DistributedError::data_corruption(
                    "Invalid sink format option byte length"
                ));
            }
            remaining_bytes -= value.len();
        }
    }
    opts.validate_format_options(&spec.format)
        .map_err(|e| DistributedError::data_corruption(e.to_string()).into())
}

#[derive(Default)]
struct Requirements {
    scalars: BTreeSet<FunctionId>,
    aggregates: BTreeSet<goose_ir::ExternalAggregateRef>,
}

#[derive(Clone, Default)]
pub(crate) struct JobRequirements {
    pub scalars: Arc<[FunctionId]>,
    pub aggregates: Arc<[goose_ir::ExternalAggregateRef]>,
}

impl JobRequirements {
    pub(crate) fn is_empty(&self) -> bool {
        self.scalars.is_empty() && self.aggregates.is_empty()
    }
}

/// Every accepted external placement contributes its exact ID to OpenJob.
///
/// Traverses the physical plan iteratively with an explicit stack, depth guard, and node budget
/// so deep linear chains of `Project`/`Filter` operators do not hit expression recursion limits
/// while keeping recursive `Drop`/visitors stack-safe.
pub(crate) fn validate_physical_plan(
    plan: &PhysicalPlan,
    depth: usize,
) -> exn::Result<JobRequirements, DistributedError> {
    let mut required = Requirements::default();
    let mut stack = vec![(plan, depth)];
    let mut visited = 0usize;

    while let Some((node, cur_depth)) = stack.pop() {
        if cur_depth > MAX_PLAN_DEPTH {
            exn::bail!(DistributedError::data_corruption(
                "Wire physical plan depth exceeds the decode limit"
            ));
        }
        visited += 1;
        if visited > MAX_PLAN_NODES {
            exn::bail!(DistributedError::data_corruption(
                "Wire physical plan node count exceeds the decode limit"
            ));
        }
        let next_depth = cur_depth + 1;
        match node {
            PhysicalPlan::Scan { spec } => {
                validate_schema(&spec.schema)?;
                if let Some(projection) = &spec.projection {
                    for &idx in projection {
                        if idx >= spec.schema.len() {
                            exn::bail!(DistributedError::data_corruption(format!(
                                "Invalid TableScan projection index {idx} for schema of width {}",
                                spec.schema.len()
                            )));
                        }
                    }
                }
                for filter in &spec.filters {
                    validate_builtin_expr(filter, 0)?;
                }
                validate_scan_key_sets(&spec.key_sets, &spec.schema)?;
            }
            PhysicalPlan::Values { schema, rows } => {
                validate_schema(schema)?;
                for row in rows {
                    for sv in row {
                        validate_scalar(sv)?;
                    }
                }
            }
            PhysicalPlan::EmptyRelation { schema, .. } => validate_schema(schema)?,
            PhysicalPlan::Filter { input, predicate } => {
                validate_expr(predicate, 0, Some(&mut required.scalars), false)?;
                stack.push((input, next_depth));
            }
            PhysicalPlan::Project {
                input,
                exprs,
                schema,
            } => {
                for expr in exprs {
                    validate_expr(expr, 0, Some(&mut required.scalars), true)?;
                }
                validate_schema(schema)?;
                stack.push((input, next_depth));
            }
            PhysicalPlan::Unnest {
                mode,
                outer_on,
                input,
                exprs,
                fields,
            } => {
                for field in fields {
                    validate_datatype(&field.data_type)?;
                }
                for expr in exprs {
                    validate_builtin_expr(expr, 0)?;
                }
                if let Some(on) = outer_on {
                    validate_builtin_expr(on, 0)?;
                }
                goose_ir::plan::validate_unnest(
                    &input.schema(),
                    exprs,
                    fields,
                    outer_on.as_ref(),
                    *mode,
                )
                .map_err(|e| DistributedError::data_corruption(e.to_string()))?;
                stack.push((input, next_depth));
            }
            PhysicalPlan::Expand {
                input,
                projections,
                schema,
            } => {
                validate_schema(schema)?;
                for set in projections {
                    for expr in set {
                        validate_builtin_expr(expr, 0)?;
                    }
                }
                goose_ir::plan::validate_expand_schema(&input.schema(), projections, schema)
                    .map_err(|e| DistributedError::data_corruption(e.to_string()))?;
                stack.push((input, next_depth));
            }
            PhysicalPlan::HashAgg {
                default_key_positions,
                default_groups,
                input,
                group_exprs,
                aggr_exprs,
                mode,
                schema,
                ..
            } => {
                for group in default_groups {
                    for sv in group {
                        validate_scalar(sv)?;
                    }
                }
                for expr in group_exprs {
                    validate_builtin_expr(expr, 0)?;
                }
                for expr in aggr_exprs {
                    if let Expr::Aggregate {
                        func: goose_ir::AggregateFunctionRef::External(call),
                        args,
                        filter,
                        distinct,
                        ignore_nulls,
                        order_by,
                        limit,
                        data_type,
                    } = expr
                    {
                        if *distinct
                            || *ignore_nulls
                            || !order_by.is_empty()
                            || limit.is_some()
                            || matches!(mode, HashAggMode::RollupPrunedPartial(_))
                        {
                            exn::bail!(DistributedError::new(
                                goose_ir::ErrorCode::NotSupported,
                                "Unsupported external aggregate modifier or rollup"
                            ));
                        }
                        for arg in args.iter().chain(filter.as_deref()) {
                            validate_builtin_expr(arg, 0)?;
                        }
                        if !call.valid() || !call.accepts(args) || *data_type != call.return_type {
                            exn::bail!(DistributedError::data_corruption(
                                "Invalid external aggregate descriptor"
                            ));
                        }
                        required.aggregates.insert((**call).clone());
                    } else {
                        validate_builtin_expr(expr, 0)?;
                    }
                }
                match mode {
                    HashAggMode::RollupPartial(types) => {
                        if types.len() != aggr_exprs.len() {
                            exn::bail!(DistributedError::data_corruption(
                                "Rollup result type count mismatch"
                            ));
                        }
                        for dt in types {
                            validate_datatype(dt)?;
                        }
                    }
                    HashAggMode::RollupPrunedPartial(spec) => {
                        validate_schema(&spec.final_schema)?;
                        if spec.final_schema.len() != group_exprs.len() + aggr_exprs.len() {
                            exn::bail!(DistributedError::data_corruption(
                                "Pruned rollup final schema column count mismatch"
                            ));
                        }
                        for w in &spec.window_exprs {
                            validate_window(w, 0)?;
                        }
                        if spec.complete_levels == 0
                            || spec.partition_limit == 0
                            || spec.window_exprs.is_empty()
                            || !spec.window_exprs.iter().all(|w| {
                                w.func.is_rank() && !w.order_by.is_empty() && w.filter.is_none()
                            })
                            || WindowExpr::prefix_function(&spec.window_exprs).is_none()
                        {
                            exn::bail!(DistributedError::data_corruption(
                                "Invalid pruned partial rollup window specification"
                            ));
                        }
                    }
                    _ => {}
                }
                validate_schema(schema)?;
                goose_ir::plan::validate_default_groups(
                    default_groups,
                    group_exprs,
                    &input.schema(),
                    schema,
                )
                .map_err(|e| DistributedError::data_corruption(e.to_string()))?;
                if matches!(
                    mode,
                    HashAggMode::Rollup
                        | HashAggMode::RollupPartial(_)
                        | HashAggMode::RollupPrunedPartial(_)
                ) && !matches!(
                    input.as_ref(),
                    PhysicalPlan::Expand { projections, .. }
                        if goose_exec::operators::hash_agg::rollup::prefix_chain(projections, group_exprs.len())
                            && match mode {
                                HashAggMode::RollupPrunedPartial(spec) => {
                                    spec.complete_levels < projections.len()
                                        && schema.len() >= group_exprs.len()
                                        && spec.final_schema.fields[..group_exprs.len()]
                                            .iter()
                                            .zip(&schema.fields[..group_exprs.len()])
                                            .all(|(a, b)| a.data_type == b.data_type)
                                }
                                _ => true,
                            }
                ) {
                    exn::bail!(DistributedError::data_corruption(
                        "Invalid prefix rollup layout"
                    ));
                }
                if !default_groups.is_empty()
                    && matches!(
                        mode,
                        HashAggMode::Partial
                            | HashAggMode::RollupPartial(_)
                            | HashAggMode::RollupPrunedPartial(_)
                    )
                {
                    exn::bail!(DistributedError::data_corruption(
                        "Partial aggregate cannot synthesize default groups"
                    ));
                }
                if default_key_positions
                    .iter()
                    .any(|i| *i >= group_exprs.len())
                {
                    exn::bail!(DistributedError::data_corruption(
                        "Default group hash key out of bounds"
                    ));
                }
                stack.push((input, next_depth));
            }
            PhysicalPlan::HashJoin {
                left,
                right,
                join_type,
                on,
                null_equals_null,
                filter,
                schema,
                ..
            } => {
                for (l, r) in on {
                    validate_builtin_expr(l, 0)?;
                    validate_builtin_expr(r, 0)?;
                }
                if let Some(f) = filter {
                    if matches!(
                        join_type,
                        goose_ir::JoinType::LeftMark
                            | goose_ir::JoinType::LeftMarkIn
                            | goose_ir::JoinType::Single
                    ) {
                        validate_builtin_expr(f, 0)?;
                    } else {
                        validate_expr(f, 0, Some(&mut required.scalars), false)?;
                    }
                }
                validate_schema(schema)?;
                if !null_equals_null.is_empty() && null_equals_null.len() != on.len() {
                    exn::bail!(DistributedError::data_corruption(
                        "Invalid null-safe hash join keys"
                    ));
                }
                stack.push((right, next_depth));
                stack.push((left, next_depth));
            }
            PhysicalPlan::AsofJoin {
                left,
                right,
                join_type,
                on,
                left_time,
                right_time,
                schema,
                output_projection,
                ..
            } => {
                for (l, r) in on {
                    validate_builtin_expr(l, 0)?;
                    validate_builtin_expr(r, 0)?;
                }
                validate_builtin_expr(left_time, 0)?;
                validate_builtin_expr(right_time, 0)?;
                validate_schema(schema)?;
                let mut left_schema = left.schema();
                let mut right_schema = right.schema();
                if let Some((l_idxs, r_idxs)) = output_projection {
                    left_schema = left_schema
                        .project(l_idxs)
                        .map_err(|err| DistributedError::data_corruption(err.to_string()))?;
                    right_schema = right_schema
                        .project(r_idxs)
                        .map_err(|err| DistributedError::data_corruption(err.to_string()))?;
                }
                let expected = left_schema.fields.iter().chain(&right_schema.fields);
                if schema.len() != left_schema.len() + right_schema.len()
                    || schema
                        .fields
                        .iter()
                        .zip(expected)
                        .enumerate()
                        .any(|(index, (field, source))| {
                            field.data_type != source.data_type
                                || (*join_type == AsofJoinType::Left
                                    && index >= left_schema.len()
                                    && !field.nullable)
                        })
                {
                    exn::bail!(DistributedError::data_corruption(
                        "Invalid ASOF output schema"
                    ));
                }
                stack.push((right, next_depth));
                stack.push((left, next_depth));
            }
            PhysicalPlan::Sort { input, exprs } | PhysicalPlan::TopN { input, exprs, .. } => {
                for sort in exprs {
                    validate_builtin_expr(&sort.expr, 0)?;
                }
                stack.push((input, next_depth));
            }
            PhysicalPlan::Limit { input, .. }
            | PhysicalPlan::Distinct { input, .. }
            | PhysicalPlan::OrderedProducer { input } => stack.push((input, next_depth)),
            PhysicalPlan::Union { inputs, schema } => {
                validate_schema(schema)?;
                for input in inputs.iter().rev() {
                    stack.push((input, next_depth));
                }
            }
            PhysicalPlan::Exchange {
                input,
                partitioning,
            } => {
                validate_partitioning(partitioning)?;
                stack.push((input, next_depth));
            }
            PhysicalPlan::ExchangeSource { schema, .. } => validate_schema(schema)?,
            PhysicalPlan::Sink { input, spec } => {
                validate_sink_spec(spec)?;
                stack.push((input, next_depth));
            }
            PhysicalPlan::Window {
                input,
                window_exprs,
                partition_limit,
                partial,
                schema,
            } => {
                for w in window_exprs {
                    validate_window(w, 0)?;
                }
                if *partial
                    && (partition_limit.is_none_or(|k| k == 0)
                        || window_exprs.is_empty()
                        || !window_exprs.iter().all(|w| {
                            w.func.is_rank() && !w.order_by.is_empty() && w.filter.is_none()
                        }))
                {
                    exn::bail!(DistributedError::data_corruption(
                        "Partial Window requires a non-zero partition_limit and ordered unfiltered ranking functions"
                    ));
                }
                validate_schema(schema)?;
                let in_schema = input.schema();
                let out_names: Vec<&str> = schema
                    .fields
                    .get(in_schema.len()..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|f| f.name.as_str())
                    .collect();
                let expected = WindowExpr::stage_schema(
                    window_exprs,
                    &out_names,
                    *partition_limit,
                    &in_schema,
                )
                .map_err(|e| DistributedError::data_corruption(e.to_string()))?;
                if schema.len() != expected.len()
                    || schema
                        .fields
                        .iter()
                        .zip(&expected.fields)
                        .any(|(a, b)| a.data_type != b.data_type)
                {
                    exn::bail!(DistributedError::data_corruption(
                        "Window schema does not match stage window expressions"
                    ));
                }
                stack.push((input, next_depth));
            }
            PhysicalPlan::WithCtes { ctes, body } => {
                stack.push((body, next_depth));
                for cte in ctes.iter().rev() {
                    stack.push((&cte.plan, next_depth));
                }
            }
            PhysicalPlan::RecursiveUnion {
                base, step, schema, ..
            } => {
                validate_schema(schema)?;
                for branch in [base, step] {
                    let produced = branch.schema();
                    if produced.len() != schema.len()
                        || produced
                            .fields
                            .iter()
                            .zip(&schema.fields)
                            .any(|(from, to)| from.data_type != to.data_type)
                    {
                        exn::bail!(DistributedError::data_corruption(
                            "Invalid recursive union schema"
                        ));
                    }
                }
                stack.push((step, next_depth));
                stack.push((base, next_depth));
            }
            PhysicalPlan::CteRef {
                schema,
                partitioning,
                ..
            } => {
                validate_schema(schema)?;
                if let Some(p) = partitioning {
                    validate_partitioning(p)?;
                }
            }
        }
    }

    Ok(JobRequirements {
        scalars: required.scalars.into_iter().collect(),
        aggregates: required.aggregates.into_iter().collect(),
    })
}

pub(crate) fn validate_profile_node(
    node: &ExecutionProfileNode,
    _depth: usize,
) -> exn::Result<(), DistributedError> {
    let mut stack = vec![node];
    let mut visited = 0usize;
    while let Some(cur) = stack.pop() {
        visited += 1;
        if visited > MAX_PLAN_NODES {
            exn::bail!(DistributedError::data_corruption(
                "Wire execution profile node count exceeds the decode limit"
            ));
        }
        for child in cur.children.iter().rev() {
            stack.push(child);
        }
    }
    Ok(())
}

#[cfg(feature = "test-utils")]
pub fn encode_datatype(w: &mut BufWriter, dt: &DataType) {
    encode_rkyv_into(w, dt);
}

#[cfg(feature = "test-utils")]
pub fn decode_datatype(r: &mut BufReader) -> exn::Result<DataType, DistributedError> {
    let dt: DataType = decode_rkyv_from(r)?;
    validate_datatype(&dt)?;
    Ok(dt)
}

#[cfg(feature = "test-utils")]
pub fn encode_schema(w: &mut BufWriter, s: &Schema) {
    encode_rkyv_into(w, s);
}

#[cfg(feature = "test-utils")]
pub fn decode_schema(r: &mut BufReader) -> exn::Result<Schema, DistributedError> {
    let schema: Schema = decode_rkyv_from(r)?;
    validate_schema(&schema)?;
    Ok(schema)
}

#[cfg(feature = "test-utils")]
pub fn encode_expr(w: &mut BufWriter, e: &Expr) {
    encode_rkyv_into(w, e);
}

#[cfg(feature = "test-utils")]
pub fn decode_expr(r: &mut BufReader) -> exn::Result<Expr, DistributedError> {
    let expr: Expr = decode_rkyv_from(r)?;
    validate_expr(&expr, 0, Some(&mut BTreeSet::new()), true)?;
    Ok(expr)
}

#[cfg(feature = "test-utils")]
pub fn encode_partitioning(w: &mut BufWriter, p: &Partitioning) {
    encode_rkyv_into(w, p);
}

#[cfg(feature = "test-utils")]
pub fn decode_partitioning(r: &mut BufReader) -> exn::Result<Partitioning, DistributedError> {
    let p: Partitioning = decode_rkyv_from(r)?;
    validate_partitioning(&p)?;
    Ok(p)
}

#[cfg(feature = "test-utils")]
pub fn encode_sink_spec(w: &mut BufWriter, spec: &SinkSpec) {
    encode_rkyv_into(w, spec);
}

#[cfg(feature = "test-utils")]
pub fn decode_sink_spec(r: &mut BufReader) -> exn::Result<SinkSpec, DistributedError> {
    let spec: SinkSpec = decode_rkyv_from(r)?;
    validate_sink_spec(&spec)?;
    Ok(spec)
}

#[cfg(feature = "test-utils")]
pub fn encode_physical_plan(w: &mut BufWriter, plan: &PhysicalPlan) {
    encode_rkyv_into(w, plan);
}

#[cfg(feature = "test-utils")]
pub fn decode_physical_plan(r: &mut BufReader) -> exn::Result<PhysicalPlan, DistributedError> {
    let plan: PhysicalPlan = decode_rkyv_from(r)?;
    validate_physical_plan(&plan, 0)?;
    Ok(plan)
}

#[cfg(feature = "test-utils")]
pub fn encode_profile_node(w: &mut BufWriter, p: &ExecutionProfileNode) {
    encode_rkyv_into(w, p);
}

#[cfg(feature = "test-utils")]
pub fn decode_profile_node(
    r: &mut BufReader,
) -> exn::Result<ExecutionProfileNode, DistributedError> {
    let node: ExecutionProfileNode = decode_rkyv_from(r)?;
    validate_profile_node(&node, 0)?;
    Ok(node)
}
