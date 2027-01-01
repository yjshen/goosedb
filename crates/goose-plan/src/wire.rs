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

//! Flat indexed wire representation of GooseDB logical plans.
//!
//! Relational operators live in [`PlanEnvelope::nodes`] and scalar expressions live in
//! [`PlanEnvelope::exprs`], referenced by [`NodeId`] / [`ExprId`]. Keeping the JSON
//! representation flat removes wire recursion limits and prevents stack overflow on deep
//! pipelines.
//!
//! This module intentionally depends only on `serde` and `base64` so wire-only clients can
//! depend on `goose-plan` with `default-features = false`.

use serde::Deserialize;
use serde::Serialize;

/// Current version of the [`PlanEnvelope`] JSON wire schema.
pub const PLAN_PROTOCOL_VERSION: u32 = 2;

/// Maximum relational operator nodes accepted in a single [`PlanEnvelope`].
pub const MAX_PLAN_NODES: usize = 4096;
/// Maximum expression nodes accepted in a single [`PlanEnvelope`].
pub const MAX_PLAN_EXPRS: usize = 16384;
/// Maximum scan bindings accepted in a single [`PlanEnvelope`].
pub const MAX_PLAN_SCANS: usize = 64;
/// Maximum CTE definitions accepted across a single [`PlanEnvelope`].
pub const MAX_PLAN_CTES: usize = 256;
/// Maximum unified relational/subquery nesting depth accepted in a single [`PlanEnvelope`].
pub const MAX_PLAN_DEPTH: usize = 256;
/// Maximum nested subquery depth accepted in a single [`PlanEnvelope`].
pub const MAX_SUBQUERY_DEPTH: usize = 16;
/// Maximum total expression node visits across all root expressions in a [`PlanEnvelope`].
pub const MAX_EXPR_VISITS: usize = 65536;
/// Maximum rows in a single inline `Values` node.
pub const MAX_VALUES_ROWS: usize = 65536;
/// Maximum total cells (`rows * cols`) across a single inline `Values` node.
pub const MAX_VALUES_CELLS: usize = 1_000_000;
/// Maximum output schema width (columns) allowed for any single relational operator node.
pub const MAX_OUTPUT_FIELDS: usize = 4096;
/// Maximum cumulative bound schema fields allocated across a single plan binding pass.
pub const MAX_TOTAL_BOUND_FIELDS: usize = 65536;

/// Dense index into [`PlanEnvelope::nodes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub u32);

/// Dense index into [`PlanEnvelope::exprs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExprId(pub u32);

/// Lexically scoped CTE identifier referenced by [`PlanNode::WithCtes`] and [`PlanNode::CteRef`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PlanCteId(pub u32);

/// Single non-recursive CTE definition inside [`PlanNode::WithCtes`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanCteDef {
    pub id: PlanCteId,
    pub plan: NodeId,
    #[serde(default)]
    pub materialized: bool,
}

/// Opt-in wire encoding for `DataType::Variant` columns in Arrow IPC / Arrow C Stream outputs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanVariantWireFormat {
    /// UTF-8 JSON text (`ARROW:extension:name = "goose.variant_json"`). Default.
    #[default]
    Json,
    /// Lossless Goose Variant binary (`ARROW:extension:name = "goose.variant_bin"`).
    Binary,
}

/// Optional plan-level execution hints.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanOptions {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "opt_i64_str_or_num"
    )]
    pub statement_timestamp_micros: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_timezone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_wire_format: Option<PlanVariantWireFormat>,
}

/// Top-level versioned logical plan payload exchanged over embedded and HTTP boundaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanEnvelope {
    pub protocol_version: u32,
    pub root: NodeId,
    pub nodes: Vec<PlanNode>,
    #[serde(default)]
    pub exprs: Vec<ExprNode>,
    #[serde(default)]
    pub scans: Vec<ScanBinding>,
    #[serde(default)]
    pub options: PlanOptions,
}

/// Wire representation of a GooseDB scalar data type.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", try_from = "PlanTypeWire")]
pub enum PlanType {
    Null,
    Boolean,
    Int8,
    Int16,
    Int32,
    Int64,
    #[serde(rename = "uint8")]
    UInt8,
    #[serde(rename = "uint16")]
    UInt16,
    #[serde(rename = "uint32")]
    UInt32,
    #[serde(rename = "uint64")]
    UInt64,
    Float32,
    Float64,
    Decimal {
        precision: u8,
        scale: i8,
    },
    Utf8,
    Binary,
    Date32,
    TimestampMicros,
    Variant,
}

fn deserialize_present_opt<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanTypeWire {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default, deserialize_with = "deserialize_present_opt")]
    precision: Option<Option<u8>>,
    #[serde(default, deserialize_with = "deserialize_present_opt")]
    scale: Option<Option<i8>>,
}

impl TryFrom<PlanTypeWire> for PlanType {
    type Error = String;

    fn try_from(wire: PlanTypeWire) -> Result<Self, Self::Error> {
        if wire.kind == "decimal" {
            let precision = wire
                .precision
                .flatten()
                .ok_or_else(|| "missing field `precision` for decimal type".to_owned())?;
            let scale = wire
                .scale
                .flatten()
                .ok_or_else(|| "missing field `scale` for decimal type".to_owned())?;
            return Ok(Self::Decimal { precision, scale });
        }
        if wire.precision.is_some() || wire.scale.is_some() {
            return Err(format!(
                "unexpected precision/scale field on non-decimal type `{}`",
                wire.kind
            ));
        }
        match wire.kind.as_str() {
            "null" => Ok(Self::Null),
            "boolean" => Ok(Self::Boolean),
            "int8" => Ok(Self::Int8),
            "int16" => Ok(Self::Int16),
            "int32" => Ok(Self::Int32),
            "int64" => Ok(Self::Int64),
            "uint8" => Ok(Self::UInt8),
            "uint16" => Ok(Self::UInt16),
            "uint32" => Ok(Self::UInt32),
            "uint64" => Ok(Self::UInt64),
            "float32" => Ok(Self::Float32),
            "float64" => Ok(Self::Float64),
            "utf8" => Ok(Self::Utf8),
            "binary" => Ok(Self::Binary),
            "date32" => Ok(Self::Date32),
            "timestamp_micros" => Ok(Self::TimestampMicros),
            "variant" => Ok(Self::Variant),
            other => Err(format!("unknown plan type `{other}`")),
        }
    }
}

/// Column declaration shared by [`PlanNode::Values::schema`] and
/// [`PlanNode::TableScan::expected_schema`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanField {
    pub name: String,
    pub data_type: PlanType,
    pub nullable: bool,
}

/// Shared external function identifier and opaque bind payload used by
/// [`ExprNode::ExternalScalar`] and [`PlanAggExpr::External`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanExternalFunc {
    pub namespace: String,
    pub name: String,
    pub version: u32,
    #[serde(default, with = "bytes_serde")]
    pub payload: Vec<u8>,
}

/// One projected expression and its output column alias.
/// Output data type and nullability are never accepted from the wire and are always derived on
/// the host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectItem {
    pub expr: ExprId,
    pub alias: String,
}

/// Sort key specification referencing an expression in [`PlanEnvelope::exprs`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanSortExpr {
    pub expr: ExprId,
    pub asc: bool,
    pub nulls_first: bool,
}

/// One grouping key expression and its output column alias in [`PlanNode::Aggregate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanGroupExpr {
    pub expr: ExprId,
    pub alias: String,
}

/// One grouping set selecting 0-based indices into `group_exprs` with its stable `Int64` id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanGroupingSet {
    #[serde(with = "i64_str_or_num")]
    pub id: i64,
    pub keys: Vec<u32>,
}

/// One aggregate expression in [`PlanNode::Aggregate::aggr_exprs`].
///
/// Output data type, partial state schema, and nullability are never accepted from the wire and
/// are always derived authoritatively on the host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlanAggExpr {
    Builtin {
        func: String,
        #[serde(default)]
        args: Vec<ExprId>,
        #[serde(default)]
        distinct: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filter: Option<ExprId>,
        #[serde(default)]
        ignore_nulls: bool,
        alias: String,
    },
    External {
        func: PlanExternalFunc,
        #[serde(default)]
        args: Vec<ExprId>,
        #[serde(default)]
        distinct: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filter: Option<ExprId>,
        alias: String,
    },
}

impl PlanAggExpr {
    pub fn alias(&self) -> &str {
        match self {
            Self::Builtin { alias, .. } | Self::External { alias, .. } => alias,
        }
    }
}

/// Row-based window frame endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum PlanRowFrameBound {
    UnboundedPreceding,
    Preceding(#[serde(with = "u64_str_or_num")] u64),
    CurrentRow,
    Following(#[serde(with = "u64_str_or_num")] u64),
    UnboundedFollowing,
}

/// Non-negative offset carried by `RANGE` window frame bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum PlanRangeOffset {
    Exact {
        value: String,
        scale: i8,
    },
    Float(PlanFloat64),
    Interval {
        #[serde(with = "i64_str_or_num")]
        months: i64,
        #[serde(with = "i64_str_or_num")]
        micros: i64,
    },
}

/// Range-based window frame endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum PlanRangeFrameBound {
    UnboundedPreceding,
    Preceding(PlanRangeOffset),
    CurrentRow,
    Following(PlanRangeOffset),
    UnboundedFollowing,
}

/// Window frame specification for [`PlanWindowExpr`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "units", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlanWindowFrame {
    Rows {
        start: PlanRowFrameBound,
        end: PlanRowFrameBound,
    },
    Range {
        start: PlanRangeFrameBound,
        end: PlanRangeFrameBound,
    },
}

/// One window function evaluation within a stage-level [`PlanNode::Window`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanWindowExpr {
    pub func: String,
    #[serde(default)]
    pub args: Vec<ExprId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<PlanWindowFrame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<ExprId>,
    #[serde(default)]
    pub ignore_nulls: bool,
    pub alias: String,
}

/// Lossless JSON-compatible representation of an IEEE 754 `f32`, preserving `NaN`, `±Inf`,
/// and `-0.0`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    try_from = "PlanFloat32Wire"
)]
pub enum PlanFloat32 {
    Finite(f32),
    NegZero,
    #[serde(rename = "nan")]
    NaN,
    PosInf,
    NegInf,
}

#[derive(Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum PlanFloat32Wire {
    Finite(f32),
    NegZero,
    #[serde(rename = "nan")]
    NaN,
    PosInf,
    NegInf,
}

impl TryFrom<PlanFloat32Wire> for PlanFloat32 {
    type Error = &'static str;

    fn try_from(wire: PlanFloat32Wire) -> Result<Self, Self::Error> {
        match wire {
            PlanFloat32Wire::Finite(v) => {
                if !v.is_finite() {
                    return Err("PlanFloat32::Finite must contain a finite number");
                }
                if v == 0.0 && v.is_sign_negative() {
                    return Err(
                        "PlanFloat32::Finite(-0.0) is non-canonical; use kind \"neg_zero\"",
                    );
                }
                Ok(Self::Finite(v))
            }
            PlanFloat32Wire::NegZero => Ok(Self::NegZero),
            PlanFloat32Wire::NaN => Ok(Self::NaN),
            PlanFloat32Wire::PosInf => Ok(Self::PosInf),
            PlanFloat32Wire::NegInf => Ok(Self::NegInf),
        }
    }
}

impl PlanFloat32 {
    pub fn from_f32(v: f32) -> Self {
        if v.is_nan() {
            Self::NaN
        } else if v.is_infinite() {
            if v.is_sign_positive() {
                Self::PosInf
            } else {
                Self::NegInf
            }
        } else if v == 0.0 && v.is_sign_negative() {
            Self::NegZero
        } else {
            Self::Finite(v)
        }
    }
}

impl PartialEq for PlanFloat32 {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Finite(a), Self::Finite(b)) => a.to_bits() == b.to_bits(),
            (Self::NegZero, Self::NegZero)
            | (Self::NaN, Self::NaN)
            | (Self::PosInf, Self::PosInf)
            | (Self::NegInf, Self::NegInf) => true,
            _ => false,
        }
    }
}

/// Lossless JSON-compatible representation of an IEEE 754 `f64`, preserving `NaN`, `±Inf`,
/// and `-0.0`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    try_from = "PlanFloat64Wire"
)]
pub enum PlanFloat64 {
    Finite(f64),
    NegZero,
    #[serde(rename = "nan")]
    NaN,
    PosInf,
    NegInf,
}

#[derive(Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum PlanFloat64Wire {
    Finite(f64),
    NegZero,
    #[serde(rename = "nan")]
    NaN,
    PosInf,
    NegInf,
}

impl TryFrom<PlanFloat64Wire> for PlanFloat64 {
    type Error = &'static str;

    fn try_from(wire: PlanFloat64Wire) -> Result<Self, Self::Error> {
        match wire {
            PlanFloat64Wire::Finite(v) => {
                if !v.is_finite() {
                    return Err("PlanFloat64::Finite must contain a finite number");
                }
                if v == 0.0 && v.is_sign_negative() {
                    return Err(
                        "PlanFloat64::Finite(-0.0) is non-canonical; use kind \"neg_zero\"",
                    );
                }
                Ok(Self::Finite(v))
            }
            PlanFloat64Wire::NegZero => Ok(Self::NegZero),
            PlanFloat64Wire::NaN => Ok(Self::NaN),
            PlanFloat64Wire::PosInf => Ok(Self::PosInf),
            PlanFloat64Wire::NegInf => Ok(Self::NegInf),
        }
    }
}

impl PlanFloat64 {
    pub fn from_f64(v: f64) -> Self {
        if v.is_nan() {
            Self::NaN
        } else if v.is_infinite() {
            if v.is_sign_positive() {
                Self::PosInf
            } else {
                Self::NegInf
            }
        } else if v == 0.0 && v.is_sign_negative() {
            Self::NegZero
        } else {
            Self::Finite(v)
        }
    }
}

impl PartialEq for PlanFloat64 {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Finite(a), Self::Finite(b)) => a.to_bits() == b.to_bits(),
            (Self::NegZero, Self::NegZero)
            | (Self::NaN, Self::NaN)
            | (Self::PosInf, Self::PosInf)
            | (Self::NegInf, Self::NegInf) => true,
            _ => false,
        }
    }
}

/// Typed scalar literal carried in [`ExprNode::Literal`] and [`PlanNode::Values`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum PlanLiteral {
    Null(PlanType),
    Boolean(bool),
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(#[serde(with = "i64_str_or_num")] i64),
    #[serde(rename = "uint8")]
    UInt8(u8),
    #[serde(rename = "uint16")]
    UInt16(u16),
    #[serde(rename = "uint32")]
    UInt32(u32),
    #[serde(rename = "uint64")]
    UInt64(#[serde(with = "u64_str_or_num")] u64),
    Float32(PlanFloat32),
    Float64(PlanFloat64),
    Decimal128 {
        value: String,
        precision: u8,
        scale: i8,
    },
    Utf8(String),
    Binary(#[serde(with = "bytes_serde")] Vec<u8>),
    Date32(i32),
    TimestampMicros(#[serde(with = "i64_str_or_num")] i64),
    Variant(String),
}

/// Binary operator wire enum mapped exhaustively to `goose_ir::BinaryOp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanBinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    IntDiv,
    Mod,

    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    IsDistinctFrom,
    IsNotDistinctFrom,

    And,
    Or,

    BitAnd,
    BitOr,
    BitXor,
    ShiftLeft,
    ShiftRight,
}

/// Unary operator wire enum mapped exhaustively to `goose_ir::UnaryOp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanUnaryOp {
    Not,
    Neg,
    BitNot,
}

/// Logical join semantics carried on [`PlanNode::Join`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanJoinKind {
    Inner,
    Left,
    Right,
    Full,
    Cross,
    LeftSemi,
    LeftAnti,
    RightSemi,
}

/// Flat relational operator node stored in [`PlanEnvelope::nodes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlanNode {
    TableScan {
        scan_id: u32,
        /// 0-based ordinals into the host table's visible `schema()` (never hidden physical
        /// scan columns).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        projection: Option<Vec<u32>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expected_schema: Option<Vec<PlanField>>,
    },
    Values {
        schema: Vec<PlanField>,
        rows: Vec<Vec<PlanLiteral>>,
    },

    Filter {
        input: NodeId,
        predicate: ExprId,
    },
    Project {
        input: NodeId,
        items: Vec<ProjectItem>,
    },
    Aggregate {
        input: NodeId,
        #[serde(default)]
        group_exprs: Vec<PlanGroupExpr>,
        #[serde(default)]
        aggr_exprs: Vec<PlanAggExpr>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        grouping_sets: Vec<PlanGroupingSet>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        default_groups: Vec<Vec<PlanLiteral>>,
    },
    Join {
        left: NodeId,
        right: NodeId,
        kind: PlanJoinKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        condition: Option<ExprId>,
    },

    Limit {
        input: NodeId,
        #[serde(default, with = "u64_str_or_num")]
        skip: u64,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "opt_u64_str_or_num"
        )]
        fetch: Option<u64>,
    },
    Sort {
        input: NodeId,
        exprs: Vec<PlanSortExpr>,
    },
    Window {
        input: NodeId,
        #[serde(default)]
        partition_by: Vec<ExprId>,
        #[serde(default)]
        order_by: Vec<PlanSortExpr>,
        window_exprs: Vec<PlanWindowExpr>,
    },

    Union {
        inputs: Vec<NodeId>,
    },

    WithCtes {
        ctes: Vec<PlanCteDef>,
        body: NodeId,
    },
    CteRef {
        id: PlanCteId,
    },
}

/// Flat scalar expression node stored in [`PlanEnvelope::exprs`].
///
/// Derived output types and nullability are intentionally omitted on wire nodes so the host
/// always re-derives them authoritatively.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExprNode {
    Column {
        index: u32,
    },
    OuterColumn {
        /// 1-based subquery nesting depth (`1` = immediate enclosing query).
        depth: u32,
        index: u32,
    },
    Literal {
        value: PlanLiteral,
    },

    Binary {
        left: ExprId,
        op: PlanBinaryOp,
        right: ExprId,
    },
    Unary {
        op: PlanUnaryOp,
        expr: ExprId,
    },
    Cast {
        expr: ExprId,
        data_type: PlanType,
        #[serde(default)]
        try_cast: bool,
    },
    Try {
        expr: ExprId,
    },

    Case {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        operand: Option<ExprId>,
        when_then: Vec<(ExprId, ExprId)>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        else_expr: Option<ExprId>,
    },
    IsNull {
        expr: ExprId,
    },
    IsNotNull {
        expr: ExprId,
    },
    Between {
        expr: ExprId,
        #[serde(default)]
        negated: bool,
        low: ExprId,
        high: ExprId,
    },
    InList {
        expr: ExprId,
        list: Vec<ExprId>,
        #[serde(default)]
        negated: bool,
    },

    ScalarFunction {
        name: String,
        args: Vec<ExprId>,
    },
    ExternalScalar {
        func: PlanExternalFunc,
        args: Vec<ExprId>,
    },

    ScalarSubquery {
        subquery: NodeId,
    },
    Exists {
        subquery: NodeId,
        #[serde(default)]
        negated: bool,
    },
    InSubquery {
        expr: ExprId,
        subquery: NodeId,
        #[serde(default)]
        negated: bool,
    },
}

fn default_range_step() -> i64 {
    1
}

/// Data source binding referenced by [`PlanNode::TableScan::scan_id`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScanBinding {
    CatalogTable {
        name: String,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "opt_i64_str_or_num"
        )]
        snapshot_id: Option<i64>,
    },
    Range {
        #[serde(with = "i64_str_or_num")]
        start: i64,
        #[serde(with = "i64_str_or_num")]
        end: i64,
        #[serde(default = "default_range_step", with = "i64_str_or_num")]
        step: i64,
    },
    ParquetFiles {
        locations: Vec<String>,
    },
    IcebergTable {
        location: String,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "opt_i64_str_or_num"
        )]
        snapshot_id: Option<i64>,
    },
    InlineArrow {
        #[serde(with = "bytes_serde")]
        arrow_ipc: Vec<u8>,
    },
    UploadRef {
        upload_id: String,
    },
}

/// Serializes `i64` as a decimal JSON string for lossless cross-language transport while
/// accepting either a decimal string or a JSON integer on deserialization.
mod i64_str_or_num {
    use serde::Deserializer;
    use serde::Serializer;
    use serde::de;

    pub fn serialize<S: Serializer>(val: &i64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&val.to_string())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<i64, D::Error> {
        struct Visitor;

        impl de::Visitor<'_> for Visitor {
            type Value = i64;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a 64-bit signed integer or decimal string")
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(v)
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                i64::try_from(v).map_err(|_| E::custom(format!("i64 value out of range: {v}")))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.starts_with('+') {
                    return Err(E::custom(
                        "leading '+' is not allowed in canonical integer strings",
                    ));
                }
                v.parse::<i64>().map_err(E::custom)
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

/// Serializes `u64` as a decimal JSON string for lossless cross-language transport while
/// accepting either a decimal string or a JSON integer on deserialization.
mod u64_str_or_num {
    use serde::Deserializer;
    use serde::Serializer;
    use serde::de;

    pub fn serialize<S: Serializer>(val: &u64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&val.to_string())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        struct Visitor;

        impl de::Visitor<'_> for Visitor {
            type Value = u64;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a 64-bit unsigned integer or decimal string")
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(v)
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                u64::try_from(v).map_err(|_| E::custom(format!("u64 value out of range: {v}")))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v.starts_with('+') {
                    return Err(E::custom(
                        "leading '+' is not allowed in canonical integer strings",
                    ));
                }
                v.parse::<u64>().map_err(E::custom)
            }
        }

        deserializer.deserialize_any(Visitor)
    }
}

mod opt_i64_str_or_num {
    use serde::Deserialize;
    use serde::Deserializer;
    use serde::Serializer;

    use super::i64_str_or_num;

    #[derive(Deserialize)]
    #[serde(transparent)]
    struct Wrapper(#[serde(with = "i64_str_or_num")] i64);

    pub fn serialize<S: Serializer>(val: &Option<i64>, serializer: S) -> Result<S::Ok, S::Error> {
        match val {
            Some(v) => i64_str_or_num::serialize(v, serializer),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<i64>, D::Error> {
        Option::<Wrapper>::deserialize(deserializer).map(|opt| opt.map(|w| w.0))
    }
}

mod opt_u64_str_or_num {
    use serde::Deserialize;
    use serde::Deserializer;
    use serde::Serializer;

    use super::u64_str_or_num;

    #[derive(Deserialize)]
    #[serde(transparent)]
    struct Wrapper(#[serde(with = "u64_str_or_num")] u64);

    pub fn serialize<S: Serializer>(val: &Option<u64>, serializer: S) -> Result<S::Ok, S::Error> {
        match val {
            Some(v) => u64_str_or_num::serialize(v, serializer),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<u64>, D::Error> {
        Option::<Wrapper>::deserialize(deserializer).map(|opt| opt.map(|w| w.0))
    }
}

/// Serializes byte vectors as compact standard base64 strings while accepting either a
/// base64 string or a JSON array of byte integers on deserialization.
mod bytes_serde {
    use base64::Engine as _;
    use serde::Deserializer;
    use serde::Serializer;
    use serde::de;

    pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
        serializer.serialize_str(&encoded)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        struct BytesVisitor;

        impl<'de> de::Visitor<'de> for BytesVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a base64 string or array of byte integers")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                base64::engine::general_purpose::STANDARD
                    .decode(v)
                    .map_err(E::custom)
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
                while let Some(byte) = seq.next_element::<u8>()? {
                    out.push(byte);
                }
                Ok(out)
            }
        }

        deserializer.deserialize_any(BytesVisitor)
    }
}
