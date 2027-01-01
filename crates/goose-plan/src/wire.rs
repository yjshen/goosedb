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

use goose_common::ErrorCode;
use goose_ir::BinaryOp;
use goose_ir::DataType;
use goose_ir::JoinType;
use goose_ir::UnaryOp;
use serde::Deserialize;
use serde::Serialize;

use crate::bind::PlanBindError;

/// Current version of the [`PlanEnvelope`] JSON wire schema.
pub const PLAN_PROTOCOL_VERSION: u32 = 1;

/// Maximum relational operator nodes accepted in a single [`PlanEnvelope`].
pub const MAX_PLAN_NODES: usize = 4096;
/// Maximum expression nodes accepted in a single [`PlanEnvelope`].
pub const MAX_PLAN_EXPRS: usize = 16384;
/// Maximum scan bindings accepted in a single [`PlanEnvelope`].
pub const MAX_PLAN_SCANS: usize = 64;
/// Maximum rows in a single inline `Values` node.
pub const MAX_VALUES_ROWS: usize = 65536;
/// Maximum total cells (`rows * cols`) across a single inline `Values` node.
pub const MAX_VALUES_CELLS: usize = 1_000_000;

/// Dense index into [`PlanEnvelope::nodes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub u32);

/// Dense index into [`PlanEnvelope::exprs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExprId(pub u32);

/// Optional plan-level execution hints.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statement_timestamp_micros: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_timezone: Option<String>,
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
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float32,
    Float64,
    Decimal { precision: u8, scale: i8 },
    Utf8,
    Binary,
    Date32,
    TimestampMicros,
    Variant,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanTypeWire {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    precision: Option<u8>,
    #[serde(default)]
    scale: Option<i8>,
}

impl TryFrom<PlanTypeWire> for PlanType {
    type Error = String;

    fn try_from(wire: PlanTypeWire) -> Result<Self, Self::Error> {
        if wire.kind == "decimal" {
            let precision = wire
                .precision
                .ok_or_else(|| "missing field `precision` for decimal type".to_owned())?;
            let scale = wire
                .scale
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
            "u_int8" => Ok(Self::UInt8),
            "u_int16" => Ok(Self::UInt16),
            "u_int32" => Ok(Self::UInt32),
            "u_int64" => Ok(Self::UInt64),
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
            other => Err(PlanBindError::new(
                ErrorCode::NotSupported,
                format!("Unsupported plan DataType: {other}"),
            )),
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

/// Column declaration for [`PlanNode::Values`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanField {
    pub name: String,
    pub data_type: PlanType,
    pub nullable: bool,
}

/// Client-expected field contract checked against the host-resolved scan schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedField {
    pub name: String,
    pub data_type: PlanType,
    pub nullable: bool,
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
    pub id: i64,
    pub keys: Vec<usize>,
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
        namespace: String,
        name: String,
        version: u32,
        #[serde(default, with = "bytes_serde")]
        payload: Vec<u8>,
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

/// Lossless JSON-compatible representation of an IEEE 754 `f32`, preserving `NaN`, `±Inf`,
/// and `-0.0`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlanFloat32 {
    Finite(f32),
    NegZero,
    NaN,
    PosInf,
    NegInf,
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

    pub fn to_f32(self) -> Result<f32, PlanBindError> {
        match self {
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
#[serde(tag = "kind", content = "value", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlanFloat64 {
    Finite(f64),
    NegZero,
    NaN,
    PosInf,
    NegInf,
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

    pub fn to_f64(self) -> Result<f64, PlanBindError> {
        match self {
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
#[serde(tag = "kind", content = "value", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlanLiteral {
    Null(PlanType),
    Boolean(bool),
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    UInt8(u8),
    UInt16(u16),
    UInt32(u32),
    UInt64(u64),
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
    TimestampMicros(i64),
    Variant(String),
}

/// Binary operator wire enum mapped exhaustively to [`goose_ir::BinaryOp`].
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

/// Unary operator wire enum mapped exhaustively to [`goose_ir::UnaryOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanUnaryOp {
    Not,
    Neg,
    BitNot,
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

/// Flat relational operator node stored in [`PlanEnvelope::nodes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlanNode {
    TableScan {
        scan_id: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        projection: Option<Vec<usize>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expected_schema: Option<Vec<ExpectedField>>,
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
        #[serde(default)]
        skip: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fetch: Option<usize>,
    },
    Sort {
        input: NodeId,
        exprs: Vec<PlanSortExpr>,
    },
    RowNumber {
        input: NodeId,
        #[serde(default)]
        order_by: Vec<PlanSortExpr>,
        alias: String,
    },

    Union {
        inputs: Vec<NodeId>,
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
        index: usize,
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
        namespace: String,
        name: String,
        version: u32,
        #[serde(default, with = "bytes_serde")]
        payload: Vec<u8>,
        args: Vec<ExprId>,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        snapshot_id: Option<i64>,
    },
    Range {
        start: i64,
        end: i64,
        #[serde(default = "default_range_step")]
        step: i64,
    },
    ParquetFiles {
        locations: Vec<String>,
    },
    IcebergTable {
        location: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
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
