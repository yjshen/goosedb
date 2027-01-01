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

//! Versioned flat-indexed logical plan wire model ([`PlanEnvelope`]) and host-authoritative
//! binder (behind the default `bind` feature) producing verified `goose_ir::LogicalPlan` trees.
//!
//! Start reading in [`wire`] for the pure `serde + base64` JSON wire types and `bind` for
//! iterative validation, type derivation, external function re-binding, and `Phase::Bound`
//! verification.

#[cfg(feature = "bind")]
mod bind;
mod wire;

#[cfg(feature = "bind")]
pub use bind::PlanBindContext;
#[cfg(feature = "bind")]
pub use bind::PlanBindError;
#[cfg(feature = "bind")]
pub use bind::bind_plan;
pub use wire::ExprId;
pub use wire::ExprNode;
pub use wire::MAX_EXPR_VISITS;
pub use wire::MAX_OUTPUT_FIELDS;
pub use wire::MAX_PLAN_CTES;
pub use wire::MAX_PLAN_DEPTH;
pub use wire::MAX_PLAN_EXPRS;
pub use wire::MAX_PLAN_NODES;
pub use wire::MAX_PLAN_SCANS;
pub use wire::MAX_SUBQUERY_DEPTH;
pub use wire::MAX_TOTAL_BOUND_FIELDS;
pub use wire::MAX_VALUES_CELLS;
pub use wire::MAX_VALUES_ROWS;
pub use wire::NodeId;
pub use wire::PLAN_PROTOCOL_VERSION;
pub use wire::PlanAggExpr;
pub use wire::PlanBinaryOp;
pub use wire::PlanCteDef;
pub use wire::PlanCteId;
pub use wire::PlanEnvelope;
pub use wire::PlanExternalFunc;
pub use wire::PlanField;
pub use wire::PlanFloat32;
pub use wire::PlanFloat64;
pub use wire::PlanGroupExpr;
pub use wire::PlanGroupingSet;
pub use wire::PlanJoinKind;
pub use wire::PlanLiteral;
pub use wire::PlanNode;
pub use wire::PlanOptions;
pub use wire::PlanRangeFrameBound;
pub use wire::PlanRangeOffset;
pub use wire::PlanRowFrameBound;
pub use wire::PlanSortExpr;
pub use wire::PlanType;
pub use wire::PlanUnaryOp;
pub use wire::PlanVariantWireFormat;
pub use wire::PlanWindowExpr;
pub use wire::PlanWindowFrame;
pub use wire::ProjectItem;
pub use wire::ScanBinding;
