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

use crate::wire::ExprId;
use crate::wire::ExprNode;
use crate::wire::MAX_EXPR_VISITS;
use crate::wire::MAX_PLAN_CTES;
use crate::wire::MAX_PLAN_DEPTH;
use crate::wire::MAX_SUBQUERY_DEPTH;
use crate::wire::NodeId;
use crate::wire::PlanAggExpr;
use crate::wire::PlanCteId;
use crate::wire::PlanJoinKind;
use crate::wire::PlanNode;

use super::PlanBindError;
use super::expr_index;
use super::node_index;

/// Linear execution schedule produced by Pass 1 so Pass 2 binds relational operators,
/// lexically scoped CTEs, and correlated subqueries iteratively with zero `ExprScratch`
/// re-entrancy.
pub(super) enum BindStep {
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
pub(super) fn build_bind_schedule(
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
