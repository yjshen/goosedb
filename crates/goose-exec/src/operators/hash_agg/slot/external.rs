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

use crate::error::ExecError;
use crate::expr_compile::external::exec_error;
use goose_function::{BoundAggregate, EvalContext, GroupsAccumulator};
use goose_ir::{DataType, ExternalAggregateRef};
use goose_vector::{QueryDeadline, SelectivityVector, Vector};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub struct Runtime {
    pub(crate) bound: Arc<dyn BoundAggregate>,
    pub(crate) cancelled: Option<Arc<AtomicBool>>,
    pub(crate) deadline: QueryDeadline,
}

impl std::fmt::Debug for Runtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BoundAggregate")
    }
}

/// The driver admits both the retained state and one non-destructive export before insertion.
pub fn group_bytes(call: &ExternalAggregateRef) -> usize {
    let partial: usize = call
        .state_fields
        .iter()
        .map(|f| f.data_type.nominal_byte_width() + usize::from(f.nullable))
        .sum();
    call.bytes_per_group as usize
        + partial.max(call.return_type.nominal_byte_width() + usize::from(call.nullable))
}

struct State {
    initialized: usize,
    acc: Box<dyn GroupsAccumulator>,
}

impl State {
    // Hash insertion assigns group ids one row at a time. Grow once per batch,
    // including when the first use is an export of an all-filtered group.
    fn ready(&mut self, groups: usize) -> &mut dyn GroupsAccumulator {
        if self.initialized != groups {
            self.acc.resize(groups);
            self.initialized = groups;
        }
        self.acc.as_mut()
    }
}

pub struct ExternalAccCol {
    runtime: Arc<Runtime>,
    acc: parking_lot::Mutex<State>,
    pub groups: usize,
    // Output is consumed in slices. Export once per table, invalidating on any mutation.
    output: std::sync::OnceLock<(bool, Vec<Vector>)>,
}

impl ExternalAccCol {
    pub(crate) fn new(runtime: Arc<Runtime>) -> Self {
        Self {
            acc: parking_lot::Mutex::new(State {
                initialized: 0,
                acc: runtime.bound.create_accumulator(),
            }),
            runtime,
            groups: 0,
            output: Default::default(),
        }
    }

    pub fn push(&mut self) {
        self.groups += 1;
        self.output.take();
    }

    pub fn memory_bytes(&self) -> usize {
        self.acc.lock().acc.memory_bytes()
    }

    fn check(v: &Vector, ty: &DataType, rows: usize, nullable: bool) -> exn::Result<(), ExecError> {
        if v.len() != rows
            || v.data_type() != *ty
            || (!nullable && v.may_have_nulls() && (0..rows).any(|r| v.is_null(r)))
        {
            exn::bail!(ExecError::internal(format!(
                "Invalid aggregate vector: expected {rows} rows of {ty}, nullable={nullable}"
            )));
        }
        Ok(())
    }

    pub fn apply(
        &mut self,
        call: &ExternalAggregateRef,
        vectors: &[Vector],
        gids: &[u32],
        rows: &[usize],
        mask: Option<&SelectivityVector>,
        merge: bool,
    ) -> exn::Result<(), ExecError> {
        let cancelled = || {
            self.runtime
                .cancelled
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
        };
        let ctx = EvalContext::new(&cancelled, self.runtime.deadline);
        if ctx.is_cancelled() {
            exn::bail!(ExecError::cancelled("Aggregate cancelled"));
        }
        let indices: Vec<_> = rows.iter().map(|&r| r as u32).collect();
        let compact: Vec<_> = if rows.is_empty() {
            Vec::new()
        } else {
            vectors.iter().map(|v| v.take(&indices)).collect()
        };
        let selection = if rows.is_empty() {
            None
        } else {
            mask.map(|m| {
                let active = rows
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &r)| m.is_selected(r).then_some(i as u32))
                    .collect::<Vec<_>>();
                SelectivityVector::from_sorted_u32_indices(rows.len(), &active)
            })
        };
        let columns: Vec<_> = if rows.is_empty() { vectors } else { &compact }
            .iter()
            .collect();
        let active = selection.as_ref().or(mask);
        if merge {
            if columns.len() != call.state_fields.len() {
                exn::bail!(ExecError::internal("Wrong partial state width"));
            }
            for (v, f) in columns.iter().zip(&call.state_fields) {
                Self::check(v, &f.data_type, gids.len(), f.nullable)?;
            }
        } else {
            if columns.len() != call.argument_types.len() {
                exn::bail!(ExecError::internal("Wrong aggregate arity"));
            }
            for (v, ty) in columns.iter().zip(&call.argument_types) {
                Self::check(v, ty, gids.len(), true)?;
            }
        }
        self.output.take();
        if merge {
            self.acc
                .get_mut()
                .ready(self.groups)
                .merge_batch(&columns, gids, active, &ctx)
        } else {
            self.acc
                .get_mut()
                .ready(self.groups)
                .update_batch(&columns, gids, active, &ctx)
        }
        .map_err(exec_error)
    }

    pub fn emit(
        &self,
        call: &ExternalAggregateRef,
        partial: bool,
    ) -> exn::Result<Vec<Vector>, ExecError> {
        if let Some((mode, vectors)) = self.output.get()
            && *mode == partial
        {
            return Ok(vectors.clone());
        }
        let cancelled = || {
            self.runtime
                .cancelled
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
        };
        let ctx = EvalContext::new(&cancelled, self.runtime.deadline);
        if ctx.is_cancelled() {
            exn::bail!(ExecError::cancelled("Aggregate cancelled"));
        }
        let vectors = if partial {
            let columns = self
                .acc
                .lock()
                .ready(self.groups)
                .emit_state(&ctx)
                .map_err(exec_error)?;
            if columns.len() != call.state_fields.len() {
                exn::bail!(ExecError::internal("Wrong aggregate state width"));
            }
            for (v, field) in columns.iter().zip(&call.state_fields) {
                Self::check(v, &field.data_type, self.groups, field.nullable)?;
            }
            columns
        } else {
            let value = self
                .acc
                .lock()
                .ready(self.groups)
                .evaluate(&ctx)
                .map_err(exec_error)?;
            Self::check(&value, &call.return_type, self.groups, call.nullable)?;
            vec![value]
        };
        if self.output.get().is_none() {
            self.output.get_or_init(|| (partial, vectors.clone()));
        }
        Ok(vectors)
    }
}
