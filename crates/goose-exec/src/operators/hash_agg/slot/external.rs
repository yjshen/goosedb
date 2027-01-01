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
use crate::expr_compile::external::udf_exec_error;
use crate::memory_pool::MemoryPool;
use crate::memory_pool::MemoryReservation;
use crate::operators::hash_agg::slot::scalar::SeenSet;
use crate::operators::hash_agg::slot::scalar_heap_bytes;
use crate::operators::hash_agg::table::{AggHashTable, GroupKeyStore};
use goose_function::{BoundAggregate, EvalContext, GroupsAccumulator};
use goose_ir::{DataType, ExternalAggregateRef, ScalarValue};
use goose_vector::{FlatVector, QueryDeadline, SelectivityVector, Vector};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

const DISTINCT_REPLAY_CHUNK_ROWS: usize = 4096;
const DISTINCT_REPLAY_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const DISTINCT_SLOT_BYTES: usize = std::mem::size_of::<Box<[ScalarValue]>>() + 1;
const CANCEL_POLL_STRIDE: usize = 1024;

pub struct Runtime {
    pub(crate) bound: Arc<dyn BoundAggregate>,
    pub(crate) cancelled: Option<Arc<AtomicBool>>,
    pub(crate) deadline: QueryDeadline,
    pub(crate) pool: Option<Arc<MemoryPool>>,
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

/// Canonicalize float representatives before storing in a DISTINCT set so `-0.0` becomes
/// `+0.0` and NaNs use a single canonical bit pattern.
#[inline]
fn canonicalize_distinct_scalar(v: ScalarValue) -> ScalarValue {
    match v {
        ScalarValue::Float32(x) if x == 0.0 => ScalarValue::Float32(0.0),
        ScalarValue::Float32(x) if x.is_nan() => ScalarValue::Float32(f32::NAN),
        ScalarValue::Float64(x) if x == 0.0 => ScalarValue::Float64(0.0),
        ScalarValue::Float64(x) if x.is_nan() => ScalarValue::Float64(f64::NAN),
        other => other,
    }
}

/// Canonicalizes `Float32`/`Float64` columns (`-0.0 -> +0.0`, canonical `NaN`) on the disk-spill
/// DISTINCT path so spilled and in-memory external accumulators observe identical bit patterns.
pub(crate) fn canonicalize_distinct_float_vector(vec: Vector) -> Vector {
    match vec.data_type() {
        DataType::Float32 => match vec.to_flat() {
            FlatVector::Float32 { values, nulls } => {
                let mut out = goose_vector::MutableBuffer::with_capacity(values.len());
                for &x in values.as_slice() {
                    out.push(if x == 0.0 {
                        0.0_f32
                    } else if x.is_nan() {
                        f32::NAN
                    } else {
                        x
                    });
                }
                Vector::Flat(FlatVector::Float32 {
                    values: out.freeze(),
                    nulls,
                })
            }
            other => Vector::Flat(other),
        },
        DataType::Float64 => match vec.to_flat() {
            FlatVector::Float64 { values, nulls } => {
                let mut out = goose_vector::MutableBuffer::with_capacity(values.len());
                for &x in values.as_slice() {
                    out.push(if x == 0.0 {
                        0.0_f64
                    } else if x.is_nan() {
                        f64::NAN
                    } else {
                        x
                    });
                }
                Vector::Flat(FlatVector::Float64 {
                    values: out.freeze(),
                    nulls,
                })
            }
            other => Vector::Flat(other),
        },
        _ => vec,
    }
}

#[inline]
fn vector_row_heap_bytes(v: &Vector, row: usize) -> usize {
    if v.is_null(row) {
        return 0;
    }
    match v {
        Vector::Constant(c) => scalar_heap_bytes(c.value()),
        Vector::Flat(f) => match f {
            FlatVector::Utf8 { views, .. } => views[row].len as usize,
            FlatVector::Binary { views, .. } => views[row].0.len as usize,
            FlatVector::Variant { slices, .. } => slices[row].len as usize,
            _ => 0,
        },
        Vector::Dictionary(d) => {
            let idx = d.indices[row] as usize;
            match d.values.as_ref() {
                FlatVector::Utf8 { views, .. } => views[idx].len as usize,
                FlatVector::Binary { views, .. } => views[idx].0.len as usize,
                FlatVector::Variant { slices, .. } => slices[idx].len as usize,
                _ => 0,
            }
        }
    }
}

#[inline]
fn tuple_owned_bytes(row: &[ScalarValue]) -> usize {
    row.iter().fold(0usize, |acc, v| {
        acc.saturating_add(std::mem::size_of::<ScalarValue>())
            .saturating_add(scalar_heap_bytes(v))
    })
}

#[inline]
fn set_rehash_growth(set: &SeenSet<Box<[ScalarValue]>>) -> usize {
    let cap = set.capacity();
    if cap == 0 || set.len() >= cap {
        cap.max(4).saturating_mul(DISTINCT_SLOT_BYTES)
    } else {
        0
    }
}

struct DistinctExternalState {
    groups: Vec<SeenSet<Box<[ScalarValue]>>>,
    sets_bytes: usize,
    charge: MemoryReservation,
}

impl DistinctExternalState {
    fn new(pool: Option<Arc<MemoryPool>>) -> Self {
        Self {
            groups: Vec::new(),
            sets_bytes: 0,
            charge: MemoryReservation::new(pool, "HashAggExternalDistinct"),
        }
    }

    fn push(&mut self) {
        self.groups.push(SeenSet::default());
    }

    fn reserve_for_insert(&mut self, gid: usize, entry_bytes: usize) -> exn::Result<(), ExecError> {
        if self.charge.pool().is_none() {
            return Ok(());
        }
        let rehash = set_rehash_growth(&self.groups[gid]);
        let projected = self
            .memory_bytes()
            .saturating_add(entry_bytes)
            .saturating_add(rehash);
        if projected > self.charge.bytes() {
            self.charge.try_resize(projected)?;
        }
        Ok(())
    }

    fn settle_charge(&mut self) {
        if self.charge.pool().is_none() {
            return;
        }
        let exact = self.memory_bytes();
        if self.charge.bytes() > exact {
            self.charge.shrink(self.charge.bytes() - exact);
        }
    }

    fn insert(&mut self, gid: usize, row: Box<[ScalarValue]>) {
        let set = &mut self.groups[gid];
        let before = set.bytes(DISTINCT_SLOT_BYTES);
        if set.insert_row(row) {
            let after = set.bytes(DISTINCT_SLOT_BYTES);
            self.sets_bytes = self.sets_bytes.saturating_add(after.saturating_sub(before));
        }
    }

    fn memory_bytes(&self) -> usize {
        self.groups
            .capacity()
            .saturating_mul(std::mem::size_of::<SeenSet<Box<[ScalarValue]>>>())
            .saturating_add(self.sets_bytes)
    }

    fn reserved_bytes(&self) -> usize {
        self.charge.bytes()
    }
}

pub struct ExternalAccCol {
    runtime: Arc<Runtime>,
    acc: parking_lot::Mutex<State>,
    distinct: Option<DistinctExternalState>,
    pub groups: usize,
    // Output is consumed in slices. Export once per table, invalidating on any mutation.
    output: std::sync::OnceLock<(bool, Vec<Vector>)>,
}

impl ExternalAccCol {
    pub(crate) fn new(runtime: Arc<Runtime>, distinct: bool) -> Self {
        let pool = runtime.pool.clone();
        Self {
            acc: parking_lot::Mutex::new(State {
                initialized: 0,
                acc: runtime.bound.create_accumulator(),
            }),
            distinct: distinct.then(|| DistinctExternalState::new(pool)),
            runtime,
            groups: 0,
            output: Default::default(),
        }
    }

    pub fn push(&mut self) {
        self.groups += 1;
        if let Some(distinct) = &mut self.distinct {
            distinct.push();
        }
        self.output.take();
    }

    pub fn distinct_memory_bytes(&self) -> usize {
        self.distinct
            .as_ref()
            .map_or(0, DistinctExternalState::memory_bytes)
    }

    pub fn reserved_distinct_bytes(&self) -> usize {
        self.distinct
            .as_ref()
            .map_or(0, DistinctExternalState::reserved_bytes)
    }

    pub fn memory_bytes(&self) -> usize {
        self.acc
            .lock()
            .acc
            .memory_bytes()
            .saturating_add(self.distinct_memory_bytes())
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
        if let Some(distinct) = &mut self.distinct {
            if merge {
                exn::bail!(ExecError::internal(
                    "Cannot merge partial state into distinct external accumulator"
                ));
            }
            if vectors.len() != call.argument_types.len() {
                exn::bail!(ExecError::internal("Wrong aggregate arity"));
            }
            let expected_len = if rows.is_empty() {
                gids.len()
            } else {
                rows.iter().copied().max().map_or(0, |m| m + 1)
            };
            for (v, ty) in vectors.iter().zip(&call.argument_types) {
                if v.data_type() != *ty || v.len() < expected_len {
                    exn::bail!(ExecError::internal(format!(
                        "Invalid aggregate vector: expected at least {expected_len} rows of {ty}"
                    )));
                }
            }
            let fixed_tuple_bytes = vectors
                .len()
                .saturating_mul(std::mem::size_of::<ScalarValue>());
            for (pos, &gid) in gids.iter().enumerate() {
                if pos & (CANCEL_POLL_STRIDE - 1) == 0 && ctx.is_cancelled() {
                    distinct.settle_charge();
                    exn::bail!(ExecError::cancelled("Aggregate cancelled"));
                }
                let row_idx = if rows.is_empty() { pos } else { rows[pos] };
                if mask.is_some_and(|m| !m.is_selected(row_idx)) {
                    continue;
                }
                let row_bytes = vectors.iter().fold(fixed_tuple_bytes, |acc, v| {
                    acc.saturating_add(vector_row_heap_bytes(v, row_idx))
                });
                if let Err(err) = distinct.reserve_for_insert(gid as usize, row_bytes) {
                    distinct.settle_charge();
                    return Err(err);
                }
                let tuple: Box<[ScalarValue]> = vectors
                    .iter()
                    .map(|v| canonicalize_distinct_scalar(v.get_scalar(row_idx)))
                    .collect();
                distinct.insert(gid as usize, tuple);
            }
            distinct.settle_charge();
            self.output.take();
            return Ok(());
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
        .map_err(udf_exec_error)
    }

    pub(crate) fn merge_from(
        &mut self,
        src: &Self,
        call: &ExternalAggregateRef,
        gid_map: &[u32],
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
        match (&mut self.distinct, &src.distinct) {
            (Some(dst_d), Some(src_d)) => {
                let mut ops = 0usize;
                for (src_gid, &dst_gid) in gid_map.iter().enumerate() {
                    for row in src_d.groups[src_gid].iter() {
                        if ops & (CANCEL_POLL_STRIDE - 1) == 0 && ctx.is_cancelled() {
                            dst_d.settle_charge();
                            exn::bail!(ExecError::cancelled("Aggregate cancelled"));
                        }
                        ops += 1;
                        if dst_d.groups[dst_gid as usize].contains(row) {
                            continue;
                        }
                        let row_bytes = tuple_owned_bytes(row);
                        if let Err(err) = dst_d.reserve_for_insert(dst_gid as usize, row_bytes) {
                            dst_d.settle_charge();
                            return Err(err);
                        }
                        dst_d.insert(dst_gid as usize, row.clone());
                    }
                }
                dst_d.settle_charge();
                self.output.take();
                Ok(())
            }
            (None, None) => self.apply(call, &src.emit(call, true)?, gid_map, &[], None, true),
            _ => exn::bail!(ExecError::internal(
                "Mismatched distinct mode in external aggregate merge"
            )),
        }
    }

    pub(crate) fn split_into<K: GroupKeyStore>(
        self,
        call: &ExternalAggregateRef,
        parts: &mut [AggHashTable<K>],
        col_idx: usize,
        part_map: &[(u32, u32)],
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
        if let Some(mut src_d) = self.distinct {
            let mut ops = 0usize;
            for (seen_set, &(part_idx, dst_gid)) in src_d.groups.into_iter().zip(part_map) {
                let crate::operators::hash_agg::slot::TypedAccCol::External(dst) =
                    &mut parts[part_idx as usize].accs.cols[col_idx]
                else {
                    unreachable!()
                };
                let dst_d = dst.distinct.as_mut().ok_or_else(|| {
                    ExecError::internal("Mismatched distinct mode in external aggregate split")
                })?;
                let moved_bytes = seen_set.bytes(DISTINCT_SLOT_BYTES);
                let mut transferred = 0usize;
                for row in seen_set.into_iter() {
                    if ops & (CANCEL_POLL_STRIDE - 1) == 0 && ctx.is_cancelled() {
                        dst_d.settle_charge();
                        exn::bail!(ExecError::cancelled("Aggregate cancelled"));
                    }
                    ops += 1;
                    if dst_d.groups[dst_gid as usize].contains(&row) {
                        continue;
                    }
                    let row_bytes = tuple_owned_bytes(&row);
                    let needed = dst_d
                        .memory_bytes()
                        .saturating_add(row_bytes)
                        .saturating_add(set_rehash_growth(&dst_d.groups[dst_gid as usize]))
                        .saturating_sub(dst_d.charge.bytes());
                    if needed > 0 && dst_d.charge.pool().is_some() {
                        // Cap donor transfer to this group's own `moved_bytes` budget so surviving
                        // unmoved groups in `src_d` never lose their reservation.
                        let donor_avail = moved_bytes
                            .saturating_sub(transferred)
                            .min(src_d.charge.bytes());
                        let transfer = needed.min(donor_avail);
                        if transfer > 0 {
                            dst_d.charge.take_charge(&mut src_d.charge, transfer)?;
                            transferred = transferred.saturating_add(transfer);
                        }
                        if needed > transfer {
                            dst_d.charge.try_grow(needed - transfer)?;
                        }
                    }
                    dst_d.insert(dst_gid as usize, row);
                }
                let leftover = moved_bytes.saturating_sub(transferred);
                if src_d.charge.bytes() > 0 && leftover > 0 {
                    let release = leftover.min(src_d.charge.bytes());
                    src_d.charge.shrink(release);
                }
                dst_d.settle_charge();
                dst.output.take();
            }
            return Ok(());
        }
        let vectors = self.emit(call, true)?;
        // The split consumes its donor. Transfer its already admitted state
        // budget to the destinations while the exported vectors stay live.
        drop(self);
        let mut by_part = vec![(Vec::new(), Vec::new()); parts.len()];
        for (row, &(p, gid)) in part_map.iter().enumerate() {
            let (rows, ids) = &mut by_part[p as usize];
            rows.push(row);
            ids.push(gid);
        }
        for (part, (rows, ids)) in parts.iter_mut().zip(by_part) {
            if ids.is_empty() {
                continue;
            }
            let crate::operators::hash_agg::slot::TypedAccCol::External(dst) =
                &mut part.accs.cols[col_idx]
            else {
                unreachable!()
            };
            dst.apply(call, &vectors, &ids, &rows, None, true)?;
        }
        Ok(())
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
        let vectors = if let Some(distinct) = &self.distinct {
            if partial {
                exn::bail!(ExecError::internal(
                    "Cannot emit partial state from distinct external accumulator"
                ));
            }
            let base_acc_bytes = self.groups.saturating_mul(group_bytes(call));
            let mut replay_acc_charge =
                MemoryReservation::new(self.runtime.pool.clone(), "HashAggDistinctReplayAcc");
            replay_acc_charge.try_grow(base_acc_bytes)?;
            let mut acc = self.runtime.bound.create_accumulator();
            acc.resize(self.groups);
            let arity = call.argument_types.len();
            let mut chunk_charge =
                MemoryReservation::new(self.runtime.pool.clone(), "HashAggDistinctReplayChunk");
            let mut chunk_gids: Vec<u32> = Vec::new();
            let mut chunk_cols: Vec<Vec<ScalarValue>> = (0..arity).map(|_| Vec::new()).collect();
            let mut chunk_bytes = 0usize;
            let flush = |acc: &mut dyn GroupsAccumulator,
                         gids: &mut Vec<u32>,
                         cols: &mut [Vec<ScalarValue>],
                         chunk_bytes: &mut usize,
                         chunk_charge: &mut MemoryReservation,
                         replay_acc_charge: &mut MemoryReservation|
             -> exn::Result<(), ExecError> {
                if gids.is_empty() {
                    return Ok(());
                }
                if ctx.is_cancelled() {
                    exn::bail!(ExecError::cancelled("Aggregate cancelled"));
                }
                // Ensure `chunk_charge` covers both the buffered scalars (`*chunk_bytes`) and
                // `Vector::from_scalars` output (`*chunk_bytes`) without double-counting any
                // headroom already reserved (e.g. an oversized > 4 MiB tuple at `2 * row_bytes`).
                let target_before_build = chunk_bytes.saturating_mul(2);
                if target_before_build > chunk_charge.bytes() {
                    chunk_charge.try_resize(target_before_build)?;
                }
                let built: Vec<Vector> = cols
                    .iter()
                    .zip(&call.argument_types)
                    .map(|(vals, ty)| {
                        Vector::from_scalars(ty, vals).map_err(ExecError::from_vector)
                    })
                    .collect::<exn::Result<_, _>>()?;
                let built_bytes = built
                    .iter()
                    .fold(0usize, |n, v| n.saturating_add(v.decoded_bytes()));
                let total_chunk = (*chunk_bytes).saturating_add(built_bytes);
                if total_chunk > chunk_charge.bytes() {
                    chunk_charge.try_resize(total_chunk)?;
                }
                let refs: Vec<&Vector> = built.iter().collect();
                acc.update_batch(&refs, gids, None, &ctx)
                    .map_err(udf_exec_error)?;
                let acc_bytes = acc.memory_bytes().max(base_acc_bytes);
                replay_acc_charge.try_resize(acc_bytes)?;
                drop(built);
                // Drop chunk buffers completely so no unreserved Vec capacity is retained after
                // releasing `chunk_charge`.
                *gids = Vec::new();
                for c in cols.iter_mut() {
                    *c = Vec::new();
                }
                *chunk_bytes = 0;
                if chunk_charge.bytes() > 0 {
                    chunk_charge.shrink(chunk_charge.bytes());
                }
                Ok(())
            };
            for (gid, set) in distinct.groups.iter().enumerate() {
                let gid_u32 = gid as u32;
                for row in set.iter() {
                    let row_bytes =
                        tuple_owned_bytes(row).saturating_add(std::mem::size_of::<u32>());
                    if !chunk_gids.is_empty()
                        && (chunk_gids.len() >= DISTINCT_REPLAY_CHUNK_ROWS
                            || chunk_bytes.saturating_add(row_bytes) > DISTINCT_REPLAY_CHUNK_BYTES)
                    {
                        flush(
                            acc.as_mut(),
                            &mut chunk_gids,
                            &mut chunk_cols,
                            &mut chunk_bytes,
                            &mut chunk_charge,
                            &mut replay_acc_charge,
                        )?;
                    }
                    // For a single oversized tuple (> 4 MiB), reserve both the scalar clone and
                    // its `Vector::from_scalars` materialization BEFORE cloning the tuple.
                    let pre_reserve = if row_bytes > DISTINCT_REPLAY_CHUNK_BYTES {
                        row_bytes.saturating_mul(2)
                    } else {
                        row_bytes
                    };
                    let needed = chunk_bytes.saturating_add(pre_reserve);
                    if needed > chunk_charge.bytes() {
                        chunk_charge.try_resize(needed)?;
                    }
                    chunk_bytes = chunk_bytes.saturating_add(row_bytes);
                    chunk_gids.push(gid_u32);
                    for (col, val) in chunk_cols.iter_mut().zip(row.iter()) {
                        col.push(val.clone());
                    }
                    if row_bytes > DISTINCT_REPLAY_CHUNK_BYTES {
                        flush(
                            acc.as_mut(),
                            &mut chunk_gids,
                            &mut chunk_cols,
                            &mut chunk_bytes,
                            &mut chunk_charge,
                            &mut replay_acc_charge,
                        )?;
                    }
                }
            }
            flush(
                acc.as_mut(),
                &mut chunk_gids,
                &mut chunk_cols,
                &mut chunk_bytes,
                &mut chunk_charge,
                &mut replay_acc_charge,
            )?;
            if ctx.is_cancelled() {
                exn::bail!(ExecError::cancelled("Aggregate cancelled"));
            }
            let value = acc.evaluate(&ctx).map_err(udf_exec_error)?;
            Self::check(&value, &call.return_type, self.groups, call.nullable)?;
            vec![value]
        } else if partial {
            let columns = self
                .acc
                .lock()
                .ready(self.groups)
                .emit_state(&ctx)
                .map_err(udf_exec_error)?;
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
                .map_err(udf_exec_error)?;
            Self::check(&value, &call.return_type, self.groups, call.nullable)?;
            vec![value]
        };
        if self.output.get().is_none() {
            self.output.get_or_init(|| (partial, vectors.clone()));
        }
        Ok(vectors)
    }
}
