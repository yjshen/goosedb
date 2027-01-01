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

//! Nested Arrow struct, list, and map import into Goose `Variant` columns.

use goose_ir::ScalarValue;
use goose_ir::VariantBuilder;
use goose_ir::VariantBuilderExt;
use goose_vector::Bitmap;
use goose_vector::FlatVector;
use goose_vector::VariantVectorBuilder;

use crate::IoError;
use crate::arrow_ffi::import::ScratchBudget;
use crate::arrow_ffi::import::budget_exceeded;
use crate::arrow_ffi::import::estimate_nested_child;
use crate::arrow_ffi::import::import_arrow_column;
use crate::arrow_ffi::import::reserved_effective_validity;
use crate::arrow_ffi::import_bytes::vec_geometric_cap;
use crate::arrow_ffi::import_schema::ImportedColKind;
use crate::arrow_ffi::import_schema::column_kind;
use crate::arrow_ffi::raw::ArrowArrayView;
use crate::arrow_ffi::raw::ArrowSchemaView;

/// Compact per-row encoded Variant payload sizes returned bottom-up so nested `Dictionary`
/// columns compute exact `sum(count[code] * payload[code])` in a single O(nodes) pass without
/// heap allocations for uniform, fixed-nullable, or all-null leaf columns.
#[derive(Debug, Clone)]
pub(crate) enum RowPayloads {
    Zero,
    Uniform(usize),
    FixedNullable {
        per_row: usize,
        valid: Bitmap,
        scratch_bytes: usize,
    },
    PerRow(Vec<usize>),
}

impl RowPayloads {
    #[inline]
    pub(crate) fn get(&self, idx: usize) -> usize {
        match self {
            Self::Zero => 0,
            Self::Uniform(v) => *v,
            Self::FixedNullable { per_row, valid, .. } => {
                if valid.is_set(idx) {
                    *per_row
                } else {
                    0
                }
            }
            Self::PerRow(v) => v[idx],
        }
    }

    pub(crate) fn scratch_bytes(&self) -> usize {
        match self {
            Self::PerRow(v) => v.len().saturating_mul(size_of::<usize>()),
            Self::FixedNullable { scratch_bytes, .. } => *scratch_bytes,
            _ => 0,
        }
    }

    pub(crate) fn sum(&self, len: usize) -> exn::Result<usize, IoError> {
        let overflow = || IoError::overflow("Nested Arrow column exceeds memory capacity");
        match self {
            Self::Zero => Ok(0),
            Self::Uniform(v) => Ok(len.checked_mul(*v).ok_or_else(overflow)?),
            Self::FixedNullable { per_row, valid, .. } => Ok(valid
                .count_ones()
                .checked_mul(*per_row)
                .ok_or_else(overflow)?),
            Self::PerRow(v) => {
                let mut total = 0usize;
                for &x in v {
                    total = total.checked_add(x).ok_or_else(overflow)?;
                }
                Ok(total)
            }
        }
    }
}

/// Separates per-row encoded Variant payloads from retained output and transient peak bytes so
/// deeply nested layouts and nested dictionaries stay exact and O(nodes) in a single pass.
#[derive(Debug, Clone)]
pub(crate) struct NestedEstimate {
    pub(crate) row_payloads: RowPayloads,
    pub(crate) retained_bytes: usize,
    pub(crate) peak_bytes: usize,
}

#[derive(Debug, Clone)]
pub(crate) enum Layout {
    Struct(Vec<(String, ImportedColKind)>),
    List {
        child: Box<ImportedColKind>,
        offsets: Offsets,
    },
    Map {
        key: Box<ImportedColKind>,
        value: Box<ImportedColKind>,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Offsets {
    I32,
    I64,
    Fixed(usize),
}

impl Layout {
    pub(crate) fn parse(
        fmt: &str,
        field: ArrowSchemaView<'_>,
        depth: usize,
    ) -> exn::Result<Option<Self>, IoError> {
        if !matches!(fmt, "+s" | "+m" | "+l" | "+L") && !fmt.starts_with("+w:") {
            return Ok(None);
        }
        let mut children = field.children();
        if fmt == "+s" {
            let mut fields = Vec::new();
            for child in children {
                let f = child?;
                let name = f
                    .name
                    .ok_or_else(|| IoError::data_corruption("Unnamed Arrow struct field"))?;
                fields.push((name.to_owned(), column_kind(f, depth + 1)?));
            }
            return Ok(Some(Self::Struct(fields)));
        }
        if children.len() != 1 {
            exn::bail!(IoError::data_corruption(
                "Arrow list or map requires one child"
            ));
        }
        let item = column_kind(children.next().unwrap()?, depth + 1)?;
        if fmt == "+m" {
            let ImportedColKind::Nested(Self::Struct(fields)) = item else {
                exn::bail!(IoError::data_corruption("Expected Arrow map entry struct"));
            };
            let mut fields = fields.into_iter();
            if fields.len() != 2 {
                exn::bail!(IoError::data_corruption("Expected Arrow map key and value"));
            }
            let key = fields.next().unwrap().1;
            if !key.is_map_key() {
                exn::bail!(IoError::data_corruption(
                    "Expected string or integer map key"
                ));
            }
            return Ok(Some(Self::Map {
                key: Box::new(key),
                value: Box::new(fields.next().unwrap().1),
            }));
        }
        let offsets = match fmt {
            "+l" => Offsets::I32,
            "+L" => Offsets::I64,
            _ => Offsets::Fixed(
                fmt[3..]
                    .parse::<u32>()
                    .map_err(|_| IoError::data_corruption("Invalid fixed list width"))?
                    as usize,
            ),
        };
        Ok(Some(Self::List {
            child: Box::new(item),
            offsets,
        }))
    }

    /// Recursively estimates the peak materialized bytes before allocating any buffers.
    pub(crate) fn estimate_bytes(
        &self,
        array: ArrowArrayView<'_>,
        parent_valid: Option<&Bitmap>,
        scratch: &mut ScratchBudget,
    ) -> exn::Result<usize, IoError> {
        let est = self.estimate_nested(array, parent_valid, scratch)?;
        let released = est.row_payloads.scratch_bytes();
        drop(est.row_payloads);
        scratch.release(released);
        Ok(est.peak_bytes)
    }

    pub(crate) fn estimate_nested(
        &self,
        array: ArrowArrayView<'_>,
        parent_valid: Option<&Bitmap>,
        scratch: &mut ScratchBudget,
    ) -> exn::Result<NestedEstimate, IoError> {
        let limit = scratch.limit();
        let len = array.len();
        let own_desc =
            goose_vector::MutableBuffer::<goose_vector::VariantSlice>::allocation_bytes_for_capacity(
                len,
            );
        let own_nulls =
            goose_vector::MutableBuffer::<u64>::allocation_bytes_for_capacity(len.div_ceil(64));
        // `VariantVectorBuilder::with_capacity(len)` allocates descriptors, nulls bitmap, and
        // `16 * len` initial arena bytes BEFORE recursing into child column imports.
        let own_init_arena = len.saturating_mul(16);
        let overflow = || IoError::overflow("Nested Arrow column exceeds memory capacity");
        let own_live_builder = own_desc
            .checked_add(own_nulls)
            .and_then(|n| n.checked_add(own_init_arena))
            .ok_or_else(overflow)?;
        if own_live_builder > limit {
            return Err(budget_exceeded(own_live_builder, limit));
        }

        let (effective, eff_bytes) = reserved_effective_validity(array, parent_valid, scratch)?;
        let all_null = effective
            .as_ref()
            .is_some_and(|b| (0..len).all(|i| !b.is_set(i)));

        let (row_payloads, children_retained, import_peak) = match self {
            Self::Struct(fields) => {
                let children = array.children();
                if children.len() != fields.len() {
                    exn::bail!(IoError::data_corruption("Invalid Arrow nested child count"));
                }
                let mut rows: Vec<usize> = if len == 0 || all_null {
                    Vec::new()
                } else {
                    scratch.try_reserve(len.saturating_mul(size_of::<usize>()))?;
                    (0..len)
                        .map(|i| {
                            if effective.as_ref().is_some_and(|b| !b.is_set(i)) {
                                0
                            } else {
                                24
                            }
                        })
                        .collect()
                };
                let mut prev_retained = 0usize;
                let mut max_peak = own_live_builder;
                for (child, (name, kind)) in children.zip(fields) {
                    let sliced = child?.slice(array.offset(), len)?;
                    let est =
                        estimate_nested_child(sliced, kind, effective.as_ref(), false, scratch)?;
                    let step_peak = own_live_builder
                        .checked_add(prev_retained)
                        .and_then(|n| n.checked_add(est.peak_bytes))
                        .ok_or_else(overflow)?;
                    if step_peak > limit {
                        return Err(budget_exceeded(step_peak, limit));
                    }
                    max_peak = max_peak.max(step_peak);
                    prev_retained = prev_retained
                        .checked_add(est.retained_bytes)
                        .ok_or_else(overflow)?;
                    if !rows.is_empty() {
                        // Each Variant::Object field writes 4-byte key length prefix + key bytes
                        // + 16 bytes for key/value Entry pair.
                        let key_overhead = name.len().saturating_add(20);
                        for (i, slot) in rows.iter_mut().enumerate() {
                            if effective.as_ref().is_some_and(|b| !b.is_set(i)) {
                                continue;
                            }
                            *slot = slot
                                .checked_add(key_overhead)
                                .and_then(|n| n.checked_add(est.row_payloads.get(i)))
                                .ok_or_else(overflow)?;
                        }
                    }
                    let child_scratch = est.row_payloads.scratch_bytes();
                    drop(est);
                    scratch.release(child_scratch);
                }
                let payloads = if rows.is_empty() {
                    RowPayloads::Zero
                } else {
                    RowPayloads::PerRow(rows)
                };
                (payloads, prev_retained, max_peak)
            }
            Self::List {
                child: kind,
                offsets,
            } => {
                let items = array.nested_child(0, 1)?;
                let bounds_bytes = len.saturating_add(1).saturating_mul(size_of::<usize>());
                let off_copy = if len == 0 {
                    0
                } else {
                    match offsets {
                        Offsets::I32 => array.unaligned_copy_bytes::<i32>(len.saturating_add(1))?,
                        Offsets::I64 => array.unaligned_copy_bytes::<i64>(len.saturating_add(1))?,
                        Offsets::Fixed(_) => 0,
                    }
                };
                scratch.try_reserve(off_copy.saturating_add(bounds_bytes))?;
                let bounds = offsets.bounds(array, items.len())?;
                scratch.release(off_copy);
                let item_len = bounds[len] - bounds[0];
                let sliced = items.slice(bounds[0], item_len)?;
                let valid_bytes = if effective.is_some() && item_len > 0 {
                    goose_vector::MutableBuffer::<u64>::allocation_bytes_for_capacity(
                        item_len.div_ceil(64),
                    )
                } else {
                    0
                };
                scratch.try_reserve(valid_bytes)?;
                let valid = child_visibility(&bounds, effective.as_ref());
                let est = estimate_nested_child(sliced, kind, valid.as_ref(), false, scratch)?;
                let import_peak = own_live_builder
                    .checked_add(est.peak_bytes)
                    .ok_or_else(overflow)?;
                if import_peak > limit {
                    return Err(budget_exceeded(import_peak, limit));
                }
                let payloads = if len == 0 || all_null {
                    RowPayloads::Zero
                } else {
                    scratch.try_reserve(len.saturating_mul(size_of::<usize>()))?;
                    let mut rows = Vec::with_capacity(len);
                    for (i, r) in bounds.windows(2).enumerate() {
                        if effective.as_ref().is_some_and(|b| !b.is_set(i)) {
                            rows.push(0);
                            continue;
                        }
                        let mut row_bytes = 16usize;
                        for j in r[0]..r[1] {
                            let child_idx = j - bounds[0];
                            row_bytes = row_bytes
                                .checked_add(8)
                                .and_then(|n| n.checked_add(est.row_payloads.get(child_idx)))
                                .ok_or_else(overflow)?;
                        }
                        rows.push(row_bytes);
                    }
                    RowPayloads::PerRow(rows)
                };
                let child_scratch = est.row_payloads.scratch_bytes();
                let child_retained = est.retained_bytes;
                // Drop `est` BEFORE `valid` so any `FixedNullable` clone of `valid` drops before
                // releasing `valid_bytes`.
                drop(est);
                drop(valid);
                drop(bounds);
                scratch.release(
                    child_scratch
                        .saturating_add(valid_bytes)
                        .saturating_add(bounds_bytes),
                );
                (payloads, child_retained, import_peak)
            }
            Self::Map { key, value } => {
                let entries = array.nested_child(0, 1)?;
                let bounds_bytes = len.saturating_add(1).saturating_mul(size_of::<usize>());
                let off_copy = if len == 0 {
                    0
                } else {
                    array.unaligned_copy_bytes::<i32>(len.saturating_add(1))?
                };
                scratch.try_reserve(off_copy.saturating_add(bounds_bytes))?;
                let bounds = Offsets::I32.bounds(array, entries.len())?;
                scratch.release(off_copy);
                let items = bounds[len] - bounds[0];
                let entries = entries.slice(bounds[0], items)?;
                let start = entries.offset();
                let valid_bytes = if effective.is_some() && items > 0 {
                    goose_vector::MutableBuffer::<u64>::allocation_bytes_for_capacity(
                        items.div_ceil(64),
                    )
                } else {
                    0
                };
                scratch.try_reserve(valid_bytes)?;
                let valid = child_visibility(&bounds, effective.as_ref());
                let key_est = estimate_nested_child(
                    entries.nested_child(0, 2)?.slice(start, items)?,
                    key,
                    valid.as_ref(),
                    true,
                    scratch,
                )?;
                let key_peak = own_live_builder
                    .checked_add(key_est.peak_bytes)
                    .ok_or_else(overflow)?;
                if key_peak > limit {
                    return Err(budget_exceeded(key_peak, limit));
                }
                let val_est = estimate_nested_child(
                    entries.nested_child(1, 2)?.slice(start, items)?,
                    value,
                    valid.as_ref(),
                    false,
                    scratch,
                )?;
                let val_peak = own_live_builder
                    .checked_add(key_est.retained_bytes)
                    .and_then(|n| n.checked_add(val_est.peak_bytes))
                    .ok_or_else(overflow)?;
                let import_peak = key_peak.max(val_peak);
                if import_peak > limit {
                    return Err(budget_exceeded(import_peak, limit));
                }
                let both_retained = key_est
                    .retained_bytes
                    .checked_add(val_est.retained_bytes)
                    .ok_or_else(overflow)?;
                let payloads = if len == 0 || all_null {
                    RowPayloads::Zero
                } else {
                    scratch.try_reserve(len.saturating_mul(size_of::<usize>()))?;
                    let mut rows = Vec::with_capacity(len);
                    for (i, r) in bounds.windows(2).enumerate() {
                        if effective.as_ref().is_some_and(|b| !b.is_set(i)) {
                            rows.push(0);
                            continue;
                        }
                        let mut row_bytes = 24usize;
                        for j in r[0]..r[1] {
                            let idx = j - bounds[0];
                            row_bytes = row_bytes
                                .checked_add(16)
                                .and_then(|n| n.checked_add(key_est.row_payloads.get(idx)))
                                .and_then(|n| n.checked_add(val_est.row_payloads.get(idx)))
                                .ok_or_else(overflow)?;
                        }
                        rows.push(row_bytes);
                    }
                    RowPayloads::PerRow(rows)
                };
                let kv_scratch = key_est
                    .row_payloads
                    .scratch_bytes()
                    .saturating_add(val_est.row_payloads.scratch_bytes());
                // Drop `key_est`/`val_est` BEFORE `valid` so any `FixedNullable` clone of `valid`
                // drops before releasing `valid_bytes`.
                drop(key_est);
                drop(val_est);
                drop(valid);
                drop(bounds);
                scratch.release(
                    kv_scratch
                        .saturating_add(valid_bytes)
                        .saturating_add(bounds_bytes),
                );
                (payloads, both_retained, import_peak)
            }
        };
        drop(effective);
        scratch.release(eff_bytes);

        let encoded_payload = row_payloads.sum(len)?;
        let own_arena_aligned =
            goose_vector::MutableBuffer::<u8>::allocation_bytes_for_capacity(encoded_payload);
        let retained_bytes = own_desc
            .checked_add(own_nulls)
            .and_then(|n| n.checked_add(own_arena_aligned))
            .ok_or_else(overflow)?;
        let builder_arena = vec_geometric_cap(own_init_arena, encoded_payload)?;
        let own_peak = retained_bytes
            .checked_add(builder_arena)
            .ok_or_else(overflow)?;
        let build_peak = children_retained
            .checked_add(own_peak)
            .ok_or_else(overflow)?;
        let peak_bytes = import_peak.max(build_peak);
        if peak_bytes > limit {
            return Err(budget_exceeded(peak_bytes, limit));
        }
        Ok(NestedEstimate {
            row_payloads,
            retained_bytes,
            peak_bytes,
        })
    }

    pub(crate) fn import(
        &self,
        array: ArrowArrayView<'_>,
        nulls: Option<&Bitmap>,
    ) -> exn::Result<FlatVector, IoError> {
        let len = array.len();
        let mut out = VariantVectorBuilder::with_capacity(len);
        let mut builder = VariantBuilder::new();
        let invalid = |e: goose_ir::IrError| IoError::data_corruption(e.to_string());
        match self {
            Self::Struct(fields) => {
                let children = array.children();
                if children.len() != fields.len() {
                    exn::bail!(IoError::data_corruption("Invalid Arrow nested child count"));
                }
                let mut columns = Vec::with_capacity(fields.len());
                for (child, (name, kind)) in children.zip(fields) {
                    columns.push((
                        name,
                        import_arrow_column(child?, kind, array.offset(), len, nulls)?,
                    ));
                }
                for row in 0..len {
                    if nulls.is_some_and(|n| !n.is_set(row)) {
                        out.append_null();
                        continue;
                    }
                    builder.begin_object();
                    for (name, col) in &columns {
                        builder.add_string(name).map_err(invalid)?;
                        builder.add_scalar(&col.get_scalar(row)).map_err(invalid)?;
                    }
                    builder.end_object().map_err(invalid)?;
                    out.try_append_builder(&mut builder)
                        .map_err(IoError::from_vector)?;
                }
            }
            Self::List {
                child: kind,
                offsets,
            } => {
                let items = array.nested_child(0, 1)?;
                let bounds = offsets.bounds(array, items.len())?;
                let valid = child_visibility(&bounds, nulls);
                let values = import_arrow_column(
                    items,
                    kind,
                    bounds[0],
                    bounds[len] - bounds[0],
                    valid.as_ref(),
                )?;
                for (i, r) in bounds.windows(2).enumerate() {
                    if nulls.is_some_and(|n| !n.is_set(i)) {
                        out.append_null();
                        continue;
                    }
                    builder.begin_array();
                    for j in r[0]..r[1] {
                        builder
                            .add_scalar(&values.get_scalar(j - bounds[0]))
                            .map_err(invalid)?;
                    }
                    builder.end_array().map_err(invalid)?;
                    out.try_append_builder(&mut builder)
                        .map_err(IoError::from_vector)?;
                }
            }
            Self::Map { key, value } => {
                let entries = array.nested_child(0, 1)?;
                let bounds = Offsets::I32.bounds(array, entries.len())?;
                let items = bounds[len] - bounds[0];
                let entries = entries.slice(bounds[0], items)?;
                let start = entries.offset();
                let valid = child_visibility(&bounds, nulls);
                if let Some(bitmap) = entries.validity()?
                    && (0..items)
                        .any(|i| valid.as_ref().is_none_or(|b| b.is_set(i)) && !bitmap.is_set(i))
                {
                    exn::bail!(IoError::data_corruption("Unexpected null Arrow map entry"));
                }
                let keys = import_arrow_column(
                    entries.nested_child(0, 2)?,
                    key,
                    start,
                    items,
                    valid.as_ref(),
                )?;
                let values = import_arrow_column(
                    entries.nested_child(1, 2)?,
                    value,
                    start,
                    items,
                    valid.as_ref(),
                )?;
                for (i, r) in bounds.windows(2).enumerate() {
                    if nulls.is_some_and(|n| !n.is_set(i)) {
                        out.append_null();
                        continue;
                    }
                    builder.begin_object();
                    for j in r[0]..r[1] {
                        let idx = j - bounds[0];
                        let name = match keys.get_scalar(idx) {
                            ScalarValue::Utf8(s) => s,
                            v if v.as_integer().is_some() => v.to_string(),
                            _ => exn::bail!(IoError::data_corruption(
                                "Expected string or integer map key"
                            )),
                        };
                        builder.add_string(&name).map_err(invalid)?;
                        builder
                            .add_scalar(&values.get_scalar(idx))
                            .map_err(invalid)?;
                    }
                    builder.end_object().map_err(invalid)?;
                    out.try_append_builder(&mut builder)
                        .map_err(IoError::from_vector)?;
                }
            }
        }
        Ok(out.finish())
    }
}

fn child_visibility(offsets: &[usize], parents: Option<&Bitmap>) -> Option<Bitmap> {
    let parents = parents?;
    let mut valid = goose_vector::MutableBitmap::with_capacity(offsets.last()? - offsets[0]);
    for (row, extent) in offsets.windows(2).enumerate() {
        for _ in extent[0]..extent[1] {
            valid.push(parents.is_set(row));
        }
    }
    Some(valid.freeze())
}

impl Offsets {
    fn bounds(
        self,
        array: ArrowArrayView<'_>,
        child_len: usize,
    ) -> exn::Result<Vec<usize>, IoError> {
        match self {
            Self::Fixed(width) => {
                array.require_buffers(1)?;
                if array.len() == 0 {
                    if array
                        .offset()
                        .checked_mul(width)
                        .is_none_or(|n| n > child_len)
                    {
                        exn::bail!(IoError::data_corruption(
                            "Invalid Arrow nested array offsets"
                        ));
                    }
                    return Ok(vec![0]);
                }
            }
            Self::I32 => {
                array.require_buffers(2)?;
                if array.len() == 0 {
                    array.check_elem_extent(size_of::<i32>(), 1)?;
                    return Ok(vec![0]);
                }
            }
            Self::I64 => {
                array.require_buffers(2)?;
                if array.len() == 0 {
                    array.check_elem_extent(size_of::<i64>(), 1)?;
                    return Ok(vec![0]);
                }
            }
        }
        let mut bounds = Vec::with_capacity(array.len().saturating_add(1));
        let mut push = |n: Option<usize>| -> exn::Result<(), IoError> {
            let n = n
                .filter(|&n| n <= child_len && bounds.last().is_none_or(|last| *last <= n))
                .ok_or_else(|| IoError::data_corruption("Invalid Arrow nested array offsets"))?;
            bounds.push(n);
            Ok(())
        };
        match self {
            Self::Fixed(width) => {
                for i in array.offset()..=array.offset() + array.len() {
                    push(i.checked_mul(width))?;
                }
            }
            Self::I32 => {
                for &n in array.offsets::<i32>()?.iter() {
                    push(usize::try_from(n).ok())?;
                }
            }
            Self::I64 => {
                for &n in array.offsets::<i64>()?.iter() {
                    push(usize::try_from(n).ok())?;
                }
            }
        }
        Ok(bounds)
    }
}
