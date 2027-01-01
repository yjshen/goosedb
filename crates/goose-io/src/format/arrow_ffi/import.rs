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

use std::sync::Arc;

use goose_ir::DataType;
use goose_ir::Schema;
use goose_vector::AlignedBuffer;
use goose_vector::BinaryView;
use goose_vector::BinaryViewBuilder;
use goose_vector::Bitmap;
use goose_vector::FlatVector;
use goose_vector::MutableBuffer;
use goose_vector::RowVector;
use goose_vector::Vector;

use crate::IoError;
use crate::arrow_ffi::ArrowArray;
use crate::arrow_ffi::ArrowArrayStream;
use crate::arrow_ffi::ArrowSchema;
use crate::arrow_ffi::import_bytes::import_arrow_bytes;
use crate::arrow_ffi::import_bytes::import_views;
use crate::arrow_ffi::import_schema::ImportedColKind;
pub use crate::arrow_ffi::import_schema::import_arrow_schema;
use crate::arrow_ffi::import_schema::import_arrow_schema_internal;
use crate::arrow_ffi::raw::ArrowArrayView;
use crate::arrow_ffi::raw::ArrowSchemaView;
use crate::arrow_ffi::raw::ArrowStreamReader;
use crate::arrow_ffi::raw::FfiScalar;
use crate::arrow_ffi::raw::borrow_schema_and_array;

fn decode_dictionary_indices<T: FfiScalar + TryInto<u32>>(
    array: ArrowArrayView<'_>,
    nulls: Option<&Bitmap>,
    count: usize,
) -> exn::Result<AlignedBuffer<u32>, IoError> {
    let indices = array.values::<T>()?;
    let mut result = MutableBuffer::with_capacity(indices.len());
    for (i, &index) in indices.iter().enumerate() {
        if nulls.is_some_and(|b| !b.is_set(i)) {
            result.push(0);
            continue;
        }
        let index = index
            .try_into()
            .ok()
            .filter(|index| (*index as usize) < count)
            .ok_or_else(|| IoError::data_corruption("Arrow dictionary index out of bounds"))?;
        result.push(index);
    }
    Ok(result.freeze())
}

pub(crate) fn import_arrow_column(
    array: ArrowArrayView<'_>,
    kind: &ImportedColKind,
    start: usize,
    len: usize,
    parent_valid: Option<&Bitmap>,
) -> exn::Result<Vector, IoError> {
    let array = array.slice(start, len)?;
    if matches!(kind, ImportedColKind::Null) {
        return Ok(Vector::new_null(DataType::Null, len));
    }
    let child_valid = array.validity()?;
    let nulls = match (child_valid, parent_valid) {
        (Some(child), Some(parent)) => Some(child.bitwise_and(parent)),
        (None, Some(parent)) => Some(parent.clone()),
        (child, None) => child,
    };

    macro_rules! direct_prim {
        ($T:ty, $Variant:ident) => {
            FlatVector::$Variant {
                values: AlignedBuffer::from_slice(&array.values::<$T>()?),
                nulls,
            }
        };
    }

    let flat = match kind {
        ImportedColKind::Nested(layout) => layout.import(array, nulls.as_ref())?,
        ImportedColKind::Dictionary { index, values } => {
            let dictionary = array.dictionary()?;
            let count = dictionary.len();
            let values = import_arrow_column(dictionary, values, 0, count, None)?;
            macro_rules! decode {
                ($ty:ty) => {
                    decode_dictionary_indices::<$ty>(array, nulls.as_ref(), count)?
                };
            }
            let codes = match index.as_ref() {
                ImportedColKind::Int8 => decode!(i8),
                ImportedColKind::Int16 => decode!(i16),
                ImportedColKind::Int32 => decode!(i32),
                ImportedColKind::Int64 => decode!(i64),
                ImportedColKind::UInt8 => decode!(u8),
                ImportedColKind::UInt16 => decode!(u16),
                ImportedColKind::UInt32 => decode!(u32),
                ImportedColKind::UInt64 => decode!(u64),
                _ => unreachable!("validated Arrow index type"),
            };
            if count == 0 {
                return Ok(Vector::new_null(values.data_type(), len));
            }
            return Vector::from_dictionary(codes, values, nulls).map_err(IoError::from_vector);
        }
        ImportedColKind::Boolean => FlatVector::Boolean {
            values: array.bitmap(1)?.ok_or_else(|| {
                IoError::data_corruption("ArrowArray boolean data buffer is null")
            })?,
            nulls,
        },
        ImportedColKind::View { binary, variant } => {
            if *variant {
                return Ok(Vector::Flat(super::import_bytes::import_variant_views(
                    array,
                    nulls.as_ref(),
                    *binary,
                )?));
            }
            let imported = if *binary {
                let (views, buffers) = import_views(array, nulls.as_ref(), false, BinaryView)?;
                FlatVector::Binary {
                    views,
                    buffers,
                    nulls,
                }
            } else {
                let (views, buffers) =
                    import_views(array, nulls.as_ref(), true, std::convert::identity)?;
                FlatVector::Utf8 {
                    views,
                    buffers,
                    nulls,
                    is_ascii: false,
                }
            };
            imported.repack_sparse_slabs_opt().unwrap_or(imported)
        }
        ImportedColKind::FixedBinary(width) => {
            let data = array.fixed_bytes(*width)?;
            let mut out = BinaryViewBuilder::with_capacity(len);
            for i in 0..len {
                if nulls.as_ref().is_some_and(|v| !v.is_set(i)) {
                    out.append_null();
                } else {
                    let start = i * width;
                    let bytes = &data[start..start + width];
                    out.try_append(bytes).map_err(IoError::from_vector)?;
                }
            }
            out.finish()
        }
        ImportedColKind::Float16 => {
            let raw = array.values::<u16>()?;
            let values = raw
                .iter()
                .map(|&bits| {
                    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
                    let exponent = (bits >> 10) & 31;
                    let fraction = f32::from(bits & 1023);
                    sign * match exponent {
                        0 => fraction * 2f32.powi(-24),
                        31 if fraction == 0.0 => f32::INFINITY,
                        31 => f32::NAN,
                        e => (1.0 + fraction / 1024.0) * 2f32.powi(i32::from(e) - 15),
                    }
                })
                .collect::<Vec<_>>();
            FlatVector::Float32 {
                values: AlignedBuffer::from_slice(&values),
                nulls,
            }
        }
        ImportedColKind::Date64 => {
            let raw = array.values::<i64>()?;
            let values = raw
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                        Ok(0)
                    } else {
                        i32::try_from(v.div_euclid(86_400_000))
                            .map_err(|_| IoError::overflow("Arrow date exceeds date range"))
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            FlatVector::Date32 {
                values: AlignedBuffer::from_slice(&values),
                nulls,
            }
        }
        ImportedColKind::Ticks { narrow, scale, div } => {
            let raw = if *narrow {
                let ticks = array.values::<i32>()?;
                std::borrow::Cow::Owned(ticks.iter().map(|&n| i64::from(n)).collect::<Vec<_>>())
            } else {
                array.values::<i64>()?
            };
            let scaled = raw
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    if nulls.as_ref().is_some_and(|b| !b.is_set(i)) {
                        Ok(0)
                    } else {
                        v.checked_mul(*scale)
                            .map(|n| n.div_euclid(*div))
                            .ok_or_else(|| {
                                IoError::overflow("Arrow time exceeds microsecond range")
                            })
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            FlatVector::Int64 {
                values: AlignedBuffer::from_slice(&scaled),
                nulls,
            }
        }
        ImportedColKind::Int32 => direct_prim!(i32, Int32),
        ImportedColKind::Int8 => direct_prim!(i8, Int8),
        ImportedColKind::Int16 => direct_prim!(i16, Int16),
        ImportedColKind::UInt8 => direct_prim!(u8, UInt8),
        ImportedColKind::UInt16 => direct_prim!(u16, UInt16),
        ImportedColKind::UInt32 => direct_prim!(u32, UInt32),
        ImportedColKind::UInt64 => direct_prim!(u64, UInt64),
        ImportedColKind::Int64 => direct_prim!(i64, Int64),
        ImportedColKind::Float32 => direct_prim!(f32, Float32),
        ImportedColKind::Float64 => direct_prim!(f64, Float64),
        ImportedColKind::Date32 => direct_prim!(i32, Date32),
        ImportedColKind::Timestamp {
            unit_scale_to_micros,
            div,
        } => {
            let raw = array.values::<i64>()?;
            let values = if *unit_scale_to_micros == 1 && *div == 1 {
                AlignedBuffer::from_slice(&raw)
            } else {
                let scaled: Vec<i64> = raw
                    .iter()
                    .enumerate()
                    .map(|(row, &v)| {
                        if nulls.as_ref().is_some_and(|valid| !valid.is_set(row)) {
                            return Ok(0);
                        }
                        v.checked_mul(*unit_scale_to_micros)
                            .map(|ticks| ticks.div_euclid(*div))
                            .ok_or_else(|| {
                                IoError::overflow("Arrow timestamp exceeds microsecond range")
                            })
                    })
                    .collect::<Result<_, _>>()?;
                AlignedBuffer::from_slice(&scaled)
            };
            FlatVector::TimestampMicros { values, nulls }
        }
        ImportedColKind::Decimal128 { precision, scale } => {
            let values = array.values::<i128>()?;
            let limit = 10i128.pow(u32::from(*precision));
            if values.iter().enumerate().any(|(row, &value)| {
                nulls.as_ref().is_none_or(|valid| valid.is_set(row))
                    && (value <= -limit || value >= limit)
            }) {
                exn::bail!(IoError::overflow(
                    "Arrow Decimal128 value exceeds its declared precision"
                ));
            }
            FlatVector::Decimal128 {
                values: AlignedBuffer::from_slice(&values),
                precision: *precision,
                scale: *scale,
                nulls,
            }
        }
        ImportedColKind::Utf8
        | ImportedColKind::VariantJsonUtf8
        | ImportedColKind::VariantBin
        | ImportedColKind::Binary => import_arrow_bytes::<i32>(array, nulls.as_ref(), kind)?,
        ImportedColKind::LargeUtf8
        | ImportedColKind::VariantJsonLargeUtf8
        | ImportedColKind::VariantBinLarge
        | ImportedColKind::LargeBinary => import_arrow_bytes::<i64>(array, nulls.as_ref(), kind)?,
        ImportedColKind::Null => unreachable!("handled above"),
    };
    Ok(Vector::Flat(flat))
}

/// Imports a single Apache Arrow C `(ArrowSchema, ArrowArray)` struct pair into a Goose
/// [`RowVector`].
///
/// # Safety
/// The caller guarantees only what the descriptors cannot express themselves:
/// - every non-null `format` and `name` is a NUL-terminated string, and non-null `metadata` follows
///   the interface's encoding up to its pair count or first negative length;
/// - a non-null `children` or `buffers` array holds at least `n_children` or `n_buffers` readable
///   pointers when that count is positive, and every non-null child or dictionary pointer refers to
///   a descriptor that meets these same requirements;
/// - every non-null buffer covers the elements implied by its array's own `offset + length` for the
///   layout its format declares: validity and boolean bits, fixed-width values, one extra offset
///   for variable-width and list layouts, and 16-byte views;
/// - variable-width offsets do not exceed their data buffer, and each declared byte view buffer
///   size does not exceed that buffer.
///
/// Everything else is validated, and a violation returns an error before any out-of-bounds read:
/// - negative or overflowing lengths, offsets, and counts, and `null_count` outside `-1..=length`;
/// - fewer buffers or children than the layout needs, and null required buffers, children, or
///   dictionaries;
/// - negative or decreasing offsets, and nested offsets beyond a child's length;
/// - view lengths, buffer indexes, and extents outside the declared buffers, and dictionary indexes
///   outside the dictionary;
/// - unknown or malformed format strings, invalid UTF-8 names and text, and negative metadata
///   lengths.
pub unsafe fn import_arrow_batch(
    schema: &ArrowSchema,
    array: &ArrowArray,
) -> exn::Result<RowVector, IoError> {
    // SAFETY: Caller guarantees both descriptor trees and backing buffers remain live for this
    // call.
    let (schema_view, array_view) = unsafe { borrow_schema_and_array(schema, array)? };
    let (goose_schema, kinds) = import_arrow_schema_internal(schema_view, false)?;
    import_arrow_array_with_schema(&goose_schema, &kinds, array_view)
}

/// One statement-local Arrow table with its independently owned batches.
pub struct ArrowTableArgument {
    pub name: String,
    pub schema: Schema,
    pub batches: Vec<RowVector>,
}

/// Borrows a single valid struct row of named scalar SQL parameters.
///
/// # Safety
/// Both descriptors and their buffers must be live Arrow C Data Interface values.
pub unsafe fn import_arrow_parameter_row(
    schema: &ArrowSchema,
    row: &ArrowArray,
) -> exn::Result<RowVector, IoError> {
    if row.length != 1
        || !matches!(row.null_count, -1 | 0)
        || row.n_buffers != 1
        || !row.dictionary.is_null()
        || !schema.dictionary.is_null()
    {
        exn::bail!(IoError::invalid_sql(
            "Expected one non-null Arrow parameter struct row"
        ));
    }
    if !(0..isize::MAX as i64).contains(&row.offset) {
        exn::bail!(IoError::invalid_sql("Invalid Arrow parameter offset"));
    }
    // SAFETY: Caller supplies live borrowed parameter schema and 1-row struct array descriptors.
    let (schema_view, row_res) =
        unsafe { (ArrowSchemaView::new(schema)?, ArrowArrayView::new(row)) };
    let (schema, kinds) = import_arrow_schema_internal(schema_view, true)?;
    if usize::try_from(row.n_children).ok() != Some(kinds.len())
        || (!kinds.is_empty() && row.children.is_null())
    {
        exn::bail!(IoError::invalid_sql("Arrow parameter field count mismatch"));
    }
    let row = row_res?;
    let validity = row.bitmap(0)?;
    if validity.is_none() && row.null_count() == -1 {
        exn::bail!(IoError::invalid_sql(
            "Missing Arrow parameter validity bitmap"
        ));
    }
    if validity.is_some_and(|bits| !bits.is_set(0)) {
        exn::bail!(IoError::invalid_sql("Arrow parameter struct row is null"));
    }
    for (child, kind) in row.children().zip(kinds.iter()) {
        let child =
            child.map_err(|_| IoError::invalid_sql("Invalid Arrow parameter field layout"))?;
        let buffers = match kind {
            ImportedColKind::Null => 0,
            ImportedColKind::Utf8
            | ImportedColKind::LargeUtf8
            | ImportedColKind::Binary
            | ImportedColKind::LargeBinary
            | ImportedColKind::VariantJsonUtf8
            | ImportedColKind::VariantJsonLargeUtf8 => 3,
            _ => 2,
        };
        if child.has_dictionary()
            || child.children().len() != 0
            || if matches!(kind, ImportedColKind::View { .. }) {
                child.n_buffers() < 2
            } else {
                child.n_buffers() != buffers
            }
        {
            exn::bail!(IoError::invalid_sql("Invalid Arrow parameter field layout"));
        }
        if buffers > 0 && child.null_count() > 0 && !child.has_validity()? {
            exn::bail!(IoError::invalid_sql(
                "Missing Arrow parameter validity bitmap"
            ));
        }
    }
    import_arrow_array_with_schema(&schema, &kinds, row)
}

fn import_arrow_array_with_schema(
    schema: &Schema,
    kinds: &[ImportedColKind],
    array: ArrowArrayView<'_>,
) -> exn::Result<RowVector, IoError> {
    let num_rows = array.len();
    let start = array.offset();
    let parent_valid = array.validity()?;
    let children = array.children();
    if children.len() != kinds.len() {
        exn::bail!(IoError::data_corruption(format!(
            "ArrowArray child count {} does not match schema field count {}",
            children.len(),
            kinds.len()
        )));
    }
    let mut columns = Vec::with_capacity(kinds.len());
    for (child, kind) in children.zip(kinds) {
        columns.push(import_arrow_column(
            child?,
            kind,
            start,
            num_rows,
            parent_valid.as_ref(),
        )?);
    }
    let mut schema = schema.clone();
    if parent_valid.is_some() {
        for field in &mut schema.fields {
            field.nullable = true;
        }
    }
    RowVector::new_with_rows(Arc::new(schema), columns, num_rows).map_err(IoError::from_vector)
}

/// Consumes an external Apache Arrow C [`ArrowArrayStream`], returning the decoded Goose
/// [`Schema`] and [`RowVector`] batches.
///
/// Ownership of `stream` is transferred to this function; its `release` callback is always
/// invoked before returning (even on error).
///
/// # Safety
/// `stream` must be a valid, non-null pointer to an initialized [`ArrowArrayStream`].
pub unsafe fn import_arrow_stream(
    stream: *mut ArrowArrayStream,
) -> exn::Result<(Schema, Vec<RowVector>), IoError> {
    // SAFETY: The caller transfers ownership under the C Stream contract.
    unsafe { import_arrow_stream_checked(stream, |_| Ok(())) }
}

pub(crate) fn budget_exceeded(needed: usize, limit: usize) -> exn::Exn<IoError> {
    IoError::new(
        goose_ir::ErrorCode::MemoryLimitExceeded,
        format!(
            "Arrow C Stream batch requires at least {needed} bytes, exceeding remaining memory limit {limit}"
        ),
    )
    .into()
}

/// Tracks cumulative concurrently-live temporary heap memory allocated by the pre-allocation
/// estimator (`RowPayloads::PerRow`, unaligned `Cow::Owned` typed buffers, `bounds` `Vec<usize>`,
/// and `child_visibility` bitmaps) so overlapping scratch allocations never exceed `limit`.
#[derive(Debug)]
pub(crate) struct ScratchBudget {
    live: usize,
    limit: usize,
}

impl ScratchBudget {
    pub(crate) fn new(limit: usize) -> Self {
        Self { live: 0, limit }
    }

    pub(crate) fn limit(&self) -> usize {
        self.limit
    }

    pub(crate) fn try_reserve(&mut self, bytes: usize) -> exn::Result<(), IoError> {
        let next = self
            .live
            .checked_add(bytes)
            .ok_or_else(|| IoError::overflow("Estimator scratch exceeds memory capacity"))?;
        if next > self.limit {
            return Err(budget_exceeded(next, self.limit));
        }
        self.live = next;
        Ok(())
    }

    pub(crate) fn release(&mut self, bytes: usize) {
        self.live = self.live.saturating_sub(bytes);
    }
}

/// Reserves and decodes an array's effective validity bitmap (intersected with `parent_valid`),
/// returning `(effective, owned_scratch_bytes)` where `owned_scratch_bytes` is non-zero ONLY when
/// this call newly allocated the backing bitmap (not when reusing an `Arc` clone of `parent_valid`).
pub(crate) fn reserved_effective_validity(
    array: ArrowArrayView<'_>,
    parent_valid: Option<&Bitmap>,
    scratch: &mut ScratchBudget,
) -> exn::Result<(Option<Bitmap>, usize), IoError> {
    let len = array.len();
    let cand_bytes = if array.has_validity_buffer() {
        MutableBuffer::<u64>::allocation_bytes_for_capacity(len.div_ceil(64))
    } else {
        0
    };
    scratch.try_reserve(cand_bytes)?;
    let child = array.validity()?;
    let child_bytes = if child.is_some() {
        cand_bytes
    } else {
        scratch.release(cand_bytes);
        0
    };
    match (child, parent_valid) {
        (Some(c), Some(p)) => {
            // `bitwise_and` allocates a new bitmap while `c` is still alive.
            scratch.try_reserve(cand_bytes)?;
            let merged = c.bitwise_and(p);
            drop(c);
            scratch.release(child_bytes);
            Ok((Some(merged), cand_bytes))
        }
        (None, Some(p)) => Ok((Some(p.clone()), 0)),
        (c, None) => Ok((c, child_bytes)),
    }
}

fn dict_produces_dictionary(
    array: ArrowArrayView<'_>,
    kind: &ImportedColKind,
) -> exn::Result<bool, IoError> {
    let ImportedColKind::Dictionary { values, .. } = kind else {
        return Ok(false);
    };
    let inner = array.dictionary()?;
    if inner.len() == 0 {
        return Ok(false);
    }
    match values.as_ref() {
        ImportedColKind::Null => Ok(false),
        ImportedColKind::Dictionary { .. } => dict_produces_dictionary(inner, values),
        _ => Ok(true),
    }
}

fn dict_chain_has_validity(
    array: ArrowArrayView<'_>,
    kind: &ImportedColKind,
) -> exn::Result<bool, IoError> {
    if array.has_validity_buffer() {
        return Ok(true);
    }
    if let ImportedColKind::Dictionary { values, .. } = kind
        && matches!(values.as_ref(), ImportedColKind::Dictionary { .. })
    {
        return dict_chain_has_validity(array.dictionary()?, values);
    }
    Ok(false)
}

/// Estimates the peak materialized bytes of one Arrow C Data Interface column BEFORE allocating.
pub(crate) fn estimate_arrow_column_bytes(
    array: ArrowArrayView<'_>,
    kind: &ImportedColKind,
    parent_valid: Option<&Bitmap>,
    scratch: &mut ScratchBudget,
) -> exn::Result<usize, IoError> {
    let len = array.len();
    if matches!(kind, ImportedColKind::Null) {
        return Ok(0);
    }
    if let ImportedColKind::Nested(layout) = kind {
        return layout.estimate_bytes(array, parent_valid, scratch);
    }
    let (effective, eff_bytes) = reserved_effective_validity(array, parent_valid, scratch)?;
    let allocates_own_null_buf = matches!(
        kind,
        ImportedColKind::Utf8
            | ImportedColKind::Binary
            | ImportedColKind::LargeUtf8
            | ImportedColKind::LargeBinary
            | ImportedColKind::FixedBinary(_)
            | ImportedColKind::VariantBin
            | ImportedColKind::VariantBinLarge
            | ImportedColKind::VariantJsonUtf8
            | ImportedColKind::VariantJsonLargeUtf8
            | ImportedColKind::View { variant: true, .. }
    );
    let nested_dict_allocates_nulls = match kind {
        ImportedColKind::Dictionary { values, .. }
            if matches!(values.as_ref(), ImportedColKind::Dictionary { .. }) =>
        {
            let inner = array.dictionary()?;
            dict_produces_dictionary(inner, values)?
                && (effective.is_some() || dict_chain_has_validity(inner, values)?)
        }
        _ => false,
    };
    // When `eff_bytes == 0` and the column shares `parent_valid` via `Arc::clone`, the root
    // validity bitmap is already charged once in `check_batch_budget`. Nested `Dictionary`
    // composition (`Vector::from_dictionary`) allocates an independent `out_nulls` bitmap
    // whenever either the outer or inner dictionary carries nulls.
    let null_bytes = if allocates_own_null_buf || eff_bytes > 0 || nested_dict_allocates_nulls {
        MutableBuffer::<u64>::allocation_bytes_for_capacity(len.div_ceil(64))
    } else {
        0
    };
    let col_bytes = match kind {
        ImportedColKind::Dictionary { index, values } => {
            let dict = array.dictionary()?;
            let idx_w = match index.as_ref() {
                ImportedColKind::Int8 | ImportedColKind::UInt8 => 1usize,
                ImportedColKind::Int16 | ImportedColKind::UInt16 => 2,
                ImportedColKind::Int32 | ImportedColKind::UInt32 => 4,
                _ => 8,
            };
            let idx_bytes = MutableBuffer::<u8>::allocation_bytes_for_capacity(
                len.saturating_mul(idx_w.max(size_of::<u32>())),
            );
            let dict_bytes = estimate_arrow_column_bytes(dict, values, None, scratch)?;
            idx_bytes.saturating_add(dict_bytes)
        }
        ImportedColKind::View { binary, variant } => super::import_bytes::estimate_arrow_views(
            array,
            effective.as_ref(),
            *binary,
            *variant,
            scratch,
        )?,
        ImportedColKind::Utf8
        | ImportedColKind::VariantJsonUtf8
        | ImportedColKind::VariantBin
        | ImportedColKind::Binary => super::import_bytes::estimate_arrow_bytes::<i32>(
            array,
            effective.as_ref(),
            kind,
            scratch,
        )?,
        ImportedColKind::LargeUtf8
        | ImportedColKind::VariantJsonLargeUtf8
        | ImportedColKind::VariantBinLarge
        | ImportedColKind::LargeBinary => super::import_bytes::estimate_arrow_bytes::<i64>(
            array,
            effective.as_ref(),
            kind,
            scratch,
        )?,
        ImportedColKind::FixedBinary(w) => {
            let desc =
                MutableBuffer::<goose_vector::StringView>::allocation_bytes_for_capacity(len);
            let data = len.saturating_mul(*w);
            desc.saturating_add(data)
                .saturating_add(MutableBuffer::<u8>::allocation_bytes_for_capacity(data))
        }
        ImportedColKind::Boolean => {
            MutableBuffer::<u64>::allocation_bytes_for_capacity(len.div_ceil(64))
        }
        ImportedColKind::Nested(_) | ImportedColKind::Null => unreachable!(),
        _ => MutableBuffer::<u8>::allocation_bytes_for_capacity(
            len.saturating_mul(kind.data_type().nominal_byte_width()),
        ),
    };
    drop(effective);
    scratch.release(eff_bytes);
    Ok(col_bytes.saturating_add(null_bytes))
}

/// Estimates temporary column bytes and exact per-row encoded Variant payload sizes for a child
/// column inside a nested Arrow layout (Struct / List / Map) in a single O(nodes) pass.
pub(crate) fn estimate_nested_child(
    array: ArrowArrayView<'_>,
    kind: &ImportedColKind,
    parent_valid: Option<&Bitmap>,
    for_map_key: bool,
    scratch: &mut ScratchBudget,
) -> exn::Result<super::import_nested::NestedEstimate, IoError> {
    use super::import_nested::NestedEstimate;
    use super::import_nested::RowPayloads;
    let limit = scratch.limit();
    let len = array.len();
    if matches!(kind, ImportedColKind::Null) {
        return Ok(NestedEstimate {
            row_payloads: RowPayloads::Zero,
            retained_bytes: 0,
            peak_bytes: 0,
        });
    }
    if let ImportedColKind::Nested(layout) = kind {
        return layout.estimate_nested(array, parent_valid, scratch);
    }
    let (effective, eff_bytes) = reserved_effective_validity(array, parent_valid, scratch)?;
    let needs_null_buf = effective.is_some()
        || matches!(
            kind,
            ImportedColKind::Utf8
                | ImportedColKind::Binary
                | ImportedColKind::LargeUtf8
                | ImportedColKind::LargeBinary
                | ImportedColKind::FixedBinary(_)
                | ImportedColKind::VariantBin
                | ImportedColKind::VariantBinLarge
                | ImportedColKind::VariantJsonUtf8
                | ImportedColKind::VariantJsonLargeUtf8
                | ImportedColKind::View { variant: true, .. }
        );
    let null_bytes = if needs_null_buf {
        MutableBuffer::<u64>::allocation_bytes_for_capacity(len.div_ceil(64))
    } else {
        0
    };
    let all_null = effective
        .as_ref()
        .is_some_and(|b| (0..len).all(|i| !b.is_set(i)));

    match kind {
        ImportedColKind::Dictionary { index, values } => estimate_dictionary_nested(
            array,
            effective,
            eff_bytes,
            index,
            values,
            for_map_key,
            scratch,
        ),
        ImportedColKind::View { binary, variant } => {
            let desc_floor = if *variant {
                MutableBuffer::<goose_vector::VariantSlice>::allocation_bytes_for_capacity(len)
            } else {
                MutableBuffer::<goose_vector::StringView>::allocation_bytes_for_capacity(len)
            };
            if desc_floor.saturating_add(null_bytes) > limit {
                return Err(budget_exceeded(
                    desc_floor.saturating_add(null_bytes),
                    limit,
                ));
            }
            let (col_bytes, rows) = super::import_bytes::estimate_arrow_views_detail(
                array,
                effective.as_ref(),
                *binary,
                *variant,
                !all_null && len > 0,
                scratch,
            )?;
            drop(effective);
            scratch.release(eff_bytes);
            let total = col_bytes.saturating_add(null_bytes);
            if total > limit {
                return Err(budget_exceeded(total, limit));
            }
            let row_payloads = if rows.is_empty() {
                RowPayloads::Zero
            } else {
                RowPayloads::PerRow(rows)
            };
            Ok(NestedEstimate {
                row_payloads,
                retained_bytes: total,
                peak_bytes: total,
            })
        }
        ImportedColKind::Utf8
        | ImportedColKind::VariantJsonUtf8
        | ImportedColKind::VariantBin
        | ImportedColKind::Binary => {
            let desc_floor = match kind {
                ImportedColKind::VariantBin | ImportedColKind::VariantJsonUtf8 => {
                    MutableBuffer::<goose_vector::VariantSlice>::allocation_bytes_for_capacity(len)
                }
                _ => MutableBuffer::<goose_vector::StringView>::allocation_bytes_for_capacity(len),
            };
            if desc_floor.saturating_add(null_bytes) > limit {
                return Err(budget_exceeded(
                    desc_floor.saturating_add(null_bytes),
                    limit,
                ));
            }
            let (col_bytes, rows) = super::import_bytes::estimate_arrow_bytes_detail::<i32>(
                array,
                effective.as_ref(),
                kind,
                !all_null && len > 0,
                scratch,
            )?;
            drop(effective);
            scratch.release(eff_bytes);
            let total = col_bytes.saturating_add(null_bytes);
            if total > limit {
                return Err(budget_exceeded(total, limit));
            }
            let row_payloads = if rows.is_empty() {
                RowPayloads::Zero
            } else {
                RowPayloads::PerRow(rows)
            };
            Ok(NestedEstimate {
                row_payloads,
                retained_bytes: total,
                peak_bytes: total,
            })
        }
        ImportedColKind::LargeUtf8
        | ImportedColKind::VariantJsonLargeUtf8
        | ImportedColKind::VariantBinLarge
        | ImportedColKind::LargeBinary => {
            let desc_floor = match kind {
                ImportedColKind::VariantBinLarge | ImportedColKind::VariantJsonLargeUtf8 => {
                    MutableBuffer::<goose_vector::VariantSlice>::allocation_bytes_for_capacity(len)
                }
                _ => MutableBuffer::<goose_vector::StringView>::allocation_bytes_for_capacity(len),
            };
            if desc_floor.saturating_add(null_bytes) > limit {
                return Err(budget_exceeded(
                    desc_floor.saturating_add(null_bytes),
                    limit,
                ));
            }
            let (col_bytes, rows) = super::import_bytes::estimate_arrow_bytes_detail::<i64>(
                array,
                effective.as_ref(),
                kind,
                !all_null && len > 0,
                scratch,
            )?;
            drop(effective);
            scratch.release(eff_bytes);
            let total = col_bytes.saturating_add(null_bytes);
            if total > limit {
                return Err(budget_exceeded(total, limit));
            }
            let row_payloads = if rows.is_empty() {
                RowPayloads::Zero
            } else {
                RowPayloads::PerRow(rows)
            };
            Ok(NestedEstimate {
                row_payloads,
                retained_bytes: total,
                peak_bytes: total,
            })
        }
        ImportedColKind::FixedBinary(w) => {
            let desc =
                MutableBuffer::<goose_vector::StringView>::allocation_bytes_for_capacity(len);
            let data = len.saturating_mul(*w);
            let col_bytes = desc
                .saturating_add(data)
                .saturating_add(MutableBuffer::<u8>::allocation_bytes_for_capacity(data))
                .saturating_add(null_bytes);
            if col_bytes > limit {
                return Err(budget_exceeded(col_bytes, limit));
            }
            let per_row = w.saturating_add(4);
            let row_payloads =
                fixed_row_payloads(len, effective, eff_bytes, all_null, per_row, scratch);
            Ok(NestedEstimate {
                row_payloads,
                retained_bytes: col_bytes,
                peak_bytes: col_bytes,
            })
        }
        ImportedColKind::Decimal128 { .. } => {
            let col_bytes = MutableBuffer::<u8>::allocation_bytes_for_capacity(
                len.saturating_mul(kind.data_type().nominal_byte_width()),
            )
            .saturating_add(null_bytes);
            if col_bytes > limit {
                return Err(budget_exceeded(col_bytes, limit));
            }
            let row_payloads = fixed_row_payloads(len, effective, eff_bytes, all_null, 16, scratch);
            Ok(NestedEstimate {
                row_payloads,
                retained_bytes: col_bytes,
                peak_bytes: col_bytes,
            })
        }
        _ => {
            let col_bytes = if matches!(kind, ImportedColKind::Boolean) {
                MutableBuffer::<u64>::allocation_bytes_for_capacity(len.div_ceil(64))
            } else {
                MutableBuffer::<u8>::allocation_bytes_for_capacity(
                    len.saturating_mul(kind.data_type().nominal_byte_width()),
                )
            }
            .saturating_add(null_bytes);
            if col_bytes > limit {
                return Err(budget_exceeded(col_bytes, limit));
            }
            let row_payloads = if all_null || len == 0 {
                drop(effective);
                scratch.release(eff_bytes);
                RowPayloads::Zero
            } else if for_map_key {
                let payloads =
                    estimate_int_map_key_payloads(array, effective.as_ref(), kind, scratch)?;
                drop(effective);
                scratch.release(eff_bytes);
                payloads
            } else {
                fixed_row_payloads(len, effective, eff_bytes, false, 9, scratch)
            };
            Ok(NestedEstimate {
                row_payloads,
                retained_bytes: col_bytes,
                peak_bytes: col_bytes,
            })
        }
    }
}

fn fixed_row_payloads(
    len: usize,
    effective: Option<Bitmap>,
    eff_bytes: usize,
    all_null: bool,
    per_row: usize,
    scratch: &mut ScratchBudget,
) -> super::import_nested::RowPayloads {
    use super::import_nested::RowPayloads;
    if len == 0 || all_null {
        drop(effective);
        scratch.release(eff_bytes);
        return RowPayloads::Zero;
    }
    match effective {
        None => {
            scratch.release(eff_bytes);
            RowPayloads::Uniform(per_row)
        }
        Some(valid) => RowPayloads::FixedNullable {
            per_row,
            valid,
            scratch_bytes: eff_bytes,
        },
    }
}

#[inline]
fn uint_decimal_len(v: u64) -> usize {
    if v == 0 { 1 } else { v.ilog10() as usize + 1 }
}

#[inline]
fn int_decimal_len(v: i64) -> usize {
    if v < 0 {
        1 + uint_decimal_len(v.unsigned_abs())
    } else {
        uint_decimal_len(v as u64)
    }
}

/// Computes exact Variant string-encoded per-row sizes (`4 + formatted_len`) for an integer Map
/// key array in a single linear pass (charging both any unaligned `Cow::Owned` decode copy and the
/// returned `PerRow` vector against `scratch`).
fn estimate_int_map_key_payloads(
    array: ArrowArrayView<'_>,
    nulls: Option<&Bitmap>,
    kind: &ImportedColKind,
    scratch: &mut ScratchBudget,
) -> exn::Result<super::import_nested::RowPayloads, IoError> {
    use super::import_nested::RowPayloads;
    let len = array.len();
    macro_rules! map_signed {
        ($ty:ty) => {{
            let copy_bytes = array.unaligned_copy_bytes::<$ty>(len)?;
            scratch.try_reserve(copy_bytes)?;
            let vals = array.values::<$ty>()?;
            scratch.try_reserve(len.saturating_mul(size_of::<usize>()))?;
            let out = RowPayloads::PerRow(
                vals.iter()
                    .enumerate()
                    .map(|(row, &v)| {
                        if nulls.is_some_and(|b| !b.is_set(row)) {
                            0
                        } else {
                            4 + int_decimal_len(i64::from(v))
                        }
                    })
                    .collect(),
            );
            drop(vals);
            scratch.release(copy_bytes);
            out
        }};
    }
    macro_rules! map_unsigned {
        ($ty:ty) => {{
            let copy_bytes = array.unaligned_copy_bytes::<$ty>(len)?;
            scratch.try_reserve(copy_bytes)?;
            let vals = array.values::<$ty>()?;
            scratch.try_reserve(len.saturating_mul(size_of::<usize>()))?;
            let out = RowPayloads::PerRow(
                vals.iter()
                    .enumerate()
                    .map(|(row, &v)| {
                        if nulls.is_some_and(|b| !b.is_set(row)) {
                            0
                        } else {
                            4 + uint_decimal_len(u64::from(v))
                        }
                    })
                    .collect(),
            );
            drop(vals);
            scratch.release(copy_bytes);
            out
        }};
    }
    Ok(match kind {
        ImportedColKind::Int8 => map_signed!(i8),
        ImportedColKind::Int16 => map_signed!(i16),
        ImportedColKind::Int32 => map_signed!(i32),
        ImportedColKind::Int64 => map_signed!(i64),
        ImportedColKind::UInt8 => map_unsigned!(u8),
        ImportedColKind::UInt16 => map_unsigned!(u16),
        ImportedColKind::UInt32 => map_unsigned!(u32),
        ImportedColKind::UInt64 => map_unsigned!(u64),
        _ => fixed_row_payloads(len, nulls.cloned(), 0, false, 24, scratch),
    })
}

/// Single-pass exact estimation for a `Dictionary` child inside a nested layout: visits `dict`
/// EXACTLY ONCE to get both its storage cost and exact per-entry Variant payload, then maps each
/// visible index to its dictionary entry's payload in O(len) while charging all simultaneously
/// live temporary buffers against `scratch`.
fn estimate_dictionary_nested(
    array: ArrowArrayView<'_>,
    nulls: Option<Bitmap>,
    nulls_bytes: usize,
    index: &ImportedColKind,
    values: &ImportedColKind,
    for_map_key: bool,
    scratch: &mut ScratchBudget,
) -> exn::Result<super::import_nested::NestedEstimate, IoError> {
    use super::import_nested::NestedEstimate;
    use super::import_nested::RowPayloads;
    let limit = scratch.limit();
    let len = array.len();
    let idx_w = match index {
        ImportedColKind::Int8 | ImportedColKind::UInt8 => 1usize,
        ImportedColKind::Int16 | ImportedColKind::UInt16 => 2,
        ImportedColKind::Int32 | ImportedColKind::UInt32 => 4,
        _ => 8,
    };
    let idx_bytes = MutableBuffer::<u8>::allocation_bytes_for_capacity(
        len.saturating_mul(idx_w.max(size_of::<u32>())),
    );
    let null_bytes = if nulls.is_some() {
        MutableBuffer::<u64>::allocation_bytes_for_capacity(len.div_ceil(64))
    } else {
        0
    };
    let own_overhead = idx_bytes.saturating_add(null_bytes);
    if own_overhead > limit {
        return Err(budget_exceeded(own_overhead, limit));
    }

    let dict = array.dictionary()?;
    let dict_len = dict.len();
    let overflow = || IoError::overflow("Nested Arrow dictionary exceeds memory capacity");

    // Visit the dictionary values subtree EXACTLY ONCE (with `parent_valid = None`, matching
    // `import_arrow_column(dictionary, values, 0, count, None)`).
    let dict_est = estimate_nested_child(dict, values, None, for_map_key, scratch)?;
    let dict_scratch = dict_est.row_payloads.scratch_bytes();
    let retained_bytes = own_overhead
        .checked_add(dict_est.retained_bytes)
        .ok_or_else(overflow)?;
    let peak_bytes = own_overhead
        .checked_add(dict_est.peak_bytes)
        .ok_or_else(overflow)?;
    if peak_bytes > limit {
        return Err(budget_exceeded(peak_bytes, limit));
    }

    let all_null = nulls
        .as_ref()
        .is_some_and(|b| (0..len).all(|i| !b.is_set(i)));
    if len == 0 || dict_len == 0 || all_null || matches!(dict_est.row_payloads, RowPayloads::Zero) {
        drop(dict_est);
        drop(nulls);
        scratch.release(dict_scratch.saturating_add(nulls_bytes));
        return Ok(NestedEstimate {
            row_payloads: RowPayloads::Zero,
            retained_bytes,
            peak_bytes,
        });
    }

    // When every dictionary entry has identical payload size, validate codes in-place without
    // allocating a `Vec<usize>` of length `len`.
    if let RowPayloads::Uniform(v) = dict_est.row_payloads {
        macro_rules! validate_codes {
            ($ty:ty) => {{
                let copy_bytes = array.unaligned_copy_bytes::<$ty>(len)?;
                scratch.try_reserve(copy_bytes)?;
                let raw = array.values::<$ty>()?;
                for (row, &code) in raw.iter().enumerate() {
                    if nulls.as_ref().is_some_and(|b| !b.is_set(row)) {
                        continue;
                    }
                    let idx = usize::try_from(code)
                        .map_err(|_| IoError::data_corruption("Negative Arrow dictionary index"))?;
                    if idx >= dict_len {
                        exn::bail!(IoError::data_corruption(
                            "Arrow dictionary index out of bounds"
                        ));
                    }
                }
                drop(raw);
                scratch.release(copy_bytes);
            }};
        }
        match index {
            ImportedColKind::Int8 => validate_codes!(i8),
            ImportedColKind::Int16 => validate_codes!(i16),
            ImportedColKind::Int32 => validate_codes!(i32),
            ImportedColKind::Int64 => validate_codes!(i64),
            ImportedColKind::UInt8 => validate_codes!(u8),
            ImportedColKind::UInt16 => validate_codes!(u16),
            ImportedColKind::UInt32 => validate_codes!(u32),
            ImportedColKind::UInt64 => validate_codes!(u64),
            _ => unreachable!("validated Arrow index type"),
        }
        drop(dict_est);
        scratch.release(dict_scratch);
        return Ok(NestedEstimate {
            row_payloads: fixed_row_payloads(len, nulls, nulls_bytes, false, v, scratch),
            retained_bytes,
            peak_bytes,
        });
    }

    macro_rules! map_codes {
        ($ty:ty) => {{
            let copy_bytes = array.unaligned_copy_bytes::<$ty>(len)?;
            scratch.try_reserve(copy_bytes)?;
            let raw = array.values::<$ty>()?;
            scratch.try_reserve(len.saturating_mul(size_of::<usize>()))?;
            let mut rows = Vec::with_capacity(len);
            for (row, &code) in raw.iter().enumerate() {
                if nulls.as_ref().is_some_and(|b| !b.is_set(row)) {
                    rows.push(0);
                    continue;
                }
                let idx = usize::try_from(code)
                    .map_err(|_| IoError::data_corruption("Negative Arrow dictionary index"))?;
                if idx >= dict_len {
                    exn::bail!(IoError::data_corruption(
                        "Arrow dictionary index out of bounds"
                    ));
                }
                rows.push(dict_est.row_payloads.get(idx));
            }
            drop(raw);
            scratch.release(copy_bytes);
            RowPayloads::PerRow(rows)
        }};
    }

    let row_payloads = match index {
        ImportedColKind::Int8 => map_codes!(i8),
        ImportedColKind::Int16 => map_codes!(i16),
        ImportedColKind::Int32 => map_codes!(i32),
        ImportedColKind::Int64 => map_codes!(i64),
        ImportedColKind::UInt8 => map_codes!(u8),
        ImportedColKind::UInt16 => map_codes!(u16),
        ImportedColKind::UInt32 => map_codes!(u32),
        ImportedColKind::UInt64 => map_codes!(u64),
        _ => unreachable!("validated Arrow index type"),
    };
    drop(dict_est);
    drop(nulls);
    scratch.release(dict_scratch.saturating_add(nulls_bytes));
    Ok(NestedEstimate {
        row_payloads,
        retained_bytes,
        peak_bytes,
    })
}

fn check_batch_budget(
    kinds: &[ImportedColKind],
    array: ArrowArrayView<'_>,
    limit: usize,
) -> exn::Result<(), IoError> {
    let num_rows = array.len();
    let start = array.offset();
    let children = array.children();
    if children.len() != kinds.len() {
        exn::bail!(IoError::data_corruption(format!(
            "ArrowArray child count {} does not match schema field count {}",
            children.len(),
            kinds.len()
        )));
    }
    let mut total = std::mem::size_of::<RowVector>();
    if total > limit {
        return Err(budget_exceeded(total, limit));
    }
    let mut root_scratch = ScratchBudget::new(limit.saturating_sub(total));
    let (parent_valid, root_valid_bytes) =
        reserved_effective_validity(array, None, &mut root_scratch)?;
    // `parent_valid` stays live across all columns during import and is shared via `Arc::clone`
    // with child columns that do not allocate their own validity bitmap, so charge it once here.
    total = total.saturating_add(root_valid_bytes);
    if total > limit {
        return Err(budget_exceeded(total, limit));
    }
    for (child, kind) in children.zip(kinds.iter()) {
        let child = child?.slice(start, num_rows)?;
        let col_limit = limit.saturating_sub(total);
        let mut scratch = ScratchBudget::new(col_limit);
        let col_bytes =
            estimate_arrow_column_bytes(child, kind, parent_valid.as_ref(), &mut scratch)?;
        total = total.saturating_add(col_bytes);
        if total > limit {
            return Err(budget_exceeded(total, limit));
        }
    }
    drop(parent_valid);
    root_scratch.release(root_valid_bytes);
    Ok(())
}

/// Consumes an Arrow C Stream and checks each decoded batch before retaining it.
///
/// # Safety
/// The pointer and its callbacks must satisfy the same contract as [`import_arrow_stream`].
pub unsafe fn import_arrow_stream_checked(
    stream: *mut ArrowArrayStream,
    check: impl FnMut(&RowVector) -> exn::Result<(), IoError>,
) -> exn::Result<(Schema, Vec<RowVector>), IoError> {
    // SAFETY: The caller transfers exclusive ownership of `stream` under the C Stream contract.
    unsafe { import_arrow_stream_with_limit(stream, None, check) }
}

/// Consumes an Arrow C Stream, enforcing `limit` (in bytes) BEFORE allocating each batch and
/// additionally running `check` on every decoded batch before retaining it.
///
/// # Safety
/// The pointer and its callbacks must satisfy the same contract as [`import_arrow_stream`].
pub unsafe fn import_arrow_stream_with_limit(
    stream: *mut ArrowArrayStream,
    limit: Option<usize>,
    mut check: impl FnMut(&RowVector) -> exn::Result<(), IoError>,
) -> exn::Result<(Schema, Vec<RowVector>), IoError> {
    // SAFETY: The caller transfers exclusive ownership of `stream` under the C Stream contract.
    let mut reader = unsafe { ArrowStreamReader::take(stream)? };

    let (mut schema, kinds) = {
        let mut c_schema = ArrowSchema::empty();
        let schema_view = reader.schema(&mut c_schema)?;
        import_arrow_schema_internal(schema_view, false)?
    };

    let mut remaining = limit;
    let mut batches: Vec<RowVector> = Vec::new();
    loop {
        let batch = {
            let mut c_array = ArrowArray::empty();
            let Some(array) = reader.next_batch(&mut c_array)? else {
                break;
            };
            if let Some(rem) = remaining {
                check_batch_budget(&kinds, array, rem)?;
            }
            import_arrow_array_with_schema(&schema, &kinds, array)?
        };
        if batch.schema.as_ref() != &schema {
            // A producer may supply a parent validity bitmap only in a later batch.
            schema = batch.schema.as_ref().clone();
            for previous in &mut batches {
                previous.schema = Arc::clone(&batch.schema);
            }
        }
        check(&batch)?;
        if let Some(rem) = &mut remaining {
            *rem = rem.saturating_sub(batch.approx_memory_bytes());
        }
        batches.push(batch);
    }

    Ok((schema, batches))
}
