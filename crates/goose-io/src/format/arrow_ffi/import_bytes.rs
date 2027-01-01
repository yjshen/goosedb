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

//! Variable-width byte, UTF-8, view, fixed-size binary, and Variant JSON Arrow C imports.

use std::collections::BTreeMap;
use std::collections::btree_map;
use std::sync::Arc;

use goose_ir::VariantBuilder;
use goose_ir::variant::parse_json_into;
use goose_vector::AlignedBuffer;
use goose_vector::BinaryViewBuilder;
use goose_vector::Bitmap;
use goose_vector::FlatVector;
use goose_vector::MutableBuffer;
use goose_vector::StringBuffer;
use goose_vector::StringView;
use goose_vector::VariantVectorBuilder;
use goose_vector::vector::StringViewBuilder;

use crate::IoError;
use crate::arrow_ffi::import_schema::ImportedColKind;
use crate::arrow_ffi::raw::ArrowArrayView;
use crate::arrow_ffi::raw::FfiScalar;

pub(crate) trait ArrowOffset: FfiScalar {
    const LABEL: &'static str;
    fn into_non_neg_usize(self) -> Option<usize>;
}

impl ArrowOffset for i32 {
    const LABEL: &'static str = "Utf8";
    fn into_non_neg_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl ArrowOffset for i64 {
    const LABEL: &'static str = "LargeUtf8";
    fn into_non_neg_usize(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

pub(crate) trait ByteColumnSink {
    fn append_null(&mut self);
    fn append_bytes(&mut self, bytes: &[u8], offset_label: &str) -> exn::Result<(), IoError>;
    fn finish(self) -> FlatVector;
}

impl ByteColumnSink for StringViewBuilder {
    fn append_null(&mut self) {
        self.append_null();
    }

    fn append_bytes(&mut self, bytes: &[u8], offset_label: &str) -> exn::Result<(), IoError> {
        let s = std::str::from_utf8(bytes).map_err(|e| {
            IoError::data_corruption(format!("Invalid UTF-8 in Arrow {offset_label}: {e}"))
        })?;
        self.try_append_str(s).map_err(IoError::from_vector)
    }

    fn finish(self) -> FlatVector {
        self.finish()
    }
}

impl ByteColumnSink for BinaryViewBuilder {
    fn append_null(&mut self) {
        self.append_null();
    }

    fn append_bytes(&mut self, bytes: &[u8], _offset_label: &str) -> exn::Result<(), IoError> {
        self.try_append(bytes).map_err(IoError::from_vector)
    }

    fn finish(self) -> FlatVector {
        self.finish()
    }
}

pub(crate) struct VariantBinSink {
    pub(crate) builder: VariantVectorBuilder,
}

impl ByteColumnSink for VariantBinSink {
    fn append_null(&mut self) {
        self.builder.append_null();
    }

    fn append_bytes(&mut self, bytes: &[u8], _offset_label: &str) -> exn::Result<(), IoError> {
        let vref = goose_ir::variant::VariantRef::from_bytes(bytes).map_err(|e| {
            IoError::data_corruption(format!("Invalid goose.variant_bin payload: {e}"))
        })?;
        vref.validate_deep().map_err(|e| {
            IoError::data_corruption(format!("Invalid goose.variant_bin payload: {e}"))
        })?;
        self.builder
            .try_append_variant_bytes(bytes)
            .map_err(IoError::from_vector)
    }

    fn finish(self) -> FlatVector {
        self.builder.finish()
    }
}

pub(crate) struct VariantJsonSink {
    pub(crate) builder: VariantVectorBuilder,
    pub(crate) scratch: VariantBuilder,
}

impl ByteColumnSink for VariantJsonSink {
    fn append_null(&mut self) {
        self.builder.append_null();
    }

    fn append_bytes(&mut self, bytes: &[u8], _offset_label: &str) -> exn::Result<(), IoError> {
        let s = std::str::from_utf8(bytes).map_err(|e| {
            IoError::data_corruption(format!("Invalid UTF-8 in Variant Arrow column: {e}"))
        })?;
        parse_json_into(s, &mut self.scratch).map_err(|e| {
            IoError::data_corruption(format!("Invalid JSON in goose.variant_json column: {e}"))
        })?;
        self.builder
            .try_append_builder(&mut self.scratch)
            .map_err(IoError::from_vector)
    }

    fn finish(self) -> FlatVector {
        self.builder.finish()
    }
}

/// Copy bytes into the output slabs while the producer owns its variadic buffers.
/// Inline values live in the view descriptor immediately after its length.
struct ViewSlab<'a> {
    bytes: &'a [u8],
    copied: Option<(u32, Option<&'a str>)>,
}

type ImportedViews<T> = (AlignedBuffer<T>, Arc<Vec<StringBuffer>>);

pub(crate) fn import_views<T: Copy + Default + Send + Sync + 'static>(
    array: ArrowArrayView<'_>,
    nulls: Option<&Bitmap>,
    text: bool,
    convert: impl Fn(StringView) -> T,
) -> exn::Result<ImportedViews<T>, IoError> {
    let len = array.len();
    if array.n_buffers() < 2 {
        exn::bail!(IoError::data_corruption(
            "Arrow view requires validity and view buffers"
        ));
    }
    // Buffers are validity, views, `n` variadic data buffers and their sizes. Inline-only
    // producers may omit the empty sizes buffer. Views address data buffers with an `i32`.
    let n = array.n_buffers().saturating_sub(3);
    if n > i32::MAX as usize {
        exn::bail!(IoError::data_corruption("Too many Arrow byte view buffers"));
    }
    if len == 0 {
        array.check_elem_extent(16, 0)?;
        return Ok((MutableBuffer::new().freeze(), Arc::new(Vec::new())));
    }
    let sizes = if n > 0 {
        let bytes = n
            .checked_mul(8)
            .ok_or_else(|| IoError::data_corruption("Invalid Arrow byte view sizes"))?;
        array.byte_buffer(n + 2, bytes)?.as_chunks::<8>().0
    } else {
        &[]
    };
    let views_data = array.fixed_bytes(16)?;
    // The declared buffer count is untrusted, so resolve only the buffers that views reference.
    let mut slabs = BTreeMap::<usize, ViewSlab<'_>>::new();
    let mut buffers = Vec::new();
    let mut views = MutableBuffer::with_capacity(len);
    for (row, view) in views_data.as_chunks::<16>().0.iter().enumerate() {
        if nulls.is_some_and(|valid| !valid.is_set(row)) {
            views.push(T::default());
            continue;
        }
        let words = view.as_chunks::<4>().0;
        let word = |n: usize| {
            usize::try_from(i32::from_ne_bytes(words[n]))
                .map_err(|_| IoError::data_corruption("Negative Arrow byte view extent"))
        };
        let size = word(0)?;
        let value = if size <= StringView::INLINE_MAX {
            let bytes = &view[4..4 + size];
            if text {
                std::str::from_utf8(bytes)
                    .map_err(|_| IoError::data_corruption("Invalid inline Arrow UTF-8 view"))?;
            }
            StringView::new_inline(bytes)
        } else {
            let k = word(2)?;
            if k >= n {
                exn::bail!(IoError::data_corruption("Missing Arrow byte view buffer"));
            }
            let slab = match slabs.entry(k) {
                btree_map::Entry::Occupied(slab) => slab.into_mut(),
                btree_map::Entry::Vacant(slot) => {
                    let len = usize::try_from(i64::from_ne_bytes(sizes[k])).map_err(|_| {
                        IoError::data_corruption("Invalid Arrow byte view buffer size")
                    })?;
                    slot.insert(ViewSlab {
                        bytes: array.byte_buffer(k + 2, len)?,
                        copied: None,
                    })
                }
            };
            let pos = word(3)?;
            let end = pos
                .checked_add(size)
                .filter(|&v| v <= slab.bytes.len())
                .ok_or_else(|| IoError::data_corruption("Arrow byte view exceeds buffer"))?;
            let (id, utf8) = *slab.copied.get_or_insert_with(|| {
                let id = buffers.len() as u32;
                buffers.push(StringBuffer::Aligned(AlignedBuffer::from_slice(slab.bytes)));
                (
                    id,
                    if text {
                        std::str::from_utf8(slab.bytes).ok()
                    } else {
                        None
                    },
                )
            });
            let bytes = &slab.bytes[pos..end];
            if text
                && !utf8.map_or_else(
                    || std::str::from_utf8(bytes).is_ok(),
                    |s| s.is_char_boundary(pos) && s.is_char_boundary(end),
                )
            {
                exn::bail!(IoError::data_corruption(
                    "Invalid out-of-line Arrow UTF-8 view"
                ));
            }
            StringView::try_new_out_of_line(bytes, id, pos as u32).map_err(IoError::from_vector)?
        };
        views.push(convert(value));
    }
    Ok((views.freeze(), Arc::new(buffers)))
}

fn fill_byte_sink<O: ArrowOffset, S: ByteColumnSink>(
    mut sink: S,
    offsets: &[O],
    data: &[u8],
    nulls: Option<&Bitmap>,
) -> exn::Result<FlatVector, IoError> {
    let label = O::LABEL;
    for (i, pair) in offsets.windows(2).enumerate() {
        let bytes = pair[0]
            .into_non_neg_usize()
            .zip(pair[1].into_non_neg_usize())
            .and_then(|(start, end)| data.get(start..end))
            .ok_or_else(|| {
                IoError::data_corruption(format!("Invalid ArrowArray {label} offset range"))
            })?;
        if nulls.is_some_and(|b| !b.is_set(i)) {
            sink.append_null();
        } else {
            sink.append_bytes(bytes, label)?;
        }
    }
    Ok(sink.finish())
}

/// Imports `vz` (`goose.variant_bin`) or `vu` (`goose.variant_json`) views directly from the
/// producer's variadic buffers without copying unreferenced portions of variadic slabs.
pub(crate) fn import_variant_views(
    array: ArrowArrayView<'_>,
    nulls: Option<&Bitmap>,
    binary: bool,
) -> exn::Result<FlatVector, IoError> {
    let len = array.len();
    if array.n_buffers() < 2 {
        exn::bail!(IoError::data_corruption(
            "Arrow view requires validity and view buffers"
        ));
    }
    let n = array.n_buffers().saturating_sub(3);
    if n > i32::MAX as usize {
        exn::bail!(IoError::data_corruption("Too many Arrow byte view buffers"));
    }
    if len == 0 {
        array.check_elem_extent(16, 0)?;
        return Ok(VariantVectorBuilder::with_capacity(0).finish());
    }
    let sizes = if n > 0 {
        let bytes = n
            .checked_mul(8)
            .ok_or_else(|| IoError::data_corruption("Invalid Arrow byte view sizes"))?;
        array.byte_buffer(n + 2, bytes)?.as_chunks::<8>().0
    } else {
        &[]
    };
    let views_data = array.fixed_bytes(16)?;
    let view_chunks = views_data.as_chunks::<16>().0;
    let mut slabs = BTreeMap::<usize, &[u8]>::new();

    // First pass: validate view extents and compute exact selected payload bytes so we reserve
    // only what is referenced (never whole unreferenced slabs).
    let mut selected_bytes = 0usize;
    let mut resolved: Vec<Option<&[u8]>> = Vec::with_capacity(len);
    for (row, view) in view_chunks.iter().enumerate() {
        if nulls.is_some_and(|valid| !valid.is_set(row)) {
            resolved.push(None);
            continue;
        }
        let words = view.as_chunks::<4>().0;
        let word = |idx: usize| {
            usize::try_from(i32::from_ne_bytes(words[idx]))
                .map_err(|_| IoError::data_corruption("Negative Arrow byte view extent"))
        };
        let size = word(0)?;
        let slice = if size <= StringView::INLINE_MAX {
            &view[4..4 + size]
        } else {
            let k = word(2)?;
            if k >= n {
                exn::bail!(IoError::data_corruption("Missing Arrow byte view buffer"));
            }
            let slab_bytes = match slabs.entry(k) {
                btree_map::Entry::Occupied(entry) => *entry.get(),
                btree_map::Entry::Vacant(slot) => {
                    let slab_len = usize::try_from(i64::from_ne_bytes(sizes[k])).map_err(|_| {
                        IoError::data_corruption("Invalid Arrow byte view buffer size")
                    })?;
                    *slot.insert(array.byte_buffer(k + 2, slab_len)?)
                }
            };
            let pos = word(3)?;
            let end = pos
                .checked_add(size)
                .filter(|&v| v <= slab_bytes.len())
                .ok_or_else(|| IoError::data_corruption("Arrow byte view exceeds buffer"))?;
            &slab_bytes[pos..end]
        };
        selected_bytes = selected_bytes
            .checked_add(slice.len())
            .ok_or_else(|| IoError::overflow("Variant view column exceeds memory capacity"))?;
        resolved.push(Some(slice));
    }

    if binary {
        let mut guard = goose_vector::eval_memory::EvalScratchGuard::default();
        let total_needed = len
            .saturating_mul(std::mem::size_of::<goose_vector::VariantSlice>())
            .saturating_add(selected_bytes);
        guard
            .try_reserve_total(total_needed)
            .map_err(IoError::from_vector)?;
        let mut sink = VariantBinSink {
            builder: VariantVectorBuilder::with_capacity_and_bytes(len, selected_bytes),
        };
        for item in resolved {
            match item {
                Some(bytes) => sink.append_bytes(bytes, "VariantBin")?,
                None => sink.append_null(),
            }
        }
        guard.transfer_to_scope();
        Ok(sink.finish())
    } else {
        let mut sink = VariantJsonSink {
            builder: VariantVectorBuilder::with_capacity(len),
            scratch: VariantBuilder::new(),
        };
        for item in resolved {
            match item {
                Some(bytes) => sink.append_bytes(bytes, "Variant")?,
                None => sink.append_null(),
            }
        }
        Ok(sink.finish())
    }
}

/// Conservative upper bound on the capacity reached by a `Vec<u8>` initialized with `init` bytes
/// that grows via `Vec::try_reserve` (`max(2 * cap, required)`). Even after a large jump followed
/// by another doubling, capacity stays bounded by `max(init, 2 * needed)` (for `needed >= 8`).
pub(crate) fn vec_geometric_cap(init: usize, needed: usize) -> exn::Result<usize, IoError> {
    if needed <= init {
        return Ok(init);
    }
    let doubled = needed
        .checked_mul(2)
        .ok_or_else(|| IoError::overflow("Arrow column exceeds memory capacity"))?;
    Ok(init.max(doubled))
}

/// Returns `(col_bytes, row_payloads)` for a variable-width offset-based Arrow column before
/// allocating output buffers. `row_payloads` is only populated when `collect_rows` is true, and
/// any allocated `Vec<usize>` (plus unaligned offset copy) is charged against `scratch`.
pub(crate) fn estimate_arrow_bytes_detail<O: ArrowOffset>(
    array: ArrowArrayView<'_>,
    nulls: Option<&Bitmap>,
    kind: &ImportedColKind,
    collect_rows: bool,
    scratch: &mut super::import::ScratchBudget,
) -> exn::Result<(usize, Vec<usize>), IoError> {
    let len = array.len();
    array.require_buffers(3)?;
    if len == 0 {
        array.check_elem_extent(size_of::<O>(), 1)?;
        return Ok((0, Vec::new()));
    }
    let off_count = len
        .checked_add(1)
        .ok_or_else(|| IoError::data_corruption("Arrow offset count overflow"))?;
    let off_copy = array.unaligned_copy_bytes::<O>(off_count)?;
    scratch.try_reserve(off_copy)?;
    let offsets = array.offsets::<O>()?;
    let end = offsets[len]
        .into_non_neg_usize()
        .ok_or_else(|| IoError::data_corruption("Invalid ArrowArray final offset"))?;
    let data = array.byte_buffer(2, end)?;
    let mut selected = 0usize;
    let mut row_payloads = if collect_rows {
        let vec_bytes = len.saturating_mul(size_of::<usize>());
        scratch.try_reserve(vec_bytes)?;
        Vec::with_capacity(len)
    } else {
        Vec::new()
    };
    let overflow = || IoError::overflow("Arrow column exceeds memory capacity");
    for (i, pair) in offsets.windows(2).enumerate() {
        let (start, stop) = pair[0]
            .into_non_neg_usize()
            .zip(pair[1].into_non_neg_usize())
            .filter(|(s, e)| s <= e && *e <= data.len())
            .ok_or_else(|| {
                IoError::data_corruption(format!("Invalid ArrowArray {} offset range", O::LABEL))
            })?;
        if nulls.is_none_or(|b| b.is_set(i)) {
            let item_len = stop - start;
            selected = selected.checked_add(item_len).ok_or_else(overflow)?;
            if collect_rows {
                let encoded = match kind {
                    ImportedColKind::VariantBin | ImportedColKind::VariantBinLarge => item_len,
                    ImportedColKind::VariantJsonUtf8 | ImportedColKind::VariantJsonLargeUtf8 => {
                        item_len.checked_mul(12).ok_or_else(overflow)?
                    }
                    _ => item_len.checked_add(4).ok_or_else(overflow)?,
                };
                row_payloads.push(encoded);
            }
        } else if collect_rows {
            row_payloads.push(0);
        }
    }
    drop(offsets);
    scratch.release(off_copy);
    let (desc, payload) = match kind {
        ImportedColKind::VariantBin | ImportedColKind::VariantBinLarge => {
            let desc =
                MutableBuffer::<goose_vector::VariantSlice>::allocation_bytes_for_capacity(len);
            let aligned_arena = MutableBuffer::<u8>::allocation_bytes_for_capacity(selected);
            let payload = selected.checked_add(aligned_arena).ok_or_else(overflow)?;
            (desc, payload)
        }
        ImportedColKind::VariantJsonUtf8 | ImportedColKind::VariantJsonLargeUtf8 => {
            let desc =
                MutableBuffer::<goose_vector::VariantSlice>::allocation_bytes_for_capacity(len);
            let payload = estimate_json_variant_arena_peak(len, selected)?;
            (desc, payload)
        }
        _ => {
            let desc = MutableBuffer::<StringView>::allocation_bytes_for_capacity(len);
            let aligned_arena = MutableBuffer::<u8>::allocation_bytes_for_capacity(selected);
            let payload = selected.checked_add(aligned_arena).ok_or_else(overflow)?;
            (desc, payload)
        }
    };
    let col_bytes = desc.checked_add(payload).ok_or_else(overflow)?;
    Ok((col_bytes, row_payloads))
}

fn estimate_json_variant_arena_peak(rows: usize, selected: usize) -> exn::Result<usize, IoError> {
    // Worst-case JSON -> Goose binary Variant expansion is 9x ("0" is 1 B -> 9 B; "{}" is
    // 2 B -> 16 B); 12x is kept as headroom. `VariantVectorBuilder::with_capacity(rows)` starts
    // at `16 * rows` and doubles via `Vec::try_reserve`, living alongside the power-of-2 rounded
    // final aligned arena copy during `finish()`.
    let encoded = selected
        .checked_mul(12)
        .ok_or_else(|| IoError::overflow("Arrow column exceeds memory capacity"))?;
    let builder_bytes = vec_geometric_cap(rows.saturating_mul(16), encoded)?;
    let aligned_arena = MutableBuffer::<u8>::allocation_bytes_for_capacity(encoded);
    Ok(builder_bytes
        .checked_add(aligned_arena)
        .ok_or_else(|| IoError::overflow("Arrow column exceeds memory capacity"))?)
}

/// Estimates the peak materialized payload bytes for a variable-width offset-based Arrow column
/// before allocating output buffers.
pub(crate) fn estimate_arrow_bytes<O: ArrowOffset>(
    array: ArrowArrayView<'_>,
    nulls: Option<&Bitmap>,
    kind: &ImportedColKind,
    scratch: &mut super::import::ScratchBudget,
) -> exn::Result<usize, IoError> {
    Ok(estimate_arrow_bytes_detail::<O>(array, nulls, kind, false, scratch)?.0)
}

/// Returns `(col_bytes, row_payloads)` for a `vu` / `vz` Arrow view column by walking only the
/// 16-byte view descriptors without copying any variadic slabs.
pub(crate) fn estimate_arrow_views_detail(
    array: ArrowArrayView<'_>,
    nulls: Option<&Bitmap>,
    binary: bool,
    variant: bool,
    collect_rows: bool,
    scratch: &mut super::import::ScratchBudget,
) -> exn::Result<(usize, Vec<usize>), IoError> {
    let len = array.len();
    if array.n_buffers() < 2 {
        exn::bail!(IoError::data_corruption(
            "Arrow view requires validity and view buffers"
        ));
    }
    let n = array.n_buffers().saturating_sub(3);
    if n > i32::MAX as usize {
        exn::bail!(IoError::data_corruption("Too many Arrow byte view buffers"));
    }
    if len == 0 {
        array.check_elem_extent(16, 0)?;
        return Ok((0, Vec::new()));
    }
    let sizes = if n > 0 {
        let bytes = n
            .checked_mul(8)
            .ok_or_else(|| IoError::data_corruption("Invalid Arrow byte view sizes"))?;
        array.byte_buffer(n + 2, bytes)?.as_chunks::<8>().0
    } else {
        &[]
    };
    let views_data = array.fixed_bytes(16)?;
    let mut selected = 0usize;
    let mut live_ool_bytes = 0usize;
    let mut seen_slabs = std::collections::BTreeSet::new();
    let mut slab_total = 0usize;
    let mut slab_raw_total = 0usize;
    let mut row_payloads = if collect_rows {
        let vec_bytes = len.saturating_mul(size_of::<usize>());
        scratch.try_reserve(vec_bytes)?;
        Vec::with_capacity(len)
    } else {
        Vec::new()
    };
    let overflow = || IoError::overflow("Arrow view column exceeds memory capacity");
    for (row, view) in views_data.as_chunks::<16>().0.iter().enumerate() {
        if nulls.is_some_and(|valid| !valid.is_set(row)) {
            if collect_rows {
                row_payloads.push(0);
            }
            continue;
        }
        let words = view.as_chunks::<4>().0;
        let size = usize::try_from(i32::from_ne_bytes(words[0]))
            .map_err(|_| IoError::data_corruption("Negative Arrow byte view extent"))?;
        if size > StringView::INLINE_MAX {
            live_ool_bytes = live_ool_bytes.checked_add(size).ok_or_else(overflow)?;
            let k = usize::try_from(i32::from_ne_bytes(words[2]))
                .map_err(|_| IoError::data_corruption("Negative Arrow byte view buffer index"))?;
            if k >= n {
                exn::bail!(IoError::data_corruption("Missing Arrow byte view buffer"));
            }
            let slab_len = usize::try_from(i64::from_ne_bytes(sizes[k]))
                .map_err(|_| IoError::data_corruption("Invalid Arrow byte view buffer size"))?;
            let pos = usize::try_from(i32::from_ne_bytes(words[3]))
                .map_err(|_| IoError::data_corruption("Negative Arrow byte view offset"))?;
            if pos.checked_add(size).is_none_or(|end| end > slab_len) {
                exn::bail!(IoError::data_corruption("Arrow byte view exceeds buffer"));
            }
            if !variant && seen_slabs.insert(k) {
                // `import_views` allocates an independent `AlignedBuffer` per referenced slab, so
                // round each slab individually to its power-of-2 pool class.
                let slab_alloc = MutableBuffer::<u8>::allocation_bytes_for_capacity(slab_len);
                slab_total = slab_total
                    .checked_add(slab_alloc)
                    .ok_or_else(|| IoError::overflow("Arrow view slab exceeds memory capacity"))?;
                slab_raw_total = slab_raw_total
                    .checked_add(slab_len)
                    .ok_or_else(|| IoError::overflow("Arrow view slab exceeds memory capacity"))?;
            }
        }
        selected = selected.checked_add(size).ok_or_else(overflow)?;
        if collect_rows {
            let encoded = if variant && binary {
                size
            } else if variant {
                size.checked_mul(12).ok_or_else(overflow)?
            } else {
                size.checked_add(4).ok_or_else(overflow)?
            };
            row_payloads.push(encoded);
        }
    }
    let (desc, payload) = if variant && binary {
        let desc = MutableBuffer::<goose_vector::VariantSlice>::allocation_bytes_for_capacity(len);
        let aligned_arena = MutableBuffer::<u8>::allocation_bytes_for_capacity(selected);
        let payload = selected.checked_add(aligned_arena).ok_or_else(overflow)?;
        (desc, payload)
    } else if variant {
        let desc = MutableBuffer::<goose_vector::VariantSlice>::allocation_bytes_for_capacity(len);
        let payload = estimate_json_variant_arena_peak(len, selected)?;
        (desc, payload)
    } else {
        let desc = MutableBuffer::<StringView>::allocation_bytes_for_capacity(len);
        // Mirror `FlatVector::repack_sparse_slabs_opt()`'s 64 KiB / <25% utilization trigger:
        // when triggered, the repacked views, slab, and second validity bitmap in `ByteViewBuilder`
        // live simultaneously alongside the originals.
        const SPARSE_REPACK_MIN_BYTES: usize = 64 * 1024;
        let bitmap_bytes = MutableBuffer::<u64>::allocation_bytes_for_capacity(len.div_ceil(64));
        let repack_overlap = if slab_raw_total > SPARSE_REPACK_MIN_BYTES
            && (live_ool_bytes == 0 || live_ool_bytes.saturating_mul(4) < slab_raw_total)
        {
            if live_ool_bytes == 0 {
                let extra_bitmap = if nulls.is_some() { bitmap_bytes } else { 0 };
                desc.checked_add(extra_bitmap)
                    .ok_or_else(|| IoError::overflow("Arrow view repack exceeds memory capacity"))?
            } else {
                // `ByteViewBuilder` unconditionally allocates a validity bitmap even when the
                // input has no NULLs.
                desc.checked_add(MutableBuffer::<u8>::allocation_bytes_for_capacity(
                    live_ool_bytes,
                ))
                .and_then(|n| n.checked_add(bitmap_bytes))
                .ok_or_else(|| IoError::overflow("Arrow view repack exceeds memory capacity"))?
            }
        } else {
            0
        };
        let payload = slab_total
            .checked_add(repack_overlap)
            .ok_or_else(overflow)?;
        (desc, payload)
    };
    let col_bytes = desc.checked_add(payload).ok_or_else(overflow)?;
    Ok((col_bytes, row_payloads))
}

/// Estimates peak materialized bytes for a `vu` / `vz` Arrow view column by walking only the
/// 16-byte view descriptors without copying any variadic slabs.
pub(crate) fn estimate_arrow_views(
    array: ArrowArrayView<'_>,
    nulls: Option<&Bitmap>,
    binary: bool,
    variant: bool,
    scratch: &mut super::import::ScratchBudget,
) -> exn::Result<usize, IoError> {
    Ok(estimate_arrow_views_detail(array, nulls, binary, variant, false, scratch)?.0)
}

pub(crate) fn import_arrow_bytes<O: ArrowOffset>(
    array: ArrowArrayView<'_>,
    nulls: Option<&Bitmap>,
    kind: &ImportedColKind,
) -> exn::Result<FlatVector, IoError> {
    let len = array.len();
    let as_variant_json = matches!(
        kind,
        ImportedColKind::VariantJsonUtf8 | ImportedColKind::VariantJsonLargeUtf8
    );
    let as_variant_bin = matches!(
        kind,
        ImportedColKind::VariantBin | ImportedColKind::VariantBinLarge
    );
    let as_binary = matches!(kind, ImportedColKind::Binary | ImportedColKind::LargeBinary);
    array.require_buffers(3)?;
    if len == 0 {
        array.check_elem_extent(size_of::<O>(), 1)?;
        return Ok(if as_variant_json || as_variant_bin {
            VariantVectorBuilder::with_capacity(0).finish()
        } else if as_binary {
            BinaryViewBuilder::with_capacity(0).finish()
        } else {
            StringViewBuilder::with_capacity(0).finish()
        });
    }
    let offsets = array.offsets::<O>()?;
    let end = offsets[len]
        .into_non_neg_usize()
        .ok_or_else(|| IoError::data_corruption("Invalid ArrowArray final offset"))?;
    let data = array.byte_buffer(2, end)?;
    if as_variant_bin {
        let mut selected_bytes = 0usize;
        for (i, pair) in offsets.windows(2).enumerate() {
            let (start, stop) = pair[0]
                .into_non_neg_usize()
                .zip(pair[1].into_non_neg_usize())
                .filter(|(s, e)| s <= e && *e <= data.len())
                .ok_or_else(|| {
                    IoError::data_corruption(format!(
                        "Invalid ArrowArray {} offset range",
                        O::LABEL
                    ))
                })?;
            if nulls.is_none_or(|b| b.is_set(i)) {
                selected_bytes = selected_bytes.checked_add(stop - start).ok_or_else(|| {
                    IoError::overflow("Variant binary column exceeds memory capacity")
                })?;
            }
        }
        let mut guard = goose_vector::eval_memory::EvalScratchGuard::default();
        let total_needed = len
            .saturating_mul(std::mem::size_of::<goose_vector::VariantSlice>())
            .saturating_add(selected_bytes);
        guard
            .try_reserve_total(total_needed)
            .map_err(IoError::from_vector)?;
        let sink = VariantBinSink {
            builder: VariantVectorBuilder::with_capacity_and_bytes(len, selected_bytes),
        };
        let flat = fill_byte_sink(sink, &offsets, data, nulls)?;
        guard.transfer_to_scope();
        Ok(flat)
    } else if as_variant_json {
        let sink = VariantJsonSink {
            builder: VariantVectorBuilder::with_capacity(len),
            scratch: VariantBuilder::new(),
        };
        fill_byte_sink(sink, &offsets, data, nulls)
    } else if as_binary {
        fill_byte_sink(BinaryViewBuilder::with_capacity(len), &offsets, data, nulls)
    } else {
        fill_byte_sink(StringViewBuilder::with_capacity(len), &offsets, data, nulls)
    }
}
