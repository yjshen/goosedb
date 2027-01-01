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

//! Arrow IPC stream exchange for typed query results.

use std::io::Read;
use std::io::Write;
use std::sync::Arc;

use arrow_array::Array;
use arrow_array::cast::AsArray;
use arrow_buffer::Buffer;
use arrow_ipc::reader::StreamDecoder;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::DataType as A;
use arrow_schema::Schema as ArrowSchema;
use goose_ir::DataType;
use goose_ir::Field;
use goose_ir::Schema;
use goose_vector::RowVector;

use crate::IoError;
use crate::arrow_batch::arrow_field;
use crate::arrow_batch::ipc_array_to_vector;
use crate::arrow_batch::to_record_batch;
use crate::arrow_ffi::ARROW_EXTENSION_NAME_KEY;
use crate::arrow_ffi::VARIANT_EXTENSION_NAME;

const MAX_META: usize = 16 << 20;
const MAX_DATA: usize = i32::MAX as usize;
const MAX_ROWS: i64 = 4_194_304;
const MAX_COLLECT_ROWS: usize = 1 << 27;
const MAX_COLLECT_BATCHES: usize = 65_536;
const COLUMN_OVERHEAD: usize =
    std::mem::size_of::<goose_vector::Vector>() + 3 * std::mem::size_of::<usize>();
const VARIANT_ENTRY_BYTES: usize = std::mem::size_of::<goose_ir::variant::Entry>();
const VARIANT_CONTAINER_TRAILER_BYTES: usize = 8;

fn is_nested_arrow_type(dt: &A) -> bool {
    matches!(
        dt,
        A::List(_) | A::LargeList(_) | A::FixedSizeList(_, _) | A::Struct(_) | A::Map(_, _)
    )
}

fn charge_checked(total: &mut usize, add: usize, budget: usize) -> exn::Result<(), IoError> {
    *total = total
        .checked_add(add)
        .filter(|&next| next <= budget)
        .ok_or_else(|| invalid("materialized batch exceeds byte limit"))?;
    Ok(())
}

fn mul_checked(a: usize, b: usize) -> exn::Result<usize, IoError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("materialized batch exceeds byte limit").into())
}

fn offset_span_i32(offsets: &[i32], start: usize, len: usize) -> exn::Result<usize, IoError> {
    let end_idx = start
        .checked_add(len)
        .ok_or_else(|| invalid("Arrow offset index overflow"))?;
    let lo = usize::try_from(*offsets.get(start).ok_or_else(|| invalid("invalid offset index"))?)
        .map_err(invalid)?;
    let hi = usize::try_from(*offsets.get(end_idx).ok_or_else(|| invalid("invalid offset index"))?)
        .map_err(invalid)?;
    hi.checked_sub(lo)
        .ok_or_else(|| invalid("non-monotonic Arrow offsets").into())
}

fn offset_span_i64(offsets: &[i64], start: usize, len: usize) -> exn::Result<usize, IoError> {
    let end_idx = start
        .checked_add(len)
        .ok_or_else(|| invalid("Arrow offset index overflow"))?;
    let lo = usize::try_from(*offsets.get(start).ok_or_else(|| invalid("invalid offset index"))?)
        .map_err(invalid)?;
    let hi = usize::try_from(*offsets.get(end_idx).ok_or_else(|| invalid("invalid offset index"))?)
        .map_err(invalid)?;
    hi.checked_sub(lo)
        .ok_or_else(|| invalid("non-monotonic Arrow offsets").into())
}

fn child_range_i32(
    offsets: &[i32],
    start: usize,
    len: usize,
    values_len: usize,
) -> exn::Result<(usize, usize), IoError> {
    let end_idx = start
        .checked_add(len)
        .ok_or_else(|| invalid("Arrow offset index overflow"))?;
    let lo = usize::try_from(*offsets.get(start).ok_or_else(|| invalid("invalid offset index"))?)
        .map_err(invalid)?;
    let hi = usize::try_from(*offsets.get(end_idx).ok_or_else(|| invalid("invalid offset index"))?)
        .map_err(invalid)?;
    let span = hi
        .checked_sub(lo)
        .ok_or_else(|| invalid("non-monotonic Arrow offsets"))?;
    if hi > values_len {
        exn::bail!(invalid("Arrow offset exceeds child array length"));
    }
    Ok((lo, span))
}

fn child_range_i64(
    offsets: &[i64],
    start: usize,
    len: usize,
    values_len: usize,
) -> exn::Result<(usize, usize), IoError> {
    let end_idx = start
        .checked_add(len)
        .ok_or_else(|| invalid("Arrow offset index overflow"))?;
    let lo = usize::try_from(*offsets.get(start).ok_or_else(|| invalid("invalid offset index"))?)
        .map_err(invalid)?;
    let hi = usize::try_from(*offsets.get(end_idx).ok_or_else(|| invalid("invalid offset index"))?)
        .map_err(invalid)?;
    let span = hi
        .checked_sub(lo)
        .ok_or_else(|| invalid("non-monotonic Arrow offsets"))?;
    if hi > values_len {
        exn::bail!(invalid("Arrow offset exceeds child array length"));
    }
    Ok((lo, span))
}

fn charge_map_keys(
    keys: &dyn Array,
    start: usize,
    len: usize,
    total: &mut usize,
    budget: usize,
) -> exn::Result<(), IoError> {
    let entry_header = VARIANT_ENTRY_BYTES + 4;
    match keys.data_type() {
        A::Utf8 => {
            charge_checked(total, mul_checked(len, entry_header)?, budget)?;
            let payload = offset_span_i32(keys.as_string::<i32>().value_offsets(), start, len)?;
            charge_checked(total, payload, budget)
        }
        A::LargeUtf8 => {
            charge_checked(total, mul_checked(len, entry_header)?, budget)?;
            let payload = offset_span_i64(keys.as_string::<i64>().value_offsets(), start, len)?;
            charge_checked(total, payload, budget)
        }
        A::Utf8View => {
            charge_checked(total, mul_checked(len, entry_header)?, budget)?;
            let a = keys.as_string_view();
            for i in start..start + len {
                if a.is_valid(i) {
                    charge_checked(total, a.value(i).len(), budget)?;
                }
            }
            Ok(())
        }
        A::Binary => {
            charge_checked(total, mul_checked(len, entry_header)?, budget)?;
            let raw = offset_span_i32(keys.as_binary::<i32>().value_offsets(), start, len)?;
            charge_checked(total, mul_checked(raw, 2)?, budget)
        }
        A::LargeBinary => {
            charge_checked(total, mul_checked(len, entry_header)?, budget)?;
            let raw = offset_span_i64(keys.as_binary::<i64>().value_offsets(), start, len)?;
            charge_checked(total, mul_checked(raw, 2)?, budget)
        }
        A::BinaryView => {
            charge_checked(total, mul_checked(len, entry_header)?, budget)?;
            let a = keys.as_binary_view();
            for i in start..start + len {
                if a.is_valid(i) {
                    charge_checked(total, mul_checked(a.value(i).len(), 2)?, budget)?;
                }
            }
            Ok(())
        }
        A::FixedSizeBinary(width) => {
            let width = usize::try_from(*width).map_err(invalid)?;
            let text_len = mul_checked(width, 2)?;
            let per_key = entry_header
                .checked_add(text_len)
                .ok_or_else(|| invalid("materialized batch exceeds byte limit"))?;
            charge_checked(total, mul_checked(len, per_key)?, budget)
        }
        A::Boolean => charge_checked(total, mul_checked(len, entry_header + 5)?, budget),
        A::Int8 | A::UInt8 => charge_checked(total, mul_checked(len, entry_header + 4)?, budget),
        A::Int16 | A::UInt16 => charge_checked(total, mul_checked(len, entry_header + 6)?, budget),
        A::Int32 | A::UInt32 => charge_checked(total, mul_checked(len, entry_header + 11)?, budget),
        A::Int64 | A::UInt64 | A::Time32(_) | A::Time64(_) => {
            charge_checked(total, mul_checked(len, entry_header + 20)?, budget)
        }
        A::Float16 => {
            charge_checked(total, mul_checked(len, entry_header)?, budget)?;
            let a = keys.as_primitive::<arrow_array::types::Float16Type>();
            let mut buf = String::new();
            for i in start..start + len {
                if a.is_valid(i) {
                    buf.clear();
                    let _ = std::fmt::Write::write_fmt(&mut buf, format_args!("{}", a.value(i)));
                    charge_checked(total, buf.len(), budget)?;
                }
            }
            Ok(())
        }
        A::Float32 => {
            charge_checked(total, mul_checked(len, entry_header)?, budget)?;
            let a = keys.as_primitive::<arrow_array::types::Float32Type>();
            let mut buf = String::new();
            for i in start..start + len {
                if a.is_valid(i) {
                    buf.clear();
                    let _ = std::fmt::Write::write_fmt(&mut buf, format_args!("{}", a.value(i)));
                    charge_checked(total, buf.len(), budget)?;
                }
            }
            Ok(())
        }
        A::Float64 => {
            charge_checked(total, mul_checked(len, entry_header)?, budget)?;
            let a = keys.as_primitive::<arrow_array::types::Float64Type>();
            let mut buf = String::new();
            for i in start..start + len {
                if a.is_valid(i) {
                    buf.clear();
                    let _ = std::fmt::Write::write_fmt(&mut buf, format_args!("{}", a.value(i)));
                    charge_checked(total, buf.len(), budget)?;
                }
            }
            Ok(())
        }
        A::Date32 => charge_checked(total, mul_checked(len, entry_header + 16)?, budget),
        A::Timestamp(_, _) => charge_checked(total, mul_checked(len, entry_header + 32)?, budget),
        A::Decimal128(_, _) => charge_checked(total, mul_checked(len, entry_header + 41)?, budget),
        _ => {
            charge_checked(total, mul_checked(len, entry_header + 32)?, budget)?;
            charge_checked(total, keys.get_buffer_memory_size(), budget)
        }
    }
}

/// Computes an upper bound on the materialized `Variant` bytes (entries, container trailers,
/// object key strings, and leaf payloads) for a nested Arrow column before allocation.
fn charge_nested_variant_bytes(
    root: &dyn Array,
    total: &mut usize,
    budget: usize,
) -> exn::Result<(), IoError> {
    let mut stack: Vec<(&dyn Array, usize, usize)> = vec![(root, 0, root.len())];
    while let Some((arr, start, len)) = stack.pop() {
        if len == 0 {
            continue;
        }
        match arr.data_type() {
            A::Null | A::Boolean => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES)?, budget)?;
            }
            A::Int8 | A::UInt8 => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 1)?, budget)?;
            }
            A::Int16 | A::UInt16 => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 2)?, budget)?;
            }
            A::Int32 | A::UInt32 | A::Float16 | A::Float32 | A::Date32 => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 4)?, budget)?;
            }
            A::Int64 | A::UInt64 | A::Float64 | A::Timestamp(_, _) | A::Time32(_) | A::Time64(_) => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 8)?, budget)?;
            }
            A::Decimal128(_, _) => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 17)?, budget)?;
            }
            A::Utf8 => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 4)?, budget)?;
                let payload = offset_span_i32(arr.as_string::<i32>().value_offsets(), start, len)?;
                charge_checked(total, payload, budget)?;
            }
            A::LargeUtf8 => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 4)?, budget)?;
                let payload = offset_span_i64(arr.as_string::<i64>().value_offsets(), start, len)?;
                charge_checked(total, payload, budget)?;
            }
            A::Binary => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 4)?, budget)?;
                let payload = offset_span_i32(arr.as_binary::<i32>().value_offsets(), start, len)?;
                charge_checked(total, payload, budget)?;
            }
            A::LargeBinary => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 4)?, budget)?;
                let payload = offset_span_i64(arr.as_binary::<i64>().value_offsets(), start, len)?;
                charge_checked(total, payload, budget)?;
            }
            A::Utf8View => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 4)?, budget)?;
                let a = arr.as_string_view();
                for i in start..start + len {
                    if a.is_valid(i) {
                        charge_checked(total, a.value(i).len(), budget)?;
                    }
                }
            }
            A::BinaryView => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 4)?, budget)?;
                let a = arr.as_binary_view();
                for i in start..start + len {
                    if a.is_valid(i) {
                        charge_checked(total, a.value(i).len(), budget)?;
                    }
                }
            }
            A::FixedSizeBinary(width) => {
                let width = usize::try_from(*width).map_err(invalid)?;
                let per_elem = (VARIANT_ENTRY_BYTES + 4)
                    .checked_add(width)
                    .ok_or_else(|| invalid("materialized batch exceeds byte limit"))?;
                charge_checked(total, mul_checked(len, per_elem)?, budget)?;
            }
            A::List(_) => {
                let la = arr
                    .as_list_opt::<i32>()
                    .ok_or_else(|| invalid("expected Arrow ListArray"))?;
                charge_checked(
                    total,
                    mul_checked(len, VARIANT_ENTRY_BYTES + VARIANT_CONTAINER_TRAILER_BYTES)?,
                    budget,
                )?;
                let (child_start, child_len) =
                    child_range_i32(la.value_offsets(), start, len, la.values().len())?;
                if child_len > 0 {
                    stack.push((la.values().as_ref(), child_start, child_len));
                }
            }
            A::LargeList(_) => {
                let la = arr
                    .as_list_opt::<i64>()
                    .ok_or_else(|| invalid("expected Arrow LargeListArray"))?;
                charge_checked(
                    total,
                    mul_checked(len, VARIANT_ENTRY_BYTES + VARIANT_CONTAINER_TRAILER_BYTES)?,
                    budget,
                )?;
                let (child_start, child_len) =
                    child_range_i64(la.value_offsets(), start, len, la.values().len())?;
                if child_len > 0 {
                    stack.push((la.values().as_ref(), child_start, child_len));
                }
            }
            A::FixedSizeList(_, size) => {
                let la = arr
                    .as_fixed_size_list_opt()
                    .ok_or_else(|| invalid("expected Arrow FixedSizeListArray"))?;
                let size = usize::try_from(*size).map_err(invalid)?;
                charge_checked(
                    total,
                    mul_checked(len, VARIANT_ENTRY_BYTES + VARIANT_CONTAINER_TRAILER_BYTES)?,
                    budget,
                )?;
                let child_len = mul_checked(len, size)?;
                if child_len > 0 {
                    let child_start = la.value_offset_at(start);
                    if child_start
                        .checked_add(child_len)
                        .is_none_or(|end| end > la.values().len())
                    {
                        exn::bail!(invalid("Arrow fixed-size list exceeds child array length"));
                    }
                    stack.push((la.values().as_ref(), child_start, child_len));
                }
            }
            A::Struct(fields) => {
                let sa = arr
                    .as_struct_opt()
                    .ok_or_else(|| invalid("expected Arrow StructArray"))?;
                charge_checked(
                    total,
                    mul_checked(len, VARIANT_ENTRY_BYTES + VARIANT_CONTAINER_TRAILER_BYTES)?,
                    budget,
                )?;
                for field in fields {
                    let key_bytes = (VARIANT_ENTRY_BYTES + 4)
                        .checked_add(field.name().len())
                        .ok_or_else(|| invalid("materialized batch exceeds byte limit"))?;
                    charge_checked(total, mul_checked(len, key_bytes)?, budget)?;
                }
                for col in sa.columns() {
                    stack.push((col.as_ref(), start, len));
                }
            }
            A::Map(_, _) => {
                let ma = arr
                    .as_map_opt()
                    .ok_or_else(|| invalid("expected Arrow MapArray"))?;
                charge_checked(
                    total,
                    mul_checked(len, VARIANT_ENTRY_BYTES + VARIANT_CONTAINER_TRAILER_BYTES)?,
                    budget,
                )?;
                let (child_start, child_len) =
                    child_range_i32(ma.value_offsets(), start, len, ma.values().len())?;
                if child_len > 0 {
                    if child_start
                        .checked_add(child_len)
                        .is_none_or(|end| end > ma.keys().len())
                    {
                        exn::bail!(invalid("Arrow map keys exceed child array length"));
                    }
                    charge_map_keys(ma.keys().as_ref(), child_start, child_len, total, budget)?;
                    stack.push((ma.values().as_ref(), child_start, child_len));
                }
            }
            _ => {
                charge_checked(total, mul_checked(len, VARIANT_ENTRY_BYTES + 8)?, budget)?;
                charge_checked(total, arr.get_buffer_memory_size(), budget)?;
            }
        }
    }
    Ok(())
}

fn invalid(error: impl std::fmt::Display) -> IoError {
    IoError::data_corruption(format!("Invalid Arrow IPC stream: {error}"))
}

fn arrow_schema(schema: &Schema) -> ArrowSchema {
    ArrowSchema::new(
        schema
            .fields
            .iter()
            .map(|f| {
                let field = arrow_field(f, VARIANT_EXTENSION_NAME);
                if f.data_type == DataType::TimestampMicros {
                    field.with_data_type(A::Timestamp(
                        arrow_schema::TimeUnit::Microsecond,
                        Some("UTC".into()),
                    ))
                } else {
                    field
                }
            })
            .collect::<Vec<_>>(),
    )
}

fn goose_schema(schema: &ArrowSchema) -> exn::Result<Schema, IoError> {
    let mut fields = Vec::with_capacity(schema.fields.len());
    for f in &schema.fields {
        let dt = match f.data_type() {
            A::Null => DataType::Null,
            A::Boolean => DataType::Boolean,
            A::Int8 => DataType::Int8,
            A::Int16 => DataType::Int16,
            A::Int32 => DataType::Int32,
            A::Int64 => DataType::Int64,
            A::UInt8 => DataType::UInt8,
            A::UInt16 => DataType::UInt16,
            A::UInt32 => DataType::UInt32,
            A::UInt64 => DataType::UInt64,
            A::Float32 => DataType::Float32,
            A::Float64 => DataType::Float64,
            A::Date32 => DataType::Date32,
            A::Timestamp(_, _) => DataType::TimestampMicros,
            A::Decimal128(p, s) if *p > 0 && *p <= 38 && *s >= 0 && *s <= *p as i8 => {
                DataType::Decimal(*p, *s)
            }
            A::Binary | A::LargeBinary | A::BinaryView => DataType::Binary,
            A::Utf8 | A::LargeUtf8 | A::Utf8View
                if f.metadata()
                    .get(ARROW_EXTENSION_NAME_KEY)
                    .is_some_and(|ext| ext == VARIANT_EXTENSION_NAME) =>
            {
                DataType::Variant
            }
            A::Utf8 | A::LargeUtf8 | A::Utf8View => DataType::Utf8,
            A::List(_)
            | A::LargeList(_)
            | A::FixedSizeList(_, _)
            | A::Struct(_)
            | A::Map(_, _) => DataType::Variant,
            dt => exn::bail!(invalid(format!("unsupported column type {dt}"))),
        };
        fields.push(Field::new(f.name(), dt, f.is_nullable()));
    }
    Ok(Schema::new(fields))
}

/// Converts an Arrow [`ArrowSchema`] into a Goose [`Schema`].
pub fn schema_from_arrow(schema: &ArrowSchema) -> exn::Result<Schema, IoError> {
    goose_schema(schema)
}

/// Converts an Arrow [`arrow_array::RecordBatch`] into a Goose [`RowVector`] matching `schema`.
pub fn record_batch_to_row_vector(
    batch: &arrow_array::RecordBatch,
    schema: &Arc<Schema>,
) -> exn::Result<RowVector, IoError> {
    if batch.num_columns() != schema.len() {
        exn::bail!(invalid(format!(
            "record batch column count {} does not match schema length {}",
            batch.num_columns(),
            schema.len()
        )));
    }
    let cols = batch
        .columns()
        .iter()
        .zip(&schema.fields)
        .map(|(arr, f)| ipc_array_to_vector(arr, &f.data_type))
        .collect::<exn::Result<Vec<_>, _>>()?;
    RowVector::new_with_rows(Arc::clone(schema), cols, batch.num_rows())
        .map_err(IoError::from_vector)
}

pub struct ArrowIpcStreamWriter<W: Write> {
    writer: StreamWriter<W>,
    schema: Arc<ArrowSchema>,
    logical: Schema,
}

impl<W: Write> ArrowIpcStreamWriter<W> {
    pub fn new(writer: W, schema: &Schema) -> exn::Result<Self, IoError> {
        let logical = schema.clone();
        let schema = Arc::new(arrow_schema(schema));
        Ok(Self {
            logical,
            writer: StreamWriter::try_new(writer, &schema).map_err(invalid)?,
            schema,
        })
    }

    pub fn write_batch(&mut self, batch: &RowVector) -> exn::Result<(), IoError> {
        if *batch.schema != self.logical {
            exn::bail!(invalid("record batch schema mismatch"));
        }
        let batch = batch.compact();
        if batch.num_rows > MAX_ROWS as usize {
            exn::bail!(invalid("record batch exceeds row limit"));
        }
        self.writer
            .write(&to_record_batch(&self.schema, &batch)?)
            .map_err(invalid)?;
        Ok(())
    }

    pub fn finish(self) -> exn::Result<W, IoError> {
        Ok(self.writer.into_inner().map_err(invalid)?)
    }
}

pub struct ArrowIpcStreamReader<R: Read> {
    input: R,
    decoder: StreamDecoder,
    schema: Arc<Schema>,
    ended: bool,
    batch_limit: usize,
}

// Bound frame sizes before the decoder allocates any Arrow buffers.
fn read_frame(
    input: &mut impl Read,
    decoder: &mut StreamDecoder,
    batch_limit: usize,
) -> exn::Result<Option<Option<arrow_array::RecordBatch>>, IoError> {
    let mut header = [0; 4];
    let mut prefix = Vec::with_capacity(8);
    loop {
        match input.read(&mut header[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(invalid(e).into()),
        }
    }
    input.read_exact(&mut header[1..]).map_err(invalid)?;
    prefix.extend(header);
    if header == [255; 4] {
        input.read_exact(&mut header).map_err(invalid)?;
        prefix.extend(header);
    }
    let len = u32::from_le_bytes(header) as usize;
    if len == 0 {
        return Ok(None);
    }
    if len > MAX_META {
        exn::bail!(invalid("metadata exceeds size limit"));
    }
    let offset = prefix.len();
    prefix.try_reserve_exact(len).map_err(invalid)?;
    prefix.resize(offset + len, 0);
    input.read_exact(&mut prefix[offset..]).map_err(invalid)?;
    let msg = arrow_ipc::root_as_message(&prefix[offset..]).map_err(invalid)?;
    let data_len = usize::try_from(msg.bodyLength()).map_err(invalid)?;
    if data_len > batch_limit {
        exn::bail!(invalid("body exceeds size limit"));
    }
    if let Some(batch) = msg.header_as_record_batch() {
        if !(0..=MAX_ROWS).contains(&batch.length()) {
            exn::bail!(invalid("record batch exceeds row limit"));
        }
        if batch.compression().is_some() {
            exn::bail!(invalid("compressed result streams are unsupported"));
        }
        // Charge each descriptor independently, including overlapping buffers, before the
        // Arrow decoder can align or copy their contents.
        let mut logical = 0usize;
        for buffer in batch.buffers().ok_or_else(|| invalid("missing buffers"))? {
            let offset = usize::try_from(buffer.offset()).map_err(invalid)?;
            let length = usize::try_from(buffer.length()).map_err(invalid)?;
            if offset.saturating_add(length) > data_len {
                exn::bail!(invalid("invalid buffer extent"));
            }
            logical = logical.saturating_add(length);
        }
        if logical > batch_limit {
            exn::bail!(invalid("batch buffers exceed limit"));
        }
    } else if msg.header_as_schema().is_none() || data_len != 0 {
        exn::bail!(invalid("expected a schema without a body"));
    }
    let offset = prefix.len();
    prefix.try_reserve_exact(data_len).map_err(invalid)?;
    // Read incrementally; a truncated body need not physically initialize its declared size.
    input
        .take(data_len as u64)
        .read_to_end(&mut prefix)
        .map_err(invalid)?;
    if prefix.len() != offset + data_len {
        exn::bail!(invalid("truncated body"));
    }
    let batch = decoder
        .decode(&mut Buffer::from_vec(prefix))
        .map_err(invalid)?;
    Ok(Some(batch))
}

impl<R: Read> ArrowIpcStreamReader<R> {
    pub fn new(input: R) -> exn::Result<Self, IoError> {
        Self::with_batch_limit(input, MAX_DATA)
    }
    /// Limit both wire buffers and decoded data per batch independently of stream length.
    pub fn with_batch_limit(mut input: R, limit: usize) -> exn::Result<Self, IoError> {
        let batch_limit = limit.min(MAX_DATA);
        let mut decoder = StreamDecoder::new();
        read_frame(&mut input, &mut decoder, batch_limit)?;
        let schema = decoder.schema().ok_or_else(|| invalid("missing schema"))?;
        Ok(Self {
            input,
            decoder,
            schema: Arc::new(goose_schema(&schema)?),
            ended: false,
            batch_limit,
        })
    }
    pub fn schema(&self) -> &Schema {
        &self.schema
    }
    pub fn next_batch(&mut self) -> exn::Result<Option<RowVector>, IoError> {
        self.next_with_budget(self.batch_limit, MAX_ROWS as usize)
    }
    fn next_with_budget(
        &mut self,
        budget: usize,
        rows_left: usize,
    ) -> exn::Result<Option<RowVector>, IoError> {
        if self.ended {
            return Ok(None);
        }
        match read_frame(&mut self.input, &mut self.decoder, self.batch_limit)? {
            None => {
                self.decoder.finish().map_err(invalid)?;
                self.ended = true;
                Ok(None)
            }
            Some(None) => exn::bail!(invalid("expected record batch")),
            Some(Some(batch)) => {
                let n = batch.num_rows();
                if n > rows_left {
                    exn::bail!(invalid("result exceeds row limit"));
                }
                let mut charge = 0usize;
                charge_checked(&mut charge, std::mem::size_of::<RowVector>(), budget)?;
                for (array, field) in batch.columns().iter().zip(&self.schema.fields) {
                    // Binary and text builders allocate descriptors as well as value bytes.
                    // Nested Arrow columns materialize into binary Variant entries and payloads;
                    // JSON text extension columns parse strings into typed Variant values.
                    charge_checked(&mut charge, COLUMN_OVERHEAD, budget)?;
                    charge_checked(&mut charge, n.div_ceil(8), budget)?;
                    match field.data_type {
                        DataType::Variant if is_nested_arrow_type(array.data_type()) => {
                            charge_checked(&mut charge, mul_checked(n, 16)?, budget)?;
                            charge_nested_variant_bytes(array.as_ref(), &mut charge, budget)?;
                        }
                        DataType::Variant => {
                            let buffer_bytes = array.get_buffer_memory_size();
                            charge_checked(&mut charge, mul_checked(n, 32)?, budget)?;
                            charge_checked(&mut charge, mul_checked(buffer_bytes, 16)?, budget)?;
                        }
                        DataType::Binary | DataType::Utf8 => {
                            let buffer_bytes = array.get_buffer_memory_size();
                            charge_checked(&mut charge, mul_checked(n, 16)?, budget)?;
                            charge_checked(&mut charge, mul_checked(buffer_bytes, 2)?, budget)?;
                        }
                        _ => {
                            charge_checked(&mut charge, array.get_buffer_memory_size(), budget)?;
                        }
                    }
                }
                let cols = batch
                    .columns()
                    .iter()
                    .zip(&self.schema.fields)
                    .map(|(arr, f)| ipc_array_to_vector(arr, &f.data_type))
                    .collect::<exn::Result<Vec<_>, _>>()?;
                Ok(Some(
                    RowVector::new_with_rows(self.schema.clone(), cols, batch.num_rows())
                        .map_err(IoError::from_vector)?,
                ))
            }
        }
    }
}
pub fn encode_batches_to_arrow_ipc(
    schema: &Schema,
    batches: &[RowVector],
) -> exn::Result<Vec<u8>, IoError> {
    let mut writer = ArrowIpcStreamWriter::new(Vec::new(), schema)?;
    for batch in batches {
        writer.write_batch(batch)?;
    }
    writer.finish()
}
pub fn decode_batches_from_arrow_ipc<R: Read>(
    input: R,
) -> exn::Result<(Schema, Vec<RowVector>), IoError> {
    let mut reader = ArrowIpcStreamReader::new(input)?;
    let mut batches = Vec::new();
    let mut bytes = 0usize;
    let mut rows = 0usize;
    while let Some(batch) = reader.next_with_budget(MAX_DATA - bytes, MAX_COLLECT_ROWS - rows)? {
        rows += batch.num_rows;
        bytes = bytes
            .saturating_add(batch.approx_memory_bytes())
            .saturating_add(batch.columns.len().saturating_mul(COLUMN_OVERHEAD));
        if bytes > MAX_DATA || batches.len() >= MAX_COLLECT_BATCHES {
            exn::bail!(invalid("result exceeds collection limit"));
        }
        batches.push(batch);
    }
    Ok((reader.schema().clone(), batches))
}
