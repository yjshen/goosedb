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

use arrow_ipc::writer::StreamWriter;
use arrow_schema::DataType as A;
use arrow_schema::Schema as ArrowSchema;
use goose_io::arrow_ffi::ARROW_EXTENSION_NAME_KEY;
use goose_io::arrow_ffi::VARIANT_EXTENSION_NAME;
use goose_io::arrow_ipc::*;
use goose_ir::DataType;
use goose_ir::Field;
use goose_ir::ScalarValue;
use goose_ir::Schema;
use goose_test_kit::fault::TruncatingReader;
use goose_test_kit::fault::truncation_cutoffs;
use goose_vector::RowVector;
use goose_vector::Vector;

#[test]
fn ipc_parses_variant_extension_with_utf8_view_storage() {
    let field = arrow_schema::Field::new("v", A::Utf8View, true).with_metadata([(
        ARROW_EXTENSION_NAME_KEY.to_owned(),
        VARIANT_EXTENSION_NAME.to_owned(),
    )]);
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let values = arrow_array::StringViewArray::from(vec![Some(r#"{"n":12}"#), None]);
    let batch = arrow_array::RecordBatch::try_new(schema.clone(), vec![Arc::new(values)]).unwrap();
    let mut bytes = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut bytes, &schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }
    let (schema, rows) = decode_batches_from_arrow_ipc(bytes.as_slice()).unwrap();
    assert_eq!(schema.fields[0].data_type, DataType::Variant);
    assert_eq!(
        rows[0].get_row(0),
        [ScalarValue::Variant(
            goose_ir::variant::parse_json(r#"{"n":12}"#).unwrap()
        )]
    );
    assert_eq!(rows[0].get_row(1), [ScalarValue::Null(DataType::Variant)]);
}

#[test]
fn ipc_preserves_schema_rows_and_empty_streams() {
    let vals = [
        ScalarValue::Null(DataType::Null),
        ScalarValue::UInt64(u64::MAX),
        ScalarValue::Binary(vec![0, 255]),
        ScalarValue::Decimal128(12345, 20, 3),
        ScalarValue::Date32(-14),
        ScalarValue::TimestampMicros(12345),
        ScalarValue::Variant(goose_ir::variant::parse_json(r#"{"n":1}"#).unwrap()),
        ScalarValue::Utf8("héllo".into()),
    ];
    let schema = Schema::new(
        vals.iter()
            .map(|v| Field::new("duplicate", v.data_type(), true))
            .collect(),
    );
    let cols = vals
        .iter()
        .map(|v| {
            Vector::from_scalars(
                &v.data_type(),
                &[v.clone(), ScalarValue::Null(v.data_type())],
            )
            .unwrap()
        })
        .collect();
    let batch = RowVector::new_with_rows(Arc::new(schema.clone()), cols, 2).unwrap();
    let encoded = encode_batches_to_arrow_ipc(&schema, &[batch.clone(), batch.clone()]).unwrap();
    let raw = arrow_ipc::reader::StreamReader::try_new(encoded.as_slice(), None).unwrap();
    assert_eq!(
        raw.schema()
            .field(6)
            .metadata()
            .get(ARROW_EXTENSION_NAME_KEY)
            .unwrap(),
        VARIANT_EXTENSION_NAME
    );
    let (decoded, batches) = decode_batches_from_arrow_ipc(encoded.as_slice()).unwrap();
    assert_eq!(decoded, schema);
    assert_eq!(batches, [batch.clone(), batch]);
    let encoded = encode_batches_to_arrow_ipc(&schema, &[]).unwrap();
    let (decoded, batches) = decode_batches_from_arrow_ipc(encoded.as_slice()).unwrap();
    assert_eq!(decoded, schema);
    assert!(batches.is_empty());
    assert!(decode_batches_from_arrow_ipc(&encoded[..6]).is_err());
}

#[test]
fn ipc_reports_cut_streams_and_never_returns_partial_batches() {
    let schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
    let values = [
        ScalarValue::Utf8("goose".into()),
        ScalarValue::Null(DataType::Utf8),
    ];
    let column = Vector::from_scalars(&DataType::Utf8, &values).unwrap();
    let batch = RowVector::new(Arc::new(schema.clone()), vec![column]).unwrap();
    let encoded = encode_batches_to_arrow_ipc(&schema, &[batch.clone(), batch.clone()]).unwrap();
    for cutoff in truncation_cutoffs(encoded.len()) {
        // A stream may end after any whole frame, so a cut on a frame boundary is valid.
        let cut = TruncatingReader::truncate_at(encoded.as_slice(), cutoff).with_max_chunk(7);
        if let Ok((_, batches)) = decode_batches_from_arrow_ipc(cut) {
            assert!(batches.iter().all(|b| *b == batch), "cutoff {cutoff}");
        }
        let kind = std::io::ErrorKind::ConnectionReset;
        let mut failing = TruncatingReader::fail_at(encoded.as_slice(), cutoff, kind, "peer reset");
        let err = decode_batches_from_arrow_ipc(&mut failing).unwrap_err();
        assert!(failing.fault_triggered());
        assert!(err.to_string().contains("peer reset"), "{cutoff}: {err:?}");
    }
}

#[test]
fn ipc_rejects_compact_nested_list_exceeding_variant_batch_limit() {
    use arrow_array::{BooleanArray, ListArray, NullArray, RecordBatch};
    use arrow_buffer::OffsetBuffer;

    let encode_single_col = |field: arrow_schema::Field, col: arrow_array::ArrayRef| -> Vec<u8> {
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![col]).unwrap();
        let mut bytes = Vec::new();
        {
            let mut writer = StreamWriter::try_new(&mut bytes, &schema).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        bytes
    };

    // 1-row List<Boolean> with 100,000 non-null booleans (~12.5 KB Arrow -> ~800 KB Variant entries).
    let bool_item = Arc::new(arrow_schema::Field::new("item", A::Boolean, false));
    let bool_values = Arc::new(BooleanArray::from(vec![true; 100_000]));
    let bool_list = ListArray::new(
        bool_item.clone(),
        OffsetBuffer::new(vec![0i32, 100_000].into()),
        bool_values,
        None,
    );
    let bool_ipc = encode_single_col(
        arrow_schema::Field::new("flags", A::List(bool_item.clone()), false),
        Arc::new(bool_list),
    );
    let mut reader = ArrowIpcStreamReader::with_batch_limit(bool_ipc.as_slice(), 512 * 1024)
        .expect("stream schema should open within 512 KiB");
    let err = reader.next_batch().unwrap_err();
    assert!(
        err.to_string()
            .contains("materialized batch exceeds byte limit"),
        "expected materialized byte limit error, got {err}"
    );

    // 1-row List<Null> with 100,000 nulls (0 bytes child buffer -> ~800 KB Variant entries).
    let null_item = Arc::new(arrow_schema::Field::new("item", A::Null, true));
    let null_list = ListArray::new(
        null_item.clone(),
        OffsetBuffer::new(vec![0i32, 100_000].into()),
        Arc::new(NullArray::new(100_000)),
        None,
    );
    let null_ipc = encode_single_col(
        arrow_schema::Field::new("nulls", A::List(null_item), false),
        Arc::new(null_list),
    );
    let mut reader = ArrowIpcStreamReader::with_batch_limit(null_ipc.as_slice(), 512 * 1024)
        .expect("stream schema should open within 512 KiB");
    let err = reader.next_batch().unwrap_err();
    assert!(
        err.to_string()
            .contains("materialized batch exceeds byte limit"),
        "expected materialized byte limit error for List<Null>, got {err}"
    );

    // Small 1-row List<Boolean> fits cleanly inside 512 KiB.
    let small_list = ListArray::new(
        bool_item.clone(),
        OffsetBuffer::new(vec![0i32, 100].into()),
        Arc::new(BooleanArray::from(vec![true; 100])),
        None,
    );
    let small_ipc = encode_single_col(
        arrow_schema::Field::new("flags", A::List(bool_item), false),
        Arc::new(small_list),
    );
    let mut reader =
        ArrowIpcStreamReader::with_batch_limit(small_ipc.as_slice(), 512 * 1024).unwrap();
    let batch = reader.next_batch().unwrap().expect("expected 1 batch");
    assert_eq!(batch.num_rows, 1);
    assert!(reader.next_batch().unwrap().is_none());

    // 1-row Map<Float64, Boolean> with 2,000 keys near 1e300: each Rust `f64::to_string()` is
    // ~301 bytes (~602 KB total key strings), exceeding the 512 KiB Variant batch budget.
    let key_field = Arc::new(arrow_schema::Field::new("key", A::Float64, false));
    let val_field = Arc::new(arrow_schema::Field::new("value", A::Boolean, true));
    let entries_fields = arrow_schema::Fields::from(vec![key_field.clone(), val_field.clone()]);
    let entries_field = Arc::new(arrow_schema::Field::new(
        "entries",
        A::Struct(entries_fields.clone()),
        false,
    ));
    let float_keys = Arc::new(arrow_array::Float64Array::from_iter_values(
        (0..2_000).map(|i| 1e300_f64 + (i as f64) * 1e285_f64),
    ));
    let map_vals = Arc::new(BooleanArray::from(vec![true; 2_000]));
    let entries = arrow_array::StructArray::try_new(entries_fields, vec![float_keys, map_vals], None)
        .unwrap();
    let map_arr = arrow_array::MapArray::try_new(
        entries_field.clone(),
        OffsetBuffer::new(vec![0i32, 2_000].into()),
        entries,
        None,
        false,
    )
    .unwrap();
    let map_ipc = encode_single_col(
        arrow_schema::Field::new("m", A::Map(entries_field, false), false),
        Arc::new(map_arr),
    );
    let mut reader = ArrowIpcStreamReader::with_batch_limit(map_ipc.as_slice(), 512 * 1024)
        .expect("Map<Float64, Boolean> stream schema should open within 512 KiB");
    let err = reader.next_batch().unwrap_err();
    assert!(
        err.to_string()
            .contains("materialized batch exceeds byte limit"),
        "expected materialized byte limit error for Map<Float64, Boolean>, got {err}"
    );
}
