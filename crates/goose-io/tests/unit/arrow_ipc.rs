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
    let entries =
        arrow_array::StructArray::try_new(entries_fields, vec![float_keys, map_vals], None)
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

fn build_lossless_variant_test_batch() -> (Schema, RowVector, Vec<Option<Vec<u8>>>) {
    use goose_ir::variant::{VariantBuilder, VariantValue};

    let mut nested = VariantBuilder::new();
    nested.begin_array();
    nested.add_f64(f64::NAN);
    nested.add_f64(f64::INFINITY);
    nested.add_f64(f64::NEG_INFINITY);
    nested.add_decimal128(12345678901234567890123456789012345678_i128, 10);
    nested.add_date32(19_800);
    nested.add_timestamp_micros(1_700_000_000_123_456);
    nested
        .add_binary(&[0x00, 0xde, 0xad, 0xbe, 0xef, 0xff])
        .unwrap();
    nested.add_json_null(); // JsonNull inside array
    nested.end_array().unwrap();
    let nested_val = nested.finish().unwrap();

    let rows: Vec<Option<VariantValue>> = vec![
        Some(VariantValue::float(f64::NAN)),
        Some(VariantValue::float(f64::INFINITY)),
        Some(VariantValue::float(f64::NEG_INFINITY)),
        Some(VariantValue::decimal128(
            12345678901234567890123456789012345678_i128,
            10,
        )),
        Some(VariantValue::date32(19_800)),
        Some(VariantValue::timestamp_micros(1_700_000_000_123_456)),
        Some(VariantValue::binary(&[0x00, 0x01, 0xfe, 0xff]).unwrap()),
        Some(nested_val),
        Some(VariantValue::json_null()),
        None, // top-level SQL NULL
    ];
    let expected_bytes: Vec<Option<Vec<u8>>> = rows
        .iter()
        .map(|opt| opt.as_ref().map(|v| v.as_bytes().to_vec()))
        .collect();

    let scalars: Vec<ScalarValue> = rows
        .into_iter()
        .map(|opt| match opt {
            Some(v) => ScalarValue::Variant(v),
            None => ScalarValue::Null(DataType::Variant),
        })
        .collect();
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Variant, true),
    ]);
    let ids: Vec<ScalarValue> = (0..scalars.len() as i64).map(ScalarValue::Int64).collect();
    let batch = RowVector::new(
        Arc::new(schema.clone()),
        vec![
            Vector::from_scalars(&DataType::Int64, &ids).unwrap(),
            Vector::from_scalars(&DataType::Variant, &scalars).unwrap(),
        ],
    )
    .unwrap();
    (schema, batch, expected_bytes)
}

#[test]
fn variant_bin_round_trips_losslessly_over_arrow_ipc_and_c_stream() {
    use arrow_array::{Array, BinaryArray, RecordBatch};
    use arrow_ipc::reader::StreamReader;
    use arrow_ipc::writer::StreamWriter;
    use arrow_schema::{DataType as A, Field as ArrowField, Schema as ArrowSchema};
    use goose_io::VariantWireFormat;
    use goose_io::arrow_ffi::{
        ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, VARIANT_BIN_EXTENSION_METADATA_V1,
        VARIANT_BIN_EXTENSION_NAME, VARIANT_EXTENSION_NAME, export_arrow_stream_with_options,
        import_arrow_stream,
    };
    use goose_io::arrow_ipc::encode_batches_to_arrow_ipc_with_options;
    use std::collections::HashMap;

    let (schema, batch, expected_bytes) = build_lossless_variant_test_batch();

    // 1. Default JSON wire format preserves goose.variant_json + Utf8 schema.
    let json_ipc = encode_batches_to_arrow_ipc(&schema, &[batch.clone()]).unwrap();
    let json_reader = StreamReader::try_new(json_ipc.as_slice(), None).unwrap();
    let json_field = json_reader.schema().field(1).clone();
    assert_eq!(*json_field.data_type(), A::Utf8);
    assert_eq!(
        json_field
            .metadata()
            .get(ARROW_EXTENSION_NAME_KEY)
            .map(String::as_str),
        Some(VARIANT_EXTENSION_NAME)
    );

    // 2. Opt-in Binary wire format over Arrow IPC: verify Arrow schema metadata, validity bitmap,
    //    and bit-for-bit lossless round-trip of all Variant values + SQL NULL.
    let bin_ipc = encode_batches_to_arrow_ipc_with_options(
        &schema,
        &[batch.clone()],
        VariantWireFormat::Binary,
    )
    .unwrap();
    {
        let mut raw_reader = StreamReader::try_new(bin_ipc.as_slice(), None).unwrap();
        let bin_field = raw_reader.schema().field(1).clone();
        assert_eq!(*bin_field.data_type(), A::Binary);
        assert_eq!(
            bin_field
                .metadata()
                .get(ARROW_EXTENSION_NAME_KEY)
                .map(String::as_str),
            Some(VARIANT_BIN_EXTENSION_NAME)
        );
        assert_eq!(
            bin_field
                .metadata()
                .get(ARROW_EXTENSION_METADATA_KEY)
                .map(String::as_str),
            Some(VARIANT_BIN_EXTENSION_METADATA_V1)
        );
        let rb = raw_reader.next().unwrap().unwrap();
        let bin_arr = rb.column(1).as_any().downcast_ref::<BinaryArray>().unwrap();
        // JsonNull (row 8) is non-null in Arrow validity bitmap; SQL NULL (row 9) is null.
        assert!(bin_arr.is_valid(8));
        assert!(bin_arr.is_null(9));
    }

    let (decoded_schema, decoded_batches) =
        decode_batches_from_arrow_ipc(bin_ipc.as_slice()).unwrap();
    assert_eq!(decoded_schema, schema);
    assert_eq!(decoded_batches.len(), 1);
    let out = &decoded_batches[0];
    assert_eq!(out.num_rows, expected_bytes.len());
    for (row, expected) in expected_bytes.iter().enumerate() {
        match expected {
            None => assert!(out.columns[1].is_null(row), "row {row} must be SQL NULL"),
            Some(bytes) => {
                assert!(!out.columns[1].is_null(row), "row {row} must be non-null");
                let ScalarValue::Variant(v) = out.columns[1].get_scalar(row) else {
                    panic!("expected Variant at row {row}");
                };
                assert_eq!(
                    v.as_bytes(),
                    bytes.as_slice(),
                    "bit-for-bit mismatch at row {row}"
                );
            }
        }
    }

    // 3. Opt-in Binary wire format over Arrow C Stream: bit-for-bit lossless round-trip!
    let mut c_stream = export_arrow_stream_with_options(
        schema.clone(),
        vec![batch.clone()],
        VariantWireFormat::Binary,
    );
    // SAFETY: `c_stream` was freshly initialized by `export_arrow_stream_with_options`.
    let (c_schema, c_batches) = unsafe { import_arrow_stream(&mut c_stream) }.unwrap();
    assert_eq!(c_schema, schema);
    assert_eq!(c_batches.len(), 1);
    let c_out = &c_batches[0];
    for (row, expected) in expected_bytes.iter().enumerate() {
        match expected {
            None => assert!(
                c_out.columns[1].is_null(row),
                "C stream row {row} must be SQL NULL"
            ),
            Some(bytes) => {
                let ScalarValue::Variant(v) = c_out.columns[1].get_scalar(row) else {
                    panic!("expected Variant at C stream row {row}");
                };
                assert_eq!(
                    v.as_bytes(),
                    bytes.as_slice(),
                    "C stream bit-for-bit mismatch at row {row}"
                );
            }
        }
    }

    // 4. Reject corrupt binary payload in goose.variant_bin import.
    let encode_raw_bin = |meta: HashMap<String, String>, values: Vec<Option<&[u8]>>| -> Vec<u8> {
        let f = ArrowField::new("v", A::Binary, true).with_metadata(meta);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![f]));
        let arr = Arc::new(BinaryArray::from_opt_vec(values));
        let rb = RecordBatch::try_new(arrow_schema.clone(), vec![arr]).unwrap();
        let mut buf = Vec::new();
        let mut w = StreamWriter::try_new(&mut buf, &arrow_schema).unwrap();
        w.write(&rb).unwrap();
        w.finish().unwrap();
        buf
    };
    let valid_meta = HashMap::from([
        (
            ARROW_EXTENSION_NAME_KEY.to_owned(),
            VARIANT_BIN_EXTENSION_NAME.to_owned(),
        ),
        (
            ARROW_EXTENSION_METADATA_KEY.to_owned(),
            VARIANT_BIN_EXTENSION_METADATA_V1.to_owned(),
        ),
    ]);
    let corrupt_ipc = encode_raw_bin(valid_meta.clone(), vec![Some(&[0xff, 0x00, 0x01])]);
    assert!(decode_batches_from_arrow_ipc(corrupt_ipc.as_slice()).is_err());

    // 5. Reject unsupported version and missing metadata.
    let bad_ver_meta = HashMap::from([
        (
            ARROW_EXTENSION_NAME_KEY.to_owned(),
            VARIANT_BIN_EXTENSION_NAME.to_owned(),
        ),
        (
            ARROW_EXTENSION_METADATA_KEY.to_owned(),
            r#"{"version":2}"#.to_owned(),
        ),
    ]);
    let bad_ver_ipc = encode_raw_bin(bad_ver_meta, vec![None]);
    assert!(decode_batches_from_arrow_ipc(bad_ver_ipc.as_slice()).is_err());

    let missing_meta = HashMap::from([(
        ARROW_EXTENSION_NAME_KEY.to_owned(),
        VARIANT_BIN_EXTENSION_NAME.to_owned(),
    )]);
    let missing_meta_ipc = encode_raw_bin(missing_meta, vec![None]);
    assert!(decode_batches_from_arrow_ipc(missing_meta_ipc.as_slice()).is_err());

    // 6. Enforce byte budget on goose.variant_bin import using a shared-buffer BinaryView whose
    //    wire body is small (~2 KiB) while the expanded Variant arena (~64 KiB) exceeds the limit.
    {
        use arrow_array::builder::BinaryViewBuilder as ArrowBinaryViewBuilder;
        let big_payload = goose_ir::variant::VariantValue::binary(&vec![0xab; 1024]).unwrap();
        let big_bytes = big_payload.as_bytes();
        let mut bv = ArrowBinaryViewBuilder::with_capacity(64);
        let block = bv.append_block(arrow_buffer::Buffer::from_slice_ref(big_bytes));
        for _ in 0..64 {
            bv.try_append_view(block, 0, big_bytes.len() as u32)
                .unwrap();
        }
        let arr: Arc<dyn arrow_array::Array> = Arc::new(bv.finish());
        let f = ArrowField::new("v", A::BinaryView, true).with_metadata(valid_meta.clone());
        let arrow_schema = Arc::new(ArrowSchema::new(vec![f]));
        let rb = RecordBatch::try_new(arrow_schema.clone(), vec![arr]).unwrap();
        let mut bv_ipc = Vec::new();
        let mut w = StreamWriter::try_new(&mut bv_ipc, &arrow_schema).unwrap();
        w.write(&rb).unwrap();
        w.finish().unwrap();
        assert!(
            bv_ipc.len() < 8 * 1024,
            "shared BinaryView wire size ({}) must be well below the 16 KiB batch limit",
            bv_ipc.len()
        );
        let mut reader = ArrowIpcStreamReader::with_batch_limit(bv_ipc.as_slice(), 16 * 1024)
            .expect("schema opens within 16 KiB");
        let err = reader.next_batch().unwrap_err();
        assert!(
            err.to_string()
                .contains("materialized batch exceeds byte limit"),
            "expected pre-allocation materialized batch budget error, got {err}"
        );
        // Exact Round 2/3 counterexample: 64 x 1 KiB shared BinaryView (peak ~197 KiB with
        // power-of-2 aligned arena rounding) MUST be rejected under 96 KiB AND 160 KiB BEFORE
        // allocating!
        for limit in [96 * 1024, 160 * 1024] {
            let mut r = ArrowIpcStreamReader::with_batch_limit(bv_ipc.as_slice(), limit)
                .expect("schema opens within limit");
            let e = r.next_batch().unwrap_err();
            assert!(
                e.to_string()
                    .contains("materialized batch exceeds byte limit"),
                "expected {limit}B peak-arena rejection for 64x1KiB variant_bin, got {e}"
            );
        }
    }

    // 6b. Plain (non-variant) shared BinaryView + power-of-2 descriptor rounding:
    //     - 4096 rows sharing one 16 KiB block (~82 KiB wire, 64 MiB expanded) rejected under 1 MiB.
    //     - 4097 empty BinaryView rows (logical descriptors 65,552 B, aligned allocation 131,072 B)
    //       rejected under 96 KiB BEFORE materializing!
    {
        use arrow_array::builder::BinaryViewBuilder as ArrowBinaryViewBuilder;
        let block_data = vec![0x5a_u8; 16 * 1024];
        let mut bv = ArrowBinaryViewBuilder::with_capacity(4096);
        let block = bv.append_block(arrow_buffer::Buffer::from_slice_ref(&block_data));
        for _ in 0..4096 {
            bv.try_append_view(block, 0, block_data.len() as u32)
                .unwrap();
        }
        let arr: Arc<dyn arrow_array::Array> = Arc::new(bv.finish());
        let f = ArrowField::new("b", A::BinaryView, true);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![f]));
        let rb = RecordBatch::try_new(arrow_schema.clone(), vec![arr]).unwrap();
        let mut plain_ipc = Vec::new();
        let mut w = StreamWriter::try_new(&mut plain_ipc, &arrow_schema).unwrap();
        w.write(&rb).unwrap();
        w.finish().unwrap();
        assert!(
            plain_ipc.len() < 128 * 1024,
            "plain shared BinaryView wire size ({}) must be small (~82 KiB)",
            plain_ipc.len()
        );
        let mut reader = ArrowIpcStreamReader::with_batch_limit(plain_ipc.as_slice(), 1024 * 1024)
            .expect("schema opens within 1 MiB");
        let err = reader.next_batch().unwrap_err();
        assert!(
            err.to_string()
                .contains("materialized batch exceeds byte limit"),
            "expected pre-allocation rejection of 64 MiB expanded plain BinaryView, got {err}"
        );

        let mut empty_bv = ArrowBinaryViewBuilder::with_capacity(4097);
        for _ in 0..4097 {
            empty_bv.append_value(b"");
        }
        let empty_arr: Arc<dyn arrow_array::Array> = Arc::new(empty_bv.finish());
        let empty_rb = RecordBatch::try_new(arrow_schema.clone(), vec![empty_arr]).unwrap();
        let mut empty_ipc = Vec::new();
        let mut ew = StreamWriter::try_new(&mut empty_ipc, &arrow_schema).unwrap();
        ew.write(&empty_rb).unwrap();
        ew.finish().unwrap();
        let mut er = ArrowIpcStreamReader::with_batch_limit(empty_ipc.as_slice(), 96 * 1024)
            .expect("schema opens within 96 KiB");
        let e_err = er.next_batch().unwrap_err();
        assert!(
            e_err
                .to_string()
                .contains("materialized batch exceeds byte limit"),
            "expected pre-allocation rejection of 4097 empty BinaryView under 96 KiB, got {e_err}"
        );
    }

    // 7. Reject unknown extension metadata keys and duplicate `version` keys with DataCorruption,
    //    and unsupported versions with NotSupported (P2-8 / P2-6).
    for dup_meta in [
        r#"{"version":1,"extra":true}"#,
        r#"{"version":2,"version":1}"#,
        r#"{"version":1,"version":1}"#,
        r#"{"version":1.0}"#,
    ] {
        let meta = HashMap::from([
            (
                ARROW_EXTENSION_NAME_KEY.to_owned(),
                VARIANT_BIN_EXTENSION_NAME.to_owned(),
            ),
            (ARROW_EXTENSION_METADATA_KEY.to_owned(), dup_meta.to_owned()),
        ]);
        let ipc = encode_raw_bin(meta, vec![None]);
        let err = decode_batches_from_arrow_ipc(ipc.as_slice()).unwrap_err();
        assert_eq!(
            err.code,
            goose_ir::ErrorCode::DataCorruption,
            "expected DataCorruption for metadata {dup_meta}, got {err:?}"
        );
    }

    let unsupported_ver_meta = HashMap::from([
        (
            ARROW_EXTENSION_NAME_KEY.to_owned(),
            VARIANT_BIN_EXTENSION_NAME.to_owned(),
        ),
        (
            ARROW_EXTENSION_METADATA_KEY.to_owned(),
            r#"{"version":2}"#.to_owned(),
        ),
    ]);
    let unsupported_ver_ipc = encode_raw_bin(unsupported_ver_meta, vec![None]);
    let err = decode_batches_from_arrow_ipc(unsupported_ver_ipc.as_slice()).unwrap_err();
    assert_eq!(err.code, goose_ir::ErrorCode::NotSupported);

    // 8. P2-7: Shared-entry Variant validation budget parity across Arrow IPC and
    //    VariantRef::validate_deep()!
    //    Build the exact 68-byte array with two entries sharing one 32-byte string:
    //    36-byte string payload + 16-byte array entries + 8-byte trailer + 8-byte root = 68 bytes.
    //    Validation cost = 2 * (32 + 1) = 66 > 60 container body -> MUST be rejected everywhere.
    {
        let mut crafted = Vec::with_capacity(68);
        crafted.extend_from_slice(&32u32.to_le_bytes());
        crafted.extend_from_slice(&[b'a'; 32]);
        let str_entry = (0x10u64 << 56) | 0u64;
        crafted.extend_from_slice(&str_entry.to_le_bytes());
        crafted.extend_from_slice(&str_entry.to_le_bytes());
        crafted.extend_from_slice(&2u32.to_le_bytes());
        crafted.extend_from_slice(&60u32.to_le_bytes());
        let arr_root = (0x20u64 << 56) | 60u64;
        crafted.extend_from_slice(&arr_root.to_le_bytes());
        assert_eq!(crafted.len(), 68);
        let vref = goose_ir::variant::VariantRef::from_bytes(&crafted).unwrap();
        assert!(
            vref.validate_deep().is_err(),
            "validate_deep must reject 68-byte shared-entry array"
        );
        let shared_ipc = encode_raw_bin(valid_meta, vec![Some(&crafted)]);
        assert!(
            decode_batches_from_arrow_ipc(shared_ipc.as_slice()).is_err(),
            "Arrow IPC must reject the same shared-entry payload as validate_deep()"
        );
    }

    // 9. Round 4 P1: 8,192 rows of `goose.variant_json` (7,282 x "0" + 910 SQL NULL) allocate
    //    65,536 B VariantSlice + 1,024 B bitmap + 131,072 B aligned arena = 197,632 B (> 184 KiB).
    //    Arrow IPC MUST reject it BEFORE materialization under a 184 KiB budget!
    {
        let mut json_vals: Vec<Option<&str>> = Vec::with_capacity(8192);
        json_vals.extend(std::iter::repeat_n(Some("0"), 7282));
        json_vals.extend(std::iter::repeat_n(None, 910));
        let arr: Arc<dyn arrow_array::Array> = Arc::new(arrow_array::StringArray::from(json_vals));
        let meta = HashMap::from([(
            ARROW_EXTENSION_NAME_KEY.to_owned(),
            goose_io::arrow_ffi::VARIANT_EXTENSION_NAME.to_owned(),
        )]);
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("j", A::Utf8, true).with_metadata(meta),
        ]));
        let rb = RecordBatch::try_new(schema.clone(), vec![arr]).unwrap();
        let mut wire = Vec::new();
        let mut w = StreamWriter::try_new(&mut wire, &schema).unwrap();
        w.write(&rb).unwrap();
        w.finish().unwrap();
        assert!(
            wire.len() < 64 * 1024,
            "wire IPC should be small (< 64 KiB), got {}",
            wire.len()
        );
        for limit in [184 * 1024, 296 * 1024] {
            let mut reader = ArrowIpcStreamReader::with_batch_limit(wire.as_slice(), limit)
                .expect("schema frame fits");
            let err = reader.next_batch().unwrap_err();
            assert!(
                err.message
                    .contains("materialized batch exceeds byte limit"),
                "expected pre-allocation byte limit rejection for 8192 JSON Variant rows under {} KiB, got {err:?}",
                limit / 1024
            );
        }
    }

    // 10. Round 6 P1-2: 4,095 x "{}" + 1 x "[0]" (4,096 rows) exceeds initial 64 KiB builder Vec
    //     capacity and doubles geometrically to 131,072 B alongside 131,072 B final aligned arena
    //     + 32,768 B descriptors = 294,912 B peak -> MUST fail pre-allocation check under 272 KiB!
    {
        let mut json_vals: Vec<&str> = Vec::with_capacity(4096);
        json_vals.extend(std::iter::repeat_n("{}", 4095));
        json_vals.push("[0]");
        let arr: Arc<dyn arrow_array::Array> = Arc::new(arrow_array::StringArray::from(json_vals));
        let meta = HashMap::from([(
            ARROW_EXTENSION_NAME_KEY.to_owned(),
            goose_io::arrow_ffi::VARIANT_EXTENSION_NAME.to_owned(),
        )]);
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("j", A::Utf8, false).with_metadata(meta),
        ]));
        let rb = RecordBatch::try_new(schema.clone(), vec![arr]).unwrap();
        let mut wire = Vec::new();
        let mut w = StreamWriter::try_new(&mut wire, &schema).unwrap();
        w.write(&rb).unwrap();
        w.finish().unwrap();
        let mut reader = ArrowIpcStreamReader::with_batch_limit(wire.as_slice(), 272 * 1024)
            .expect("schema frame fits");
        let err = reader.next_batch().unwrap_err();
        assert!(
            err.message
                .contains("materialized batch exceeds byte limit"),
            "expected pre-allocation rejection for 4095 {{}} + 1 [0] JSON Variant under 272 KiB, got {err:?}"
        );
    }

    // 11. Round 7 P1-2: Large JSON Variant row (300 x 8-deep empty arrays) followed by `{}` jumps
    //     builder Vec capacity then doubles -> MUST fail pre-allocation check under 136 KiB!
    {
        let deep = "[[[[[[[[]]]]]]]]";
        let mut big = String::from("[");
        for i in 0..300 {
            if i > 0 {
                big.push(',');
            }
            big.push_str(deep);
        }
        big.push(']');
        let arr: Arc<dyn arrow_array::Array> =
            Arc::new(arrow_array::StringArray::from(vec![big.as_str(), "{}"]));
        let meta = HashMap::from([(
            ARROW_EXTENSION_NAME_KEY.to_owned(),
            goose_io::arrow_ffi::VARIANT_EXTENSION_NAME.to_owned(),
        )]);
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("j", A::Utf8, false).with_metadata(meta),
        ]));
        let rb = RecordBatch::try_new(schema.clone(), vec![arr]).unwrap();
        let mut wire = Vec::new();
        let mut w = StreamWriter::try_new(&mut wire, &schema).unwrap();
        w.write(&rb).unwrap();
        w.finish().unwrap();
        let mut reader = ArrowIpcStreamReader::with_batch_limit(wire.as_slice(), 136 * 1024)
            .expect("schema frame fits");
        let err = reader.next_batch().unwrap_err();
        assert!(
            err.message
                .contains("materialized batch exceeds byte limit"),
            "expected pre-allocation rejection for large nested JSON + {{}} under 136 KiB, got {err:?}"
        );
    }
}
