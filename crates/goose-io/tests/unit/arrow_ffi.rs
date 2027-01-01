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

use std::ffi::CString;
use std::os::raw::c_int;
use std::os::raw::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use goose_io::arrow_ffi::*;
use goose_io::test_utils::arrow_ffi::export::ArrayPrivateData;
use goose_io::test_utils::arrow_ffi::export::release_arrow_array;
use goose_io::test_utils::arrow_ffi::export::split_arrow_batch;
use goose_ir::DataType;
use goose_ir::Field;
use goose_ir::ScalarValue;
use goose_ir::Schema;
use goose_vector::FlatVector;
use goose_vector::RowVector;
use goose_vector::Vector;

#[test]
fn import_honors_struct_offset_validity_and_decimal_precision() {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "value",
        DataType::Int64,
        true,
    )]));
    let vector = Vector::from_scalars(
        &DataType::Int64,
        &[
            ScalarValue::Int64(1),
            ScalarValue::Int64(2),
            ScalarValue::Int64(3),
        ],
    )
    .unwrap();
    let batch = RowVector::new(schema, vec![vector]).unwrap();
    let (schema, mut array) = export_arrow_batch(&batch).unwrap();
    let bits = [0b0000_0010u8];
    let mut buffers = [bits.as_ptr().cast::<c_void>()];
    array.length = 2;
    array.offset = 1;
    array.null_count = 1;
    array.buffers = buffers.as_mut_ptr();
    // SAFETY: Both structs and the replacement validity buffer live through import.
    let batch = unsafe { import_arrow_batch(&schema, &array) }.unwrap();
    assert_eq!(batch.get_row(0), vec![ScalarValue::Int64(2)]);
    assert_eq!(batch.get_row(1), vec![ScalarValue::Null(DataType::Int64)]);

    let schema = Arc::new(Schema::new(vec![Field::new(
        "value",
        DataType::Decimal(2, 0),
        false,
    )]));
    let decimal = Vector::Flat(FlatVector::Decimal128 {
        values: goose_vector::AlignedBuffer::from_slice(&[123i128]),
        precision: 2,
        scale: 0,
        nulls: None,
    });
    let batch = RowVector::new(schema, vec![decimal]).unwrap();
    let (schema, array) = export_arrow_batch(&batch).unwrap();
    // SAFETY: Both structs originate in the exporter and remain alive through import.
    let error = unsafe { import_arrow_batch(&schema, &array) }.unwrap_err();
    assert_eq!(error.code, goose_ir::ErrorCode::Overflow);
}

#[test]
fn arrow_stream_partitions_utf8_and_variant_at_the_offset_limit() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("text", DataType::Utf8, false),
        Field::new("variant", DataType::Variant, false),
    ]));
    let text: Vec<_> = ["abcd", "ef", "ghij"]
        .into_iter()
        .map(|text| ScalarValue::Utf8(text.to_owned()))
        .collect();
    let values: Vec<_> = ["1", "\"abcdef\"", "3"]
        .into_iter()
        .map(|json| ScalarValue::Variant(goose_ir::variant::parse_json(json).unwrap()))
        .collect();
    let batch = RowVector::new_with_rows(
        schema,
        vec![
            Vector::from_scalars(&DataType::Utf8, &text).unwrap(),
            Vector::from_scalars(&DataType::Variant, &values).unwrap(),
        ],
        3,
    )
    .unwrap();
    let chunks = split_arrow_batch(batch.clone(), 8).unwrap();
    assert_eq!(
        chunks
            .iter()
            .map(|chunk| chunk.num_rows)
            .collect::<Vec<_>>(),
        [1, 1, 1]
    );
    for (row, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.get_row(0), batch.get_row(row));
    }
    assert!(split_arrow_batch(batch, 7).is_err());
}

#[test]
fn arrow_array_release_catches_panicking_owned_buffer() {
    struct PanicOnDrop;
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("panicking buffer destructor");
        }
    }
    let data = Box::new(ArrayPrivateData {
        _kept_alive: vec![Box::new(PanicOnDrop)],
        _buffer_ptrs: Vec::new(),
        _children_ptrs: Vec::new(),
        _children: Box::default(),
    });
    // SAFETY: The callback takes sole ownership of this boxed ArrayPrivateData.
    let mut array =
        unsafe { ArrowArray::from_raw_for_test(release_arrow_array, Box::into_raw(data).cast()) };
    // SAFETY: The array owns a matching private state and release callback.
    unsafe { release_arrow_array(&mut array) };
    assert!(array.is_released());
    drop(array);
}

#[test]
fn arrow_c_stream_roundtrip_all_types_nulls_and_variant_extension() {
    let schema = Schema::new(vec![
        Field::new("b", DataType::Boolean, true),
        Field::new("i32", DataType::Int32, true),
        Field::new("i64", DataType::Int64, true),
        Field::new("f32", DataType::Float32, true),
        Field::new("f64", DataType::Float64, true),
        Field::new("dt", DataType::Date32, true),
        Field::new("ts", DataType::TimestampMicros, true),
        Field::new("dec", DataType::Decimal(10, 2), true),
        Field::new("s", DataType::Utf8, true),
        Field::new("v", DataType::Variant, true),
        Field::new("n", DataType::Null, true),
    ]);

    let v0 = goose_ir::variant::parse_json(r#"{"role":"user","steps":[1,2]}"#).unwrap();
    let v2 = goose_ir::variant::parse_json(r#"["ok",true]"#).unwrap();

    let batch = RowVector::new_with_rows(
        Arc::new(schema.clone()),
        vec![
            Vector::from_scalars(
                &DataType::Boolean,
                &[
                    ScalarValue::Boolean(true),
                    ScalarValue::Null(DataType::Boolean),
                    ScalarValue::Boolean(false),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Int32,
                &[
                    ScalarValue::Int32(-7),
                    ScalarValue::Null(DataType::Int32),
                    ScalarValue::Int32(42),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Int64,
                &[
                    ScalarValue::Int64(1_000_000_000_000),
                    ScalarValue::Int64(0),
                    ScalarValue::Null(DataType::Int64),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Float32,
                &[
                    ScalarValue::Float32(1.5),
                    ScalarValue::Null(DataType::Float32),
                    ScalarValue::Float32(-2.25),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Float64,
                &[
                    ScalarValue::Float64(3.125),
                    ScalarValue::Float64(-0.5),
                    ScalarValue::Null(DataType::Float64),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Date32,
                &[
                    ScalarValue::Date32(20_000),
                    ScalarValue::Null(DataType::Date32),
                    ScalarValue::Date32(20_001),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::TimestampMicros,
                &[
                    ScalarValue::TimestampMicros(1_700_000_000_123_456),
                    ScalarValue::Null(DataType::TimestampMicros),
                    ScalarValue::TimestampMicros(0),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Decimal(10, 2),
                &[
                    ScalarValue::Decimal128(12345, 10, 2),
                    ScalarValue::Null(DataType::Decimal(10, 2)),
                    ScalarValue::Decimal128(-99, 10, 2),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Utf8,
                &[
                    ScalarValue::Utf8("short".into()),
                    ScalarValue::Null(DataType::Utf8),
                    ScalarValue::Utf8("a much longer out-of-line utf8 string".into()),
                ],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Variant,
                &[
                    ScalarValue::Variant(v0.clone()),
                    ScalarValue::Null(DataType::Variant),
                    ScalarValue::Variant(v2.clone()),
                ],
            )
            .unwrap(),
            Vector::new_null(DataType::Null, 3),
        ],
        3,
    )
    .unwrap();

    let mut stream = export_arrow_stream(schema.clone(), vec![batch.clone(), batch.clone()]);
    assert!(!stream.is_released());
    // SAFETY: `stream` was just initialized by `export_arrow_stream`.
    let (imported_schema, imported_batches) = unsafe { import_arrow_stream(&mut stream) }.unwrap();
    assert!(stream.is_released());
    assert_eq!(imported_schema.fields.len(), schema.fields.len());
    for (a, b) in imported_schema.fields.iter().zip(schema.fields.iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.data_type, b.data_type);
        assert_eq!(a.nullable, b.nullable);
    }
    assert_eq!(imported_batches.len(), 2);
    for rb in &imported_batches {
        assert_eq!(rb.num_rows, 3);
        for r in 0..3 {
            assert_eq!(rb.get_row(r), batch.get_row(r));
        }
    }
}

#[test]
fn arrow_c_stream_release_callback_always_fires() {
    static RELEASED: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn dummy_get_schema(
        _s: *mut ArrowArrayStream,
        out: *mut ArrowSchema,
    ) -> c_int {
        let schema =
            export_arrow_schema(&Schema::new(vec![Field::new("x", DataType::Int64, false)]))
                .unwrap();
        // SAFETY: `out` is caller-allocated.
        unsafe { ptr::write(out, schema) };
        0
    }
    unsafe extern "C" fn dummy_get_next(_s: *mut ArrowArrayStream, out: *mut ArrowArray) -> c_int {
        // SAFETY: `out` is caller-allocated.
        unsafe { ptr::write(out, ArrowArray::empty()) };
        0
    }
    unsafe extern "C" fn dummy_release(s: *mut ArrowArrayStream) {
        RELEASED.fetch_add(1, Ordering::SeqCst);
        // SAFETY: The callback owns this slot and has no private data.
        unsafe { s.write(ArrowArrayStream::empty()) };
    }

    // SAFETY: The dummy release callback requires no private state.
    let mut st = unsafe { ArrowArrayStream::from_raw_for_test(dummy_release, ptr::null_mut()) };
    st.get_schema = Some(dummy_get_schema);
    st.get_next = Some(dummy_get_next);
    let before = RELEASED.load(Ordering::SeqCst);
    // SAFETY: `st` is a valid ArrowArrayStream.
    let (schema, batches) = unsafe { import_arrow_stream(&mut st) }.unwrap();
    assert_eq!(schema.len(), 1);
    assert!(batches.is_empty());
    assert_eq!(RELEASED.load(Ordering::SeqCst), before + 1);
    assert!(st.is_released());
}

/// Hand-built Arrow schema node; buffers and children live as long as the node.
struct SchemaNode {
    _format: CString,
    _name: CString,
    _children: Vec<SchemaNode>,
    _child_ptrs: Vec<*mut ArrowSchema>,
    _dictionary: Option<Box<SchemaNode>>,
    raw: ArrowSchema,
}

fn field_node(
    format: &str,
    name: &str,
    children: Vec<SchemaNode>,
    dictionary: Option<SchemaNode>,
) -> SchemaNode {
    let mut node = SchemaNode {
        _format: CString::new(format).unwrap(),
        _name: CString::new(name).unwrap(),
        _children: children,
        _child_ptrs: Vec::new(),
        _dictionary: dictionary.map(Box::new),
        raw: ArrowSchema::empty(),
    };
    node._child_ptrs = node
        ._children
        .iter_mut()
        .map(|c| ptr::from_mut(&mut c.raw))
        .collect();
    node.raw.format = node._format.as_ptr();
    node.raw.name = node._name.as_ptr();
    node.raw.flags = ARROW_FLAG_NULLABLE;
    node.raw.n_children = node._child_ptrs.len() as i64;
    node.raw.children = node._child_ptrs.as_mut_ptr();
    node.raw.dictionary = node
        ._dictionary
        .as_mut()
        .map_or(ptr::null_mut(), |d| ptr::from_mut(&mut d.raw));
    node
}

fn leaf(format: &str, name: &str) -> SchemaNode {
    field_node(format, name, Vec::new(), None)
}

/// Hand-built Arrow array node referencing caller-owned buffers.
struct ArrayNode {
    _buffers: Vec<*const c_void>,
    _children: Vec<ArrayNode>,
    _child_ptrs: Vec<*mut ArrowArray>,
    _dictionary: Option<Box<ArrayNode>>,
    raw: ArrowArray,
}

fn array_node(
    length: i64,
    null_count: i64,
    buffers: Vec<*const c_void>,
    children: Vec<ArrayNode>,
) -> ArrayNode {
    let mut node = ArrayNode {
        _buffers: buffers,
        _children: children,
        _child_ptrs: Vec::new(),
        _dictionary: None,
        raw: ArrowArray::empty(),
    };
    node._child_ptrs = node
        ._children
        .iter_mut()
        .map(|c| ptr::from_mut(&mut c.raw))
        .collect();
    node.raw.length = length;
    node.raw.null_count = null_count;
    node.raw.n_buffers = node._buffers.len() as i64;
    node.raw.buffers = node._buffers.as_mut_ptr();
    node.raw.n_children = node._child_ptrs.len() as i64;
    node.raw.children = node._child_ptrs.as_mut_ptr();
    node
}

fn with_dictionary(mut node: ArrayNode, dictionary: ArrayNode) -> ArrayNode {
    let dictionary = node._dictionary.insert(Box::new(dictionary));
    node.raw.dictionary = ptr::from_mut(&mut dictionary.raw);
    node
}

fn buf<T>(values: &[T]) -> *const c_void {
    values.as_ptr().cast()
}

/// Imports one row-aligned struct batch built from the given fields and columns.
fn import_columns(
    fields: Vec<SchemaNode>,
    columns: Vec<ArrayNode>,
    rows: i64,
) -> exn::Result<RowVector, goose_io::IoError> {
    let schema = field_node("+s", "", fields, None);
    let array = array_node(rows, 0, vec![ptr::null()], columns);
    // SAFETY: Every descriptor and buffer is owned by this frame or the caller for the call.
    unsafe { import_arrow_batch(&schema.raw, &array.raw) }
}

#[test]
fn timestamp_formats_import_signed_utc_microseconds() {
    let values = [-1_i64, 0, 1_700_000_000_123_456];
    for format in ["tsu:", "tsu:UTC"] {
        let column = array_node(3, 0, vec![ptr::null(), buf(&values)], vec![]);
        let batch = import_columns(vec![leaf(format, "ts")], vec![column], 3).unwrap();
        for (row, value) in values.into_iter().enumerate() {
            assert_eq!(batch.get_row(row), [ScalarValue::TimestampMicros(value)]);
        }
    }
}

fn variant(json: &str) -> ScalarValue {
    ScalarValue::Variant(goose_ir::variant::parse_json(json).unwrap())
}

fn int32_column(values: &[i32]) -> ArrayNode {
    array_node(
        values.len() as i64,
        0,
        vec![ptr::null(), buf(values)],
        Vec::new(),
    )
}

fn utf8_column(offsets: &[i32], data: &[u8]) -> ArrayNode {
    array_node(
        offsets.len() as i64 - 1,
        0,
        vec![ptr::null(), buf(offsets), buf(data)],
        Vec::new(),
    )
}

/// Builds 16-byte Arrow view descriptors: inline values carry their bytes, others point at
/// `(buffer, offset)` in a variadic data buffer.
fn view(len: i32, inline: &[u8], buffer: i32, offset: i32) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..4].copy_from_slice(&len.to_le_bytes());
    if len <= 12 {
        out[4..4 + inline.len()].copy_from_slice(inline);
    } else {
        out[4..8].copy_from_slice(&inline[..4]);
        out[8..12].copy_from_slice(&buffer.to_le_bytes());
        out[12..].copy_from_slice(&offset.to_le_bytes());
    }
    out
}

#[test]
fn import_nested_struct_list_and_map_columns() {
    let a = [1i32, 2];
    let (b_off, b_data) = ([0i32, 1, 3], *b"xyz");
    let list_off = [0i32, 2, 3];
    let list_items = [10i32, 20, 30];
    let list_valid = [0b01u8];
    let map_off = [0i32, 1, 3];
    let (key_off, key_data) = ([0i32, 1, 2, 3], *b"kmn");
    let map_values = [5i32, 6, 7];

    let fields = vec![
        field_node("+s", "st", vec![leaf("i", "a"), leaf("u", "b")], None),
        field_node("+l", "list", vec![leaf("i", "item")], None),
        field_node(
            "+m",
            "map",
            vec![field_node(
                "+s",
                "entries",
                vec![leaf("u", "key"), leaf("i", "value")],
                None,
            )],
            None,
        ),
    ];
    let columns = vec![
        array_node(
            2,
            0,
            vec![ptr::null()],
            vec![int32_column(&a), utf8_column(&b_off, &b_data)],
        ),
        array_node(
            2,
            1,
            vec![buf(&list_valid), buf(&list_off)],
            vec![int32_column(&list_items)],
        ),
        array_node(
            2,
            0,
            vec![ptr::null(), buf(&map_off)],
            vec![array_node(
                3,
                0,
                vec![ptr::null()],
                vec![utf8_column(&key_off, &key_data), int32_column(&map_values)],
            )],
        ),
    ];
    let batch = import_columns(fields, columns, 2).unwrap();
    assert_eq!(
        batch.get_row(0),
        [
            variant(r#"{"a":1,"b":"x"}"#),
            variant("[10,20]"),
            variant(r#"{"k":5}"#),
        ]
    );
    assert_eq!(
        batch.get_row(1),
        [
            variant(r#"{"a":2,"b":"yz"}"#),
            ScalarValue::Null(DataType::Variant),
            variant(r#"{"m":6,"n":7}"#),
        ]
    );
}

#[test]
fn import_dictionary_float16_date64_and_byte_views() {
    let indices = [1i32, 0, 1];
    let (dict_off, dict_data) = ([0i32, 1, 3], *b"abc");
    let halves = [0x3c00u16, 0xc000, 0x3800];
    let millis = [0i64, 3 * 86_400_000, -1];
    let long = b"an out-of-line view value";
    let views = [
        view(2, b"hi", 0, 0),
        view(long.len() as i32, long, 0, 0),
        view(0, b"", 0, 0),
    ]
    .concat();
    let sizes = [long.len() as i64];

    let fields = vec![
        field_node("i", "dict", Vec::new(), Some(leaf("u", "values"))),
        leaf("e", "half"),
        leaf("tdm", "date"),
        leaf("vu", "text"),
        leaf("vz", "bytes"),
    ];
    let view_column = || {
        array_node(
            3,
            0,
            vec![ptr::null(), buf(&views), buf(long), buf(&sizes)],
            Vec::new(),
        )
    };
    let columns = vec![
        with_dictionary(int32_column(&indices), utf8_column(&dict_off, &dict_data)),
        array_node(3, 0, vec![ptr::null(), buf(&halves)], Vec::new()),
        array_node(3, 0, vec![ptr::null(), buf(&millis)], Vec::new()),
        view_column(),
        view_column(),
    ];
    let batch = import_columns(fields, columns, 3).unwrap();
    let text = String::from_utf8(long.to_vec()).unwrap();
    let expected = [
        ("bc", 1.0, 0, "hi"),
        ("a", -2.0, 3, text.as_str()),
        ("bc", 0.5, -1, ""),
    ];
    for (row, (dict, half, date, text)) in expected.into_iter().enumerate() {
        assert_eq!(
            batch.get_row(row),
            [
                ScalarValue::Utf8(dict.into()),
                ScalarValue::Float32(half),
                ScalarValue::Date32(date),
                ScalarValue::Utf8(text.into()),
                ScalarValue::Binary(text.as_bytes().to_vec()),
            ]
        );
    }
}

#[test]
fn import_rejects_offsets_beyond_the_addressable_extent() {
    let offsets = [0i64; 4];
    let data = [0u8; 4];
    for (format, width) in [("u", 4), ("U", 8), ("z", 4), ("+l", 4), ("+L", 8)] {
        // `offset + len` fits, but the trailing offset slot `offset + len + 1` does not.
        let start = (isize::MAX as usize / width - 1) as i64;
        let field = if format.starts_with('+') {
            field_node(format, "c", vec![leaf("i", "item")], None)
        } else {
            leaf(format, "c")
        };
        let mut column = array_node(
            1,
            0,
            vec![ptr::null(), buf(&offsets), buf(&data)],
            if format.starts_with('+') {
                vec![int32_column(&[1])]
            } else {
                Vec::new()
            },
        );
        column.raw.offset = start;
        let error = import_columns(vec![field], vec![column], 1).unwrap_err();
        assert_eq!(error.code, goose_ir::ErrorCode::DataCorruption, "{format}");
    }

    // Decreasing and negative offsets are rejected as well.
    for offsets in [[0i32, 3, 1], [0, -1, 2]] {
        let error = import_columns(vec![leaf("u", "c")], vec![utf8_column(&offsets, b"abc")], 2)
            .unwrap_err();
        assert_eq!(error.code, goose_ir::ErrorCode::DataCorruption);
    }
}

#[test]
fn import_rejects_map_entries_beyond_the_addressable_extent() {
    let map_off = [0i32, 1];
    let entry_valid = [0xffu8];
    let keys = [0i32, 1];
    let field = field_node(
        "+m",
        "map",
        vec![field_node(
            "+s",
            "entries",
            vec![leaf("i", "key"), leaf("i", "value")],
            None,
        )],
        None,
    );
    let mut entries = array_node(
        1,
        -1,
        vec![buf(&entry_valid)],
        vec![int32_column(&keys), int32_column(&keys)],
    );
    entries.raw.offset = isize::MAX as i64;
    let column = array_node(1, 0, vec![ptr::null(), buf(&map_off)], vec![entries]);
    let error = import_columns(vec![field], vec![column], 1).unwrap_err();
    assert_eq!(error.code, goose_ir::ErrorCode::DataCorruption);
}

#[test]
fn import_rejects_null_count_without_validity_or_out_of_range() {
    let values = [7i32, 8];
    let valid = [0b10u8];
    let column = |null_count: i64, validity: *const c_void| {
        array_node(2, null_count, vec![validity, buf(&values)], Vec::new())
    };
    for (null_count, validity) in [
        (1, ptr::null()),
        (2, ptr::null()),
        (3, buf(&valid)),
        (-2, buf(&valid)),
    ] {
        let error = import_columns(vec![leaf("i", "c")], vec![column(null_count, validity)], 2)
            .unwrap_err();
        assert_eq!(
            error.code,
            goose_ir::ErrorCode::DataCorruption,
            "{null_count}"
        );
    }
    // An unknown null count without a bitmap means every slot is valid.
    let batch = import_columns(vec![leaf("i", "c")], vec![column(-1, ptr::null())], 2).unwrap();
    assert_eq!(batch.get_row(0), [ScalarValue::Int32(7)]);
    let batch = import_columns(vec![leaf("i", "c")], vec![column(-1, buf(&valid))], 2).unwrap();
    assert_eq!(batch.get_row(0), [ScalarValue::Null(DataType::Int32)]);
    assert_eq!(batch.get_row(1), [ScalarValue::Int32(8)]);

    // The parent struct of the batch follows the same rule.
    let schema = field_node("+s", "", vec![leaf("i", "c")], None);
    let mut array = array_node(2, 1, vec![ptr::null()], vec![column(0, ptr::null())]);
    // SAFETY: All descriptors and buffers outlive the call.
    let error = unsafe { import_arrow_batch(&schema.raw, &array.raw) }.unwrap_err();
    assert_eq!(error.code, goose_ir::ErrorCode::DataCorruption);
    array.raw.null_count = 0;
    // SAFETY: As above.
    unsafe { import_arrow_batch(&schema.raw, &array.raw) }.unwrap();
}

#[test]
fn import_views_bound_the_declared_buffer_count() {
    let long = b"an out-of-line view value";
    let inline = view(2, b"ok", 0, 0);
    // Only buffers that views reference are resolved, so a large real buffer table is cheap.
    let variadic = 1 << 16;
    let sizes = vec![0i64; variadic];
    let mut buffers = vec![ptr::null(); variadic + 3];
    buffers[1] = buf(&inline);
    buffers[variadic + 2] = buf(&sizes);
    let batch = import_columns(
        vec![leaf("vu", "c")],
        vec![array_node(1, 0, buffers, Vec::new())],
        1,
    )
    .unwrap();
    assert_eq!(batch.get_row(0), [ScalarValue::Utf8("ok".into())]);

    // A declared count beyond the 32-bit buffer index space is rejected before any read.
    for n_buffers in [i32::MAX as i64 + 4, i64::MAX] {
        let mut column = array_node(1, 0, vec![ptr::null(), buf(&inline)], Vec::new());
        column.raw.n_buffers = n_buffers;
        let error = import_columns(vec![leaf("vu", "c")], vec![column], 1).unwrap_err();
        assert_eq!(error.code, goose_ir::ErrorCode::DataCorruption);
    }

    // A view naming a buffer past the declared count is rejected.
    let missing = view(long.len() as i32, long, 1, 0);
    let sizes = [long.len() as i64];
    let column = array_node(
        1,
        0,
        vec![ptr::null(), buf(&missing), buf(long), buf(&sizes)],
        Vec::new(),
    );
    let error = import_columns(vec![leaf("vz", "c")], vec![column], 1).unwrap_err();
    assert_eq!(error.code, goose_ir::ErrorCode::DataCorruption);
}

#[test]
fn exported_descriptors_survive_moves_and_reimport() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("n", DataType::Null, true),
    ]));
    let batch = RowVector::new(
        schema,
        vec![
            Vector::from_scalars(
                &DataType::Int64,
                &[ScalarValue::Int64(4), ScalarValue::Null(DataType::Int64)],
            )
            .unwrap(),
            Vector::from_scalars(
                &DataType::Utf8,
                &[
                    ScalarValue::Null(DataType::Utf8),
                    ScalarValue::Utf8("ok".into()),
                ],
            )
            .unwrap(),
            Vector::new_null(DataType::Null, 2),
        ],
    )
    .unwrap();
    let (schema, array) = export_arrow_batch(&batch).unwrap();
    // Moving the descriptors must not invalidate the pointers into their private state.
    let moved = Box::new((schema, array));
    let (schema, array) = *moved;
    assert_eq!(schema.n_children, 3);
    assert_eq!(array.n_children, 3);
    let Vector::Flat(FlatVector::Int64 { values, .. }) = batch.column(0) else {
        panic!("expected a flat primitive column");
    };
    // SAFETY: Child zero is a live primitive export with its values in slot one.
    let exported = unsafe { *(**array.children).buffers.add(1) };
    assert_eq!(exported, buf(values.as_slice()));
    // SAFETY: The exporter keeps every child descriptor alive until release.
    let child = unsafe { &**array.children.add(1) };
    assert_eq!(child.n_buffers, 3);
    assert_eq!(child.null_count, 1);
    // SAFETY: Both descriptors originate in the exporter and remain alive through import.
    let imported = unsafe { import_arrow_batch(&schema, &array) }.unwrap();
    for row in 0..2 {
        assert_eq!(imported.get_row(row), batch.get_row(row));
    }
    let (mut schema, mut array) = (schema, array);
    drop(std::mem::take(&mut schema));
    drop(std::mem::take(&mut array));
    assert!(schema.is_released() && array.is_released());
}

mod export_tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use goose_io::IoError;
    use goose_io::arrow_ffi::*;
    use goose_io::test_utils::arrow_ffi::ERRNO_EIO;
    use goose_io::test_utils::arrow_ffi::export::*;
    use goose_ir::Schema;
    use goose_vector::RowVector;

    struct TrackedIterator {
        calls: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
        fail: bool,
    }

    impl Iterator for TrackedIterator {
        type Item = exn::Result<RowVector, IoError>;

        fn next(&mut self) -> Option<Self::Item> {
            match self.calls.fetch_add(1, Ordering::Relaxed) {
                0 => Some(Ok(RowVector::empty(Arc::new(Schema::empty())))),
                1 if self.fail => Some(Err(IoError::internal("Iterator failed").into())),
                _ => None,
            }
        }
    }

    impl Drop for TrackedIterator {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Relaxed);
        }
    }

    #[test]
    fn arrow_stream_pulls_one_batch_and_releases_source_on_terminal_next() {
        for fail in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let dropped = Arc::new(AtomicBool::new(false));
            let mut stream = export_arrow_stream_from_iter(
                Schema::empty(),
                TrackedIterator {
                    calls: Arc::clone(&calls),
                    dropped: Arc::clone(&dropped),
                    fail,
                },
            );
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            let mut array = ArrowArray::empty();
            // SAFETY: the stream and output slot use Goose's Arrow C layout.
            assert_eq!(unsafe { stream_get_next(&mut stream, &mut array) }, 0);
            assert!(!array.is_released());
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert!(!dropped.load(Ordering::Relaxed));
            drop(array);

            let mut end = ArrowArray::empty();
            // SAFETY: end is an empty output slot and stream remains valid.
            let code = unsafe { stream_get_next(&mut stream, &mut end) };
            assert_eq!(code, if fail { ERRNO_EIO } else { 0 });
            assert!(end.is_released());
            assert!(dropped.load(Ordering::Relaxed));
            // SAFETY: the terminal callback leaves a valid reusable empty slot.
            assert_eq!(unsafe { stream_get_next(&mut stream, &mut end) }, 0);
            assert_eq!(calls.load(Ordering::Relaxed), 2);
        }
    }
}

#[test]
fn arrow_buffers_accept_unaligned_slices_and_null_empty_storage() {
    let mut bytes = [0u8; 16];
    let start = usize::from(bytes.as_ptr().cast::<i32>().is_aligned());
    let bytes = &mut bytes[start..];
    for (i, value) in [0i32, 1, 3].into_iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&value.to_ne_bytes());
    }
    let mut ints = array_node(1, 0, vec![ptr::null(), buf(bytes)], vec![]);
    ints.raw.offset = 1;
    let mut text = array_node(1, 0, vec![ptr::null(), buf(bytes), buf(b"abc")], vec![]);
    text.raw.offset = 1;
    let row = import_columns(vec![leaf("i", "i"), leaf("u", "s")], vec![ints, text], 1).unwrap();
    assert_eq!(
        row.get_row(0),
        [ScalarValue::Int32(1), ScalarValue::Utf8("bc".into())]
    );

    for format in ["i", "b", "u", "vu", "w:4"] {
        let empty = array_node(0, 0, vec![ptr::null(); 3], vec![]);
        assert_eq!(
            import_columns(vec![leaf(format, "x")], vec![empty], 0)
                .unwrap()
                .num_rows,
            0
        );
    }
}

#[test]
fn arrow_rejects_invalid_counts_and_cleared_descriptors() {
    for count in [-1, i64::MAX] {
        let mut field = leaf("i", "x");
        field.raw.n_children = count;
        assert!(import_columns(vec![field], vec![int32_column(&[1])], 1).is_err());
        for children in [true, false] {
            let mut column = int32_column(&[1]);
            if children {
                column.raw.n_children = count;
            } else {
                column.raw.n_buffers = count;
            }
            assert!(import_columns(vec![leaf("i", "x")], vec![column], 1).is_err());
        }
    }
    let schema = export_arrow_schema(&Schema::new(vec![])).unwrap();
    // SAFETY: Both slots are initialized and contain no child or data pointers.
    assert!(unsafe { import_arrow_batch(&schema, &ArrowArray::empty()) }.is_err());
}

#[test]
fn arrow_borrowed_null_parameter_child_with_zero_buffers_imports_cleanly() {
    let mut null_col = array_node(1, 1, vec![], vec![]);
    null_col.raw.buffers = ptr::null_mut();
    null_col.raw.children = ptr::null_mut();
    assert!(null_col.raw.is_released());
    assert!(null_col.raw.buffers.is_null());
    assert!(null_col.raw.children.is_null());

    let schema = field_node("+s", "", vec![leaf("i", "n"), leaf("n", "z")], None);
    let row = array_node(1, 0, vec![ptr::null()], vec![int32_column(&[42]), null_col]);
    // SAFETY: `schema` and `row` own their borrowed Arrow C descriptors and buffers for this call.
    let params = unsafe { import_arrow_parameter_row(&schema.raw, &row.raw) }.unwrap();
    assert_eq!(params.num_rows, 1);
    assert_eq!(
        params.get_row(0),
        [ScalarValue::Int32(42), ScalarValue::Null(DataType::Null)]
    );
}

fn encode_arrow_c_metadata(pairs: &[(&str, &str)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(pairs.len() as i32).to_ne_bytes());
    for (k, v) in pairs {
        out.extend_from_slice(&(k.len() as i32).to_ne_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&(v.len() as i32).to_ne_bytes());
        out.extend_from_slice(v.as_bytes());
    }
    out
}

#[test]
fn arrow_c_variant_bin_sliced_binary_large_binary_view_and_nested_extension_check() {
    use goose_io::arrow_ffi::{
        ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, VARIANT_BIN_EXTENSION_METADATA_V1,
        VARIANT_BIN_EXTENSION_NAME, import_arrow_schema,
    };
    use goose_ir::variant::VariantValue;

    let valid_meta = encode_arrow_c_metadata(&[
        (ARROW_EXTENSION_NAME_KEY, VARIANT_BIN_EXTENSION_NAME),
        (
            ARROW_EXTENSION_METADATA_KEY,
            VARIANT_BIN_EXTENSION_METADATA_V1,
        ),
    ]);
    let big_prefix = VariantValue::binary(&vec![0x77; 16_384]).unwrap();
    let target_a = VariantValue::date32(19_800);
    let target_b = VariantValue::binary(&[0xde, 0xad]).unwrap();

    // Build concatenated data buffer with 2 large 16 KiB prefix rows + 3 sliced rows:
    // row 0: big_prefix, row 1: big_prefix, row 2: target_a, row 3: NULL, row 4: target_b.
    let mut data = Vec::new();
    let mut off32 = vec![0i32];
    let mut off64 = vec![0i64];
    for bytes in [
        big_prefix.as_bytes(),
        big_prefix.as_bytes(),
        target_a.as_bytes(),
        &[],
        target_b.as_bytes(),
    ] {
        data.extend_from_slice(bytes);
        off32.push(data.len() as i32);
        off64.push(data.len() as i64);
    }
    // Validity bitmap for 5 rows: bits 0,1,2,4 valid; bit 3 null -> 0b10111 = 0x17.
    let validity = [0x17u8];

    // 1. P2-6: Sliced Binary (`z`) with offset = 2, length = 3.
    {
        let mut field = leaf("z", "v");
        field.raw.metadata = valid_meta.as_ptr().cast();
        let mut col = array_node(3, 1, vec![buf(&validity), buf(&off32), buf(&data)], vec![]);
        col.raw.offset = 2;
        let batch = import_columns(vec![field], vec![col], 3).unwrap();
        assert_eq!(batch.get_row(0), [ScalarValue::Variant(target_a.clone())]);
        assert_eq!(batch.get_row(1), [ScalarValue::Null(DataType::Variant)]);
        assert_eq!(batch.get_row(2), [ScalarValue::Variant(target_b.clone())]);
        if let Vector::Flat(FlatVector::Variant { arena, .. }) = &batch.columns[0] {
            assert!(
                arena.len() < 512,
                "sliced Binary Variant arena must not preallocate prefix offset, got {} bytes",
                arena.len()
            );
        } else {
            panic!("expected FlatVector::Variant");
        }
    }

    // 2. P2-6: Sliced LargeBinary (`Z`) with offset = 2, length = 3.
    {
        let mut field = leaf("Z", "v");
        field.raw.metadata = valid_meta.as_ptr().cast();
        let mut col = array_node(3, 1, vec![buf(&validity), buf(&off64), buf(&data)], vec![]);
        col.raw.offset = 2;
        let batch = import_columns(vec![field], vec![col], 3).unwrap();
        assert_eq!(batch.get_row(0), [ScalarValue::Variant(target_a.clone())]);
        assert_eq!(batch.get_row(1), [ScalarValue::Null(DataType::Variant)]);
        assert_eq!(batch.get_row(2), [ScalarValue::Variant(target_b.clone())]);
        if let Vector::Flat(FlatVector::Variant { arena, .. }) = &batch.columns[0] {
            assert!(
                arena.len() < 512,
                "sliced LargeBinary Variant arena must not preallocate prefix offset, got {} bytes",
                arena.len()
            );
        } else {
            panic!("expected FlatVector::Variant");
        }
    }

    // 3. P2-6: Sliced BinaryView (`vz`) with offset = 2, length = 3 referencing a 32 KiB slab!
    {
        let mut field = leaf("vz", "v");
        field.raw.metadata = valid_meta.as_ptr().cast();
        let mut slab = Vec::new();
        slab.extend_from_slice(big_prefix.as_bytes());
        let off_a = slab.len() as i32;
        slab.extend_from_slice(target_a.as_bytes());
        let off_b = slab.len() as i32;
        slab.extend_from_slice(target_b.as_bytes());
        let slab_sizes = [slab.len() as i64];
        let views = [
            view(
                big_prefix.as_bytes().len() as i32,
                big_prefix.as_bytes(),
                0,
                0,
            ),
            view(
                big_prefix.as_bytes().len() as i32,
                big_prefix.as_bytes(),
                0,
                0,
            ),
            view(
                target_a.as_bytes().len() as i32,
                target_a.as_bytes(),
                0,
                off_a,
            ),
            [0u8; 16],
            view(
                target_b.as_bytes().len() as i32,
                target_b.as_bytes(),
                0,
                off_b,
            ),
        ];
        let mut col = array_node(
            3,
            1,
            vec![buf(&validity), buf(&views), buf(&slab), buf(&slab_sizes)],
            vec![],
        );
        col.raw.offset = 2;
        let batch = import_columns(vec![field], vec![col], 3).unwrap();
        assert_eq!(batch.get_row(0), [ScalarValue::Variant(target_a.clone())]);
        assert_eq!(batch.get_row(1), [ScalarValue::Null(DataType::Variant)]);
        assert_eq!(batch.get_row(2), [ScalarValue::Variant(target_b.clone())]);
        if let Vector::Flat(FlatVector::Variant { arena, .. }) = &batch.columns[0] {
            assert!(
                arena.len() < 512,
                "sliced BinaryView Variant arena must not copy unreferenced slab bytes, got {} bytes",
                arena.len()
            );
        } else {
            panic!("expected FlatVector::Variant");
        }
    }

    // 4. P2-7: Shared-entry 68-byte Variant payload MUST be rejected identically by C Stream!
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
        let mut field = leaf("z", "v");
        field.raw.metadata = valid_meta.as_ptr().cast();
        let offsets = [0i32, crafted.len() as i32];
        let col = array_node(
            1,
            0,
            vec![ptr::null(), buf(&offsets), buf(&crafted)],
            vec![],
        );
        assert!(
            import_columns(vec![field], vec![col], 1).is_err(),
            "Arrow C Stream must reject the same 68-byte shared-entry Variant as validate_deep()"
        );
    }

    // 5. P2-8: `+s` struct tagged `goose.variant_bin` v2 MUST be rejected BEFORE nested dispatch!
    {
        let bad_meta = encode_arrow_c_metadata(&[
            (ARROW_EXTENSION_NAME_KEY, VARIANT_BIN_EXTENSION_NAME),
            (ARROW_EXTENSION_METADATA_KEY, r#"{"version":2}"#),
        ]);
        let mut bad_struct = field_node("+s", "bad", vec![leaf("l", "x")], None);
        bad_struct.raw.metadata = bad_meta.as_ptr().cast();
        let root = field_node("+s", "", vec![bad_struct], None);
        let err = unsafe { import_arrow_schema(&root.raw) }.unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::DataCorruption);
        assert!(
            err.to_string()
                .contains("goose.variant_bin requires binary"),
            "expected storage type rejection before nested dispatch, got {err}"
        );
    }
}

struct SingleBatchStream {
    schema: SchemaNode,
    batch: ArrayNode,
    emitted: bool,
}

std::thread_local! {
    static ACTIVE_SINGLE_BATCH_STREAM: std::cell::RefCell<Option<SingleBatchStream>> =
        const { std::cell::RefCell::new(None) };
}

unsafe extern "C" fn noop_schema_release(schema: *mut ArrowSchema) {
    unsafe { schema.write(ArrowSchema::empty()) };
}

unsafe extern "C" fn noop_array_release(array: *mut ArrowArray) {
    unsafe { array.write(ArrowArray::empty()) };
}

unsafe extern "C" fn single_batch_get_schema(
    _stream: *mut ArrowArrayStream,
    out: *mut ArrowSchema,
) -> std::os::raw::c_int {
    ACTIVE_SINGLE_BATCH_STREAM.with(|slot| {
        let borrow = slot.borrow();
        let state = borrow.as_ref().expect("active single batch stream");
        let mut raw =
            unsafe { ArrowSchema::from_raw_for_test(noop_schema_release, ptr::null_mut()) };
        raw.format = state.schema.raw.format;
        raw.name = state.schema.raw.name;
        raw.metadata = state.schema.raw.metadata;
        raw.flags = state.schema.raw.flags;
        raw.n_children = state.schema.raw.n_children;
        raw.children = state.schema.raw.children;
        raw.dictionary = state.schema.raw.dictionary;
        unsafe { ptr::write(out, raw) };
    });
    0
}

unsafe extern "C" fn single_batch_get_next(
    _stream: *mut ArrowArrayStream,
    out: *mut ArrowArray,
) -> std::os::raw::c_int {
    ACTIVE_SINGLE_BATCH_STREAM.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let state = borrow.as_mut().expect("active single batch stream");
        if !state.emitted {
            state.emitted = true;
            let mut raw =
                unsafe { ArrowArray::from_raw_for_test(noop_array_release, ptr::null_mut()) };
            raw.length = state.batch.raw.length;
            raw.null_count = state.batch.raw.null_count;
            raw.offset = state.batch.raw.offset;
            raw.n_buffers = state.batch.raw.n_buffers;
            raw.buffers = state.batch.raw.buffers;
            raw.n_children = state.batch.raw.n_children;
            raw.children = state.batch.raw.children;
            raw.dictionary = state.batch.raw.dictionary;
            unsafe { ptr::write(out, raw) };
        } else {
            unsafe { ptr::write(out, ArrowArray::empty()) };
        }
    });
    0
}

unsafe extern "C" fn single_batch_get_last_error(
    _stream: *mut ArrowArrayStream,
) -> *const std::os::raw::c_char {
    ptr::null()
}

unsafe extern "C" fn single_batch_release(stream: *mut ArrowArrayStream) {
    ACTIVE_SINGLE_BATCH_STREAM.with(|slot| {
        *slot.borrow_mut() = None;
    });
    unsafe { stream.write(ArrowArrayStream::empty()) };
}

fn mark_schema_live(node: &mut SchemaNode) {
    let mut live = unsafe { ArrowSchema::from_raw_for_test(noop_schema_release, ptr::null_mut()) };
    live.format = node.raw.format;
    live.name = node.raw.name;
    live.metadata = node.raw.metadata;
    live.flags = node.raw.flags;
    live.n_children = node.raw.n_children;
    live.children = node.raw.children;
    live.dictionary = node.raw.dictionary;
    node.raw = live;
    for child in &mut node._children {
        mark_schema_live(child);
    }
    if let Some(dict) = node._dictionary.as_mut() {
        mark_schema_live(dict);
    }
}

fn mark_array_live(node: &mut ArrayNode) {
    let mut live = unsafe { ArrowArray::from_raw_for_test(noop_array_release, ptr::null_mut()) };
    live.length = node.raw.length;
    live.null_count = node.raw.null_count;
    live.offset = node.raw.offset;
    live.n_buffers = node.raw.n_buffers;
    live.buffers = node.raw.buffers;
    live.n_children = node.raw.n_children;
    live.children = node.raw.children;
    live.dictionary = node.raw.dictionary;
    node.raw = live;
    for child in &mut node._children {
        mark_array_live(child);
    }
    if let Some(dict) = node._dictionary.as_mut() {
        mark_array_live(dict);
    }
}

fn single_batch_stream(mut schema: SchemaNode, mut batch: ArrayNode) -> ArrowArrayStream {
    mark_schema_live(&mut schema);
    mark_array_live(&mut batch);
    ACTIVE_SINGLE_BATCH_STREAM.with(|slot| {
        *slot.borrow_mut() = Some(SingleBatchStream {
            schema,
            batch,
            emitted: false,
        });
    });
    let mut stream =
        unsafe { ArrowArrayStream::from_raw_for_test(single_batch_release, ptr::null_mut()) };
    stream.get_schema = Some(single_batch_get_schema);
    stream.get_next = Some(single_batch_get_next);
    stream.get_last_error = Some(single_batch_get_last_error);
    stream
}

#[test]
fn arrow_c_stream_preallocation_budget_rejects_nested_and_rounded_descriptor_overflows() {
    use goose_io::arrow_ffi::{
        ARROW_EXTENSION_METADATA_KEY, ARROW_EXTENSION_NAME_KEY, VARIANT_BIN_EXTENSION_METADATA_V1,
        VARIANT_BIN_EXTENSION_NAME, import_arrow_stream_with_limit,
    };

    let one_mib = vec![0x55u8; 1024 * 1024];
    let bin_offsets = [0i32, one_mib.len() as i32];

    // 1. 1-row List<Binary> (1 MiB) under 16 KiB MUST fail pre-allocation check (check callback
    //    is NEVER invoked)!
    {
        let item_schema = leaf("z", "item");
        let list_schema = field_node("+l", "lb", vec![item_schema], None);
        let root_schema = field_node("+s", "", vec![list_schema], None);

        let item_arr = array_node(
            1,
            0,
            vec![ptr::null(), buf(&bin_offsets), buf(&one_mib)],
            vec![],
        );
        let list_offsets = [0i32, 1];
        let list_arr = array_node(1, 0, vec![ptr::null(), buf(&list_offsets)], vec![item_arr]);
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![list_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(16 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(
            err.code,
            goose_ir::ErrorCode::MemoryLimitExceeded,
            "unexpected error for List<Binary>: {err}"
        );
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "expected pre-allocation rejection for List<Binary>, got {err}"
        );
        assert!(
            !post_check_called,
            "post-materialization check must NOT run when pre-allocation check rejects List<Binary>"
        );
    }

    // 2. 1-row Struct { b: Binary } (1 MiB) under 16 KiB MUST fail pre-allocation check!
    {
        let child_schema = leaf("z", "b");
        let struct_schema = field_node("+s", "st", vec![child_schema], None);
        let root_schema = field_node("+s", "", vec![struct_schema], None);

        let child_arr = array_node(
            1,
            0,
            vec![ptr::null(), buf(&bin_offsets), buf(&one_mib)],
            vec![],
        );
        let struct_arr = array_node(1, 0, vec![ptr::null()], vec![child_arr]);
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![struct_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(16 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(
            err.code,
            goose_ir::ErrorCode::MemoryLimitExceeded,
            "unexpected error for List<Binary>: {err}"
        );
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "expected pre-allocation rejection for Struct<Binary>, got {err}"
        );
        assert!(!post_check_called);
    }

    // 3. 8,193 SQL NULL Binary Variant rows (0 payload bytes; 8193 * 8 = 65,544 B logical slices
    //    -> 131,072 B aligned allocation) under 96 KiB MUST fail pre-allocation check!
    {
        let valid_meta = encode_arrow_c_metadata(&[
            (ARROW_EXTENSION_NAME_KEY, VARIANT_BIN_EXTENSION_NAME),
            (
                ARROW_EXTENSION_METADATA_KEY,
                VARIANT_BIN_EXTENSION_METADATA_V1,
            ),
        ]);
        let mut v_field = leaf("z", "v");
        v_field.raw.metadata = valid_meta.as_ptr().cast();
        let root_schema = field_node("+s", "", vec![v_field], None);

        let rows = 8193usize;
        let all_null_bitmap = vec![0u8; rows.div_ceil(8)];
        let offsets = vec![0i32; rows + 1];
        let empty_data: [u8; 0] = [];
        let col_arr = array_node(
            rows as i64,
            rows as i64,
            vec![buf(&all_null_bitmap), buf(&offsets), buf(&empty_data)],
            vec![],
        );
        let root_arr = array_node(rows as i64, 0, vec![ptr::null()], vec![col_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(96 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(
            err.code,
            goose_ir::ErrorCode::MemoryLimitExceeded,
            "unexpected error for 8193 SQL NULL Variant rows: {err}"
        );
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "expected pre-allocation rejection for 8193 SQL NULL Variant rows under 96 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 4. 4,097 empty BinaryView (`vz`) rows (4097 * 16 = 65,552 B logical -> 131,072 B aligned
    //    StringView allocation) under 96 KiB MUST fail pre-allocation check!
    {
        let root_schema = field_node("+s", "", vec![leaf("vz", "b")], None);
        let rows = 4097usize;
        let views = vec![[0u8; 16]; rows];
        let sizes: [i64; 0] = [];
        let col_arr = array_node(
            rows as i64,
            0,
            vec![ptr::null(), buf(&views), buf(&sizes)],
            vec![],
        );
        let root_arr = array_node(rows as i64, 0, vec![ptr::null()], vec![col_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(96 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(
            err.code,
            goose_ir::ErrorCode::MemoryLimitExceeded,
            "unexpected error for 4097 empty BinaryView rows: {err}"
        );
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "expected pre-allocation rejection for 4097 BinaryView rows under 96 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 5. Round 4/5 P1: 8,192 rows of `goose.variant_json` (7,282 x "0" + 910 SQL NULL) allocate
    //    66,560 B desc/bitmap + 131,072 B builder Vec + 131,072 B aligned arena = 328,704 B peak
    //    -> MUST fail pre-allocation check under BOTH 184 KiB AND 296 KiB!
    for limit in [184 * 1024, 296 * 1024] {
        let json_meta =
            encode_arrow_c_metadata(&[(ARROW_EXTENSION_NAME_KEY, VARIANT_EXTENSION_NAME)]);
        let mut j_field = leaf("u", "j");
        j_field.raw.metadata = json_meta.as_ptr().cast();
        let root_schema = field_node("+s", "", vec![j_field], None);

        let rows = 8192usize;
        let valid_rows = 7282usize;
        let mut bitmap = vec![0u8; rows.div_ceil(8)];
        let mut data = Vec::with_capacity(valid_rows);
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0i32);
        for i in 0..rows {
            if i < valid_rows {
                bitmap[i / 8] |= 1 << (i % 8);
                data.push(b'0');
            }
            offsets.push(data.len() as i32);
        }
        let col_arr = array_node(
            rows as i64,
            (rows - valid_rows) as i64,
            vec![buf(&bitmap), buf(&offsets), buf(&data)],
            vec![],
        );
        let root_arr = array_node(rows as i64, 0, vec![ptr::null()], vec![col_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(limit), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(
            err.code,
            goose_ir::ErrorCode::MemoryLimitExceeded,
            "unexpected error for 8192 JSON Variant rows under {} KiB: {err}",
            limit / 1024
        );
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "expected pre-allocation rejection for 8192 JSON Variant rows under {} KiB, got {err}",
            limit / 1024
        );
        assert!(!post_check_called);
    }

    // 6. Round 4 P2-5: List / Struct / Map referencing 64x the same 1 KiB Dictionary<Binary>
    //    entry expand to ~131 KiB retained -> ALL THREE MUST fail pre-allocation check under 16 KiB!
    {
        let one_kib = vec![0xab_u8; 1024];
        let dict_offsets = [0i32, one_kib.len() as i32];
        let codes = vec![0i32; 64];
        let make_dict_arr = || {
            let dict_values = array_node(
                1,
                0,
                vec![ptr::null(), buf(&dict_offsets), buf(&one_kib)],
                vec![],
            );
            let mut arr = array_node(64, 0, vec![ptr::null(), buf(&codes)], vec![]);
            arr._dictionary = Some(Box::new(dict_values));
            arr.raw.dictionary = ptr::from_mut(&mut arr._dictionary.as_mut().unwrap().raw);
            arr
        };

        // 6a. List<Dict<Binary>> (1 list row of 64 repeated 1 KiB entries)
        {
            let dict_field = field_node("i", "item", vec![], Some(leaf("z", "")));
            let list_schema = field_node("+l", "ld", vec![dict_field], None);
            let root_schema = field_node("+s", "", vec![list_schema], None);
            let list_offsets = [0i32, 64];
            let list_arr = array_node(
                1,
                0,
                vec![ptr::null(), buf(&list_offsets)],
                vec![make_dict_arr()],
            );
            let root_arr = array_node(1, 0, vec![ptr::null()], vec![list_arr]);
            let mut stream = single_batch_stream(root_schema, root_arr);
            let mut post_check_called = false;
            let err = unsafe {
                import_arrow_stream_with_limit(&mut stream, Some(16 * 1024), |_| {
                    post_check_called = true;
                    Ok(())
                })
            }
            .unwrap_err();
            assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
            assert!(
                err.message
                    .contains("Arrow C Stream batch requires at least"),
                "expected pre-allocation rejection for List<Dict<Binary>>, got {err}"
            );
            assert!(!post_check_called);
        }

        // 6b. Struct { d: Dict<Binary> } (64 rows)
        {
            let dict_field = field_node("i", "d", vec![], Some(leaf("z", "")));
            let struct_schema = field_node("+s", "sd", vec![dict_field], None);
            let root_schema = field_node("+s", "", vec![struct_schema], None);
            let struct_arr = array_node(64, 0, vec![ptr::null()], vec![make_dict_arr()]);
            let root_arr = array_node(64, 0, vec![ptr::null()], vec![struct_arr]);
            let mut stream = single_batch_stream(root_schema, root_arr);
            let mut post_check_called = false;
            let err = unsafe {
                import_arrow_stream_with_limit(&mut stream, Some(16 * 1024), |_| {
                    post_check_called = true;
                    Ok(())
                })
            }
            .unwrap_err();
            assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
            assert!(
                err.message
                    .contains("Arrow C Stream batch requires at least"),
                "expected pre-allocation rejection for Struct<Dict<Binary>>, got {err}"
            );
            assert!(!post_check_called);
        }

        // 6c. Map<Int32, Dict<Binary>> (1 map row of 64 entries)
        {
            let key_field = leaf("i", "key");
            let val_field = field_node("i", "value", vec![], Some(leaf("z", "")));
            let entries_field = field_node("+s", "entries", vec![key_field, val_field], None);
            let map_schema = field_node("+m", "md", vec![entries_field], None);
            let root_schema = field_node("+s", "", vec![map_schema], None);
            let keys: Vec<i32> = (0..64).collect();
            let key_arr = int32_column(&keys);
            let entries_arr = array_node(64, 0, vec![ptr::null()], vec![key_arr, make_dict_arr()]);
            let map_offsets = [0i32, 64];
            let map_arr = array_node(
                1,
                0,
                vec![ptr::null(), buf(&map_offsets)],
                vec![entries_arr],
            );
            let root_arr = array_node(1, 0, vec![ptr::null()], vec![map_arr]);
            let mut stream = single_batch_stream(root_schema, root_arr);
            let mut post_check_called = false;
            let err = unsafe {
                import_arrow_stream_with_limit(&mut stream, Some(16 * 1024), |_| {
                    post_check_called = true;
                    Ok(())
                })
            }
            .unwrap_err();
            assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
            assert!(
                err.message
                    .contains("Arrow C Stream batch requires at least"),
                "expected pre-allocation rejection for Map<Int32, Dict<Binary>>, got {err}"
            );
            assert!(!post_check_called);
        }
    }

    // 7. Round 4 P2-5: BinaryView (`vz`) with 64 separate 16 B slabs allocates 64 * 512 B =
    //    32,768 B in aligned slab buffers -> MUST fail pre-allocation check under 16 KiB!
    {
        let root_schema = field_node("+s", "", vec![leaf("vz", "b")], None);
        let slabs: Vec<[u8; 16]> = (0..64u8).map(|i| [i; 16]).collect();
        let sizes = vec![16i64; 64];
        let views: Vec<[u8; 16]> = (0..64usize)
            .map(|k| view(16, &slabs[k], k as i32, 0))
            .collect();
        let mut buffers = Vec::with_capacity(67);
        buffers.push(ptr::null());
        buffers.push(buf(&views));
        for slab in &slabs {
            buffers.push(buf(slab));
        }
        buffers.push(buf(&sizes));
        let col_arr = array_node(64, 0, buffers, vec![]);
        let root_arr = array_node(64, 0, vec![ptr::null()], vec![col_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(16 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "expected pre-allocation rejection for 64 separate 16 B BinaryView slabs under 16 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 8. Round 4/5 P2-5: 16-level nested `List<Int32>` (1 row) MUST stay linear in depth,
    //    reject under 12 KiB (16 live builders >= 16,640 B), and SUCCEED under 64 MiB!
    {
        let make_deep_list = || {
            let mut schema_node = leaf("i", "item");
            let mut arr_node = int32_column(&[42]);
            let list_offsets: &'static [i32; 2] = &[0, 1];
            for level in 0..16 {
                let name = if level == 15 { "deep" } else { "item" };
                schema_node = field_node("+l", name, vec![schema_node], None);
                arr_node = array_node(1, 0, vec![ptr::null(), buf(list_offsets)], vec![arr_node]);
            }
            (
                field_node("+s", "", vec![schema_node], None),
                array_node(1, 0, vec![ptr::null()], vec![arr_node]),
            )
        };
        let (s1, a1) = make_deep_list();
        let mut stream = single_batch_stream(s1, a1);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(12 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "16 live List builders must fail pre-allocation check under 12 KiB, got {err}"
        );
        assert!(!post_check_called);

        let (s2, a2) = make_deep_list();
        let mut stream = single_batch_stream(s2, a2);
        let (schema, batches) = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(64 * 1024 * 1024), |_| Ok(()))
        }
        .expect("16-level nested List<Int32> (1 row) must succeed cleanly under 64 MiB");
        assert_eq!(schema.len(), 1);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows, 1);
    }

    // 9. Round 5/7 P1-2: Map with 40 rows x 42 distinct Dictionary<Int64> keys starting at
    //    i64::MIN (formatted as 20-byte strings -> 131,584 B retained, ~269 KiB peak) MUST fail
    //    pre-allocation check under 120 KiB and 160 KiB, while keys 0..41 (~147 KiB peak) MUST
    //    SUCCEED under 160 KiB!
    {
        let run_map_int64_dict = |base: i64, limit: usize| {
            let dict_vals: Vec<i64> = (0..42).map(|k| base + k).collect();
            let mut codes = Vec::with_capacity(40 * 42);
            for _ in 0..40 {
                for k in 0..42i32 {
                    codes.push(k);
                }
            }
            let dict_arr_vals = array_node(42, 0, vec![ptr::null(), buf(&dict_vals)], vec![]);
            let mut key_arr = array_node(40 * 42, 0, vec![ptr::null(), buf(&codes)], vec![]);
            key_arr._dictionary = Some(Box::new(dict_arr_vals));
            key_arr.raw.dictionary = ptr::from_mut(&mut key_arr._dictionary.as_mut().unwrap().raw);

            let val_arr = array_node(40 * 42, 40 * 42, vec![], vec![]);
            let entries_arr = array_node(40 * 42, 0, vec![ptr::null()], vec![key_arr, val_arr]);
            let map_offsets: Vec<i32> = (0..=40).map(|r| r * 42).collect();
            let map_arr = array_node(
                40,
                0,
                vec![ptr::null(), buf(&map_offsets)],
                vec![entries_arr],
            );
            let root_arr = array_node(40, 0, vec![ptr::null()], vec![map_arr]);

            let key_field = field_node("i", "key", vec![], Some(leaf("l", "")));
            let val_field = leaf("n", "value");
            let entries_field = field_node("+s", "entries", vec![key_field, val_field], None);
            let map_schema = field_node("+m", "m", vec![entries_field], None);
            let root_schema = field_node("+s", "", vec![map_schema], None);

            let mut stream = single_batch_stream(root_schema, root_arr);
            let mut post_check_called = false;
            let res = unsafe {
                import_arrow_stream_with_limit(&mut stream, Some(limit), |_| {
                    post_check_called = true;
                    Ok(())
                })
            };
            (res, post_check_called)
        };

        for limit in [120 * 1024, 160 * 1024] {
            let (min_res, post_called) = run_map_int64_dict(i64::MIN, limit);
            let err = min_res.unwrap_err();
            assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
            assert!(
                err.message
                    .contains("Arrow C Stream batch requires at least"),
                "Map<Dict<Int64(i64::MIN..)>, Null> must fail pre-allocation under {} KiB, got {err}",
                limit / 1024
            );
            assert!(!post_called);
        }

        let (small_res, _) = run_map_int64_dict(0, 160 * 1024);
        let (_, batches) =
            small_res.expect("Map<Dict<Int64(0..41)>, Null> must succeed cleanly under 160 KiB");
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows, 40);
    }

    // 10. Round 5 P2-3: `List<Dictionary<Null>>` (`n_buffers == 0` on dictionary values) MUST
    //     succeed cleanly under 64 MiB!
    {
        let dict_nulls = array_node(1, 1, vec![], vec![]);
        let codes = [0i32, 0];
        let mut dict_arr = array_node(2, 0, vec![ptr::null(), buf(&codes)], vec![]);
        dict_arr._dictionary = Some(Box::new(dict_nulls));
        dict_arr.raw.dictionary = ptr::from_mut(&mut dict_arr._dictionary.as_mut().unwrap().raw);
        let list_offsets = [0i32, 2];
        let list_arr = array_node(1, 0, vec![ptr::null(), buf(&list_offsets)], vec![dict_arr]);
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![list_arr]);

        let dict_field = field_node("i", "item", vec![], Some(leaf("n", "")));
        let list_schema = field_node("+l", "ln", vec![dict_field], None);
        let root_schema = field_node("+s", "", vec![list_schema], None);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let (_, batches) = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(64 * 1024 * 1024), |_| Ok(()))
        }
        .expect("List<Dictionary<Null>> must succeed cleanly under 64 MiB");
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows, 1);
    }

    // 11. Round 5 P2-3: NULL parent List / Struct / Map over 64x 1 KiB Dictionary<Binary> MUST
    //     skip masked-out children and SUCCEED cleanly under 16 KiB!
    {
        let one_kib = vec![0xcd_u8; 1024];
        let dict_offsets = [0i32, one_kib.len() as i32];
        let codes = vec![0i32; 64];
        let make_dict_arr = || {
            let dict_values = array_node(
                1,
                0,
                vec![ptr::null(), buf(&dict_offsets), buf(&one_kib)],
                vec![],
            );
            let mut arr = array_node(64, 0, vec![ptr::null(), buf(&codes)], vec![]);
            arr._dictionary = Some(Box::new(dict_values));
            arr.raw.dictionary = ptr::from_mut(&mut arr._dictionary.as_mut().unwrap().raw);
            arr
        };
        let all_null_1 = [0u8; 1];
        let all_null_64 = [0u8; 8];

        // 11a. NULL List row
        {
            let dict_field = field_node("i", "item", vec![], Some(leaf("z", "")));
            let list_schema = field_node("+l", "ld", vec![dict_field], None);
            let root_schema = field_node("+s", "", vec![list_schema], None);
            let list_offsets = [0i32, 64];
            let list_arr = array_node(
                1,
                1,
                vec![buf(&all_null_1), buf(&list_offsets)],
                vec![make_dict_arr()],
            );
            let root_arr = array_node(1, 0, vec![ptr::null()], vec![list_arr]);
            let mut stream = single_batch_stream(root_schema, root_arr);
            let (_, batches) =
                unsafe { import_arrow_stream_with_limit(&mut stream, Some(16 * 1024), |_| Ok(())) }
                    .expect("NULL List over 64x 1 KiB Dict<Binary> must succeed under 16 KiB");
            assert_eq!(batches[0].num_rows, 1);
        }

        // 11b. 64 NULL Struct rows
        {
            let dict_field = field_node("i", "d", vec![], Some(leaf("z", "")));
            let struct_schema = field_node("+s", "sd", vec![dict_field], None);
            let root_schema = field_node("+s", "", vec![struct_schema], None);
            let struct_arr = array_node(64, 64, vec![buf(&all_null_64)], vec![make_dict_arr()]);
            let root_arr = array_node(64, 0, vec![ptr::null()], vec![struct_arr]);
            let mut stream = single_batch_stream(root_schema, root_arr);
            let (_, batches) =
                unsafe { import_arrow_stream_with_limit(&mut stream, Some(16 * 1024), |_| Ok(())) }
                    .expect(
                        "64 NULL Struct rows over 1 KiB Dict<Binary> must succeed under 16 KiB",
                    );
            assert_eq!(batches[0].num_rows, 64);
        }

        // 11c. NULL Map row
        {
            let key_field = leaf("i", "key");
            let val_field = field_node("i", "value", vec![], Some(leaf("z", "")));
            let entries_field = field_node("+s", "entries", vec![key_field, val_field], None);
            let map_schema = field_node("+m", "md", vec![entries_field], None);
            let root_schema = field_node("+s", "", vec![map_schema], None);
            let keys: Vec<i32> = (0..64).collect();
            let key_arr = int32_column(&keys);
            let entries_arr = array_node(64, 0, vec![ptr::null()], vec![key_arr, make_dict_arr()]);
            let map_offsets = [0i32, 64];
            let map_arr = array_node(
                1,
                1,
                vec![buf(&all_null_1), buf(&map_offsets)],
                vec![entries_arr],
            );
            let root_arr = array_node(1, 0, vec![ptr::null()], vec![map_arr]);
            let mut stream = single_batch_stream(root_schema, root_arr);
            let (_, batches) =
                unsafe { import_arrow_stream_with_limit(&mut stream, Some(16 * 1024), |_| Ok(())) }
                    .expect("NULL Map over 64x 1 KiB Dict<Binary> must succeed under 16 KiB");
            assert_eq!(batches[0].num_rows, 1);
        }
    }

    // 12. Round 5 P2-4: 16 alternating layers of `List<Dictionary<...>>` MUST stay O(depth)
    //     (single-pass per schema node, NOT O(2^depth)) and complete in < 50 ms!
    {
        let list_offsets: &'static [i32; 2] = &[0, 1];
        let dict_code: &'static [i32; 1] = &[0];
        let mut schema_node = leaf("i", "item");
        let mut arr_node = int32_column(&[7]);
        for level in 0..16 {
            let dict_schema = field_node("i", "item", vec![], Some(schema_node));
            let mut dict_arr = array_node(1, 0, vec![ptr::null(), buf(dict_code)], vec![]);
            dict_arr._dictionary = Some(Box::new(arr_node));
            dict_arr.raw.dictionary =
                ptr::from_mut(&mut dict_arr._dictionary.as_mut().unwrap().raw);

            let name = if level == 15 { "alt" } else { "item" };
            schema_node = field_node("+l", name, vec![dict_schema], None);
            arr_node = array_node(1, 0, vec![ptr::null(), buf(list_offsets)], vec![dict_arr]);
        }
        let root_schema = field_node("+s", "", vec![schema_node], None);
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![arr_node]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let start = std::time::Instant::now();
        let err = unsafe { import_arrow_stream_with_limit(&mut stream, Some(1), |_| Ok(())) }
            .unwrap_err();
        let elapsed = start.elapsed();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            elapsed < std::time::Duration::from_millis(50),
            "16 alternating List<Dictionary<...>> layers must estimate in O(depth), took {elapsed:?}"
        );
    }

    // 13. Round 5 P2-5: 128 KiB BinaryView slab with 1,024 x 16 B views (utilization 12.5% < 25%)
    //     triggers `repack_sparse_slabs_opt()` overlap (>= 180,224 B peak) -> MUST fail
    //     pre-allocation check under 160 KiB!
    {
        let root_schema = field_node("+s", "", vec![leaf("vz", "b")], None);
        let slab = vec![0x33u8; 128 * 1024];
        let sizes = [slab.len() as i64];
        let views: Vec<[u8; 16]> = (0..1024usize)
            .map(|i| {
                let off = (i * 16) as i32;
                view(16, &slab[i * 16..i * 16 + 16], 0, off)
            })
            .collect();
        let col_arr = array_node(
            1024,
            0,
            vec![ptr::null(), buf(&views), buf(&slab), buf(&sizes)],
            vec![],
        );
        let root_arr = array_node(1024, 0, vec![ptr::null()], vec![col_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(160 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "sparse 128 KiB BinaryView slab repack overlap must fail pre-allocation under 160 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 14. Round 6 P1-1a: 20-layer alternating `List<Dictionary<...>>` starting from `[0, 1]` with
    //     per-layer `dict_idx = [0, 0, 1]` and `list_offsets = [0, 1, 3]` MUST stay exact (~33 KiB,
    //     NOT 182 MiB!) and SUCCEED cleanly under 64 MiB (and even 256 KiB)!
    {
        let list_offsets: &'static [i32; 3] = &[0, 1, 3];
        let dict_codes: &'static [i32; 3] = &[0, 0, 1];
        let mut schema_node = leaf("i", "item");
        let mut arr_node = int32_column(&[0, 1]);
        for level in 0..20 {
            let dict_schema = field_node("i", "item", vec![], Some(schema_node));
            let mut dict_arr = array_node(3, 0, vec![ptr::null(), buf(dict_codes)], vec![]);
            dict_arr._dictionary = Some(Box::new(arr_node));
            dict_arr.raw.dictionary =
                ptr::from_mut(&mut dict_arr._dictionary.as_mut().unwrap().raw);

            let name = if level == 19 { "alt20" } else { "item" };
            schema_node = field_node("+l", name, vec![dict_schema], None);
            arr_node = array_node(2, 0, vec![ptr::null(), buf(list_offsets)], vec![dict_arr]);
        }
        let root_schema = field_node("+s", "", vec![schema_node], None);
        let root_arr = array_node(2, 0, vec![ptr::null()], vec![arr_node]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let (_, batches) =
            unsafe { import_arrow_stream_with_limit(&mut stream, Some(256 * 1024), |_| Ok(())) }
                .expect(
                    "20-layer alternating List<Dictionary<...>> must succeed cleanly under 256 KiB",
                );
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows, 2);
    }

    // 15. Round 6 P1-1b: 2-layer `List<Dict<List<Int32>>>` with dict `[[], [0..1023]]` referenced
    //     63x empty + 1x 1024-int MUST stay exact (~101 KiB, NOT 2.2 MiB!) and SUCCEED under 128 KiB!
    {
        let ints: Vec<i32> = (0..1024).collect();
        let inner_items = int32_column(&ints);
        let inner_offsets = [0i32, 0, 1024];
        let inner_list = array_node(
            2,
            0,
            vec![ptr::null(), buf(&inner_offsets)],
            vec![inner_items],
        );
        let mut codes = vec![0i32; 64];
        codes[63] = 1;
        let mut dict_arr = array_node(64, 0, vec![ptr::null(), buf(&codes)], vec![]);
        dict_arr._dictionary = Some(Box::new(inner_list));
        dict_arr.raw.dictionary = ptr::from_mut(&mut dict_arr._dictionary.as_mut().unwrap().raw);
        let outer_offsets = [0i32, 64];
        let outer_list = array_node(1, 0, vec![ptr::null(), buf(&outer_offsets)], vec![dict_arr]);
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![outer_list]);

        let inner_list_schema = field_node("+l", "", vec![leaf("i", "item")], None);
        let dict_schema = field_node("i", "item", vec![], Some(inner_list_schema));
        let outer_list_schema = field_node("+l", "nested", vec![dict_schema], None);
        let root_schema = field_node("+s", "", vec![outer_list_schema], None);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let (_, batches) =
            unsafe { import_arrow_stream_with_limit(&mut stream, Some(128 * 1024), |_| Ok(())) }
                .expect(
                    "63x empty + 1x 1024-int Dict<List<Int32>> must succeed cleanly under 128 KiB",
                );
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows, 1);
    }

    // 16. Round 6 P1-2: 4,095 x "{}" + 1 x "[0]" (4,096 rows `goose.variant_json`) geometrically
    //     doubles builder Vec from 64 KiB to 128 KiB -> 294,912 B peak -> MUST fail pre-allocation
    //     check under 272 KiB!
    {
        let json_meta =
            encode_arrow_c_metadata(&[(ARROW_EXTENSION_NAME_KEY, VARIANT_EXTENSION_NAME)]);
        let mut j_field = leaf("u", "j");
        j_field.raw.metadata = json_meta.as_ptr().cast();
        let root_schema = field_node("+s", "", vec![j_field], None);

        let mut data = Vec::with_capacity(4095 * 2 + 3);
        let mut offsets = Vec::with_capacity(4097);
        offsets.push(0i32);
        for _ in 0..4095 {
            data.extend_from_slice(b"{}");
            offsets.push(data.len() as i32);
        }
        data.extend_from_slice(b"[0]");
        offsets.push(data.len() as i32);

        let col_arr = array_node(
            4096,
            0,
            vec![ptr::null(), buf(&offsets), buf(&data)],
            vec![],
        );
        let root_arr = array_node(4096, 0, vec![ptr::null()], vec![col_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(272 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "4095 {{}} + 1 [0] JSON Variant must fail pre-allocation under 272 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 17. Round 6/7 P2-3: Unaligned 2,048-entry Dictionary<Int64> Map keys MUST decode typed
    //     buffer ONCE (linear, NOT quadratic). Use 40 KiB limit so `RowVector` + `Map` builder +
    //     dictionary indices + values + cumulative scratch all pass their initial checks and
    //     actually execute the unaligned `estimate_int_map_key_payloads` path before rejecting on
    //     expanded payload!
    {
        let n = 2048usize;
        let mut unaligned = vec![0u8; n * 8 + 1];
        for i in 0..n {
            let v = i64::MIN + i as i64;
            unaligned[1 + i * 8..1 + (i + 1) * 8].copy_from_slice(&v.to_ne_bytes());
        }
        let unaligned_ptr = unaligned[1..].as_ptr().cast::<c_void>();
        let codes: Vec<i32> = (0..n as i32).collect();
        let dict_vals = array_node(n as i64, 0, vec![ptr::null(), unaligned_ptr], vec![]);
        let mut key_arr = array_node(n as i64, 0, vec![ptr::null(), buf(&codes)], vec![]);
        key_arr._dictionary = Some(Box::new(dict_vals));
        key_arr.raw.dictionary = ptr::from_mut(&mut key_arr._dictionary.as_mut().unwrap().raw);
        let val_arr = array_node(n as i64, n as i64, vec![], vec![]);
        let entries_arr = array_node(n as i64, 0, vec![ptr::null()], vec![key_arr, val_arr]);
        let map_offsets = [0i32, n as i32];
        let map_arr = array_node(
            1,
            0,
            vec![ptr::null(), buf(&map_offsets)],
            vec![entries_arr],
        );
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![map_arr]);

        let key_field = field_node("i", "key", vec![], Some(leaf("l", "")));
        let val_field = leaf("n", "value");
        let entries_field = field_node("+s", "entries", vec![key_field, val_field], None);
        let map_schema = field_node("+m", "m", vec![entries_field], None);
        let root_schema = field_node("+s", "", vec![map_schema], None);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        // 40 KiB passes the 32,784 B cumulative scratch check so the full unaligned integer
        // formatting loop executes before rejecting on the expanded Map payload.
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(40 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "unaligned 2048-entry Dict<Int64> map keys must fail pre-allocation under 40 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 18. Round 6 P2-4: Root batch Struct NULL over List<Dict<Binary(1 KiB)>> (64 refs) MUST
    //     propagate root Struct validity and SUCCEED cleanly under 16 KiB!
    {
        let one_kib = vec![0xef_u8; 1024];
        let dict_offsets = [0i32, one_kib.len() as i32];
        let codes = vec![0i32; 64];
        let dict_values = array_node(
            1,
            0,
            vec![ptr::null(), buf(&dict_offsets), buf(&one_kib)],
            vec![],
        );
        let mut dict_arr = array_node(64, 0, vec![ptr::null(), buf(&codes)], vec![]);
        dict_arr._dictionary = Some(Box::new(dict_values));
        dict_arr.raw.dictionary = ptr::from_mut(&mut dict_arr._dictionary.as_mut().unwrap().raw);
        let list_offsets = [0i32, 64];
        let list_arr = array_node(1, 0, vec![ptr::null(), buf(&list_offsets)], vec![dict_arr]);
        let all_null_root = [0u8; 1];
        let root_arr = array_node(1, 1, vec![buf(&all_null_root)], vec![list_arr]);

        let dict_field = field_node("i", "item", vec![], Some(leaf("z", "")));
        let list_schema = field_node("+l", "ld", vec![dict_field], None);
        let root_schema = field_node("+s", "", vec![list_schema], None);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let (_, batches) =
            unsafe { import_arrow_stream_with_limit(&mut stream, Some(16 * 1024), |_| Ok(())) }
                .expect("root Struct NULL over 64x 1 KiB Dict<Binary> must succeed under 16 KiB");
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows, 1);
    }

    // 19. Round 6 P2-5: 128 KiB BinaryView slab + 1,024 valid 16 B views + 15,360 NULLs
    //     (16,384 rows) triggers sparse repack with TWO live validity bitmaps -> 675,840 B peak ->
    //     MUST fail pre-allocation check under 659 KiB (674,816 B)!
    {
        let root_schema = field_node("+s", "", vec![leaf("vz", "b")], None);
        let rows = 16_384usize;
        let valid_rows = 1_024usize;
        let slab = vec![0x44u8; 128 * 1024];
        let sizes = [slab.len() as i64];
        let mut bitmap = vec![0u8; rows.div_ceil(8)];
        let mut views = vec![[0u8; 16]; rows];
        for i in 0..valid_rows {
            bitmap[i / 8] |= 1 << (i % 8);
            let off = (i * 16) as i32;
            views[i] = view(16, &slab[i * 16..i * 16 + 16], 0, off);
        }
        let col_arr = array_node(
            rows as i64,
            (rows - valid_rows) as i64,
            vec![buf(&bitmap), buf(&views), buf(&slab), buf(&sizes)],
            vec![],
        );
        let root_arr = array_node(rows as i64, 0, vec![ptr::null()], vec![col_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(659 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "sparse BinaryView repack with 2nd validity bitmap must fail pre-allocation under 659 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 20. Round 7 P1-1: `List<Dictionary<Boolean>>` with 1,048,576 entries (only index 0 NULL,
    //     outer references index 1 once) uses `RowPayloads::FixedNullable` (0 B PerRow Vec) and
    //     MUST SUCCEED cleanly under 300 KiB!
    {
        let dict_len = 1_048_576usize;
        let mut dict_bitmap = vec![0xffu8; dict_len / 8];
        dict_bitmap[0] = 0xfe; // index 0 is NULL, indices 1..dict_len are valid
        let dict_bools = vec![0u8; dict_len / 8];
        let dict_vals = array_node(
            dict_len as i64,
            1,
            vec![buf(&dict_bitmap), buf(&dict_bools)],
            vec![],
        );
        let codes = [1i32];
        let mut dict_arr = array_node(1, 0, vec![ptr::null(), buf(&codes)], vec![]);
        dict_arr._dictionary = Some(Box::new(dict_vals));
        dict_arr.raw.dictionary = ptr::from_mut(&mut dict_arr._dictionary.as_mut().unwrap().raw);
        let list_offsets = [0i32, 1];
        let list_arr = array_node(1, 0, vec![ptr::null(), buf(&list_offsets)], vec![dict_arr]);
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![list_arr]);

        let dict_field = field_node("i", "item", vec![], Some(leaf("b", "")));
        let list_schema = field_node("+l", "lb", vec![dict_field], None);
        let root_schema = field_node("+s", "", vec![list_schema], None);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let (_, batches) = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(300 * 1024), |_| Ok(()))
        }
        .expect(
            "1M-entry Dict<Boolean> inside List must succeed under 300 KiB with 0 PerRow alloc",
        );
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows, 1);
    }

    // 21. Round 7 P1-2a: `List<Null>` with offsets `[0, 8188, 8188]` jumps builder Vec capacity
    //     32 -> 65,520 -> 131,040 alongside 65,536 B aligned arena (196,576 B peak) -> MUST fail
    //     pre-allocation check under 160 KiB!
    {
        let null_items = array_node(8188, 8188, vec![], vec![]);
        let list_offsets = [0i32, 8188, 8188];
        let list_arr = array_node(
            2,
            0,
            vec![ptr::null(), buf(&list_offsets)],
            vec![null_items],
        );
        let root_arr = array_node(2, 0, vec![ptr::null()], vec![list_arr]);
        let list_schema = field_node("+l", "ln", vec![leaf("n", "item")], None);
        let root_schema = field_node("+s", "", vec![list_schema], None);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(160 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "List<Null> [0, 8188, 8188] must fail pre-allocation under 160 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 22. Round 7 P1-2b: JSON Variant with large row (300 x 8-deep empty arrays) + `{}` jumps
    //     builder Vec capacity then doubles -> MUST fail pre-allocation check under 136 KiB!
    {
        let json_meta =
            encode_arrow_c_metadata(&[(ARROW_EXTENSION_NAME_KEY, VARIANT_EXTENSION_NAME)]);
        let mut j_field = leaf("u", "j");
        j_field.raw.metadata = json_meta.as_ptr().cast();
        let root_schema = field_node("+s", "", vec![j_field], None);

        let deep = "[[[[[[[[]]]]]]]]";
        let mut big = String::from("[");
        for i in 0..300 {
            if i > 0 {
                big.push(',');
            }
            big.push_str(deep);
        }
        big.push(']');
        let mut data = Vec::with_capacity(big.len() + 2);
        data.extend_from_slice(big.as_bytes());
        data.extend_from_slice(b"{}");
        let offsets = [0i32, big.len() as i32, data.len() as i32];
        let col_arr = array_node(2, 0, vec![ptr::null(), buf(&offsets), buf(&data)], vec![]);
        let root_arr = array_node(2, 0, vec![ptr::null()], vec![col_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(136 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "large nested JSON + {{}} must fail pre-allocation under 136 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 23. Round 7 P1-3: `List<Dictionary<Struct>>` with 6 single-char fields (entry 0 all-NULL
    //     referenced 479x, entry 1 first field Int64(1) referenced 1x) -> 68,177 B actual encoded,
    //     199,249 B peak -> MUST fail pre-allocation check under 160 KiB!
    {
        let f0_bitmap = [0b0000_0010u8]; // row 0 NULL, row 1 valid
        let f0_vals = [0i64, 1i64];
        let f0_arr = array_node(2, 1, vec![buf(&f0_bitmap), buf(&f0_vals)], vec![]);
        let all_null_2 = [0u8];
        let dummy_vals = [0i64, 0i64];
        let make_null_field = || array_node(2, 2, vec![buf(&all_null_2), buf(&dummy_vals)], vec![]);
        let struct_dict_vals = array_node(
            2,
            0,
            vec![ptr::null()],
            vec![
                f0_arr,
                make_null_field(),
                make_null_field(),
                make_null_field(),
                make_null_field(),
                make_null_field(),
            ],
        );
        let mut codes = vec![0i32; 480];
        codes[479] = 1;
        let mut dict_arr = array_node(480, 0, vec![ptr::null(), buf(&codes)], vec![]);
        dict_arr._dictionary = Some(Box::new(struct_dict_vals));
        dict_arr.raw.dictionary = ptr::from_mut(&mut dict_arr._dictionary.as_mut().unwrap().raw);
        let list_offsets = [0i32, 480];
        let list_arr = array_node(1, 0, vec![ptr::null(), buf(&list_offsets)], vec![dict_arr]);
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![list_arr]);

        let struct_schema = field_node(
            "+s",
            "",
            vec![
                leaf("l", "a"),
                leaf("l", "b"),
                leaf("l", "c"),
                leaf("l", "d"),
                leaf("l", "e"),
                leaf("l", "f"),
            ],
            None,
        );
        let dict_field = field_node("i", "item", vec![], Some(struct_schema));
        let list_schema = field_node("+l", "ls", vec![dict_field], None);
        let root_schema = field_node("+s", "", vec![list_schema], None);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        // Use 199_000 B so the test independently guards `name.len() + 20` vs old `+ 16`
        // (old `+ 16` estimated 198,834 B, while `+ 20` estimates > 270 KiB).
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(199_000), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "List<Dictionary<Struct(6 fields)>> must fail pre-allocation under 199_000 B, got {err}"
        );
        assert!(!post_check_called);
    }

    // 24. Round 7 P2-4: 128 KiB BinaryView slab + 1,024 valid 16 B views + 15,360 valid empty
    //     views (NO NULLs) triggers sparse repack where `ByteViewBuilder` unconditionally allocates
    //     a validity bitmap -> 673,792 B peak -> MUST fail pre-allocation check under 657 KiB!
    {
        let root_schema = field_node("+s", "", vec![leaf("vz", "b")], None);
        let rows = 16_384usize;
        let ool_rows = 1_024usize;
        let slab = vec![0x44u8; 128 * 1024];
        let sizes = [slab.len() as i64];
        let mut views = vec![[0u8; 16]; rows];
        for i in 0..ool_rows {
            let off = (i * 16) as i32;
            views[i] = view(16, &slab[i * 16..i * 16 + 16], 0, off);
        }
        let col_arr = array_node(
            rows as i64,
            0,
            vec![ptr::null(), buf(&views), buf(&slab), buf(&sizes)],
            vec![],
        );
        let root_arr = array_node(rows as i64, 0, vec![ptr::null()], vec![col_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(657 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "no-null sparse BinaryView repack must count unconditional ByteViewBuilder bitmap under 657 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 25. Round 8 P1: `Map<Dictionary<Dictionary<Int16>>, Null>` (4,096 distinct ints,
    //     reverse-indexed, outer references once) has TWO simultaneously live `PerRow` vectors
    //     (32,768 + 32,768 = 65,536 B) -> MUST fail pre-allocation check under 40 KiB!
    {
        let n = 4096usize;
        let inner_ints: Vec<i16> = (0..n as i16).collect();
        let rev_codes: Vec<i16> = (0..n as i16).rev().collect();
        let outer_code = [1i16];

        let inner_arr = array_node(n as i64, 0, vec![ptr::null(), buf(&inner_ints)], vec![]);
        let mut mid_dict = array_node(n as i64, 0, vec![ptr::null(), buf(&rev_codes)], vec![]);
        mid_dict._dictionary = Some(Box::new(inner_arr));
        mid_dict.raw.dictionary = ptr::from_mut(&mut mid_dict._dictionary.as_mut().unwrap().raw);

        let mut outer_dict = array_node(1, 0, vec![ptr::null(), buf(&outer_code)], vec![]);
        outer_dict._dictionary = Some(Box::new(mid_dict));
        outer_dict.raw.dictionary =
            ptr::from_mut(&mut outer_dict._dictionary.as_mut().unwrap().raw);

        let val_arr = array_node(1, 1, vec![], vec![]);
        let entries_arr = array_node(1, 0, vec![ptr::null()], vec![outer_dict, val_arr]);
        let map_offsets = [0i32, 1];
        let map_arr = array_node(
            1,
            0,
            vec![ptr::null(), buf(&map_offsets)],
            vec![entries_arr],
        );
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![map_arr]);

        let mid_schema = field_node("s", "", vec![], Some(leaf("s", "")));
        let key_schema = field_node("s", "key", vec![], Some(mid_schema));
        let val_schema = leaf("n", "value");
        let entries_schema = field_node("+s", "entries", vec![key_schema, val_schema], None);
        let map_schema = field_node("+m", "m", vec![entries_schema], None);
        let root_schema = field_node("+s", "", vec![map_schema], None);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(40 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "Map<Dict<Dict<Int16>>, Null> overlapping PerRow scratch must fail pre-alloc under 40 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 26. Round 8 P1: Unaligned `Dictionary<Int32>` Map keys (4,096 unaligned `i32` values =
    //     16 KiB `Cow::Owned` + 32 KiB `PerRow` simultaneously live = 48 KiB) MUST fail
    //     pre-allocation check under 44 KiB!
    {
        let n = 4096usize;
        let mut unaligned = vec![0u8; n * 4 + 1];
        for i in 0..n {
            let v = i as i32;
            unaligned[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
        }
        let unaligned_ptr = unaligned[1..].as_ptr().cast::<c_void>();
        let dict_vals = array_node(n as i64, 0, vec![ptr::null(), unaligned_ptr], vec![]);
        let outer_code = [0i16];
        let mut key_arr = array_node(1, 0, vec![ptr::null(), buf(&outer_code)], vec![]);
        key_arr._dictionary = Some(Box::new(dict_vals));
        key_arr.raw.dictionary = ptr::from_mut(&mut key_arr._dictionary.as_mut().unwrap().raw);

        let val_arr = array_node(1, 1, vec![], vec![]);
        let entries_arr = array_node(1, 0, vec![ptr::null()], vec![key_arr, val_arr]);
        let map_offsets = [0i32, 1];
        let map_arr = array_node(
            1,
            0,
            vec![ptr::null(), buf(&map_offsets)],
            vec![entries_arr],
        );
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![map_arr]);

        let key_schema = field_node("s", "key", vec![], Some(leaf("i", "")));
        let val_schema = leaf("n", "value");
        let entries_schema = field_node("+s", "entries", vec![key_schema, val_schema], None);
        let map_schema = field_node("+m", "m", vec![entries_schema], None);
        let root_schema = field_node("+s", "", vec![map_schema], None);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(44 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "unaligned Dict<Int32> Cow::Owned + PerRow overlap must fail pre-alloc under 44 KiB, got {err}"
        );
        assert!(!post_check_called);
    }

    // 27. Round 9 P1: Unaligned 4,096-entry `Dictionary<Int32>` Map keys with last unreferenced
    //     element NULL allocates 16 B bounds + 512 B validity bitmap + 16,384 B Cow::Owned +
    //     32,768 B PerRow = 49,680 B simultaneous scratch -> MUST fail pre-alloc under 49_408 B!
    {
        let n = 4096usize;
        let mut unaligned = vec![0u8; n * 4 + 1];
        for i in 0..n {
            let v = i as i32;
            unaligned[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&v.to_ne_bytes());
        }
        let unaligned_ptr = unaligned[1..].as_ptr().cast::<c_void>();
        let mut dict_bitmap = vec![0xffu8; n / 8];
        dict_bitmap[n / 8 - 1] = 0x7f; // last entry (4095) is NULL
        let dict_vals = array_node(n as i64, 1, vec![buf(&dict_bitmap), unaligned_ptr], vec![]);
        let outer_code = [0i16];
        let mut key_arr = array_node(1, 0, vec![ptr::null(), buf(&outer_code)], vec![]);
        key_arr._dictionary = Some(Box::new(dict_vals));
        key_arr.raw.dictionary = ptr::from_mut(&mut key_arr._dictionary.as_mut().unwrap().raw);

        let val_arr = array_node(1, 1, vec![], vec![]);
        let entries_arr = array_node(1, 0, vec![ptr::null()], vec![key_arr, val_arr]);
        let map_offsets = [0i32, 1];
        let map_arr = array_node(
            1,
            0,
            vec![ptr::null(), buf(&map_offsets)],
            vec![entries_arr],
        );
        let root_arr = array_node(1, 0, vec![ptr::null()], vec![map_arr]);

        let key_schema = field_node("s", "key", vec![], Some(leaf("i", "")));
        let val_schema = leaf("n", "value");
        let entries_schema = field_node("+s", "entries", vec![key_schema, val_schema], None);
        let map_schema = field_node("+m", "m", vec![entries_schema], None);
        let root_schema = field_node("+s", "", vec![map_schema], None);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(49_408), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.message
                .contains("Arrow C Stream batch requires at least"),
            "nullable unaligned Dict<Int32> validity + Cow::Owned + PerRow must fail pre-alloc under 49_408 B, got {err}"
        );
        assert!(!post_check_called);
    }

    // 28. Round 9 P2: Zero-length `List` (`+l`), `LargeList` (`+L`), and `Map` (`+m`) with NULL
    //     offsets buffer MUST succeed cleanly under `import_arrow_stream_with_limit`!
    {
        for fmt in ["+l", "+L"] {
            let list_schema = field_node(fmt, "empty_list", vec![leaf("i", "item")], None);
            let root_schema = field_node("+s", "", vec![list_schema], None);
            let item_arr = array_node(0, 0, vec![ptr::null(), ptr::null()], vec![]);
            let list_arr = array_node(0, 0, vec![ptr::null(), ptr::null()], vec![item_arr]);
            let root_arr = array_node(0, 0, vec![ptr::null()], vec![list_arr]);
            let mut stream = single_batch_stream(root_schema, root_arr);
            let (_, batches) =
                unsafe { import_arrow_stream_with_limit(&mut stream, Some(64 * 1024), |_| Ok(())) }
                    .unwrap_or_else(|e| {
                        panic!("zero-length {fmt} with NULL offsets must succeed: {e}")
                    });
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].num_rows, 0);
        }

        let entries_schema = field_node(
            "+s",
            "entries",
            vec![leaf("i", "key"), leaf("i", "value")],
            None,
        );
        let map_schema = field_node("+m", "empty_map", vec![entries_schema], None);
        let root_schema = field_node("+s", "", vec![map_schema], None);
        let key_arr = array_node(0, 0, vec![ptr::null(), ptr::null()], vec![]);
        let val_arr = array_node(0, 0, vec![ptr::null(), ptr::null()], vec![]);
        let entries_arr = array_node(0, 0, vec![ptr::null()], vec![key_arr, val_arr]);
        let map_arr = array_node(0, 0, vec![ptr::null(), ptr::null()], vec![entries_arr]);
        let root_arr = array_node(0, 0, vec![ptr::null()], vec![map_arr]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let (_, batches) =
            unsafe { import_arrow_stream_with_limit(&mut stream, Some(64 * 1024), |_| Ok(())) }
                .expect("zero-length +m with NULL offsets must succeed");
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows, 0);
    }

    // 29. Round 10 P2-1: 1,048,576-row root Struct with `null_count = -1`, NULL validity pointer,
    //     and a single `Null` column allocates no bitmap and MUST succeed cleanly under 64 KiB,
    //     while `null_count = 1` with NULL validity pointer still fails with `DataCorruption`!
    {
        let rows = 1_048_576i64;
        let root_schema = field_node("+s", "", vec![leaf("n", "empty")], None);
        let null_col = array_node(rows, rows, vec![], vec![]);
        let root_arr = array_node(rows, -1, vec![ptr::null()], vec![null_col]);
        let mut stream = single_batch_stream(root_schema, root_arr);
        let (_, batches) =
            unsafe { import_arrow_stream_with_limit(&mut stream, Some(64 * 1024), |_| Ok(())) }
                .expect(
                    "unknown null_count with NULL root validity bitmap must succeed under 64 KiB",
                );
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows, rows as usize);

        let root_schema = field_node("+s", "", vec![leaf("n", "empty")], None);
        let null_col = array_node(rows, rows, vec![], vec![]);
        let bad_root = array_node(rows, 1, vec![ptr::null()], vec![null_col]);
        let mut stream = single_batch_stream(root_schema, bad_root);
        let err =
            unsafe { import_arrow_stream_with_limit(&mut stream, Some(64 * 1024), |_| Ok(())) }
                .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::DataCorruption);
    }

    // 30. Round 10 P2-2: 1,048,576 rows with 1 root NULL (`128 KiB` shared validity bitmap) and
    //     columns `(Boolean, Null)` AND `(Null, Boolean)` MUST BOTH succeed cleanly under 300 KiB
    //     (order-independent, never double-charging the shared root validity bitmap)!
    {
        let rows = 1_048_576usize;
        let mut root_valid = vec![0xffu8; rows / 8];
        root_valid[0] = 0xfe; // row 0 is NULL
        let bool_data = vec![0xaau8; rows / 8];

        for bool_first in [true, false] {
            let fields = if bool_first {
                vec![leaf("b", "flag"), leaf("n", "empty")]
            } else {
                vec![leaf("n", "empty"), leaf("b", "flag")]
            };
            let root_schema = field_node("+s", "", fields, None);
            let bool_arr = array_node(rows as i64, 0, vec![ptr::null(), buf(&bool_data)], vec![]);
            let null_arr = array_node(rows as i64, rows as i64, vec![], vec![]);
            let children = if bool_first {
                vec![bool_arr, null_arr]
            } else {
                vec![null_arr, bool_arr]
            };
            let root_arr = array_node(rows as i64, 1, vec![buf(&root_valid)], children);
            let mut stream = single_batch_stream(root_schema, root_arr);
            let (_, batches) = unsafe {
                import_arrow_stream_with_limit(&mut stream, Some(300 * 1024), |_| Ok(()))
            }
            .unwrap_or_else(|e| {
                panic!(
                    "1M rows + 1 root NULL with bool_first={bool_first} must succeed under 300 KiB: {e}"
                )
            });
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].num_rows, rows);
        }
    }

    // 31. Round 11 P1: 1,048,576 rows with 1 root NULL (`128 KiB`), `(Boolean, Dict<Int32, Dict<Int32, Int32>>)`
    //     — `Vector::from_dictionary` allocates an independent `128 KiB` `out_nulls` bitmap for
    //     composed nested dictionaries (`>= 4,480 KiB` retained), so a `4,416 KiB` budget MUST
    //     reject BEFORE materializing (`!post_check_called`).
    {
        let rows = 1_048_576usize;
        let mut root_valid = vec![0xffu8; rows / 8];
        root_valid[0] = 0xfe; // row 0 is NULL
        let bool_data = vec![0xaau8; rows / 8];
        let outer_indices = vec![0i32; rows];
        let inner_indices = vec![0i32; 1];
        let inner_vals = vec![42i32; 1];

        let inner_dict_schema = field_node("i", "inner_dict", vec![], Some(leaf("i", "inner_val")));
        let outer_dict_schema = field_node("i", "nested_dict", vec![], Some(inner_dict_schema));
        let root_schema = field_node("+s", "", vec![leaf("b", "flag"), outer_dict_schema], None);

        let bool_arr = array_node(rows as i64, 0, vec![ptr::null(), buf(&bool_data)], vec![]);
        let inner_val_arr = array_node(1, 0, vec![ptr::null(), buf(&inner_vals)], vec![]);
        let mut inner_dict_arr = array_node(1, 0, vec![ptr::null(), buf(&inner_indices)], vec![]);
        inner_dict_arr._dictionary = Some(Box::new(inner_val_arr));
        inner_dict_arr.raw.dictionary =
            ptr::from_mut(&mut inner_dict_arr._dictionary.as_mut().unwrap().raw);
        let mut outer_dict_arr = array_node(
            rows as i64,
            0,
            vec![ptr::null(), buf(&outer_indices)],
            vec![],
        );
        outer_dict_arr._dictionary = Some(Box::new(inner_dict_arr));
        outer_dict_arr.raw.dictionary =
            ptr::from_mut(&mut outer_dict_arr._dictionary.as_mut().unwrap().raw);

        let root_arr = array_node(
            rows as i64,
            1,
            vec![buf(&root_valid)],
            vec![bool_arr, outer_dict_arr],
        );
        let mut stream = single_batch_stream(root_schema, root_arr);
        let mut post_check_called = false;
        let err = unsafe {
            import_arrow_stream_with_limit(&mut stream, Some(4_416 * 1024), |_| {
                post_check_called = true;
                Ok(())
            })
        }
        .unwrap_err();
        assert_eq!(err.code, goose_ir::ErrorCode::MemoryLimitExceeded);
        assert!(
            err.to_string()
                .contains("Arrow C Stream batch requires at least"),
            "expected pre-allocation rejection, got: {err}"
        );
        assert!(
            !post_check_called,
            "nested Dictionary out_nulls overflow must be rejected before materializing"
        );

        // 32. Round 12 P2: Same 1M-row setup with leaf `Null` (`Dict<Int32, Dict<Int32, Null>>`)
        //     degenerates to `Vector::Constant(NULL)` without allocating `out_nulls`, so it MUST
        //     succeed cleanly under the same `4,416 KiB` budget!
        let inner_null_dict_schema =
            field_node("i", "inner_dict", vec![], Some(leaf("n", "inner_null")));
        let outer_null_dict_schema =
            field_node("i", "nested_dict", vec![], Some(inner_null_dict_schema));
        let root_schema = field_node(
            "+s",
            "",
            vec![leaf("b", "flag"), outer_null_dict_schema],
            None,
        );

        let bool_arr = array_node(rows as i64, 0, vec![ptr::null(), buf(&bool_data)], vec![]);
        let inner_null_arr = array_node(1, 1, vec![], vec![]);
        let mut inner_dict_arr = array_node(1, 0, vec![ptr::null(), buf(&inner_indices)], vec![]);
        inner_dict_arr._dictionary = Some(Box::new(inner_null_arr));
        inner_dict_arr.raw.dictionary =
            ptr::from_mut(&mut inner_dict_arr._dictionary.as_mut().unwrap().raw);
        let mut outer_dict_arr = array_node(
            rows as i64,
            0,
            vec![ptr::null(), buf(&outer_indices)],
            vec![],
        );
        outer_dict_arr._dictionary = Some(Box::new(inner_dict_arr));
        outer_dict_arr.raw.dictionary =
            ptr::from_mut(&mut outer_dict_arr._dictionary.as_mut().unwrap().raw);

        let root_arr = array_node(
            rows as i64,
            1,
            vec![buf(&root_valid)],
            vec![bool_arr, outer_dict_arr],
        );
        let mut stream = single_batch_stream(root_schema, root_arr);
        let (_, batches) =
            unsafe { import_arrow_stream_with_limit(&mut stream, Some(4_416 * 1024), |_| Ok(())) }
                .expect(
                    "nested Dictionary<Dictionary<Null>> degenerating to Constant NULL must succeed under 4,416 KiB",
                );
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows, rows);
    }
}
