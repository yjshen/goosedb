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

//! Pure wire-only (`--no-default-features`) round-trip tests for `goose-plan` v2.

use goose_plan::ExprId;
use goose_plan::ExprNode;
use goose_plan::NodeId;
use goose_plan::PLAN_PROTOCOL_VERSION;
use goose_plan::PlanCteDef;
use goose_plan::PlanCteId;
use goose_plan::PlanEnvelope;
use goose_plan::PlanExternalFunc;
use goose_plan::PlanField;
use goose_plan::PlanFloat32;
use goose_plan::PlanFloat64;
use goose_plan::PlanGroupingSet;
use goose_plan::PlanLiteral;
use goose_plan::PlanNode;
use goose_plan::PlanOptions;
use goose_plan::PlanRangeFrameBound;
use goose_plan::PlanRangeOffset;
use goose_plan::PlanRowFrameBound;
use goose_plan::PlanType;
use goose_plan::PlanWindowExpr;
use goose_plan::PlanWindowFrame;
use goose_plan::ScanBinding;

#[test]
fn wire_v2_tags_and_lossless_64bit_str_or_num_round_trip() {
    assert_eq!(PLAN_PROTOCOL_VERSION, 2);

    // Unsigned type tags use uint8..uint64, never u_int8..u_int64.
    for (ty, expected) in [
        (PlanType::UInt8, r#"{"type":"uint8"}"#),
        (PlanType::UInt16, r#"{"type":"uint16"}"#),
        (PlanType::UInt32, r#"{"type":"uint32"}"#),
        (PlanType::UInt64, r#"{"type":"uint64"}"#),
    ] {
        let s = serde_json::to_string(&ty).unwrap();
        assert_eq!(s, expected);
        let parsed: PlanType = serde_json::from_str(&s).unwrap();
        assert_eq!(parsed, ty);
    }
    assert!(serde_json::from_str::<PlanType>(r#"{"type":"u_int64"}"#).is_err());

    // NaN uses "nan", never "na_n".
    assert_eq!(
        serde_json::to_string(&PlanFloat32::NaN).unwrap(),
        r#"{"kind":"nan"}"#
    );
    assert_eq!(
        serde_json::to_string(&PlanFloat64::NaN).unwrap(),
        r#"{"kind":"nan"}"#
    );
    assert_eq!(
        serde_json::from_str::<PlanFloat64>(r#"{"kind":"nan"}"#).unwrap(),
        PlanFloat64::NaN
    );

    // Lossless 64-bit integer serialization emits decimal strings and accepts strings or numbers.
    let big_i64 = i64::MAX;
    let big_u64 = u64::MAX;
    let lit_i = serde_json::to_string(&PlanLiteral::Int64(big_i64)).unwrap();
    assert_eq!(lit_i, format!(r#"{{"kind":"int64","value":"{big_i64}"}}"#));
    assert_eq!(
        serde_json::from_str::<PlanLiteral>(&lit_i).unwrap(),
        PlanLiteral::Int64(big_i64)
    );
    assert_eq!(
        serde_json::from_str::<PlanLiteral>(&format!(r#"{{"kind":"int64","value":{big_i64}}}"#))
            .unwrap(),
        PlanLiteral::Int64(big_i64)
    );

    let lit_u = serde_json::to_string(&PlanLiteral::UInt64(big_u64)).unwrap();
    assert_eq!(
        lit_u,
        format!(r#"{{"kind":"uint64","value":"{big_u64}"}}"#)
    );
    assert_eq!(
        serde_json::from_str::<PlanLiteral>(&lit_u).unwrap(),
        PlanLiteral::UInt64(big_u64)
    );
    assert_eq!(
        serde_json::from_str::<PlanLiteral>(&format!(r#"{{"kind":"uint64","value":{big_u64}}}"#))
            .unwrap(),
        PlanLiteral::UInt64(big_u64)
    );

    // Verify all other 64-bit wire fields serialize as strings and accept both strings & numbers.
    let env = PlanEnvelope {
        protocol_version: PLAN_PROTOCOL_VERSION,
        root: NodeId(3),
        nodes: vec![
            PlanNode::TableScan {
                scan_id: 0,
                projection: Some(vec![0]),
                expected_schema: Some(vec![PlanField {
                    name: "id".into(),
                    data_type: PlanType::UInt64,
                    nullable: false,
                }]),
            },
            PlanNode::Limit {
                input: NodeId(0),
                skip: 9_007_199_254_740_995,
                fetch: Some(18_446_744_073_709_551_610),
            },
            PlanNode::Window {
                input: NodeId(1),
                partition_by: vec![],
                order_by: vec![],
                window_exprs: vec![PlanWindowExpr {
                    func: "sum".into(),
                    args: vec![ExprId(0)],
                    frame: Some(PlanWindowFrame::Rows {
                        start: PlanRowFrameBound::Preceding(9_007_199_254_740_999),
                        end: PlanRowFrameBound::CurrentRow,
                    }),
                    filter: None,
                    ignore_nulls: false,
                    alias: "s".into(),
                }],
            },
            PlanNode::WithCtes {
                ctes: vec![PlanCteDef {
                    id: PlanCteId(0),
                    plan: NodeId(2),
                    materialized: true,
                }],
                body: NodeId(4),
            },
            PlanNode::CteRef { id: PlanCteId(0) },
        ],
        exprs: vec![ExprNode::ExternalScalar {
            func: PlanExternalFunc {
                namespace: "ns".into(),
                name: "fn".into(),
                version: 1,
                payload: vec![1, 2, 3],
            },
            args: vec![],
        }],
        scans: vec![
            ScanBinding::CatalogTable {
                name: "tbl".into(),
                snapshot_id: Some(9_007_199_254_740_997),
            },
            ScanBinding::Range {
                start: -9_007_199_254_740_999,
                end: 9_007_199_254_740_999,
                step: 2,
            },
            ScanBinding::IcebergTable {
                location: "s3://b/t".into(),
                snapshot_id: Some(9_007_199_254_740_993),
            },
        ],
        options: PlanOptions {
            statement_timestamp_micros: Some(1_767_317_400_000_000),
            session_timezone: Some("UTC".into()),
        },
    };
    let json = serde_json::to_string(&env).unwrap();
    assert!(json.contains(r#""skip":"9007199254740995""#));
    assert!(json.contains(r#""fetch":"18446744073709551610""#));
    assert!(json.contains(r#""snapshot_id":"9007199254740997""#));
    assert!(json.contains(r#""statement_timestamp_micros":"1767317400000000""#));
    assert!(json.contains(r#""value":"9007199254740999""#));
    let decoded: PlanEnvelope = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, env);

    // GroupingSet.id & PlanRangeOffset::Interval also accept both string and integer.
    let gs_str: PlanGroupingSet =
        serde_json::from_str(r#"{"id":"9007199254740995","keys":[0,1]}"#).unwrap();
    let gs_num: PlanGroupingSet =
        serde_json::from_str(r#"{"id":9007199254740995,"keys":[0,1]}"#).unwrap();
    assert_eq!(gs_str, gs_num);

    let rf = PlanRangeFrameBound::Preceding(PlanRangeOffset::Interval {
        months: 2,
        micros: 9_007_199_254_740_999,
    });
    let rf_json = serde_json::to_string(&rf).unwrap();
    assert!(rf_json.contains(r#""micros":"9007199254740999""#));
    assert_eq!(
        serde_json::from_str::<PlanRangeFrameBound>(&rf_json).unwrap(),
        rf
    );
}

#[test]
fn wire_v2_float64_exact_roundtrip_requires_float_roundtrip() {
    // Representative f64 values (including subnormals, near-extremes, and values that lose 1 ULP
    // under serde_json's non-exact float parser when `float_roundtrip` is disabled).
    let tricky: &[f64] = &[
        0.0,
        f64::from_bits(1),                  // smallest positive subnormal (5e-324)
        f64::from_bits(0x000f_ffff_ffff_ffff), // largest subnormal
        f64::MIN_POSITIVE,                  // 2.2250738585072014e-308
        f64::MAX,                           // 1.7976931348623157e308
        f64::MIN,
        0.1,
        0.2,
        0.30000000000000004,
        1.0000000000000002,
        0.14568158268674324,
        2.225073858507201e-308,
        3.5844466002796428e298,
        1.8971923487192837e-250,
        1.2345678901234567e100,
        1.2345678901234567e-100,
        9_007_199_254_740_993.0,
        1e23,
    ];
    for &v in tricky {
        let orig = PlanFloat64::from_f64(v);
        let json = serde_json::to_string(&orig).unwrap();
        let decoded: PlanFloat64 = serde_json::from_str(&json).unwrap();
        assert_eq!(
            decoded, orig,
            "bit-exact f64 round-trip failed for {v:?} (bits={:#018x}, json={json})",
            v.to_bits()
        );
    }

    // Deterministic sweep across 4,096 finite bit patterns spanning exponents and mantissas.
    let mut state: u64 = 0x1234_5678_9abc_def0;
    for _ in 0..4096 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = state;
        let v = f64::from_bits(bits);
        if !v.is_finite() {
            continue;
        }
        let orig = PlanFloat64::from_f64(v);
        let json = serde_json::to_string(&orig).unwrap();
        let decoded: PlanFloat64 = serde_json::from_str(&json).unwrap();
        assert_eq!(
            decoded, orig,
            "bit-exact f64 round-trip failed for {v:?} (bits={bits:#018x}, json={json})"
        );
    }
}

#[test]
fn wire_v2_rejects_non_canonical_ints_neg_zero_finite_and_null_type_fields() {
    // 1. Reject leading '+' in canonical 64-bit integer strings.
    assert!(serde_json::from_str::<PlanLiteral>(r#"{"kind":"int64","value":"+5"}"#).is_err());
    assert!(serde_json::from_str::<PlanLiteral>(r#"{"kind":"uint64","value":"+5"}"#).is_err());
    assert!(serde_json::from_str::<PlanGroupingSet>(r#"{"id":"+1","keys":[0]}"#).is_err());
    assert!(
        serde_json::from_str::<PlanOptions>(r#"{"statement_timestamp_micros":"+42"}"#).is_err()
    );
    assert!(
        serde_json::from_str::<PlanNode>(r#"{"op":"limit","input":0,"skip":"+1","fetch":"+2"}"#)
            .is_err()
    );
    assert!(
        serde_json::from_str::<PlanRowFrameBound>(r#"{"kind":"preceding","value":"+3"}"#).is_err()
    );
    // Negative signed integers and canonical unsigned strings still succeed.
    assert_eq!(
        serde_json::from_str::<PlanLiteral>(r#"{"kind":"int64","value":"-5"}"#).unwrap(),
        PlanLiteral::Int64(-5)
    );
    assert_eq!(
        serde_json::from_str::<PlanLiteral>(r#"{"kind":"uint64","value":"5"}"#).unwrap(),
        PlanLiteral::UInt64(5)
    );

    // 2. Reject Finite(-0.0) in favor of canonical NegZero.
    assert!(serde_json::from_str::<PlanFloat32>(r#"{"kind":"finite","value":-0.0}"#).is_err());
    assert!(serde_json::from_str::<PlanFloat64>(r#"{"kind":"finite","value":-0.0}"#).is_err());
    assert_eq!(
        serde_json::from_str::<PlanFloat32>(r#"{"kind":"neg_zero"}"#).unwrap(),
        PlanFloat32::NegZero
    );
    assert_eq!(
        serde_json::from_str::<PlanFloat64>(r#"{"kind":"neg_zero"}"#).unwrap(),
        PlanFloat64::NegZero
    );
    assert_eq!(
        serde_json::from_str::<PlanFloat64>(r#"{"kind":"finite","value":0.0}"#).unwrap(),
        PlanFloat64::Finite(0.0)
    );

    // 3. Reject explicit `null` on non-decimal `precision`/`scale` in PlanTypeWire.
    assert!(serde_json::from_str::<PlanType>(r#"{"type":"int32","precision":null}"#).is_err());
    assert!(serde_json::from_str::<PlanType>(r#"{"type":"int32","scale":null}"#).is_err());
    assert!(
        serde_json::from_str::<PlanType>(r#"{"type":"utf8","precision":null,"scale":null}"#)
            .is_err()
    );
    assert!(
        serde_json::from_str::<PlanType>(r#"{"type":"decimal","precision":null,"scale":2}"#)
            .is_err()
    );
    assert_eq!(
        serde_json::from_str::<PlanType>(r#"{"type":"int32"}"#).unwrap(),
        PlanType::Int32
    );
    assert_eq!(
        serde_json::from_str::<PlanType>(r#"{"type":"decimal","precision":10,"scale":2}"#)
            .unwrap(),
        PlanType::Decimal {
            precision: 10,
            scale: 2,
        }
    );
}
