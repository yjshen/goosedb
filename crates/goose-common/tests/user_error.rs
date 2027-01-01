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

use goose_common::ErrorCategory;
use goose_common::ErrorCode;
use goose_common::ErrorReport;
use goose_common::UserErrorDetail;

#[test]
fn user_error_code_properties_and_bounds() {
    assert_eq!(ErrorCode::UserError.as_u8(), 22);
    assert_eq!(ErrorCode::from_u8(22), Some(ErrorCode::UserError));
    assert_eq!(ErrorCode::UserError.as_str(), "user_error");
    assert_eq!(
        ErrorCode::from_str_name("user_error"),
        Some(ErrorCode::UserError)
    );
    assert_eq!(ErrorCode::UserError.category(), ErrorCategory::User);
    assert_eq!(ErrorCode::UserError.http_status(), 400);
    assert!(!ErrorCode::UserError.is_retryable());
    assert!(!ErrorCode::UserError.is_try_recoverable());

    let valid = UserErrorDetail {
        error_class: "USER_RAISED_EXCEPTION".into(),
        sqlstate: Some("P0001".into()),
        exception_kind: Some("SparkRuntimeException".into()),
        parameters: vec![("errorMessage".into(), "boom".into())],
    };
    assert!(valid.validate().is_ok());

    let mut bad_class = valid.clone();
    bad_class.error_class = "A".repeat(129);
    assert!(bad_class.validate().is_err());

    let mut bad_sqlstate = valid.clone();
    bad_sqlstate.sqlstate = Some("S".repeat(17));
    assert!(bad_sqlstate.validate().is_err());

    let mut bad_kind = valid.clone();
    bad_kind.exception_kind = Some("K".repeat(65));
    assert!(bad_kind.validate().is_err());

    let mut too_many_params = valid.clone();
    too_many_params.parameters = (0..33).map(|i| (format!("k{i}"), "v".into())).collect();
    assert!(too_many_params.validate().is_err());

    let mut oversized_params = valid.clone();
    oversized_params.parameters = vec![("k".into(), "x".repeat(4096))];
    assert!(oversized_params.validate().is_err());
}

#[test]
fn error_report_json_emits_unredacted_user_error_and_preserves_valid_detail() {
    let detail = UserErrorDetail {
        error_class: "SPARK.PATH_LIKE/CLASS".into(),
        sqlstate: Some("22003".into()),
        exception_kind: Some("org.apache.spark.SparkArithmeticException".into()),
        parameters: vec![
            ("value".into(), "9223372036854775807".into()),
            ("type".into(), "BIGINT".into()),
        ],
    };
    let report = ErrorReport::new(ErrorCode::UserError, "s3://secret/path failed")
        .with_user_error(detail.clone());
    let json = report.to_json_with_redactor(|s| s.replace("s3://secret/path", "<redacted>"));
    assert!(json.contains("\"error\":\"<redacted> failed\""), "{json}");
    assert!(json.contains("\"error_code\":\"user_error\""), "{json}");
    assert!(
        json.contains("\"error_class\":\"SPARK.PATH_LIKE/CLASS\""),
        "{json}"
    );
    assert!(json.contains("\"sqlstate\":\"22003\""), "{json}");
    assert!(
        json.contains("\"exception_kind\":\"org.apache.spark.SparkArithmeticException\""),
        "{json}"
    );
    assert!(
        json.contains("\"parameters\":{\"value\":\"9223372036854775807\",\"type\":\"BIGINT\"}"),
        "{json}"
    );

    // Valid user_error is never truncated even when causes push report over budget.
    let mut heavy = ErrorReport::new(ErrorCode::UserError, "msg").with_user_error(detail.clone());
    for i in 0..16 {
        heavy.push_cause(
            ErrorCode::Internal,
            format!("cause {i}: {}", "x".repeat(400)),
            None,
        );
    }
    heavy.enforce_bounds();
    assert_eq!(heavy.user_error, Some(detail));
}
