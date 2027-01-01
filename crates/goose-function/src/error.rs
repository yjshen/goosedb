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

use std::fmt;

use goose_ir::ErrorCode;
use goose_ir::IrError;
use goose_ir::UserErrorDetail;
use goose_vector::VectorError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionError {
    pub code: ErrorCode,
    pub message: String,
    pub user_error: Option<Box<UserErrorDetail>>,
    pub diagnostic: Option<goose_ir::TypeDiagnostic>,
    /// Types of the primary and related expressions in a conflict.
    pub conflicting_types: Option<Box<[goose_ir::DataType; 2]>>,
    pub span: Option<goose_ir::SourceSpan>,
    pub related_span: Option<goose_ir::SourceSpan>,
}

impl FunctionError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            user_error: None,
            diagnostic: None,
            conflicting_types: None,
            span: None,
            related_span: None,
        }
    }

    pub fn with_user_error(mut self, detail: UserErrorDetail) -> Self {
        self.user_error = Some(Box::new(detail));
        self
    }

    pub fn user_error(message: impl Into<String>, detail: UserErrorDetail) -> Self {
        Self::new(ErrorCode::UserError, message).with_user_error(detail)
    }

    pub fn invalid_sql(msg: impl Into<String>) -> Self {
        Self::new(ErrorCode::InvalidSql, msg)
    }

    pub fn type_mismatch(msg: impl Into<String>) -> Self {
        Self::new(ErrorCode::TypeMismatch, msg)
    }

    pub fn overflow(msg: impl Into<String>) -> Self {
        Self::new(ErrorCode::Overflow, msg)
    }

    pub fn column_not_found(msg: impl Into<String>) -> Self {
        Self::new(ErrorCode::InvalidSql, msg)
    }

    pub fn from_ir(err: IrError) -> Self {
        Self::new(err.code(), err.to_string())
    }

    pub fn from_vector(err: exn::Exn<VectorError>) -> exn::Exn<Self> {
        let code = err.code;
        let message = err.message.clone();
        err.raise(Self::new(code, message))
    }
}

impl fmt::Display for FunctionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for FunctionError {}

impl From<IrError> for FunctionError {
    fn from(err: IrError) -> Self {
        Self::from_ir(err)
    }
}
