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

//! External scalar UDF pipeline bindings and driver-local mutable state,
//! dispatched natively via `LaneProgram::CallVectorFn`.

use std::cell::RefCell;
use std::sync::Arc;

use goose_function::BoundUdf;
use goose_function::DriverContext;
use goose_function::EvalContext;
use goose_function::FunctionError;
use goose_function::UdfRegistry;
use goose_function::UdfState;
use goose_ir::DataType;
use goose_ir::Expr;
use goose_ir::Schema;
use goose_vector::RowVector;
use goose_vector::SelectivityVector;
use goose_vector::Vector;
use goose_vector::eval_memory::EvalScratchGuard;

use super::CompiledProgram;
use super::ExprCompiler;
use super::dag::CompileOptions;
use crate::ExecError;

pub(crate) struct Bindings<'a> {
    pub registry: &'a UdfRegistry,
    pub worker: &'a str,
    pub calls: Vec<Arc<dyn BoundUdf>>,
}

pub struct ExternalProgram {
    program: CompiledProgram,
    calls: Vec<Arc<dyn BoundUdf>>,
    pub volatile: bool,
}

#[derive(Default)]
pub(crate) struct DriverUdfs {
    partition_index: u64,
    slots: RefCell<Vec<Box<dyn UdfState>>>,
}

impl DriverUdfs {
    pub fn new(partition_index: u64) -> Self {
        Self {
            partition_index,
            slots: RefCell::default(),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Slots<'a> {
    pub states: &'a RefCell<Vec<Box<dyn UdfState>>>,
    pub context: &'a EvalContext<'a>,
}

pub(crate) fn exec_error(error: impl Into<FunctionError>) -> exn::Exn<ExecError> {
    let error = error.into();
    if let Some(detail) = error.user_error {
        if let Some(code) = goose_function::sanitize_structured_code(error.code) {
            let report =
                goose_ir::ErrorReport::new(code, error.message.clone()).with_user_error(*detail);
            return exn::Exn::new(ExecError::new(code, error.message).with_report(report));
        }
        return exn::Exn::new(ExecError::new(
            goose_ir::ErrorCode::Internal,
            error.message,
        ));
    }
    exn::Exn::new(ExecError::new(error.code, error.message))
}

/// Evaluates an external scalar UDF over a dense `rows`-lane tile via `LaneProgram::CallVectorFn`.
///
/// Inactive lanes and (for `NullHandling::Strict`) null-input lanes are already excluded by the
/// caller's bitmask before reaching this function.
pub(crate) fn invoke_external_lanes(
    slot: usize,
    args: &[Vector],
    rows: usize,
    ty: &DataType,
    nullable: bool,
    slots: Option<Slots<'_>>,
) -> exn::Result<Vector, ExecError> {
    let slots = slots.ok_or_else(|| ExecError::internal("Missing external scalar state"))?;
    let mut states = slots
        .states
        .try_borrow_mut()
        .map_err(|_| ExecError::internal("Recursive scalar invocation"))?;
    let state = states
        .get_mut(slot)
        .ok_or_else(|| ExecError::internal("Invalid external scalar slot"))?;

    let mut scratch = EvalScratchGuard::default();
    let decode = args
        .iter()
        .filter(|v| !matches!(v, Vector::Flat(_)))
        .map(|v| v.decoded_bytes_for(0..v.len(), None, rows))
        .fold(0usize, usize::saturating_add);
    scratch
        .try_reserve_total(decode)
        .map_err(ExecError::from_vector)?;

    let mut flat = Vec::with_capacity(args.len());
    for arg in args {
        flat.push(Vector::Flat(
            arg.try_to_flat().map_err(ExecError::from_vector)?,
        ));
    }
    let batch = goose_function::ScalarBatch::new(&flat, rows);
    let out = state.invoke(&batch, slots.context).map_err(exec_error)?;
    if out.len() != rows
        || out.data_type() != *ty
        || (!nullable && out.may_have_nulls() && (0..rows).any(|i| out.is_null(i)))
        || matches!(*ty, DataType::Decimal(p, _) if !super::prepare::decimal_column_within_precision(&out, p))
    {
        return Err(exec_error(goose_function::UdfError::Fatal(
            goose_function::UdfFatalError::ContractViolation(format!(
                "External scalar expected {rows} rows of {ty} (nullable={nullable}), got {} of {} with invalid shape, type, precision or nullability",
                out.len(),
                out.data_type()
            )),
        )));
    }
    Ok(out)
}

impl ExternalProgram {
    pub(crate) fn compile(
        exprs: &[Expr],
        schema: &Schema,
        registry: &UdfRegistry,
        worker: &str,
    ) -> exn::Result<Box<Self>, ExecError> {
        let mut bindings = Bindings {
            registry,
            worker,
            calls: vec![],
        };
        let program = ExprCompiler::compile_with_options(
            exprs,
            Arc::new(schema.clone()),
            None,
            CompileOptions::default(),
            Some(&mut bindings),
        )?;
        Ok(Box::new(Self {
            program,
            calls: bindings.calls,
            volatile: exprs.iter().any(Expr::contains_volatile_external),
        }))
    }

    fn ensure_state(&self, state: &mut DriverUdfs) -> exn::Result<(), ExecError> {
        if state.slots.get_mut().is_empty() {
            let context = DriverContext::new(state.partition_index);
            *state.slots.get_mut() = self
                .calls
                .iter()
                .map(|call| call.create_state(&context).map_err(exec_error))
                .collect::<exn::Result<_, _>>()?;
        }
        Ok(())
    }

    pub(crate) fn eval(
        &self,
        batch: &RowVector,
        state: &mut DriverUdfs,
        ctx: Option<&crate::engine::ExecutionContext<'_>>,
    ) -> exn::Result<Vec<Vector>, ExecError> {
        self.ensure_state(state)?;
        let current = goose_vector::QueryDeadline::current();
        let deadline = ctx.map_or(current, |ctx| current.earliest(ctx.config.query_deadline));
        let cancelled = || ctx.is_some_and(|ctx| ctx.check_cancelled().is_err());
        let context = EvalContext::new(&cancelled, deadline);
        self.program.eval_with_external(
            batch,
            batch.selection.as_ref(),
            Slots {
                states: &state.slots,
                context: &context,
            },
        )
    }

    pub(crate) fn eval_filter(
        &self,
        batch: &RowVector,
        active: Option<&SelectivityVector>,
        state: &mut DriverUdfs,
        ctx: Option<&crate::engine::ExecutionContext<'_>>,
    ) -> exn::Result<SelectivityVector, ExecError> {
        self.ensure_state(state)?;
        let current = goose_vector::QueryDeadline::current();
        let deadline = ctx.map_or(current, |ctx| current.earliest(ctx.config.query_deadline));
        let cancelled = || ctx.is_some_and(|ctx| ctx.check_cancelled().is_err());
        let context = EvalContext::new(&cancelled, deadline);
        self.program.eval_filter_with_external(
            batch,
            active,
            Slots {
                states: &state.slots,
                context: &context,
            },
        )
    }
}
