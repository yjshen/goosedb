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

use goose_ir::{
    ColumnId, CteDef, DataType, Expr, ExternalScalarRef, Fallibility, Field, LogicalPlan, Schema,
    TableScanSpec, Volatility, col_ref, lit,
};
use goose_optimizer::rules::{InlineCte, PredicatePushdown, RedundantElimination};
use goose_optimizer::{Optimizer, OptimizerRule, TraceOptions};

fn call_with(volatility: Volatility, fallibility: Fallibility, args: Vec<Expr>) -> Expr {
    let argument_types = args.iter().map(Expr::get_type).collect();
    Expr::ExternalScalar {
        udf: Box::new(ExternalScalarRef {
            id: goose_ir::FunctionId::new("test", "TEST_COUNTER", 1),
            payload: vec![4],
            argument_types,
            return_type: DataType::Int64,
            volatility,
            fallibility,
            nullable: false,
            null_handling: goose_ir::NullHandling::Strict,
        }),
        args,
    }
}

fn call(volatility: Volatility) -> Expr {
    call_with(volatility, Fallibility::Infallible, vec![])
}

fn field(name: &str, id: u32) -> Field {
    Field::new(name, DataType::Int64, false).with_id(ColumnId(id))
}

fn project(external: bool) -> LogicalPlan {
    let x = field("x", 1);
    let value = if external {
        call(Volatility::Volatile)
    } else {
        lit(7i64)
    };
    LogicalPlan::Project {
        exprs: vec![col_ref(&x), value],
        input: Box::new(LogicalPlan::TableScan(TableScanSpec::new(
            "t",
            Schema::new(vec![x]),
        ))),
        schema: Schema::new(vec![field("a", 2), field("b", 3)]),
    }
}

fn trace(plan: LogicalPlan, rule: impl OptimizerRule + 'static, changed: bool) -> String {
    let options = TraceOptions::default()
        .with_facts(true)
        .with_verify(true)
        .with_all_passes(true)
        .with_why_not("all");
    let result = Optimizer::with_rules(vec![Box::new(rule)], 1)
        .optimize_with_trace_options(plan, None, &options)
        .unwrap();
    let rendered = result.render_trace(&options);
    assert!(!result.has_verify_errors(), "{rendered}");
    assert_eq!(
        result.trace.iter().any(|p| p.changed),
        changed,
        "{rendered}"
    );
    rendered
}

#[test]
fn pushdown_requires_a_safe_sibling() {
    for (external, expected) in [
        (false, include_str!("snapshots/external_pushdown.txt")),
        (true, include_str!("snapshots/external_barrier.txt")),
    ] {
        let plan = LogicalPlan::Filter {
            input: Box::new(project(external)),
            predicate: col_ref(&field("a", 2)).gt(lit(0i64)),
        };
        let rendered = trace(plan, PredicatePushdown, !external);
        assert_eq!(rendered.trim(), expected.trim());
    }
}

#[test]
fn merge_and_inline_cannot_duplicate_a_counter() {
    let b = col_ref(&field("b", 3));
    let plan = LogicalPlan::Project {
        exprs: vec![b.clone(), b],
        input: Box::new(project(true)),
        schema: Schema::new(vec![field("u", 4), field("v", 5)]),
    };
    let merge = trace(plan, RedundantElimination, false);
    let reference = |id| LogicalPlan::CteRef {
        id: 1,
        schema: Schema::new(vec![field("a", id), field("b", id + 1)]),
    };
    let plan = LogicalPlan::WithCtes {
        ctes: vec![CteDef {
            id: 1,
            plan: project(true),
            materialized: false,
        }],
        body: Box::new(LogicalPlan::Union {
            inputs: vec![reference(10), reference(20)],
            schema: Schema::new(vec![field("a", 10), field("b", 11)]),
        }),
    };
    let inline = trace(plan, InlineCte, false);
    assert_eq!(
        merge.trim(),
        include_str!("snapshots/external_merge.txt").trim()
    );
    assert_eq!(
        inline.trim(),
        include_str!("snapshots/external_inline.txt").trim()
    );
}

#[test]
fn pushdown_through_deterministic_project_with_unreferenced_fallible_external() {
    for volatility in [Volatility::Immutable, Volatility::Stable] {
        let x = field("x", 1);
        let ext_div = call_with(volatility, Fallibility::Fallible, vec![col_ref(&x)]);
        let proj = LogicalPlan::Project {
            exprs: vec![col_ref(&x), ext_div],
            input: Box::new(LogicalPlan::TableScan(TableScanSpec::new(
                "t",
                Schema::new(vec![x.clone()]),
            ))),
            schema: Schema::new(vec![field("a", 2), field("b", 3)]),
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(proj),
            predicate: col_ref(&field("a", 2)).gt(lit(1i64)),
        };
        let result = Optimizer::with_rules(vec![Box::new(PredicatePushdown)], 1)
            .optimize_with_trace_options(plan, None, &TraceOptions::default().with_verify(true))
            .unwrap();
        assert!(!result.has_verify_errors());
        assert!(
            result.trace.iter().any(|p| p.changed),
            "expected pushdown for volatility={volatility:?}"
        );
        let LogicalPlan::Project { input, .. } = &result.plan else {
            panic!(
                "expected Project at root after pushdown, got {:?}",
                result.plan
            );
        };
        let LogicalPlan::Filter {
            predicate,
            input: scan,
        } = input.as_ref()
        else {
            panic!("expected pushed Filter below Project, got {input:?}");
        };
        assert_eq!(*predicate, col_ref(&x).gt(lit(1i64)));
        let LogicalPlan::TableScan(spec) = scan.as_ref() else {
            panic!("expected TableScan below Filter");
        };
        assert_eq!(spec.filters, vec![col_ref(&x).gt(lit(1i64))]);
    }
}

#[test]
fn pushdown_does_not_inline_referenced_fallible_external_but_splits_safe_conjunct() {
    let x = field("x", 1);
    let ext_div = call_with(
        Volatility::Immutable,
        Fallibility::Fallible,
        vec![col_ref(&x)],
    );
    let make_proj = || LogicalPlan::Project {
        exprs: vec![col_ref(&x), ext_div.clone()],
        input: Box::new(LogicalPlan::TableScan(TableScanSpec::new(
            "t",
            Schema::new(vec![x.clone()]),
        ))),
        schema: Schema::new(vec![field("a", 2), field("b", 3)]),
    };

    // 1. Predicate referencing only the fallible ExternalScalar output column `b` stays above Project.
    let only_ext = LogicalPlan::Filter {
        input: Box::new(make_proj()),
        predicate: col_ref(&field("b", 3)).gt(lit(0i64)),
    };
    trace(only_ext, PredicatePushdown, false);

    // 2. Predicate directly containing an ExternalScalar stays above Project.
    let direct_ext = LogicalPlan::Filter {
        input: Box::new(make_proj()),
        predicate: call_with(
            Volatility::Immutable,
            Fallibility::Fallible,
            vec![col_ref(&field("a", 2))],
        )
        .gt(lit(0i64)),
    };
    trace(direct_ext, PredicatePushdown, false);

    // 3. Combined predicate `a > 1 AND b > 0` pushes ONLY `x > 1` below Project and keeps `b > 0` above.
    let combined = LogicalPlan::Filter {
        input: Box::new(make_proj()),
        predicate: col_ref(&field("a", 2))
            .gt(lit(1i64))
            .and(col_ref(&field("b", 3)).gt(lit(0i64))),
    };
    let result = Optimizer::with_rules(vec![Box::new(PredicatePushdown)], 1)
        .optimize_with_trace_options(combined, None, &TraceOptions::default().with_verify(true))
        .unwrap();
    assert!(!result.has_verify_errors());
    assert!(result.trace.iter().any(|p| p.changed));
    let LogicalPlan::Filter {
        predicate: outer_pred,
        input: proj,
    } = &result.plan
    else {
        panic!(
            "expected residual Filter above Project, got {:?}",
            result.plan
        );
    };
    assert_eq!(*outer_pred, col_ref(&field("b", 3)).gt(lit(0i64)));
    let LogicalPlan::Project { input: inner, .. } = proj.as_ref() else {
        panic!("expected Project below residual Filter");
    };
    let LogicalPlan::Filter {
        predicate: inner_pred,
        ..
    } = inner.as_ref()
    else {
        panic!("expected pushed Filter below Project");
    };
    assert_eq!(*inner_pred, col_ref(&x).gt(lit(1i64)));
}
