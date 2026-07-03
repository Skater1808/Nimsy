pub mod ast;
pub mod autograd;
pub mod backend;
pub mod error;
pub mod eval;
pub mod jit;
pub mod lexer;
pub mod ownership;
pub mod parser;
pub mod python;
pub mod shape;
pub mod span;
pub mod stream;
pub mod token;
pub mod type_checker;
pub mod types;
pub mod value;

pub use error::{attach_source, NimsyError};

use miette::Result;

use crate::ast::Program;
use crate::eval::Evaluator;
use crate::lexer::Lexer;
use crate::parser::Parser;
use crate::shape::ShapeChecker;
use crate::type_checker::TypeChecker;

fn map_err(err: NimsyError, source: &str, filename: &str) -> miette::Report {
    attach_source(err, source, filename)
}

/// Compile and optionally run a Nimsy source program.
pub fn compile(source: &str, filename: &str) -> Result<Program> {
    let tokens = Lexer::new(source, filename)
        .tokenize()
        .map_err(|e| map_err(downcast_nimsy(e), source, filename))?;
    let program = Parser::new(tokens, source)
        .parse()
        .map_err(|e| map_err(downcast_nimsy(e), source, filename))?;
    TypeChecker::new(source)
        .check(&program)
        .map_err(|e| map_err(downcast_nimsy(e), source, filename))?;
    ShapeChecker::new(source)
        .check(&program)
        .map_err(|e| map_err(downcast_nimsy(e), source, filename))?;
    Ok(program)
}

/// Compile and execute a Nimsy source program.
pub fn run(source: &str, filename: &str) -> Result<eval::EvalOutput> {
    let program = compile(source, filename)?;
    Evaluator::new(source)
        .eval(&program)
        .map_err(|e| map_err(downcast_nimsy(e), source, filename))
}

/// Static analysis only (no execution).
pub fn check(source: &str, filename: &str) -> Result<()> {
    compile(source, filename)?;
    Ok(())
}

fn downcast_nimsy(report: miette::Report) -> NimsyError {
    report
        .downcast::<NimsyError>()
        .unwrap_or_else(|report| NimsyError::Runtime {
            message: report.to_string(),
            span: (0, 0),
        })
}

#[cfg(test)]
mod integration {
    use super::*;

    #[test]
    fn matmul_ok_compiles_and_runs() {
        let source = include_str!("../../examples/matmul_ok.nim");
        let output = run(source, "matmul_ok.nim").expect("should run");
        assert_eq!(output.bindings.get("c").unwrap().tensor_shape(), Some(vec![3, 2]));
    }

    #[test]
    fn matmul_shape_error_fails_check() {
        let source = include_str!("../../examples/matmul_shape_error.nim");
        let err = check(source, "matmul_shape_error.nim");
        assert!(err.is_err());
    }
}
