use miette::Diagnostic;
use miette::NamedSource;
use thiserror::Error;

#[derive(Debug, Error, Diagnostic)]
pub enum NimsyError {
    #[error("{message}")]
    #[diagnostic(code(nimsy::lexer))]
    Lexer { message: String, #[label("here")] span: (usize, usize) },

    #[error("{message}")]
    #[diagnostic(code(nimsy::parser))]
    Parser { message: String, #[label("here")] span: (usize, usize) },

    #[error("type mismatch: {message}")]
    #[diagnostic(code(nimsy::type_check))]
    TypeMismatch {
        message: String,
        #[label("here")]
        span: (usize, usize),
    },

    #[error("shape mismatch in matrix multiplication (@): {detail}")]
    #[diagnostic(
        code(nimsy::shape),
        help("inner dimensions must match for `@`: left.cols == right.rows")
    )]
    ShapeMismatch {
        left_name: String,
        left_shape: Vec<usize>,
        right_name: String,
        right_shape: Vec<usize>,
        detail: String,
        #[label("left operand")]
        left_span: (usize, usize),
        #[label("right operand")]
        right_span: (usize, usize),
        #[label("assignment")]
        span: (usize, usize),
    },

    #[error("{message}")]
    #[diagnostic(code(nimsy::runtime))]
    Runtime {
        message: String,
        #[label("here")]
        span: (usize, usize),
    },
}

impl NimsyError {
    pub fn shape_mismatch_detail(left_shape: &[usize], right_shape: &[usize]) -> String {
        if left_shape.len() >= 2 && right_shape.len() >= 2 {
            let left_cols = left_shape[1];
            let right_rows = right_shape[0];
            format!(
                "expected left.cols ({left_cols}) == right.rows ({right_rows}), got {left_cols} ≠ {right_rows}\n\
                 left shape:  {left_shape:?}\n\
                 right shape: {right_shape:?}"
            )
        } else {
            String::new()
        }
    }
}

pub fn attach_source(err: NimsyError, source: &str, filename: &str) -> miette::Report {
    let named = NamedSource::new(filename, source.to_string());
    miette::Report::new(err).with_source_code(named)
}
