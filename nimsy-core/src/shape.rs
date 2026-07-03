use std::collections::HashMap;

use miette::Result;

use crate::ast::{Expr, Program, Stmt, Type};
use crate::error::NimsyError;
use crate::span::Span;

pub struct ShapeChecker<'source> {
    env: HashMap<String, Vec<usize>>,
    _source: &'source str,
}

impl<'source> ShapeChecker<'source> {
    pub fn new(source: &'source str) -> Self {
        Self {
            env: HashMap::new(),
            _source: source,
        }
    }

    pub fn check(&mut self, program: &Program) -> Result<()> {
        for stmt in &program.stmts {
            self.check_stmt(stmt)?;
        }
        Ok(())
    }

    fn check_stmt(&mut self, stmt: &Stmt) -> Result<()> {
        match stmt {
            Stmt::Let { name, ty, value, span } => {
                let inferred = match (value, ty) {
                    (Expr::Call { name: fn_name, args, .. }, Type::Tensor { dims })
                        if args.is_empty()
                            && matches!(fn_name.as_str(), "zeros" | "ones" | "rand") =>
                    {
                        dims.clone()
                    }
                    _ => self.infer_shape(value)?,
                };
                match ty {
                    Type::Tensor { dims } => {
                        if inferred != *dims {
                            return Err(NimsyError::TypeMismatch {
                                message: format!(
                                    "shape mismatch for `{name}`: declared [{decl}] but expression yields [{expr}]",
                                    decl = dims
                                        .iter()
                                        .map(|d| d.to_string())
                                        .collect::<Vec<_>>()
                                        .join(", "),
                                    expr = inferred
                                        .iter()
                                        .map(|d| d.to_string())
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                ),
                                span: span.label(),
                            }
                            .into());
                        }
                        self.env.insert(name.clone(), inferred);
                    }
                    Type::Int | Type::Float => {
                        self.env.insert(name.clone(), vec![]);
                    }
                }
            }
            Stmt::Expr(expr) => {
                self.infer_shape(expr)?;
            }
        }
        Ok(())
    }

    fn infer_shape(&self, expr: &Expr) -> Result<Vec<usize>> {
        match expr {
            Expr::Ident { name, span } => self.env.get(name).cloned().ok_or_else(|| {
                NimsyError::TypeMismatch {
                    message: format!("undefined variable `{name}`"),
                    span: span.label(),
                }
                .into()
            }),
            Expr::Call { name, .. } => Err(NimsyError::TypeMismatch {
                message: format!(
                    "cannot infer shape for `{name}()` without declaration context"
                ),
                span: expr.span().label(),
            }
            .into()),
            Expr::MatMul { left, right, span } => {
                let left_shape = self.infer_shape(left)?;
                let right_shape = self.infer_shape(right)?;
                matmul_shape(&left_shape, &right_shape, left, right, *span)
            }
            Expr::BinOp { left, right, span, .. } => {
                let l = self.infer_shape(left)?;
                let r = self.infer_shape(right)?;
                if l == r {
                    Ok(l)
                } else {
                    Err(NimsyError::TypeMismatch {
                        message: format!("shape mismatch in binary op: [{l:?}] vs [{r:?}]"),
                        span: span.label(),
                    }
                    .into())
                }
            }
            Expr::IntLit { .. } | Expr::FloatLit { .. } => Ok(vec![]),
        }
    }
}

pub fn matmul_shape(
    left: &[usize],
    right: &[usize],
    left_expr: &Expr,
    right_expr: &Expr,
    span: Span,
) -> Result<Vec<usize>> {
    if left.len() != 2 || right.len() != 2 {
        return Err(NimsyError::TypeMismatch {
            message: "matrix multiplication requires 2D tensors".into(),
            span: span.label(),
        }
        .into());
    }

    if left[1] != right[0] {
        let left_name = expr_name(left_expr);
        let right_name = expr_name(right_expr);
        return Err(NimsyError::ShapeMismatch {
            left_name,
            left_shape: left.to_vec(),
            right_name,
            right_shape: right.to_vec(),
            detail: NimsyError::shape_mismatch_detail(left, right),
            left_span: left_expr.span().label(),
            right_span: right_expr.span().label(),
            span: span.label(),
        }
        .into());
    }

    Ok(vec![left[0], right[1]])
}

fn expr_name(expr: &Expr) -> String {
    match expr {
        Expr::Ident { name, .. } => name.clone(),
        _ => "_".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_shape_ok() {
        let result = matmul_shape(
            &[3, 4],
            &[4, 2],
            &Expr::Ident {
                name: "a".into(),
                span: Span::default(),
            },
            &Expr::Ident {
                name: "b".into(),
                span: Span::default(),
            },
            Span::default(),
        )
        .unwrap();
        assert_eq!(result, vec![3, 2]);
    }

    #[test]
    fn matmul_shape_error() {
        let err = matmul_shape(
            &[3, 4],
            &[5, 2],
            &Expr::Ident {
                name: "a".into(),
                span: Span::default(),
            },
            &Expr::Ident {
                name: "b".into(),
                span: Span::default(),
            },
            Span::default(),
        );
        assert!(err.is_err());
    }
}
