use std::collections::HashMap;

use miette::Result;

use crate::ast::{Expr, Program, Stmt, Type};
use crate::error::NimsyError;
use crate::span::Span;

pub struct TypeChecker<'source> {
    env: HashMap<String, Type>,
    _source: &'source str,
}

impl<'source> TypeChecker<'source> {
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
                self.env.insert(name.clone(), ty.clone());
                let inferred = match (value, ty) {
                    (Expr::Call { name: fn_name, args, .. }, Type::Tensor { .. })
                        if args.is_empty()
                            && matches!(fn_name.as_str(), "zeros" | "ones" | "rand") =>
                    {
                        ty.clone()
                    }
                    _ => self.infer_expr(value)?,
                };
                if &inferred != ty {
                    return Err(NimsyError::TypeMismatch {
                        message: format!(
                            "declared type `{}` does not match inferred type `{}` for `{name}`",
                            display_type(ty),
                            display_type(&inferred),
                        ),
                        span: span.label(),
                    }
                    .into());
                }
            }
            Stmt::Expr(expr) => {
                self.infer_expr(expr)?;
            }
        }
        Ok(())
    }

    fn infer_expr(&self, expr: &Expr) -> Result<Type> {
        match expr {
            Expr::IntLit { .. } => Ok(Type::Int),
            Expr::FloatLit { .. } => Ok(Type::Float),
            Expr::Ident { name, span } => self.env.get(name).cloned().ok_or_else(|| {
                NimsyError::TypeMismatch {
                    message: format!("undefined variable `{name}`"),
                    span: span.label(),
                }
                .into()
            }),
            Expr::Call { name, args, span } => self.infer_call(name, args, *span),
            Expr::BinOp { op, left, right, span } => {
                let left_ty = self.infer_expr(left)?;
                let right_ty = self.infer_expr(right)?;
                match (left_ty, right_ty) {
                    (Type::Int, Type::Int) => Ok(Type::Int),
                    (Type::Float, Type::Float) => Ok(Type::Float),
                    (Type::Int, Type::Float) | (Type::Float, Type::Int) => Ok(Type::Float),
                    (Type::Tensor { dims: l }, Type::Tensor { dims: r }) if l == r => {
                        Ok(Type::Tensor { dims: l })
                    }
                    (l, r) => Err(NimsyError::TypeMismatch {
                        message: format!(
                            "binary operation `{op:?}` not supported for `{}` and `{}`",
                            display_type(&l),
                            display_type(&r)
                        ),
                        span: span.label(),
                    }
                    .into()),
                }
            }
            Expr::MatMul { left, right, span } => {
                let left_ty = self.infer_expr(left)?;
                let right_ty = self.infer_expr(right)?;
                match (&left_ty, &right_ty) {
                    (Type::Tensor { dims: l }, Type::Tensor { dims: r })
                        if l.len() == 2 && r.len() == 2 =>
                    {
                        if l[1] != r[0] {
                            return Err(shape_error(left, right, left_ty, right_ty, *span));
                        }
                        Ok(Type::Tensor {
                            dims: vec![l[0], r[1]],
                        })
                    }
                    (l, r) => Err(NimsyError::TypeMismatch {
                        message: format!(
                            "matrix multiplication requires 2D tensors, got `{} @ {}`",
                            display_type(l),
                            display_type(r)
                        ),
                        span: span.label(),
                    }
                    .into()),
                }
            }
        }
    }

    fn infer_call(&self, name: &str, args: &[Expr], span: Span) -> Result<Type> {
        if !args.is_empty() {
            return Err(NimsyError::TypeMismatch {
                message: format!("builtin `{name}` takes no arguments in v0.1"),
                span: span.label(),
            }
            .into());
        }

        match name {
            "zeros" | "ones" | "rand" => Err(NimsyError::TypeMismatch {
                message: format!(
                    "cannot infer tensor shape for `{name}()` without surrounding `let` declaration"
                ),
                span: span.label(),
            }
            .into()),
            other => Err(NimsyError::TypeMismatch {
                message: format!("unknown function `{other}`"),
                span: span.label(),
            }
            .into()),
        }
    }
}

fn display_type(ty: &Type) -> String {
    match ty {
        Type::Int => "Int".into(),
        Type::Float => "Float".into(),
        Type::Tensor { dims } => {
            let dims = dims
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!("Tensor[{dims}]")
        }
    }
}

fn shape_error(
    left: &Expr,
    right: &Expr,
    left_ty: Type,
    right_ty: Type,
    span: Span,
) -> miette::Report {
    let (left_name, left_shape) = expr_shape_info(left, left_ty);
    let (right_name, right_shape) = expr_shape_info(right, right_ty);
    let detail = NimsyError::shape_mismatch_detail(&left_shape, &right_shape);
    NimsyError::ShapeMismatch {
        left_name,
        left_shape,
        right_name,
        right_shape,
        detail,
        left_span: left.span().label(),
        right_span: right.span().label(),
        span: span.label(),
    }
    .into()
}

fn expr_shape_info(expr: &Expr, ty: Type) -> (String, Vec<usize>) {
    let name = match expr {
        Expr::Ident { name, .. } => name.clone(),
        _ => "_".into(),
    };
    let shape = match ty {
        Type::Tensor { dims } => dims,
        _ => vec![],
    };
    (name, shape)
}
