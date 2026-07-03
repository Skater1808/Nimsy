use std::collections::HashMap;

use miette::Result;

use crate::ast::{BinOp, Expr, Program, Stmt, Type};
use crate::error::NimsyError;
use crate::ownership::OwnershipTracker;
use crate::span::Span;
use crate::value::{TensorValue, Value};

#[derive(Debug, Default)]
pub struct EvalOutput {
    pub bindings: HashMap<String, Value>,
}

pub struct Evaluator<'source> {
    env: HashMap<String, Value>,
    ownership: OwnershipTracker,
    _source: &'source str,
}

impl<'source> Evaluator<'source> {
    pub fn new(source: &'source str) -> Self {
        Self {
            env: HashMap::new(),
            ownership: OwnershipTracker::new(),
            _source: source,
        }
    }

    pub fn eval(mut self, program: &Program) -> Result<EvalOutput> {
        for stmt in &program.stmts {
            self.eval_stmt(stmt)?;
        }
        Ok(EvalOutput {
            bindings: self.env,
        })
    }

    fn eval_stmt(&mut self, stmt: &Stmt) -> Result<()> {
        match stmt {
            Stmt::Let { name, ty, value, span } => {
                let val = self.eval_expr(value, Some(ty))?;
                self.ownership.bind(name, val.is_tensor());
                self.env.insert(name.clone(), val);
                let _ = span;
            }
            Stmt::Expr(expr) => {
                self.eval_expr(expr, None)?;
            }
        }
        Ok(())
    }

    fn eval_expr(&mut self, expr: &Expr, expected: Option<&Type>) -> Result<Value> {
        match expr {
            Expr::IntLit { value, .. } => Ok(Value::Int(*value)),
            Expr::FloatLit { value, .. } => Ok(Value::Float(*value)),
            Expr::Ident { name, span } => self.env.get(name).cloned().ok_or_else(|| {
                NimsyError::Runtime {
                    message: format!("undefined variable `{name}`"),
                    span: span.label(),
                }
                .into()
            }),
            Expr::Call { name, args, span } => {
                if !args.is_empty() {
                    return Err(NimsyError::Runtime {
                        message: format!("builtin `{name}` takes no arguments in v0.1"),
                        span: span.label(),
                    }
                    .into());
                }
                let Some(Type::Tensor { dims }) = expected else {
                    return Err(NimsyError::Runtime {
                        message: format!("`{name}()` requires Tensor declaration context"),
                        span: span.label(),
                    }
                    .into());
                };
                if dims.len() != 2 {
                    return Err(NimsyError::Runtime {
                        message: "v0.1 supports only 2D tensors".into(),
                        span: span.label(),
                    }
                    .into());
                }
                let tensor = match name.as_str() {
                    "zeros" => TensorValue::zeros(dims[0], dims[1]),
                    "ones" => TensorValue::ones(dims[0], dims[1]),
                    "rand" => TensorValue::rand(dims[0], dims[1]),
                    other => {
                        return Err(NimsyError::Runtime {
                            message: format!("unknown builtin `{other}`"),
                            span: span.label(),
                        }
                        .into())
                    }
                };
                Ok(Value::Tensor(tensor))
            }
            Expr::BinOp {
                op,
                left,
                right,
                span,
            } => {
                let l = self.eval_expr(left, None)?;
                let r = self.eval_expr(right, None)?;
                self.eval_binop(*op, l, r, *span)
            }
            Expr::MatMul { left, right, span } => {
                let l = self.eval_expr(left, None)?;
                let r = self.eval_expr(right, None)?;
                match (l, r) {
                    (Value::Tensor(a), Value::Tensor(b)) => {
                        if a.shape[1] != b.shape[0] {
                            return Err(NimsyError::ShapeMismatch {
                                left_name: "_".into(),
                                left_shape: a.shape.clone(),
                                right_name: "_".into(),
                                right_shape: b.shape.clone(),
                                detail: NimsyError::shape_mismatch_detail(&a.shape, &b.shape),
                                left_span: left.span().label(),
                                right_span: right.span().label(),
                                span: span.label(),
                            }
                            .into());
                        }
                        let result = a.data.dot(&b.data);
                        Ok(Value::Tensor(TensorValue {
                            data: result,
                            shape: vec![a.shape[0], b.shape[1]],
                        }))
                    }
                    _ => Err(NimsyError::Runtime {
                        message: "matrix multiplication requires tensor operands".into(),
                        span: span.label(),
                    }
                    .into()),
                }
            }
        }
    }

    fn eval_binop(&self, op: BinOp, left: Value, right: Value, span: Span) -> Result<Value> {
        match (op, left, right) {
            (BinOp::Add, Value::Int(a), Value::Int(b)) => Ok(Value::Int(a + b)),
            (BinOp::Sub, Value::Int(a), Value::Int(b)) => Ok(Value::Int(a - b)),
            (BinOp::Mul, Value::Int(a), Value::Int(b)) => Ok(Value::Int(a * b)),
            (BinOp::Div, Value::Int(a), Value::Int(b)) => Ok(Value::Int(a / b)),
            (BinOp::Add, Value::Float(a), Value::Float(b)) => Ok(Value::Float(a + b)),
            (BinOp::Sub, Value::Float(a), Value::Float(b)) => Ok(Value::Float(a - b)),
            (BinOp::Mul, Value::Float(a), Value::Float(b)) => Ok(Value::Float(a * b)),
            (BinOp::Div, Value::Float(a), Value::Float(b)) => Ok(Value::Float(a / b)),
            (op, l, r) => Err(NimsyError::Runtime {
                message: format!(
                    "unsupported operation `{op:?}` for `{}` and `{}`",
                    l, r
                ),
                span: span.label(),
            }
            .into()),
        }
    }
}

trait IsTensor {
    fn is_tensor(&self) -> bool;
}

impl IsTensor for Value {
    fn is_tensor(&self) -> bool {
        matches!(self, Value::Tensor(_))
    }
}
