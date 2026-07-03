use std::fmt;

use ndarray::Array2;

use crate::span::Span;

#[derive(Debug, Clone)]
pub enum Value {
    Int(i64),
    Float(f64),
    Tensor(TensorValue),
}

#[derive(Debug, Clone)]
pub struct TensorValue {
    pub data: Array2<f64>,
    pub shape: Vec<usize>,
}

impl Value {
    pub fn tensor_shape(&self) -> Option<Vec<usize>> {
        match self {
            Value::Tensor(t) => Some(t.shape.clone()),
            _ => None,
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Int(v) => write!(f, "{v}"),
            Value::Float(v) => write!(f, "{v}"),
            Value::Tensor(t) => write!(f, "Tensor{:?}", t.shape),
        }
    }
}

impl TensorValue {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            data: Array2::<f64>::zeros((rows, cols)),
            shape: vec![rows, cols],
        }
    }

    pub fn ones(rows: usize, cols: usize) -> Self {
        Self {
            data: Array2::<f64>::ones((rows, cols)),
            shape: vec![rows, cols],
        }
    }

    pub fn rand(rows: usize, cols: usize) -> Self {
        Self {
            data: Array2::<f64>::from_elem((rows, cols), 0.5),
            shape: vec![rows, cols],
        }
    }
}

pub fn value_type_name(value: &Value) -> &'static str {
    match value {
        Value::Int(_) => "Int",
        Value::Float(_) => "Float",
        Value::Tensor(_) => "Tensor",
    }
}

pub fn value_span(_value: &Value) -> Span {
    Span::default()
}
