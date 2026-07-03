#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F64,
}

pub type TensorHandle = u64;

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct BackendError {
    pub message: String,
}

pub trait HardwareBackend {
    fn alloc(&self, shape: &[usize], dtype: DType) -> TensorHandle;
    fn matmul(
        &self,
        a: &TensorHandle,
        b: &TensorHandle,
    ) -> Result<TensorHandle, BackendError>;
    fn dealloc(&self, handle: TensorHandle);
}

pub struct CpuBackend;

impl HardwareBackend for CpuBackend {
    fn alloc(&self, _shape: &[usize], _dtype: DType) -> TensorHandle {
        0
    }

    fn matmul(
        &self,
        _a: &TensorHandle,
        _b: &TensorHandle,
    ) -> Result<TensorHandle, BackendError> {
        Err(BackendError {
            message: "CPU backend matmul delegated to ndarray evaluator in v0.1".into(),
        })
    }

    fn dealloc(&self, _handle: TensorHandle) {}
}
