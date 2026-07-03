use crate::ast::Program;

#[derive(Debug)]
pub struct CompiledModule;

#[derive(Debug, thiserror::Error)]
#[error("JIT compilation is not yet implemented")]
pub struct JitError;

pub trait JitCompiler {
    fn compile(&self, ast: &Program) -> Result<CompiledModule, JitError>;
}

pub struct CraneliftJit;

impl JitCompiler for CraneliftJit {
    fn compile(&self, _ast: &Program) -> Result<CompiledModule, JitError> {
        Err(JitError)
    }
}
