/// Python interoperability via PyO3 (stub for v0.4+).
/// Enable with `feature = "python-bridge"` in a future release.
pub trait PythonBridge {
    fn import_module(&mut self, module: &str) -> Result<(), String>;
}

pub struct DisabledPythonBridge;

impl PythonBridge for DisabledPythonBridge {
    fn import_module(&mut self, _module: &str) -> Result<(), String> {
        Err("Python bridge not enabled in v0.1".into())
    }
}
