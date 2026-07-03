/// Implicit autograd engine (stub for v0.2+).
pub trait AutogradEngine {
    fn mark_loss(&mut self, node_id: u64);
    fn backward(&mut self);
}

pub struct NoopAutograd;

impl AutogradEngine for NoopAutograd {
    fn mark_loss(&mut self, _node_id: u64) {}
    fn backward(&mut self) {}
}
