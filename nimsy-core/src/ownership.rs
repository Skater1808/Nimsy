use std::collections::HashSet;

/// Tracks tensor bindings per scope for RAII-style cleanup (v0.1 foundation).
#[derive(Debug, Default)]
pub struct OwnershipTracker {
    scopes: Vec<HashSet<String>>,
}

impl OwnershipTracker {
    pub fn new() -> Self {
        Self {
            scopes: vec![HashSet::new()],
        }
    }

    pub fn bind(&mut self, name: &str, is_tensor: bool) {
        if is_tensor {
            if let Some(scope) = self.scopes.last_mut() {
                scope.insert(name.to_string());
            }
        }
    }

    pub fn enter_scope(&mut self) {
        self.scopes.push(HashSet::new());
    }

    pub fn exit_scope(&mut self) -> Vec<String> {
        if self.scopes.len() > 1 {
            self.scopes.pop().unwrap().into_iter().collect()
        } else {
            Vec::new()
        }
    }

    pub fn tensors_in_current_scope(&self) -> impl Iterator<Item = &String> {
        self.scopes.last().into_iter().flat_map(|s| s.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_tensor_bindings() {
        let mut tracker = OwnershipTracker::new();
        tracker.bind("a", true);
        tracker.bind("n", false);
        assert!(tracker.tensors_in_current_scope().any(|n| n == "a"));
        assert!(!tracker.tensors_in_current_scope().any(|n| n == "n"));
    }
}
