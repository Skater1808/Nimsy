/// Native data streaming constructs (stub for v0.4+).
pub trait DataStream<T> {
    fn next_batch(&mut self) -> Option<T>;
}

pub struct EmptyStream;

impl<T> DataStream<T> for EmptyStream {
    fn next_batch(&mut self) -> Option<T> {
        None
    }
}
