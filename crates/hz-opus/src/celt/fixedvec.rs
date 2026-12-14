//! Initialized, fixed-capacity scratch storage for CELT.
#[derive(Clone, Debug)]
pub struct FixedVec<T, const N: usize> {
    data: [T; N],
    len: usize,
}
impl<T: Copy + Default, const N: usize> FixedVec<T, N> {
    pub fn push(&mut self, v: T) {
        self.data[self.len] = v;
        self.len += 1;
    }
    pub fn new() -> Self {
        Self {
            data: [T::default(); N],
            len: 0,
        }
    }
    pub fn from_value(v: T, n: usize) -> Self {
        assert!(n <= N);
        Self {
            data: [v; N],
            len: n,
        }
    }
    pub fn from_slice(x: &[T]) -> Self {
        let mut b = Self::new();
        b.extend_from_slice(x);
        b
    }
    pub fn extend_from_slice(&mut self, x: &[T]) {
        self.data[self.len..self.len + x.len()].copy_from_slice(x);
        self.len += x.len();
    }
    pub fn resize(&mut self, n: usize, v: T) {
        if n > self.len {
            self.data[self.len..n].fill(v);
        }
        self.len = n;
    }
}
impl<T, const N: usize> std::ops::Deref for FixedVec<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.data[..self.len]
    }
}
impl<T, const N: usize> std::ops::DerefMut for FixedVec<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.data[..self.len]
    }
}
