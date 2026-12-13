//! Paged KV storage (device tensors) and block bookkeeping (CPU): ref counts,
//! an intrusive LRU free list, and the prefix index.
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use std::collections::HashMap;

pub type BlockId = u32;
const NIL: u32 = u32::MAX;

/// Per-layer K/V storage, each `[num_blocks * block_size, kv_heads * head_dim]`.
pub struct KvCache {
    pub layers: Vec<(Tensor, Tensor)>,
}

impl KvCache {
    pub fn new(n_layers: usize, slots: usize, width: usize, dtype: DType, dev: &Device) -> Result<Self> {
        let layers = (0..n_layers)
            .map(|_| Ok((Tensor::zeros((slots, width), dtype, dev)?, Tensor::zeros((slots, width), dtype, dev)?)))
            .collect::<Result<_>>()?;
        Ok(Self { layers })
    }
    pub fn bytes(n_layers: usize, slots: usize, width: usize, dtype: DType) -> usize {
        2 * n_layers * slots * width * dtype.size_in_bytes()
    }
}

pub type HashFn = fn(u128, &[u32]) -> u128;

/// Chained block hash: xxh3-128 over (parent hash, token ids).
pub fn chain_hash(parent: u128, toks: &[u32]) -> u128 {
    let mut buf = Vec::with_capacity(16 + 4 * toks.len());
    buf.extend_from_slice(&parent.to_le_bytes());
    for t in toks {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    xxhash_rust::xxh3::xxh3_128(&buf)
}

#[derive(Default, Debug, Clone, Copy)]
pub struct PoolStats {
    pub prefix_hits: u64,
    pub prefix_queries: u64,
    pub evicted_cached: u64,
}

/// Block metadata. Free list order: head = next to allocate. Never-hashed blocks
/// are pushed at the head, cached (hashed, ref 0) blocks at the tail, so cached
/// blocks are reclaimed in least-recently-freed order.
pub struct BlockPool {
    pub block_size: usize,
    ref_cnt: Vec<u32>,
    hash: Vec<Option<u128>>,
    toks: Vec<Vec<u32>>,
    prev: Vec<u32>,
    next: Vec<u32>,
    in_free: Vec<bool>,
    head: u32,
    tail: u32,
    n_free: usize,
    index: HashMap<u128, BlockId>,
    hasher: HashFn,
    pub stats: PoolStats,
}

impl BlockPool {
    pub fn new(num_blocks: usize, block_size: usize) -> Self {
        Self::with_hasher(num_blocks, block_size, chain_hash)
    }
    pub fn with_hasher(n: usize, block_size: usize, hasher: HashFn) -> Self {
        let mut p = Self {
            block_size,
            ref_cnt: vec![0; n],
            hash: vec![None; n],
            toks: vec![Vec::new(); n],
            prev: vec![NIL; n],
            next: vec![NIL; n],
            in_free: vec![false; n],
            head: NIL,
            tail: NIL,
            n_free: 0,
            index: HashMap::new(),
            hasher,
            stats: PoolStats::default(),
        };
        for b in 0..n as u32 {
            p.push_tail(b);
        }
        p
    }
    pub fn num_blocks(&self) -> usize {
        self.ref_cnt.len()
    }
    pub fn num_free(&self) -> usize {
        self.n_free
    }
    pub fn num_cached(&self) -> usize {
        self.index.len()
    }
    pub fn hash(&self, parent: u128, toks: &[u32]) -> u128 {
        (self.hasher)(parent, toks)
    }

    fn push_tail(&mut self, b: u32) {
        let i = b as usize;
        self.prev[i] = self.tail;
        self.next[i] = NIL;
        if self.tail != NIL { self.next[self.tail as usize] = b } else { self.head = b }
        self.tail = b;
        self.in_free[i] = true;
        self.n_free += 1;
    }
    fn push_head(&mut self, b: u32) {
        let i = b as usize;
        self.next[i] = self.head;
        self.prev[i] = NIL;
        if self.head != NIL { self.prev[self.head as usize] = b } else { self.tail = b }
        self.head = b;
        self.in_free[i] = true;
        self.n_free += 1;
    }
    fn unlink(&mut self, b: u32) {
        let i = b as usize;
        let (p, n) = (self.prev[i], self.next[i]);
        if p != NIL { self.next[p as usize] = n } else { self.head = n }
        if n != NIL { self.prev[n as usize] = p } else { self.tail = p }
        self.in_free[i] = false;
        self.n_free -= 1;
    }

    /// Take a free block (evicting its cached contents if any).
    pub fn alloc(&mut self) -> Option<BlockId> {
        let b = self.head;
        if b == NIL {
            return None;
        }
        self.unlink(b);
        if let Some(h) = self.hash[b as usize].take() {
            self.index.remove(&h);
            self.toks[b as usize].clear();
            self.stats.evicted_cached += 1;
        }
        self.ref_cnt[b as usize] = 1;
        Some(b)
    }

    pub fn release(&mut self, b: BlockId) {
        let i = b as usize;
        debug_assert!(self.ref_cnt[i] > 0);
        self.ref_cnt[i] -= 1;
        if self.ref_cnt[i] == 0 {
            if self.hash[i].is_some() { self.push_tail(b) } else { self.push_head(b) }
        }
    }

    /// Look up a cached full block; token contents are compared so a hash
    /// collision can never return the wrong KV.
    pub fn lookup(&mut self, h: u128, toks: &[u32]) -> Option<BlockId> {
        self.stats.prefix_queries += 1;
        let b = *self.index.get(&h)?;
        if self.toks[b as usize] != toks {
            return None;
        }
        self.stats.prefix_hits += 1;
        Some(b)
    }

    /// Take a reference on a cached block found by `lookup`.
    pub fn acquire(&mut self, b: BlockId) {
        let i = b as usize;
        if self.ref_cnt[i] == 0 {
            self.unlink(b);
        }
        self.ref_cnt[i] += 1;
    }

    /// Register a block that just became full. If another block already holds
    /// this hash, the existing entry is kept and this block stays private.
    pub fn commit(&mut self, b: BlockId, h: u128, toks: &[u32]) {
        if self.index.contains_key(&h) || self.hash[b as usize].is_some() {
            return;
        }
        self.index.insert(h, b);
        self.hash[b as usize] = Some(h);
        self.toks[b as usize] = toks.to_vec();
    }

    pub fn ref_count(&self, b: BlockId) -> u32 {
        self.ref_cnt[b as usize]
    }
    pub fn is_free(&self, b: BlockId) -> bool {
        self.in_free[b as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lru_and_prefix() {
        let mut p = BlockPool::new(3, 4);
        let a = p.alloc().unwrap();
        let b = p.alloc().unwrap();
        let h = p.hash(0, &[1, 2, 3, 4]);
        p.commit(a, h, &[1, 2, 3, 4]);
        p.release(a); // cached -> tail
        p.release(b); // plain -> head
        assert_eq!(p.num_free(), 3);
        assert_eq!(p.alloc(), Some(b)); // plain reused first
        let c = p.alloc().unwrap();
        assert_ne!(c, a); // remaining never-used block before the cached one
        assert_eq!(p.lookup(h, &[1, 2, 3, 4]), Some(a));
        p.acquire(a);
        assert_eq!(p.num_free(), 0);
        assert_eq!(p.alloc(), None);
        p.release(a);
        assert_eq!(p.alloc(), Some(a)); // evicts the cached block
        assert_eq!(p.lookup(h, &[1, 2, 3, 4]), None);
    }
    #[test]
    fn collision_is_rejected() {
        let mut p = BlockPool::with_hasher(2, 2, |_, _| 7);
        let a = p.alloc().unwrap();
        let h = p.hash(0, &[1, 2]);
        p.commit(a, h, &[1, 2]);
        let h2 = p.hash(0, &[3, 4]);
        assert_eq!(h, h2);
        assert_eq!(p.lookup(h2, &[3, 4]), None);
        assert_eq!(p.lookup(h, &[1, 2]), Some(a));
    }
}
