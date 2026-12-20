//! Compact open-addressing hash table for `(left, right) -> merged_base_id`.
//!
//! Pair lookups dominate BPE encoding. Keeping a small flat table with a
//! cheap 32-bit mix avoids `HashMap`'s SipHash and pointer-heavy buckets while
//! remaining entirely in the standard library.

const EMPTY: u64 = u64::MAX;

#[derive(Debug, Clone)]
pub struct PairMap {
    keys: Vec<u64>,
    values: Vec<u32>,
    mask: usize,
}

impl PairMap {
    pub fn with_capacity_for(pair_count: usize) -> Self {
        let mut capacity = 8usize;
        while capacity < pair_count.saturating_mul(2) {
            capacity <<= 1;
        }
        PairMap {
            keys: vec![EMPTY; capacity],
            values: vec![0; capacity],
            mask: capacity - 1,
        }
    }

    #[inline]
    fn hash(key: u64, mask: usize) -> usize {
        let left = (key >> 32) as u32;
        let right = key as u32;
        let mixed = left
            .wrapping_mul(0x9E37_79B1)
            ^ right.wrapping_mul(0x85EB_CA77);
        ((mixed ^ (mixed >> 16)) as usize) & mask
    }

    #[inline]
    pub fn insert(&mut self, key: u64, value: u32) {
        debug_assert_ne!(key, EMPTY);
        let mut idx = Self::hash(key, self.mask);
        loop {
            let existing = self.keys[idx];
            if existing == key {
                // Match Python load: later records with the same parts win.
                self.values[idx] = value;
                return;
            }
            if existing == EMPTY {
                self.keys[idx] = key;
                self.values[idx] = value;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub fn get_pair(&self, left: u32, right: u32) -> u32 {
        let key = ((left as u64) << 32) | right as u64;
        if key == EMPTY {
            return u32::MAX;
        }
        let mixed = left
            .wrapping_mul(0x9E37_79B1)
            ^ right.wrapping_mul(0x85EB_CA77);
        let mut idx = ((mixed ^ (mixed >> 16)) as usize) & self.mask;
        loop {
            let existing = self.keys[idx];
            if existing == key {
                return self.values[idx];
            }
            if existing == EMPTY {
                return u32::MAX;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}
