//! Deterministic xoshiro256** RNG and stream-key helpers.
//!
//! This mirrors `src/core/meshTools.H` bit-for-bit so that Rust and C++
//! particle streams remain comparable during the migration period.

pub const DEFAULT_IDENTITY_QUANTUM: f64 = 1.0e-6;

#[inline]
pub fn hash_mix(mut state: u64, value: u64) -> u64 {
    state ^= value;
    state.wrapping_mul(1099511628211u64)
}

#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9u64);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111ebu64);
    z ^ (z >> 31)
}

#[inline]
fn splitmix(z: &mut u64) -> u64 {
    *z = z.wrapping_add(0x9e3779b97f4a7c15u64);
    let mut x = *z;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9u64);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111ebu64);
    x ^ (x >> 31)
}

#[inline]
fn rotl(x: u64, k: u32) -> u64 {
    (x << k) | (x >> (64 - k))
}

#[derive(Debug, Clone)]
pub struct Rng {
    s0: u64,
    s1: u64,
    s2: u64,
    s3: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9e3779b97f4a7c15u64);
        let s0 = splitmix(&mut z);
        let s1 = splitmix(&mut z);
        let s2 = splitmix(&mut z);
        let s3 = splitmix(&mut z);
        Self { s0, s1, s2, s3 }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let r = rotl(self.s1.wrapping_mul(5), 7).wrapping_mul(9);
        let t = self.s1 << 17;
        self.s2 ^= self.s0;
        self.s3 ^= self.s1;
        self.s1 ^= self.s2;
        self.s0 ^= self.s3;
        self.s2 ^= t;
        self.s3 = rotl(self.s3, 45);
        r
    }

    #[inline]
    pub fn uniform01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    #[inline]
    pub fn gauss_normal(&mut self) -> f64 {
        let mut u1 = 1.0 - self.uniform01();
        if u1 < f64::MIN_POSITIVE {
            u1 = f64::MIN_POSITIVE;
        }
        let u2 = self.uniform01();
        (-2.0 * u1.ln()).sqrt() * (6.28318530717958647692 * u2).cos()
    }
}

fn quantized_component(component: f64, quantum: f64) -> i64 {
    (component / quantum).round() as i64
}

#[inline]
fn push_identity_component(mut hash: u64, component: i64) -> u64 {
    let bits = component as u64;
    hash = hash_mix(hash, (bits & 0xffff_ffff) as u64);
    hash = hash_mix(hash, (bits >> 32) as u64);
    hash
}

/// Cell identity from the cell centroid, independent of domain decomposition.
pub fn cell_identity(centroid: [f64; 3], quantum: f64) -> u64 {
    let mut hash = 1469598103934665603u64;
    for d in 0..3 {
        let q = quantized_component(centroid[d], quantum);
        hash = push_identity_component(hash, q);
    }
    mix64(hash)
}

/// Face identity used for rank-boundary exchange and per-face RNG keys.
pub fn face_identity64(centroid: [f64; 3], quantum: f64) -> u64 {
    let mut hash = 1469598103934665603u64;
    for d in 0..3 {
        let q = quantized_component(centroid[d], quantum);
        hash = push_identity_component(hash, q);
    }
    hash ^ (hash >> 32)
}

pub fn step_stream_seed(seed: i32, step: i32, domain: u64) -> u64 {
    let mut z = (seed as i64 as u64)
        .wrapping_add(
            0x9e3779b97f4a7c15u64.wrapping_mul((step as u32 as u64).wrapping_add(1)),
        )
        .wrapping_add(0xd1b54a32d192ed03u64.wrapping_mul(domain));
    z = z.wrapping_add(0x9e3779b97f4a7c15u64);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9u64);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111ebu64);
    z ^ (z >> 31)
}

pub fn cell_stream_seed(base_seed: u64, identity: u64) -> u64 {
    let hash = hash_mix(0x9e3779b97f4a7c15u64, identity);
    let hash = hash_mix(hash, base_seed);
    mix64(hash)
}

pub fn parcel_key(base: u64, step: i32, j: i32) -> u64 {
    let mut hash = hash_mix(0x9e3779b97f4a7c15u64, base);
    hash = hash_mix(hash, step as u32 as u64);
    hash = hash_mix(hash, j as u32 as u64);
    mix64(hash)
}

pub fn split_parcel_key(parent_key: u64, q: i32) -> u64 {
    let mut hash = hash_mix(0x9e3779b97f4a7c15u64, parent_key);
    hash = hash_mix(hash, q as u32 as u64);
    mix64(hash)
}
