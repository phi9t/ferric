/// SplitMix64, with one reproducible stream for categorical draws.
pub struct Sampler {
    state: u64,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn state(&self) -> u64 {
        self.state
    }

    pub fn from_state(state: u64) -> Self {
        Self { state }
    }

    /// Draw from [0, 1) for either the host or the resident categorical sampler.
    pub fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        unit_from_word(z ^ (z >> 31))
    }
}

// A binary64 significand represents all 53 retained bits exactly.
pub(super) fn unit_from_word(word: u64) -> f64 {
    let bits = word >> 11;
    bits as f64 * (1.0 / (1u64 << 53) as f64)
}
