//! Kani harness for the production checkpointable SplitMix stream.
//! Run: kani --solver z3 formal/learning/sampler_proof.rs
#[path = "../../ferric/tnsr/src/rl/sampler.rs"]
mod sampler;
use sampler::Sampler;

const STRIDE: u64 = 0x9e37_79b9_7f4a_7c15;

#[kani::proof]
fn checkpoint_resume_preserves_next_draw_and_wrapping_progress() {
    let seed: u64 = kani::any();
    let mut live = Sampler::new(seed);
    live.uniform();
    let saved = live.state();
    assert_eq!(saved, seed.wrapping_add(STRIDE));

    let mut restored = Sampler::from_state(saved);
    let next = live.uniform();
    assert_eq!(restored.uniform().to_bits(), next.to_bits());
    assert_eq!(restored.state(), saved.wrapping_add(STRIDE));
    assert_eq!(restored.state(), live.state());
    assert_ne!(restored.state(), saved);
}

#[kani::proof]
fn categorical_draw_always_lies_in_unit_interval() {
    // The conversion covers every possible mixed word, independently of how
    // many samples preceded it or which 64-bit initial state was restored.
    let mixed_word: u64 = kani::any();
    let draw = sampler::unit_from_word(mixed_word);
    assert!(draw >= 0.0);
    assert!(draw < 1.0);
}
