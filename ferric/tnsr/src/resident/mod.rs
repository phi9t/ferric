//! One native FP32 CUDA parameter store for dense replay, cached generation and
//! full-parameter SGD. The CPU Qwen3 implementation remains an independent oracle.
mod block;
mod device;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use crate::qwen3::{Qwen3Config, Qwen3Model};
use block::*;
pub use device::ResidentStats;
use device::*;

/// A retained identity token prevents address reuse across policy instances.
#[derive(Clone)]
pub struct ResidentOwner(Device);
impl PartialEq for ResidentOwner {
    fn eq(&self, other: &Self) -> bool {
        self.0.same(&other.0)
    }
}
impl Eq for ResidentOwner {}
impl std::fmt::Debug for ResidentOwner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ResidentOwner")
    }
}
pub struct ResidentQwen3 {
    dev: Device,
    cfg: Qwen3Config,
    epoch: u64,
    healthy: bool,
    gradients_complete: bool,
    embedding: Parameter,
    final_norm: Parameter,
    untied_head: Option<Parameter>,
    layers: Vec<Block>,
}
pub struct ResidentCache {
    owner: Device,
    epoch: u64,
    capacity: usize,
    len: usize,
    layers: Vec<KvCache>,
    last_logits: Buffer,
}
impl ResidentCache {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn version(&self) -> u64 {
        self.epoch
    }
}
struct Replay {
    ids: Buffer,
    tapes: Vec<BlockTape>,
    hidden: Buffer,
    norm: Normalized,
    logits: Buffer,
}
impl ResidentQwen3 {
    pub fn new(model: &Qwen3Model, version: u64) -> Fallible<Self> {
        let c = &model.cfg;
        extent(&[c.num_attention_heads, c.head_dim])?;
        extent(&[c.num_key_value_heads, c.head_dim])?;
        extent(&[c.vocab_size, c.hidden_size])?;
        extent(&[c.hidden_size, c.intermediate_size])?;
        if c.head_dim % 2 != 0
            || c.num_attention_heads % c.num_key_value_heads != 0
            || !c.rope_theta.is_finite()
            || c.rope_theta <= 0.
            || c.attention_bias
            || c.num_hidden_layers != model.layers.len()
            || c.tie_word_embeddings != model.lm_head.shares_storage_with(&model.embed_tokens)
        {
            return Err("unsupported resident Qwen3 configuration".into());
        }
        // The only supported alias is the documented tied output projection.
        let mut seen = std::collections::HashSet::new();
        for p in model.parameters() {
            let leaf = p.inner.borrow();
            if !leaf.autograd.is_leaf || !leaf.autograd.requires_grad || !seen.insert(leaf.id) {
                return Err("expected distinct trainable resident parameters".into());
            }
        }
        let dev = Device::default();
        let embedding =
            Parameter::upload(&dev, &model.embed_tokens, &[c.vocab_size, c.hidden_size])?;
        let final_norm = Parameter::upload(&dev, &model.final_norm, &[c.hidden_size])?;
        let untied_head = if c.tie_word_embeddings {
            None
        } else {
            Some(Parameter::upload(
                &dev,
                &model.lm_head,
                &[c.hidden_size, c.vocab_size],
            )?)
        };
        let layers = model
            .layers
            .iter()
            .map(|b| Block::upload(&dev, b, c))
            .collect::<Fallible<Vec<_>>>()?;
        Ok(Self {
            dev,
            cfg: c.clone(),
            epoch: version,
            healthy: true,
            gradients_complete: true,
            embedding,
            final_norm,
            untied_head,
            layers,
        })
    }
    fn ready(&self) -> Fallible<()> {
        if self.healthy {
            Ok(())
        } else {
            Err("resident CUDA update failed; restore a completed checkpoint".into())
        }
    }
    pub fn synchronize(&self) -> Fallible<()> {
        self.dev.sync()
    }
    pub fn version(&self) -> u64 {
        self.epoch
    }
    pub fn owner_id(&self) -> ResidentOwner {
        ResidentOwner(self.dev.clone())
    }
    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
    pub fn stats(&self) -> ResidentStats {
        self.dev.stats()
    }
    fn head(&self) -> &Parameter {
        self.untied_head.as_ref().unwrap_or(&self.embedding)
    }
    fn parameters(&self) -> impl Iterator<Item = &Parameter> {
        [&self.embedding, &self.final_norm]
            .into_iter()
            .chain(&self.untied_head)
            .chain(self.layers.iter().flat_map(Block::parameters))
    }
    pub fn cache(&self, capacity: usize) -> Fallible<ResidentCache> {
        self.ready()?;
        extent(&[capacity, self.cfg.kv_total()])?;
        let mut layers = Vec::new();
        for _ in &self.layers {
            layers.push(KvCache {
                keys: self.dev.alloc(&[capacity, self.cfg.kv_total()])?,
                values: self.dev.alloc(&[capacity, self.cfg.kv_total()])?,
            });
        }
        Ok(ResidentCache {
            owner: self.dev.clone(),
            epoch: self.epoch,
            len: 0,
            capacity,
            layers,
            last_logits: self.dev.alloc(&[self.cfg.vocab_size])?,
        })
    }
    fn check_cache(&self, cache: &ResidentCache) -> Fallible<()> {
        self.ready()?;
        if !self.dev.same(&cache.owner) || self.epoch != cache.epoch {
            return Err("foreign or stale resident cache".into());
        }
        Ok(())
    }
    fn embed(&self, ids: &Buffer) -> Fallible<Buffer> {
        let h = self.dev.alloc(&[ids.len(), self.cfg.hidden_size])?;
        self.dev.launch(unsafe {
            fr_gather(
                h.n(),
                self.cfg.hidden_size as i32,
                ids.p(),
                self.embedding.w.p(),
                h.p(),
            )
        })?;
        Ok(h)
    }
    fn append(&self, cache: &mut ResidentCache, ids: &[usize]) -> Fallible<()> {
        self.check_cache(cache)?;
        let end = cache
            .len
            .checked_add(ids.len())
            .filter(|&n| n <= cache.capacity)
            .ok_or("resident cache capacity exceeded")?;
        let ids = self.dev.ids(ids, self.cfg.vocab_size)?;
        let mut hidden = self.embed(&ids)?;
        for (block, kv) in self.layers.iter().zip(&cache.layers) {
            hidden = block
                .forward(&self.cfg, hidden, ids.len(), cache.len, Some(kv))?
                .0;
        }
        let d = self.cfg.hidden_size;
        let last = self.dev.alloc(&[d])?;
        last.copy_from(0, &hidden, hidden.len() - d, d)?;
        let norm = normalize(&last, &self.final_norm)?;
        let logits = project(
            &norm.y,
            self.head(),
            1,
            self.cfg.vocab_size,
            self.cfg.tie_word_embeddings,
        )?;
        cache.last_logits.copy_from(0, &logits, 0, logits.len())?;
        cache.len = end;
        Ok(())
    }
    pub fn prefill(&mut self, cache: &mut ResidentCache, ids: &[usize]) -> Fallible<()> {
        if !cache.is_empty() {
            return Err("resident prefill requires an empty cache".into());
        }
        self.append(cache, ids)
    }
    pub fn decode(&mut self, cache: &mut ResidentCache, id: usize) -> Fallible<()> {
        if cache.is_empty() {
            return Err("resident decode requires a populated cache".into());
        }
        self.append(cache, &[id])
    }
    pub fn sample(&mut self, cache: &ResidentCache, uniform: f64) -> Fallible<(usize, f32)> {
        self.check_cache(cache)?;
        if cache.is_empty() || !(0.0..1.0).contains(&uniform) {
            return Err("invalid resident categorical draw".into());
        }
        let pair = self.dev.alloc(&[2])?;
        self.dev.launch(unsafe {
            fr_sample(
                self.cfg.vocab_size as i32,
                cache.last_logits.p(),
                uniform,
                pair.p(),
            )
        })?;
        let pair = pair.read()?;
        let token = pair[0].to_bits() as usize;
        if token >= self.cfg.vocab_size || !pair[1].is_finite() {
            return Err("nonfinite resident categorical policy".into());
        }
        Ok((token, pair[1]))
    }
    fn replay(&self, ids: &[usize], save: bool) -> Fallible<Replay> {
        let ids = self.dev.ids(ids, self.cfg.vocab_size)?;
        let mut hidden = self.embed(&ids)?;
        let mut tapes = Vec::new();
        for block in &self.layers {
            let (next, tape) = block.forward(&self.cfg, hidden, ids.len(), 0, None)?;
            hidden = next;
            if save {
                tapes.push(tape);
            }
        }
        let norm = normalize(&hidden, &self.final_norm)?;
        let logits = project(
            &norm.y,
            self.head(),
            ids.len(),
            self.cfg.vocab_size,
            self.cfg.tie_word_embeddings,
        )?;
        Ok(Replay {
            ids,
            tapes,
            hidden,
            norm,
            logits,
        })
    }
    fn selected(
        &self,
        input: &[usize],
        targets: &[usize],
        first: usize,
        coefficient: Option<f32>,
    ) -> Fallible<Vec<f32>> {
        self.ready()?;
        let t = input.len();
        if targets.len() != t || first >= t || coefficient.is_some_and(|c| !c.is_finite()) {
            return Err("invalid resident replay span or gradient coefficient".into());
        }
        let targets = self.dev.ids(targets, self.cfg.vocab_size)?;
        let replay = self.replay(input, coefficient.is_some())?;
        let grad = coefficient.map(|_| replay.logits.like()).transpose()?;
        let logp = self.dev.alloc(&[t - first])?;
        self.dev.launch(unsafe {
            fr_selected(
                t as i32,
                self.cfg.vocab_size as i32,
                first as i32,
                coefficient.unwrap_or_default(),
                targets.p(),
                replay.logits.p(),
                logp.p(),
                grad.as_ref().map_or(std::ptr::null_mut(), Buffer::p),
            )
        })?;
        let logp = logp.read()?;
        if logp.iter().any(|p| !p.is_finite()) {
            return Err("nonfinite resident replay log-probability".into());
        }
        if let Some(dz) = grad {
            self.replay_backward(replay, &dz)?;
        }
        Ok(logp)
    }
    fn replay_backward(&self, replay: Replay, dz: &Buffer) -> Fallible<()> {
        let t = replay.ids.len();
        let dy = project_grad(
            &replay.norm.y,
            self.head(),
            dz,
            t,
            self.cfg.tie_word_embeddings,
        )?;
        let mut dh = normalize_grad(&replay.hidden, &self.final_norm, &replay.norm, &dy)?;
        for (block, tape) in self.layers.iter().zip(replay.tapes).rev() {
            dh = block.backward(&self.cfg, tape, &dh, t)?;
        }
        self.dev.launch(unsafe {
            fr_gather_grad(
                self.cfg.vocab_size as i32,
                self.cfg.hidden_size as i32,
                t as i32,
                replay.ids.p(),
                dh.p(),
                self.embedding.grad.p(),
            )
        })?;
        Ok(())
    }

    /// Backpropagate the zero-sum RLOO logit adjoint through one common prompt.
    /// Return one normalized log-probability for each distinct sampled action.
    pub(crate) fn backward_one_token_rloo(
        &mut self,
        prompt: &[usize],
        anchor: usize,
        weights: &BTreeMap<usize, f64>,
    ) -> Fallible<BTreeMap<usize, f32>> {
        self.ready()?;
        if !self.gradients_complete {
            return Err("clear the incomplete resident gradient batch before replay".into());
        }
        if !weights.contains_key(&anchor) || weights.values().any(|c| !c.is_finite()) {
            return Err("invalid one-token RLOO weights".into());
        }
        let vocab = self.cfg.vocab_size;
        let actions = self
            .dev
            .ids(&weights.keys().copied().collect::<Vec<_>>(), vocab)?;
        let coefficients = self
            .dev
            .data_f64(&weights.values().copied().collect::<Vec<_>>())?;
        let replay = self.replay(prompt, true)?;
        let dz = replay.logits.like()?;
        dz.clear()?;
        let scores = self.dev.alloc(&[weights.len() + 1])?;
        let last_row = replay.logits.len() - vocab;
        self.dev.launch(unsafe {
            fr_one_token_rloo(
                vocab as i32,
                actions.n(),
                anchor as i32,
                actions.p(),
                coefficients.p().cast(),
                replay.logits.p().add(last_row),
                scores.p(),
                dz.p().add(last_row),
            )
        })?;
        let mut log_probs = scores.read()?;
        let objective = log_probs
            .pop()
            .expect("scores include the scalar objective");
        if !objective.is_finite() || log_probs.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite resident one-token RLOO log-probability or objective".into());
        }
        self.gradients_complete = false;
        self.replay_backward(replay, &dz)?;
        self.gradients_complete = true;
        Ok(weights.keys().copied().zip(log_probs).collect())
    }

    /// Score the targets from 'first' onward. IDs and targets have the same length.
    pub fn score(&mut self, ids: &[usize], targets: &[usize], first: usize) -> Fallible<Vec<f32>> {
        self.selected(ids, targets, first, None)
    }
    /// Accumulate the VJP of coefficient * sum(selected log probabilities).
    pub fn backward(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        first: usize,
        coefficient: f32,
    ) -> Fallible<Vec<f32>> {
        if !self.gradients_complete {
            return Err("clear the incomplete resident gradient batch before replay".into());
        }
        // Backward writes additive leaf gradients. An error halfway through a
        // layer requires discarding this entire batch before an update or retry.
        self.gradients_complete = false;
        let logp = self.selected(ids, targets, first, Some(coefficient))?;
        self.gradients_complete = true;
        Ok(logp)
    }
    pub(crate) fn invalidate_gradients(&mut self) {
        self.gradients_complete = false;
    }
    pub fn zero_grad(&mut self) -> Fallible<()> {
        self.ready()?;
        self.gradients_complete = false;
        for p in self.parameters() {
            p.grad.clear()?;
        }
        self.gradients_complete = true;
        Ok(())
    }
    pub fn sgd(&mut self, lr: f32) -> Fallible<()> {
        self.ready()?;
        if !self.gradients_complete {
            return Err("cannot update an incomplete resident gradient batch".into());
        }
        let next = self
            .epoch
            .checked_add(1)
            .ok_or("resident policy version exhausted")?;
        if !lr.is_finite() || lr <= 0. {
            return Err("invalid resident SGD learning rate".into());
        }
        let invalid = self.dev.alloc(&[1])?;
        invalid.clear()?;
        for p in self.parameters() {
            self.dev.launch(unsafe {
                fr_check_update(p.w.n(), lr, p.w.p(), p.grad.p(), invalid.p())
            })?;
        }
        if invalid.read()?[0].to_bits() != 0 {
            return Err("nonfinite resident SGD update".into());
        }
        // A CUDA execution failure during publication invalidates the session.
        self.healthy = false;
        for p in self.parameters() {
            self.dev
                .launch(unsafe { fr_update(p.w.n(), lr, p.w.p(), p.grad.p()) })?;
        }
        self.dev.sync()?;
        self.epoch = next;
        self.healthy = true;
        Ok(())
    }
    /// Export only at explicit checkpoint/inspection boundaries.
    pub fn snapshot(&mut self) -> Fallible<Qwen3Model> {
        self.ready()?;
        let model = Qwen3Model::for_loading(self.cfg.clone());
        for (host, resident) in model.parameters().into_iter().zip(self.parameters()) {
            host.inner.borrow_mut().value.data = resident.w.read()?.into();
        }
        Ok(model)
    }

    /// Explicitly copy the last full vocabulary row for reference comparisons.
    /// Rollout uses sample(), which returns only the selected token and logp.
    pub fn read_cached_logits(&self, cache: &ResidentCache) -> Fallible<Vec<f32>> {
        self.check_cache(cache)?;
        if cache.is_empty() {
            return Err("resident cache is empty".into());
        }
        cache.last_logits.read()
    }
}
