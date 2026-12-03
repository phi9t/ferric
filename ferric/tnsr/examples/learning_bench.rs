use std::{env, time::Instant};
use tnsr::{
    autograd::Engine,
    grad_mode::NoGradGuard,
    ops::loss::cross_entropy,
    optim::{sgd_step, zero_grad},
    qwen3_decode::Qwen3Decoder,
    qwen3_load::load_qwen3,
};
fn main() {
    let dir = env::args().nth(1).expect("model directory");
    let now = Instant::now();
    let model = load_qwen3(std::path::Path::new(&dir)).unwrap();
    println!("load_ms={:.3}", now.elapsed().as_secs_f64() * 1000.);
    let ids = [785, 6722, 315, 9625, 374];
    let mut decoder = Qwen3Decoder::new(&model);
    let now = Instant::now();
    let logits = decoder.prefill(&ids).unwrap();
    let cold = now.elapsed().as_secs_f64() * 1000.;
    println!("prefill_cold_ms={cold:.3}");
    let now = Instant::now();
    for token in [12095, 11, 323] {
        std::hint::black_box(decoder.push(token).unwrap());
    }
    println!(
        "decode_ms_per_token={:.3}",
        now.elapsed().as_secs_f64() * 1000. / 3.
    );
    drop(decoder);
    let now = Instant::now();
    {
        let _g = NoGradGuard::new();
        let v = Qwen3Decoder::new(&model).prefill(&ids).unwrap();
        let err = v
            .data
            .iter()
            .zip(logits.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err < 0.001);
    }
    println!("prefill_warm_ms={:.3}", now.elapsed().as_secs_f64() * 1000.);
    let now = Instant::now();
    let logits = model.forward(&ids, 1, ids.len());
    let objective = cross_entropy(&logits, &[6722, 315, 9625, 374, 12095], "bench");
    println!(
        "train_forward_ms={:.3} loss={:.7}",
        now.elapsed().as_secs_f64() * 1000.,
        objective.value().data[0]
    );
    let params = model.parameters();
    zero_grad(&params);
    let now = Instant::now();
    Engine::new().backward(&objective);
    println!("backward_ms={:.3}", now.elapsed().as_secs_f64() * 1000.);
    let now = Instant::now();
    sgd_step(&params, 1e-6).unwrap();
    println!("sgd_ms={:.3}", now.elapsed().as_secs_f64() * 1000.);
}
