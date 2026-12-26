//! Read one normalized lane from stdin, or generate a native synthetic input.
use serde_json::json;
use std::io::{self, Read};
use tnsr::dtensor::{
    run_tiny_dense_mesh_simulation, CollectiveKind, MeshAxis, MeshTraceEvent, ParallelDims5D,
};
use tnsr::scaling::distributed::lane::replay_json;

// Retain payload and group from the native DTensor simulation. Its events
// describe logical work only, so the timing assumptions are explicitly synthetic.
fn tiny_lane() -> Result<String, String> {
    let mesh = ParallelDims5D::new(1, 2, 2, 1, 2);
    let report = run_tiny_dense_mesh_simulation(mesh, None).map_err(|e| format!("{e:?}"))?;
    for event in report.trace.events {
        if let MeshTraceEvent::Collective {
            kind: CollectiveKind::AllReduce,
            axis: MeshAxis::DpReplicate,
            bytes,
            ranks,
            ..
        } = event
        {
            let arrivals: Vec<_> = ranks.iter().enumerate().map(|(i, rank)| {
                json!({"rank":rank, "producer_ns": if i == 0 {180} else {100}, "issue_ns":95})
            }).collect();
            return Ok(json!({
                "schema":"tnsr.collective_lane.v1", "source":"ferric","evidence":"synthetic",
                "generation":1,"step":7,"group":"dp","members":ranks,"clock_error_ns":0,
                "buckets":[{"seq":0,"op":"all_reduce","bytes":bytes,
                            "service_ns":20,"arrivals":arrivals}]
            })
            .to_string());
        }
    }
    Err("no replicated gradient all-reduce in mesh".into())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    match (args.next().as_deref(), args.next()) {
        (Some("--tiny-lane"), None) => println!("{}", tiny_lane()?),
        (None, None) => {
            let mut input = String::new();
            io::stdin()
                .read_to_string(&mut input)
                .map_err(|e| e.to_string())?;
            println!("{}", replay_json(&input)?);
        }
        _ => return Err("usage: collective_replay [--tiny-lane]".into()),
    }
    Ok(())
}
