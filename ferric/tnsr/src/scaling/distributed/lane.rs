//! Trace-driven replay for one serialized collective queue.
//!
//! Participants report times relative to a common origin. Service is a model
//! input, independent of any observed transport spans. Later releases stay
//! fixed when we change a single input. A streaming collective needs a
//! different model.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Source {
    Torch,
    Ferric,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Evidence {
    Synthetic,
    Observed,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Op {
    AllReduce,
    ReduceScatter,
    AllGather,
    Broadcast,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lane {
    schema: String,
    source: Source,
    evidence: Evidence,
    generation: u64,
    step: u64,
    group: String,
    members: Vec<u32>,
    clock_error_ns: u64,
    buckets: Vec<Bucket>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bucket {
    seq: u64,
    op: Op,
    bytes: u64,
    service_ns: u64,
    arrivals: Vec<Arrival>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Arrival {
    rank: u32,
    producer_ns: u64,
    issue_ns: u64,
    layer: Option<String>,
    operator: Option<String>,
    producer_id: Option<String>,
    collective_id: Option<String>,
    network_ns: Option<u64>,
}

impl Arrival {
    fn ready(&self) -> u64 {
        self.producer_ns.max(self.issue_ns)
    }
}

#[derive(Serialize)]
struct Timing {
    seq: u64,
    op: Op,
    bytes: u64,
    ready_ns: u64,
    start_ns: u64,
    finish_ns: u64,
    last_rank: Option<u32>,
    producer_gain_ns: Option<u64>,
    max_network_ns: Option<u64>,
}

impl Bucket {
    fn schedule(self, members: &HashSet<u32>, previous: u64, error: u64) -> Result<Timing, String> {
        if self.bytes == 0 || self.service_ns == 0 {
            return Err("zero payload or service".into());
        }
        let mut seen = HashSet::with_capacity(members.len());
        for a in &self.arrivals {
            if !members.contains(&a.rank) || !seen.insert(a.rank) {
                return Err("unknown or duplicate participant".into());
            }
        }
        if seen.len() != members.len() {
            return Err("incomplete collective".into());
        }
        let last = self
            .arrivals
            .iter()
            .max_by_key(|a| a.ready())
            .ok_or("empty collective")?;
        let peer = self
            .arrivals
            .iter()
            .filter(|a| a.rank != last.rank)
            .map(Arrival::ready)
            .max()
            .ok_or("missing peer")?;
        let ready = last.ready();
        let start = previous.max(ready);
        let finish = start.checked_add(self.service_ns).ok_or("time overflow")?;
        let resolved = ready - peer > error.saturating_mul(2);
        // If we move just the last producer to the latest peer producer time,
        // all peer readiness constraints and the host submission still apply.
        let revised = previous.max(peer).max(last.issue_ns);
        let gain = (resolved && error == 0).then_some(start - revised);
        let network = self
            .arrivals
            .iter()
            .try_fold(0, |m: u64, a| a.network_ns.map(|n| m.max(n)));
        Ok(Timing {
            seq: self.seq,
            op: self.op,
            bytes: self.bytes,
            ready_ns: ready,
            start_ns: start,
            finish_ns: finish,
            last_rank: resolved.then_some(last.rank),
            producer_gain_ns: gain,
            max_network_ns: network,
        })
    }
}

/// Replay one complete group. Unknown or ambiguous measurements remain null.
/// Time is linear in participant records, including all single-producer interventions.
pub fn replay_json(input: &str) -> Result<Value, String> {
    let lane: Lane = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let members: HashSet<_> = lane.members.iter().copied().collect();
    if lane.schema != "tnsr.collective_lane.v1"
        || lane.group.trim().is_empty()
        || members.len() < 2
        || members.len() != lane.members.len()
        || lane.buckets.is_empty()
    {
        return Err("invalid lane schema, group, membership or bucket list".into());
    }
    let mut timings = Vec::with_capacity(lane.buckets.len());
    let mut finish = 0;
    let mut previous_seq: Option<u64> = None;
    for bucket in lane.buckets {
        if let Some(seq) = previous_seq {
            if seq.checked_add(1) != Some(bucket.seq) {
                return Err("sequence gap or reordering".into());
            }
        }
        previous_seq = Some(bucket.seq);
        let timing = bucket.schedule(&members, finish, lane.clock_error_ns)?;
        finish = timing.finish_ns;
        timings.push(timing);
    }
    // A later release can absorb some or all of an earlier improvement.
    // The minimum queue wait in the suffix bounds the improvement at the end.
    let mut slack = u64::MAX;
    for t in timings.iter_mut().rev() {
        t.producer_gain_ns = t.producer_gain_ns.map(|gain| gain.min(slack));
        slack = slack.min(t.start_ns - t.ready_ns);
    }
    Ok(json!({
        "schema":"tnsr.collective_replay.v1", "execution":"simulation",
        "source":lane.source,"evidence":lane.evidence,"generation":lane.generation,
        "step":lane.step,"group":lane.group,"participants":members.len(),
        "clock_error_ns":lane.clock_error_ns, "finish_ns":finish,"buckets":timings
    }))
}

#[cfg(test)]
mod tests {
    use super::replay_json;
    use serde_json::{json, Value};

    fn bucket(seq: u64, producer: u64, issue: u64, service: u64) -> Value {
        json!({
            "seq": seq, "op": "all_reduce", "bytes": 4096, "service_ns": service,
            "arrivals": [
                {"rank": 1, "producer_ns": producer, "issue_ns": issue},
                {"rank": 0, "producer_ns": 100, "issue_ns": 95}
            ]
        })
    }

    fn lane(buckets: Vec<Value>) -> Value {
        json!({
            "schema": "tnsr.collective_lane.v1", "source": "torch", "evidence": "synthetic",
            "generation": 1, "step": 7, "group": "dp", "members": [0, 1],
            "clock_error_ns": 0, "buckets": buckets
        })
    }

    fn run(input: &Value) -> Value {
        replay_json(&input.to_string()).expect("valid synthetic lane")
    }

    #[test]
    fn same_finish_different_causes_on_both_paths() {
        for source in ["torch", "ferric"] {
            for (producer, issue, gain) in [(180, 95, 80), (180, 165, 15), (100, 180, 0)] {
                let mut input = lane(vec![bucket(4, producer, issue, 20)]);
                input["source"] = json!(source);
                let result = run(&input);
                assert_eq!(result["finish_ns"], 200);
                assert_eq!(result["buckets"][0]["last_rank"], 1);
                assert_eq!(result["buckets"][0]["producer_gain_ns"], gain);
            }
        }
    }

    #[test]
    fn queue_and_downstream_slack_limit_lane_gain() {
        for (producer, finish, gain) in [(180, 220, 0), (220, 240, 20)] {
            let result = run(&lane(vec![
                bucket(4, 100, 95, 100),
                bucket(5, producer, 96, 20),
            ]));
            assert_eq!(result["finish_ns"], finish);
            assert_eq!(result["buckets"][1]["producer_gain_ns"], gain);
        }
        let result = run(&lane(vec![bucket(4, 180, 95, 20), bucket(5, 250, 96, 20)]));
        assert_eq!(result["finish_ns"], 270);
        assert_eq!(result["buckets"][0]["producer_gain_ns"], 0);
    }

    #[test]
    fn ambiguous_arrivals_do_not_imply_a_culprit() {
        for (producer, uncertainty) in [(100, 0), (180, 50)] {
            let mut input = lane(vec![bucket(4, producer, 95, 20)]);
            input["clock_error_ns"] = json!(uncertainty);
            let result = run(&input);
            let event = &result["buckets"][0];
            assert_eq!(event.get("last_rank"), Some(&Value::Null));
            assert_eq!(event.get("producer_gain_ns"), Some(&Value::Null));
        }
    }

    #[test]
    fn reject_incomplete_or_unrepresentable_lanes() {
        let valid = bucket(4, 180, 95, 20);
        for members in [json!([]), json!([0, 0, 1]), json!([0, 1, 2])] {
            let mut input = lane(vec![valid.clone()]);
            input["members"] = members;
            assert!(replay_json(&input.to_string()).is_err());
        }
        let mut duplicate = valid.clone();
        duplicate["arrivals"][0]["rank"] = json!(0);
        for buckets in [
            vec![],
            vec![duplicate],
            vec![valid, bucket(6, 200, 96, 20)],
            vec![bucket(4, u64::MAX, 95, 20)],
        ] {
            assert!(replay_json(&lane(buckets).to_string()).is_err());
        }
    }

    #[test]
    fn only_complete_network_evidence_can_summarize_a_group() {
        let mut input = lane(vec![bucket(4, 100, 95, 100)]);
        input["buckets"][0]["arrivals"][0]["network_ns"] = json!(40);
        assert!(run(&input)["buckets"][0]["max_network_ns"].is_null());
        input["buckets"][0]["arrivals"][1]["network_ns"] = json!(45);
        assert_eq!(run(&input)["buckets"][0]["max_network_ns"], 45);
        input["buckets"][0]["bad_unit_us"] = json!(1);
        assert!(replay_json(&input.to_string()).is_err());
    }

    #[test]
    fn suffix_bound_matches_direct_rescheduling() {
        // Independent slow oracle for one intervention, including adjacent
        // buckets with little headroom and multiple independent late releases.
        for middle in [99, 120, 190, 250] {
            for later in [105, 200, 260, 300] {
                let mut trace = lane(vec![
                    bucket(0, 180, 95, 20),
                    bucket(1, middle, 125, 45),
                    bucket(2, later, 90, 10),
                ]);
                let before = run(&trace);
                for i in 0..3 {
                    let producer = trace["buckets"][i]["arrivals"][0]["producer_ns"].clone();
                    if producer.as_u64().unwrap() <= 100 {
                        continue;
                    }
                    trace["buckets"][i]["arrivals"][0]["producer_ns"] = json!(100);
                    let finish = run(&trace)["finish_ns"].as_u64().unwrap();
                    assert_eq!(
                        before["buckets"][i]["producer_gain_ns"],
                        before["finish_ns"].as_u64().unwrap() - finish
                    );
                    trace["buckets"][i]["arrivals"][0]["producer_ns"] = producer;
                }
            }
        }
    }
}
