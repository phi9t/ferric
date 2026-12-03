-------------------------- MODULE LearningLoop --------------------------
EXTENDS Integers, TLC
CONSTANTS MaxVersion, Capacity, Ring, DrawCounts, Fault
VARIABLES version, rng, cache, position, group, stage, saved, last
vars == <<version, rng, cache, position, group, stage, saved, last>>

\* A cache belongs to this policy (owner 1) or to another instance (0).
\* Group records sampled under an old version survive commits so stale
\* requests remain reachable. Native restore starts a fresh process.
Empty == -1
NoGroup == <<0, Empty>>
Current == <<1, version>>
InitAt(v,r) ==
    /\ version = v /\ rng = r /\ cache = <<0, Empty>> /\ position = 0
    /\ group = NoGroup /\ stage = "idle" /\ saved = <<v, r>> /\ last = <<"init",0>>

Open(owner) ==
    /\ cache' = <<owner, version>> /\ position' = 0 /\ last' = <<"open",0>>
    /\ UNCHANGED <<version, rng, group, stage, saved>>

UseCache(count) ==
    /\ cache[2] # Empty /\ count > 0 /\ position + count <= Capacity
    /\ (position = 0 \/ count = 1)
    /\ (cache = Current
        \/ (Fault = "foreignCache" /\ cache = <<0,version>>)
        \/ (Fault = "staleCache" /\ cache[1] = 1 /\ cache[2] # version))
    /\ position' = position + count /\ last' = <<"decode",0>>
    /\ UNCHANGED <<version, rng, cache, group, stage, saved>>

Sample(draws) ==
    /\ cache = Current /\ position > 0 /\ draws \in DrawCounts
    /\ group' = Current /\ rng' = (IF Fault = "rng" THEN rng ELSE (rng + draws) % Ring)
    /\ stage' = "raw" /\ last' = <<"sample",draws>>
    /\ UNCHANGED <<version, cache, position, saved>>

SubmitForeign ==
    /\ group' = <<0,version>> /\ stage' = "raw" /\ last' = <<"foreign",0>>
    /\ UNCHANGED <<version, rng, cache, position, saved>>

Replay ==
    /\ group # NoGroup
    /\ (group = Current
        \/ (Fault = "foreignReplay" /\ group = <<0,version>>)
        \/ (Fault = "staleReplay" /\ group[1] = 1 /\ group[2] # version))
    /\ stage' = "replayed" /\ last' = <<"replay",0>>
    /\ UNCHANGED <<version, rng, cache, position, group, saved>>

Validate(finite) ==
    /\ stage = "replayed" /\ group = Current
    /\ stage' = IF finite THEN "ready" ELSE "invalid"
    /\ last' = <<"validate",0>> /\ UNCHANGED <<version, rng, cache, position, group, saved>>

Commit ==
    /\ version < MaxVersion
    /\ (stage = "ready" \/ (Fault = "commit" /\ stage = "invalid"))
    /\ version' = version + 1 /\ stage' = "idle" /\ last' = <<"commit",0>>
    /\ UNCHANGED <<rng, cache, position, group, saved>>

Save ==
    /\ stage = "idle" /\ last' = <<"save",0>>
    /\ saved' = <<version, IF Fault = "save" THEN (rng + 1) % Ring ELSE rng>>
    /\ UNCHANGED <<version, rng, cache, position, group, stage>>

Restore ==
    /\ version' = saved[1] /\ rng' = saved[2] /\ cache' = <<0, Empty>> /\ position' = 0
    /\ group' = NoGroup /\ stage' = "idle" /\ last' = <<"restore",0>>
    /\ UNCHANGED saved

Next ==
    \/ \E owner \in 0..1 : Open(owner)
    \/ \E count \in 1..Capacity : UseCache(count)
    \/ \E draws \in DrawCounts : Sample(draws)
    \/ SubmitForeign \/ Replay \/ (\E finite \in BOOLEAN : Validate(finite))
    \/ Commit \/ Save \/ Restore

\* Action properties inspect the source and destination separately from the
\* implementation guards, including same-version caches of a foreign policy.
Contract ==
    /\ (last'[1] = "decode" =>
          cache = Current /\ position' \in (position + 1)..Capacity)
    /\ (last'[1] = "sample" => cache = Current /\ position > 0 /\ group' = Current
          /\ last'[2] \in DrawCounts /\ rng' = (rng + last'[2]) % Ring)
    /\ (last'[1] = "replay" => group = Current)
    /\ (last'[1] = "commit" =>
          stage = "ready" /\ group = Current /\ version' = version + 1 /\ rng' = rng)
    /\ (last'[1] = "save" => stage = "idle" /\ saved' = <<version, rng>>)
    /\ (last'[1] = "restore" =>
          <<version',rng'>> = saved /\ group' = NoGroup /\ cache' # <<1,version'>>)
Spec == InitAt(0,0) /\ [][Next]_vars
Safety == [][Contract]_vars
=============================================================================
