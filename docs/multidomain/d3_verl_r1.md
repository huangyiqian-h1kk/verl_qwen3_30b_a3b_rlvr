# D³-MOPD on verl, R=1

The 0390 run uses two reserved rt_HF nodes for every allocation. Four TP4
student replicas generate 2,048 responses total. After generation, node B
parks both replicas and wakes four TP2 teachers. Node A keeps the original
eight-rank Megatron optimizer. Each step has one update. The next rollout
requires the new weight version on every server. Both servers on each node
must contribute responses. Compare student generation, teacher scoring,
update, synchronization and total durations separately from evaluation and
restart time. The 250 ms physical memory samples can miss short peaks.

## Qualification and continuation

Use the same base, 200-update schedule, token budgets, optimizer, datasets
and sampler starting with update 1. The controller runs three stages.

| Stage | Start | End | Acceptance |
| --- | ---: | ---: | --- |
| 0390_v3_q1 | 0 | 4 | Initial validation, four updates, native save, four synchronized replicas |
| 0390_v3_q2 | 4 | 8 | Fresh process, full restore, same curriculum history, four updates and sync |
| 0390_v3_train | 8 | 200 | Resume at 8, save every 5, evaluate every 10, final validation |

Each stage needs a matching PBS identity, clean exit, complete checkpoint
inventory, dispatch and synchronization records, and an accepted receipt.
If an external interruption follows the last save, re-establish that version
in a new process before accepting it. The native recovery path includes
model, optimizer, scheduler, RNG, loader, driver and the D³ history with
pool offsets and epochs. Sampling state is checked on replay. vLLM sampling
after restart can differ from uninterrupted generation. Keep the latest two
complete checkpoints and validation best. No separate qualification copy.
This controller stops at validation 200 and leaves the selected checkpoint
available. It never opens a new test campaign.

The D³ controller uses the pinned author sampling code with 30% jitter.
It observes per-domain response means of the sampled student minus teacher
log probability before clipping. Only a completed optimizer step commits
the observation. The first adaptive draw follows update 20. CPU replay
checks this transition with simulated observations. Its agreement does
not establish the GPU result.

## Operations

Use the frozen release, its recorded Python, and an independent campaign
root. The prepare entry point runs under d4_mopd/cpu_replay.sh with GCC
13.2 and checks the pinned base manifest and both upstream revisions.
The supervisor and guardian are separate processes. Check both locks and
recent heartbeats. The guardian counts all active and queued Reserved
nodes and checks peer reservations under the shared Slime admission lock.
It waits until at most one of three slots is occupied and checks storage
before submitting. The 2.4 TB check is capacity headroom, with no allocation
or checkpoint copy. There is no SPOT or alternate-topology fallback.

Inspect plan.json, cpu_preflight.json, guardian/state.json, each attempt's
request.json, phase_events.jsonl, update_N.json, sync_N.json, terminal.json
and the native checkpoint inventories. Preserve unconfirmed submissions
for reconciliation. On a resource or application fault, read the job log
and terminal reason before changing a release. Never edit checkpoint
markers, replace a plan in place or relabel a different algorithm's state.
