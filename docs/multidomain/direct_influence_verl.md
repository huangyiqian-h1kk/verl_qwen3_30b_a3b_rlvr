# Direct Influence on verl

## Three-node SPOT campaign

The active layout for Direct A and B uses three nodes per allocation. Six TP4 student replicas generate responses across all three nodes. Each replica receives the same policy version. After generation, node 1 runs the student optimizer, node 2 hosts four TP2 teachers, and node 3 computes the fixed-macro REINFORCE gradient. The verifier runs on the CPU while teachers score the same responses. The REINFORCE and MOPD backwards overlap. Validation uses 128 batches of eight responses with no influence update.

A fresh direct_three_spot_<revision> directory holds three independent roots. The probe runs two diagnostic steps. The first compares parallel and serial gradients and checks domain-aligned packing. The second uses the same packing for native and extracted gradients, checks Adam and RNG, and measures the signed influence scale from repeated and split samples. It never publishes a training checkpoint. Both arms bind the same successful calibration, but only A uses the scale for normalization.

Each arm starts from the frozen student and commits four real updates per qualification segment. The second allocation restores step 4. Formal training restores step 8 in the same directory and continues to 200. A and B may run concurrently and each requests three SPOT nodes. The controller checks the available point budget and storage before submission, retries verified external terminations, and stops on invalid numerical evidence. Earlier speed and flexible-layout campaigns remain independent.

## Earlier single-node and two-node layouts

Direct A and B each train from the same frozen student, using independent checkpoints. On one node the eight GPUs alternate between two TP4 rollout replicas, four TP2 teachers and training. The two-node generation pool has four student TP4 replicas. Actor updates use eight GPUs on node A. The four frozen TP2 teachers use node B while the other two student replicas sleep. Every update uses 2,048 prompts, one completion per prompt and the original 65,536-token context. The actor trains once per batch with K1/GPG and the original clipping and aggregation settings.

## Signal and controller

The training verifier runs under the original isolated Mix RL interpreter. The trainer verifies prompt IDs, tool markers, ground truth, rollout identities and token digests. Reward is transmitted separately from the zero-valued task reward of the distillation objective. Each sample contributes its negative reward times the sum of its valid token log probabilities, divided by four times its domain count. Math uses a sample average in this gradient. The validation macro keeps the original equal weighting between Math sources.

The eight actor ranks compute h as the gradient of this negative reward objective. Each domain backward produces v_c with the native global batch denominator. One global reduction over unique gradient slices gives I_c = lr × (2048 / n_c) × dot(h, v_c). The two temporary FP32 banks use host memory. Restore the sum of v_c, then load Adam, clip once, step once, advance the LR scheduler once, and publish one new version to all four student replicas. For a committed update t, the signal first affects draw t+1 if a refresh is due.

- A starts at 512 prompts per domain. Update an EMA with alpha 2/11 each step. Divide by the larger of the maximum absolute smoothed influence and the diagnostic scale. Apply temperature 0.5 and probabilities 0.1 + 0.6 × softmax. No jitter.
- B uses equal targets for the first 20 steps with ±30% per-draw jitter. At steps 20, 30, 40 and then every ten updates, average up to three ten-step window EMAs of signed influence, starting with 11–20. Normalize by the maximum absolute value with a uniform zero case, then use the same temperature and pre-jitter floor. Both arms use the pinned largest-remainder allocator.

## Qualification and recovery

Launch single_probe and probe under separate guardians. Each diagnostic checks one GPU layout. Run direct_verl.campaign --flex with the absolute parent directory and the verified training release. The first accepted diagnostic fixes the A scale for this campaign. A later PASS adds a verified layout without changing the scale. The control process records decisions and commands in events.jsonl and below each arm's guardian and attempts directories.

1. The probe creates nonempty Adam state with one ordinary update. Its second draw uses 939/475/369/265. Compare native, repeated, delayed-Adam, grouped and full Direct gradients on the same inputs. Measure repeat and split variation. The denominator floor equals max(10 × repeat max error, 0.5 × max split difference). This is a calibration heuristic from training samples. No diagnostic checkpoint is eligible for training.
2. After a verified terminal probe, register A and B with their own real-data CPU checks. Each arm independently runs full updates 1–4, reloads in a fresh job for 5–8, then continues in place through 200 after passing both stages. Check validation at 0 and every 10 steps. Save every 5 during long training, keeping the latest two and best. No automatic held-out evaluation.
3. Automatic retries require verified external termination. Unknown PBS responses stay bound to their original intent. Check failures and GPU logs before recovery. A STOP file at campaign or arm level prevents new submissions. It does not issue qdel.
4. Queue a single-node slot first and the joint two-node slot alongside it as each layout qualifies. Let PBS manage capacity. A prefers SPOT for the single and Reserved for the pair. B uses Reserved. Check the point ceiling and storage across all work. Preserve each submission intent until its exact PBS ID is confirmed.
5. A slot's script fixes its layout and arm. Only the guardian can assign the current stage and latest complete checkpoint. A ready pair takes priority. Cancel only a verified unused single candidate after fencing startup under the same lock. An existing single writer finishes its 4/8 segment or the next scheduled training save and weight sync. The pair waits for terminal evidence and release of both locks, which can use allocation time. A stale successor cannot request a handoff. Resume pending validation before the next draw.

CPU preflight uses real training rows and known verifier answers but simulated signed signals. Only a valid terminal GPU diagnostic and fresh 4+4 qualification establish training eligibility. Measure actual throughput, memory and curriculum behavior from accepted attempt records.

### Reserved and SPOT for diagnostics and qualification

The campaign's preflight_race.json flag enables both queues for the two diagnostic layouts and the 0–4 and 4–8 qualification segments. The diagnostic monitor (direct_verl.queue_race) reads original Reserved receipts and supervises isolated SPOT candidates under spot/. Each SPOT candidate waits for an identity-bound grant. A grant requires proof of termination and release of both writer locks on its paired Reserved job. All probe results remain outside the training trajectory.

Use overlap=progress and halfway=keep_reserved. Preserve an ongoing Reserved diagnostic after one successful update with weight synchronization, and retire its unused SPOT candidate. Prefer SPOT before the first update if the same Reserved probe has at least two verified root terminations within the preceding day. A priority decision never cancels a different layout's diagnostic.

Each qualification segment selects one active writer, with SPOT preferred on simultaneous readiness. A redundant running SPOT slot exits without launching training. Revoke queued SPOT candidates at successful update and synchronization 2 or 6 of a Reserved segment. New qualification segments can race again. Drain qualification candidates before formal continuation. Formal queue choices remain unchanged.
