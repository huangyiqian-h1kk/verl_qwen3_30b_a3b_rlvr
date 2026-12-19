# Direct Influence on verl

Direct A and B each train from the same frozen student, using independent checkpoints. The two-node generation pool has four student TP4 replicas. Actor updates use eight GPUs on node A. The four frozen TP2 teachers use node B while the other two student replicas sleep. Every update uses 2,048 prompts, one completion per prompt and the original 65,536-token context. The actor trains once per batch with K1/GPG and the original clipping and aggregation settings.

## Signal and controller

The training verifier runs under the original isolated Mix RL interpreter. The trainer verifies prompt IDs, tool markers, ground truth, rollout identities and token digests. Reward is transmitted separately from the zero-valued task reward of the distillation objective. Each sample contributes its negative reward times the sum of its valid token log probabilities, divided by four times its domain count. Math uses a sample average in this gradient. The validation macro keeps the original equal weighting between Math sources.

The eight actor ranks compute h as the gradient of this negative reward objective. Each domain backward produces v_c with the native global batch denominator. One global reduction over unique gradient slices gives I_c = lr × (2048 / n_c) × dot(h, v_c). The two temporary FP32 banks use host memory. Restore the sum of v_c, then load Adam, clip once, step once, advance the LR scheduler once, and publish one new version to all four student replicas. For a committed update t, the signal first affects draw t+1 if a refresh is due.

- A starts at 512 prompts per domain. Update an EMA with alpha 2/11 each step. Divide by the larger of the maximum absolute smoothed influence and the diagnostic scale. Apply temperature 0.5 and probabilities 0.1 + 0.6 × softmax. No jitter.
- B uses equal targets for the first 20 steps with ±30% per-draw jitter. At steps 20, 30, 40 and then every ten updates, average up to three ten-step window EMAs of signed influence, starting with 11–20. Normalize by the maximum absolute value with a uniform zero case, then use the same temperature and pre-jitter floor. Both arms use the pinned largest-remainder allocator.

## Qualification and recovery

Register only the isolated probe first. Run the campaign process from the immutable release with the absolute parent directory and the exact probe identity. The control process records decisions and commands in events.jsonl and below each arm's guardian and attempts directories.

1. The probe creates nonempty Adam state with one ordinary update. Its second draw uses 939/475/369/265. Compare native, repeated, delayed-Adam, grouped and full Direct gradients on the same inputs. Measure repeat and split variation. The denominator floor equals max(10 × repeat max error, 0.5 × max split difference). This is a calibration heuristic from training samples. No diagnostic checkpoint is eligible for training.
2. After a verified terminal probe, register A and B with their own real-data CPU checks. Each arm independently runs full updates 1–4, reloads in a fresh job for 5–8, then continues in place through 200 after passing both stages. Check validation at 0 and every 10 steps. Save every 5 during long training, keeping the latest two and best. No automatic held-out evaluation.
3. Automatic retries require verified external termination. Unknown PBS responses stay bound to their original intent. Check failures and GPU logs before recovery. A STOP file at campaign or arm level prevents new submissions. It does not issue qdel.
4. Request two nodes per job. Probe prefers Reserved, A prefers SPOT, and B uses Reserved. Recheck account slots, point ceiling and storage before submission, including other running and queued work. Do not submit an untracked second copy or import checkpoints from another method.

CPU preflight uses real training rows and known verifier answers but simulated signed signals. Only a valid terminal GPU diagnostic and fresh 4+4 qualification establish training eligibility. Measure actual throughput, memory and curriculum behavior from accepted attempt records.
