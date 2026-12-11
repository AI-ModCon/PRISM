# LR schedule 12x too long under DeepSpeed (found 2026-12-03)

## Summary
On 12 ranks with DeepSpeed ZeRO-2, every learning-rate schedule built in `src/training/trainer_zone_a.py`
was stretched by a factor of `num_processes` (12). Warmup lasted 12x longer than configured and the decay
(cosine) never got going within `max_steps`. The trained models saw a ramp-only LR instead of
warmup, peak, then anneal.

## Cause
1. `accelerator.prepare(scheduler)` wraps the scheduler in Accelerate's `AcceleratedScheduler`. In the
   ordinary (non-DeepSpeed) path that wrapper calls the inner `scheduler.step()` `num_processes` times per
   optimizer step, because it assumes the per-rank batch was scaled by world size.
2. To compensate, the trainer multiplied `max_steps` and `warmup_steps` by `num_processes`
   (`sched_total`, `sched_warmup`). That is correct without DeepSpeed.
3. Under DeepSpeed the wrapper steps the scheduler once per optimizer step (measured: the LR rose by
   peak/warmup per step). The same multiplier was still applied, so the schedule was `num_processes` times
   too long.

## Fix
`n_sched = 1 if self._use_deepspeed else self.accelerator.num_processes`, used for every schedule length
(cosine, molmo_layered, wsd). Verified in W&B on the Stage A smoke run: with warmup 150 and peak 1e-4,
`lr` at step 10 is about 6.7e-6 (peak x 10/150), the value the schedule specifies.

## Impact on M0 (the DNA no-LoRA 7B baseline)
M0 ran 500 steps with warmup 50 and cosine, on the buggy code. Effective warmup was 600 steps and total
6000, so at step 500 the LR was `500/600 = 0.83` of peak and still in warmup: it never reached peak and
never decayed. Per-step LR was not logged for that run, so this is computed from the schedule formula,
not measured. Any fine-tune that ends mid-ramp at a high LR with no annealing is plausibly worse; M0's KEGG
accuracy (50.7% real DNA, 54.1% shuffled, 47.9% blank, n=146) is far below the 7B LoRA model (77.4%),
which is consistent with this but does not prove it. Re-running M0 on the fixed code is the test.

Runs trained before the fix (1B no-LoRA/LoRA SFT, GRPO) used the same code path if they ran under
DeepSpeed; single-process and non-DeepSpeed runs were unaffected.

## How to check a run
Log `lr` (the trainer logs `lr` and `lr/<group>`): at step `warmup_steps` it must equal the peak LR, and
at `max_steps` it must be near `min_lr_ratio x peak`. A ratio of `num_processes` between observed and
expected step means this bug.

## Reading
Recalled from memory, not re-fetched: check the identifiers before citing.
- Goyal et al., 2017, "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", arXiv:1706.02677
  (linear LR scaling with batch size and gradual warmup; the world-size scaling Accelerate assumes).
- Vaswani et al., 2017, "Attention Is All You Need", arXiv:1706.03762 (warmup then decay schedule).
- Liu et al., 2020, "On the Variance of the Adaptive Learning Rate and Beyond" (RAdam), arXiv:1908.03265
  (why Adam needs warmup).
- Loshchilov and Hutter, 2017, "SGDR: Stochastic Gradient Descent with Warm Restarts", arXiv:1608.03983
  (cosine annealing).
- Hoffmann et al., 2022, "Training Compute-Optimal Large Language Models" (Chinchilla), arXiv:2203.15556
  (the cosine cycle length must match the training length; mismatch costs loss).
- Hagele et al., 2024, "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations",
  arXiv:2405.18392 (effect of schedule shape and length, incl. warmup-stable-decay).
- Rajbhandari et al., 2020, "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
  arXiv:1910.02054 (DeepSpeed's optimizer-step semantics under ZeRO).
- Software docs, not papers: Hugging Face Accelerate, `AcceleratedScheduler` and the `split_batches` note;
  DeepSpeed `lr_scheduler` config. The `AcceleratedScheduler` source is the shortest route to the cause.
