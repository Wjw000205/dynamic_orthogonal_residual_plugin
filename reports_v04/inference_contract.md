# Prepared FP32 inference

`Plugin.forward` defaults to strict per-call gate validation. `Plugin.prepare_inference()` validates the v03 selection policy, record digest, bound dependency hash, stage and gate consistency, eval flags, architecture, basis shape, dtype and device. It copies the prediction model, freezes the copy, drops offline calibration/control banks, and validates the copy. Pending, unfitted and legacy replay objects are ineligible. Historical parameters may load with gradients enabled. No weight values change during preparation.

```python
from plugin import Plugin

plugin = Plugin.load(selected_checkpoint, expected=cache_manifest).to(device).eval()
snapshot = plugin.prepare_inference()
prediction = snapshot(x, frozen_base(x), return_aux=False)
diagnostics = snapshot(x, cached_base, return_aux=True)
snapshot.audit_validate()
```

The old selection record and v03 model digest retain their original algorithm. The separate snapshot ID binds that digest, selection ID, inference format, context/query versions, frame policy, decoder and basis dimension, eval/dropout, dtype, device, configuration and geometry version. A snapshot is process-local. Save and reload the selected Plugin and prepare again. Publish a replacement as a whole after explicit recalibration and selection.

Both modes call the same prediction core. Prepared calls use the gate established by validation on private, independently owned storage. They skip whole-model hashing, including during full diagnostics. The strict path still computes it per call. Prediction-only global frames skip routing, active masks choose proposal heads, OFF returns the base. Full diagnostics compute all candidates, the raw projector, coefficients and raw correction. Gate OFF yields zero executed geometry, coefficients and components; observed routing triggers retain their diagnostic meaning. The caller owns input tensors, including a base prediction returned by reference.

Public snapshot configuration/metadata/state exports are copies. It rejects train mode, state replacement, recalibration, dtype/device migration (including parent module recursion), and autocast/compiled execution. Eval mode is idempotent. Supported usage is ordinary eager FP32 on the prepared device. Implementation-private attribute changes, raw storage manipulation and monkeypatching are outside this contract. A digest identifies model contents and semantics, without providing an adversarial process-memory guarantee.

## Measurement

`benchmark_v04.py` verifies every retained development origin, continuous outputs with atol 3e-5/rtol 2e-5, discrete outputs exactly, aggregate archived MSE/MAE within 5e-6. It checks fast/full parity and post-label signed attribution. Each model runs in a fresh process, hashes its frozen checkpoint/cache and compares its first live base batch to cache. Full-origin native parity is reused from v03.

Timing covers actual base(x) plus plugin(x,b) on the first native test batch. No gradient recording. Each path uses four warmups and twelve individually synchronized wall-clock calls per round, five alternating rounds. Base, audit and prepared use separate residence intervals. Each row includes the twelve measurements, resident allocated GPU memory, peak and increment. Preparation measures the necessary temporary co-residence of source and copy, GPU peak increment and process RSS change. RSS is an endpoint difference. Component timings are isolated microbenchmarks on cached intermediate inputs for strict binding validation, all proposals, routing, and projection multiplication. Their sum need not equal end-to-end latency. The full-aux branch requires diagnostic data even when the gate is OFF.

The per-artifact cost summary takes the median of round medians for each path. Saved time is the difference between those two estimates. The first integer N making preparation worthwhile is floor(Tprepare/(Taudit−Tprepared))+1 when the denominator is positive. All speedups refer to paired timings from this run. Old v03 costs remain explicitly labeled historical. The benchmark-only DLinear OFF fixture uses an identified zero frame and a real S_select tie; it is excluded from scientific and natural artifact averages.
