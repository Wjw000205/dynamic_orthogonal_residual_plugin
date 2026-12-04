"""Replay legacy Weather training inputs and parameters before steps 5 and 23.

Only the original model advances the optimizer. The patched model receives an exact
copy at each snapshot; all measurements and interventions are pre-update.
"""
from contextlib import ExitStack
import math
from pathlib import Path

import torch

from evaluate_v04 import digest
from native import sha, write
from native_oci_v2 import export_bank, windows
from oci_runtime import Model
from oci_stable import StableModel
from oci_study import read
from study_oci_v2 import DEVICE, OUT as ARCHIVE, activate, inherit, select_rows


CASE = "weather_DLinear_96"
SEED = 2027
REFERENCE_MAX = {5: 1.284760797184e12, 23: 1.208219902609562e20}
OUTPUT = Path("reports_weather_stability/replay.json")


def scalar(tensor):
    """Preserve IEEE special values in strict JSON."""
    v = float(tensor.detach())
    return v if math.isfinite(v) else str(v)


def peak(tensor):
    return scalar(tensor.abs().max())


def gradient_stats(net):
    active = [(k, p.grad) for k, p in net.named_parameters() if p.requires_grad and p.grad is not None]
    invalid = [k for k, g in active if not torch.isfinite(g).all()]
    if invalid:
        return dict(finite=False, tensors_nonfinite=invalid, trainable_tensors_with_gradient=len(active),
                    l2=None, max_abs=None)
    return dict(finite=True, tensors_nonfinite=[], trainable_tensors_with_gradient=len(active),
                l2=scalar(torch.stack([g.double().norm() for _, g in active]).norm()),
                max_abs=max(peak(g) for _, g in active))


def inspect(net, batch):
    x, b, y, g = batch
    seen = []

    def trace_block(module, args, result):
        prior = args[2]
        updated, birth, _ = result
        # In both implementations the returned update is prior + message + birth.
        message = updated.detach().double() - prior.detach().double() - birth.detach().double()
        seen.append(dict(input_max=peak(prior), message_max=peak(message), birth_max=peak(birth),
                         updated_max=peak(updated)))

    net.zero_grad(set_to_none=True)
    with ExitStack() as stack:
        for block in net.structured.blocks:
            stack.enter_context(block.register_forward_hook(trace_block))
        aux = net(x, b, g, "aux")
        coeff = aux["final_coefficients"]
        target = g.columns().mT @ (y - b)
        # Same FP32 coefficients/targets in both reductions. FP64 sum isolates overflow of the square.
        loss = (coeff-target).square().sum()/b.numel()
        loss64 = (coeff.double()-target.double()).square().sum()/b.numel()
        loss.backward()
    if len(seen) != 2:
        raise AssertionError(f"expected two block outputs, saw {len(seen)}")
    return dict(blocks=seen, initial_max=peak(aux["raw_initial_coefficients"]),
                radial_max=peak(aux["raw_radial_update"]), tangential_max=peak(aux["raw_tangential_update"]),
                final_coeff_max=peak(coeff), prediction_max=peak(aux["prediction"]),
                observed_mse_fp64=scalar((aux["prediction"].double()-y.double()).square().mean()),
                coefficient_mse_fp32=scalar(loss), coefficient_mse_accumulated_fp64=scalar(loss64),
                gradients_fp32=gradient_stats(net))


@torch.no_grad()
def legacy_interventions(net, batch):
    x, b, y, g = batch
    target = g.columns().mT @ (y-b)
    results = {}
    for action in ("self_edges_only", "no_vector_messages", "no_radial"):
        with ExitStack() as stack:
            if action == "self_edges_only":
                previous = net.structured.local
                stack.callback(setattr, net.structured, "local", previous)
                net.structured.local = True
            elif action == "no_vector_messages":
                def without_messages(module, args, result):
                    _, birth, weights = result
                    return args[2] + birth, birth, weights
                for block in net.structured.blocks:
                    stack.enter_context(block.register_forward_hook(without_messages))
            else:
                stack.enter_context(net.structured.radial.register_forward_hook(
                    lambda module, args, result: torch.zeros_like(result)))
            a = net(x, b, g, "coefficients")
            results[action] = dict(final_coeff_max=peak(a),
                                   coefficient_mse_accumulated_fp64=scalar((a.double()-target.double()).square().sum()/b.numel()))
    return results


def run():
    cache, meta, _, bank_path, bank = export_bank(CASE)
    initial_path = ARCHIVE/CASE/str(SEED)/"initial.pt"
    receipt = read(initial_path.with_suffix(".json"))
    data, origins = windows(cache, meta, "fit", 384, bank)
    assert receipt["sha"] == sha(initial_path)
    assert receipt["source"]["fit"] == digest(*data[:3], origins)
    assert receipt["source"]["bank"] == sha(bank_path)

    original = activate(inherit(Model.load(initial_path), "role_full", SEED), "role_full")
    opt = torch.optim.AdamW((p for p in original.parameters() if p.requires_grad), lr=.001, weight_decay=.0001)
    rng = torch.Generator().manual_seed(SEED+9191)
    order = torch.randperm(len(origins), generator=rng)
    early_peaks = []
    rows = []
    for step, ix in enumerate(order.to(DEVICE).split(16), start=1):
        batch = select_rows(data, ix)
        x, b, y, g = batch
        if step in REFERENCE_MAX:
            stable = StableModel(original.spec).to(DEVICE)
            stable.load_state_dict(original.state_dict(), strict=True)
            activate(stable, "role_full")
            old_state, new_state = original.state_dict(), stable.state_dict()
            assert old_state.keys() == new_state.keys()
            assert all(torch.equal(v, new_state[k]) for k,v in old_state.items())
            with torch.no_grad():
                z = original.encoder(x,b)
                torch.testing.assert_close(z,stable.encoder(x,b),rtol=0,atol=0)
                torch.testing.assert_close(original.initial(z),stable.initial(z),rtol=0,atol=0)
            old, fixed = inspect(original,batch), inspect(stable,batch)
            # The historical fingerprint was measured in CUDA FP32 in this environment.
            assert math.isclose(old["final_coeff_max"], REFERENCE_MAX[step], rel_tol=.05)
            assert fixed["gradients_fp32"]["finite"] and isinstance(fixed["coefficient_mse_fp32"],float)
            assert fixed["final_coeff_max"] < old["final_coeff_max"]
            if step == 23:
                assert old["coefficient_mse_fp32"]=="inf" and not old["gradients_fp32"]["finite"]
            rows.append(dict(batch=step, origin_ids=origins[ix].tolist(), x_max=peak(x), b_max=peak(b),
                             state_sha=digest(*(old_state[k] for k in sorted(old_state))),
                             minibatch_sha=digest(x,b,y,g.basis,g.owner,g.state),
                             old=old, stable_same_weights=fixed,
                             legacy_same_weights_interventions=legacy_interventions(original,batch)))
            if step==23:
                break
        # Only this branch produces the original optimizer trajectory. No diagnostic gradients enter the step.
        opt.zero_grad(set_to_none=True)
        coeff = original(x, b, g, "coefficients")
        err = coeff - g.columns().mT@(y-b)
        loss = err.square().sum()/b.numel()
        loss.backward()
        opt.step()
        early_peaks.append(peak(coeff))

    assert [r["batch"] for r in rows] == [5,23]
    result = dict(case=CASE,seed=SEED,device=str(DEVICE),
                  gpu=torch.cuda.get_device_name(DEVICE) if DEVICE.type=="cuda" else None,
                  torch=str(torch.__version__),dtype="float32",batch_size=16,train_count=len(origins),
                  optimizer="legacy AdamW(lr=0.001, weight_decay=0.0001); no gradient clipping",
                  batch_numbering="one-based, measured immediately before update; only original arm updates",
                  reduction="both losses use FP32 forward and target; second casts to double before subtraction and square; divisor N*H*C",
                  source=dict(archive=sha(initial_path),bank=sha(bank_path),fit=receipt["source"]["fit"],
                              trainer=sha("study_oci_v2.py"),legacy_model=sha("oci_runtime.py"),legacy_block=sha("oci_net.py"),
                              stable_model=sha("oci_stable.py"),replay=sha(__file__),
                              recovery_record=sha(ARCHIVE/"weather_recovery.json"),order_sha=digest(order)),
                  early_original_peaks=early_peaks,snapshots=rows,
                  command="python replay_weather_stability.py")
    write(OUTPUT,result)
    for row in rows:
        print(row["batch"], row["old"]["final_coeff_max"], row["stable_same_weights"]["final_coeff_max"],
              row["old"]["coefficient_mse_fp32"], row["stable_same_weights"]["coefficient_mse_fp32"])


if __name__ == "__main__":
    run()
