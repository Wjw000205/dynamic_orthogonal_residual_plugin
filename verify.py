"""Compare the trained wrapper to cached evaluation, and benchmark identical batches."""
import hashlib
import time
import torch
from torch import nn
from torch.utils.data import DataLoader
from cache import FrozenNative,Windows
from plugin import Plugin
from native import sha,write


def digest_state(model):
    value=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        value.update(name.encode())
        value.update(t.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


@torch.inference_mode()
def verify(exp,prov,folder):
    data=Windows(folder/"cache","select")
    _,native_loader=exp._get_data(flag="test")
    x,b,_,_=next(iter(DataLoader(data,batch_size=native_loader.batch_size)))
    x,b=x.to(exp.device),b.to(exp.device)
    model=exp.model.eval()
    before=digest_state(model)
    frozen=FrozenNative(model,data.meta["H"],data.meta["target_indices"]).eval()
    def timing(fn):
        for _ in range(4):
            fn()
        def sync():
            if x.is_cuda:
                torch.cuda.synchronize()
        sync()
        t=time.perf_counter()
        for _ in range(30):
            fn()
        sync()
        return (time.perf_counter()-t)/30
    native=model(x)[:,-prov["H"]:,data.meta["target_indices"]]
    base_latency=timing(lambda:frozen(x))
    torch.testing.assert_close(frozen(x),native)
    for path in sorted(folder.glob("seed_*/plugin.pt")):
        p=Plugin.load(path).to(exp.device)
        wrap=FrozenNative(model,p.h,p.indices,p)
        wrap.train()
        assert not model.training and not any(v.requires_grad or v.grad is not None for v in model.parameters())
        wrap.eval()
        cached=p(x,b)
        live=wrap(x)
        cached_err=float((live["prediction"]-cached["prediction"]).abs().max())
        torch.testing.assert_close(live["prediction"],cached["prediction"],atol=3e-5,rtol=2e-5)
        gate=bool(p.enabled)
        p.enabled.fill_(False)
        torch.testing.assert_close(native,wrap(x)["prediction"],atol=1e-6,rtol=1e-6)
        p.enabled.fill_(gate)
        flops=[0]
        def hook(mod,args,y):
            width=mod.in_features if isinstance(mod,nn.Linear) else mod.in_channels*mod.kernel_size[0]
            flops[0]+=2*width*y.numel()
        handles=[mod.register_forward_hook(hook) for mod in p.modules() if isinstance(mod,(nn.Conv1d,nn.Linear))]
        p(x,b)
        for handle in handles:
            handle.remove()
        flops[0]+=4*len(x)*3*p.h*len(p.indices)*p.q.size(-1)
        if x.is_cuda:
            torch.cuda.reset_peak_memory_stats()
        latency=timing(lambda:wrap(x))
        after=digest_state(model)
        assert after==before and sha(prov["checkpoint"])==prov["checkpoint_hash"]
        write(path.parent/"native_parity.json",dict(cached_live_error=cached_err,base_cache_error=float((native-b).abs().max()),
              base_state_hash_before=before,base_state_hash_after=after,checkpoint_hash=prov["checkpoint_hash"],
              frozen=True,matched_batch=len(x),native_latency_seconds=base_latency,wrapped_latency_seconds=latency,
              device=str(exp.device),mac_based_flops_per_sample=flops[0]//len(x),
              flop_scope="conv, linear and padded thin projection only; two FLOPs per multiply-accumulate",
              inference_peak_allocated_bytes=torch.cuda.max_memory_allocated() if x.is_cuda else None))
