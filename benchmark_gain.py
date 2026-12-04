"""Warm inference only. Compare deployment with a compact, equivalent four-group ridge map."""
import time
import numpy as np
import torch

from gain_data import Timeline,ROOT
from gain_runtime import load_predictor,bundle_from
from native import write
from orthogonal_bands import cosine_basis


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    t=Timeline()
    f="2022-01"
    folder=ROOT/f/"2027"
    x,b,_=t.batch(t.windows(f)["legacy"][:32])
    rows=[]
    for device in ["cpu"]+(["cuda"] if torch.cuda.is_available() else []):
        dynamic=load_predictor(folder,device=device)
        old=load_predictor(folder,"legacy_fixed4",device)
        bundle=bundle_from(folder,old.manifest)
        a=old.maps.action[0,:,:8]
        # For each channel and retained DCT column keep only the chosen linear map.
        weights=bundle["ridge"].to(device)[...,:8]
        w=weights.gather(1,(a-1).clamp_min(0)[:,None,None,:].expand(-1,1,432,-1)).squeeze(1)
        center,scale,bias=[bundle[k].to(device) for k in ("center","scale","intercept")]
        q=cosine_basis(96,device=device)[:,:8]
        def compact(x,b):
            z=(torch.cat((x,b),1).double().permute(2,0,1)-center)/scale
            v=(z@w+bias[...,:8])*(a>0)[:,None]
            return b+q@v.permute(1,2,0)
        def full(x,b):
            return dynamic.predict(x,b,t.channels,t.channels)
        base=t.base.to(device)
        for batch in (1,32):
            inputs=x[:batch].to(device),b[:batch].to(device)
            torch.testing.assert_close(compact(*inputs),old.predict(*inputs,t.channels,t.channels),atol=2e-7,rtol=1e-7)
            for name,fn in [("base",lambda x,b:base(x)),("compact_legacy_fixed4",compact),("dynamic",full)]:
                for _ in range(10):
                    fn(*inputs)
                if device=="cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before=torch.cuda.memory_allocated()
                times=[]
                for _ in range(100):
                    start=time.perf_counter()
                    fn(*inputs)
                    if device=="cuda":
                        torch.cuda.synchronize()
                    times.append((time.perf_counter()-start)*1000)
                peak=torch.cuda.max_memory_allocated()-before if device=="cuda" else None
                rows.append(dict(device=device,batch=batch,name=name,median_ms=float(np.median(times)),
                                 p95_ms=float(np.percentile(times,95)),extra_cuda_bytes=peak))
    write(ROOT/"latency.json",dict(fold=f,seed=2027,warmup=10,repeats=100,threads=1,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,rows=rows))


if __name__=="__main__":
    main()
