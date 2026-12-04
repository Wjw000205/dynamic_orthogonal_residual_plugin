"""Post-fit select-only probes, role swaps and tensor-graph diagrams for the deployed model."""
from itertools import groupby
import math

import pandas as pd
import torch
from torch import nn

from diagnose_oci_mechanism import linear_probe
from factorial_v02 import generate
from oci_net import Geometry
from oci_runtime import Bank,Model
from study_oci_v2 import OUT,PLAN,DEVICE,ridge_features


def signal(x,b,axes,task):
    f = ridge_features(x)[:,1:]
    active=axes.T[4*(b[:,0,0]>0).long()[:,None]+torch.arange(4,device=x.device)].mT
    if task!="core":
        nbr=f.roll(-1,1) if task=="sparse_coupled" else (f.sum(1,keepdim=True)-f)/math.sqrt(3)
        f=f+.75*f.tanh()*nbr
    return active@f.unsqueeze(-1)


@torch.no_grad()
def inspect():
    rows,swaps=[],[]
    for seed in PLAN["synthetic"]["seeds"]:
        samples,axes=generate(4,seed,"core")
        axes=torch.as_tensor(axes,device=DEVICE)
        bank=Bank.load(OUT/"banks"/f"core-{seed}.pt").to(DEVICE)
        role=Model.load(OUT/"core"/str(seed)/"base_only.pt").to(DEVICE)
        representations={}
        for split in ("fit","select"):
            x,b=[t.to(DEVICE) for t in samples[split][0].tensors[:2]]
            t,mem,z=role.encoder.features(x,b)
            g=bank(x,b)
            a0=g.columns()@(g.columns().mT@role.initial(z).squeeze(-1))
            f=ridge_features(x)[:,1:]
            representations[split]=({k:v.flatten(1).double() for k,v in
                (("pre_mix",t),("memory",mem),("Z",z),("initial_field",a0))},torch.cat((f,f[:,2:3]-f[:,3:4]),1))
        a,y=representations["fit"]
        v,yv=representations["select"]
        for key in a:
            estimate=linear_probe(a[key],y,v[key])
            r2=1-(yv-estimate).square().sum(0)/(yv-yv.mean(0)).square().sum(0)
            rows.append(dict(seed=seed,layer=key,**dict(zip(("recent","early","role2","role3","contrast"),r2.tolist()))))
        swap=x[:,:,[0,2,1,3]]
        assert torch.equal(g.state,bank(swap,b).state)
        for task in PLAN["synthetic"]["tasks"]:
            target=g.columns().double().mT@(signal(swap,b,axes,task)-signal(x,b,axes,task))
            for arm in PLAN["arms"]:
                net=Model.load(OUT/task/str(seed)/(arm+".pt")).to(DEVICE)
                left=net(x,b,g,"coefficients")
                right=net(swap,b,g,"coefficients")
                actual=(right-left).double()
                swaps.append(dict(seed=seed,task=task,arm=arm,rms_ratio=float(actual.norm()/target.norm()),
                              cosine=float((actual*target).sum()/(actual.norm()*target.norm())),
                              relative_squared_error=float((actual-target).square().sum()/target.square().sum())))
                if seed==2027 and task=="core":
                    # Small inspectable sample only, in canonical schema and routed coordinates.
                    path=OUT/"diagnostics"/(arm+".pt")
                    path.parent.mkdir(exist_ok=True)
                    torch.save(dict(origins=torch.arange(8),pre_mix=t[:8].cpu(),mixed=mem[:8].cpu(),Z=z[:8].cpu(),
                                    initial=(g.columns().mT@net.initial(z).squeeze(-1))[:8].cpu(),
                                    final=left[:8].cpu(),basis=g.basis[:8].cpu(),owner=g.owner[:8].cpu()),path)
    pd.DataFrame(rows).to_csv(OUT/"probes.csv",index=False)
    pd.DataFrame(swaps).to_csv(OUT/"role_swap.csv",index=False)


class Graph(nn.Module):
    def __init__(self,model,slots):
        super().__init__()
        self.model=model
        self.slots=slots

    def forward(self,x,b,u,owner,state):
        return self.model(x,b,Geometry(u,owner,self.slots,state))


def diagram():
    lines=["# 正式模型的实际前向图","","从 CPU float32 已选模型的 TorchScript inlined graph 合并连续执行区域。边来自实际张量依赖，节点括号内是 ATen 操作数。U、owner 和 state 来自固定路由。此图使用示例形状，未将 trace 用于部署。"]
    torch.manual_seed(317)
    x,b=torch.randn(2,96,4),torch.ones(2,16,1)
    g=Bank.load(OUT/"banks/core-2027.pt")(x,b)
    for arm in ("base_only","role_full","cross_refine","self_refine","direct_refine"):
        model=Model.load(OUT/"core/2027"/(arm+".pt"))
        net=Graph(model,g.slots).eval()
        args=(x,b,g.basis,g.owner,g.state)
        with torch.no_grad():
            tr=torch.jit.trace(net,args,check_trace=False)
            torch.testing.assert_close(tr(*args),net(*args))
        graph=tr.inlined_graph
        def region(n):
            leaf=n.scopeName().split("/")[-1].removeprefix("__module.model.")
            if leaf.startswith("structured.blocks."):
                return ".".join(leaf.split(".")[:3])
            if leaf.startswith("structured."):
                return ".".join(leaf.split(".")[:2])
            return "tensor operations" if leaf=="__module.model" else leaf.split(".")[0]
        groups={}
        lines+=["",f"## {arm}","","~~~mermaid","flowchart TD"]
        for i,(name,items) in enumerate(groupby((n for n in graph.nodes() if n.kind().startswith("aten::")),region)):
            nodes=list(items)
            label=f"g{i}"
            groups.update({n:label for n in nodes})
            lines.append(f'    {label}["{name} ({len(nodes)})"]')
        dependencies={v.debugName():{k} for v,k in zip(list(graph.inputs())[1:],["X","B","U","owner","state"])}
        edges=set()
        for n in graph.nodes():
            src=set().union(*(dependencies.get(v.debugName(),set()) for v in n.inputs()))
            if n in groups:
                dst=groups[n]
                edges.update((s,dst) for s in src if s!=dst)
                src={dst}
            for v in n.outputs():
                dependencies[v.debugName()]=src
        lines.extend(f"    {s} --> {d}" for s,d in sorted(edges))
        lines.append("~~~")
    (OUT/"architecture.md").write_text("\n".join(lines)+"\n",encoding="utf8")


@torch.no_grad()
def reference_and_calibration():
    from native_oci_v2 import archive,windows,model_path
    from oci_study import Control,ridge_predict
    from study_oci_v2 import synth,select_rows
    from score_oci_v2 import verify
    verify("synthetic")
    verify("native")
    refs=[]
    for seed in PLAN["synthetic"]["seeds"]:
        bank=Bank.load(OUT/"banks"/f"core-{seed}.pt").to(DEVICE)
        sample=synth("core",PLAN["synthetic"]["confirmation_seed"],("test",),bank)
        x,b,y,g=sample["test"][0]
        path=OUT.parent/"reports_oci/runs"/str(seed)
        ridge=torch.load(path/"ridge/selected.pt",map_location=DEVICE,weights_only=True)
        for name,pred in (("aligned_mlp",Control.load(path/"aligned_mlp/selected.pt").to(DEVICE)(x,b,g)),
                          ("ridge",ridge_predict(ridge["weights"]*ridge["enabled"],x,b,g)),
                          ("role_full",Model.load(OUT/"core"/str(seed)/"role_full.pt").to(DEVICE)(x,b,g))):
            err=g.columns().double().mT@(pred.double()-b-sample["mu"])
            refs.append(dict(seed=seed,arm=name,signal=float(err.square().sum()/b.numel()),mse=float((pred-y).square().mean())))
    pd.DataFrame(refs).to_csv(OUT/"core_reference_replay.csv",index=False)
    components=pd.read_csv(OUT/"native/components.csv")
    origins=pd.read_csv(OUT/"native/origins.csv.gz")
    rows=[]
    for case in PLAN["native"]["cases"]:
        cache,meta,_,_=archive(case)
        bank=Bank.load(OUT/"banks"/(case+".pt")).to(DEVICE)
        data,_=windows(cache,meta,"select",256,bank)
        for arm in ("role_frozen_mlp","role_full","cross_refine"):
            net=Model.load(model_path(case,2027,arm)).to(DEVICE)
            energy,gains=[],[]
            for ix in torch.arange(256,device=DEVICE).split(16):
                x,b,y,g=select_rows(data,ix)
                delta=(net(x,b,g)-b).double()
                energy.extend(delta.square().mean((1,2)).tolist())
                gains.extend(((2*(y-b)*delta-delta.square()).mean((1,2))).tolist())
            frame=origins[(origins.case==case)&(origins.arm==arm)].sort_values("origin")
            for split,en,gain in (("select",sum(energy)/len(energy),sum(gains)/len(gains)),
                                  ("development_test",components[(components.case==case)&(components.arm==arm)].energy.sum(),
                                   (frame.base_mse-frame.mse).mean())):
                rows.append(dict(case=case,seed=2027,arm=arm,split=split,energy=en,gain=gain,
                                 observed_inner_product=(gain+en)/2))
    pd.DataFrame(rows).to_csv(OUT/"native_calibration_shift.csv",index=False)


if __name__=="__main__":
    inspect()
    diagram()
    reference_and_calibration()
