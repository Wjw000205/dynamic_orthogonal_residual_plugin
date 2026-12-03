"""Read-only audit of fitted artifacts, with streaming per-origin post-hoc explanations."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
from cache import Windows
from native import write
from plugin import Plugin, evaluate_explanation
from geometry import descriptors

NAMES=["Local","Long","Cross"]
COLORS=["#0F4D92","#B64342","#42949E"]
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                     "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"font.size":10})


def save(fig,folder,name):
    fig.tight_layout()
    for ext in ["png","pdf"]:
        fig.savefig(folder/(name+"."+ext),dpi=300)
    plt.close(fig)


def projectors(p):
    q=p.q.cpu().numpy()
    return q@q.swapaxes(-2,-1)


@torch.inference_mode()
def inspect_run(folder,seed):
    dest=folder/f"seed_{seed}"
    p=Plugin.load(dest/"plugin.pt")
    test=Windows(folder/"cache","test")
    geom=Windows(folder/"cache","geom")
    diag=p.meta["geometry_diagnostics"]
    figs=dest/"figures"
    figs.mkdir(exist_ok=True)
    gains=np.load(dest/"origin_raw_gains.npy")
    assert np.array_equal(gains[:,0],test.origins)
    labels=gains[:,1].astype(int)
    by_state={}
    for j in np.unique(labels):
        g=gains[labels==j,2:]
        avg=g.mean(0)
        by_state[int(j)]=dict(windows=len(g),mean_raw_gain=avg.tolist(),negative_fraction=(g<0).mean(0).tolist(),
                         actual_gated_gain=(avg*int(p.enabled)).tolist(),calibration_gain=diag[str(j)]["empirical_gain"],
                         test_minus_calibration=avg.sum()-diag[str(j)]["empirical_gain"])
    pred_p=projectors(p)
    # Fallback states actually use the global space.
    used=np.where(p.support.numpy()>=64,np.arange(5),0)
    proj=pred_p[used]
    distances=np.linalg.norm(proj.sum(1)[:,None]-proj.sum(1)[None,:],axis=(-2,-1))
    order=np.argsort(gains[:,2:].sum(1),kind="stable")
    cases={}
    fig,axes=plt.subplots(3,2,figsize=(10,7.8),sharex=True)
    for i,(name,k) in enumerate(zip(["Minimum","Median","Maximum"],order[[0,(len(order)-1)//2,-1]])):
        x,b,y,o=test[k]
        x,b,y=[torch.from_numpy(v)[None] for v in (x,b,y)]
        out=p(x,b)
        labels_curves=["Base","Raw corrected","Observed"]
        curves=[b,out["raw_prediction"],y]
        for line,col,v in zip(labels_curves,["#767676","#0F4D92","#272727"],curves):
            axes[i,0].plot(v[0,:,0],label=line,color=col,lw=1.3)
        for label,col,v in zip(NAMES,COLORS,out["raw_components"][0]):
            axes[i,1].plot(v[:,0],label=label,color=col,lw=1.3)
        axes[i,0].set_title(f"{name} raw gain · origin {o}",loc="left")
        axes[i,1].set_title("Raw branch correction",loc="left")
        cases[name]=dict(origin=int(o),target=test.meta["targets"][0],state=int(out["state_id"]),total_raw_gain=float(gains[k,2:].sum()),
                         true=y[0,:,0].tolist(),base=b[0,:,0].tolist(),candidate=out["candidate_predictions"][0,:,:,0].tolist(),
                         raw_components=out["raw_components"][0,:,:,0].tolist(),deployed_components=out["components"][0,:,:,0].tolist(),
                         raw_prediction=out["raw_prediction"][0,:,0].tolist(),deployed_prediction=out["prediction"][0,:,0].tolist())
    for ax in axes[-1]:
        ax.set_xlabel("Forecast step")
    for ax in axes[0]:
        ax.legend(frameon=False,ncol=3,fontsize=8)
    save(fig,figs,"cases")
    states=list(by_state)
    fig,axs=plt.subplots(2,2,figsize=(9,6))
    for k,name in enumerate(NAMES):
        for ax,field in zip(axs[0],["mean_raw_gain","negative_fraction"]):
            ax.bar(np.arange(len(states))+(k-1)*.25,[by_state[j][field][k] for j in states],.23,label=name,color=COLORS[k])
            ax.set_xticks(range(len(states)),states)
    axs[0,0].axhline(0,color="black",lw=.6)
    axs[0,0].set_title("Mean raw MSE gain")
    axs[0,1].set_title("Fraction of harmful corrections")
    axs[0,1].set_ylim(0,1)
    axs[0,0].legend(frameon=False,fontsize=8)
    axs[1,0].bar(states,[by_state[j]["windows"] for j in states],color="#767676")
    axs[1,0].set_title("Test windows per routed state")
    for j in states:
        axs[1,0].annotate("r="+str(int(p.mask[j].sum())),(j,by_state[j]["windows"]),ha="center",va="top")
    im=axs[1,1].imshow(distances,cmap="Blues",vmin=0)
    fig.colorbar(im,ax=axs[1,1])
    axs[1,1].set_title("Projector distance (0 = global)")
    for ax in axs.flat:
        ax.set_xlabel("State")
    save(fig,figs,"routing_gain")
    fig,axs=plt.subplots(len(states),3,figsize=(10,2.7*len(states)),squeeze=False)
    for axes,j in zip(axs,states):
        for k,c in enumerate(COLORS):
            desc=diag[str(j)]["band_descriptors"][k]
            axes[0].plot(desc["coverage"],color=c,label=NAMES[k])
            if desc["rank"]:
                axes[1].bar(np.arange(3)+(k-1)*.24,desc["bands"],width=.23,color=c)
                axes[2].bar(k,desc["roughness"],color=c)
        axes[0].set_title(f"State {j} · time coverage")
        axes[1].set_title("DCT energy share")
        axes[1].set_xticks([0,1,2],["Low","Mid","High"])
        axes[2].set_title("Squared first difference / rank")
        axes[2].set_xticks(range(3),NAMES)
    axs[0,0].legend(frameon=False,fontsize=8)
    save(fig,figs,"structure")

    # Operator identity on actual G_geom, computed separately for global and supported states.
    sums=np.zeros(5)
    counts=np.zeros(5,dtype=int)
    for x,b,y,_ in DataLoader(geom,batch_size=32):
        out=p(x,b)
        r=(y-b).double()
        j=out["state_id"]
        for i in range(5):
            if not str(i) in diag or "empirical_gain" not in diag[str(i)]:
                continue
            keep=torch.ones(len(x),dtype=torch.bool) if i==0 else j==i
            q=p.q[i].double()
            if keep.any():
                m=out["candidate_predictions"][keep].double()
                correction=(q@(q.transpose(-1,-2)@m)).sum(1)
                sums[i]+=(r[keep].square()-(r[keep]-correction).square()).mean((1,2)).sum().item()
                counts[i]+=int(keep.sum())
    op_error=max(abs(sums[j]/n-diag[str(j)]["empirical_gain"]) for j,n in enumerate(counts) if n)
    frag,changed,count,cross,attr=0.,0,0,0.,0.
    for x,b,y,_ in DataLoader(test,batch_size=32):
        out=p(x,b)
        alt=p(x+.001*torch.sin(torch.arange(x.shape[1]))[None,:,None],b)
        changed+=int((alt["state_id"]!=out["state_id"]).sum())
        frag+=float((alt["raw_prediction"]-out["raw_prediction"]).square().mean((1,2)).sum())
        v=out["raw_components"].double()
        for k,l in itertools.combinations(range(3),2):
            cross=max(cross,float((v[:,k]*v[:,l]).mean((1,2)).abs().max()))
        attr=max(attr,float(evaluate_explanation(out,y)["attribution_error"].max()))
        count+=len(x)
    # Rotate in-place only on this independent, unsaved evaluation copy.
    x,b,y,_=next(iter(DataLoader(test,batch_size=32)))
    before=p(x,b)
    desc_error=0.
    gen=torch.Generator().manual_seed(909)
    for i in range(5):
        for k in range(3):
            rank=int(p.mask[i,k].sum())
            if rank:
                q=p.q[i,k,:,:rank]
                da=descriptors(q.numpy())
                q.copy_(q@torch.linalg.qr(torch.randn(rank,rank,generator=gen))[0])
                db=descriptors(q.numpy())
                desc_error=max([desc_error]+[float(np.max(np.abs(np.array(da[key])-db[key]))) for key in ["coverage","bands","roughness"]])
    after=p(x,b)
    gauge=float((after["raw_components"]-before["raw_components"]).abs().max())
    overall=dict(by_state=by_state,geometry_distance=distances.tolist(),operator_identity_error=op_error,
                 rotation_max_abs=gauge,rotated_descriptor_error=desc_error,component_cross_inner_per_element=cross,
                 deployed_attribution_error=attr,perturbation_route_change=changed/count,perturbation_raw_rms=(frag/count)**.5,
                 cases=cases,confidence_interval=None)
    write(dest/"explanation_diagnostics.json",overall)
    assert op_error<5e-5 and gauge<1e-4 and attr<1e-4


def stability(folder):
    paths=sorted(folder.glob("seed_*/plugin.pt"))
    pairs=[]
    for a,b in itertools.combinations(paths,2):
        pa,pb=Plugin.load(a),Plugin.load(b)
        a_proj,b_proj=projectors(pa),projectors(pb)
        _,match=linear_sum_assignment(torch.cdist(pa.centers,pb.centers).numpy())
        aligned=[0]+[int(i+1) for i in match]
        diff=[]
        for j,k in enumerate(aligned):
            ja=j if pa.support[j]>=64 else 0
            jb=k if pb.support[k]>=64 else 0
            d=a_proj[ja]-b_proj[jb]
            diff.append(dict(state=j,matched=k,projector_F=np.linalg.norm(d,axis=(-2,-1)).tolist(),
                             coverage_L2=np.linalg.norm(d.diagonal(axis1=-2,axis2=-1),axis=-1).tolist()))
        pairs.append(dict(seeds=[pa.seed,pb.seed],distances=diff))
    write(folder/"stability.json",pairs)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folders",nargs="+",type=Path)
    a=parser.parse_args()
    torch.set_num_threads(2)
    for folder in a.folders:
        for path in sorted(folder.glob("seed_*/results.csv")):
            inspect_run(folder,int(path.parent.name[5:]))
        stability(folder)
