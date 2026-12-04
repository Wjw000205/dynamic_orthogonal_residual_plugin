"""Deploy a selected OCI checkpoint with its frozen router and basis bank."""
import argparse
from pathlib import Path
import torch
from oci_net import OCINet
import json
from oci_runtime import Bank, load_predictor as load_formal
from native import sha


def load_predictor(run,device="cpu"):
    run = Path(run)
    rec = json.loads((run/"training.json").read_text(encoding="utf-8"))
    bank = run.parents[2]/f'bank-{rec["sources"]["geometry_seed"]}.pt'
    path = run/"selected.pt"
    if sha(bank)!=rec["sources"]["geometry"] or sha(path)!=rec["checkpoint"]:
        raise ValueError("checkpoint or geometry differs from training receipt")
    model = OCINet.load(path).to(device)
    bundle = torch.load(bank,map_location="cpu",weights_only=True)
    if bundle.get("version")!="oci-v1/bank":
        raise ValueError("invalid legacy geometry bank")
    geometry = Bank(bundle["tensors"],bundle["meta"]).to(device)
    single = rec["arm"]=="single"

    @torch.inference_mode()
    def predict(x,b,diagnostics=False):
        g = geometry(x,b)
        if single:
            from oci_net import Geometry
            g = Geometry(g.basis,g.owner.clamp(max=0),1,g.state)
        return model(x,b,g,diagnostics)
    return predict


if __name__=="__main__":
    p = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    p.add_argument("--run",type=Path,help="legacy oci-v1 run directory")
    p.add_argument("--model",type=Path,default=root/"reports_oci_v2/core/2027/base_only.pt")
    p.add_argument("--bank",type=Path,default=root/"reports_oci_v2/banks/core-2027.pt")
    p.add_argument("--inputs",type=Path,help="torch bundle with float32 x and b in the training units")
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    if args.inputs:
        data = torch.load(args.inputs,map_location="cpu",weights_only=True)
        x,b = data["x"],data["b"]
    else:
        x,b = torch.zeros(4,96,4),torch.ones(4,16,1)
    if args.run:
        result = load_predictor(args.run)(x,b)
    else:
        deployed = load_formal(args.model,args.bank)
        ids = (data["channel_ids"],data["target_ids"]) if args.inputs else (deployed.model.spec.channels,deployed.model.spec.targets)
        result = deployed.predict(x,b,*ids)
    if args.out:
        torch.save(result,args.out)
    print(tuple(result.shape),result.dtype,torch.isfinite(result).all().item())

