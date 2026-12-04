"""Deploy a selected OCI checkpoint with its frozen router and basis bank."""
import argparse
from pathlib import Path
import torch
from oci_net import OCINet
from oci_study import FrozenBank, ROOT, read
from native import sha


def load_predictor(run,device="cpu"):
    run = Path(run)
    rec = read(run/"training.json")
    bank = run.parents[2]/f'bank-{rec["sources"]["geometry_seed"]}.pt'
    path = run/"selected.pt"
    if sha(bank)!=rec["sources"]["geometry"] or sha(path)!=rec["checkpoint"]:
        raise ValueError("checkpoint or geometry differs from training receipt")
    model = OCINet.load(path).to(device)
    geometry = FrozenBank.load(bank).to(device)
    single = rec["arm"]=="single"

    @torch.inference_mode()
    def predict(x,b,diagnostics=False):
        return model(x,b,geometry(x,b,single),diagnostics)
    return predict


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=ROOT/"runs/2027/full")
    p.add_argument("--inputs",type=Path,help="torch bundle with float32 x and b in the training units")
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    if args.inputs:
        data = torch.load(args.inputs,map_location="cpu",weights_only=True)
        x,b = data["x"],data["b"]
    else:
        from factorial_v02 import generate
        x,b = [t[:4] for t in generate(4,2027,"core")[0]["fit"][0].tensors[:2]]
    result = load_predictor(args.run)(x,b)
    if args.out:
        torch.save(result,args.out)
    print(tuple(result.shape),result.dtype,torch.isfinite(result).all().item())

