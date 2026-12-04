"""Post hoc matched-budget refit after within-union PCA, using historical fit labels only."""
import numpy as np
import pandas as pd
import torch

from adaptive_data import OUT, PLAN
from adaptive_policy import _choose, POOLS, apply_policy
from audit_split_geometry import DEST, sample
from component_v06 import atomic_save
from native import sha, write
from oci_runtime import Bank, Model
from oci_study import DEVICE, read
from replay_adaptive import Archive
from select_adaptive import calibration, verify
from summarize_adaptive import paired_intervals, seed_effects
from train_adaptive import fit, load_head
from train_weather_split import anchor_path
from weather_roll_data import BANK, encoded, locked

ROOT = DEST/"pca_models"
POOL = POOLS["owner"]
RULES = ("owner_same","owner_match")
ARMS = (*POOL,*RULES)


def rotate(t,fold):
    t.bank = Bank.load(BANK).to(DEVICE)
    state,a,_,_ = sample(t,t.indices(fold,"fit"))
    labels = t.bank.owner.cpu().numpy()
    u = t.bank.union.cpu().double().numpy()
    basis = u.copy()
    info = {}
    for s,row in enumerate(labels):
        valid = row>=0
        values = a[state==s][:,valid].transpose(2,0,1)
        size = values.shape[1]
        info[str(s)] = dict(n=size)
        if size<2 or not valid.any():
            continue
        x = values-values.mean(1,keepdims=True)
        eigen,axes = np.linalg.eigh((x.transpose(0,2,1)@x).sum(0))
        rot = axes[:,::-1]
        basis[s][:,valid] = u[s][:,valid]@rot
        info[str(s)].update(eigen=eigen[::-1].tolist(),rotation=rot.tolist())
    basis = basis.astype("float32")
    project = lambda v:v.astype(float)@v.astype(float).transpose(0,2,1)
    drift = float(abs(project(u)-project(basis)).max())
    if drift>1e-6:
        raise ValueError("Projection changed")
    blob = torch.load(BANK,map_location="cpu",weights_only=True)
    blob["tensors"]["union"] = torch.from_numpy(basis)
    path = ROOT/fold/"bank.pt"
    if not path.exists():
        atomic_save(path,blob)
    t.bank = Bank.load(path).to(DEVICE)
    np.testing.assert_array_equal(t.bank.union.cpu().numpy(),basis)
    np.testing.assert_array_equal(t.bank.owner.cpu().numpy(),labels)
    locked(ROOT/fold/"rotation.json",dict(states=info,projector_max_abs=drift,source=sha(BANK),bank=sha(path)))


def choices(root,t,fold,anchor):
    nets = {k:load_head(root/(k+".pt"),DEVICE) for k in POOL}
    g,gains,base = calibration(t,t.indices(fold,"select"),anchor,nets)
    for k,v in gains.items():
        np.testing.assert_allclose(base-v.sum(1).mean(),read(root/(k+".json"))["select"],atol=2e-6,rtol=0)
    result = {}
    for name in RULES:
        p = dict(name=name,fallback="private",gated=False,states={})
        for s in g.state.unique().tolist():
            take = g.state.numpy()==s
            means = {k:v[take].mean(0) for k,v in gains.items()}
            grouping,groups,_ = _choose(name,g.owner.numpy()[take][0],means,"private")
            for entry in groups.values():
                entry["enabled"] = True
            p["states"][str(s)] = dict(grouping=grouping,groups=groups,select_n=int(take.sum()))
        result[name] = p
    locked(root/"policies.json",result)


def train(t,folds):
    files = {}
    for fold in folds:
        rotate(t,fold)
        for seed in PLAN["seeds"]:
            root = ROOT/fold/str(seed)
            src = read(OUT/fold/str(seed)/"private.json")["inputs"]
            if sha(anchor_path(seed))!=src["anchor"] or sha(OUT/fold/"windows.json")!=src["windows"]:
                raise ValueError("Anchor or windows changed")
            ident = dict(src,bank=sha(root.parent/"bank.pt"),original_bank=src["bank"],
                         rotation=sha(root.parent/"rotation.json"),experiment="posthoc-fit-pca-v1")
            anchor = Model.load(anchor_path(seed)).to(DEVICE)
            if any(not (root/(k+".json")).exists() for k in POOL):
                train_data,sel = [encoded(t,t.indices(fold,key),anchor) for key in ("fit","select")]
                for name in POOL:
                    fit(root,name,seed,anchor,t.bank,train_data,sel,ident)
                del train_data,sel
            for k in POOL:
                record = read(root/(k+".json"))
                if record["inputs"]!=ident or sha(root/(k+".pt"))!=record["sha"]:
                    raise ValueError("Changed weights or data")
            choices(root,t,fold,anchor)
            print(fold,seed,"selected",flush=True)
        for path in (ROOT/fold).rglob("*"):
            if path.is_file():
                files[path.as_posix()] = sha(path)
    locked(DEST/"pca_lock.json",dict(files=files,protocol=sha(OUT/"protocol.json")))


@torch.inference_mode()
def score(t,fold,seed):
    root = ROOT/fold/str(seed)
    t.bank = Bank.load(root.parent/"bank.pt").to(DEVICE)
    anchor = Model.load(anchor_path(seed)).to(DEVICE)
    nets = {k:load_head(root/(k+".pt"),DEVICE) for k in POOL}
    plans = read(root/"policies.json")
    frames = []
    ids = t.indices(fold,"evaluation")
    for i in range(0,len(ids),32):
        ix = ids[i:i+32]
        x,b,y,g = t.batch(ix)
        z = anchor.encoder(x,b)
        raw = {k:net(z,g) for k,net in nets.items()}
        all_a = dict(raw,**{k:apply_policy(p,g,raw) for k,p in plans.items()})
        for k,a in all_a.items():
            err = (y.double()-b)-g.columns().double()@a.double()
            frames.append(pd.DataFrame(dict(fold=fold,seed=seed,origin=t.ticks[ix],arm="pca_"+k,
                          mse=err.square().mean((1,2)).cpu().numpy(),mae=err.abs().mean((1,2)).cpu().numpy())))
    print(fold,seed,"scored",flush=True)
    return pd.concat(frames,ignore_index=True)


def summarize(panel):
    contrasts = [("pca_"+k,k) for k in ARMS]+[("pca_owner_match","pca_owner_same"),
                ("pca_owner_match","union_tcn"),("pca_owner_match","base")]
    pairs = [(a,b,m) for a,b in contrasts for m in ("mse","mae")]
    frames = []
    for seed,g in [("all",panel),*panel.groupby("seed")]:
        def means(keys):
            return g.groupby(keys+["arm"])[["mse","mae"]].mean().join(
                g.groupby(keys+["arm"]).origin.nunique().rename("n_origins")).reset_index()
        effects = seed_effects(means(["fold","seed"]),means(["seed"]),pairs)
        ci,_ = paired_intervals(g,pairs,effects)
        scores = pd.concat([means(["fold"]),means([]).assign(fold="all")]).set_index(["fold","arm"])
        ci["seed"] = seed
        for label in ("arm","reference"):
            ci[label+"_error"] = [scores.at[(r.fold,getattr(r,label)),r.metric] for r in ci.itertuples()]
        np.testing.assert_allclose(ci.reference_error-ci.arm_error,ci.reference_minus_arm,atol=1e-12)
        frames.append(ci.drop(columns="primary"))
    return pd.concat(frames,ignore_index=True)


def main():
    verify(OUT/"training_lock.json")
    verify(OUT/"policy_lock.json")
    t = Archive()
    folds = [p.parent.name for p in sorted(OUT.glob("2021-*/windows.json"))]
    train(t,folds)
    verify(DEST/"pca_lock.json")
    panel = pd.concat([score(t,f,s) for f in folds for s in PLAN["seeds"]],ignore_index=True)
    path = OUT/"origins.csv.gz"
    if sha(path)!=read(OUT/"evaluation.json")["files"][path.name]:
        raise ValueError("Original panel mismatch")
    original = pd.read_csv(path,usecols=list(panel.columns))
    original = original[original.arm.isin((*ARMS,"union_tcn","base"))]
    combined = pd.concat([original,panel],ignore_index=True)
    index = ["fold","seed","origin"]
    if combined.duplicated(index+["arm"]).any() or not combined.groupby(index).size().eq(combined.arm.nunique()).all():
        raise ValueError("Unmatched origin panel")
    panel.to_csv(DEST/"pca_origins.csv.gz",index=False,compression=dict(method="gzip",mtime=0,compresslevel=5))
    result = summarize(combined)
    result.to_csv(DEST/"pca_paired.csv",index=False)
    write(DEST/"pca_evaluation.json",dict(code=sha("audit_split_pca.py"),lock=sha(DEST/"pca_lock.json"),
          original=sha(path),panel=sha(DEST/"pca_origins.csv.gz"),paired=sha(DEST/"pca_paired.csv")))
    print(result.query("fold=='all' and seed=='all'").to_string(index=False))


if __name__=="__main__":
    main()
