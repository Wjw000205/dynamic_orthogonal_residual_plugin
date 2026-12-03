"""Execute an H-specific command expanded by the pinned upstream shell script."""
import argparse
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
RECIPES = {
    "DLinear": ("", "scripts/EXP-LongForecasting/Linear/etth1.sh"),
    "PatchTST": ("PatchTST_supervised", "scripts/PatchTST/etth1.sh"),
    "OLinear": ("", "scripts/OLinear/ETTh1_orthoLinear.sh"),
}
PROTOCOL = "official_backbone_with_labeled_posthoc_calibration"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def recipe(script, horizon):
    # Let Bash expand the original variables, arrays and quoting; never run training here.
    source = script.read_text().replace("\\\n", " ")
    source = re.sub(r"(?m)^(\s*)python -u ([^\n]+)", lambda m: m[1] +
                    "printf '%s\\0' __COMMAND__ " + re.split(r"\s+(?:2>&1|>)", m[2])[0], source)
    bash = shutil.which("bash") or str(Path(shutil.which("git")).parents[1] / "bin/bash.exe")
    with tempfile.TemporaryDirectory() as tmp:
        data = subprocess.check_output([bash, "-s"], input=source.encode(), cwd=tmp)
    for part in data.split(b"__COMMAND__\0")[1:]:
        argv = part.rstrip(b"\0").decode().split("\0")
        if int(argv[argv.index("--pred_len") + 1]) == horizon:
            return argv
    raise ValueError("No official recipe for this horizon")


def prepare_matrices(repo, folder, file, h, length):
    # Execute upstream notebook cells with dataset-specific source and fit boundaries.
    cells = json.loads((repo / "dataset/Generate_corrmat.ipynb").read_text(encoding="utf8"))["cells"]
    for i in range(2):
        code = "".join(cells[i]["source"])
        code = re.sub(r"(?m)^file_path = .*", lambda _: "file_path = " + repr(str(file)), code)
        code = re.sub(r"(?m)^save_path = .*", lambda _: "save_path = " + repr(str(folder)), code)
        ett = file.stem == "ETTh1"
        ratio = .6 if ett else .7
        train_rows = 8640 if ett else int(len(pd.read_csv(file,usecols=["date"]))*ratio)
        code = re.sub(r"(?m)^train_ratio\s*=.*", f"train_ratio = {ratio}", code)
        # The ETT loader uses only the first 14400 rows (train ends at 8640).
        code = code.replace("int(data.shape[0]*train_ratio)", str(train_rows)).replace("int(data.shape[0]*ratio)", str(train_rows))
        code = code.replace("int(len_a*ratio)", str(train_rows))
        code = re.sub(r"(?m)^for base_ratio in .*", "for base_ratio in [1.0]:", code)
        code = code.replace("[96,192,336,720]", repr(sorted({h, length})))
        exec(compile(code, "official_notebook_cell_" + str(i), "exec"), {})
    return train_rows


class Trained(Exception):
    pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=RECIPES)
    p.add_argument("data", type=Path)
    p.add_argument("--horizon", type=int, default=96)
    p.add_argument("--export", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--memory-profile",action="store_true")
    a = p.parse_args()
    data = a.data.resolve()
    repo = ROOT / "vendor" / a.model
    sub, script = RECIPES[a.model]
    if data.stem in ("weather","electricity"):
        names = {"weather":"Weather","electricity":"ECL"}
        script = script.replace("ETTh1_orthoLinear",names[data.stem]+"_orthoLinear").replace("etth1.sh",data.stem+".sh")
    native = repo / sub
    script = native / script
    argv = recipe(script, a.horizon)
    length = int(argv[argv.index("--seq_len") + 1])
    out = ROOT / "reports" / f"{data.stem}_{a.model}_{a.horizon}"
    out.mkdir(parents=True, exist_ok=True)
    assert data.name == argv[argv.index("--data_path")+1]
    prov = dict(dataset=data.stem, backbone=a.model, protocol=PROTOCOL, L=length, H=a.horizon,
                data_path=str(data), data_sha256=sha(data), script=str(script.relative_to(repo)),
                backbone_commit=subprocess.check_output(["git","-C",repo,"rev-parse","HEAD"],text=True).strip(),
                repo=subprocess.check_output(["git","-C",repo,"remote","get-url","origin"],text=True).strip(),
                upstream_argv=argv.copy(), python=sys.executable, torch=torch.__version__,
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                command=sys.argv.copy())
    inputs = data.parent
    if a.model == "OLinear":
        inputs = out / "inputs"
        inputs.mkdir(exist_ok=True)
        shutil.copyfile(data, inputs / data.name)
        train_rows = prepare_matrices(repo, inputs, data, a.horizon, length)
        prov["matrix_train_rows"] = [0,train_rows]
        if data.stem=="weather":
            published=repo/"dataset/weather"
            generated=np.load(inputs/argv[argv.index("--q_mat_file")+1])
            official=np.load(published/argv[argv.index("--q_mat_file")+1])
            prov["q_reproduction_abs_overlap_min"]=float(np.abs((generated*official).sum(1)).min())
            for f in inputs.glob("*.npy"):
                shutil.copyfile(published/f.name,f)
            prov["matrix_source"]="published dataset/weather"
        prov["matrix_hashes"] = {f.name:sha(f) for f in inputs.glob("*.npy")}
    argv += ["--root_path",str(inputs),"--num_workers","0","--checkpoints",str(out/"ckpt")]
    if a.model == "OLinear":
        argv += ["--copy_file","0"]
    os.chdir(out)
    sys.path.insert(0, str(native))
    sys.argv = argv
    if a.model == "OLinear":
        from experiments.exp_forecast import Exp_Forecast as Experiment
    else:
        from exp.exp_main import Exp_Main as Experiment

    native_train = Experiment.train
    def train(exp, setting):
        config_file = out / "resolved_configs/native.json"
        if a.memory_profile:
            from copy import deepcopy
            model = deepcopy(exp.model).to("meta").train()
            tensors = {}
            def saved(t):
                storage = t.untyped_storage()
                tensors[storage._cdata] = storage.nbytes()
                return t
            with torch.autograd.graph.saved_tensors_hooks(saved,lambda t:t):
                result = model(torch.empty(exp.args.batch_size,exp.args.seq_len,exp.args.enc_in,device="meta"))
            available,total = torch.cuda.mem_get_info()
            write(out/"memory_preflight.json",dict(saved_storages_bytes=sum(tensors.values()),gpu_free_bytes=available,
                device_total_bytes=total,native_config=vars(exp.args),model=exp.args.model,source=prov))
            raise Trained
        if a.export or a.verify:
            old = json.loads((out/"provenance.json").read_text())
            for key in ["data_sha256","backbone_commit","upstream_argv","matrix_hashes"]:
                assert old.get(key) == prov.get(key), key
            assert sha(config_file) == old["native_config_id"]
            parts=PureWindowsPath(old["checkpoint"]).parts
            local_checkpoint=out.joinpath(*parts[parts.index("ckpt"):])
            assert sha(local_checkpoint) == old["checkpoint_hash"]
            old=dict(old,checkpoint=str(local_checkpoint),data_path=str(data))
            exp.model.load_state_dict(torch.load(local_checkpoint, map_location=exp.device, weights_only=True))
            if a.verify:
                from verify import verify
                verify(exp,old,out)
            else:
                from cache import export
                export(exp, old, out)
            raise Trained
        if (out/"provenance.json").exists():
            raise RuntimeError("Completed checkpoint already exists; use --export")
        write(config_file, vars(exp.args))
        prov["native_config_id"] = sha(config_file)
        get_data, vali = exp._get_data, exp.vali
        exp._get_data = lambda flag, **kw: (None,None) if flag=="test" else get_data(flag, **kw)
        def protected_vali(dataset, loader, criterion):
            if dataset is None:
                # Native evaluation loader consumes one CPU base_seed, even without shuffle.
                torch.empty((),dtype=torch.int64).random_()
                return float("nan")
            return vali(dataset,loader,criterion)
        exp.vali = protected_vali
        if a.model == "OLinear":
            # forward ignores decoder arguments. Strip the upstream batch_y at the call boundary.
            exp.model.register_forward_pre_hook(lambda module, args: (args[0],))
        start = time.perf_counter()
        native_train(exp,setting)
        path = out/"ckpt"/setting/"checkpoint.pth"
        prov.update(checkpoint=str(path),checkpoint_hash=sha(path),native_train_seconds=time.perf_counter()-start,
                    effective_argv=argv)
        write(out/"provenance.json",prov)
        raise Trained
    Experiment.train = train
    try:
        runpy.run_path(str(native/argv[0]),run_name="__main__")
    except Trained:
        pass

if __name__ == "__main__":
    main()
