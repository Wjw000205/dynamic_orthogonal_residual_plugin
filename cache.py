"""Origin-addressed cache. Only one copy of the standardized timeline is stored."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from native import sha, write


def split_audit(start, stop, test_stop, h):
    n = stop - start
    edges = [start, start+n//2, start+3*n//4, stop, test_stop]
    result = {}
    for name, a, b, minimum in zip(("fit","geom","select","test"), edges, edges[1:], (128,64,64,1)):
        count = max(0, b-a-h+1)
        result[name] = dict(start=a, stop=b, raw_length=b-a, windows=count,
                            nonoverlap_blocks=(b-a)//h, low_effective_support=(b-a)//h < 20,
                            passed=count>=minimum)
    return result


class FrozenNative(nn.Module):
    """The three Phase A models' predict paths consume only x."""
    def __init__(self, backbone, h, indices, plugin=None):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.h, self.indices, self.plugin = h, tuple(indices), plugin

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            full = self.backbone(x)
            base = full[:, -self.h:, self.indices]
        return base if self.plugin is None else self.plugin(x, base, target_indices=self.indices)


@torch.inference_mode()
def export(exp, prov, out):
    cfg = exp.args
    df = pd.read_csv(prov["data_path"])
    times = pd.to_datetime(df.date)
    assert times.is_monotonic_increasing
    train, _ = exp._get_data(flag="train")
    valid, _ = exp._get_data(flag="valid" if cfg.model=="OLinear" else "val")
    test, loader = exp._get_data(flag="test")
    l,h = cfg.seq_len,cfg.pred_len
    columns = list(df.columns[1:]) if cfg.features!="S" else [cfg.target]
    targets = [cfg.target] if cfg.features in ("S","MS") else columns
    indices = [columns.index(c) for c in targets]
    series = train.scaler.transform(df[columns].values).astype("float32")
    start = len(train.data_x)
    stop = start + len(valid.data_x)-l
    end = stop + len(test.data_x)-l
    assert times.iloc[start-l:end].is_unique
    audits = split_audit(start,stop,end,h)
    tag = out/"cache"
    tag.mkdir(exist_ok=True)
    np.save(tag/"series.npy",series)
    stamps = np.concatenate([train.data_stamp,valid.data_stamp[l:],test.data_stamp[l:]])
    np.save(tag/"calendar.npy",stamps.astype("float32"))
    np.save(tag/"timestamps.npy",times.to_numpy(dtype="datetime64[ns]"))
    model = FrozenNative(exp.model,h,indices).to(exp.device).eval()
    err = 0.
    for name, audit in audits.items():
        ds = test if name=="test" else valid
        offset = stop if name=="test" else start
        np.testing.assert_array_equal(ds.data_x.astype("float32"),series[offset-l:offset-l+len(ds.data_x)])
        origins = np.arange(audit["start"],audit["stop"]-h+1,dtype=np.int64)
        if name=="test" and loader.drop_last:
            origins = origins[:len(origins)//loader.batch_size*loader.batch_size]
        audit.update(used=len(origins), first_time=str(times[audit["start"]]),last_time=str(times[audit["stop"]-1]))
        np.save(tag/(name+"_origins.npy"),origins)
        pred = np.lib.format.open_memmap(tag/(name+".npy"),mode="w+",dtype="float32",shape=(len(origins),h,len(indices)))
        for pos in range(0,len(origins),loader.batch_size):
            ix = origins[pos:pos+loader.batch_size]
            x = torch.from_numpy(series[ix[:,None]+np.arange(-l,0)]).to(exp.device)
            native_x, native_y, _, _ = ds[int(ix[0])-offset]
            np.testing.assert_array_equal(native_x.astype("float32"),x[0].cpu().numpy())
            np.testing.assert_array_equal(native_y[-h:].astype("float32"),series[ix[0]:ix[0]+h])
            y = model(x)
            if pos==0:
                expected = exp.model(x)[:,-h:,indices]
                torch.testing.assert_close(y,expected)
                err = max(err,(y-expected).abs().max().item())
            pred[pos:pos+len(ix)] = y.cpu().numpy()
        pred.flush()
    write(out/"split_audit.json",audits)
    write(tag/"manifest.json",dict(**prov,columns=columns,targets=targets,target_indices=indices,
          scaler_mean=train.scaler.mean_.tolist(),scaler_scale=train.scaler.scale_.tolist(),
          scale="native standardized", parity_max_abs=err,splits=audits,
          duplicate_training_timestamps=int(times.iloc[:start].duplicated().sum()),
          files={p.name:sha(p) for p in tag.glob("*.npy")}))


class Windows(torch.utils.data.Dataset):
    def __init__(self, folder, split):
        folder = Path(folder)
        self.meta = json.loads((folder/"manifest.json").read_text())
        self.series = np.load(folder/"series.npy",mmap_mode="r")
        self.base = np.load(folder/(split+".npy"),mmap_mode="r")
        self.origins = np.load(folder/(split+"_origins.npy"))
        a = self.meta["splits"][split]
        assert np.array_equal(self.origins,np.arange(a["start"],a["start"]+a["used"]))
        assert len(self.base)==len(self.origins)
        assert np.all(self.origins+self.meta["H"]<=a["stop"])

    def __len__(self):
        return len(self.origins)

    def __getitem__(self,i):
        o = self.origins[i]
        return (self.series[o-self.meta["L"]:o].copy(),self.base[i].copy(),
                self.series[o:o+self.meta["H"],self.meta["target_indices"]].copy(),o)
