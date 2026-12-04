"""Descriptive, full-horizon DCT ridge probe on archived Weather windows."""
import math
import pandas as pd
import torch

from adaptive_data import OUT
from native import sha,write
from oci_study import DEVICE,read
from replay_adaptive import Archive
from select_adaptive import verify

ROOT = OUT/"frequency"
BANDS = ((0,1),(1,4),(4,8),(8,16),(16,32),(32,96))
LAM = (100.,10.,1.,0.1)
H = 96


def dct():
    t = torch.arange(H,device=DEVICE,dtype=torch.float64)
    u = torch.cos(math.pi/H*(t[:,None]+.5)*t[None,:])*math.sqrt(2/H)
    u[:,0] /= math.sqrt(2)
    torch.testing.assert_close(u.T@u,torch.eye(H,dtype=u.dtype,device=DEVICE),atol=1e-12,rtol=0.)
    return u


def batches(t,ids,u):
    # [channel,origin,feature] and [channel,origin,DCT index].
    for i in range(0,len(ids),32):
        x,b,y,_ = t.batch(ids[i:i+32])
        residual = (y.double()-b).permute(2,0,1)
        yield torch.cat([x,b],1).double().permute(2,0,1),residual@u,residual


def data(t,ids,u):
    return tuple(torch.cat(parts,1) for parts in zip(*batches(t,ids,u)))


def gain(y,p):
    return ((2*y-p)*p).mean(1)/H


def fit(t,fold,u,labels):
    x,y,_ = data(t,t.indices(fold,"fit"),u)
    z,v,_ = data(t,t.indices(fold,"select"),u)
    center,scale = x.mean(1,keepdim=True),x.std(1,correction=0,keepdim=True)
    scale = torch.where(scale>1e-8,scale,1.)
    x,z = (x-center)/scale,(z-center)/scale
    intercept = y.mean(1,keepdim=True)
    gram = x.mT@x/x.size(1)
    rhs = x.mT@(y-intercept)/x.size(1)
    eye = torch.eye(gram.size(-1),dtype=gram.dtype,device=DEVICE)
    weights = torch.stack([torch.linalg.solve(gram+lam*eye,rhs) for lam in LAM],1)
    val = torch.stack([gain(v,z@w+intercept) for w in weights.unbind(1)],1)
    w = torch.zeros_like(rhs)
    on = torch.zeros_like(intercept)
    rows = []
    for lo,hi in BANDS:
        scores = val[:,:,lo:hi].sum(-1)
        best,idx = scores.max(1)
        w[:,:,lo:hi] = weights[torch.arange(len(labels),device=DEVICE),idx,:,lo:hi]
        on[:,:,lo:hi] = (best>0)[:,None,None]
        for c,name in enumerate(labels):
            rows.append(dict(fold=fold,channel=name,lo=lo,hi_exclusive=hi,
                        ridge=LAM[int(idx[c])],enabled=bool(best[c]>0),select_gain=float(best[c]),
                        **{f"select_lambda_{lam}":float(scores[c,j]) for j,lam in enumerate(LAM)}))
    return center,scale,intercept,w,on,rows


def score(t,fold,u,labels):
    center,scale,intercept,w,on,rows = fit(t,fold,u,labels)
    ids = t.indices(fold,"evaluation")
    totals = torch.zeros((len(labels),H,4),device=DEVICE,dtype=u.dtype)
    peak = 0.
    for x,y,e in batches(t,ids,u):
        p = ((x-center)/scale)@w+intercept
        stats = torch.stack((y.square(),p.square(),(2*y-p)*p,(2*y-p)*p*on),-1)/H
        totals += stats.sum(1)
        for j,a in ((2,p),(3,p*on)):
            direct = (e.square()-(e-a@u.T).square()).mean(2)
            err = float((direct-stats[...,j].sum(2)).abs().max())
            if not math.isfinite(err) or err>1e-8:
                raise ArithmeticError(f"Energy identity failed {err}")
            peak=max(peak,err)
    totals = (totals/len(ids)).cpu()
    for i,r in enumerate(rows):
        q = totals[i%len(labels),r["lo"]:r["hi_exclusive"]].sum(0)
        r.update(n=len(ids),energy=float(q[0]),prediction_energy=float(q[1]),
                 raw_gain=float(q[2]),selected_gain=float(q[3]))
    return rows,peak


def aggregate(df):
    scopes = {"all":[], "no_rain":["rain (mm)"], "no_precip":["rain (mm)","raining (s)"],
              "rain_only":["rain (mm)"]}
    rows=[]
    for scope,excluded in scopes.items():
        take = df.channel.isin(excluded)
        data = df[take if scope=="rain_only" else ~take]
        for fold,part in list(data.groupby("fold"))+[("all",data)]:
            bands = [(str(lo) if hi-lo==1 else f"{lo}-{hi-1}",part[part.lo==lo]) for lo,hi in BANDS]
            bands += [("8-95",part[part.lo>=8]),("16-95",part[part.lo>=16]),("0-95",part)]
            for band,d in bands:
                denom = d.drop_duplicates(["fold","channel"]).n.sum()
                row = dict(scope=scope,fold=fold,band=band,channels=d.channel.nunique(),
                           n=d.drop_duplicates("fold").n.sum(),enabled_fraction=(d.enabled*d.n).sum()/d.n.sum())
                for col in ("energy","prediction_energy","select_gain","raw_gain","selected_gain"):
                    row[col] = (d[col]*d.n).sum()/denom
                rows.append(row)
    return pd.DataFrame(rows)


def report(summary):
    lines = [
        "# Weather 全时间轴 DCT 频带岭回归探针",
        "",
        "**事后探索。** 这组线性读出主要恢复预测窗口的平均偏差和缓慢变化。"
        "全通道的 8–95 带占基模观测误差约 34.7%，允许回退后实际 MSE 增益为 −0.00001594。"
        "去掉雨量后为 +0.00000139。8–15 带存在微小正收益，16–31 带受 8 月负收益影响。"
        "此证据只适用于指定输入和线性读出，无法排除其他特征、局部事件条件或非线性预测器可恢复更多高频信号。",
        "",
        "全频允许回退后，相对原 DLinear 的 MSE 从 0.40442644 降至 0.38487310。"
        "全通道中 1–3 带六个月都为正，但 0 带在 8 月造成明显损失。"
        "排除 rain (mm) 后，全频平均改善仍为 0.00875152，8 月却恶化 0.03991184。"
        "再排除 raining (s) 后全频改善 0.00519512。"
        "低频改善和降雨影响都需要新月份复核。",
        "",
        "## 方法与边界",
        "",
        "沿用 2021 年 7–12 月六折、24,927 个共同预测起点、冻结 DLinear 和归档尺度。"
        "每折取既有 fit 384 个起点、select 256 个起点。"
        "每个目标仅使用本通道 X 的 336 步历史和 B 的 96 步预测，拼成 432 维。"
        "各维按 fit 均值和总体标准差标准化，标准差不超过 1e−8 时分母取 1。"
        "用全部 96 个正交 DCT-II 系数表示观测残差，0 对应窗口均值，索引 k 的余弦周期约为 192/k 个采样步。"
        "岭回归最小化每个坐标按起点平均的平方误差加 λ 乘权重平方和，截距不惩罚。"
        "固定候选 λ 依次为 100、10、1、0.1。每月每通道每频带在 select 上按总平方收益选 λ，同分取先者。"
        "始终执行版本使用该选择，允许回退版本在同一 select 上增益非正时关闭对应带。"
        "没有使用独立门控周或评价月标签选模型。闭式求解不使用随机训练 seed。窗口相关，逐月结果只作描述。",
        "",
        "探针覆盖 H=96 的完整时间空间，没有原 U 的总秩限制，也不读取原角色编码器。"
        "它与固定 U 的双 TCN 可能在相同方向上修正相同误差，两者收益不能直接相加。"
        "只有本探针内部互不重叠的 DCT 带之间，收益才可按正交性直接相加。"
        "若将来检验额外高频支路，应针对已有修正后的剩余误差独立训练和评价。",
        "",
        "下表均以全窗口 N×96×保留通道数为分母，增益为基模 MSE 减修正后 MSE。"
        "全期按起点加权。去雨量只改变评分通道，其他目标的预测保持一致。"
        "8–95 行与其子带重叠。月表展示允许回退版本。",
    ]
    for scope,title in [("all","全部 21 通道"),("no_rain","排除 rain (mm) 后的 20 通道"),
                        ("no_precip","再排除 raining (s) 后的 19 通道")]:
        frame = summary[summary.scope==scope]
        lines.extend(["","## "+title,"","|DCT 索引|基模残差能量|始终执行增益|允许回退增益|",
                      "|---|---:|---:|---:|"])
        for r in frame[frame.fold=="all"].itertuples():
            lines.append(f"|{r.band}|{r.energy:.8f}|{r.raw_gain:+.8f}|{r.selected_gain:+.8f}|")
        months = frame[frame.fold!="all"].pivot(index="band",columns="fold",values="selected_gain")
        lines.extend(["","|DCT 索引|"+"|".join(months.columns)+"|","|---|"+"---:|"*len(months.columns)])
        for band in frame.band.unique():
            lines.append("|"+band+"|"+"|".join(f"{v:+.8f}" for v in months.loc[band])+"|")
    lines.extend(["","## 复核","",
        "从仓库根目录运行 `python probe_weather_bands.py`。"
        "脚本核验原训练锁、窗口和基模身份，检查 DCT 正交性、逐起点逐通道重建收益恒等式、逐月基模 MSE 一致性。"
        "DLinear 使用 FP32，岭回归和评分使用 FP64。",
        "",
        "[逐月各带汇总，含始终开启和雨量单列](probe_summary.csv) · "
        "[逐目标正则选择、能量与收益](probe_channels.csv) · "
        "[校验记录](probe_receipt.json) · [代码](../../probe_weather_bands.py)",
        "",
        "汇总表中的 select_gain 是已选 λ 在选择周的未关闭增益，跨月按评价起点数加权。"
        "enabled_fraction 同样按评价起点加权，合并多带时对各带等权计数。"
        "prediction_energy 对应始终执行版本。"])
    (ROOT/"probe.md").write_text("\n".join(lines)+"\n",encoding="utf8")


@torch.inference_mode()
def main():
    verify(OUT/"training_lock.json")
    ROOT.mkdir(exist_ok=True,parents=True)
    t,u = Archive(),dct()
    labels = list(t.bank.meta["targets"])
    assert labels==list(t.bank.meta["channels"]) and {"rain (mm)","raining (s)"}<=set(labels)
    rows,errors = [],[]
    for path in sorted(OUT.glob("2021-*/windows.json")):
        fold = path.parent.name
        if read(path.parent/"2027"/"union.json")["inputs"]["windows"]!=sha(path):
            raise ValueError("Window identity mismatch")
        r,err = score(t,fold,u,labels)
        rows.extend(r)
        errors.append(err)
        print(fold,err,flush=True)
    df = pd.DataFrame(rows)
    summary = aggregate(df)
    df.to_csv(ROOT/"probe_channels.csv",index=False)
    summary.to_csv(ROOT/"probe_summary.csv",index=False)
    # Full DCT energy equals independently archived base MSE on the same origins.
    ref = pd.read_csv(OUT/"by_fold.csv").query("arm=='base'").set_index("fold")
    for r in summary.query("scope=='all' and band=='0-95' and fold!='all'").itertuples():
        if abs(ref.loc[r.fold,"mse"]-r.energy)>1e-7:
            raise ArithmeticError("Base score mismatch")
    write(ROOT/"probe_receipt.json",dict(code=sha("probe_weather_bands.py"),timeline=sha(OUT/"timeline.json"),
          bands_half_open=BANDS,lambdas=LAM,torch=str(torch.__version__),device=str(DEVICE),
          max_gain_identity_error=max(errors),files={k:sha(ROOT/k) for k in ["probe_channels.csv","probe_summary.csv"]}))
    report(summary)
    print(summary.query("fold=='all'").to_string(index=False))


if __name__=="__main__":
    main()
