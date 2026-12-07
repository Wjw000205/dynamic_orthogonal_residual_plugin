"""Render matched means and separate update and matching effects for all five tasks."""
import pandas as pd

from blend_data import ROOT,TASKS
from native import sha,write


def table(name):
    return pd.read_csv(ROOT/(name+".csv"))


def plot(st):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="510" viewBox="0 0 1090 510">',
         '<title>Effect of continuous blending and expert reassignment on forecast errors</title>',
         '<rect width="1090" height="510" fill="white"/>',
         '<g font-family="Segoe UI,Arial,sans-serif" fill="#193248">']
    def label(x,y,s,size=15,bold=False,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{s}</text>')
    def line(x,y,xx,yy,color,width=1):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{xx}" y2="{yy}" stroke="{color}" stroke-width="{width}"/>')
    label(24,36,"What changed when the same forecasts were blended or reassigned?",23,True)
    label(24,66,"MSE saved × 1,000. Positive values favor the change. Each row uses the same origins and fitted experts.",16)
    label(229,110,"Continuous blending",16,True)
    label(655,110,"Then change expert assignments",16,True)
    panels=[("blend_only","adaptive",225),("blend","blend_only",650)]
    sub=st[((st.arm=="blend_only")&(st.reference=="adaptive"))|((st.arm=="blend")&(st.reference=="blend_only"))]
    low=min(-1,sub.covered_lower.min()*1000)
    high=max(1,sub.covered_upper.max()*1000)
    span=max(abs(low),abs(high))
    tick=next(v for v in [.25,.5,1,2,3,4,5,6,8,10,15,20,30,50,100] if 3*v>=span)
    for a,b,left in panels:
        x=lambda val:left+190+val*58/tick
        for i in range(-3,4):
            line(x(i*tick),127,x(i*tick),428,"#516777" if not i else "#e0e7eb",1.3)
            label(x(i*tick),450,f"{i*tick:g}",13,anchor="middle")
        for k,task in enumerate(TASKS):
            y=162+58*k
            if left==225:
                label(24,y+5,task.replace("_96","").replace("_"," / ").replace("weather","Weather"),16)
            r=sub[(sub.task==task)&(sub.arm==a)&(sub.reference==b)].iloc[0]
            color="#037d72" if r.covered_mean>=0 else "#b44d25"
            line(x(r.covered_lower*1000),y,x(r.covered_upper*1000),y,color,4)
            px=x(r.covered_mean*1000)
            svg.append(f'<circle cx="{px}" cy="{y}" r="5" fill="{color}" stroke="white"/>')
            label(px,y-12,f"{1000*r.covered_mean:+.3f}",14,anchor="middle")
    label(24,489,"Points and paired 95% intervals cover continuous runs of at least 192 origins. Forecast seeds share the same observations.",14)
    svg.append("</g></svg>")
    (ROOT/"effects.svg").write_bytes("\n".join(svg).encode())


def main():
    st=table("stability").query("metric=='mse'")
    plot(st)
    extra=table("targeted/stability").query("metric=='mse'")
    seeds=table("targeted/by_seed")
    lines=["# 追加对照及逐 seed 结果","",
           "targeted 只复核原神经动作。old_live 和 old_constant 分别保留原选型并使用全在线或统一 0.75。"
           "fixed_only 和 fixed_targeted 在固定七组上重复只改融合和只复核神经动作。追加对照是在主实验部分结果可见后设计的。",""]
    def render(header,rows):
        for row in [header,["---"]*len(header),*rows]:
            lines.append("|"+"|".join(map(str,row))+"|")
        lines.append("")
    for task in TASKS:
        lines.extend(["## "+task,"","每格为 MSE / MAE。",""])
        render(["方案","2027","2028","2029"],[[name,*[f"{r.mse:.7f} / {r.mae:.7f}" for r in g.sort_values("seed").itertuples()]]
            for name,g in seeds[seeds.task==task].groupby("arm")])
        render(["候选","对照","MSE 改善","胜 seed","胜时段","剔除单段最差","稳定"],
               [[r.arm,r.reference,f"{r.gain:+.7f}",r.seed_wins,f"{r.fold_wins}/{r.folds}",f"{r.loo_min:+.7f}",
                 "是" if r.stable else "否"] for r in extra[extra.task==task].itertuples()])
    path=ROOT/"targeted/tables.md"
    path.write_bytes(("\n".join(lines)+"\n").encode())
    write(ROOT/"report_lock.json",dict(source=sha(__file__),files={p.as_posix():sha(p) for p in
          [path,ROOT/"effects.svg",ROOT/"summary_lock.json",ROOT/"targeted/summary_lock.json",ROOT/"diagnosis_lock.json"]}))


if __name__=="__main__":
    main()
