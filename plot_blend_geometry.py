"""Signed, additive band contributions from the archived forecasts."""
from pathlib import Path
import pandas as pd

OUT=Path("reports_blend/geometry_audit")


def main():
    data=pd.read_csv(OUT/"cases_periods.csv")
    rows=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="724" viewBox="0 0 1000 724">',
          '<title>ETTh1 分时段、分频段的实际预测收益</title>',
          '<rect width="1000" height="724" fill="white"/>',
          '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif" fill="#193047">']
    def label(x,y,text,size=16,anchor="start",bold=False,fill="#193047"):
        rows.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" font-weight="{700 if bold else 400}">{text}</text>')
    def rect(x,y,w,h,fill):
        rows.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}"/>')
    label(26,42,"ETTh1 的退步集中在前两个时段的低频和中频",25,bold=True)
    label(26,78,"表内为基模减去插件的 MSE 差 × 1,000。绿色表示误差下降，橙色表示误差上升。",16)
    label(26,121,"冻结基模",16,bold=True)
    label(160,121,"起点范围",16,bold=True)
    cols=["gain_0-7","gain_8-15","gain_16-31","gain_32-95","gain"]
    for j,s in enumerate(["DCT 0–7","8–15","16–31","32–95","合计"]):
        label(374+126*j,121,s,16,"middle",True)
    for i,model in enumerate(["DLinear","OLinear","PatchTST"]):
        part=data[data.task=="ETTh1_"+model+"_96"].sort_values("fold")
        for k,(_,r) in enumerate(part.iterrows()):
            y=134+i*172+k*39
            if k==0:
                label(26,y+23,model,18,bold=True)
            label(160,y+23,r["first"][5:10]+" 至 "+r["last"][5:10],14)
            for j,key in enumerate(cols):
                val=r[key]*1000
                end=(0,103,92) if val>=0 else (175,55,15)
                f=min(1.,(abs(val)/35.)**.63)
                rgb=tuple(round(246+(v-246)*f) for v in end)
                rect(314+j*126,y,120,35,"#%02x%02x%02x"%rgb)
                label(374+j*126,y+23,f"{val:+.2f}",16,"middle",j==4,"white" if f>.63 else "#162536")
    label(26,672,"每段 660 个起点，按 7 个目标和 3 个训练种子取平均。各频段在预测后分账，舍入后可能有尾差。",14)
    label(26,699,"2018 年。日期为预测起点范围。模型采用连续融合和跨时段专家重选。",14)
    rows.append("</g></svg>")
    (OUT/"ett_bands.svg").write_bytes("\n".join(rows).encode("utf-8"))


if __name__=="__main__":
    main()
