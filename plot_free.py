"""Show the movable transition and paired uncertainty on the same task rows."""
import pandas as pd
from cross_geometry import ALL
from cross_study import ROOT


def main():
    d=ROOT/"free"
    ci=pd.read_csv(d/"paired.csv").query("fold=='all' and metric=='mse' and reference=='online_fixed_ridge'").set_index("task")
    gain=pd.read_csv(d/"stability.csv").query("reference=='online_fixed_ridge'").set_index("task")
    rows=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="540" viewBox="0 0 1120 540">',
          '<title>Learned DCT transition and gain over fixed boundaries</title>',
          '<rect width="1120" height="540" fill="white"/>',
          '<g font-family="Segoe UI,Arial,sans-serif" fill="#163348">']
    def label(x,y,s,size=15,anchor="start",bold=False):
        rows.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{s}</text>')
    def line(x,y,x2,y2,color,width=1,dash="none"):
        rows.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    def dot(x,y,color):
        rows.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{color}" stroke="white"/>')
    label(24,38,"The learned transition moves, but gains over fixed cuts are uncertain",25,bold=True)
    label(24,69,"Seven contiguous groups, all six interior boundaries selected on past calibration periods.",16)
    label(232,114,"First static DCT column",18,bold=True)
    label(633,114,"MSE saved vs fixed seven groups × 1,000",18,bold=True)
    left=lambda x:232+16*x
    right=lambda x:865+89*x
    for i in [0,4,8,12,16,20]:
        line(left(i),137,left(i),420,"#c35323" if i==8 else "#e6ebed",1.5,"5 4" if i==8 else "none")
        label(left(i),445,str(i),14,"middle")
    for i in [-2,-1,0,1,2]:
        line(right(i),137,right(i),420,"#536672" if i==0 else "#e6ebed")
        label(right(i),445,str(i),14,"middle")
    for i,t in enumerate(ALL):
        y=164+56*i
        label(24,y+5,t.replace("_96","").replace("_"," / ").replace("weather","Weather"),16)
        q=pd.read_csv(d/t/"boundaries.csv").cut4.quantile([.25,.5,.75]).to_numpy()
        line(left(q[0]),y,left(q[2]),y,"#72bdb1",9)
        dot(left(q[1]),y,"#005d57")
        label(left(q[1]),y-12,str(int(q[1])),14,"middle",True)
        r=ci.loc[t]
        line(right(1000*r.covered_lower),y,right(1000*r.covered_upper),y,"#6d98bd",4)
        dot(right(1000*r.covered_mean),y,"#144970")
        label(right(1000*r.covered_mean),y-12,f"{1000*r.covered_mean:+.3f}",14,"middle")
    label(232,474,"Median and middle 50%. Original split at 8.",14)
    label(633,474,"Covered mean and paired 95% interval. Positive favors free cuts.",14)
    label(24,515,"Intervals resample 96-step blocks within continuous runs. Weather covers 46,737 of 46,961 origins. ETTh1 covers all 2,640.",14)
    rows.append("</g></svg>")
    (d/"comparison.svg").write_bytes("\n".join(rows).encode())


if __name__=="__main__":
    main()
