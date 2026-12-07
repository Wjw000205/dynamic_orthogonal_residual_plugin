"""Data-only SVG comparing group counts and paired errors; no parameter selection."""
import numpy as np
import pandas as pd

from k_data import ROOT,TASKS


def main():
    k=pd.read_csv(ROOT/"diagnosis_partitions.csv").query("arm=='adaptive'")
    s=pd.read_csv(ROOT/"stability.csv").query("arm=='adaptive' and metric=='mse' and reference in ['fixed','online']")
    rows=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="560" viewBox="0 0 1120 560">',
          '<title>Selected group counts and held-out comparisons</title>',
          '<rect width="1120" height="560" fill="white"/>',
          '<g font-family="Segoe UI,Arial,sans-serif" fill="#15344b">']
    def label(x,y,t,size=15,anchor="start",bold=False):
        rows.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{t}</text>')
    def line(x,y,xx,yy,color,width=1):
        rows.append(f'<line x1="{x}" y1="{y}" x2="{xx}" y2="{yy}" stroke="{color}" stroke-width="{width}"/>')
    def dot(x,y,color):
        rows.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" stroke="white"/>')
    label(28,39,"How many groups were selected, and did they help?",24,bold=True)
    label(28,70,"Same refitted experts, paired forecast origins. Positive values on the right favor the new adaptive policy.",16)
    label(220,115,"Number of groups",18,bold=True)
    label(605,115,"MSE saved per forecast × 1,000",18,bold=True)
    xmax=int(np.ceil(k.K.max()/10)*10)
    left=lambda x:220+x*310/xmax
    lo=min(-1,np.floor(s.covered_lower.min()*1000))
    hi=max(1,np.ceil(s.covered_upper.max()*1000))
    right=lambda x:605+430*(x-lo)/(hi-lo)
    for x in range(0,xmax+1,10):
        line(left(x),139,left(x),444,"#e4ebef")
        label(left(x),463,str(x),13,"middle")
    for x in range(int(lo),int(hi)+1,max(1,int((hi-lo)/8))):
        line(right(x),139,right(x),444,"#e4ebef")
        label(right(x),463,str(x),13,"middle")
    line(right(0),139,right(0),444,"#445d71",1.5)
    for i,t in enumerate(TASKS):
        y=171+60*i
        label(28,y+4,t.replace("_96","").replace("_"," / ").replace("weather","Weather"),16)
        a,b,c,d,e=k[k.task==t].K.quantile([0,.25,.5,.75,1])
        line(left(a),y,left(e),y,"#748b99",2)
        line(left(b),y,left(d),y,"#92aab8",12)
        dot(left(c),y,"#193f58")
        label(left(c),y-13,f"{c:g}",13,"middle")
        for ref,dy,color in [("fixed",-10,"#007e76"),("online",10,"#ad5124")]:
            row=s[(s.task==t)&(s.reference==ref)].iloc[0]
            line(right(row.covered_lower*1000),y+dy,right(row.covered_upper*1000),y+dy,color,3)
            dot(right(row.covered_mean*1000),y+dy,color)
    label(220,495,"Range, middle 50% and median",14)
    dot(611,491,"#007e76")
    label(623,495,"vs matched fixed groups",14)
    dot(836,491,"#ad5124")
    label(848,495,"vs previous dynamic model",14)
    label(28,534,"Intervals use paired 96-step blocks within continuous runs. Seeds share observations. Group counts include disabled groups.",14)
    rows.append("</g></svg>")
    (ROOT/"comparison.svg").write_bytes("\n".join(rows).encode())


if __name__=="__main__":
    main()
