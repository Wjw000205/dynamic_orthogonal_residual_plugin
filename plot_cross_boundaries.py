"""Native SVG histograms of pre-evaluation interior DCT cuts. Each bar is an exact index."""
import pandas as pd
from cross_geometry import ALL
from cross_study import ROOT

def main():
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="618" viewBox="0 0 1160 618">',
         '<title>Frequency of selected DCT boundaries across calibration fits</title>',
         '<rect width="1160" height="618" fill="white"/>',
         '<g font-family="Segoe UI,Arial,sans-serif" fill="#19344a">']
    def label(x,y,s,size=15,bold=False,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{s}</text>')
    def line(x,y,xx,yy,color,dash="none"):
        out.append(f'<path d="M{x} {y} L{xx} {yy}" stroke="{color}" stroke-dasharray="{dash}"/>')
    label(22,37,"Where the seven-group calibration places its boundaries",24,True)
    label(22,65,"Each bar shows the share of fits that cut before that DCT column. Dashed lines mark the original interior cuts.",16)
    for x,s in [(230,"Low band  /  3 cuts"),(560,"High band  /  2 cuts")]:
        label(x,105,s,18,True)
    for row,task in enumerate(ALL):
        df=pd.read_csv(ROOT/"cuts"/task/"boundaries.csv")
        y=204+row*84
        name=task.replace("_96","").replace("_"," / ").replace("weather","Weather")
        label(22,y-32,name,16,True)
        label(22,y-11,str(len(df)//2)+" paired fits",13)
        for band,left,right,x,w,ref,color,labels in [
                ("low",1,7,230,276,[1,2,3],"#087d77",range(1,8)),
                ("high",9,95,560,560,[16,32],"#356da6",[9,16,24,32,48,64,80,95])]:
            s=df[df.band==band].edges
            counts=pd.Series([int(i) for v in s for i in v.split()[1:-1]]).value_counts()/len(s)
            dx=w/(right-left+1)
            line(x,y,x+w,y,"#8394a0")
            line(x,y-32,x+w,y-32,"#dbe4ea")
            label(x-7,y-58,"100%",10,anchor="end")
            for i,f in counts.items():
                out.append(f'<rect x="{x+(i-left+.08)*dx}" y="{y-f*64}" width="{dx*.84}" height="{f*64}" fill="{color}"/>')
            for i in ref:
                xx=x+(i-left+.5)*dx
                line(xx,y-70,xx,y,"#bb5615","4 3")
            if row==len(ALL)-1:
                for i in labels:
                    label(x+(i-left+.5)*dx,y+20,i,13,anchor="middle")
    label(22,597,"The split before column 8 stays fixed. Fits share observations. Boundary frequency measures selection, not forecast benefit.",15)
    out.append("</g></svg>")
    (ROOT/"boundaries.svg").write_bytes("\n".join(out).encode())


if __name__=="__main__":
    main()
