"""First origin in each executed state, all three systems on the same page."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

OUT=Path("reports_v05")
STYLES={"REF_ORIGINAL":("#888888",":"),"FULL_MATCHED":("#B64342","--"),"SPACE_MATCHED":("#0F4D92","-")}


def main():
    samples=json.loads((OUT/"figure_samples.json").read_text())
    grouped={}
    for sample in samples:
        key=sample["decoder"],sample["seed"],sample["state"],sample["origin"]
        grouped.setdefault(key,{})[sample["group"]]=sample
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "font.size":11,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    dest=OUT/"figures"
    dest.mkdir(exist_ok=True)
    with PdfPages(dest/"all_executed_states.pdf") as pdf:
        for i,((decoder,seed,state,origin),systems) in enumerate(sorted(grouped.items(),key=lambda x:(x[0][1],x[0][0]!="scalar",x[0][2]))):
            ref=systems["REF_ORIGINAL"]
            t=np.arange(1,len(ref["base"])+1)
            fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
            fig.subplots_adjust(left=.075,right=.98,bottom=.12,top=.83,hspace=.39,wspace=.29)
            fig.suptitle(f"{decoder.upper()}400   •   seed {seed}   •   state {state}   •   origin {origin}",fontsize=17,y=.97)
            fig.text(.5,.90,"First observed development origin in this executed state",ha="center",color="#555555")
            ax,forecast,total=axes[0]
            ax.plot(t,ref["residual"],color="#222222",label="Observed residual")
            ax.plot(t,ref["perp"],color="#42949E",ls="--",label="Uncovered residual")
            ax.set_title("Residual and complement")
            ax.legend(frameon=False,fontsize=9)
            forecast.plot(t,ref["base"],color="#42949E",ls="-.",label="Base")
            forecast.plot(t,np.array(ref["base"])+ref["residual"],color="#222222",lw=1,label="Observed target")
            forecast.set_title("Base and final forecasts")
            forecast.legend(frameon=False,fontsize=8)
            total.set_title("Sum of executed corrections")
            total.plot(t,np.array(ref["residual"])-ref["perp"],color="#222222",label="Joint projected residual")
            for k,axis in enumerate(axes[1]):
                axis.set_title(f"{('Local','Long','Cross')[k]} view   •   rank {ref['ranks'][k]}")
                axis.plot(t,ref["targets"][k],color="#222222",lw=2)
                axis.set_xlabel("Forecast step")
            for group,(color,ls) in STYLES.items():
                if group not in systems: continue
                item=systems[group]
                forecast.plot(t,item["prediction"],color=color,ls=ls)
                total.plot(t,np.sum(item["parts"],axis=0),color=color,ls=ls)
                for k,axis in enumerate(axes[1]):
                    axis.plot(t,item["parts"][k],color=color,ls=ls)
            for ax in axes.flat:
                ax.axhline(0,color="#CCCCCC",lw=.6,zorder=0)
                ax.set_xticks([1,4,8,12,16])
            handles=axes[1,0].lines[:1+len(systems)]
            fig.legend(handles,["Projected target",*systems],loc="lower center",ncol=4,frameon=False)
            pdf.savefig(fig)
            if i==0:
                fig.savefig(dest/"first_prespecified_origin.png",dpi=300)
            plt.close(fig)


if __name__=="__main__":
    main()
