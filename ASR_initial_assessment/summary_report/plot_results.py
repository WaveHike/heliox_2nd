"""Render figures from the audited CSV tables. Run with matplotlib and pandas."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent
figs = folder / "figures"
figs.mkdir(exist_ok=True)
m = pd.read_csv(folder/"model_metrics.csv").set_index("model_id")
g = pd.read_csv(folder/"group_metrics.csv")
names = list(m.model_name)
colors = ["#176574","#c16728","#645596","#6d832e"]
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"white","axes.axisbelow":True,"svg.fonttype":"none"})


def save(fig, stem):
    fig.savefig(figs/(stem+".png"),dpi=175,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def bars(fields,labels,stem,restricted=()):
    fig, axes=plt.subplots(1,len(fields),figsize=(3.0*len(fields)+2.3,7.8),sharey=True,layout="constrained")
    y=np.arange(len(m))
    for ax,k,title in zip(axes,fields,labels):
        for j,(_,r) in enumerate(m.iterrows()):
            limited=k in restricted and not r.comparable
            ax.barh(j,r[k],height=.60,color="#e4e6e6" if limited else colors[0],edgecolor="#676767" if limited else "none",hatch="///" if limited else None)
        ax.set(xlabel=title,yticks=y,yticklabels=names)
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    if restricted:
        fig.suptitle("System measurements   |   Hatched bars: external GPU process, diagnostic only",fontsize=12)
    save(fig,stem)


bars(["overall_cer","macro_depth_cer","worst_depth_cer","std_depth_cer"],
     ["Overall CER (%)","Macro-depth CER (%)","Worst-depth CER (%)","Depth SD (pp)"],"accuracy")
bars(["rtf","mean_latency","p95_s","peak_gpu_memory","parameter_count"],
     ["RTF (s/s)","Mean latency (s)","P95 latency (s)","Observed peak (MiB)","Parameters (count)"],
     "systems",{"rtf","mean_latency","p95_s","peak_gpu_memory"})

def by(key,field,metric):
    return g[g.grouping.eq(key)].pivot(index="model_id",columns=field,values=metric).reindex(m.index)

depth=by("depth","depth","cer")
# Repeat the x/y scale in each small multiple. Depth distances retain their unit.
fig, axes=plt.subplots(2,2,figsize=(13,8.5),sharey=True,layout="constrained")
for ax,start in zip(axes.flat,range(0,len(m),4)):
    for j,(key,r) in enumerate(depth.iloc[start:start+4].iterrows()):
        ax.plot(r.index,r.values,label=m.loc[key,"model_name"],color=colors[j],marker=["o","s","^","D"][j],ms=4)
    ax.axhline(100,ls=":",color="gray",lw=1)
    ax.set(xticks=depth.columns,xlabel="Depth (m)",ylabel="CER (%)",ylim=(0,depth.max().max()*1.06))
    ax.grid(alpha=.15)
    ax.legend(loc="upper left",fontsize=8)
save(fig,"depth_curves")

fig,ax=plt.subplots(figsize=(10,7.6),layout="constrained")
offset=np.zeros(len(m))
for k,c in zip(("substitutions","deletions","insertions"),colors):
    v=m[k].to_numpy()/m.ref_chars.to_numpy()*100
    ax.barh(names,v,left=offset,color=c,label=k.title(),height=.65)
    offset+=v
ax.invert_yaxis()
ax.set_xlabel("Edits per 100 reference characters")
ax.grid(axis="x",alpha=.2)
ax.legend(loc="upper right")
save(fig,"errors")

fig,axes=plt.subplots(4,4,figsize=(15,10),sharex=True,sharey=True,layout="constrained")
for ax,(key,r) in zip(axes.flat,m.iterrows()):
    d=g[g.grouping.eq("depth") & g.model_id.eq(key)].sort_values("depth")
    for k,c in zip(("substitutions","deletions","insertions"),colors):
        ax.plot(d.depth,100*d[k]/d.ref_chars,color=c,marker=".",label=k.title())
    ax.set_title(r.model_name,fontsize=9)
    ax.set_xticks(d.depth)
    ax.tick_params(axis="x",labelsize=7,rotation=35)
    ax.grid(alpha=.2)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="outside upper center",ncol=3)
fig.supxlabel("Depth (m)")
fig.supylabel("Edits per 100 reference characters")
save(fig,"depth_errors")

fig,axes=plt.subplots(1,2,figsize=(11,8.5),sharey=True,layout="constrained",gridspec_kw={"width_ratios":[2,4]})
tables=[by("text_type","sentence_type","cer"),by("speaker_id","speaker_id","cer")]
top=max(float(t.max().max()) for t in tables)
for ax,t in zip(axes,tables):
    im=ax.imshow(t.to_numpy(),cmap="viridis",aspect="auto",vmin=0,vmax=top)
    ax.set(xticks=range(len(t.columns)),xticklabels=t.columns,yticks=range(len(m)),yticklabels=names)
    for iy,row in enumerate(t.to_numpy()):
        for ix,v in enumerate(row):
            ax.text(ix,iy,f"{v:.1f}",ha="center",va="center",color="black" if v/top>.57 else "white",fontsize=8)
fig.colorbar(im,ax=axes,label="CER (%)",shrink=.85)
save(fig,"text_speakers")

fig,(ax,keyax)=plt.subplots(1,2,figsize=(12,7),layout="constrained",gridspec_kw={"width_ratios":[2.2,1]})
for i,(_,r) in enumerate(m.iterrows(),1):
    c=colors[0] if r.comparable else "#9b5832"
    ax.scatter(r.mean_latency,r.overall_cer,s=r.peak_gpu_memory*.15,linewidths=1.3,
               edgecolors=c,facecolors=c if r.comparable else "none",alpha=.55)
    # Keep numeric labels apart for nearly overlapping observations.
    shifts={4:(6,-9),5:(6,5),6:(5,7),7:(6,8),11:(8,-10),12:(6,8),9:(6,10)}
    ax.annotate(str(i),(r.mean_latency,r.overall_cer),xytext=shifts.get(i,(6,4)),textcoords="offset points",fontsize=8)
    keyax.text(.02,1-i/(len(m)+2),f"{i:02d}   {r.model_name}",transform=keyax.transAxes)
ax.set(xscale="log",xlabel="Mean latency (s, logarithmic scale)",ylabel="Overall CER (%)")
ax.grid(alpha=.18)
ax.set_title("Bubble area proportional to observed peak GPU memory")
keyax.axis("off")
ax.legend(handles=[Line2D([],[],marker="o",ls="",color=colors[0],label="Eligible"),
                   Line2D([],[],marker="o",ls="",color="#9b5832",markerfacecolor="none",label="Diagnostic only")],loc="upper right")
save(fig,"tradeoff")
