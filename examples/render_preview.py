"""Render a static README overview from the real mission telemetry.

Optional dependency: matplotlib. The browser dashboard itself needs only NumPy.
Usage after installation: python examples/render_preview.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d.art3d import Line3DCollection
from cubesat_adcs.mission import simulate

r = simulate()
s = r.summary()
bg, panel, grid, muted, text = "#0b111c", "#111b2b", "#25354b", "#91a5bd", "#e7edf5"
colors = ["#54cbd8", "#f4a66a", "#aa91f0", "#e3d579"]
plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":text, "axes.labelcolor":muted,
                     "xtick.color":muted,"ytick.color":muted,"font.size":10})

fig = plt.figure(figsize=(14, 8), facecolor=bg, dpi=120)
fig.text(.035,.948,"CubeSat ADCS",fontsize=24,fontweight="bold")
fig.text(.035,.912,"3U attitude control  /  Mission telemetry",color=muted,fontsize=11)
fig.text(.962,.948,"●  MISSION COMPLETE" if s["mission_complete"] else "MISSION INCOMPLETE",
         color="#a4e3b4",ha="right",fontsize=10)
metrics = [("STABILIZATION",f'{s["stabilization_s"]:.2f} s'),
           ("FINAL ATTITUDE ERROR",f'{s["final_error_deg"]:.6f}°'),
           ("PEAK UNIT NORM ERROR",f'{s["max_unit_norm_error"]:.2e}'),
           ("MISSION DURATION",f'{s["duration_s"]:.1f} s')]
for i,(label,value) in enumerate(metrics):
    ax=fig.add_axes([.035+i*.235,.785,.222,.102],facecolor=panel)
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_color(grid)
    ax.text(.05,.70,label,transform=ax.transAxes,color=muted,fontsize=9)
    ax.text(.05,.22,value,transform=ax.transAxes,fontsize=19,fontweight="bold")

# Left: three-dimensional unit sphere and time-coloured camera trajectory.
left=fig.add_axes([.035,.10,.50,.66],facecolor=panel)
left.set_xticks([]);left.set_yticks([])
for spine in left.spines.values():spine.set_color(grid)
left.text(.04,.95,"Camera boresight trajectory",transform=left.transAxes,fontsize=13,fontweight="bold")
left.text(.04,.90,"Actual pointing direction on a unit sphere",transform=left.transAxes,color=muted,fontsize=9)

ax=fig.add_axes([.043,.18,.48,.51],projection="3d",facecolor=panel)
ax.set_box_aspect((1,1,1),zoom=1.35);ax.view_init(elev=18,azim=35);ax.set_axis_off()
ax.set(xlim=(-1.12,1.12),ylim=(-1.12,1.12),zlim=(-1.12,1.12))
theta=np.linspace(0,2*np.pi,141)
for phi in np.deg2rad([-60,-30,0,30,60]):
    ax.plot(np.cos(phi)*np.cos(theta),np.cos(phi)*np.sin(theta),
            np.ones(theta.shape)*np.sin(phi),color=grid,linewidth=.7,alpha=.8)
for lon in np.deg2rad([0,45,90,135]):
    ax.plot(np.cos(theta)*np.cos(lon),np.cos(theta)*np.sin(lon),np.sin(theta),
            color=grid,linewidth=.7,alpha=.8)
for v,label in [(np.array([1.13,0,0]),"X"),(np.array([0,1.13,0]),"Y"),(np.array([0,0,1.13]),"Z")]:
    ax.plot([0,v[0]],[0,v[1]],[0,v[2]],color=muted,alpha=.45,linestyle="--",linewidth=.65)
    if label == "Y":
        ax.text(*v,label,color=muted)
p=r.boresight
ref=r.reference_boresight
ax.plot(*ref.T,color="#bdcbe0",linestyle="--",alpha=.7,linewidth=1)
segments=np.stack([p[:-1],p[1:]],axis=1)
lc=Line3DCollection(segments,cmap="viridis",linewidth=2.2);lc.set_array(r.time[1:]);lc.set_clim(0,r.time[-1])
ax.add_collection3d(lc)
if r.waypoint_times:
    names=["Earth lock (+Z)","Deep space (+X)","Earth obs.","Ground ref."]
    for t,name in zip(r.waypoint_times,names):
        v=ref[np.argmin(abs(r.time-t))]
        ax.scatter(*v,marker="D",s=27,facecolors=panel,edgecolors="white",depthshade=False)
        ax.text(*v*1.10,name,fontsize=8,color=text)
cax=fig.add_axes([.13,.14,.30,.012])
cb=fig.colorbar(lc,cax=cax,orientation="horizontal");cb.set_ticks([0,r.time[-1]],labels=["Launch","End"])
cb.outline.set_visible(False);cb.ax.tick_params(length=0,pad=4,labelsize=9)

for k,(data,title,labels,unit) in enumerate([(np.degrees(r.state[:,4:7]),"Body angular velocity",["ωx","ωy","ωz"],"deg/s"),(r.state[:,:4],"Quaternion state",["w","x","y","z"],"unitless")]):
    y=.455-k*.355
    outer=fig.add_axes([.55,y,.417,.305],facecolor=panel)
    outer.set_xticks([]);outer.set_yticks([])
    for spine in outer.spines.values():spine.set_color(grid)
    outer.text(.045,.91,title,fontsize=12,fontweight="bold",transform=outer.transAxes)
    outer.text(.95,.91,unit,fontsize=9,color=muted,ha="right",transform=outer.transAxes)
    for i,label in enumerate(labels):
        outer.text(.045+i*.13,.80,"━ "+label,color=colors[i],fontsize=10,transform=outer.transAxes)
    chart=fig.add_axes([.59,y+.045,.353,.185],facecolor=panel)
    chart.grid(color=grid,linewidth=.6)
    if r.slew_start is not None:
        chart.axvspan(r.slew_start,r.time[-1],color="#47aeb9",alpha=.09)
        chart.axvline(r.slew_start,color="#5397a9",linestyle="--",lw=.8)
    for i in range(data.shape[1]):chart.plot(r.time,data[:,i],color=colors[i],lw=1.5)
    chart.set_xlim(0,r.time[-1]);chart.tick_params(length=0,labelsize=8)
    for spine in chart.spines.values():spine.set_visible(False)
    chart.set_xticks([0,50,100,150,r.time[-1]],labels=["0 s","50 s","100 s","150 s",f"{r.time[-1]:.0f} s"])
    if k==1:chart.set_ylim(-1.05,1.05)
fig.text(.035,.064,"3U  ·  5.0 kg  ·  illustrative reaction-wheel limits",fontsize=10,color=muted)
fig.text(.965,.064,"Educational model  ·  fixed inertial frame  ·  no orbital propagation",ha="right",fontsize=10,color=muted)
output=Path(__file__).resolve().parents[1]/"docs"/"dashboard.png"
output.parent.mkdir(exist_ok=True)
fig.savefig(output,facecolor=bg)
print(output)
