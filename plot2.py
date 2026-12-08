import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob, os
for f in glob.glob(os.path.expanduser('~/.local/share/fonts/malgun*.ttf')):
    try: fm.fontManager.addfont(f)
    except Exception: pass
plt.rcParams['font.family']='Malgun Gothic'; plt.rcParams['axes.unicode_minus']=False
# 1) 주간 곡선
d=np.load('sim/v2/r2.7_f0.25_s7.npz'); DT=float(d['DT']); W=int(d['WARM'])
s=slice(W+int(3*24/DT), W+int(7.5*24/DT)); t=np.arange(d['base'].shape[0])[s]*DT; t=t-t[0]
b=d['base'][s]; a=d['aware'][s]; pl=d['plus'][s]; rd=d['red'][s]
k=int(1/DT); sm=lambda x: np.convolve(np.pad(x,(k//2,k-1-k//2),mode='edge'),np.ones(k)/k,mode='valid')
fig,ax=plt.subplots(figsize=(16,6.6),dpi=200)
def spans(mask,color):
    out=[];on=False
    for i,m in enumerate(mask):
        if m and not on: st=t[i]; on=True
        if (not m or i==len(mask)-1) and on: ax.axvspan(st,t[i],color=color,alpha=.20,lw=0); out.append((st,t[i])); on=False
    return out
P=spans(pl,'#2E7D32'); Rr=spans(rd,'#C62828')
ax.plot(t,sm(b),color='#8A94A6',lw=3.4,label='기존 스케줄러')
ax.plot(t,sm(a),color='#1B64DA',lw=4.2,label='제안: 계통 연동 스케줄러')
ax.set_xticks([i*24+12 for i in range(5)]); ax.set_xticklabels(['목','금','토','일','월'],fontsize=26)
for i in range(1,5): ax.axvline(i*24,color='#dddddd',lw=1,zorder=0)
ax.set_ylabel('전력 (MW)',fontsize=24); ax.tick_params(axis='y',labelsize=22)
ax.set_xlim(0,t[-1]); ax.set_ylim(3.6,13.5)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
ax.legend(loc='lower right',fontsize=21,ncol=2,frameon=False)
for (x0,x1) in P: ax.text((x0+x1)/2,12.35,'남는 전기\n더 쓰기',ha='center',va='center',fontsize=19,color='#2E7D32',fontweight='bold')
for (x0,x1) in Rr: ax.text(x1+1.0,5.6,'피크엔\n줄이기',ha='left',va='center',fontsize=19,color='#C62828',fontweight='bold')
fig.tight_layout(); fig.savefig('assets/sim_week.png',facecolor='white')
# 2) 민감도
S={x['cfg']:x for x in json.load(open('sim/v2/sweep.json'))}
cf=['r1.3_f0.25','r2.1_f0.25','r2.7_f0.25','r3.2_f0.25']
u=[round(S[c]['util_base'][0]*100) for c in cf]
inc=[S[c]['plus_inc_pct'][0] for c in cf]; dec=[S[c]['red_dec_pct'][0] for c in cf]
miss=[100*S[c]['miss_total']/S[c]['jobs_total'] for c in cf]
fig,ax=plt.subplots(figsize=(12,6),dpi=200); x=np.arange(len(cf)); w=0.36
b1=ax.bar(x-w/2,inc,w,color='#2E7D32',label='증대 창 전력 증가(%)'); b2=ax.bar(x+w/2,dec,w,color='#C62828',label='감축 창 전력 감소(%)')
for bb in list(b1)+list(b2): ax.text(bb.get_x()+bb.get_width()/2,bb.get_height()+0.5,f'{bb.get_height():.0f}',ha='center',fontsize=16)
ax.set_xticks(x); ax.set_xticklabels([f'가동률 {v}%' for v in u],fontsize=17); ax.tick_params(axis='y',labelsize=15)
ax.set_ylabel('%',fontsize=16); ax.set_ylim(0,35)
ax2=ax.twinx(); ax2.plot(x,miss,'o-',color='#1E2A5A',lw=3,ms=10,label='마감 넘긴 학습 작업(%)'); ax2.set_ylim(0,6); ax2.tick_params(axis='y',labelsize=15)
for xi,m in zip(x,miss): ax2.text(xi-0.42,m+0.25,f'{m:.2f}%',fontsize=15,color='#1E2A5A')
for sp in ['top']: ax.spines[sp].set_visible(False); ax2.spines[sp].set_visible(False)
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,loc='upper left',fontsize=14,frameon=False)
fig.tight_layout(); fig.savefig('assets/sens.png',facecolor='white'); print('ok', u, [round(v,1) for v in inc],[round(v,1) for v in dec],[round(v,2) for v in miss])
