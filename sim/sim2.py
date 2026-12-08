"""계통 연동 학습 스케줄러 간이 시뮬레이션 v2 (연구용, 가정 명시).
usage: python sim2.py SEED   (환경변수: RATE 작업 도착률/h, BIG 대형 동기식 작업 비율, HOLD 창 밖 유연작업 GPU 상한 비율, OUT 출력 접두어)
- 가상 AI 데이터센터 GPU 8,000개, 5분 단위, 21일(앞 7일 워밍업, 뒤 14일 집계)
- 실시간 추론: 낮에 많은 일주기 부하, 항상 최우선, 신호와 무관
- 학습·배치 작업: 포아송 도착, 마감 여유 등급(Flex 0/1/2), 마감 빠른 순(EDF) 배치
- 상시 전력상한 없음(v1과 차이). 증대는 '마감 안에서 시작 시각을 옮기는 것'만으로 만든다.
- 감축 창: Flex 1·2 작업을 전력상한(60%, 속도 85%) 또는 체크포인트 일시정지(1회 10분 손실)
- 비교 대상: 같은 작업열·같은 신호에서 빈 GPU가 있으면 바로 실행하는 기존 스케줄러
"""
import numpy as np, json, sys, os
SEED=int(sys.argv[1]) if len(sys.argv)>1 else 1
RATE=float(os.environ.get('RATE','1.3')); BIG=float(os.environ.get('BIG','0.0')); HOLD=float(os.environ.get('HOLD','1.0')); F0=float(os.environ.get('F0','0.25')); RES=float(os.environ.get('RES','0.06'))
OUT=os.environ.get('OUT','sim/v2')
rng=np.random.default_rng(SEED)
DT=5/60; DAYS=21; T=int(DAYS*24/DT); WARM=int(7*24/DT)
N_GPU=8000; P_BUSY=1.5; P_IDLE=0.4        # kW/GPU, 서버·냉각 포함 가정
RED_P=0.60; RED_S=0.85; CKPT=10/60
hour=lambda k:(k*DT)%24
plus=np.zeros(T,bool); red=np.zeros(T,bool)
for d in range(DAYS):
    wd=d%7
    if wd==5: plus[int((d*24+11)/DT):int((d*24+15)/DT)]=True
    if wd==6: plus[int((d*24+10)/DT):int((d*24+15)/DT)]=True
    if wd==3 and not os.environ.get('RANDRED'):
        rh=float(os.environ.get('REDH','2')); r0=20-rh   # 평일 20시 이전에 끝나도록(표준DR 감축 9~20시)
        red[int((d*24+r0)/DT):int((d*24+20)/DT)]=True
if os.environ.get('RANDRED'):   # 무작위 감축 지시: 주 2회, 평일 13~19시 시작, 1~4시간, 20시 전 종료
    rr=np.random.default_rng(SEED+1000)
    for wk in range(DAYS//7):
        for dd in rr.choice(5,2,replace=False):
            d=wk*7+int(dd); h=float(rr.integers(1,5)); st=float(rr.choice(np.arange(13,20-h+0.01,0.25)))
            red[int((d*24+st)/DT):int((d*24+st+h)/DT)]=True
inf=np.array([N_GPU*(0.18+0.10*np.exp(-((hour(k)-14)/4.5)**2)) for k in range(T)]).astype(int)
jobs=[]; t=0.0
while t<DAYS*24-30:
    t+=rng.exponential(1/RATE)
    if rng.random()<BIG:   # 대형 동기식 사전학습: 2,048 GPU, 48~96h, 비유연
        jobs.append(dict(arr=t,g=2048,dur=float(rng.uniform(48,96)),tier=0,big=1)); jobs[-1]['dl']=t+jobs[-1]['dur']*1.15+2; continue
    g=int(rng.choice([64,128,256,512],p=[.35,.3,.25,.1]))
    dur=float(np.clip(rng.lognormal(np.log(8),0.6),1,48))
    tier=int(rng.choice([0,1,2],p=[F0,(1-F0)*0.6,(1-F0)*0.4])); slack={0:0.15,1:1.0,2:3.0}[tier]
    jobs.append(dict(arr=t,g=g,dur=dur,tier=tier,big=0,dl=t+dur*(1+slack)+2))
nxt_plus=np.full(T,1e9); nxt=1e9
for k in range(T-1,-1,-1):
    if plus[k] and (k==0 or not plus[k-1]): nxt=k*DT
    nxt_plus[k]=nxt
def run(aware):
    n=len(jobs); rem=[j['dur'] for j in jobs]; st=['wait']*n; fin=[None]*n; pz=[0]*n; lost=0.0
    load=np.zeros(T); busyg=np.zeros(T)
    for k in range(T):
        now=k*DT; free=N_GPU-inf[k]
        run_=[i for i in range(n) if st[i]=='run']
        if aware and red[k] and not red[k-1]:
            for i in run_:
                j=jobs[i]
                if j['tier']==2 and now+rem[i]+3<j['dl']: st[i]='wait'; rem[i]+=CKPT; pz[i]+=1; lost+=j['g']*CKPT
        used=sum(jobs[i]['g'] for i in range(n) if st[i]=='run')
        q=sorted([i for i in range(n) if st[i]=='wait' and jobs[i]['arr']<=now], key=lambda i:jobs[i]['dl'])
        ramp_left=int(os.environ.get('RAMP','0')) or 10**9
        for i in q:
            j=jobs[i]
            if aware and j['tier']>=1:
                if red[k]: continue
                if not plus[k] and not os.environ.get('NOHOLD'):
                    if nxt_plus[k]<1e9 and nxt_plus[k]-now<72 and nxt_plus[k]+rem[i]*1.1+1<j['dl']: continue
                    if used+j['g']>int(N_GPU*HOLD)-inf[k]: continue
            lim=free-(int(N_GPU*RES) if (aware and j['tier']>=1) else 0)
            if aware and j['tier']>=1 and j['g']>ramp_left: continue
            if used+j['g']<=lim:
                st[i]='run'; used+=j['g']
                if aware and j['tier']>=1: ramp_left-=j['g']
        pw=0.0
        for i in range(n):
            if st[i]=='run':
                f,sp=(RED_P,RED_S) if (aware and red[k] and jobs[i]['tier']>=1) else (1.0,1.0)
                rem[i]-=DT*sp; pw+=jobs[i]['g']*(P_IDLE+(P_BUSY-P_IDLE)*f)
                if rem[i]<=1e-9: st[i]='done'; fin[i]=now+DT
        busy=inf[k]+used; busyg[k]=busy
        load[k]=(pw+inf[k]*P_BUSY+(N_GPU-busy)*P_IDLE)/1000
    return load,busyg,fin,pz,lost
R={}
for name,aw in (('base',False),('aware',True)):
    load,busyg,fin,pz,lost=run(aw); w=slice(WARM,T)
    idx=[i for i,j in enumerate(jobs) if 7*24<=j['arr']<DAYS*24-60]
    done=[i for i in idx if fin[i] is not None]
    R[name]=dict(load=load, plusMW=float(load[w][plus[w]].mean()), redMW=float(load[w][red[w]].mean()),
      energyMWh=float(load[w].sum()*DT), util=float(busyg[w].mean()/N_GPU),
      jobs=len(idx), miss=sum(1 for i in idx if fin[i] is None or fin[i]>jobs[i]['dl']),
      miss0=sum(1 for i in idx if jobs[i]['tier']==0 and (fin[i] is None or fin[i]>jobs[i]['dl'])),
      wait=float(np.mean([fin[i]-jobs[i]['arr']-jobs[i]['dur'] for i in done])), lost_gpuh=lost, pauses=sum(pz))
b,a=R['base'],R['aware']
S=dict(seed=SEED,RATE=RATE,BIG=BIG,HOLD=HOLD,F0=F0,miss0_base=b['miss0'],util_base=b['util'],util_aware=a['util'],
  plus_inc_MW=a['plusMW']-b['plusMW'], plus_inc_pct=100*(a['plusMW']/b['plusMW']-1), base_plusMW=b['plusMW'],
  red_dec_MW=b['redMW']-a['redMW'], red_dec_pct=100*(1-a['redMW']/b['redMW']), base_redMW=b['redMW'],
  energy_change_pct=100*(a['energyMWh']/b['energyMWh']-1), jobs=a['jobs'], miss_base=b['miss'], miss_aware=a['miss'],
  miss0_aware=a['miss0'], wait_base=b['wait'], wait_aware=a['wait'], lost_gpuh=a['lost_gpuh'], pauses=a['pauses'],
  plus_hours=float(plus[WARM:].sum()*DT), red_hours=float(red[WARM:].sum()*DT))
os.makedirs(os.path.dirname(OUT) or '.',exist_ok=True)
json.dump(S,open(f'{OUT}_s{SEED}.json','w'),ensure_ascii=False,indent=1)
np.savez(f'{OUT}_s{SEED}.npz',base=b['load'],aware=a['load'],plus=plus,red=red,DT=DT,WARM=WARM)
print(json.dumps({k:(round(v,3) if isinstance(v,float) else v) for k,v in S.items()},ensure_ascii=False))
