import subprocess, json, os, numpy as np, itertools
import sys; P=sys.executable
cfgs=[dict(RATE=r,BIG=0.0,F0=0.25) for r in (1.3,2.1,2.7,3.2)]+[dict(RATE=2.1,BIG=0.0,F0=f) for f in (0.5,0.75)]
out=[]
for c in cfgs:
    tag=f"r{c['RATE']}_f{c['F0']}"; rs=[]
    for s in range(1,11):
        env={**os.environ,'RATE':str(c['RATE']),'BIG':str(c['BIG']),'F0':str(c['F0']),'OUT':f'sim/v2/{tag}'}
        rs.append(json.loads(subprocess.run([P,'sim/sim2.py',str(s)],capture_output=True,text=True,env=env).stdout))
    agg={'cfg':tag}
    for k in ('miss_base','miss0_base','util_base','plus_inc_MW','plus_inc_pct','base_plusMW','red_dec_MW','red_dec_pct','energy_change_pct','miss_aware','miss0_aware','wait_base','wait_aware','lost_gpuh','jobs'):
        v=np.array([r[k] for r in rs]); agg[k]=[round(float(v.mean()),3),round(float(v.min()),3),round(float(v.max()),3)]
    agg['miss_total']=int(sum(r['miss_aware'] for r in rs)); agg['jobs_total']=int(sum(r['jobs'] for r in rs))
    out.append(agg); print(json.dumps(agg,ensure_ascii=False),flush=True)
json.dump(out,open('sim/v2/sweep.json','w'),ensure_ascii=False,indent=1)
