import numpy as np, subprocess, os
def run(seed, n=500, fault=0):
    open('seed.txt','w').write(f'{seed}.D0\n'); open('fault.txt','w').write(f'{fault} {n*180}\n')
    subprocess.run(['./tesim'], check=True, capture_output=True)
    mv=np.hstack([np.loadtxt(f'TE_data_mv{i}.dat') for i in (1,2,3)])[:,:11]
    me=np.hstack([np.loadtxt(f'TE_data_me{i:02d}.dat').reshape(len(mv),-1) for i in range(1,12)])
    return np.hstack([me,mv])
rng=np.random.default_rng(2026)
seeds=rng.integers(1_000_000_000, 9_999_999_999, size=33)
runs=np.stack([run(int(s)) for s in seeds])
os.makedirs('../data', exist_ok=True); np.savez_compressed('../data/tep_sim_normal.npz', train=runs[:30], val=runs[30:], seeds=seeds)
d00=np.loadtxt('../data/tep/d00.dat').T
print(runs.shape, 'sim mean |z| vs d00:', np.round(np.abs((runs.reshape(-1,52).mean(0)-d00.mean(0))/d00.std(0)).mean(),3),
      'std ratio:', np.round((runs.reshape(-1,52).std(0)/d00.std(0)).mean(),3))
