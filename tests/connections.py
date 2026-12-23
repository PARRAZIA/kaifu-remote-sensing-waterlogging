"""Connections with >2000 endpoints and explicit ROI containment."""
import rsapp,numpy as np
from rsapp.core import propose_connections,propose_connections_in_region
mask=np.zeros((640,640),bool)
for y in range(10,630,20):
 for x in range(10,630,20):mask[y,x:x+6]=True
assert not propose_connections(mask,max_gap=5).any() # 1922 endpoints; add more below
mask=np.zeros((700,700),bool)
for y in range(10,690,20):
 for x in range(10,690,20):mask[y,x:x+6]=True
assert not propose_connections(mask,max_gap=5).any() # 2312 endpoints, previously rejected
m=np.zeros((100,150),bool);m[25,10:30]=True;m[25,35:60]=True;m[75,10:30]=True;m[75,35:60]=True
candidate=propose_connections(m)
assert candidate[25,30:35].all() and candidate[75,30:35].all()
r=propose_connections_in_region(m,np.ones_like(m),(5,10,65,30))
assert r[25,30:35].all() and not r[40:].any() and not (r&m).any()
assert not propose_connections(np.zeros((20,20),bool)).any()
print('PASS >2000 endpoints, directional gap recovery, ROI-only output with context, empty mask')
