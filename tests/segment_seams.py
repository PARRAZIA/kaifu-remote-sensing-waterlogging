"""Synthetic seam-prone model: ensure blending removes grid without erasing a real straight river."""
import rsapp,torch,numpy as np,tempfile
from pathlib import Path
from rsapp.core import segment
class EdgeModel(torch.nn.Module):
 def forward(self,x):
  score=torch.where(x[:,0:1]>0,torch.ones_like(x[:,0:1])*8,torch.ones_like(x[:,0:1])*(-8))
  score[:,:,:6,:]=8;score[:,:,-6:,:]=8;score[:,:,:,:6]=8;score[:,:,:,-6:]=8
  return score
with tempfile.TemporaryDirectory() as folder:
 p=Path(folder)/'edge.ts';torch.jit.script(EdgeModel()).save(str(p))
 rgb=np.zeros((250,270,3),np.uint8);rgb[:,133:137,0]=255
 valid=np.ones(rgb.shape[:2],bool);valid[90:100,133:137]=False
 m=segment(rgb,valid,p,tile_size=64)
 expected=np.zeros_like(valid);expected[:,133:137]=True;expected &=valid
 assert np.array_equal(m,expected),(np.sum(m&~expected),np.sum(expected&~m))
 rgb=np.zeros((13,17,3),np.uint8)
 assert not segment(rgb,np.ones((13,17),bool),p,tile_size=64).any()
print('PASS tile-edge artifacts suppressed; straight narrow river retained; nodata and small image handled')
