import numpy as np

def representative_ids(train_ids,labels,seed,balanced=False):
 rng=np.random.default_rng(seed)
 if not balanced:return rng.permutation(train_ids)
 queues=[list(rng.permutation(train_ids[labels[train_ids]==c])) for c in range(10)]
 class_order=rng.permutation(10);out=[]
 while any(queues):
  for c in class_order:
   if queues[c]:out.append(queues[c].pop())
 return np.asarray(out,dtype=np.int64)
