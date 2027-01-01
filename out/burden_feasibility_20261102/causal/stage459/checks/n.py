import numpy as np
print('prepared',sum(sum(bool(x[i,48].any()) for i in range(len(x))) for x in (np.load(f'/data/natalia/stage459_work/bank_n4_96/{s}_flair.npy',mmap_mode='r') for s in('train','val','test'))))
