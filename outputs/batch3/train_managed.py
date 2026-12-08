from pathlib import Path
import runpy
import sys

import cupy

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))
pool = cupy.cuda.MemoryPool(cupy.cuda.malloc_managed)
cupy.cuda.set_allocator(pool.malloc)
runpy.run_path(str(project_root / 'train.py'), run_name='__main__')
