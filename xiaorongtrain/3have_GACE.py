"""
Table 5 Num=3：无 AGFF、有 GACE
  AGFF=False -> use_content_preserve=False
  GACE=True  -> use_partition_aware=True
论文参考：SRCC=0.847, Acc5=83.6, Acc10=94.6, IoU=0.675, Disp=0.0575
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_THIS = os.path.dirname(os.path.abspath(__file__))
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)

from _ablation_common import setup_ablation, run_training

if __name__ == '__main__':
    setup_ablation(use_agff=False, use_gace=True,
                   tag='ablation3_GACE_only', dataset='GAICD')
    run_training(dataset='GAICD')
