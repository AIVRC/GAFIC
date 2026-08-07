"""
Table 5 Num=2：有 AGFF、无 GACE
  AGFF=True  -> use_content_preserve=True
  GACE=False -> use_partition_aware=False
论文参考：SRCC=0.865, Acc5=81.5, Acc10=92.3, IoU=0.631, Disp=0.0558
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
    setup_ablation(use_agff=True, use_gace=False,
                   tag='ablation2_AGFF_only', dataset='GAICD')
    run_training(dataset='GAICD')
