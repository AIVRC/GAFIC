"""
Table 5 Num=4：有 AGFF、有 GACE（完整 GAFIC）
  AGFF=True -> use_content_preserve=True
  GACE=True -> use_partition_aware=True
论文参考：SRCC=0.906, Acc5=84.5, Acc10=96.6, IoU=0.762, Disp=0.051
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
    setup_ablation(use_agff=True, use_gace=True,
                   tag='ablation4_AGFF_GACE', dataset='GAICD')
    run_training(dataset='GAICD')
