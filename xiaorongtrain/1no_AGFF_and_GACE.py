"""
Table 5 Num=1：无 AGFF、无 GACE（基线）
  AGFF=False -> use_content_preserve=False
  GACE=False -> use_partition_aware=False
论文参考：SRCC=0.813, Acc5=78.1, Acc10=90.9, IoU=0.573, Disp=0.0628
"""
import os
import sys

# 保证可从项目根目录执行：python -u xiaorongtrain/1no_AGFF_and_GACE.py
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_THIS = os.path.dirname(os.path.abspath(__file__))
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)

from _ablation_common import setup_ablation, run_training

if __name__ == '__main__':
    setup_ablation(use_agff=False, use_gace=False,
                   tag='ablation1_noAGFF_noGACE', dataset='GAICD')
    run_training(dataset='GAICD')
