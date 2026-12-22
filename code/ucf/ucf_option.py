# Modified for EWAD from VadCLIP (Apache-2.0). See licenses/VadCLIP.txt.
import argparse

parser = argparse.ArgumentParser(description='VadCLIP')
parser.add_argument('--seed', default=2233, type=int)

parser.add_argument('--embed-dim', default=512, type=int)
parser.add_argument('--visual-length', default=256, type=int)
parser.add_argument('--visual-width', default=512, type=int)
parser.add_argument('--visual-head', default=1, type=int)
parser.add_argument('--visual-layers', default=2, type=int)
parser.add_argument('--attn-window', default=8, type=int)
parser.add_argument('--prompt-prefix', default=10, type=int)
parser.add_argument('--prompt-postfix', default=10, type=int)
parser.add_argument('--classes-num', default=14, type=int)

parser.add_argument('--max-epoch', default=10, type=int)
parser.add_argument('--model-path', default='best_model.pth')
parser.add_argument('--teacher-model-path', default='ucf_teacher.pth')
parser.add_argument('--use-checkpoint', default=False, type=bool)
parser.add_argument('--checkpoint-path', default='best_checkpoint.pth')
parser.add_argument('--batch-size', default=64, type=int)
parser.add_argument('--train-list', default='train.csv')
parser.add_argument('--test-list', default='test.csv')
parser.add_argument('--gt-path', default='gt.npy')
parser.add_argument('--gt-segment-path', default='gt_segment_ucf.npy')
parser.add_argument('--gt-label-path', default='gt_label_ucf.npy')

parser.add_argument('--lr', default=2e-5)
parser.add_argument('--scheduler-rate', default=0.1)
parser.add_argument('--scheduler-milestones', default=[4, 8])
