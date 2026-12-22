from model import CLIPVAD, CLIPVAD_t

label_map = dict({'Normal': 'normal','Anomaly': 'anomaly'})

def build(args, device):
    model = CLIPVAD_t(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head, args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device)
    return model
