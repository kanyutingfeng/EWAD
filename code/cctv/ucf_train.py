# Modified for EWAD from VadCLIP (Apache-2.0). See licenses/VadCLIP.txt.
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import numpy as np
import random
import pandas as pd
import os

from model import CLIPVAD,CLIPVAD_t
from ucf_test import test
from utils.dataset import UCFDataset
from utils.tools import get_prompt_text, get_batch_label
import ucf_option
from utils.KD import KD

def CLASM(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = labels / torch.sum(labels, dim=1, keepdim=True)
    labels = labels.to(device)

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True, dim=0)
        instance_logits = torch.cat([instance_logits, torch.mean(tmp, 0, keepdim=True)], dim=0)

    milloss = -torch.mean(torch.sum(labels * F.log_softmax(instance_logits, dim=1), dim=1), dim=0)
    return milloss

def CLAS2(logits, labels, lengths, device):
    instance_logits = torch.zeros(0).to(device)
    labels = 1 - labels[:, 0].reshape(labels.shape[0])
    labels = labels.to(device)
    logits = torch.sigmoid(logits).reshape(logits.shape[0], logits.shape[1])

    for i in range(logits.shape[0]):
        tmp, _ = torch.topk(logits[i, 0:lengths[i]], k=int(lengths[i] / 16 + 1), largest=True)
        tmp = torch.mean(tmp).view(1)
        instance_logits = torch.cat([instance_logits, tmp], dim=0)

    clsloss = F.binary_cross_entropy(instance_logits, labels)
    return clsloss

def train(model, normal_loader, anomaly_loader, testloader, args, label_map, device):
    model.to(device)
    # teacher_model.to(device)
    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = MultiStepLR(optimizer, args.scheduler_milestones, args.scheduler_rate)
    prompt_text = get_prompt_text(label_map)
    ap_best = 0
    epoch = 0

    # df = pd.DataFrame(initial_data)

    if args.use_checkpoint == True:
        checkpoint = torch.load(args.checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        ap_best = checkpoint['ap']
        print("checkpoint info:")
        print("epoch:", epoch+1, " ap:", ap_best)


    for e in range(args.max_epoch):
        model.train()
        loss_total1 = 0
        loss_total2 = 0
        loss_total_kd = 0
        normal_iter = iter(normal_loader)
        anomaly_iter = iter(anomaly_loader)
        for i in range(min(len(normal_loader), len(anomaly_loader))):
            step = 0
            # normal_features, normal_label, normal_lengths, normal_events_features, normal_events_lengths = next(normal_iter)
            # anomaly_features, anomaly_label, anomaly_lengths, anomaly_events_features, anomaly_events_lengths = next(anomaly_iter)
            normal_label, normal_events_features, normal_events_lengths, normal_sampled_indices, normal_sampled_probabilities = next(normal_iter)
            anomaly_label, anomaly_events_features, anomaly_events_lengths, anomaly_sampled_indices, anomaly_sampled_probabilities = next(anomaly_iter)
            
            # Wrongfile = normal_Wrongfile + anomaly_Wrongfile

            # normal_clip_feature_shape = normal_clip_feature_shape.tolist()
            # anomaly_clip_feature_shape = anomaly_clip_feature_shape.tolist()
            # normal_events_feature_shape = normal_events_feature_shape.tolist()
            # anomaly_events_feature_shape = anomaly_events_feature_shape.tolist()
            # clip_feature_shape = normal_clip_feature_shape + anomaly_clip_feature_shape
            # events_feature_shape = normal_events_feature_shape + anomaly_events_feature_shape
            # wrongfile_df = pd.DataFrame({'Wrongfile': Wrongfile,'clip_feature_shape': clip_feature_shape,'events_feature_shape': events_feature_shape})

            # wrongfile_df.to_csv(file_path, mode='a', header=is_first_write, index=False)
            
            # is_first_write = False

            # visual_features = torch.cat([normal_features, anomaly_features], dim=0).to(device)
            events_features = torch.cat([normal_events_features, anomaly_events_features], dim=0).to(device)
            
            # feat_lengths = torch.cat([normal_lengths, anomaly_lengths], dim=0).to(device)
            events_lengths = torch.cat([normal_events_lengths, anomaly_events_lengths], dim=0).to(device)

            sampled_indices = torch.cat([normal_sampled_indices, anomaly_sampled_indices], dim=0).to(device)
            sampled_probabilities = torch.cat([normal_sampled_probabilities, anomaly_sampled_probabilities], dim=0).to(device)

            text_labels = list(normal_label) + list(anomaly_label)
            text_labels = get_batch_label(text_labels, prompt_text, label_map).to(device)

            # text_features, logits1, logits2 = model(events_features, None, prompt_text, events_lengths) 
            text_features, logits1, logits2 = model(events_features, None, prompt_text, events_lengths, sampled_indices, sampled_probabilities) 
            # logits1= model(prompt_text, events_features, None, events_lengths) 
            # with torch.no_grad():
            #     text_features, logits_teacher_1, logits_teacher_2 = teacher_model(visual_features, None, prompt_text, feat_lengths)

            # distiller = KD(model, teacher_model, cfg)

            # # loss_kd
            # loss_kd = distiller.forward_train(logits1, logits2, logits_teacher_1.detach(), logits_teacher_2.detach())
            # loss_total_kd += loss_kd.item()
            #loss1
            loss1 = CLAS2(logits1, text_labels, events_lengths, device) 
            loss_total1 += loss1.item()
            #loss2
            loss2 = CLASM(logits2, text_labels, events_lengths, device)
            loss_total2 += loss2.item()
            #loss3
            loss3 = torch.zeros(1).to(device)
            text_feature_normal = text_features[0] / text_features[0].norm(dim=-1, keepdim=True)
            for j in range(1, text_features.shape[0]):
                text_feature_abr = text_features[j] / text_features[j].norm(dim=-1, keepdim=True)
                loss3 += torch.abs(text_feature_normal @ text_feature_abr)
            loss3 = loss3 / 13 * 1e-1
            #loss4
            # loss4 = CLAS2(logits3, text_labels, events_lengths, device) 
            # loss_total4 += loss4.item()
            # #loss5
            # loss5 = CLASM(logits4, text_labels, feat_lengths, device)
            # loss_total5 += loss5.item()

            loss = (loss1 + loss2 + loss3) # + loss_kd# + loss4 + loss5

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += i * normal_loader.batch_size * 2

            if step % 1280 == 0 and step != 0:
                print('epoch: ', e+1, '| step: ', step, '| loss1: ', loss_total1 / (i+1), '| loss2: ', loss_total2 / (i+1), '| loss3: ', loss3.item())
                # print('epoch: ', e+1, '| step: ', step, '| loss1: ', loss_total1 / (i+1))
                AUC, AP = test(model, testloader, args.visual_length, prompt_text, gt, gtsegments, gtlabels, device)
                AP = AUC

                if AP > ap_best:
                    ap_best = AP 
                    checkpoint = {
                        'epoch': e,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'ap': ap_best}
                    torch.save(checkpoint, args.checkpoint_path)
                
        scheduler.step()
        
        torch.save(model.state_dict(), os.path.join(os.path.dirname(args.model_path), 'last_epoch.pth'))
        checkpoint = torch.load(args.checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])

    checkpoint = torch.load(args.checkpoint_path)
    torch.save(checkpoint['model_state_dict'], args.model_path)

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    #torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = ucf_option.parser.parse_args()
    setup_seed(args.seed)

    label_map = dict({'Normal': 'normal', 'Abuse': 'abuse', 'Arrest': 'arrest', 'Arson': 'arson', 'Assault': 'assault', 'Burglary': 'burglary', 'Explosion': 'explosion', 'Fighting': 'fighting', 'RoadAccidents': 'roadAccidents', 'Robbery': 'robbery', 'Shooting': 'shooting', 'Shoplifting': 'shoplifting', 'Stealing': 'stealing', 'Vandalism': 'vandalism'})

    normal_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, True)
    normal_loader = DataLoader(normal_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    anomaly_dataset = UCFDataset(args.visual_length, args.train_list, False, label_map, False)
    anomaly_loader = DataLoader(anomaly_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    test_dataset = UCFDataset(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = CLIPVAD(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head, args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device)

    # teacher_model = CLIPVAD_t(args.classes_num, args.embed_dim, args.visual_length, args.visual_width, args.visual_head, args.visual_layers, args.attn_window, args.prompt_prefix, args.prompt_postfix, device)
    # teacher_model_param = torch.load(args.teacher_model_path, weights_only=True)
    # teacher_model.load_state_dict(teacher_model_param)
    # class Config:
    #     class KD:
    #         TEMPERATURE = 2.0
            
    #         class LOSS:
    #             CE_WEIGHT = 0.1
    #             KD_WEIGHT = 9.0 
    #     class EXPERIMENT:
    #         LOGIT_STAND = True

    # cfg = Config()
    # train(model, teacher_model, normal_loader, anomaly_loader, test_loader, args, label_map, cfg, device)
    train(model,  normal_loader, anomaly_loader, test_loader, args, label_map,  device)
