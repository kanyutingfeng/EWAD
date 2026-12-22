# Modified for EWAD from VadCLIP (Apache-2.0). See licenses/VadCLIP.txt.
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from model import CLIPVAD,CLIPVAD_t
from utils.dataset import UCFDataset, Dataset
from utils.tools import get_batch_mask, get_prompt_text
from utils.ucf_detectionMAP import getDetectionMAP as dmAP
import ucf_option

def test(model, testdataloader, maxlen, prompt_text, gt, gtsegments, gtlabels, device):
    
    model.to(device)
    model.eval()

    element_logits2_stack = []

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            # visual = item[0].squeeze(0)
            # length = item[2] # events_length
            
            events = item[3].squeeze(0)
            events_length = item[4]

            # events = item[0].squeeze(0)
            # events_length = item[2]

            events_length = int(events_length)
            len_cur_e = events_length
            if len_cur_e < maxlen:
                events = events.unsqueeze(0)

            shape_events = events.shape
            B, T, D = shape_events

            num_elements = events_length

            sampled_indices = np.arange(num_elements).reshape(-1, 1)

            if B * T > num_elements:
                filled_indices = np.zeros((B, T), dtype=int)
                filled_indices.flat[:num_elements] = sampled_indices.flatten()
            else:
                filled_indices = sampled_indices.reshape(B, T)

            sampled_probabilities = np.ones((B, T)) / num_elements
            if B * T > num_elements:
                filled_probabilities = np.zeros((B, T), dtype=float)
                filled_probabilities.flat[:num_elements] = sampled_probabilities.flatten()
            else:
                filled_probabilities = sampled_probabilities

            sampled_indices = torch.from_numpy(filled_indices)
            sampled_probabilities = torch.from_numpy(filled_probabilities)
            # if length!= events_lengths:
            #     print(f'len(length)={length}  len(events_lengths)={events_lengths}')
            # length = int(length)
            # len_cur = length
            # if len_cur < maxlen:
            #     visual = visual.unsqueeze(0)
            # visual = visual.to(device)
            
            # if visual.dim() !=3:
            #     continue
            
            events = events.to(device)
            # print(events.shape)
            sampled_indices = sampled_indices.to(device)
            # print(sampled_indices.shape)
            sampled_probabilities = sampled_probabilities.to(device)
            # print(sampled_probabilities.shape)

            # lengths = torch.zeros(int(length / maxlen) + 1)
            # for j in range(int(length / maxlen) + 1):
            #     if j == 0 and length < maxlen:
            #         lengths[j] = length
            #     elif j == 0 and length > maxlen:
            #         lengths[j] = maxlen
            #         length -= maxlen
            #     elif length > maxlen:
            #         lengths[j] = maxlen
            #         length -= maxlen
            #     else:
            #         lengths[j] = length
            # lengths = lengths.to(int)
            # # print('events.size:',events.size(),'visual.size:',visual.size())
            # padding_mask = get_batch_mask(lengths, maxlen).to(device)

            events_lengths = torch.zeros(int(events_length / maxlen) + 1)
            for j in range(int(events_length / maxlen) + 1):
                if j == 0 and events_length < maxlen:
                    events_lengths[j] = events_length
                elif j == 0 and events_length > maxlen:
                    events_lengths[j] = maxlen
                    events_length -= maxlen
                elif events_length > maxlen:
                    events_lengths[j] = maxlen
                    events_length -= maxlen
                else:
                    events_lengths[j] = events_length
            events_lengths = events_lengths.to(int)
            events_padding_mask = get_batch_mask(events_lengths, maxlen).to(device)

            # _, logits1, logits2  = model(events, events_padding_mask, prompt_text, events_lengths)
            _, _, logits1, logits2  = model(events, events_padding_mask, prompt_text, events_lengths,sampled_indices,sampled_probabilities)
            
            # logits1  = model(prompt_text, events, events_padding_mask, events_lengths)
            # logits1 = (logits1 + logits3)/2
            # logits2 = (logits2 + logits4)/2
            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            logits2 = logits2.reshape(logits2.shape[0] * logits2.shape[1], logits2.shape[2])
            #logits3 = logits3.reshape(logits3.shape[0] * logits3.shape[1], logits3.shape[2])
            #logits4 = logits4.reshape(logits4.shape[0] * logits4.shape[1], logits4.shape[2])
            prob2 = (1 - logits2[0:len_cur_e].softmax(dim=-1)[:, 0].squeeze(-1))
            prob1 = torch.sigmoid(logits1[0:len_cur_e].squeeze(-1))
            #prob4 = (1 - logits4[0:len_cur].softmax(dim=-1)[:, 0].squeeze(-1))
            #prob3 = torch.sigmoid(logits3[0:len_cur].squeeze(-1))

            if i == 0:
                ap1 = prob1
                ap2 = prob2
                #ap3 = prob3
                #ap4 = prob4
            else:
                ap1 = torch.cat([ap1, prob1], dim=0)
                ap2 = torch.cat([ap2, prob2], dim=0)
                #ap3 = torch.cat([ap3, prob3], dim=0)
                #ap4 = torch.cat([ap4, prob4], dim=0)

            element_logits2 = logits2[0:len_cur_e].softmax(dim=-1).detach().cpu().numpy()
            element_logits2 = np.repeat(element_logits2, 16, 0)
            element_logits2_stack.append(element_logits2)

    ap1 = ap1.cpu().numpy()
    ap2 = ap2.cpu().numpy()
    #ap3 = ap3.cpu().numpy()
    #ap4 = ap4.cpu().numpy()
    ap1 = ap1.tolist()
    ap2 = ap2.tolist()
    #ap3 = ap3.tolist()
    #ap4 = ap4.tolist()

    ROC1 = roc_auc_score(gt, np.repeat(ap1, 16))
    AP1 = average_precision_score(gt, np.repeat(ap1, 16))
    ROC2 = roc_auc_score(gt, np.repeat(ap2, 16))
    AP2 = average_precision_score(gt, np.repeat(ap2, 16))
    #ROC3 = roc_auc_score(gt, np.repeat(ap3, 16))
    #AP3 = average_precision_score(gt, np.repeat(ap3, 16))
    #ROC4 = roc_auc_score(gt, np.repeat(ap4, 16))
    #AP4 = average_precision_score(gt, np.repeat(ap4, 16))

    print("AUC1: ", ROC1, " AP1: ", AP1)
    print("AUC2: ", ROC2, " AP2: ", AP2)
    #print("AUC3: ", ROC3, " AP2: ", AP3)
    #print("AUC4: ", ROC4, " AP2: ", AP4)

    # dmap, iou = dmAP(element_logits2_stack, gtsegments, gtlabels, excludeNormal=False)
    # averageMAP = 0
    # for i in range(5):
    #     print('mAP@{0:.1f} ={1:.2f}%'.format(iou[i], dmap[i]))
    #     averageMAP += dmap[i]
    # averageMAP = averageMAP/(i+1)
    # print('average MAP: {:.2f}'.format(averageMAP))

    return ROC1, AP1, ROC2, AP2

