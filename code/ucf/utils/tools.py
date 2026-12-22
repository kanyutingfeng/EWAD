# Modified for EWAD from VadCLIP (Apache-2.0). See licenses/VadCLIP.txt.
import os
import torch
import numpy as np
import pandas as pd
import math
import random
import matplotlib.pyplot as plt
import torch.nn.functional as F
import plotly.graph_objs as go
import plotly.offline as pyo
import seaborn as sns
import torch
import cv2

def get_batch_label(texts, prompt_text, label_map: dict):
    label_vectors = torch.zeros(0)
    if len(label_map) != 7:
        if len(label_map) == 2:
            for text in texts:
                label_vector = torch.zeros(2)
                if text == 'Normal':
                    label_vector[0] = 1
                else:
                    label_vector[1] = 1
                label_vector = label_vector.unsqueeze(0)
                label_vectors = torch.cat([label_vectors, label_vector], dim=0)
        else:
            for text in texts:
                label_vector = torch.zeros(len(prompt_text))
                if text in label_map:
                    label_text = label_map[text]
                    label_vector[prompt_text.index(label_text)] = 1

                label_vector = label_vector.unsqueeze(0)
                label_vectors = torch.cat([label_vectors, label_vector], dim=0)
    else:
        for text in texts:
            label_vector = torch.zeros(len(prompt_text))
            labels = text.split('-')
            for label in labels:
                if label in label_map:
                    label_text = label_map[label]
                    label_vector[prompt_text.index(label_text)] = 1
            
            label_vector = label_vector.unsqueeze(0)
            label_vectors = torch.cat([label_vectors, label_vector], dim=0)

    return label_vectors

def get_prompt_text(label_map: dict):
    prompt_text = []
    for v in label_map.values():
        prompt_text.append(v)

    return prompt_text

def get_batch_mask(lengths, maxlen):
    batch_size = lengths.shape[0]
    mask = torch.empty(batch_size, maxlen)
    mask.fill_(0)
    for i in range(batch_size):
        if lengths[i] < maxlen:
            mask[i, lengths[i]:maxlen] = 1
    
    return mask.bool()

def random_extract(feat, t_max):
   r = np.random.randint(feat.shape[0] - t_max)
   return feat[r : r+t_max, :]

def uniform_extract(feat, t_max, avg: bool = True):
    new_feat = np.zeros((t_max, feat.shape[1])).astype(np.float32)
    r = np.linspace(0, len(feat), t_max+1, dtype=np.int32)
    if avg == True:
        for i in range(t_max):
            if r[i]!=r[i+1]:
                new_feat[i,:] = np.mean(feat[r[i]:r[i+1],:], 0)
            else:
                new_feat[i,:] = feat[r[i],:]
    else:
        r = np.linspace(0, feat.shape[0]-1, t_max, dtype=np.uint16)
        new_feat = feat[r, :]
    return new_feat

def pad(feat, min_len):
    clip_length = feat.shape[0]
    if clip_length <= min_len:
       return np.pad(feat, ((0, min_len - clip_length), (0, 0)), mode='constant', constant_values=0)
    else:
       return feat

def process_feat(feat, length, is_random=False):
    clip_length = feat.shape[0]
    if feat.shape[0] > length:
        if is_random:
            return random_extract(feat, length), length
        else:
            return uniform_extract(feat, length), length
    else:
        return pad(feat, length), clip_length

def log_transform(probabilities):
    small_constant = 1e-10
    log_probs = np.log(probabilities + small_constant)
    normalized_log_probs = log_probs - np.min(log_probs)
    normalized_log_probs = normalized_log_probs / np.sum(normalized_log_probs)
    return normalized_log_probs

def weighted_adjustment(probabilities, high_weight=0.5, low_weight=1.5):
    adjusted_probs = probabilities ** high_weight / (probabilities ** high_weight + (1 - probabilities) ** low_weight)
    adjusted_probs /= np.sum(adjusted_probs)
    return adjusted_probs

# # Roc-Woo:
# def sample(self, event_density: torch.Tensor, num_samples: int) -> torch.Tensor:
#     """

#     """
#     # Roc-Woo:


#     # Step 1: softmax over event_density (after scaling by temperature)
#     prob = F.softmax(event_density / self.temperature, dim=0)

#     # Step 2: sample without replacement
#     sampled_indices = torch.multinomial(prob, num_samples=num_samples, replacement=False)

#     # Step 3: sort to maintain temporal order
#     sampled_indices, _ = torch.sort(sampled_indices)

#     return sampled_indices

def sample(event_density: torch.Tensor, num_samples: int, temperature: float) -> torch.Tensor:
    """Return sampled frame indices in temporal order."""
    assert event_density.dim() == 1, "Expected one-dimensional event_density with shape [T]"
    assert num_samples <= len(event_density), "Cannot sample more frames than available"

    # Step 1: softmax over event_density (after scaling by temperature)
    prob = F.softmax(event_density / temperature, dim=0)



    # Step 2: sample without replacement
    sampled_indices = torch.multinomial(prob, num_samples=num_samples, replacement=False)

    # Step 3: sort to maintain temporal order
    sampled_indices, _ = torch.sort(sampled_indices)

    return sampled_indices,prob

def sample_with_gumbel(event_density: torch.Tensor, num_samples: int, temperature: float) -> torch.Tensor:
    """Return sampled frame indices in temporal order."""
    assert event_density.dim() == 1, "Expected one-dimensional event_density with shape [T]"
    assert num_samples <= len(event_density), "Cannot sample more frames than available"

    # Step 1: softmax over event_density (after scaling by temperature)
    prob = F.softmax(event_density / temperature, dim=0)

    epsilon = torch.rand(prob.size())
    gumbel_noise = -torch.log(-torch.log(epsilon))

    log_prob_with_noise = torch.log(prob) + gumbel_noise

    _, selected_indices = torch.topk(log_prob_with_noise, num_samples)

    sampled_indices, _ = torch.sort(selected_indices)

    return sampled_indices

def process_eventfeat(eventfile_name, feat, length, is_random=False):
    clip_length = feat.shape[0]
    sampled_indices = []
    sampled_probabilities = []
    eventnumfile_name = eventfile_name + "_num.csv"
    eventnum_folder = os.environ['EWAD_COUNTS'] + os.sep  
    eventnum_path = eventnum_folder + eventnumfile_name
    data = pd.read_csv(eventnum_path)
    
    if data.shape[0] > clip_length:
        data = data.drop(data.index[-1])
    if abs(data.shape[0] - clip_length) > 1:
        print(f'eventfile_name:{eventfile_name} data.shape[0]:{data.shape[0]} clip_length:{clip_length}')

    current_bin_counts = data['current_bin_counts']
    total_counts = current_bin_counts.sum()
    
    proportion = current_bin_counts / total_counts
    data['proportion'] = proportion

    # processed_probabilities = log_transform(data['proportion'].values)

    # processed_probabilities = weighted_adjustment(data['proportion'].values)
    # data['proportion'] = processed_probabilities

    # plt.figure(figsize=(10, 5))

    # plt.bar(range(len(data['proportion'])), data['proportion'], color='blue', alpha=0.5, label='Original Probabilities')

    # plt.bar(range(len(processed_probabilities)), processed_probabilities, color='orange', alpha=0.7, label='Processed Probabilities')

    # plt.title('Original vs Processed Probability Distribution')
    # plt.xlabel('Index')
    # plt.ylabel('Probability')
    # plt.xticks(range(len(data['proportion'])), [f'Item {i}' for i in range(len(data['proportion']))])

    # max_probability = max(data['proportion'].max(), processed_probabilities.max())
    # plt.ylim(0, max_probability * 1.1)

    # plt.legend()


    if feat.shape[0] > length:
        sorted_data = data.sort_values(by='proportion', ascending=False)

        threshold = 0.95
        cumulative_sum = 0.0
        selected_indices = []

        for index, row in sorted_data.iterrows():
            cumulative_sum += row['proportion']
            selected_indices.append(index)
            if cumulative_sum > threshold and len(selected_indices) >= math.floor(length*0.8):
                break

        num_top_samples = math.floor(length*0.8)

        top_sample_proportions = data.loc[selected_indices, 'proportion'].values[:len(selected_indices)]

        top_sample_indices = []
        selected_top_indices_set = set()
        cumulative_top_proportions = np.cumsum(top_sample_proportions)
        while len(top_sample_indices) < num_top_samples:
            if len(top_sample_indices) == len(selected_indices):
                break
            rand_num = np.random.rand() * cumulative_sum
            index = np.searchsorted(cumulative_top_proportions, rand_num)

            if index < len(selected_indices):
                selected_index = selected_indices[index]
                if selected_index not in selected_top_indices_set:
                    top_sample_indices.append(selected_index)
                    selected_top_indices_set.add(selected_index)
            else:
                print(f"Sample index out of range. rand_num: {rand_num}, index: {index}, selected_indices: {selected_indices}")

        remaining_indices = sorted_data[~sorted_data.index.isin(selected_indices)].index.tolist()
        num_remaining_samples = length - num_top_samples

        additional_sample_indices = []
        selected_additional_indices_set = set()
        cumulative_remaining_proportions = np.cumsum(sorted_data.loc[remaining_indices, 'proportion'].values)
        while len(additional_sample_indices) < num_remaining_samples:
            if len(additional_sample_indices) == len(remaining_indices):
                break
            rand_num = np.random.rand() * (1 - cumulative_sum)
            index = np.searchsorted(cumulative_remaining_proportions, rand_num)

            if index < len(remaining_indices):
                selected_index = remaining_indices[index]
                if selected_index not in selected_additional_indices_set:
                    additional_sample_indices.append(selected_index)
                    selected_additional_indices_set.add(selected_index)
            
        if len(additional_sample_indices) < num_remaining_samples:
            needed_samples = num_remaining_samples - len(additional_sample_indices)
            fill_indices = [idx for idx in selected_indices if idx not in top_sample_indices]

            fill_indices_sample = random.sample(fill_indices, min(needed_samples, len(fill_indices)))
            additional_sample_indices.extend(fill_indices_sample)

        selected_indices = top_sample_indices + additional_sample_indices[:num_remaining_samples]


        # # soft sampling
        # temperature = 0.003
        # # selected_indices,prob = sample(event_density,length,temperature)
        # selected_indices = sample_with_gumbel(event_density,length,temperature)
        
        #selected_indices, prob = sample(event_density, length, temperature)

        # df = pd.DataFrame({
        #     'Frame Index': range(len(event_density)),
        #     'Event Density': event_density.numpy(),
        #     'Probability': prob.numpy()
        # })

        # plt.figure(figsize=(12, 6))
        # plt.plot(event_density, color='blue')
        # plt.title('Event Density')
        # plt.xlabel('Frame Index')
        # plt.ylabel('Density')
        # plt.close()

        # plt.figure(figsize=(12, 6))
        # plt.title('Probability Distribution (Softmax)')
        # plt.xlabel('Frame Index')
        # plt.ylabel('Probability')
        # plt.close()


        selected_data = data.loc[selected_indices]

        sampled_indices = sorted(selected_data.index.tolist())
        sampled_probabilities = selected_data['proportion'].values
        result_array = feat[sampled_indices]
        
        sampled_indices = np.array(sampled_indices)
        sampled_probabilities = np.array(sampled_probabilities)
        
        if len(sampled_indices) != length or len(sampled_probabilities) != length:
            print(f"Video {eventfile_name} has a sampled index or probability count different from {length}.")
        
        return result_array, length, sampled_indices, sampled_probabilities
    else:
        sampled_indices = np.arange(feat.shape[0])
        if np.any(sampled_indices < 0):
            raise ValueError(f"Negative sampled index in {eventfile_name}.")
        padded_indices = np.pad(sampled_indices, (0, length - len(sampled_indices)), mode='constant', constant_values=0)
        padded_feat = pad(feat, length)
        
        sampled_probabilities = proportion.values
        padded_probabilities = np.pad(sampled_probabilities, (0, length - len(sampled_probabilities)), mode='constant', constant_values=0)
        
        sampled_indices = np.array(padded_indices)
        sampled_probabilities = np.array(padded_probabilities)

        if len(sampled_indices) != length or len(sampled_probabilities) != length:
            print(f"Video {eventfile_name} has a sampled index or probability count different from {length}.")

        return padded_feat, clip_length, sampled_indices, sampled_probabilities

def process_split(feat, length):
    clip_length = feat.shape[0]
    if clip_length < length:
        return pad(feat, length), clip_length
    else:
        split_num = int(clip_length / length) + 1
        for i in range(split_num):
            if i == 0:
                split_feat = feat[i*length:i*length+length, :].reshape(1, length, feat.shape[1])
            elif i < split_num - 1:
                split_feat = np.concatenate([split_feat, feat[i*length:i*length+length, :].reshape(1, length, feat.shape[1])], axis=0)
            else:
                split_feat = np.concatenate([split_feat, pad(feat[i*length:i*length+length, :], length).reshape(1, length, feat.shape[1])], axis=0)

        return split_feat, clip_length 

def ano_box(img):

    #res, thresh = cv2.threshold(img, 16, 255, cv2.THRESH_BINARY)
    thresh = img
    contours, binary = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    return find_minicont(contours)

def text_process(path):
    texts = list(open(path))
    for i in range(len(texts)):
        texts[i] = texts[i].split('\n')[0]

    return texts

def bb_IOU(boxA, boxB):
    boxA = [int(x) for x in boxA]
    boxB = [int(x) for x in boxB]

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)

    iou = interArea / float(boxAArea + boxBArea - interArea)

    return iou
    
def find_minicont(contours):
    minx = 0
    miny = 0
    maxx = 0
    maxy = 0
    max_area = 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area > max_area:
            max_area = area
            minx = x
            miny = y
            maxx = x + w
            maxy = y + h
        '''if x < minx:
            minx = x
        if y < miny:
            miny = y
        if x + w > maxx:
            maxx = x + w
        if y + h > maxy:
            maxy = y + h'''
    return minx, miny, maxx, maxy
