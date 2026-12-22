# Modified for EWAD from VadCLIP (Apache-2.0). See licenses/VadCLIP.txt.
import numpy as np
import torch
import torch.utils.data as data
import pandas as pd
import utils.tools as tools

class UCFDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, label_map: dict, normal: bool = False):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.label_map = label_map
        self.normal = normal
        if normal == True and test_mode == False:
            self.df = self.df.loc[self.df['label'] == 'Normal']
            self.df = self.df.reset_index()
        elif test_mode == False:
            self.df = self.df.loc[self.df['label'] != 'Normal']
            self.df = self.df.reset_index()
        
    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        # clip_feature = np.load(self.df.loc[index]['path'])
        events_feature = np.load(self.df.loc[index]['event_path'])
        eventfile_name = self.df.loc[index]['event_path'].split('/')[-1]
        eventfile_name = eventfile_name[:-16]
        
        if self.test_mode == False:
            # clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
            events_feature, events_length = tools.process_feat(events_feature, self.clip_dim)
            # clip_feature, clip_length, sampled_indices, sampled_probabilities = tools.process_eventfeat(eventfile_name, clip_feature, self.clip_dim, is_random=False)
            # events_feature, events_length, sampled_indices, sampled_probabilities = tools.process_eventfeat(eventfile_name, events_feature, self.clip_dim, is_random=False)    
        else:
            # clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)
            events_feature,events_length = tools.process_split(events_feature, self.clip_dim)

        # clip_feature = torch.tensor(clip_feature)
        events_feature = torch.tensor(events_feature)
        clip_label = self.df.loc[index]['label']

        if self.test_mode == False:
            return clip_label, events_feature, events_length# , sampled_indices, sampled_probabilities
            # return clip_feature, clip_label, clip_length, events_feature, events_length, sampled_indices, sampled_probabilities
        else:
            return clip_label, events_feature, events_length

class XDDataset(data.Dataset):
    def __init__(self, clip_dim: int, file_path: str, test_mode: bool, label_map: dict):
        self.df = pd.read_csv(file_path)
        self.clip_dim = clip_dim
        self.test_mode = test_mode
        self.label_map = label_map
        
    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, index):
        clip_feature = np.load(self.df.loc[index]['path'])
        if self.test_mode == False:
            clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        clip_label = self.df.loc[index]['label']
        return clip_feature, clip_label, clip_length
