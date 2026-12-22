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
        if self.test_mode:
            event = np.load(self.df.loc[index]['event_path'], allow_pickle=False)
            event, length = tools.process_split(event, self.clip_dim)
            return 0, self.df.loc[index]['label'], 0, torch.tensor(event), length
        clip_feature = np.load(self.df.loc[index]['path'])
        events_feature = np.load(self.df.loc[index]['event_path'])
        eventfile_name = self.df.loc[index]['event_path'].split('/')[-1]
        eventfile_name = eventfile_name[:-16]
        
        if self.test_mode == False:
            # clip_feature, clip_length = tools.process_feat(clip_feature, self.clip_dim)
            # events_feature, events_length = tools.process_feat(events_feature, self.clip_dim)
            clip_feature, clip_length, sampled_indices, sampled_probabilities = tools.process_eventfeat(eventfile_name, clip_feature, self.clip_dim, is_random=False)
            events_feature, events_length, sampled_indices, sampled_probabilities = tools.process_eventfeat(eventfile_name, events_feature, self.clip_dim, is_random=False)    
        else:
            clip_feature, clip_length = tools.process_split(clip_feature, self.clip_dim)
            events_feature,events_length = tools.process_split(events_feature, self.clip_dim)

        clip_feature = torch.tensor(clip_feature)
        events_feature = torch.tensor(events_feature)
        clip_label = self.df.loc[index]['label']

        if self.test_mode == False:
            # return clip_feature, clip_label, clip_length, events_feature, events_length
            return clip_feature, clip_label, clip_length, events_feature, events_length, sampled_indices, sampled_probabilities
        else:
            return clip_feature, clip_label, clip_length, events_feature, events_length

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

class Dataset(data.Dataset):
    def __init__(self, list_path, text, abnormal: bool = True, test: bool = True, video_len: int = 256):
        self.test = test
        self.text = text
        self.abnormal = abnormal
        self.video_len = video_len
        self.lists = pd.read_csv(list_path)
        if self.test == False and self.abnormal == True:
            self.lists = self.lists.loc[self.lists['label'] != 'Normal']
            self.lists = self.lists.reset_index()
        elif self.test == False and self.abnormal == False:
            self.lists = self.lists.loc[self.lists['label'] == 'Normal']
            self.lists = self.lists.reset_index()
    
    def __len__(self):
        return self.lists.shape[0]
    
    def __getitem__(self, index):
        feature = np.load(self.lists.loc[index]['fullpath'])
        st_features = np.load(self.lists.loc[index]['stpath'])
        label_text = self.lists.loc[index]['label']
        length = torch.tensor(st_features.shape[0])
        feature = torch.tensor(feature)
        st_features = torch.tensor(st_features)
        if self.test == True:
            st5_features = np.load(self.lists.loc[index]['stpath_2'])
            st5_features = torch.tensor(st5_features)
            return test_process(feature, st_features), st_features, length, st5_features
        else:
            length = length if length < self.video_len else torch.tensor(self.video_len)
            return preprocess(feature, self.video_len), preprocess(st_features, self.video_len), get_label_vector(label_text, self.text), length

def test_process(x, st_x):
    if x.shape[0] == st_x.shape[0]:
        return x
    else:
        return x[0:st_x.shape[0]]


