import os
import csv
import torch
import random
import numpy as np
from collections import Counter
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold

def readCSV(filename):
    lines = []
    with open(filename, "r") as f:
        csvreader = csv.reader(f)
        for line in csvreader:
            lines.append(line)
    return lines

def get_patient_label(csv_file):
    patients_list=[]
    labels_list=[]
    label_file = readCSV(csv_file)
    # label.csv: one row per slide, "slide_id,label" with label 0 = Basal, 1 = LumA, 2 = LumB; an optional header row is skipped
    if len(label_file) > 0 and not str(label_file[0][1]).strip().isdigit():
        label_file = label_file[1:]
    for i in range(0, len(label_file)):
        patients_list.append(label_file[i][0])
        labels_list.append(label_file[i][1])
    a=Counter(labels_list)
    print("patient_len:{} label_len:{}".format(len(patients_list), len(labels_list)))
    print("all_counter:{}".format(dict(a)))
    return np.array(patients_list,dtype=object), np.array(labels_list,dtype=object)

def data_split(full_list, ratio, shuffle=True,label=None,label_balance_val=True):
    """
    Split the training indices of one fold into a checkpoint-selection (validation) subset and a training subset.
    :param full_list: indices of the training partition of the current fold
    :param ratio: fraction of the training partition reserved for checkpoint selection (e.g., 0.1)
    :param shuffle: shuffle before splitting (uses the global seed set in main.py)
    :param label: labels of all patients, used for class-stratified selection
    :param label_balance_val: if True, the validation subset preserves the class distribution of the training partition
    :return: (val_indices, train_indices)
    """
    full_list = np.array(full_list)
    if label_balance_val and label is not None:
        # stratified selection; the original version left val_set/train_set undefined in this branch
        _label = label[full_list]
        val_set, train_set = [], []
        for _l in np.unique(_label):
            _list = full_list[_label == _l].copy()
            # 10% of each class, rounded down (as in the reported experiments)
            offset = int(len(_list) * ratio)
            if shuffle:
                random.shuffle(_list)
            val_set.extend(_list[:offset])
            train_set.extend(_list[offset:])
        return np.array(val_set, dtype=int), np.array(train_set, dtype=int)

    n_total = len(full_list)
    offset = int(n_total * ratio)
    if n_total == 0 or offset < 1:
        return np.array([], dtype=int), full_list
    full_list = full_list.copy()
    if shuffle:
        random.shuffle(full_list)
    return full_list[:offset], full_list[offset:]


def get_kflod(k, patients_array, labels_array,val_ratio=False,label_balance_val=True):
    if k > 1:
        skf = StratifiedKFold(n_splits=k)
    else:
        raise NotImplementedError
    train_patients_list = []
    train_labels_list = []
    test_patients_list = []
    test_labels_list = []
    val_patients_list = []
    val_labels_list = []
    for train_index, test_index in skf.split(patients_array, labels_array):
        if val_ratio != 0.:
            val_index,train_index = data_split(train_index,val_ratio,True,labels_array,label_balance_val)
            x_val, y_val = patients_array[val_index], labels_array[val_index]
        else:
            x_val, y_val = [],[]
        x_train, x_test = patients_array[train_index], patients_array[test_index]
        y_train, y_test = labels_array[train_index], labels_array[test_index]

        train_patients_list.append(x_train)
        train_labels_list.append(y_train)
        test_patients_list.append(x_test)
        test_labels_list.append(y_test)
        val_patients_list.append(x_val)
        val_labels_list.append(y_val)
        
    # print("get_kflod.type:{}".format(type(np.array(train_patients_list))))
    return np.array(train_patients_list,dtype=object), np.array(train_labels_list,dtype=object), np.array(test_patients_list,dtype=object), np.array(test_labels_list,dtype=object),np.array(val_patients_list,dtype=object), np.array(val_labels_list,dtype=object)

class WSIFeatureDataset(Dataset):
    """Slide-level feature bags. Each item is one WSI: features are loaded from <root>/pt/<slide_id>.pt and
    labels (0 = Basal, 1 = LumA, 2 = LumB) are read from <root>/label.csv. Used for all cohorts (CPC, TCGA-PRAD, NADT-PRAD)."""

    def __init__(self, file_name, file_label,root,persistence=False,keep_same_psize=0,is_train=False):
        """
        Args
        :param images: 
        :param transform: optional transform to be applied on a sample
        """
        super(WSIFeatureDataset, self).__init__()
        self.file_name = file_name
        self.file_name_list  = [str(_p) for _p in self.file_name]
        self.slide_label = file_label
        self.slide_label = [int(_l) for _l in self.slide_label]
        self.size = len(self.file_name)
        self.root = root
        self.persistence = persistence
        self.keep_same_psize = keep_same_psize
        self.is_train = is_train

        if persistence:
            self.feats = [ torch.load(os.path.join(root,'pt', _f+'.pt')) for _f in file_name ]

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        """
        Args
        :param idx: the index of item
        :return: image and its label
        """
        if self.persistence:
            features = self.feats[idx]
        else:
            dir_path = os.path.join(self.root,"pt")

            file_path = os.path.join(dir_path, self.file_name[idx]+'.pt')
            features = torch.load(file_path)

        label = int(self.slide_label[idx])
        patient_name = self.file_name_list[idx]

        return features , label , patient_name


# Backward-compatible alias (the experiments were originally run with this class name)
C16Dataset = WSIFeatureDataset
