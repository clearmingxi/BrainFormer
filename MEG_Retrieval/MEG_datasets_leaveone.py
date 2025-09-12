import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import clip
from torch.nn import functional as F
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import requests
from scipy.fft import fft, ifft
import pickle

import os
cuda_device_count = torch.cuda.device_count()
print(cuda_device_count)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
# vlmodel, preprocess = clip.load("ViT-B/32", device=device)
model_type = 'ViT-H-14'
import open_clip
vlmodel, preprocess_train, feature_extractor = open_clip.create_model_and_transforms(
    model_type, pretrained='/home/u202432805039/Database/BCI/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin', precision='fp32', device = device)

tokenizer = open_clip.get_tokenizer(model_type)

import json

# Load the configuration from the JSON file
config_path = "data_config.json"
with open(config_path, "r") as config_file:
    config = json.load(config_file)

# Access the paths from the config
data_path = config["data_path"]
img_directory_training = config["img_directory_training"]
img_directory_test = config["img_directory_test"]

def perturb_meg_in_frequency(meg_data, perturbation_type='none', cutoff_freq=30, sample_rate=200):

    if perturbation_type == 'none':
        return meg_data

    meg_fft = fft(meg_data, axis=-1)
    n_time_points = meg_data.shape[-1]
    freqs = np.fft.fftfreq(n_time_points, d=1/sample_rate)
    
    if perturbation_type == 'lowpass':
        meg_fft[:, np.abs(freqs) > cutoff_freq] = 0
    elif perturbation_type == 'highpass':
        meg_fft[:, np.abs(freqs) < cutoff_freq] = 0
    elif perturbation_type == 'bandstop':
        band = [8, 13]
        meg_fft[:, (np.abs(freqs) >= band[0]) & (np.abs(freqs) <= band[1])] = 0
    
    perturbed_meg = np.real(ifft(meg_fft, axis=-1))
    return perturbed_meg.astype(np.float32)

class MEGDataset(Dataset):

    def __init__(self, data_path, exclude_subject=None, subjects=None, train=True, time_window=[0, 1.0], classes = None, pictures = None, val_size=None,
                 perturbation_type='none', cutoff_freq=30, sample_rate=200):
        self.data_path = data_path
        self.train = train
        self.subject_list = os.listdir(data_path)
        self.subjects = self.subject_list if subjects is None else subjects
        self.n_sub = len(self.subjects)
        self.time_window = time_window
        self.n_cls = 1654 if train else 200
        self.classes = classes
        self.pictures = pictures
        self.exclude_subject = exclude_subject  
        self.val_size = val_size
        self.perturbation_type = perturbation_type
        self.cutoff_freq = cutoff_freq
        self.sample_rate = sample_rate
        # assert any subjects in subject_list
        assert any(sub in self.subject_list for sub in self.subjects)

        self.data, self.labels, self.text, self.img = self.load_data()
        
        self.data = self.extract_meg(self.data, time_window)
        
        
        if self.classes is None and self.pictures is None:
            # Try to load the saved features if they exist
            features_filename = os.path.join(f'{model_type}_features_train.pt') if self.train else os.path.join(f'{model_type}_features_test.pt')
            
            if os.path.exists(features_filename) :
                saved_features = torch.load(features_filename)
                self.text_features = saved_features['text_features']
                self.img_features = saved_features['img_features']
            else:
                self.text_features = self.Textencoder(self.text)
                self.img_features = self.ImageEncoder(self.img)
                torch.save({
                    'text_features': self.text_features.cpu(),
                    'img_features': self.img_features.cpu(),
                }, features_filename)
        else:
            self.text_features = self.Textencoder(self.text)
            self.img_features = self.ImageEncoder(self.img)
            
    def load_data(self):
        data_list = []
        label_list = []
        texts = []
        images = []
        
        if self.train:
            directory = img_directory_training
        else:
            directory = img_directory_test
        
        dirnames = [d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]
        dirnames.sort()
        
        if self.classes is not None:
            dirnames = [dirnames[i] for i in self.classes]

        for dir in dirnames:
            try:
                idx = dir.index('_')
                description = dir[idx+1:]  
            except ValueError:
                print(f"Skipped: {dir} due to no '_' found.")
                continue
                
            new_description = f"This picture is {description}"
            texts.append(new_description)

        if self.train:
            img_directory = img_directory_training  
        else:
            img_directory = img_directory_test
        
        all_folders = [d for d in os.listdir(img_directory) if os.path.isdir(os.path.join(img_directory, d))]
        all_folders.sort()  

        if self.classes is not None and self.pictures is not None:
            images = []  
            for i in range(len(self.classes)):
                class_idx = self.classes[i]
                pic_idx = self.pictures[i]
                if class_idx < len(all_folders):
                    folder = all_folders[class_idx]
                    folder_path = os.path.join(img_directory, folder)
                    all_images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    all_images.sort()
                    if pic_idx < len(all_images):
                        images.append(os.path.join(folder_path, all_images[pic_idx]))
        elif self.classes is not None and self.pictures is None:
            images = []  
            for i in range(len(self.classes)):
                class_idx = self.classes[i]
                if class_idx < len(all_folders):
                    folder = all_folders[class_idx]
                    folder_path = os.path.join(img_directory, folder)
                    all_images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    all_images.sort()
                    images.extend(os.path.join(folder_path, img) for img in all_images)
        elif self.classes is None:
            images = []  
            for folder in all_folders:
                folder_path = os.path.join(img_directory, folder)
                all_images = [img for img in os.listdir(folder_path) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]
                all_images.sort()  
                images.extend(os.path.join(folder_path, img) for img in all_images)
        else:
            print("Error")
            
        print("self.subjects", self.subjects)
        print("exclude_subject", self.exclude_subject)
        for subject in self.subjects:
            if self.train:
                if subject == self.exclude_subject:  
                    continue            
                file_name = 'preprocessed_meg_training.pkl'
                file_path = os.path.join(self.data_path, subject, file_name)
                
                with open(file_path, 'rb') as f:
                    data_dict = pickle.load(f)
                
                if not hasattr(self, 'ch_names'):
                    ch_names = data_dict['ch_names']
                    if isinstance(ch_names, list):
                        self.ch_names = ch_names
                    else:
                        self.ch_names = ch_names.tolist()
                    print(f"Channel names loaded. Total {len(self.ch_names)} channels.")
                
                meg_data = data_dict['meg_data']
                preprocessed_meg_data = torch.from_numpy(meg_data).float()
                
                times = torch.from_numpy(data_dict['times']).detach()
                n_classes = 1654  
                samples_per_class = 12 
                
                if self.classes is not None and self.pictures is not None:
                    for c, p in zip(self.classes, self.pictures):
                        if c < n_classes and p < samples_per_class:
                            meg_data_class = preprocessed_meg_data[c, p:p+1, 0, :, :]
                            labels = torch.full((1,), c, dtype=torch.long).detach()  
                            data_list.append(meg_data_class)
                            label_list.append(labels)  

                elif self.classes is not None and self.pictures is None:
                    for c in self.classes:
                        if c < n_classes:
                            meg_data_class = preprocessed_meg_data[c, :, 0, :, :]
                            labels = torch.full((samples_per_class,), c, dtype=torch.long).detach()  
                            data_list.append(meg_data_class)
                            label_list.append(labels)

                else:
                    for i in range(n_classes):
                        meg_data_class = preprocessed_meg_data[i, :, 0, :, :]
                        labels = torch.full((samples_per_class,), i, dtype=torch.long).detach()  
                        data_list.append(meg_data_class)
                        label_list.append(labels)
                 
            else:
                if subject == self.exclude_subject or self.exclude_subject==None:  
                    file_name = 'preprocessed_meg_zs_test.pkl'
                    file_path = os.path.join(self.data_path, subject, file_name)
                    
                    with open(file_path, 'rb') as f:
                        data_dict = pickle.load(f)
                    
                    if not hasattr(self, 'ch_names'):
                        ch_names = data_dict['ch_names']
                        if isinstance(ch_names, list):
                            self.ch_names = ch_names
                        else:
                            self.ch_names = ch_names.tolist()
                        print(f"Channel names loaded. Total {len(self.ch_names)} channels.")
                    
                    meg_data = data_dict['meg_data']
                    preprocessed_meg_data = torch.from_numpy(meg_data).float()
                    times = torch.from_numpy(data_dict['times']).detach()
                    n_classes = 200 
                    
                    samples_per_class = 12  

                    for i in range(n_classes):
                        if self.classes is not None and i not in self.classes:  
                            continue
                        meg_data_class = preprocessed_meg_data[i, 0, :, :, :]  # (12, 271, 201)
                        meg_data_class = torch.mean(meg_data_class, dim=0)  # (271, 201)
                        labels = torch.full((1,), i, dtype=torch.long).detach()
                        data_list.append(meg_data_class)
                        label_list.append(labels)
                else:
                    continue
        
        if self.train:
            data_tensor = torch.cat(data_list, dim=0).view(-1, *data_list[0].shape[1:])                 
            print("data_tensor", data_tensor.shape)
        else:           
            data_tensor = torch.stack(data_list, dim=0)  
            print("data_tensor", data_tensor.shape)
        
        label_tensor = torch.cat(label_list, dim=0)
        
        if self.train:
            if self.classes is not None and self.pictures is None:
                pass  
            elif self.classes is None:
                pass  
                
            if self.classes is not None:
                unique_values = list(label_tensor.numpy())
                lis = []
                for i in unique_values:
                    if i not in lis:
                        lis.append(i)
                unique_values = torch.tensor(lis)        
                mapping = {val.item(): index for index, val in enumerate(unique_values)}   
                label_tensor = torch.tensor([mapping[val.item()] for val in label_tensor], dtype=torch.long)
        else:
            pass      
                    
        self.times = times

        print(f"Data tensor shape: {data_tensor.shape}, label tensor shape: {label_tensor.shape}, text length: {len(texts)}, image length: {len(images)}")
        
        return data_tensor, label_tensor, texts, images

    def extract_meg(self, meg_data, time_window):
        start, end = time_window
        # Get the indices of the times within the specified window
        indices = (self.times >= start) & (self.times <= end)
        extracted_data = meg_data[..., indices]
        return extracted_data
    
    def Textencoder(self, text):   
        text_inputs = tokenizer(text).to(device)
        
        with torch.no_grad():
            text_features = vlmodel.encode_text(text_inputs)
        
        text_features = F.normalize(text_features, dim=-1).detach()
        return text_features
        
    def ImageEncoder(self,images):
        batch_size = 20  
        image_features_list = []
      
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            image_inputs = torch.stack([preprocess_train(Image.open(img).convert("RGB")) for img in batch_images]).to(device)

            with torch.no_grad():
                batch_image_features = vlmodel.encode_image(image_inputs)
                batch_image_features /= batch_image_features.norm(dim=-1, keepdim=True)

            image_features_list.append(batch_image_features)

        image_features = torch.cat(image_features_list, dim=0)
        
        return image_features
    
    def __getitem__(self, index):
        x = self.data[index]
        label = self.labels[index]
        
        if self.perturbation_type != 'none':
            x_np = x.cpu().numpy() if isinstance(x, torch.Tensor) else x
            x_np = perturb_meg_in_frequency(
                x_np,
                perturbation_type=self.perturbation_type,
                cutoff_freq=self.cutoff_freq,
                sample_rate=self.sample_rate
            )
            x = torch.from_numpy(x_np)
        
        if self.pictures is None:
            if self.classes is None:
                if self.train:
                    index_n_sub_train = self.n_cls * 12
                    text_index = (index % index_n_sub_train) // 12
                    img_index = (index % index_n_sub_train) // 1  
                else:
                    index_n_sub_test = self.n_cls * 1
                    text_index = (index % index_n_sub_test) // 1
                    img_index = (index % index_n_sub_test) // 1
            else:
                if self.train:
                    index_n_sub_train = len(self.classes) * 12
                    text_index = (index % index_n_sub_train) // 12
                    img_index = (index % index_n_sub_train) // 1
                else:
                    index_n_sub_test = len(self.classes) * 1
                    text_index = (index % index_n_sub_test) // 1
                    img_index = (index % index_n_sub_test) // 1
        else:
            if self.classes is None:
                if self.train:
                    index_n_sub_train = self.n_cls * 1
                    text_index = (index % index_n_sub_train) // 1
                    img_index = (index % index_n_sub_train) // 1
                else:
                    index_n_sub_test = self.n_cls * 1
                    text_index = (index % index_n_sub_test) // 1
                    img_index = (index % index_n_sub_test) // 1
            else:
                if self.train:
                    index_n_sub_train = len(self.classes) * 1
                    text_index = (index % index_n_sub_train) // 1
                    img_index = (index % index_n_sub_train) // 1
                else:
                    index_n_sub_test = len(self.classes) * 1
                    text_index = (index % index_n_sub_test) // 1
                    img_index = (index % index_n_sub_test) // 1
        
        text = self.text[text_index]
        img = self.img[img_index]
        
        text_features = self.text_features[text_index]
        img_features = self.img_features[img_index]
        
        return x, label, text, text_features, img, img_features

    def __len__(self):
        return self.data.shape[0]

    def get_all_test_data_for_erp(self):
        if self.train:
            raise ValueError("ERP analysis should be done on test data.")
        return self.data.cpu().numpy(), self.labels.cpu().numpy()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--insubject", action="store_true")
    parser.add_argument("--perturbation_type", type=str, default="none")
    parser.add_argument("--cutoff_freq", type=int, default=30)
    args = parser.parse_args()

    subjects = ['sub-01', 'sub-02', 'sub-03', 'sub-04']  
    sub = 'sub-01'

    if args.insubject:
        train_dataset = MEGDataset(
            args.data_path, subjects=[sub], train=True,
            perturbation_type=args.perturbation_type, cutoff_freq=args.cutoff_freq
        )
        test_dataset = MEGDataset(
            args.data_path, subjects=[sub], train=False,
            perturbation_type=args.perturbation_type, cutoff_freq=args.cutoff_freq
        )
    else:
        train_dataset = MEGDataset(
            args.data_path, exclude_subject=sub, subjects=subjects, train=True,
            perturbation_type=args.perturbation_type, cutoff_freq=args.cutoff_freq
        )
        test_dataset = MEGDataset(
            args.data_path, subjects=[sub], train=False,
            perturbation_type=args.perturbation_type, cutoff_freq=args.cutoff_freq
        )

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

    i = 0
    x, label, text, text_features, img, img_features = test_dataset[i]
    print(f"Index {i}, Label: {label}, text: {text}")
    print(f"MEG data shape: {x.shape}")



