import os
import sys

import torch
import torch.optim as optim
from torch.nn import CrossEntropyLoss
from torch.nn import functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
import argparse

os.environ["WANDB_API_KEY"] = "KEY"
os.environ["WANDB_MODE"] = 'offline'
from itertools import combinations

import clip
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torchvision.transforms as transforms
import tqdm
from eegdatasets import EEGDataset

from einops.layers.torch import Rearrange, Reduce

from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset
import random
from util import wandb_logger
from braindecode.models import EEGNetv4, ATCNet, EEGConformer, EEGITNet, ShallowFBCSPNet
import csv
from torch import Tensor
import itertools
import math
import re
from subject_layers.Transformer_EncDec import Encoder, EncoderLayer
from subject_layers.SelfAttention_Family import FullAttention, AttentionLayer
from subject_layers.Embed import DataEmbedding
import numpy as np
from loss import ClipLoss
import argparse
from torch import nn
from torch.optim import AdamW
from efficient_encoder import EfficientEEGEncoderV2
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import json
from analysis_attention import analyze_all_head_concentration
from atm_encoder import ATMS
from nice_adapter import NICE_Base, NICE_SA, NICE_GNN, NICE_Transformer, NICE_Hybrid
import copy 
    
class EfficientEncoder(nn.Module):
    def __init__(self, config, num_channels=63, sequence_length=250, num_subjects=10, num_features=64, num_latents=1024, num_blocks=1):
        super().__init__()
        self.encoder = EfficientEEGEncoderV2(
            config=config,
            input_shape=(num_channels, sequence_length),
            d_model=num_latents,
            num_subjects=num_subjects,
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.loss_func = ClipLoss()
    
    def forward(self, x, subject_ids):
        return self.encoder(x, subject_ids, return_dict=False)


def extract_id_from_string(s):
    match = re.search(r'\d+$', s)
    if match:
        extracted_id = int(match.group())
        return max(0, min(extracted_id - 1, 9))
    return 0 

def train_model_fixed(sub, eeg_model, dataloader, optimizer, device, text_features_all, img_features_all, config):
    eeg_model.train()
    text_features_all = text_features_all.to(device).float()
    img_features_all = (img_features_all[::10]).to(device).float()
    total_loss = 0
    correct = 0
    total = 0
    alpha = 0.99
    
    for batch_idx, (eeg_data, labels, text, text_features, img, img_features) in enumerate(dataloader):
        eeg_data = eeg_data.to(device)
        text_features = text_features.to(device).float()
        img_features = img_features.to(device).float()
        labels = labels.to(device)
        
        if torch.any(labels >= img_features_all.size(0)) or torch.any(labels < 0):
            print(f"Warning: Label out of range. Labels: {labels}, Max allowed: {img_features_all.size(0)-1}")
            continue
        
        optimizer.zero_grad()
        
        batch_size = eeg_data.size(0)
        subject_ids = None if (not config.insubject) else torch.full((batch_size,), extract_id_from_string(sub), dtype=torch.long, device=device)
        eeg_features = eeg_model(eeg_data, subject_ids).float()

        logit_scale = eeg_model.logit_scale
        
        img_loss = eeg_model.loss_func(eeg_features, img_features, logit_scale)
        text_loss = eeg_model.loss_func(eeg_features, text_features, logit_scale)
        loss = alpha * img_loss + (1 - alpha) * text_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
        for idx, label in enumerate(labels):
            label_item = label.item()
            if 0 <= label_item < img_features_all.size(0):
                logits_img = logit_scale * eeg_features[idx] @ img_features_all.T
                predicted_label = torch.argmax(logits_img).item()
                
                if predicted_label == label_item:
                    correct += 1
            total += 1
        
        del eeg_data, eeg_features, img_features
    
    average_loss = total_loss / max(1, batch_idx + 1)
    accuracy = correct / max(1, total)
    return average_loss, accuracy, None

def evaluate_model_fixed(sub, eeg_model, dataloader, device, text_features_all, img_features_all, k, config):
    eeg_model.eval()
    text_features_all = text_features_all.to(device).float()
    img_features_all = img_features_all.to(device).float()
    total_loss = 0
    correct = 0
    total = 0
    alpha = 0.99
    top5_correct_count = 0
    retrieval_results = [] 

    num_classes = img_features_all.size(0)
    all_labels = set(range(num_classes))
    
    with torch.no_grad():
        for batch_idx, (eeg_data, labels, text, text_features, img, img_features) in enumerate(dataloader):
            eeg_data = eeg_data.to(device)
            text_features = text_features.to(device).float()
            labels = labels.to(device)
            img_features = img_features.to(device).float()
            
            if torch.any(labels >= num_classes) or torch.any(labels < 0):
                print(f"Warning: Label out of range in evaluation. Labels: {labels}, Max allowed: {num_classes-1}")
                continue
            
            batch_size = eeg_data.size(0)
            subject_ids = None if (not config.insubject) else torch.full((batch_size,), extract_id_from_string(sub), dtype=torch.long, device=device)
            
            if subject_ids is not None:
                subject_ids = torch.clamp(subject_ids, 0, 9)
            
            eeg_features = eeg_model(eeg_data, subject_ids)

            logit_scale = eeg_model.logit_scale 
            
            img_loss = eeg_model.loss_func(eeg_features, img_features, logit_scale)
            text_loss = eeg_model.loss_func(eeg_features, text_features, logit_scale)
            loss = img_loss*alpha + text_loss*(1-alpha)
            total_loss += loss.item()
            
            for idx, label in enumerate(labels):
                label_item = label.item()
                
                if not (0 <= label_item < num_classes):
                    continue
                
                if k == 200:
                    selected_classes = list(range(min(200, num_classes)))
                    selected_img_features = img_features_all[:len(selected_classes)]
                else:
                    possible_classes = [i for i in range(num_classes) if i != label_item]
                    if len(possible_classes) < k-1:
                        selected_classes = list(range(num_classes))
                    else:
                        selected_classes = random.sample(possible_classes, k-1) + [label_item]
                    selected_img_features = img_features_all[selected_classes]
                
                logits_img = logit_scale * eeg_features[idx] @ selected_img_features.T
                predicted_idx = torch.argmax(logits_img).item()
                predicted_label = selected_classes[predicted_idx]
                
                topk = min(5, logits_img.shape[0])
                topk_scores, topk_indices_in_selection = torch.topk(logits_img, topk, largest=True)
                topk_global_indices = [selected_classes[i] for i in topk_indices_in_selection.tolist()]
                retrieval_results.append({
                    'ground_truth_label': label.item(),
                    'topk_predicted_labels': topk_global_indices,
                    'topk_scores': topk_scores.cpu().numpy().tolist()
                })

                if predicted_label == label_item:
                    correct += 1
                
                if k >= 5:
                    _, top5_indices = torch.topk(logits_img, min(5, k), largest=True)
                    if label_item in [selected_classes[i] for i in top5_indices.tolist()]:
                        top5_correct_count += 1
                
                total += 1
            
            del eeg_data, eeg_features, img_features
    
    average_loss = total_loss / max(1, batch_idx + 1)
    accuracy = correct / max(1, total)
    top5_acc = top5_correct_count / max(1, total) if k >= 5 else 0
    
    return average_loss, accuracy, top5_acc, retrieval_results

def main_train_loop(sub, current_time, eeg_model, train_dataloader, test_dataloader, optimizer, device, text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, config, logger=None):
    logger = wandb_logger(config) if logger else None
    logger.watch(eeg_model,logger) 
    train_losses, train_accuracies = [], []
    test_losses, test_accuracies = [], []
    v2_accs = []
    v4_accs = []
    v10_accs = []

    best_accuracy = 0.0
    best_model_weights = None
    best_epoch_info = {}
    results = []  # List to store results for each epoch
    
    for epoch in range(config.epochs):
        # Train the model
        train_loss, train_accuracy, features_tensor = train_model_fixed(sub, eeg_model, train_dataloader, optimizer, device, text_features_train_all, img_features_train_all, config=config)
        if (epoch +1) % 5 == 0:                    
            # Get the current time and format it as a string (e.g., '2024-01-17_15-30-00')                  
            if config.insubject==True:       
                os.makedirs(f"./models/contrast/{config.encoder_type}/{sub}/{current_time}", exist_ok=True)             
                file_path = f"./models/contrast/{config.encoder_type}/{sub}/{current_time}/{epoch+1}.pth"
                torch.save(eeg_model.state_dict(), file_path)            
            else:                
                os.makedirs(f"./models/contrast/across/{config.encoder_type}/{current_time}", exist_ok=True)             
                file_path = f"./models/contrast/across/{config.encoder_type}/{current_time}/{epoch+1}.pth"
                torch.save(eeg_model.state_dict(), file_path)
            print(f"model saved in {file_path}!")
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)

        total_norm = 0.0
        for param in eeg_model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2).item()
                total_norm += param_norm ** 2
        total_norm = total_norm ** 0.5
        print(f"Total grad norm: {total_norm:.6f}")

        # Evaluate the model
        test_loss, test_accuracy, top5_acc, retrieval_results = evaluate_model_fixed(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k=200, config=config)
        _, v2_acc, _, _ = evaluate_model_fixed(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k=2, config=config)
        _, v4_acc, _, _ = evaluate_model_fixed(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k=4, config=config)
        _, v10_acc, _, _ = evaluate_model_fixed(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k=10, config=config)
        _, v50_acc, v50_top5_acc, _ = evaluate_model_fixed(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k=50, config=config)
        _, v100_acc, v100_top5_acc, _ = evaluate_model_fixed(sub, eeg_model, test_dataloader, device, text_features_test_all, img_features_test_all, k=100, config=config)
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)
        v2_accs.append(v2_acc)
        v4_accs.append(v4_acc)
        v10_accs.append(v10_acc)
        
        # Append results for this epoch
        epoch_results = {
        "epoch": epoch + 1,
        # "train_loss": train_loss,
        # "train_accuracy": train_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "v2_acc": v2_acc,
        "v4_acc": v4_acc,
        "v10_acc": v10_acc,
        "top5_acc":top5_acc,
        "v50_acc": v50_acc,
        "v100_acc": v100_acc,
        "v50_top5_acc":v50_top5_acc,
        "v100_top5_acc": v100_top5_acc
        }

        results.append(epoch_results)
        # If the test accuracy of the current epoch is the best, save the model and related information
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            # best_model_weights = model.state_dict().copy()
            
            best_epoch_info = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "v2_acc":v2_acc,
                "v4_acc":v4_acc,
                "v10_acc":v10_acc
            }
        logger.log({
            "Train Loss": train_loss,
            "Train Accuracy": train_accuracy,
            "Test Loss": test_loss,
            "Test Accuracy": test_accuracy,
            "v2 Accuracy": v2_acc,
            "v4 Accuracy": v4_acc,
            "v10 Accuracy": v10_acc,
            "Epoch": epoch
        })

        print(f"Epoch {epoch + 1}/{config.epochs} - Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}, Top5 Accuracy: {top5_acc:.4f}")
        print(f"Epoch {epoch + 1}/{config.epochs} - v2 Accuracy:{v2_acc} - v4 Accuracy:{v4_acc} - v10 Accuracy:{v10_acc} - v50 Accuracy:{v50_acc} - v100 Accuracy:{v100_acc}")
  
    # # Load the best model weights
    # model.load_state_dict(best_model_weights)

    # # # Save the best model
    # torch.save(model.state_dict(), '{train_pos_img_text}.pth')

    # Create 5 subplots
    fig, axs = plt.subplots(3, 2, figsize=(10, 15))

    # Loss curve
    axs[0, 0].plot(train_losses, label='Train Loss')
    axs[0, 0].plot(test_losses, label='Test Loss')
    axs[0, 0].legend()
    axs[0, 0].set_title("Loss Curve")

    # Overall accuracy curve
    axs[0, 1].plot(train_accuracies, label='Train Accuracy')
    axs[0, 1].plot(test_accuracies, label='Test Accuracy')
    axs[0, 1].legend()
    axs[0, 1].set_title("Accuracy Curve")

    # The following are the three new plots you added, assuming you've already calculated the corresponding accuracies
    # 2-class accuracy plot
    axs[1, 0].plot(v2_accs, label='2-class Accuracy')
    axs[1, 0].legend()
    axs[1, 0].set_title("2-Class Accuracy Curve")

    # 4-class accuracy plot
    axs[1, 1].plot(v4_accs, label='4-class Accuracy')
    axs[1, 1].legend()
    axs[1, 1].set_title("4-Class Accuracy Curve")

    # 10-class accuracy plot
    axs[2, 0].plot(v10_accs, label='10-class Accuracy')
    axs[2, 0].legend()
    axs[2, 0].set_title("10-Class Accuracy Curve")

    # Construct the string information for annotation
    info_text = (f"Best Model Info (from Epoch {best_epoch_info['epoch']}):\n"
                f"Train Loss: {best_epoch_info['train_loss']:.4f}\n"
                f"Train Accuracy: {best_epoch_info['train_accuracy']:.4f}\n"
                f"Test Loss: {best_epoch_info['test_loss']:.4f}\n"
                f"Test Accuracy: {best_epoch_info['test_accuracy']:.4f}\n"
                f"v2_acc:{best_epoch_info['v2_acc']:.4f}\n"
                f"v4_acc:{best_epoch_info['v4_acc']:.4f}\n"
                f"v10_acc:{best_epoch_info['v10_acc']:.4f}")

    axs[2, 1].axis('off')  
    axs[2, 1].text(0.5, 0.5, info_text, fontsize=10, ha='center', va='center', transform=axs[2, 1].transAxes)

    plt.tight_layout()

    # Add main title
    plt.suptitle('pos_img_text', fontsize=16, y=1.05)
    plt.savefig('pos_img_text')
    logger.finish()
    return results

def get_all_embeddings(model, dataloader, device, subject_id=0):
    model.eval()
    all_embeddings = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            eeg_data, labels = batch[0].to(device), batch[1]
            batch_size = eeg_data.size(0)
            subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)
            embeddings = model(eeg_data, subject_ids=subject_ids)
            if isinstance(embeddings, (tuple, list)):
                embeddings = embeddings[0]
            all_embeddings.append(embeddings.cpu())
            all_labels.append(labels)
    return torch.cat(all_embeddings, dim=0).numpy(), torch.cat(all_labels, dim=0).numpy()

def plot_tsne(embeddings, labels, title="t-SNE of EEG Embeddings", filename="tsne_embeddings.png"):
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings)
    plt.figure(figsize=(8, 8))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=labels, cmap='tab20', s=10, alpha=0.7)
    plt.title(title)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.colorbar(scatter, label="Label")
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()
    print(f"t-SNE plot saved to {filename}")

def plot_tsne_with_superclass(embeddings, labels, title, filename, superclass_map_path="superclass_map.json"):
    with open(superclass_map_path, 'r') as f:
        class_to_superclass_name = json.load(f)
    
    unique_superclass_names = sorted(list(set(class_to_superclass_name.values())))
    superclass_name_to_id = {name: i for i, name in enumerate(unique_superclass_names)}

    superclass_labels = [superclass_name_to_id[class_to_superclass_name[str(int(l)+1)]] for l in labels]
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=superclass_labels, cmap='tab10', s=15, alpha=0.8)
    
    plt.title(title)
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")

    handles = [plt.Line2D([0], [0], marker='o', color='w', label=name, 
                          markerfacecolor=plt.cm.tab10(i / max(1, len(unique_superclass_names)-1)), markersize=10)
               for i, name in enumerate(unique_superclass_names)]
    plt.legend(handles=handles, title="Super-categories")

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"t-SNE plot with superclass saved to {filename}")

def visualize_attention(model, dataloader, device, subject_id, filename="attention_maps.png"):
    if not hasattr(model, "frequency_attention"):
        print("当前模型不支持注意力可视化，已跳过。")
        return

    model.eval()
    eeg_data, *_ = next(iter(dataloader))
    eeg_data = eeg_data.to(device)
    batch_size = eeg_data.size(0)
    subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)

    with torch.no_grad():
        embeddings, attn_info = model(eeg_data, subject_ids=subject_ids, return_attention=True)

    if isinstance(attn_info, dict):
        if "frequency_stream_attn" in attn_info:
            attn_weights = attn_info["frequency_stream_attn"]
        else:
            print("attn_info不含frequency_stream_attn，跳过可视化。")
            return
    else:
        attn_weights = attn_info

    if attn_weights.dim() == 4:      # [B, H, S, S]
        attn_weights_sample = attn_weights[0].cpu().numpy()
    elif attn_weights.dim() == 3:    # [H, S, S]
        attn_weights_sample = attn_weights.cpu().numpy()
    else:
        print("skip visualization due to unexpected attn_weights shape:", attn_weights.shape)
        return

    num_heads = attn_weights_sample.shape[0]
    fig, axes = plt.subplots(1, num_heads, figsize=(4*num_heads, 4))
    fig.suptitle("Attention Maps for Each Head")
    if num_heads == 1:
        axes = [axes]
    for i in range(num_heads):
        sns.heatmap(attn_weights_sample[i], ax=axes[i], cmap='viridis')
        axes[i].set_title(f"Head {i+1}")
        axes[i].set_xlabel("Key Positions (Patches)")
        axes[i].set_ylabel("Query Positions (Patches)")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Attention maps saved to {filename}")

def visualize_average_attention(model, dataloader, device, subject_id, filename="avg_attention_maps.png"):
    if not hasattr(model, "frequency_attention"):
        print("This model does not support average attention visualization.")
        return
    
    model.eval()
    total_attn_weights = None
    num_samples = 0

    for i, batch in enumerate(dataloader):
        if i * dataloader.batch_size > 100:
            break
        eeg_data = batch[0].to(device)
        batch_size = eeg_data.size(0)
        subject_ids = torch.full((batch_size,), subject_id, dtype=torch.long).to(device)
        with torch.no_grad():
            _, attn_info = model(eeg_data, subject_ids=subject_ids, return_attention=True)

        if isinstance(attn_info, dict):
            if "frequency_stream_attn" in attn_info:
                attn_weights = attn_info["frequency_stream_attn"]
            else:
                print("attn_info不含frequency_stream_attn，跳过该批。")
                continue
        else:
            attn_weights = attn_info

        if attn_weights.dim() == 4:       # [B, H, S, S]
            attn_sum = attn_weights.sum(dim=0)  # [H, S, S]
        elif attn_weights.dim() == 3:     # [H, S, S]
            attn_sum = attn_weights
        else:
            continue

        if total_attn_weights is None:
            total_attn_weights = attn_sum
        else:
            total_attn_weights += attn_sum
        num_samples += batch_size

    if total_attn_weights is None or num_samples == 0:
        print("Could not get attention weights.")
        return

    avg_attn_weights = total_attn_weights / num_samples
    avg_attn_weights = avg_attn_weights.cpu().numpy()
    num_heads = avg_attn_weights.shape[0]
    fig, axes = plt.subplots(1, num_heads, figsize=(5 * num_heads, 4))
    fig.suptitle(f"Averaged Attention Maps for each Head (Subject {subject_id+1})")
    if num_heads == 1: axes = [axes]
    for i in range(num_heads):
        sns.heatmap(avg_attn_weights[i], ax=axes[i], cmap='viridis')
        axes[i].set_title(f"Head {i+1}")
        axes[i].set_xlabel("Key Positions (Patches)")
        axes[i].set_ylabel("Query Positions (Patches)")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Averaged attention maps saved to {filename}")

    npy_path = filename.replace('.png', '.npy')
    np.save(npy_path, avg_attn_weights)
    print(f"Averaged attention weights array saved to {npy_path}")

    print("\n--- Analyzing Diagonal Concentration ---")
    analyze_all_head_concentration(avg_attn_weights, k=2)

import datetime

def main():
    # Use argparse to parse the command-line arguments
    parser = argparse.ArgumentParser(description='EEG Transformer Training Script')
    parser.add_argument('--data_path', type=str, default="/home/u202432805039/Database/BCI/EEG_Image_decode/Preprocessed_data_250Hz", help='Path to the EEG dataset')
    parser.add_argument('--output_dir', type=str, default='./outputs/contrast', help='Directory to save output results')    
    parser.add_argument('--project', type=str, default="train_pos_img_text_rep", help='WandB project name')
    parser.add_argument('--entity', type=str, default="sustech_rethinkingbci", help='WandB entity name')
    parser.add_argument('--name', type=str, default="lr=3e-4_img_pos_pro_eeg", help='Experiment name')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--logger', type=bool, default=True, help='Enable WandB logging')
    parser.add_argument('--gpu', type=str, default='cuda:0', help='GPU device to use')
    parser.add_argument('--device', type=str, choices=['cpu', 'gpu'], default='gpu', help='Device to run on (cpu or gpu)')    
    parser.add_argument('--insubject', type=bool, default=True, help='In-subject mode or cross-subject mode')
    parser.add_argument('--encoder_type', type=str, 
                       choices=['ATMS', 'EfficientEncoder', 'FrequencyFNNEncoder', 'ChannelWiseEncoder', 
                               'NICE', 'NICE_SA', 'NICE_GNN', 'NICE_Transformer', 'NICE_Hybrid'],
                       default='EfficientEncoder', help='encoder architecture to use')
    parser.add_argument('--subjects', nargs='+', default=['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06', 'sub-07', 'sub-08', 'sub-09', 'sub-10'], help='List of subject IDs (default: sub-01 to sub-10)')
    parser.add_argument('--target_subject', type=str, default=None, help='default: None, specify a subject for cross-subject evaluation')
    parser.add_argument('--use_temporal_stream', action='store_true', help='Flag to use the temporal stream.')
    parser.add_argument('--use_frequency_stream', action='store_true', help='Flag to use the frequency stream.')
    parser.add_argument('--use_fusion_module', action='store_true', help='Flag to use the enhanced fusion module.')
    parser.add_argument('--fusion_type', type=str, default='none', choices=['add', 'concat', 'mean', 'none'], 
                        help='Type of simple fusion if not using the enhanced module (add, concat, mean).')
    parser.add_argument('--emb_size', type=int, default=64, help='Embedding size for EEG encoder')
    parser.add_argument('--dropout', type=float, default=0.7, help='Dropout rate for EEG encoder')
    parser.add_argument('--perturbation_type', type=str, default='none', choices=['none', 'lowpass', 'highpass', 'bandstop'])
    parser.add_argument('--cutoff_freq', type=float, default=30)
    parser.add_argument('--num_heads', type=int, default=4, help='Number of attention heads for frequency stream')
    parser.add_argument('--norm_type', type=str, default='gn', choices=['bn','gn'], help='norm type in patch embedding')
    parser.add_argument('--use_subject_embedding', action='store_true', help='use subject embedding (recommended only for in-subject)')
    parser.add_argument('--mixstyle_p', type=float, default=0.3, help='MixStyle prob in patch tokens')
    parser.add_argument('--subject_emb_dropout', type=float, default=0.5, help='dropout prob for subject embedding (train only)')
    args = parser.parse_args()

    model_config = argparse.Namespace(
        emb_size=args.emb_size,
        dropout=args.dropout,
        use_temporal_stream=args.use_temporal_stream,
        use_frequency_stream=args.use_frequency_stream,
        use_fusion_module=args.use_fusion_module,
        fusion_type=args.fusion_type,
        num_heads=args.num_heads,
        norm_type=args.norm_type,
        use_subject_embedding=args.use_subject_embedding,
        mixstyle_p=args.mixstyle_p,
        subject_emb_dropout=args.subject_emb_dropout
    )

    if args.device == 'gpu' and torch.cuda.is_available():
        device = torch.device(args.gpu)
    else:
        device = torch.device('cpu')

    fixed_hparams = {
        'NICE':            dict(lr=3e-4, batch_size=512, epochs=30),
        'NICE_SA':         dict(lr=3e-4, batch_size=512, epochs=30),
        'NICE_GNN':        dict(lr=3e-4, batch_size=128, epochs=40),  # GNN 稳定性更好
        'NICE_Transformer':dict(lr=3e-4, batch_size=256, epochs=30),
        'NICE_Hybrid':     dict(lr=3e-4, batch_size=256, epochs=30),
    }

    if args.encoder_type in fixed_hparams:
        eff_lr = fixed_hparams[args.encoder_type]['lr']
        eff_bs = fixed_hparams[args.encoder_type]['batch_size']
        eff_epochs = fixed_hparams[args.encoder_type]['epochs']
    else:
        eff_lr = args.lr
        eff_bs = args.batch_size
        eff_epochs = args.epochs

    run_args = copy.deepcopy(args)
    run_args.lr = eff_lr
    run_args.batch_size = eff_bs
    run_args.epochs = eff_epochs

    if args.target_subject is not None:
        target_sub = args.target_subject
        train_subjects = [s for s in args.subjects if s != target_sub]
        test_subjects = [target_sub]
    else:
        train_subjects = None  
        test_subjects = args.subjects

    subjects = args.subjects        
    current_time = datetime.datetime.now().strftime("%m-%d_%H-%M")

    ablation_name = []
    if args.use_temporal_stream:
        ablation_name.append("temporal")
    if args.use_frequency_stream:
        ablation_name.append("frequency")
    if args.use_fusion_module:
        ablation_name.append("fusion")
    if not ablation_name:
        ablation_name.append("baseline")
    ablation_str = "_".join(ablation_name)

    if args.target_subject is not None:
        subjects_to_run = [args.target_subject]
    else:
        subjects_to_run = args.subjects

    for sub in subjects_to_run:
        print(f"\n========== Processing Subject: {sub} | Encoder: {args.encoder_type} ==========")

        if args.encoder_type == 'EfficientEncoder':
            eeg_model = EfficientEEGEncoderV2(
                config=model_config, 
                input_shape=(63, 250),
                d_model=1024,
                num_subjects=10
            ).to(device)
        elif args.encoder_type == 'ATMS':
            eeg_model = ATMS(
                num_channels=63,
                sequence_length=250,
                num_subjects=10,
                num_features=args.emb_size,
                num_latents=1024,
                num_blocks=1
            ).to(device)
        elif args.encoder_type == 'NICE':
            eeg_model = NICE_Base(
                num_channels=63,
                sequence_length=250,
                num_subjects=10,
                num_latents=1024
            ).to(device)
        elif args.encoder_type == 'NICE_SA':
            eeg_model = NICE_SA(
                num_channels=63,
                sequence_length=250,
                num_subjects=10,
                num_latents=1024
            ).to(device)
        elif args.encoder_type == 'NICE_GNN':
            eeg_model = NICE_GNN(
                num_channels=63,
                sequence_length=250,
                num_subjects=10,
                num_latents=1024  
            ).to(device)
        elif args.encoder_type == 'NICE_Transformer':
            eeg_model = NICE_Transformer(
                num_channels=63,
                sequence_length=250,
                num_subjects=10,
                num_latents=1024,
                depth=3,
                num_heads=8
            ).to(device)
        elif args.encoder_type == 'NICE_Hybrid':
            eeg_model = NICE_Hybrid(
                num_channels=63,
                sequence_length=250,
                num_subjects=10,
                num_latents=1024,
                depth=2,
                num_heads=8
            ).to(device)
        elif args.encoder_type == 'ChannelWiseEncoder':
            from  channel_BrainFormer import ChannelWiseEEGEncoder
            eeg_model = ChannelWiseEEGEncoder(
                config=model_config, 
                input_shape=(63, 250),
                d_model=1024,
                num_subjects=10
            ).to(device)
        else:
            raise ValueError(f"不支持的编码器类型: {args.encoder_type}")

        optimizer = AdamW(eeg_model.parameters(), lr=eff_lr)

        if args.insubject:
            train_dataset = EEGDataset(
                args.data_path, subjects=[sub], train=True,
                perturbation_type=args.perturbation_type, cutoff_freq=args.cutoff_freq
            )
            test_dataset = EEGDataset(
                args.data_path, subjects=[sub], train=False,
                perturbation_type='lowpass', cutoff_freq=30
            )
        else:
            if args.target_subject is not None:
                train_dataset = EEGDataset(args.data_path, subjects=train_subjects, train=True)
                test_dataset = EEGDataset(args.data_path, subjects=test_subjects, train=False)
            else:
                train_dataset = EEGDataset(args.data_path, exclude_subject=sub, subjects=args.subjects, train=True)
                test_dataset = EEGDataset(args.data_path, exclude_subject=sub, subjects=args.subjects, train=False)

        train_loader = DataLoader(train_dataset, batch_size=eff_bs, shuffle=True, num_workers=0, drop_last=True)
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=0, drop_last=True)

        text_features_train_all = train_dataset.text_features
        text_features_test_all = test_dataset.text_features
        img_features_train_all = train_dataset.img_features
        img_features_test_all = test_dataset.img_features

        results = main_train_loop(
            sub, current_time, eeg_model, train_loader, test_loader, optimizer, device, 
            text_features_train_all, text_features_test_all, img_features_train_all, img_features_test_all, 
            config=run_args, logger=args.logger
        )

        results_dir = os.path.join(
            args.output_dir,
            args.encoder_type,
            ablation_str,
            f"{sub}_{args.perturbation_type}",
            current_time
        )
        os.makedirs(results_dir, exist_ok=True)

        embeddings, labels = get_all_embeddings(eeg_model, test_loader, device, subject_id=extract_id_from_string(sub))

        tsne_path = os.path.join(results_dir, f"tsne_embeddings_{sub}.png")
        plot_tsne(
            embeddings, labels,
            title=f"t-SNE of EEG Embeddings ({sub})",
            filename=tsne_path
        )

        tsne_super_path = os.path.join(results_dir, f"tsne_embeddings_superclass_{sub}.png")
        plot_tsne_with_superclass(
            embeddings, labels,
            title=f"t-SNE of EEG Embeddings ({sub}) [Super-class]",
            filename=tsne_super_path,
            superclass_map_path="superclass_map.json"
        )

        attn_path = os.path.join(results_dir, f"attention_maps_{sub}.png")
        visualize_attention(
            eeg_model, test_loader, device, subject_id=extract_id_from_string(sub),
            filename=attn_path
        )

        if args.encoder_type == 'EfficientEncoder' and model_config.use_frequency_stream:
            avg_attn_path = os.path.join(results_dir, f"avg_attention_{sub}.png")
            test_loader_vis = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
            visualize_average_attention(
                eeg_model, test_loader_vis, device, subject_id=extract_id_from_string(sub),
                filename=avg_attn_path
            )
        elif args.encoder_type == 'ATMS':
            print(f"ATMS model does not support attention visualization for {sub}")

        if args.insubject:
            results_file = f"{results_dir}/{args.encoder_type}_{sub}.csv"
        else:
            results_file = f"{results_dir}/{args.encoder_type}_cross_exclude_{sub}.csv"

        with open(results_file, 'w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
            print(f'Results saved to {results_file}')
        
        test_loss, test_accuracy, top5_acc, retrieval_results = evaluate_model_fixed(
            sub, eeg_model, test_loader, device, text_features_test_all, img_features_test_all, k=200, config=args
        )

        import json
        retrieval_file = os.path.join(results_dir, f"retrieval_results_{sub}.json")
        with open(retrieval_file, 'w') as f:
            json.dump(retrieval_results, f, indent=2)
        print(f"Retrieval results saved to {retrieval_file}")
                
if __name__ == '__main__':
    main()
