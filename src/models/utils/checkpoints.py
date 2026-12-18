import pandas as pd
import torch
import re
from utils.preprocessing import get_stop_words, clean_word

stop_words = get_stop_words()

def preproccessDataFrameWords(df, from_index, to_index, remove_unique_words):
    filtered_df = df
    
    filtered_df['word'] = filtered_df['word'].astype(str).apply(clean_word)

    filtered_df = filtered_df[~filtered_df['word'].isin(stop_words)]

    mask = pd.to_numeric(filtered_df['word'], errors='coerce').isna()
    filtered_df = filtered_df[mask]

    word_counts = filtered_df['word'].value_counts()

    if from_index and to_index:
        valid_words = word_counts[(word_counts >= from_index) & (word_counts <= to_index)].index
        filtered_df = filtered_df[filtered_df['word'].isin(valid_words)]

    if remove_unique_words:
        filtered_df = filtered_df[filtered_df['word'].str.len() > 1]    

    return filtered_df


def save_checkpoint(model, optimizer, scheduler, avg_loss, epoch, path):
    """
    Saves the model and optimizer state to a checkpoint file.
    
    :param model:       (torch.nn.Module)   The model to save.
    :param optimizer:   (torch.optim.Optimizer)   The optimizer to save.
    :param epoch:       (int)   The current epoch number.
    :param path:        (str)   The path where the checkpoint will be saved.
    """
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': avg_loss
    }, path)

def load_checkpoint(model, optimizer, path):
    """
    Loads the model and optimizer state from a checkpoint file.
    
    :param model:       (torch.nn.Module)   The model to load the state into.
    :param optimizer:   (torch.optim.Optimizer)   The optimizer to load the state into.
    :param path:        (str)   The path from where the checkpoint will be loaded.
    :return:            (int)   The epoch number from the checkpoint.
    """
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch']
