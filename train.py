import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import argparse
import os
from datetime import datetime
from tqdm import tqdm

from torch.utils.data import DataLoader
from dataset_utils import FreeSpokenDigitDataset, _collate_melspec
from model import MelClassifier


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for batch in pbar:
        melspecs = batch['melspec'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        outputs = model(melspecs)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100. * correct/total:.2f}%'})
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation'):
            melspecs = batch['melspec'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(melspecs)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(val_loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description='Train spoken digit classifier')
    
    # Training hyperparameters
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    
    # Model architecture
    parser.add_argument('--conv_channels', nargs='+', type=int, default=[256, 256, 256], 
                        help='Number of channels for each conv layer')
    parser.add_argument('--hidden_dim', type=int, default=256, help='Hidden dimension for FC layers')
    
    # Audio processing
    parser.add_argument('--n_mels', type=int, default=24, help='Number of mel frequency bins')
    parser.add_argument('--target_sr', type=int, default=8000, help='Target sampling rate')
    
    # Other settings
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save models')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Data loaders
    train_dataset = FreeSpokenDigitDataset(
        split='train',
        target_sampling_rate=args.target_sr,
        n_mels=args.n_mels
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=_collate_melspec
    )
    
    val_dataset = FreeSpokenDigitDataset(
        split='test',  # Using test split as validation
        target_sampling_rate=args.target_sr,
        n_mels=args.n_mels
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=_collate_melspec
    )
    
    # Model
    model = MelClassifier(
        mel_channel=args.n_mels,
        conv_channels=args.conv_channels,
        num_classes=10,  # 0-9 digits
        hidden_dim=args.hidden_dim
    ).to(device)
    
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop
    best_val_acc = 0
    best_epoch = 0
    
    # for epoch in range(args.epochs):
    #     print(f'\nEpoch {epoch+1}/{args.epochs}')
    #     print('-' * 40)
        
    #     # Train
    #     train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    #     print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        
    #     # Validate
    #     val_loss, val_acc = validate(model, val_loader, criterion, device)
    #     print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
    #     # Scheduler step
    #     scheduler.step(val_loss)
        
    #     # Save best model
    #     if val_acc > best_val_acc:
    #         best_val_acc = val_acc
    #         best_epoch = epoch + 1
    #         checkpoint = {
    #             'epoch': epoch + 1,
    #             'model_state_dict': model.state_dict(),
    #             'optimizer_state_dict': optimizer.state_dict(),
    #             'val_acc': val_acc,
    #             'val_loss': val_loss,
    #             'args': args
    #         }
    #         save_path = os.path.join(args.save_dir, 'best_model.pth')
    #         torch.save(checkpoint, save_path)
    #         print(f'Saved best model with val_acc: {val_acc:.2f}%')
    
    # print(f'\nTraining complete!')
    # print(f'Best validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch}')
    
    # Load best model and do final evaluation
    checkpoint = torch.load(os.path.join(args.save_dir, 'best_model.pth'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final test
    test_loss, test_acc = validate(model, val_loader, criterion, device)
    print(f'\nFinal Test Accuracy: {test_acc:.2f}%')
    
    # Save final results
    results = {
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'test_acc': test_acc,
        'test_loss': test_loss,
        'timestamp': datetime.now().isoformat()
    }
    
    import json
    with open(os.path.join(args.save_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
