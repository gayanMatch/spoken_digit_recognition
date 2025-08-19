import torch
import torch.nn as nn
import torch.nn.functional as F


class MelClassifier(nn.Module):
    def __init__(self, mel_channel, conv_channels, num_classes, 
                 strides=None, kernel_sizes=None, paddings=None, hidden_dim=256):
        """
        PyTorch model for mel-spectrogram classification
        
        Args:
            mel_channel: Number of input mel channels
            conv_channels: List of output channels for Conv1D layers
            num_classes: Number of output classes
            strides: List of strides for each Conv1D layer (default: all 1)
            kernel_sizes: List of kernel sizes for each Conv1D layer (default: all 3)
            paddings: List of paddings for each Conv1D layer (default: all 1)
            hidden_dim: Hidden dimension for linear layers
        """
        super(MelClassifier, self).__init__()
        
        # Handle single value or list for conv_channels
        if isinstance(conv_channels, int):
            conv_channels = [conv_channels]
        
        n_layers = len(conv_channels)
        
        # Default values if not provided
        if strides is None:
            strides = [1] * n_layers
        if kernel_sizes is None:
            kernel_sizes = [3] * n_layers
        if paddings is None:
            paddings = [1] * n_layers
            
        # Ensure all lists have same length
        assert len(strides) == n_layers, f"strides length {len(strides)} != conv_channels length {n_layers}"
        assert len(kernel_sizes) == n_layers, f"kernel_sizes length {len(kernel_sizes)} != conv_channels length {n_layers}"
        assert len(paddings) == n_layers, f"paddings length {len(paddings)} != conv_channels length {n_layers}"
        
        # Create conv layers
        self.conv_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        
        in_channels = mel_channel
        for i, out_channels in enumerate(conv_channels):
            self.conv_layers.append(
                nn.Conv1d(in_channels, out_channels, kernel_sizes[i], strides[i], paddings[i])
            )
            self.bn_layers.append(nn.BatchNorm1d(out_channels))
            in_channels = out_channels
        
        self.relu = nn.ReLU(inplace=True)
        
        # Linear layers for classification
        # After pooling we'll have final_channels * 2 features (mean + std)
        final_channels = conv_channels[-1]
        self.fc1 = nn.Linear(final_channels * 2, hidden_dim)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, mel_channel, mel_count)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Apply conv layers
        for conv, bn in zip(self.conv_layers, self.bn_layers):
            x = conv(x)
            x = bn(x)
            x = self.relu(x)
        
        # Mean and std pooling across time dimension
        mean_pool = torch.mean(x, dim=2)  # (batch, final_channels)
        std_pool = torch.std(x, dim=2)    # (batch, final_channels)
        
        # Concatenate mean and std
        x = torch.cat([mean_pool, std_pool], dim=1)  # (batch, final_channels * 2)
        
        # Linear layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
