import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Simple implementation of a lightweight DARTS-like NAS
# For a complete implementation, consider using existing libraries or implementing DARTS fully

class MixedOp(nn.Module):
    """Mixed operation with multiple candidate operations"""
    
    def __init__(self, in_channels, out_channels):
        super(MixedOp, self).__init__()
        self.ops = nn.ModuleList([
            # Standard convolution
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            ),
            # Depthwise separable convolution
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            ),
            # Dilated convolution
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=2, dilation=2, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            ),
            # Skip connection (if same dimensions)
            nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        ])
        
        # Architecture parameters (to be optimized)
        self.alpha = nn.Parameter(torch.zeros(len(self.ops)))
        
    def forward(self, x):
        # Weighted sum of all operations
        weights = F.softmax(self.alpha, dim=0)
        return sum(w * op(x) for w, op in zip(weights, self.ops))

class TransformerBlock(nn.Module):
    """Simple transformer block for vision"""
    
    def __init__(self, dim, num_heads=8, mlp_ratio=4):
        super(TransformerBlock, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim)
        )
        
    def forward(self, x):
        # Input shape: (batch_size, seq_len, dim)
        # For attention: (seq_len, batch_size, dim)
        x_norm = self.norm1(x)
        x_norm = x_norm.permute(1, 0, 2)  # (seq_len, batch, dim)
        attn_output, _ = self.attn(x_norm, x_norm, x_norm)
        attn_output = attn_output.permute(1, 0, 2)  # (batch, seq_len, dim)
        x = x + attn_output
        x = x + self.mlp(self.norm2(x))
        return x

class SearchableModel(nn.Module):
    """Model with searchable architecture"""
    
    def __init__(self, num_classes, in_channels=3):
        super(SearchableModel, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        
        # Searchable cells
        self.cells = nn.ModuleList([
            MixedOp(16, 32),
            MixedOp(32, 64),
            MixedOp(64, 128),
            MixedOp(128, 256)
        ])
        
        # Downsampling layers
        self.pool_layers = nn.ModuleList([
            nn.MaxPool2d(2, 2) for _ in range(4)
        ])
        
        # Transformer blocks (optional based on architecture search)
        self.use_transformer = nn.Parameter(torch.zeros(1))
        embedding_dim = 256
        self.embedding_layer = nn.Linear(256, embedding_dim)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(dim=embedding_dim) for _ in range(2)
        ])
        
        # Classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)
        
    def forward(self, x):
        x = self.stem(x)
        
        # Apply CNN cells with pooling
        for cell, pool in zip(self.cells, self.pool_layers):
            x = cell(x)
            x = pool(x)
        
        # Apply Transformer blocks if selected by architecture search
        if torch.sigmoid(self.use_transformer) > 0.5:
            batch, channels, h, w = x.shape
            # Reshape to sequence
            x = x.view(batch, channels, h * w).permute(0, 2, 1)  # (batch, h*w, channels)
            x = self.embedding_layer(x)
            
            # Apply transformer blocks
            for block in self.transformer_blocks:
                x = block(x)
                
            # Reshape back
            x = x.mean(dim=1)  # Pool sequence dimension
            x = x.view(batch, channels, 1, 1)
        else:
            x = self.avgpool(x)
        
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class NASController:
    """Controller for Neural Architecture Search"""
    
    def __init__(self, num_classes, device, param_limit=20e6):
        self.num_classes = num_classes
        self.device = device
        self.param_limit = param_limit
        self.models = []
        
    def search(self, train_loader, val_loader, search_epochs=10):
        """
        Perform architecture search
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            search_epochs: Number of search epochs
            
        Returns:
            List of top 3 architectures
        """
        print("Initializing architecture search...")
        
        # Create a model to search
        model = SearchableModel(self.num_classes).to(self.device)
        
        # Split parameters into weights and architectural parameters
        arch_params = [p for name, p in model.named_parameters() if 'alpha' in name or 'use_transformer' in name]
        weight_params = [p for name, p in model.named_parameters() if 'alpha' not in name and 'use_transformer' not in name]
        
        # Create optimizers
        weight_optimizer = torch.optim.SGD(weight_params, lr=0.01, momentum=0.9, weight_decay=3e-4)
        arch_optimizer = torch.optim.Adam(arch_params, lr=3e-4)
        
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(search_epochs):
            print(f"Search epoch {epoch+1}/{search_epochs}", flush=True)
            total_train_batches = len(train_loader)
            total_val_batches = len(val_loader)
            train_log_interval = max(1, total_train_batches // 10)
            val_log_interval = max(1, total_val_batches // 10)
            
            # Train weights
            model.train()
            for batch_idx, (inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                weight_optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                weight_optimizer.step()
                if (batch_idx + 1) % train_log_interval == 0 or (batch_idx + 1) == total_train_batches:
                    print(f"  [Train] {batch_idx+1}/{total_train_batches} loss={loss.item():.4f}", flush=True)
            
            # Update architecture parameters on validation set
            model.train()  # Still in train mode to update BN
            for batch_idx, (inputs, targets) in enumerate(val_loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                arch_optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                arch_optimizer.step()
                if (batch_idx + 1) % val_log_interval == 0 or (batch_idx + 1) == total_val_batches:
                    print(f"  [Arch]  {batch_idx+1}/{total_val_batches} loss={loss.item():.4f}", flush=True)
            
            # Validate
            model.eval()
            val_loss = 0
            correct = 0
            total = 0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(self.device), targets.to(self.device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()
                    
                    _, predicted = outputs.max(1)
                    total += targets.size(0)
                    correct += predicted.eq(targets).sum().item()
            
            print(f"Validation accuracy: {100.*correct/total:.2f}%")
        
        # Generate final architectures based on the search
        top_architectures = self._derive_architectures(model)
        return top_architectures
    
    def _derive_architectures(self, search_model):
        """Derive concrete architectures from the search model"""
        print("Deriving top architectures from search results...")
        
        # Get architecture parameters
        arch_params = {}
        for name, param in search_model.named_parameters():
            if 'alpha' in name or 'use_transformer' in name:
                arch_params[name] = param.detach().cpu()
        
        # Create 3 variations
        architectures = []
        
        # Variation 1: Best architecture according to alpha values
        model1 = self._create_model_from_arch_params(arch_params)
        architectures.append(("NAS_Best", model1))
        
        # Variation 2: CNN-focused (disable transformer)
        arch_params_cnn = arch_params.copy()
        for name in arch_params_cnn:
            if 'use_transformer' in name:
                arch_params_cnn[name] = torch.tensor([-10.0])  # Strongly negative to ensure sigmoid < 0.5
        model2 = self._create_model_from_arch_params(arch_params_cnn)
        architectures.append(("NAS_CNN", model2))
        
        # Variation 3: Hybrid with transformer enabled
        arch_params_hybrid = arch_params.copy()
        for name in arch_params_hybrid:
            if 'use_transformer' in name:
                arch_params_hybrid[name] = torch.tensor([10.0])  # Strongly positive to ensure sigmoid > 0.5
        model3 = self._create_model_from_arch_params(arch_params_hybrid)
        architectures.append(("NAS_Hybrid", model3))
        
        return architectures
    
    def _create_model_from_arch_params(self, arch_params):
        """Create a concrete model from architecture parameters"""
        model = SearchableModel(self.num_classes).to(self.device)
        
        # Load architecture parameters
        for name, param in model.named_parameters():
            if name in arch_params:
                param.data.copy_(arch_params[name])
        
        return model