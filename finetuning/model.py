import os
import torch
import torch.nn as nn
from typing import Optional
from abc import ABC, abstractmethod
from tqdm import tqdm
from torchvision import models
from transformers import AutoConfig, AutoModelForSequenceClassification

TRANSFORMER_MODEL_NAMES = {
    'bert': 'bert-base-uncased',
    'debertav3': 'microsoft/deberta-v3-base',
    'deberta-v3': 'microsoft/deberta-v3-base',
}

DINO_VITB16_CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/dino/"
    "dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth"
)
DEFAULT_DINO_VITB16_CHECKPOINT = "checkpoints/dino_vitbase16_pretrain.pth"

class BaseModel(nn.Module, ABC):
    """Base class for PyTorch models with training functionality."""

    def __init__(self, input_dim: int, output_dim: int):
        """
        Initialize the base model.

        Args:
            input_dim: Input feature dimension
            output_dim: Output dimension (1 for binary, >1 for multiclass)
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. To be implemented by subclasses."""
        pass

class Resnet(BaseModel):

    # define supported ResNet variants
    SUPPORTED_VARIANTS = {
        18: models.resnet18,
        34: models.resnet34,
        50: models.resnet50
    }

    def __init__(self, variant: int = 50, output_dim: int = 1, pretrained: bool = True):
        super().__init__(input_dim=None, output_dim=output_dim)

        if variant not in self.SUPPORTED_VARIANTS:
            raise ValueError(f"Unsupported ResNet variant: {variant}. Choose from {list(self.SUPPORTED_VARIANTS.keys())}")

        self.variant = variant
        self.output_dim = output_dim

        # Load the ResNet model
        weights = "IMAGENET1K_V1" if pretrained else None
        self.model = self.SUPPORTED_VARIANTS[variant](weights=weights)

        # Modify final layer if output_dim differs from default
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, output_dim)

        # select everything but the last layer
        self.list_feature_modules = list(self.model.children())[:-1]

        # define the feature extractor
        self.feature_extractor =  nn.Sequential(
                        # stop at conv4
                        *self.list_feature_modules
                    )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the full ResNet (feature extractor + classifier)."""
        return self.model(x)

    def train_model(self,
                    train_loader,
                    optimizer,
                    loss_func: callable,
                    epochs: int = 10,
                    val_loader=None,
                    val_selection: bool = False,
                    val_criterion: Optional[callable] = None,
                    save_path: Optional[str] = None,
                    early_stopping: Optional[int] = None,
                    **kwargs) -> list:
        """
        Train the ResNet model using DataLoaders.

        Args:
            train_loader: DataLoader for training data
            optimizer: Optimizer instance
            loss_func: Loss function
            epochs: Number of training epochs
            val_loader: Optional DataLoader for validation
            val_selection: If True, save best model based on val_criterion
            val_criterion: Loss function used for validation model selection (defaults to loss_func)
            save_path: Path to save the best model checkpoint
            early_stopping: Stop after this many epochs without val improvement
        """
        device = next(self.model.parameters()).device
        best_val_loss = float('inf')
        epochs_no_improve = 0
        criterion_val = val_criterion if val_criterion is not None else loss_func
        scheduler = kwargs.get('scheduler', None)

        history = []
        pbar = tqdm(range(epochs), desc="Training Epochs")
        for epoch in pbar:
            self.model.train()
            epoch_loss = 0.0
            correct = total = 0

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(device)

                # BCEWithLogitsLoss expects float targets with shape (N,);
                # CrossEntropyLoss expects long targets with shape (N,).
                if isinstance(loss_func, nn.CrossEntropyLoss):
                    y_batch = y_batch.long().to(device)
                else:
                    y_batch = y_batch.float().to(device)

                optimizer.zero_grad()
                # squeeze only for binary (output_dim == 1); multiclass keeps shape (N, C)
                outputs = self.model(x_batch)
                if self.output_dim == 1:
                    outputs = outputs.squeeze(1)
                loss = loss_func(outputs, y_batch)
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                epoch_loss += loss.item() * y_batch.size(0)
                predictions = outputs.detach().argmax(1) if self.output_dim > 1 else (outputs.detach() > 0)
                correct += (predictions == y_batch).sum().item()
                total += y_batch.size(0)

            avg_train_loss = epoch_loss / total
            metrics = {'epoch': epoch + 1, 'train_loss': avg_train_loss,
                       'train_accuracy': 100.0 * correct / total,
                       'lr': optimizer.param_groups[0]['lr']}
            history.append(metrics)
            callback = kwargs.get('epoch_callback')
            if callback is not None:
                callback(metrics)
            postfix = {'train_loss': f'{avg_train_loss:.4f}',
                       'train_acc': f'{metrics["train_accuracy"]:.2f}%',
                       'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'}

            if val_selection and val_loader is not None:
                val_loss = self.evaluate(val_loader, criterion_val, device)
                postfix['val_loss'] = f'{val_loss:.4f}'

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    epochs_no_improve = 0
                    if save_path is not None:
                        import os
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)
                        torch.save({'model_state_dict': self.model.state_dict()}, save_path)
                else:
                    epochs_no_improve += 1

                if early_stopping is not None and epochs_no_improve >= early_stopping:
                    pbar.set_postfix(postfix)
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            pbar.set_postfix(postfix)

        return history

    def evaluate(self, loader, loss_func: callable, device) -> float:
        """
        Evaluate the model on a DataLoader.

        Args:
            loader: DataLoader to evaluate on
            loss_func: Loss function
            device: Device to run evaluation on

        Returns:
            Average loss over the loader
        """
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(device)
                if isinstance(loss_func, nn.CrossEntropyLoss):
                    y_batch = y_batch.long().to(device)
                else:
                    y_batch = y_batch.float().to(device)
                outputs = self.model(x_batch)
                if self.output_dim == 1:
                    outputs = outputs.squeeze(1)
                total_loss += loss_func(outputs, y_batch).item()
        self.model.train()
        return total_loss / len(loader)

    def embeddings(self, x):
        """
        Extract embeddings from the last layer of ResNet.

        Args:
            x: Input tensor
        Returns:
            z: Embeddings tensor

        """

        # run the feature extractor
        z = self.feature_extractor(x)

        # flatten the output
        z = torch.flatten(z, start_dim=1)

        return z

class DINO_ViTB16(BaseModel):
    """DINO-pretrained ViT-B/16 for image fine-tuning."""

    def __init__(
            self,
            output_dim: int = 1,
            pretrained: bool = True,
            checkpoint_path: Optional[str] = None):
        super().__init__(input_dim=None, output_dim=output_dim)

        if not hasattr(models, 'vit_b_16'):
            raise RuntimeError("torchvision.models.vit_b_16 is required for dino_vitb16.")

        self.output_dim = output_dim
        self.checkpoint_path = checkpoint_path or DEFAULT_DINO_VITB16_CHECKPOINT
        self.model = models.vit_b_16(weights=None)

        if pretrained:
            self._load_dino_backbone(self.checkpoint_path)

        in_features = self.model.heads.head.in_features
        self.model.heads.head = nn.Linear(in_features, output_dim)

    def _load_dino_backbone(self, checkpoint_path: str) -> None:
        checkpoint_dir = os.path.dirname(checkpoint_path) or "."
        os.makedirs(checkpoint_dir, exist_ok=True)
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location='cpu')
        else:
            state_dict = torch.hub.load_state_dict_from_url(
                DINO_VITB16_CHECKPOINT_URL,
                model_dir=checkpoint_dir,
                file_name=os.path.basename(checkpoint_path),
                map_location='cpu',
            )

        if isinstance(state_dict, dict) and 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        if isinstance(state_dict, dict) and 'teacher' in state_dict:
            state_dict = state_dict['teacher']
        if isinstance(state_dict, dict) and 'student' in state_dict:
            state_dict = state_dict['student']

        mapped_state = self._map_dino_state_dict(state_dict)
        incompatible = self.model.load_state_dict(mapped_state, strict=False)
        missing = [k for k in incompatible.missing_keys if not k.startswith('heads.')]
        if missing or incompatible.unexpected_keys:
            raise RuntimeError(
                "Could not load DINO ViT-B/16 checkpoint cleanly. "
                f"Missing keys: {missing}; unexpected keys: {incompatible.unexpected_keys}"
            )

    @staticmethod
    def _map_dino_state_dict(state_dict: dict) -> dict:
        mapped = {}
        for key, value in state_dict.items():
            key = key.replace('module.', '').replace('backbone.', '')
            if key in {'head.weight', 'head.bias'}:
                continue
            if key == 'cls_token':
                new_key = 'class_token'
            elif key == 'pos_embed':
                new_key = 'encoder.pos_embedding'
            elif key.startswith('patch_embed.proj.'):
                new_key = key.replace('patch_embed.proj.', 'conv_proj.')
            elif key.startswith('blocks.'):
                parts = key.split('.')
                block_idx = parts[1]
                rest = '.'.join(parts[2:])
                prefix = f'encoder.layers.encoder_layer_{block_idx}.'
                replacements = {
                    'norm1.weight': 'ln_1.weight',
                    'norm1.bias': 'ln_1.bias',
                    'attn.qkv.weight': 'self_attention.in_proj_weight',
                    'attn.qkv.bias': 'self_attention.in_proj_bias',
                    'attn.proj.weight': 'self_attention.out_proj.weight',
                    'attn.proj.bias': 'self_attention.out_proj.bias',
                    'norm2.weight': 'ln_2.weight',
                    'norm2.bias': 'ln_2.bias',
                    'mlp.fc1.weight': 'mlp.0.weight',
                    'mlp.fc1.bias': 'mlp.0.bias',
                    'mlp.fc2.weight': 'mlp.3.weight',
                    'mlp.fc2.bias': 'mlp.3.bias',
                }
                if rest not in replacements:
                    continue
                new_key = prefix + replacements[rest]
            elif key.startswith('norm.'):
                new_key = key.replace('norm.', 'encoder.ln.')
            else:
                continue
            mapped[new_key] = value
        return mapped

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def train_model(self,
                    train_loader,
                    optimizer,
                    loss_func: callable,
                    epochs: int = 10,
                    val_loader=None,
                    val_selection: bool = False,
                    val_criterion: Optional[callable] = None,
                    save_path: Optional[str] = None,
                    early_stopping: Optional[int] = None,
                    **kwargs) -> None:
        device = next(self.model.parameters()).device
        best_val_loss = float('inf')
        epochs_no_improve = 0
        criterion_val = val_criterion if val_criterion is not None else loss_func
        scheduler = kwargs.get('scheduler', None)
        use_amp = bool(kwargs.get('use_amp', False)) and device.type == 'cuda'
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        pbar = tqdm(range(epochs), desc="Training Epochs")
        for epoch in pbar:
            self.model.train()
            epoch_loss = 0.0

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(device, non_blocking=True)
                if isinstance(loss_func, nn.CrossEntropyLoss):
                    y_batch = y_batch.long().to(device, non_blocking=True)
                else:
                    y_batch = y_batch.float().to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = self.model(x_batch)
                    if self.output_dim == 1:
                        outputs = outputs.squeeze(1)
                    loss = loss_func(outputs, y_batch)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()
                epoch_loss += loss.item()

            avg_train_loss = epoch_loss / len(train_loader)
            postfix = {'train_loss': f'{avg_train_loss:.4f}',
                       'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'}

            if val_selection and val_loader is not None:
                val_loss = self.evaluate(val_loader, criterion_val, device)
                postfix['val_loss'] = f'{val_loss:.4f}'

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    epochs_no_improve = 0
                    if save_path is not None:
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)
                        torch.save({'model_state_dict': self.model.state_dict()}, save_path)
                else:
                    epochs_no_improve += 1

                if early_stopping is not None and epochs_no_improve >= early_stopping:
                    pbar.set_postfix(postfix)
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            pbar.set_postfix(postfix)

    def evaluate(self, loader, loss_func: callable, device, use_amp: bool = False) -> float:
        self.model.eval()
        total_loss = 0.0
        use_amp = bool(use_amp) and device.type == 'cuda'
        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(device, non_blocking=True)
                if isinstance(loss_func, nn.CrossEntropyLoss):
                    y_batch = y_batch.long().to(device, non_blocking=True)
                else:
                    y_batch = y_batch.float().to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = self.model(x_batch)
                    if self.output_dim == 1:
                        outputs = outputs.squeeze(1)
                    total_loss += loss_func(outputs, y_batch).item()
        self.model.train()
        return total_loss / len(loader)

    def embeddings(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        x = self.model._process_input(x)
        class_token = self.model.class_token.expand(n, -1, -1)
        x = torch.cat([class_token, x], dim=1)
        x = self.model.encoder(x)
        return x[:, 0]


class BERT(BaseModel):
    """Transformer model for sequence classification.

    Input tensors are expected to have shape (N, seq_len, 3) where the last
    dimension encodes [input_ids, attention_mask, token_type_ids]. Models that
    do not use segment embeddings, such as DeBERTa-v3, ignore token_type_ids.
    """

    def __init__(
            self,
            output_dim: int = 3,
            pretrained: bool = True,
            model_name: str = 'bert-base-uncased',
            dropout: float = None):
        """
        Args:
            output_dim: Number of output classes (3 for MultiNLI).
            pretrained: If True, load pretrained weights from model_name.
            model_name: HuggingFace model name or local path.
            dropout: Optional override for transformer dropout probabilities.
        """
        super().__init__(input_dim=None, output_dim=output_dim)

        self.model_name = model_name
        config = AutoConfig.from_pretrained(model_name, num_labels=output_dim)
        if dropout is not None:
            for attr in ('hidden_dropout_prob', 'attention_probs_dropout_prob', 'pooler_dropout'):
                if hasattr(config, attr):
                    setattr(config, attr, dropout)
            # DeBERTa's HF classification head reads cls_dropout with getattr,
            # so set it even though it is absent from the base config by default.
            config.cls_dropout = dropout
            if hasattr(config, 'classifier_dropout'):
                config.classifier_dropout = dropout
        if pretrained:
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)
        else:
            self.model = AutoModelForSequenceClassification.from_config(config)

        self.output_dim = output_dim

    def _forward_kwargs(self, x: torch.Tensor) -> dict:
        kwargs = {
            'input_ids': x[:, :, 0].long(),
            'attention_mask': x[:, :, 1].long(),
        }
        if x.size(-1) > 2 and getattr(self.model.config, 'type_vocab_size', 0) > 0:
            kwargs['token_type_ids'] = x[:, :, 2].long()
        return kwargs

    # ------------------------------------------------------------------
    # Core forward pass
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning logits of shape (N, output_dim).

        Args:
            x: (N, seq_len, 3) - last dim is [input_ids, attention_mask, token_type_ids]
        """
        return self.model(**self._forward_kwargs(x)).logits

    # ------------------------------------------------------------------
    # Embeddings: [CLS] token from the last hidden layer
    # ------------------------------------------------------------------

    def embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the [CLS] embedding from the final hidden state.

        Args:
            x: (N, seq_len, 3)
        Returns:
            z: (N, hidden_size)
        """
        self.eval()
        with torch.no_grad():
            encoder = getattr(self.model, 'deberta', self.model.base_model)
            out = encoder(
                **self._forward_kwargs(x),
                output_hidden_states=False,
                return_dict=True,
            )
        # last_hidden_state: (N, seq_len, hidden_size); first token is position 0.
        return out.last_hidden_state[:, 0, :]

    # ------------------------------------------------------------------
    # Training (mirrors Resnet.train_model for use with finetune.py)
    # ------------------------------------------------------------------

    def train_model(self,
                    train_loader,
                    optimizer,
                    loss_func: callable,
                    epochs: int = 10,
                    val_loader=None,
                    val_selection: bool = False,
                    val_criterion: Optional[callable] = None,
                    save_path: Optional[str] = None,
                    early_stopping: Optional[int] = None,
                    **kwargs) -> None:
        """
        Train the BERT model using DataLoaders.

        Args:
            train_loader: DataLoader for training data
            optimizer: Optimizer instance
            loss_func: Loss function
            epochs: Number of training epochs
            val_loader: Optional DataLoader for validation
            val_selection: If True, save best model based on val_criterion
            val_criterion: Loss function for validation model selection (defaults to loss_func)
            save_path: Path to save the best model checkpoint
            early_stopping: Stop after this many epochs without val improvement
        """
        device = next(self.model.parameters()).device
        best_val_loss = float('inf')
        epochs_no_improve = 0
        criterion_val = val_criterion if val_criterion is not None else loss_func
        scheduler = kwargs.get('scheduler', None)

        pbar = tqdm(range(epochs), desc="Training Epochs")
        for epoch in pbar:
            self.model.train()
            epoch_loss = 0.0

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(device)
                if isinstance(loss_func, nn.CrossEntropyLoss):
                    y_batch = y_batch.long().to(device)
                else:
                    y_batch = y_batch.float().to(device)

                optimizer.zero_grad()
                logits = self.forward(x_batch)
                loss = loss_func(logits, y_batch)
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                epoch_loss += loss.item()

            avg_train_loss = epoch_loss / len(train_loader)
            postfix = {'train_loss': f'{avg_train_loss:.4f}',
                       'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'}

            if val_selection and val_loader is not None:
                val_loss = self.evaluate(val_loader, criterion_val, device)
                postfix['val_loss'] = f'{val_loss:.4f}'

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    epochs_no_improve = 0
                    if save_path is not None:
                        import os
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)
                        torch.save({'model_state_dict': self.model.state_dict()}, save_path)
                else:
                    epochs_no_improve += 1

                if early_stopping is not None and epochs_no_improve >= early_stopping:
                    pbar.set_postfix(postfix)
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            pbar.set_postfix(postfix)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, loader, loss_func: callable, device) -> float:
        """
        Evaluate the model on a DataLoader.

        Args:
            loader: DataLoader to evaluate on
            loss_func: Loss function
            device: Device to run evaluation on

        Returns:
            Average loss over the loader
        """
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(device)
                if isinstance(loss_func, nn.CrossEntropyLoss):
                    y_batch = y_batch.long().to(device)
                else:
                    y_batch = y_batch.float().to(device)
                logits = self.forward(x_batch)
                total_loss += loss_func(logits, y_batch).item()
        self.model.train()
        return total_loss / len(loader)
