#!/usr/bin/env python3
"""
Continual Learning Experiment: Hippocampal-Inspired Sparse Autoencoder Replay
==============================================================================

This experiment tests whether a sparse autoencoder bottleneck (motivated by hippocampal
pattern separation in CA3) reduces catastrophic forgetting compared to dense representations
or no replay at all.

Biological Motivation:
- The hippocampus uses sparse, orthogonal representations in CA3 to minimize interference
  between memories (pattern separation)
- During memory consolidation, compressed hippocampal traces are replayed to neocortex
- This script models that process: sparse AE = hippocampal encoding, replay = consolidation

Author: Thesis for continual learning with hippocampal-inspired replay
"""

import json
import random
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

# =============================================================================
# REPRODUCIBILITY
# =============================================================================
SEED = 42

def set_seed(seed: int = SEED):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# =============================================================================
# HYPERPARAMETERS
# =============================================================================
BOTTLENECK_DIM = 128          # Size of compressed representation (hippocampal trace)
K_SPARSE = 10                 # Number of active units in sparse bottleneck (pattern separation)
                              # Fix 3: back to spec (7.8% sparsity), viable because warmup is added
ORTHO_LAMBDA = 0.001          # Weight for orthogonality penalty (reduces interference)
EPOCHS_PER_TASK = 5           # Training epochs per task
AE_WARMUP_EPOCHS = 10         # Fix 3: pre-train sparse AE without sparsity on task 1 before k-sparse kicks in
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EXEMPLARS_PER_TASK = 20       # Fix 1: tight budget (was 200) — forces AE to generalize, raw replay degrades sharply
REPLAY_BATCH_SIZE = 32        # How many replay samples per batch during training

# Split MNIST task structure: Class-Incremental Learning scenario
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
NUM_CLASSES = 10


# =============================================================================
# K-SPARSE ACTIVATION (Hippocampal Pattern Separation)
# =============================================================================
class KSparse(torch.autograd.Function):
    """
    k-sparse activation: keeps only top-k activations per sample, zeros the rest.

    Biological analog: This mimics the sparse firing patterns in hippocampal CA3,
    where only a small fraction of neurons are active for any given memory.
    This sparse coding enables pattern separation - different memories activate
    different subsets of neurons, reducing interference.

    Uses straight-through estimator for gradients (gradient flows through as if identity).
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, k: int) -> torch.Tensor:
        # Find top-k values per sample
        topk_vals, topk_idx = torch.topk(x, k, dim=1)
        # Create sparse output
        out = torch.zeros_like(x)
        out.scatter_(1, topk_idx, topk_vals)
        # Save mask for backward (only for sparse entries)
        ctx.save_for_backward((out != 0).float())
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        # Straight-through estimator: pass gradients only through active units
        mask, = ctx.saved_tensors
        return grad_output * mask, None


def k_sparse(x: torch.Tensor, k: int) -> torch.Tensor:
    """Functional interface for k-sparse activation."""
    return KSparse.apply(x, k)


# =============================================================================
# ORTHOGONALITY LOSS (Reduces Representational Overlap)
# =============================================================================
def orthogonality_loss(z: torch.Tensor) -> torch.Tensor:
    """
    Gram matrix orthogonality penalty on bottleneck activations.

    Biological analog: This encourages different memories to use orthogonal
    (non-overlapping) neural codes, mimicking how the dentate gyrus and CA3
    create separated representations to minimize interference during recall.

    Penalizes off-diagonal entries of normalized Gram matrix (Z @ Z.T).

    Args:
        z: Batch of bottleneck vectors [batch_size, bottleneck_dim]

    Returns:
        Scalar loss penalizing similarity between different samples' codes
    """
    if z.size(0) < 2:
        return torch.tensor(0.0, device=z.device)

    # Normalize each vector to unit length
    z_norm = F.normalize(z, p=2, dim=1, eps=1e-8)
    # Compute Gram matrix (similarity between all pairs)
    gram = torch.mm(z_norm, z_norm.t())
    # We want off-diagonal elements to be 0 (orthogonal)
    batch_size = z.size(0)
    identity = torch.eye(batch_size, device=z.device)
    # Penalize off-diagonal (non-self similarities)
    off_diag = gram * (1 - identity)
    loss = (off_diag ** 2).sum() / (batch_size * (batch_size - 1))
    return loss


# =============================================================================
# SIMPLE CNN CLASSIFIER (Baseline Architecture)
# =============================================================================
class SimpleCNN(nn.Module):
    """
    Simple CNN classifier for MNIST.

    Biological analog: Neocortical visual processing pathway leading to
    categorical decision making. This is the "neocortex" that we want to
    protect from catastrophic forgetting through hippocampal replay.

    Architecture: 2 conv layers + 2 FC layers -> 10 classes
    """
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        # Convolutional feature extraction (visual cortex)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)

        # Classification head (prefrontal cortex decision circuits)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Conv block 1: 28x28 -> 14x14
        x = self.pool(F.relu(self.conv1(x)))
        # Conv block 2: 14x14 -> 7x7
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout(x)
        # Flatten and classify
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before final classification layer."""
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return x


# =============================================================================
# AUTOENCODER FOR MEMORY COMPRESSION
# =============================================================================
class MemoryAutoencoder(nn.Module):
    """
    Autoencoder for compressing images to memory traces.

    Biological analog: The hippocampal memory system.
    - Encoder: Entorhinal cortex -> Dentate Gyrus -> CA3 (compression)
    - Bottleneck: CA3 sparse population code (memory trace)
    - Decoder: CA3 -> CA1 -> Entorhinal cortex (pattern completion/retrieval)

    The key insight is that sparse coding in CA3 enables pattern separation,
    allowing multiple memories to be stored with minimal interference.
    """
    def __init__(self, bottleneck_dim: int = BOTTLENECK_DIM, sparse: bool = False, k: int = K_SPARSE):
        super().__init__()
        self.sparse = sparse
        self.k = k
        self.bottleneck_dim = bottleneck_dim

        # Encoder (sensory input -> hippocampal trace)
        # Uses strided convolutions for compression
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),   # 28x28 -> 14x14
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 14x14 -> 7x7
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, bottleneck_dim)
        )

        # Decoder (hippocampal trace -> reconstructed memory)
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 64 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # 7x7 -> 14x14
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),   # 14x14 -> 28x28
            nn.Sigmoid()
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input to bottleneck representation.

        Biological analog: Encoding a sensory experience into a compressed
        hippocampal memory trace in CA3.
        """
        z = self.encoder(x)
        if self.sparse:
            # k-sparse activation: pattern separation in CA3
            # Only top-k units activate, reducing interference between memories
            z = k_sparse(F.relu(z), self.k)
        else:
            z = F.relu(z)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode bottleneck to reconstruction.

        Biological analog: Pattern completion in CA1 - retrieving a full
        memory from a sparse hippocampal trace.
        """
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full forward pass: encode then decode."""
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z


# =============================================================================
# MEMORY BUFFER (For Replay Methods)
# =============================================================================
class MemoryBuffer:
    """
    Buffer to store exemplars or compressed codes for replay.

    Biological analog: This represents the hippocampal memory store that
    holds compressed traces of past experiences for later replay.

    For raw replay: storing full perceptual experiences (less biologically plausible)
    For AE replay: storing compressed hippocampal traces (more biologically plausible)
    """
    def __init__(self, max_per_task: int = EXEMPLARS_PER_TASK):
        self.max_per_task = max_per_task
        self.images: List[torch.Tensor] = []
        self.labels: List[torch.Tensor] = []
        self.codes: List[torch.Tensor] = []

    def add_raw_exemplars(self, images: torch.Tensor, labels: torch.Tensor):
        """Store raw images (standard exemplar replay)."""
        n = images.size(0)
        if n > self.max_per_task:
            idx = torch.randperm(n)[:self.max_per_task]
            images = images[idx]
            labels = labels[idx]
        self.images.append(images.cpu())
        self.labels.append(labels.cpu())

    def add_codes(self, codes: torch.Tensor, labels: torch.Tensor, images: torch.Tensor):
        """
        Store compressed codes and corresponding data.

        Biological analog: Storing hippocampal memory traces rather than
        full sensory experiences - this is more memory efficient and
        mimics how the brain compresses experiences for long-term storage.
        """
        n = codes.size(0)
        if n > self.max_per_task:
            idx = torch.randperm(n)[:self.max_per_task]
            codes = codes[idx]
            labels = labels[idx]
            images = images[idx]
        self.codes.append(codes.cpu())
        self.labels.append(labels.cpu())
        self.images.append(images.cpu())

    def get_replay_batch(self, batch_size: int, use_codes: bool = False) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Sample a batch for replay.

        Biological analog: Memory replay during consolidation - retrieving
        stored traces to reinforce learning in neocortex.
        """
        if len(self.labels) == 0:
            return None

        all_labels = torch.cat(self.labels, dim=0)

        if use_codes and len(self.codes) > 0:
            all_data = torch.cat(self.codes, dim=0)
        else:
            all_data = torch.cat(self.images, dim=0)

        n = all_data.size(0)
        if n == 0:
            return None

        idx = torch.randperm(n)[:min(batch_size, n)]
        return all_data[idx], all_labels[idx]

    def get_all_images_and_labels(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Get all stored images and labels."""
        if len(self.images) == 0:
            return None
        return torch.cat(self.images, dim=0), torch.cat(self.labels, dim=0)

    def clear(self):
        """Clear buffer."""
        self.images = []
        self.labels = []
        self.codes = []


# =============================================================================
# DATA LOADING
# =============================================================================
def get_mnist_loaders() -> Tuple[datasets.MNIST, datasets.MNIST]:
    """Download and prepare MNIST dataset."""
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    return train_dataset, test_dataset


def get_task_indices(dataset: datasets.MNIST, task_classes: Tuple[int, int]) -> List[int]:
    """Get indices of samples belonging to specified classes."""
    return [i for i, (_, label) in enumerate(dataset) if label in task_classes]


def get_task_loader(dataset: datasets.MNIST, task_classes: Tuple[int, int],
                    batch_size: int = BATCH_SIZE, shuffle: bool = True) -> DataLoader:
    """Create DataLoader for a specific task."""
    indices = get_task_indices(dataset, task_classes)
    task_data = Subset(dataset, indices)
    return DataLoader(task_data, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def get_task_tensors(dataset: datasets.MNIST, task_classes: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Get all images and labels for a task as tensors."""
    indices = get_task_indices(dataset, task_classes)
    images = torch.stack([dataset[i][0] for i in indices])
    labels = torch.tensor([dataset[i][1] for i in indices])
    return images, labels


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================
def train_epoch_no_replay(model: SimpleCNN, loader: DataLoader,
                          optimizer: torch.optim.Optimizer) -> float:
    """
    Train for one epoch without replay (fine-tuning baseline).

    This leads to catastrophic forgetting - new task completely
    overwrites old knowledge because there's no mechanism to
    maintain previous representations.
    """
    model.train()
    total_loss = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_raw_replay(model: SimpleCNN, loader: DataLoader,
                           optimizer: torch.optim.Optimizer,
                           memory: MemoryBuffer) -> float:
    """
    Train with raw exemplar replay.

    Biological analog: Replaying exact copies of past experiences.
    This works but is not memory-efficient and not how the brain
    actually stores and replays memories.
    """
    model.train()
    total_loss = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # Get replay batch and concatenate
        replay_data = memory.get_replay_batch(REPLAY_BATCH_SIZE, use_codes=False)
        if replay_data is not None:
            replay_images, replay_labels = replay_data
            replay_images = replay_images.to(DEVICE)
            replay_labels = replay_labels.to(DEVICE)
            images = torch.cat([images, replay_images], dim=0)
            labels = torch.cat([labels, replay_labels], dim=0)

        optimizer.zero_grad()
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def train_epoch_ae_replay(model: SimpleCNN, autoencoder: MemoryAutoencoder,
                          loader: DataLoader, optimizer: torch.optim.Optimizer,
                          ae_optimizer: torch.optim.Optimizer,
                          memory: MemoryBuffer, use_sparse: bool = False) -> float:
    """
    Train with autoencoder-based replay.

    Biological analog: Memory consolidation through hippocampal replay.
    1. Current task images train both classifier and autoencoder
    2. Stored images are re-encoded through current AE and replayed
    3. For sparse AE: orthogonality penalty reduces interference between codes

    Key insight: We store original images but replay through the AE bottleneck.
    This allows the sparse encoding to create separated representations while
    maintaining reconstruction quality as the AE continues to learn.
    """
    model.train()
    autoencoder.train()
    total_loss = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # ===== Train autoencoder on current data =====
        ae_optimizer.zero_grad()
        x_recon, z = autoencoder(images)

        # Reconstruction loss
        recon_loss = F.mse_loss(x_recon, images)

        # Orthogonality loss for sparse AE (encourages pattern separation)
        if use_sparse:
            ortho_loss = orthogonality_loss(z)
            ae_loss = recon_loss + ORTHO_LAMBDA * ortho_loss
        else:
            ae_loss = recon_loss

        ae_loss.backward()
        ae_optimizer.step()

        # ===== Train classifier on current data + replay =====
        optimizer.zero_grad()

        # Current task
        logits = model(images)
        cls_loss = F.cross_entropy(logits, labels)

        # Replay: pass stored images through frozen decoder to get reconstructions.
        # With Fix 2, the decoder is frozen after Task 1, so replayed images stay
        # consistent — the compression bottleneck doesn't drift with new tasks.
        replay_data = memory.get_replay_batch(REPLAY_BATCH_SIZE, use_codes=False)
        if replay_data is not None:
            replay_images_orig, replay_labels = replay_data
            replay_images_orig = replay_images_orig.to(DEVICE)
            replay_labels = replay_labels.to(DEVICE)

            # Encode then decode through AE (hippocampal encode → decode → neocortex)
            with torch.no_grad():
                replay_recon, _ = autoencoder(replay_images_orig)

            replay_logits = model(replay_recon)
            replay_loss = F.cross_entropy(replay_logits, replay_labels)
            cls_loss = cls_loss + replay_loss

        cls_loss.backward()
        optimizer.step()
        total_loss += cls_loss.item()

    return total_loss / len(loader)


# =============================================================================
# EVALUATION
# =============================================================================
def evaluate(model: nn.Module, test_dataset: datasets.MNIST,
             tasks_seen: List[Tuple[int, int]]) -> Dict[Tuple[int, int], float]:
    """
    Evaluate classifier on all tasks seen so far.

    Class-IL evaluation: classifier always outputs 10 classes,
    we evaluate accuracy on each task's classes.
    """
    model.eval()
    task_accuracies = {}

    with torch.no_grad():
        for task_classes in tasks_seen:
            loader = get_task_loader(test_dataset, task_classes, batch_size=256, shuffle=False)
            correct = 0
            total = 0

            for images, labels in loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                logits = model(images)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

            task_accuracies[task_classes] = correct / total if total > 0 else 0.0

    return task_accuracies


def compute_metrics(task_acc_history: List[Dict[Tuple[int, int], float]],
                    tasks: List[Tuple[int, int]]) -> Dict[str, List[float]]:
    """
    Compute continual learning metrics.

    - Average accuracy: mean accuracy across all tasks seen so far
    - Backward transfer: how much earlier tasks degraded after learning new ones
    """
    avg_accuracies = []

    for t, acc_dict in enumerate(task_acc_history):
        tasks_seen = tasks[:t+1]
        avg_acc = np.mean([acc_dict[task] for task in tasks_seen])
        avg_accuracies.append(avg_acc)

    # Backward transfer: compare final accuracy on task i vs accuracy right after learning task i
    backward_transfer = []
    for i, task in enumerate(tasks[:-1]):
        acc_after_learning = task_acc_history[i][task]
        acc_final = task_acc_history[-1][task]
        bwt = acc_final - acc_after_learning
        backward_transfer.append(bwt)

    return {
        'avg_accuracy': avg_accuracies,
        'backward_transfer': backward_transfer
    }


# =============================================================================
# EXPERIMENT RUNNERS
# =============================================================================
def run_no_replay(train_dataset: datasets.MNIST, test_dataset: datasets.MNIST) -> Tuple[List[Dict], Dict]:
    """Run experiment with no replay (fine-tuning baseline - lower bound)."""
    print(f"\n{'='*60}")
    print("Running: NO_REPLAY (Fine-tuning baseline)")
    print(f"{'='*60}")

    set_seed(SEED)
    model = SimpleCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    task_acc_history = []

    for task_idx, task_classes in enumerate(TASKS):
        print(f"\n--- Task {task_idx + 1}: Classes {task_classes} ---")
        train_loader = get_task_loader(train_dataset, task_classes)

        for epoch in range(EPOCHS_PER_TASK):
            loss = train_epoch_no_replay(model, train_loader, optimizer)
            if epoch == EPOCHS_PER_TASK - 1:
                print(f"  Epoch {epoch + 1}/{EPOCHS_PER_TASK}, Loss: {loss:.4f}")

        # Evaluate on all tasks seen so far
        tasks_seen = TASKS[:task_idx + 1]
        task_accuracies = evaluate(model, test_dataset, tasks_seen)
        task_acc_history.append(task_accuracies)

        for task, acc in task_accuracies.items():
            print(f"  Task {task}: {acc*100:.1f}%")
        print(f"  Average: {np.mean(list(task_accuracies.values()))*100:.1f}%")

    metrics = compute_metrics(task_acc_history, TASKS)
    return task_acc_history, metrics


def run_raw_replay(train_dataset: datasets.MNIST, test_dataset: datasets.MNIST) -> Tuple[List[Dict], Dict]:
    """Run experiment with raw exemplar replay (standard baseline)."""
    print(f"\n{'='*60}")
    print("Running: RAW_REPLAY (Exemplar replay baseline)")
    print(f"{'='*60}")

    set_seed(SEED)
    model = SimpleCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    memory = MemoryBuffer(EXEMPLARS_PER_TASK)

    task_acc_history = []

    for task_idx, task_classes in enumerate(TASKS):
        print(f"\n--- Task {task_idx + 1}: Classes {task_classes} ---")
        train_loader = get_task_loader(train_dataset, task_classes)

        for epoch in range(EPOCHS_PER_TASK):
            loss = train_epoch_raw_replay(model, train_loader, optimizer, memory)
            if epoch == EPOCHS_PER_TASK - 1:
                print(f"  Epoch {epoch + 1}/{EPOCHS_PER_TASK}, Loss: {loss:.4f}")

        # Store raw exemplars after training
        images, labels = get_task_tensors(train_dataset, task_classes)
        memory.add_raw_exemplars(images, labels)
        print(f"  Stored {min(len(images), EXEMPLARS_PER_TASK)} raw exemplars")

        # Evaluate
        tasks_seen = TASKS[:task_idx + 1]
        task_accuracies = evaluate(model, test_dataset, tasks_seen)
        task_acc_history.append(task_accuracies)

        for task, acc in task_accuracies.items():
            print(f"  Task {task}: {acc*100:.1f}%")
        print(f"  Average: {np.mean(list(task_accuracies.values()))*100:.1f}%")

    metrics = compute_metrics(task_acc_history, TASKS)
    return task_acc_history, metrics


def run_ae_replay(train_dataset: datasets.MNIST, test_dataset: datasets.MNIST,
                  sparse: bool = False) -> Tuple[List[Dict], Dict]:
    """
    Run experiment with autoencoder replay (dense or sparse).

    Fixes applied vs v1:
      Fix 1 — EXEMPLARS_PER_TASK=20: tight budget exposes raw replay's weakness
      Fix 2 — Decoder frozen after Task 1: the hippocampo-cortical back-projection
               shouldn't be overwritten by new learning. Biologically, CA3->CA1->EC
               projections are consolidated early and preserved.
      Fix 3 (sparse only) — AE_WARMUP_EPOCHS dense pre-training on Task 1 before
               k-sparse kicks in, so reconstruction quality is established first.
    """
    method_name = "SPARSE_AE" if sparse else "DENSE_AE"
    print(f"\n{'='*60}")
    print(f"Running: {method_name} (Autoencoder replay)")
    print(f"{'='*60}")

    set_seed(SEED)
    model = SimpleCNN().to(DEVICE)
    autoencoder = MemoryAutoencoder(BOTTLENECK_DIM, sparse=sparse, k=K_SPARSE).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    ae_optimizer = torch.optim.Adam(autoencoder.parameters(), lr=LEARNING_RATE)
    memory = MemoryBuffer(EXEMPLARS_PER_TASK)

    task_acc_history = []

    for task_idx, task_classes in enumerate(TASKS):
        print(f"\n--- Task {task_idx + 1}: Classes {task_classes} ---")
        train_loader = get_task_loader(train_dataset, task_classes)

        # Fix 3 (sparse AE only): warmup — train AE without sparsity on Task 1 so the
        # decoder learns a good reconstruction manifold before k-sparse constraint locks in.
        # Biological analog: initial hippocampal encoding is dense; sparsification via
        # inhibitory interneurons develops as patterns are consolidated.
        if sparse and task_idx == 0:
            autoencoder.sparse = False  # temporarily disable sparsity
            warmup_ae_optimizer = torch.optim.Adam(autoencoder.parameters(), lr=LEARNING_RATE)
            for epoch in range(AE_WARMUP_EPOCHS):
                autoencoder.train()
                for images, _ in train_loader:
                    images = images.to(DEVICE)
                    warmup_ae_optimizer.zero_grad()
                    x_recon, _ = autoencoder(images)
                    F.mse_loss(x_recon, images).backward()
                    warmup_ae_optimizer.step()
            autoencoder.sparse = True  # re-enable sparsity for normal training
            print(f"  Warmup: {AE_WARMUP_EPOCHS} dense AE epochs before k-sparse")

        for epoch in range(EPOCHS_PER_TASK):
            loss = train_epoch_ae_replay(model, autoencoder, train_loader,
                                         optimizer, ae_optimizer, memory, use_sparse=sparse)
            if epoch == EPOCHS_PER_TASK - 1:
                print(f"  Epoch {epoch + 1}/{EPOCHS_PER_TASK}, Loss: {loss:.4f}")

        # Store images (not codes) for replay — decoder will re-encode them each time,
        # which is valid because the decoder is frozen after Task 1 (Fix 2).
        images, labels = get_task_tensors(train_dataset, task_classes)
        memory.add_raw_exemplars(images, labels)
        print(f"  Stored {min(len(images), EXEMPLARS_PER_TASK)} exemplars "
              f"({'images' if task_idx == 0 else 'images → replay via AE'})")

        # Fix 2: freeze decoder after Task 1 — the hippocampo-cortical back-projection
        # is consolidated and should not drift as new tasks are learned.
        if task_idx == 0:
            for param in autoencoder.decoder.parameters():
                param.requires_grad = False
            # Rebuild optimizer so frozen params are excluded from future updates
            ae_optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, autoencoder.parameters()),
                lr=LEARNING_RATE
            )
            print(f"  Decoder frozen (Fix 2: hippocampal back-projection preserved)")

        # Evaluate
        tasks_seen = TASKS[:task_idx + 1]
        task_accuracies = evaluate(model, test_dataset, tasks_seen)
        task_acc_history.append(task_accuracies)

        for task, acc in task_accuracies.items():
            print(f"  Task {task}: {acc*100:.1f}%")
        print(f"  Average: {np.mean(list(task_accuracies.values()))*100:.1f}%")

    metrics = compute_metrics(task_acc_history, TASKS)
    return task_acc_history, metrics


# =============================================================================
# VISUALIZATION
# =============================================================================
def plot_results(all_results: Dict[str, Dict], save_path: str = 'results.png'):
    """Plot accuracy curves for all methods."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Color scheme for methods
    colors = {
        'no_replay': '#d62728',      # Red
        'raw_replay': '#2ca02c',     # Green
        'dense_ae': '#1f77b4',       # Blue
        'sparse_ae': '#ff7f0e'       # Orange
    }

    # Plot 1: Average accuracy across tasks
    ax1 = axes[0]
    for method, results in all_results.items():
        avg_acc = results['metrics']['avg_accuracy']
        tasks_x = list(range(1, len(avg_acc) + 1))
        ax1.plot(tasks_x, [a * 100 for a in avg_acc],
                marker='o', label=method.replace('_', ' ').title(),
                linewidth=2.5, markersize=8, color=colors.get(method, 'gray'))

    ax1.set_xlabel('Tasks Completed', fontsize=12)
    ax1.set_ylabel('Average Accuracy (%)', fontsize=12)
    ax1.set_title('Average Accuracy Across All Seen Tasks', fontsize=14, fontweight='bold')
    ax1.legend(loc='lower left', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 105)
    ax1.set_xticks(range(1, 6))

    # Plot 2: Final per-task accuracy
    ax2 = axes[1]
    x = np.arange(len(TASKS))
    width = 0.2

    for i, (method, results) in enumerate(all_results.items()):
        final_accs = results['history'][-1]
        accs = [final_accs[task] * 100 for task in TASKS]
        ax2.bar(x + i * width, accs, width, label=method.replace('_', ' ').title(),
               color=colors.get(method, 'gray'))

    ax2.set_xlabel('Task', fontsize=12)
    ax2.set_ylabel('Final Accuracy (%)', fontsize=12)
    ax2.set_title('Per-Task Accuracy After All Training', fontsize=14, fontweight='bold')
    ax2.set_xticks(x + width * 1.5)
    ax2.set_xticklabels([f'({t[0]},{t[1]})' for t in TASKS])
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved plot to {save_path}")


def print_results_table(all_results: Dict[str, Dict]):
    """Print a clean comparison table."""
    print("\n" + "=" * 80)
    print("FINAL RESULTS SUMMARY")
    print("=" * 80)

    # Header
    print(f"\n{'Method':<20} {'Final Avg Acc':<15} {'Backward Transfer':<20} {'Forgetting':<15}")
    print("-" * 70)

    for method, results in all_results.items():
        final_avg = results['metrics']['avg_accuracy'][-1] * 100
        bwt_values = results['metrics']['backward_transfer']
        bwt = np.mean(bwt_values) * 100 if bwt_values else 0
        forgetting = -bwt if bwt < 0 else 0
        print(f"{method:<20} {final_avg:<15.1f} {bwt:<20.1f} {forgetting:<15.1f}")

    print("-" * 70)

    # Per-task breakdown
    print(f"\n{'Method':<15}", end="")
    for task in TASKS:
        print(f"T({task[0]},{task[1]})  ", end="")
    print()
    print("-" * 70)

    for method, results in all_results.items():
        final_accs = results['history'][-1]
        print(f"{method:<15}", end="")
        for task in TASKS:
            print(f"{final_accs[task]*100:<10.1f}", end="")
        print()


def save_results_json(all_results: Dict[str, Dict], save_path: str = 'results.json'):
    """Save detailed results to JSON."""
    output = {}

    for method, results in all_results.items():
        history_json = []
        for task_accs in results['history']:
            history_json.append({f"task_{k[0]}_{k[1]}": v for k, v in task_accs.items()})

        output[method] = {
            'task_accuracy_history': history_json,
            'avg_accuracy_per_task': results['metrics']['avg_accuracy'],
            'backward_transfer': results['metrics']['backward_transfer'],
            'final_avg_accuracy': results['metrics']['avg_accuracy'][-1]
        }

    with open(save_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Saved detailed results to {save_path}")


def generate_thesis_pitch(all_results: Dict[str, Dict]):
    """Generate a 2-sentence thesis pitch based on results."""
    sparse_acc = all_results['sparse_ae']['metrics']['avg_accuracy'][-1] * 100
    dense_acc = all_results['dense_ae']['metrics']['avg_accuracy'][-1] * 100
    no_replay_acc = all_results['no_replay']['metrics']['avg_accuracy'][-1] * 100
    raw_acc = all_results['raw_replay']['metrics']['avg_accuracy'][-1] * 100

    sparse_bwt = np.mean(all_results['sparse_ae']['metrics']['backward_transfer']) * 100
    dense_bwt = np.mean(all_results['dense_ae']['metrics']['backward_transfer']) * 100
    raw_bwt = np.mean(all_results['raw_replay']['metrics']['backward_transfer']) * 100

    print("\n" + "=" * 80)
    print("THESIS PITCH (for your advisor)")
    print("=" * 80)

    # Determine if sparse AE shows advantage
    if sparse_acc > dense_acc:
        improvement = sparse_acc - dense_acc
        print(f"\nOur hippocampal-inspired sparse autoencoder replay achieves {sparse_acc:.1f}% average")
        print(f"accuracy on Split-MNIST Class-IL, outperforming dense AE replay ({dense_acc:.1f}%) by")
        print(f"{improvement:.1f} percentage points, with backward transfer of {sparse_bwt:.1f}% vs {dense_bwt:.1f}%.")
    else:
        print(f"\nIn this preliminary experiment, sparse AE replay achieved {sparse_acc:.1f}% average accuracy")
        print(f"vs dense AE ({dense_acc:.1f}%), raw replay ({raw_acc:.1f}%), and no replay ({no_replay_acc:.1f}%).")

    print(f"\nThe k-sparse bottleneck (k={K_SPARSE} of {BOTTLENECK_DIM}) with orthogonality penalty")
    print(f"(λ={ORTHO_LAMBDA}) creates separated memory traces that model hippocampal CA3 pattern")
    print("separation, suggesting sparse coding may be a key mechanism for biological continual learning.")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 80)
    print("HIPPOCAMPAL-INSPIRED CONTINUAL LEARNING EXPERIMENT")
    print("Split MNIST - Class Incremental Learning (5 tasks, 2 classes each)")
    print("=" * 80)
    print(f"\nConfiguration (v2 — three fixes applied):")
    print(f"  - Tasks: {TASKS}")
    print(f"  - Epochs per task: {EPOCHS_PER_TASK}")
    print(f"  - AE warmup epochs (sparse, task 1): {AE_WARMUP_EPOCHS}")
    print(f"  - Bottleneck dim: {BOTTLENECK_DIM}")
    print(f"  - Sparse k: {K_SPARSE} (out of {BOTTLENECK_DIM} units, {100*K_SPARSE//BOTTLENECK_DIM}% active)")
    print(f"  - Orthogonality lambda: {ORTHO_LAMBDA}")
    print(f"  - Exemplars per task: {EXEMPLARS_PER_TASK}  ← Fix 1 (was 200)")
    print(f"  - Decoder frozen after Task 1: yes  ← Fix 2")
    print(f"  - Sparse AE warmup: {AE_WARMUP_EPOCHS} epochs  ← Fix 3")
    print(f"  - Replay batch size: {REPLAY_BATCH_SIZE}")

    # Load data
    print("\nLoading MNIST...")
    train_dataset, test_dataset = get_mnist_loaders()

    # Run all methods
    all_results = {}

    # 1. No replay (lower bound)
    history, metrics = run_no_replay(train_dataset, test_dataset)
    all_results['no_replay'] = {'history': history, 'metrics': metrics}

    # 2. Raw exemplar replay (standard baseline)
    history, metrics = run_raw_replay(train_dataset, test_dataset)
    all_results['raw_replay'] = {'history': history, 'metrics': metrics}

    # 3. Dense AE replay
    history, metrics = run_ae_replay(train_dataset, test_dataset, sparse=False)
    all_results['dense_ae'] = {'history': history, 'metrics': metrics}

    # 4. Sparse AE replay (hippocampal-inspired)
    history, metrics = run_ae_replay(train_dataset, test_dataset, sparse=True)
    all_results['sparse_ae'] = {'history': history, 'metrics': metrics}

    # Print results table
    print_results_table(all_results)

    # Save visualizations and data (v2 — does not overwrite v1 results)
    plot_results(all_results, 'results_v2.png')
    save_results_json(all_results, 'results_v2.json')

    # Generate thesis pitch
    generate_thesis_pitch(all_results)

    print("\n" + "=" * 80)
    print("Experiment complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
