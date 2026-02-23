import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import json
import pandas as pd
from pathlib import Path


class ClassroomBehaviorDataset(Dataset):
    """
    Dataset class for classroom behavior images
    Supports both flat and hierarchical classification
    """
    def __init__(self, data_dir, split='train', transform=None, hierarchical=False):
        """
        Args:
            data_dir: Path to dataset directory
            split: 'train', 'val', or 'test'
            transform: Image transformations
            hierarchical: If True, return role and action labels separately
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.hierarchical = hierarchical

        # Load annotations and images
        self.samples = []
        self.class_to_idx = {}
        self.role_to_idx = {}
        self.action_to_idx = {}

        self._load_data()

    def _load_data(self):
        """Load dataset - will be implemented after exploring dataset structure"""
        # Placeholder - will update once we see the actual dataset format
        pass

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        if self.hierarchical:
            role_label, action_label = label
            return image, role_label, action_label
        else:
            return image, label


def get_transforms(img_size=224, augment=True):
    """
    Get image transformations for training and evaluation

    Args:
        img_size: Target image size
        augment: Whether to apply data augmentation
    """
    if augment:
        transform = transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    return transform


def get_dataloaders(data_dir, batch_size=32, num_workers=4, img_size=224,
                   hierarchical=False):
    """
    Create train, validation, and test data loaders

    Args:
        data_dir: Path to dataset directory
        batch_size: Batch size
        num_workers: Number of worker processes
        img_size: Target image size
        hierarchical: Whether to use hierarchical labels

    Returns:
        train_loader, val_loader, test_loader, class_info
    """
    # Transformations
    train_transform = get_transforms(img_size=img_size, augment=True)
    eval_transform = get_transforms(img_size=img_size, augment=False)

    # Create datasets
    train_dataset = ClassroomBehaviorDataset(
        data_dir=data_dir,
        split='train',
        transform=train_transform,
        hierarchical=hierarchical
    )

    val_dataset = ClassroomBehaviorDataset(
        data_dir=data_dir,
        split='val',
        transform=eval_transform,
        hierarchical=hierarchical
    )

    test_dataset = ClassroomBehaviorDataset(
        data_dir=data_dir,
        split='test',
        transform=eval_transform,
        hierarchical=hierarchical
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # Gather class information
    class_info = {
        'num_classes': len(train_dataset.class_to_idx),
        'class_to_idx': train_dataset.class_to_idx,
        'idx_to_class': {v: k for k, v in train_dataset.class_to_idx.items()}
    }

    if hierarchical:
        class_info['num_roles'] = len(train_dataset.role_to_idx)
        class_info['num_actions'] = len(train_dataset.action_to_idx)
        class_info['role_to_idx'] = train_dataset.role_to_idx
        class_info['action_to_idx'] = train_dataset.action_to_idx
        class_info['idx_to_role'] = {v: k for k, v in train_dataset.role_to_idx.items()}
        class_info['idx_to_action'] = {v: k for k, v in train_dataset.action_to_idx.items()}

    return train_loader, val_loader, test_loader, class_info


def create_hierarchy_mapping(classes):
    """
    Create hierarchy mapping from flat class labels to role + action

    Example:
        'student_writing' -> role: 'student', action: 'writing'
        'teacher_lecturing' -> role: 'teacher', action: 'lecturing'

    Args:
        classes: List of class names

    Returns:
        hierarchy_map: Dict mapping class_idx to (role_idx, action_idx)
        role_to_idx: Dict mapping role names to indices
        action_to_idx: Dict mapping action names to indices
    """
    roles = set()
    actions = set()

    # Extract roles and actions from class names
    for cls in classes:
        if '_' in cls:
            role, action = cls.split('_', 1)
            roles.add(role)
            actions.add(action)
        else:
            # If no underscore, treat as action only (generic role)
            actions.add(cls)

    roles = sorted(list(roles))
    actions = sorted(list(actions))

    role_to_idx = {role: idx for idx, role in enumerate(roles)}
    action_to_idx = {action: idx for idx, action in enumerate(actions)}

    # Create mapping
    hierarchy_map = {}
    for idx, cls in enumerate(classes):
        if '_' in cls:
            role, action = cls.split('_', 1)
            hierarchy_map[idx] = (role_to_idx[role], action_to_idx[action])
        else:
            # Default role (e.g., 'general')
            hierarchy_map[idx] = (0, action_to_idx[cls])

    return hierarchy_map, role_to_idx, action_to_idx
