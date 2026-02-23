import torch
import torch.nn as nn
import torchvision.models as models
import timm

class FlatClassifier(nn.Module):
    """
    Baseline Flat Classification Model
    Treats all classroom behaviors as independent classes
    """
    def __init__(self, num_classes, backbone='resnet50', pretrained=True):
        super(FlatClassifier, self).__init__()

        self.backbone_name = backbone

        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif backbone == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif backbone == 'efficientnet_b0':
            self.backbone = timm.create_model('efficientnet_b0', pretrained=pretrained)
            num_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        elif backbone == 'vit_base':
            self.backbone = timm.create_model('vit_base_patch16_224', pretrained=pretrained)
            num_features = self.backbone.head.in_features
            self.backbone.head = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output

    def get_features(self, x):
        """Extract features for interpretability analysis"""
        return self.backbone(x)


class HierarchicalClassifier(nn.Module):
    """
    Hierarchical Classification Model
    Two-head architecture: Role (student/teacher) + Action (specific behavior)

    As recommended by the professor: Option A - Two-Head Multi-Task Hierarchy
    Loss = α·L_role + β·L_action
    """
    def __init__(self, num_roles, num_actions, backbone='resnet50', pretrained=True,
                 role_weight=0.4, action_weight=0.6):
        super(HierarchicalClassifier, self).__init__()

        self.backbone_name = backbone
        self.role_weight = role_weight
        self.action_weight = action_weight

        # Shared backbone
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif backbone == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif backbone == 'efficientnet_b0':
            self.backbone = timm.create_model('efficientnet_b0', pretrained=pretrained)
            num_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        elif backbone == 'vit_base':
            self.backbone = timm.create_model('vit_base_patch16_224', pretrained=pretrained)
            num_features = self.backbone.head.in_features
            self.backbone.head = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # Shared feature layer
        self.shared_features = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Head 1: Role classification (student/teacher)
        self.role_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_roles)
        )

        # Head 2: Action classification (writing, lecturing, etc.)
        self.action_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_actions)
        )

    def forward(self, x):
        # Extract features from backbone
        backbone_features = self.backbone(x)
        shared_features = self.shared_features(backbone_features)

        # Two separate heads
        role_output = self.role_head(shared_features)
        action_output = self.action_head(shared_features)

        return role_output, action_output

    def get_features(self, x):
        """Extract features for interpretability analysis"""
        return self.backbone(x)

    def compute_loss(self, role_output, action_output, role_target, action_target, criterion):
        """
        Compute weighted hierarchical loss
        L = α·L_role + β·L_action
        """
        loss_role = criterion(role_output, role_target)
        loss_action = criterion(action_output, action_target)

        total_loss = (self.role_weight * loss_role) + (self.action_weight * loss_action)

        return total_loss, loss_role, loss_action


def get_model(model_type='flat', num_classes=None, num_roles=None, num_actions=None,
              backbone='resnet50', pretrained=True, device='cuda'):
    """
    Factory function to create models

    Args:
        model_type: 'flat' or 'hierarchical'
        num_classes: Total number of classes (for flat model)
        num_roles: Number of role classes (for hierarchical)
        num_actions: Number of action classes (for hierarchical)
        backbone: Backbone architecture
        pretrained: Use pretrained weights
        device: Device to load model on
    """
    if model_type == 'flat':
        if num_classes is None:
            raise ValueError("num_classes must be specified for flat model")
        model = FlatClassifier(num_classes=num_classes, backbone=backbone, pretrained=pretrained)

    elif model_type == 'hierarchical':
        if num_roles is None or num_actions is None:
            raise ValueError("num_roles and num_actions must be specified for hierarchical model")
        model = HierarchicalClassifier(num_roles=num_roles, num_actions=num_actions,
                                      backbone=backbone, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = model.to(device)
    return model


if __name__ == "__main__":
    # Test models
    print("Testing Flat Classifier...")
    flat_model = get_model('flat', num_classes=20, backbone='resnet50', device='cpu')
    test_input = torch.randn(2, 3, 224, 224)
    output = flat_model(test_input)
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Trainable parameters: {sum(p.numel() for p in flat_model.parameters() if p.requires_grad):,}")

    print("\n" + "="*50 + "\n")

    print("Testing Hierarchical Classifier...")
    hierarchical_model = get_model('hierarchical', num_roles=2, num_actions=18,
                                   backbone='resnet50', device='cpu')
    role_output, action_output = hierarchical_model(test_input)
    print(f"Input shape: {test_input.shape}")
    print(f"Role output shape: {role_output.shape}")
    print(f"Action output shape: {action_output.shape}")
    print(f"Trainable parameters: {sum(p.numel() for p in hierarchical_model.parameters() if p.requires_grad):,}")
