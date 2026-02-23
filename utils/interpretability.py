import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class ShortcutLearningAnalyzer:
    """
    Analyze shortcut learning and spurious correlations
    Implements background sensitivity tests as recommended by professor
    """
    def __init__(self, model, device='cuda'):
        """
        Args:
            model: Trained model
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.model.eval()

    def background_sensitivity_test(self, dataloader, blur_radius=51):
        """
        Test model's reliance on background vs foreground

        Professor's recommendation:
        - Blur or mask background regions
        - Keep foreground intact
        - Measure performance drop

        Args:
            dataloader: Test dataloader
            blur_radius: Gaussian blur kernel size for background

        Returns:
            performance_original: Accuracy on original images
            performance_blurred: Accuracy on background-blurred images
            degradation: Performance drop percentage
        """
        print("\n" + "="*70)
        print("BACKGROUND SENSITIVITY TEST")
        print("="*70)
        print("Testing model reliance on background cues...")

        correct_original = 0
        correct_blurred = 0
        total = 0

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                # Original predictions
                outputs_original = self.model(images)
                _, pred_original = outputs_original.max(1)
                correct_original += pred_original.eq(labels).sum().item()

                # Create background-blurred images
                blurred_images = self._blur_background(images, blur_radius)

                # Blurred predictions
                outputs_blurred = self.model(blurred_images)
                _, pred_blurred = outputs_blurred.max(1)
                correct_blurred += pred_blurred.eq(labels).sum().item()

                total += labels.size(0)

        acc_original = 100. * correct_original / total
        acc_blurred = 100. * correct_blurred / total
        degradation = acc_original - acc_blurred
        relative_degradation = 100. * degradation / acc_original

        print(f"\nOriginal Images Accuracy: {acc_original:.2f}%")
        print(f"Background-Blurred Images Accuracy: {acc_blurred:.2f}%")
        print(f"Performance Degradation: {degradation:.2f}% (Relative: {relative_degradation:.2f}%)")

        # Interpretation
        if degradation < 5:
            interpretation = "LOW background reliance (GOOD - robust model)"
        elif degradation < 15:
            interpretation = "MODERATE background reliance"
        else:
            interpretation = "HIGH background reliance (BAD - shortcut learning)"

        print(f"\nInterpretation: {interpretation}")
        print("="*70 + "\n")

        return {
            'acc_original': acc_original,
            'acc_blurred': acc_blurred,
            'degradation': degradation,
            'relative_degradation': relative_degradation,
            'interpretation': interpretation
        }

    def _blur_background(self, images, blur_radius):
        """
        Apply strong Gaussian blur to entire image (simulating background removal)

        Args:
            images: Batch of images (tensor)
            blur_radius: Blur kernel size

        Returns:
            blurred_images: Background-blurred images
        """
        blurred_images = []

        for img in images:
            # Convert to numpy
            img_np = img.cpu().numpy().transpose(1, 2, 0)

            # Denormalize (ImageNet stats)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_np = img_np * std + mean
            img_np = np.clip(img_np, 0, 1)

            # Apply Gaussian blur
            img_blurred = cv2.GaussianBlur(img_np, (blur_radius, blur_radius), 0)

            # Renormalize
            img_blurred = (img_blurred - mean) / std

            # Convert back to tensor
            img_blurred = torch.from_numpy(img_blurred.transpose(2, 0, 1)).float()
            blurred_images.append(img_blurred)

        return torch.stack(blurred_images).to(self.device)

    def counterfactual_cropping_test(self, dataloader, crop_regions=['top', 'bottom', 'center']):
        """
        Test model robustness to cropping different regions

        Professor's recommendation:
        - Crop out: Blackboard, Teacher desk, Seating layout
        - Compare attention shifts

        Args:
            dataloader: Test dataloader
            crop_regions: Regions to test

        Returns:
            results: Dict with accuracy for each crop
        """
        print("\n" + "="*70)
        print("COUNTERFACTUAL CROPPING TEST")
        print("="*70)

        results = {'original': 0}
        for region in crop_regions:
            results[region] = 0

        total = 0

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                # Original
                outputs = self.model(images)
                _, pred = outputs.max(1)
                results['original'] += pred.eq(labels).sum().item()

                # Test each crop region
                for region in crop_regions:
                    cropped = self._apply_crop(images, region)
                    outputs = self.model(cropped)
                    _, pred = outputs.max(1)
                    results[region] += pred.eq(labels).sum().item()

                total += labels.size(0)

        # Convert to percentages
        for key in results:
            results[key] = 100. * results[key] / total
            print(f"{key.capitalize():15s}: {results[key]:.2f}%")

        print("="*70 + "\n")
        return results

    def _apply_crop(self, images, region):
        """Apply cropping to specific region"""
        B, C, H, W = images.shape
        cropped = images.clone()

        if region == 'top':
            # Mask top 1/3 (typically blackboard area)
            cropped[:, :, :H//3, :] = 0
        elif region == 'bottom':
            # Mask bottom 1/3 (typically student desk area)
            cropped[:, :, 2*H//3:, :] = 0
        elif region == 'center':
            # Mask center (person)
            h_start, h_end = H//4, 3*H//4
            w_start, w_end = W//4, 3*W//4
            cropped[:, :, h_start:h_end, w_start:w_end] = 0

        return cropped


class GradCAMVisualizer:
    """
    Visualize model attention using Grad-CAM
    """
    def __init__(self, model, target_layer, device='cuda'):
        """
        Args:
            model: Trained model
            target_layer: Layer to visualize (typically last conv layer)
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.cam = GradCAM(model=model, target_layers=[target_layer])

    def visualize_batch(self, images, labels, predictions, class_names,
                       save_dir=None, num_samples=5):
        """
        Visualize Grad-CAM for a batch of images

        Args:
            images: Batch of images (tensor)
            labels: True labels
            predictions: Predicted labels
            class_names: List of class names
            save_dir: Directory to save visualizations
            num_samples: Number of samples to visualize
        """
        num_samples = min(num_samples, len(images))

        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)

        for idx in range(num_samples):
            img = images[idx]
            true_label = labels[idx].item()
            pred_label = predictions[idx].item()

            # Denormalize image for visualization
            img_np = img.cpu().numpy().transpose(1, 2, 0)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_np = img_np * std + mean
            img_np = np.clip(img_np, 0, 1)

            # Generate Grad-CAM
            input_tensor = img.unsqueeze(0).to(self.device)
            targets = [ClassifierOutputTarget(pred_label)]
            grayscale_cam = self.cam(input_tensor=input_tensor, targets=targets)
            grayscale_cam = grayscale_cam[0, :]

            # Create visualization
            cam_image = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

            # Plot
            axes[idx, 0].imshow(img_np)
            axes[idx, 0].set_title(f'Original\nTrue: {class_names[true_label]}')
            axes[idx, 0].axis('off')

            axes[idx, 1].imshow(grayscale_cam, cmap='jet')
            axes[idx, 1].set_title(f'Attention Map\nPred: {class_names[pred_label]}')
            axes[idx, 1].axis('off')

            axes[idx, 2].imshow(cam_image)
            axes[idx, 2].set_title('Grad-CAM Overlay')
            axes[idx, 2].axis('off')

        plt.tight_layout()

        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, 'gradcam_visualization.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Grad-CAM visualization saved to {save_path}")

        return fig


def compare_attention_maps(flat_model, hierarchical_model, images, labels,
                          flat_target_layer, hier_target_layer,
                          class_names, save_path=None):
    """
    Compare attention maps between flat and hierarchical models

    Args:
        flat_model: Flat classification model
        hierarchical_model: Hierarchical classification model
        images: Batch of images
        labels: True labels
        flat_target_layer: Target layer for flat model
        hier_target_layer: Target layer for hierarchical model
        class_names: List of class names
        save_path: Path to save comparison
    """
    num_samples = min(3, len(images))

    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    # Initialize Grad-CAM for both models
    flat_cam = GradCAM(model=flat_model, target_layers=[flat_target_layer])
    hier_cam = GradCAM(model=hierarchical_model, target_layers=[hier_target_layer])

    for idx in range(num_samples):
        img = images[idx]
        true_label = labels[idx].item()

        # Denormalize
        img_np = img.cpu().numpy().transpose(1, 2, 0)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_np = img_np * std + mean
        img_np = np.clip(img_np, 0, 1)

        # Original image
        axes[idx, 0].imshow(img_np)
        axes[idx, 0].set_title(f'Original\nTrue: {class_names[true_label]}')
        axes[idx, 0].axis('off')

        # Flat model attention
        input_tensor = img.unsqueeze(0)
        targets = [ClassifierOutputTarget(true_label)]

        flat_attention = flat_cam(input_tensor=input_tensor, targets=targets)[0]
        flat_overlay = show_cam_on_image(img_np, flat_attention, use_rgb=True)

        axes[idx, 1].imshow(flat_overlay)
        axes[idx, 1].set_title('Flat Model\nAttention')
        axes[idx, 1].axis('off')

        # Hierarchical model attention
        hier_attention = hier_cam(input_tensor=input_tensor, targets=targets)[0]
        hier_overlay = show_cam_on_image(img_np, hier_attention, use_rgb=True)

        axes[idx, 2].imshow(hier_overlay)
        axes[idx, 2].set_title('Hierarchical Model\nAttention')
        axes[idx, 2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Attention comparison saved to {save_path}")

    return fig
