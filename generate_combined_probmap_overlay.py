"""
Generate combined probability map overlays (all classes in one image).
Like segmentation overlay but for probability maps.
- One image for ground truth probabilities (RGB overlay)
- One image for prediction probabilities (RGB overlay)
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import config
import model as models

# Output directory
OUTPUT_DIR = "figure_assets"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def create_combined_probmap_overlay(prob_maps, original_image=None, alpha=0.6, title="Probability Map", 
                                   auto_scale=False):
    """
    Create a combined RGB probability map overlay from multiple class probabilities.
    Optionally overlay on the original grayscale image.
    
    Args:
        prob_maps: list of 3 numpy arrays (H, W), one per class
                  [muscle_prob, endometrium_prob, cavity_prob]
        original_image: Optional grayscale image to use as background (H, W)
        alpha: Transparency of probability overlay (0=transparent, 1=opaque)
        title: Title for the visualization
        auto_scale: If True, normalize to actual max value instead of assuming [0,1] range
    
    Returns:
        rgb_overlay: RGB image with probabilities as colors
    """
    # Create RGB probability map
    # Red channel = Muscle probability
    # Green channel = Endometrium probability
    # Blue channel = Cavity probability
    
    prob_rgb = np.zeros((*prob_maps[0].shape, 3), dtype=np.float32)
    prob_rgb[:, :, 0] = prob_maps[0]  # Red = Muscle
    prob_rgb[:, :, 1] = prob_maps[1]  # Green = Endometrium
    prob_rgb[:, :, 2] = prob_maps[2]  # Blue = Cavity
    
    # Auto-scale to actual max if requested
    if auto_scale:
        max_val = max(prob_maps[0].max(), prob_maps[1].max(), prob_maps[2].max())
        if max_val > 0:  # Avoid division by zero
            prob_rgb = prob_rgb / max_val
            print(f"  Auto-scaled to max value: {max_val:.3f}")
    
    if original_image is not None:
        # Normalize image to 0-1
        img_norm = original_image.astype(np.float32)
        if img_norm.max() > 1.0:
            img_norm = img_norm / 255.0
        
        # Create RGB version of grayscale image
        img_rgb = np.stack([img_norm, img_norm, img_norm], axis=-1)
        
        # Blend: alpha * probabilities + (1-alpha) * image
        rgb_overlay = alpha * prob_rgb + (1 - alpha) * img_rgb
        rgb_overlay = np.clip(rgb_overlay, 0, 1)
    else:
        rgb_overlay = prob_rgb
    
    return rgb_overlay


def save_probmap_overlay(rgb_overlay, filename, title, output_dir=OUTPUT_DIR):
    """Save the combined probability map overlay."""
    
    # Standard version with title
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(rgb_overlay, interpolation='bilinear')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
    ax.axis('off')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', label='Muscle'),
        Patch(facecolor='green', label='Endometrium'),
        Patch(facecolor='blue', label='Cavity')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    output_path = os.path.join(output_dir, filename)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ {filename}")
    
    # Minimal version (no title, no legend)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(rgb_overlay, interpolation='bilinear')
    ax.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    minimal_filename = filename.replace('.png', '_minimal.png')
    output_path = os.path.join(output_dir, minimal_filename)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', 
               facecolor='white', pad_inches=0)
    plt.close(fig)
    print(f"  ✓ {minimal_filename}")


def get_ground_truth_probmaps(mask_path, target_size=None):
    """
    Extract probability maps for all classes from ground truth mask.
    
    Args:
        mask_path: Path to mask file
        target_size: Tuple (H, W) to resize to, or None to keep original size
    
    Returns:
        list of 3 numpy arrays, one per class
    """
    mask = np.array(Image.open(mask_path).convert('L'))
    
    # Resize if target size specified
    if target_size is not None:
        # PIL resize expects (width, height), so reverse the tuple
        mask_pil = Image.fromarray(mask)
        mask_resized = mask_pil.resize((target_size[0], target_size[0]), Image.NEAREST)
        mask = np.array(mask_resized)
    
    prob_maps = []
    for class_idx in range(3):  # 3 classes
        class_label = class_idx + 1
        prob_map = (mask == class_label).astype(np.float32)
        prob_maps.append(prob_map)
    
    return prob_maps


def get_prediction_probmaps(image_path, model):
    """
    Generate probability maps for all classes from model prediction.
    
    Returns:
        list of 3 numpy arrays, one per class
    """
    img = Image.open(image_path).convert('L')
    
    transform = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
    ])
    
    img_tensor = transform(img).unsqueeze(0)
    
    model.eval()
    with torch.no_grad():
        output = model(img_tensor.to(config.DEVICE))
        
        if config.MODE == "multibinary":
            # Multi-binary: sigmoid probabilities
            probs = torch.sigmoid(output[0]).cpu().numpy()  # (3, H, W)
            prob_maps = [probs[i] for i in range(3)]
        else:
            # Multi-class: softmax probabilities
            probs = torch.softmax(output, dim=1)[0].cpu().numpy()  # (NUM_CLASSES, H, W)
            prob_maps = [probs[i+1] for i in range(3)]  # Skip background
    
    return prob_maps


def main():
    print("=" * 70)
    print("GENERATING COMBINED PROBABILITY MAP OVERLAYS")
    print("=" * 70)
    print("\nCreating RGB overlays where:")
    print("  🔴 Red   = Muscle probability")
    print("  🟢 Green = Endometrium probability")
    print("  🔵 Blue  = Cavity probability\n")
    
    # Load trained model
    model_path = os.path.join(config.MODELS_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        print(f"❌ ERROR: Model not found at {model_path}")
        print("Train the model first: python run.py")
        return
    
    print(f"📂 Loading model...")
    net = models.new_model()
    net.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    net.eval()
    print("✓ Model loaded!\n")
    
    # Get sample data
    mask_dir = config.MASK_DIR
    image_dir = config.DATA_DIR
    
    # Specify the image to use
    sample_name = "CC21460186D10FTETSDMODAObs1i_slice0.png"
    image_path = os.path.join(image_dir, sample_name)
    mask_path = os.path.join(mask_dir, sample_name)
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    print(f"📄 Processing: {sample_name}")
    print(f"💾 Output: {OUTPUT_DIR}/\n")
    
    # Load original image
    original_img = np.array(Image.open(image_path).convert('L'))
    # Resize to match probability map size (256x256)
    original_img_resized = np.array(Image.fromarray(original_img).resize(
        (config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR))
    
    print(f"📷 Original image: {original_img.shape} -> {original_img_resized.shape}")
    
    # Get probability maps for all classes (resized to match)
    print("\n--- Ground Truth ---")
    gt_prob_maps = get_ground_truth_probmaps(mask_path, target_size=(config.IMG_SIZE, config.IMG_SIZE))
    for i, class_name in enumerate(config.CLASS_NAMES):
        print(f"  {class_name}: {gt_prob_maps[i].sum():.0f} pixels")
    print(f"  Shape: {gt_prob_maps[0].shape}")
    
    # Create combined overlays for ground truth
    # 1. Without background (pure probabilities)
    gt_overlay_pure = create_combined_probmap_overlay(gt_prob_maps, 
                                                      original_image=None)
    save_probmap_overlay(gt_overlay_pure, "ground_truth_probmap_pure.png", 
                        "Ground Truth Probability Map")
    
    # 2. With image background
    gt_overlay_bg = create_combined_probmap_overlay(gt_prob_maps,
                                                    original_image=original_img_resized,
                                                    alpha=0.6)
    save_probmap_overlay(gt_overlay_bg, "ground_truth_probmap.png",
                        "Ground Truth Probability Map (Overlay)")
    
    print("\n--- Prediction ---")
    pred_prob_maps = get_prediction_probmaps(image_path, net)
    for i, class_name in enumerate(config.CLASS_NAMES):
        print(f"  {class_name}: mean prob = {pred_prob_maps[i].mean():.3f}")
    
    # Create combined overlays for prediction
    # 1. Without background (pure probabilities)
    pred_overlay_pure = create_combined_probmap_overlay(pred_prob_maps,
                                                        original_image=None)
    save_probmap_overlay(pred_overlay_pure, "prediction_probmap_pure.png",
                        "Prediction Probability Map")
    
    # 2. With image background
    pred_overlay_bg = create_combined_probmap_overlay(pred_prob_maps,
                                                      original_image=original_img_resized,
                                                      alpha=0.6)
    save_probmap_overlay(pred_overlay_bg, "prediction_probmap.png",
                        "Prediction Probability Map (Overlay)")
    
    # ========================================================================
    # V1: AUTO-SCALED VERSIONS (normalize to actual max instead of 0-1)
    # ========================================================================
    print("\n" + "=" * 70)
    print("GENERATING V1: AUTO-SCALED PROBABILITY MAPS")
    print("=" * 70)
    print("Normalizing to actual max value instead of [0,1] range\n")
    
    # Create V1 subfolder
    v1_output_dir = os.path.join(OUTPUT_DIR, "v1_autoscaled")
    os.makedirs(v1_output_dir, exist_ok=True)
    
    print("--- Ground Truth (V1 - Auto-scaled) ---")
    # Ground truth is already 0 or 1, so auto-scaling won't change it
    # But we'll generate it for consistency
    gt_overlay_pure_v1 = create_combined_probmap_overlay(gt_prob_maps, 
                                                         original_image=None,
                                                         auto_scale=True)
    save_probmap_overlay(gt_overlay_pure_v1, "ground_truth_probmap_pure_v1.png", 
                        "Ground Truth Probability Map (V1)", v1_output_dir)
    
    gt_overlay_bg_v1 = create_combined_probmap_overlay(gt_prob_maps,
                                                       original_image=original_img_resized,
                                                       alpha=0.6,
                                                       auto_scale=True)
    save_probmap_overlay(gt_overlay_bg_v1, "ground_truth_probmap_v1.png",
                        "Ground Truth Probability Map (V1 - Overlay)", v1_output_dir)
    
    print("\n--- Prediction (V1 - Auto-scaled) ---")
    pred_overlay_pure_v1 = create_combined_probmap_overlay(pred_prob_maps,
                                                           original_image=None,
                                                           auto_scale=True)
    save_probmap_overlay(pred_overlay_pure_v1, "prediction_probmap_pure_v1.png",
                        "Prediction Probability Map (V1)", v1_output_dir)
    
    pred_overlay_bg_v1 = create_combined_probmap_overlay(pred_prob_maps,
                                                         original_image=original_img_resized,
                                                         alpha=0.6,
                                                         auto_scale=True)
    save_probmap_overlay(pred_overlay_bg_v1, "prediction_probmap_v1.png",
                        "Prediction Probability Map (V1 - Overlay)", v1_output_dir)
    
    print("\n" + "=" * 70)
    print("✅ COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Files saved to:")
    print(f"   • {OUTPUT_DIR}/  (Standard [0,1] normalized)")
    print(f"   • {v1_output_dir}/  (V1 auto-scaled to max)\n")
    print("📋 Generated files:")
    print("\n   STANDARD VERSION ([0,1] range):")
    print("   • ground_truth_probmap_pure.png + _minimal.png")
    print("   • ground_truth_probmap.png + _minimal.png")
    print("   • prediction_probmap_pure.png + _minimal.png")
    print("   • prediction_probmap.png + _minimal.png")
    print("\n   V1 VERSION (auto-scaled to max):")
    print("   • ground_truth_probmap_pure_v1.png + _minimal.png")
    print("   • ground_truth_probmap_v1.png + _minimal.png")
    print("   • prediction_probmap_pure_v1.png + _minimal.png")
    print("   • prediction_probmap_v1.png + _minimal.png")
    print("\n💡 Comparison:")
    print("   Standard: Shows absolute probability values (0.0 - 1.0)")
    print("   V1:       Scaled to brightest prediction for better visibility")
    print("\n📊 Color interpretation:")
    print("   • 🔴 Red    = Muscle probability")
    print("   • 🟢 Green  = Endometrium probability")
    print("   • 🔵 Blue   = Cavity probability")
    print("   • Mixed colors = Multiple structures")
    print("   • Brightness   = Probability strength")


if __name__ == "__main__":
    main()
