"""
Run inference on a single PNG image and generate segmentation overlay.
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
from torchvision import transforms
from scipy.ndimage import binary_erosion

import config
import model as models

# --- Configuration ---
IMAGE_PATH = os.path.join("png_data", "images", "CC21460186D10FTETSDMODAObs1i_slice0.png")
OUTPUT_DIR = "figure_assets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = np.array([
    [0, 0, 0],      # Background
    [255, 0, 0],    # Muscle (red)
    [0, 255, 0],    # Endometrium (green)
    [0, 0, 255],    # Cavity (blue)
]) / 255.0

TRANSFORM = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
])


def mask_to_color(mask):
    """Convert class mask to RGB color overlay."""
    h, w = mask.shape
    color = np.zeros((h, w, 3))
    for c in range(config.NUM_CLASSES + 1):  # Include background
        color[mask == c] = COLORS[c]
    return color


def predict(model, img_tensor):
    """Run inference on a single (1,1,H,W) tensor. Returns (H,W) class mask."""
    model.eval()
    with torch.no_grad():
        out = model(img_tensor.to(config.DEVICE))  # (1,3,H,W)
        if config.MODE == "multibinary":
            probs = torch.sigmoid(out[0]).cpu().numpy()  # (3,H,W)
            binary = np.stack([probs[i] > config.THRESHOLDS[i] for i in range(3)])
            binary[2] = binary_erosion(binary[2], iterations=2)
            mask = np.zeros(binary.shape[1:], dtype=np.int64)
            for i in range(3):
                mask[binary[i]] = i + 1
        else:
            mask = out.argmax(dim=1)[0].cpu().numpy()
    return mask


def save_segmentation_overlay(img_np, pred_mask, output_name):
    """
    Save segmentation overlay (side-by-side: original + overlay).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Original image
    axes[0].imshow(img_np, cmap="gray")
    axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
    axes[0].axis("off")

    # Segmentation overlay
    overlay = np.stack([img_np, img_np, img_np], axis=-1)
    pred_color = mask_to_color(pred_mask)
    fg = pred_mask > 0
    overlay[fg] = 0.4 * overlay[fg] + 0.6 * pred_color[fg]
    
    axes[1].imshow(overlay)
    axes[1].set_title("Predicted Segmentation", fontsize=14, fontweight='bold')
    axes[1].axis("off")

    # Legend
    legend = [Patch(facecolor=COLORS[i + 1], label=name)
              for i, name in enumerate(config.BINARY_CLASS_NAMES)]
    fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=11)

    plt.suptitle(f"Segmentation Result", fontsize=15, fontweight='bold')
    plt.tight_layout()
    
    out_path = os.path.join(OUTPUT_DIR, output_name)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {out_path}")


def save_segmentation_only(img_np, pred_mask, output_name):
    """
    Save only the segmentation overlay (single image, no side-by-side).
    """
    # Create RGB overlay image
    overlay = np.stack([img_np, img_np, img_np], axis=-1)
    pred_color = mask_to_color(pred_mask)
    fg = pred_mask > 0
    overlay[fg] = 0.4 * overlay[fg] + 0.6 * pred_color[fg]
    
    # Create figure with single axis
    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    ax.imshow(overlay)
    ax.set_title("Predicted Segmentation", fontsize=14, fontweight='bold')
    ax.axis("off")
    
    # Add legend
    legend = [Patch(facecolor=COLORS[i + 1], label=name)
              for i, name in enumerate(config.BINARY_CLASS_NAMES)]
    fig.legend(handles=legend, loc="lower center", ncol=3, fontsize=11)
    
    plt.tight_layout()
    
    out_path = os.path.join(OUTPUT_DIR, output_name)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {out_path}")


def save_segmentation_minimal(img_np, pred_mask, output_name):
    """
    Save minimal segmentation overlay (no title, no legend).
    """
    # Create RGB overlay image
    overlay = np.stack([img_np, img_np, img_np], axis=-1)
    pred_color = mask_to_color(pred_mask)
    fg = pred_mask > 0
    overlay[fg] = 0.4 * overlay[fg] + 0.6 * pred_color[fg]
    
    # Create figure with single axis
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(overlay)
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    out_path = os.path.join(OUTPUT_DIR, output_name)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"✓ Saved: {out_path}")


def main():
    print("=" * 70)
    print("SINGLE IMAGE SEGMENTATION INFERENCE")
    print("=" * 70)
    
    # Check if image exists
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ ERROR: Image not found at {IMAGE_PATH}")
        return
    
    print(f"\n📄 Processing: {os.path.basename(IMAGE_PATH)}")
    print(f"💾 Output directory: {OUTPUT_DIR}/")
    
    # Load model
    config.setup_reproducibility()
    net = models.new_model()
    model_path = os.path.join(config.MODELS_DIR, "best_model.pth")
    
    if not os.path.exists(model_path):
        print(f"❌ ERROR: Model not found at {model_path}")
        print("Train the model first: python run.py")
        return
    
    print(f"\n📂 Loading model from: {model_path}")
    net.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    net.eval()
    print("✓ Model loaded!")
    
    # Load and preprocess image
    print(f"\n🖼️  Loading image...")
    img_pil = Image.open(IMAGE_PATH)
    img_tensor = TRANSFORM(img_pil).unsqueeze(0)  # (1,1,H,W)
    img_np = np.array(img_pil.convert('L').resize(
        (config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR)) / 255.0
    print(f"✓ Image shape: {img_np.shape}")
    
    # Run inference
    print(f"\n🔮 Running inference...")
    pred_mask = predict(net, img_tensor)
    
    # Print statistics
    print(f"✓ Prediction complete!")
    print(f"\n📊 Segmentation statistics:")
    for i, class_name in enumerate(config.BINARY_CLASS_NAMES):
        pixel_count = (pred_mask == i + 1).sum()
        percentage = (pixel_count / pred_mask.size) * 100
        print(f"   {class_name:12s}: {pixel_count:6d} pixels ({percentage:5.2f}%)")
    
    background = (pred_mask == 0).sum()
    print(f"   {'Background':12s}: {background:6d} pixels ({(background/pred_mask.size)*100:5.2f}%)")
    
    # Save visualizations
    print(f"\n💾 Saving visualizations...")
    image_basename = os.path.basename(IMAGE_PATH).replace('.png', '')
    
    # 1. Side-by-side (original + segmentation)
    save_segmentation_overlay(img_np, pred_mask, 
                             f"{image_basename}_segmentation.png")
    
    # 2. Segmentation only (with title and legend)
    save_segmentation_only(img_np, pred_mask, 
                           f"{image_basename}_segmentation_only.png")
    
    # 3. Minimal segmentation (no title, no legend - for diagrams)
    save_segmentation_minimal(img_np, pred_mask, 
                             f"{image_basename}_segmentation_minimal.png")
    
    print("\n" + "=" * 70)
    print("✅ COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Output files in {OUTPUT_DIR}/:")
    print(f"   • {image_basename}_segmentation.png (side-by-side)")
    print(f"   • {image_basename}_segmentation_only.png (overlay only)")
    print(f"   • {image_basename}_segmentation_minimal.png (minimal - for diagrams)")
    print(f"\n💡 Use the 'minimal' version for your draw.io architecture diagram!")


if __name__ == "__main__":
    main()
