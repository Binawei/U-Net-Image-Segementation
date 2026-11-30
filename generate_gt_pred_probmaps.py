"""
Generate clean probability maps for ground truth and predictions.
Simple, separate files perfect for draw.io architecture diagrams.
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


def save_prob_map(prob_map, filename, colormap='Reds', title=None):
    """
    Save a single probability map.
    
    Args:
        prob_map: numpy array (H, W) with probability values 0-1
        filename: Output filename
        colormap: Matplotlib colormap ('Reds', 'Blues', 'Greens', etc.)
        title: Optional title for the image
    """
    # Standard version (with colorbar and optional title)
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(prob_map, cmap=colormap, vmin=0, vmax=1, interpolation='bilinear')
    
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
    
    ax.axis('off')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Probability', rotation=270, labelpad=15, fontsize=10)
    
    output_path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ {filename}")
    
    # Minimal version (no title, no colorbar)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(prob_map, cmap=colormap, vmin=0, vmax=1, interpolation='bilinear')
    ax.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    minimal_filename = filename.replace('.png', '_minimal.png')
    output_path = os.path.join(OUTPUT_DIR, minimal_filename)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', 
               facecolor='white', pad_inches=0)
    plt.close(fig)
    print(f"  ✓ {minimal_filename}")


def get_ground_truth_probmap(mask_path, class_idx):
    """Extract probability map from ground truth mask."""
    mask = np.array(Image.open(mask_path).convert('L'))
    class_label = class_idx + 1  # 1, 2, 3 for muscle, endo, cavity
    prob_map = (mask == class_label).astype(np.float32)
    return prob_map


def get_prediction_probmap(image_path, model, class_idx):
    """Generate probability map from model prediction."""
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
            probs = torch.sigmoid(output[0]).cpu().numpy()  # (3, H, W)
            prob_map = probs[class_idx]
        else:
            probs = torch.softmax(output, dim=1)[0].cpu().numpy()
            prob_map = probs[class_idx + 1]  # +1 to skip background
    
    return prob_map


def main():
    print("=" * 70)
    print("GENERATING PROBABILITY MAPS (GT & PREDICTION)")
    print("=" * 70)
    
    # Load trained model
    model_path = os.path.join(config.MODELS_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        print(f"\n❌ ERROR: Model not found at {model_path}")
        print("Please train the model first: python run.py")
        return
    
    print(f"\n📂 Loading model from {model_path}...")
    net = models.new_model()
    net.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    net.eval()
    print("✓ Model loaded successfully!")
    
    # Get sample data
    mask_dir = config.MASK_DIR
    image_dir = config.DATA_DIR
    
    mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]
    if not mask_files:
        print(f"\n❌ No mask files found in {mask_dir}")
        return
    
    # Use first sample
    sample_name = mask_files[0]
    image_path = os.path.join(image_dir, sample_name)
    mask_path = os.path.join(mask_dir, sample_name)
    
    if not os.path.exists(image_path):
        print(f"\n❌ Image not found: {image_path}")
        return
    
    print(f"\n📄 Processing sample: {sample_name}")
    print(f"💾 Saving to: {OUTPUT_DIR}/\n")
    
    # Process each class
    num_classes = len(config.BINARY_CLASS_NAMES)
    
    for class_idx in range(num_classes):
        class_name = config.CLASS_NAMES[class_idx]
        
        print(f"--- {class_name} ---")
        
        # Get ground truth probability map
        gt_prob = get_ground_truth_probmap(mask_path, class_idx)
        print(f"  Ground truth: shape {gt_prob.shape}, range [{gt_prob.min():.2f}, {gt_prob.max():.2f}]")
        
        # Get prediction probability map
        pred_prob = get_prediction_probmap(image_path, net, class_idx)
        print(f"  Prediction: shape {pred_prob.shape}, range [{pred_prob.min():.2f}, {pred_prob.max():.2f}]")
        
        # Save ground truth (red colormap)
        save_prob_map(gt_prob, 
                     f"{class_name.lower()}_gt.png",
                     colormap='Reds',
                     title=f'{class_name} - Ground Truth')
        
        # Save prediction (blue colormap)
        save_prob_map(pred_prob,
                     f"{class_name.lower()}_pred.png",
                     colormap='Blues',
                     title=f'{class_name} - Prediction')
        
        print()
    
    print("=" * 70)
    print("✅ COMPLETE!")
    print("=" * 70)
    print(f"\n📁 Files saved to: {OUTPUT_DIR}/\n")
    
    print("📋 Generated files:")
    print("\n   Ground Truth (red colormap):")
    for class_name in config.CLASS_NAMES:
        print(f"   • {class_name.lower()}_gt.png")
        print(f"   • {class_name.lower()}_gt_minimal.png")
    
    print("\n   Predictions (blue colormap):")
    for class_name in config.CLASS_NAMES:
        print(f"   • {class_name.lower()}_pred.png")
        print(f"   • {class_name.lower()}_pred_minimal.png")
    
    print("\n💡 For draw.io:")
    print("   1. Import GT and Pred images separately")
    print("   2. Arrange: [GT probmap] ---> [Loss box] <--- [Pred probmap]")
    print("   3. Use 'minimal' versions for cleaner look")
    print("   4. Add arrows to show loss is calculated from both")


if __name__ == "__main__":
    main()
