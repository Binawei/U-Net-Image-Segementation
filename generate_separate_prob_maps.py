"""
Generate separate, clean probability maps for both ground truth and predictions.
Perfect for importing individually into draw.io diagrams.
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


def save_clean_prob_map(prob_map, class_name, map_type, colormap='Reds'):
    """
    Save a single probability map as a clean, standalone image.
    
    Args:
        prob_map: numpy array (H, W) with probability values
        class_name: Name of the class (e.g., "Muscle")
        map_type: Type of map ("gt", "pred", "diff", "loss")
        colormap: Matplotlib colormap to use
    """
    # Standard version (with title and colorbar)
    fig, ax = plt.subplots(figsize=(5, 5))
    
    if map_type in ['gt', 'pred', 'diff']:
        im = ax.imshow(prob_map, cmap=colormap, vmin=0, vmax=1, interpolation='bilinear')
    else:
        im = ax.imshow(prob_map, cmap=colormap, interpolation='bilinear')
    
    # Set title based on map type
    titles = {
        'gt': 'Ground Truth',
        'pred': 'Prediction', 
        'diff': 'Difference',
        'loss': 'Loss'
    }
    ax.set_title(f'{titles[map_type]}', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Probability' if map_type in ['gt', 'pred', 'diff'] else 'Loss', 
                   rotation=270, labelpad=15, fontsize=10)
    
    # Save
    filename = f"{class_name.lower()}_{map_type}.png"
    output_path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ {filename}")
    
    # Minimal version (no title, no colorbar, just the map)
    fig, ax = plt.subplots(figsize=(4, 4))
    
    if map_type in ['gt', 'pred', 'diff']:
        ax.imshow(prob_map, cmap=colormap, vmin=0, vmax=1, interpolation='bilinear')
    else:
        ax.imshow(prob_map, cmap=colormap, interpolation='bilinear')
    
    ax.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    
    # Save minimal
    filename_minimal = f"{class_name.lower()}_{map_type}_minimal.png"
    output_path_minimal = os.path.join(OUTPUT_DIR, filename_minimal)
    fig.savefig(output_path_minimal, dpi=300, bbox_inches='tight', 
               facecolor='white', pad_inches=0)
    plt.close(fig)
    print(f"  ✓ {filename_minimal} (clean version)")


def create_ground_truth_prob_map(mask_path, class_idx):
    """Create probability map from ground truth mask."""
    mask = np.array(Image.open(mask_path).convert('L'))
    class_label = class_idx + 1
    prob_map = (mask == class_label).astype(np.float32)
    return prob_map


def create_prediction_prob_map(image_path, model, class_idx):
    """Create probability map from model prediction."""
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
            probs = torch.sigmoid(output[0]).cpu().numpy()
            prob_map = probs[class_idx]
        else:
            probs = torch.softmax(output, dim=1)[0].cpu().numpy()
            prob_map = probs[class_idx + 1]
    
    return prob_map


def main():
    print("=" * 70)
    print("GENERATING SEPARATE PROBABILITY MAPS FOR DRAW.IO")
    print("=" * 70)
    
    # Load model
    model_path = os.path.join(config.MODELS_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        print(f"\n❌ ERROR: Model not found at {model_path}")
        print("Train the model first: python run.py")
        return
    
    print(f"\n📂 Loading model...")
    net = models.new_model()
    net.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    net.eval()
    print("✓ Model loaded!")
    
    # Find sample data
    mask_dir = config.MASK_DIR
    image_dir = config.DATA_DIR
    
    mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]
    if not mask_files:
        print(f"\n❌ No masks found in {mask_dir}")
        return
    
    sample_name = mask_files[0]
    image_path = os.path.join(image_dir, sample_name)
    mask_path = os.path.join(mask_dir, sample_name)
    
    print(f"\n📄 Processing: {sample_name}")
    print(f"💾 Output: {OUTPUT_DIR}/\n")
    
    # Process each class
    num_classes = len(config.BINARY_CLASS_NAMES)
    
    for class_idx in range(num_classes):
        class_name = config.CLASS_NAMES[class_idx]
        
        print(f"--- {class_name} ---")
        
        # Generate maps
        gt_prob = create_ground_truth_prob_map(mask_path, class_idx)
        pred_prob = create_prediction_prob_map(image_path, net, class_idx)
        
        # Calculate difference and loss
        difference = np.abs(gt_prob - pred_prob)
        
        epsilon = 1e-7
        bce_loss = -(gt_prob * np.log(pred_prob + epsilon) + 
                     (1 - gt_prob) * np.log(1 - pred_prob + epsilon))
        
        # Save separate maps
        save_clean_prob_map(gt_prob, class_name, 'gt', colormap='Reds')
        save_clean_prob_map(pred_prob, class_name, 'pred', colormap='Blues')
        save_clean_prob_map(difference, class_name, 'diff', colormap='hot')
        save_clean_prob_map(bce_loss, class_name, 'loss', colormap='hot')
        
        print()
    
    print("=" * 70)
    print("✅ GENERATION COMPLETE")
    print("=" * 70)
    print(f"\n📁 All files saved to: {OUTPUT_DIR}/\n")
    
    print("📋 Files generated for each class:")
    print("   Standard (with labels):")
    print("   • <class>_gt.png       → Ground truth probability")
    print("   • <class>_pred.png     → Model prediction probability")
    print("   • <class>_diff.png     → Absolute difference")
    print("   • <class>_loss.png     → BCE loss heatmap")
    print()
    print("   Minimal (clean, no labels):")
    print("   • <class>_gt_minimal.png")
    print("   • <class>_pred_minimal.png")
    print("   • <class>_diff_minimal.png")
    print("   • <class>_loss_minimal.png")
    print()
    print("💡 Usage in draw.io:")
    print("   1. Import each image separately (File → Import)")
    print("   2. Arrange horizontally: [GT] → [Loss] ← [Pred]")
    print("   3. Add arrows between boxes to show loss calculation")
    print("   4. Use 'minimal' versions for cleaner look")
    

if __name__ == "__main__":
    main()
