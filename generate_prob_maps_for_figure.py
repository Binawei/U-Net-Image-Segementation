"""
Generate probability map visualizations from manual annotations for architecture diagrams.
Creates separate probability maps for each class that can be used in figures.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
import config

# Output directory
OUTPUT_DIR = "figure_assets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def create_probability_map_visualization(mask_path, output_prefix="prob_map"):
    """
    Create probability map visualizations from a segmentation mask.
    Generates one visualization per class showing the "probability" (0-1) for that class.
    
    Args:
        mask_path: Path to the mask image
        output_prefix: Prefix for output filenames
    """
    # Load mask
    mask = np.array(Image.open(mask_path).convert('L'))
    
    print(f"\nProcessing: {os.path.basename(mask_path)}")
    print(f"Mask shape: {mask.shape}")
    print(f"Unique values: {np.unique(mask)}")
    
    # Get image dimensions
    h, w = mask.shape
    
    # Create figure with subplots for each class
    num_classes = config.NUM_CLASSES - 1  # Exclude background
    fig, axes = plt.subplots(1, num_classes + 1, figsize=(4 * (num_classes + 1), 4))
    
    if num_classes == 0:
        axes = [axes]
    
    # Custom colormaps for each class (black to class color)
    class_colors = [
        'Reds',      # Muscle - Red
        'Greens',    # Endometrium - Green
        'Blues',     # Cavity - Blue
    ]
    
    # Show original mask
    axes[0].imshow(mask, cmap='gray')
    axes[0].set_title('Original Annotation', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Create probability map for each class
    for class_idx in range(num_classes):
        class_label = class_idx + 1  # Class labels are 1-indexed
        class_name = config.CLASS_NAMES[class_idx] if class_idx < len(config.CLASS_NAMES) else f"Class {class_label}"
        
        # Create binary probability map (0 or 1)
        prob_map = (mask == class_label).astype(np.float32)
        
        # Optional: Add some smoothing/uncertainty visualization
        # You can uncomment this to show softer boundaries
        # from scipy.ndimage import gaussian_filter
        # prob_map = gaussian_filter(prob_map, sigma=1.5)
        
        # Plot probability map
        ax = axes[class_idx + 1]
        im = ax.imshow(prob_map, cmap=class_colors[class_idx % len(class_colors)], 
                       vmin=0, vmax=1, interpolation='bilinear')
        ax.set_title(f'{class_name}\nProbability Map', fontsize=14, fontweight='bold')
        ax.axis('off')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Probability', rotation=270, labelpad=15)
        
        # Save individual probability map (high resolution for figures)
        fig_single = plt.figure(figsize=(6, 6))
        ax_single = fig_single.add_subplot(111)
        ax_single.imshow(prob_map, cmap=class_colors[class_idx % len(class_colors)], 
                         vmin=0, vmax=1, interpolation='bilinear')
        ax_single.set_title(f'{class_name} Probability Map', fontsize=16, fontweight='bold')
        ax_single.axis('off')
        
        # Add colorbar to single figure
        cbar_single = plt.colorbar(ax_single.images[0], ax=ax_single, fraction=0.046, pad=0.04)
        cbar_single.set_label('Probability', rotation=270, labelpad=20, fontsize=12)
        
        single_output_path = os.path.join(OUTPUT_DIR, f"{output_prefix}_{class_name.lower()}.png")
        fig_single.savefig(single_output_path, dpi=300, bbox_inches='tight', 
                          facecolor='white', edgecolor='none')
        plt.close(fig_single)
        print(f"  Saved: {single_output_path}")
    
    # Save combined figure
    plt.tight_layout()
    combined_output_path = os.path.join(OUTPUT_DIR, f"{output_prefix}_combined.png")
    fig.savefig(combined_output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  Saved: {combined_output_path}")


def create_heatmap_style(mask_path, output_prefix="heatmap"):
    """
    Create heatmap-style probability maps (more suitable for papers/presentations).
    Uses a "hot" colormap for probability visualization.
    """
    mask = np.array(Image.open(mask_path).convert('L'))
    
    num_classes = config.NUM_CLASSES - 1
    
    for class_idx in range(num_classes):
        class_label = class_idx + 1
        class_name = config.CLASS_NAMES[class_idx] if class_idx < len(config.CLASS_NAMES) else f"Class {class_label}"
        
        # Create binary probability map
        prob_map = (mask == class_label).astype(np.float32)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Use 'hot', 'viridis', or 'plasma' for heatmap style
        im = ax.imshow(prob_map, cmap='hot', vmin=0, vmax=1, interpolation='gaussian')
        ax.set_title(f'{class_name} Probability Heatmap', 
                    fontsize=18, fontweight='bold', pad=20)
        ax.axis('off')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Probability', rotation=270, labelpad=25, fontsize=14)
        cbar.ax.tick_params(labelsize=12)
        
        # Save
        output_path = os.path.join(OUTPUT_DIR, f"{output_prefix}_{class_name.lower()}.png")
        fig.savefig(output_path, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        plt.close(fig)
        print(f"  Saved heatmap: {output_path}")


def create_overlay_visualization(image_path, mask_path, output_prefix="overlay"):
    """
    Create overlay visualization showing probability maps on original image.
    """
    # Load image and mask
    img = np.array(Image.open(image_path).convert('L'))
    mask = np.array(Image.open(mask_path).convert('L'))
    
    # Normalize image
    img_norm = img / 255.0
    
    num_classes = config.NUM_CLASSES - 1
    
    # Create RGB image
    img_rgb = np.stack([img_norm, img_norm, img_norm], axis=-1)
    
    for class_idx in range(num_classes):
        class_label = class_idx + 1
        class_name = config.CLASS_NAMES[class_idx] if class_idx < len(config.CLASS_NAMES) else f"Class {class_label}"
        
        # Create binary mask
        prob_map = (mask == class_label).astype(np.float32)
        
        # Create colored overlay
        overlay = img_rgb.copy()
        
        # Define colors (RGB)
        colors = [
            [1.0, 0.0, 0.0],  # Red for muscle
            [0.0, 1.0, 0.0],  # Green for endometrium
            [0.0, 0.0, 1.0],  # Blue for cavity
        ]
        
        color = colors[class_idx % len(colors)]
        
        # Apply colored overlay where mask is positive
        for c in range(3):
            overlay[:, :, c] = np.where(
                prob_map > 0,
                0.4 * overlay[:, :, c] + 0.6 * color[c],
                overlay[:, :, c]
            )
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # Original image
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Overlay
        axes[1].imshow(overlay)
        axes[1].set_title(f'{class_name} Overlay', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        plt.tight_layout()
        
        # Save
        output_path = os.path.join(OUTPUT_DIR, f"{output_prefix}_{class_name.lower()}.png")
        fig.savefig(output_path, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        plt.close(fig)
        print(f"  Saved overlay: {output_path}")


def main():
    """
    Main function to generate all probability map visualizations.
    """
    print("=" * 70)
    print("GENERATING PROBABILITY MAP VISUALIZATIONS FOR FIGURES")
    print("=" * 70)
    
    # Find a sample mask from your dataset
    mask_dir = config.MASK_DIR
    image_dir = config.DATA_DIR
    
    if not os.path.exists(mask_dir):
        print(f"\nERROR: Mask directory not found: {mask_dir}")
        print("Please update MASK_DIR in config.py")
        return
    
    # Get first mask file
    mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]
    
    if len(mask_files) == 0:
        print(f"\nERROR: No mask files found in {mask_dir}")
        return
    
    # Use first mask (or you can specify a particular one)
    sample_mask = mask_files[0]
    mask_path = os.path.join(mask_dir, sample_mask)
    
    print(f"\nUsing sample mask: {sample_mask}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Generate different styles
    print("\n--- Generating standard probability maps ---")
    create_probability_map_visualization(mask_path, "prob_map")
    
    print("\n--- Generating heatmap style ---")
    create_heatmap_style(mask_path, "heatmap")
    
    # Try to find corresponding image for overlay
    image_name = sample_mask  # Assuming same filename
    image_path = os.path.join(image_dir, image_name)
    
    if os.path.exists(image_path):
        print("\n--- Generating overlay visualizations ---")
        create_overlay_visualization(image_path, mask_path, "overlay")
    else:
        print(f"\nNote: Could not find corresponding image at {image_path}")
        print("Skipping overlay generation.")
    
    print("\n" + "=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)
    print(f"\nAll files saved to: {OUTPUT_DIR}/")
    print("\nFiles created:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {f}")
    
    print("\nYou can now use these images in your draw.io architecture diagram!")
    print("Recommended for papers: Use the individual *_muscle.png, *_endometrium.png, etc.")


if __name__ == "__main__":
    main()
