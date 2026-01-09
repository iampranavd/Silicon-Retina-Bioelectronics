import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from PIL import Image

class SiliconRetina:
    """
    Functional model of the silicon retina.
    Implements:
    - Logarithmic photoreceptor compression
    - Horizontal cell lateral diffusion
    - Bipolar cell center-surround computation
    - ON/OFF pathway separation
    """
    
    def __init__(self, k_sensitivity=10, sigma_horizontal=10, w_surround=0.8):
        """
        Parameters:
        k_sensitivity : float
            Sensitivity parameter for log compression (default: 10)
        sigma_horizontal : float
            Spatial spread of horizontal layer (default: 10)
        w_surround : float
            Weight of surround in center-surround computation (default: 0.8)
        """
        self.k = k_sensitivity
        self.sigma = sigma_horizontal
        self.w = w_surround
        
        # Storage for intermediate results
        self.I = None  # Input image
        self.R = None  # Photoreceptor output
        self.H = None  # Horizontal layer output
        self.B = None  # Bipolar output
        self.B_on = None  # ON pathway
        self.B_off = None  # OFF pathway
    
    def photoreceptor(self, I):
        """
        Logarithmic compression mimicking photoreceptor response.
        
        R(x,y) = log(1 + k*I(x,y))
        """
        R = np.log1p(self.k * I)  # log1p is more numerically stable
        # Normalize to [0, 1] range
        R = R / R.max() if R.max() > 0 else R
        return R
    
    def horizontal_layer(self, R):
        """
        Spatial smoothing via Gaussian filter, approximating
        the resistive diffusion network of horizontal cells.
        """
        H = gaussian_filter(R, sigma=self.sigma)
        return H
    
    def bipolar_center_surround(self, R, H):
        """
        Center-surround computation: B = R - w*H
        
        This implements a difference-of-Gaussians operation,
        emphasizing edges and local contrast.
        """
        B = R - self.w * H
        return B
    
    def on_off_split(self, B):
        """
        Separate ON and OFF pathways by rectification.
        
        ON cells respond to brightness increases (positive contrast)
        OFF cells respond to brightness decreases (negative contrast)
        """
        # Mean-center and normalize
        B_balanced = B - np.mean(B)
        max_abs = np.max(np.abs(B_balanced))
        if max_abs > 0:
            B_balanced = B_balanced / max_abs
        
        # Rectify to create ON and OFF channels
        B_on = np.maximum(B_balanced, 0)
        B_off = np.maximum(-B_balanced, 0)
        
        return B_on, B_off
    
    def process(self, I):
        """
        Full processing pipeline from input image to ON/OFF outputs.
        """
        self.I = I
        self.R = self.photoreceptor(I)
        self.H = self.horizontal_layer(self.R)
        self.B = self.bipolar_center_surround(self.R, self.H)
        self.B_on, self.B_off = self.on_off_split(self.B)
        
        return {
            'photoreceptor': self.R,
            'horizontal': self.H,
            'bipolar': self.B,
            'on_pathway': self.B_on,
            'off_pathway': self.B_off
        }
    
    def visualize_pipeline(self, figsize=(15, 10)):
        """
        Visualize all stages of the retinal processing pipeline.
        """
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        # Input image
        im0 = axes[0, 0].imshow(self.I, cmap='gray', vmin=0, vmax=1)
        axes[0, 0].set_title('Input Image I', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)
        
        # Photoreceptor
        im1 = axes[0, 1].imshow(self.R, cmap='gray')
        axes[0, 1].set_title('Photoreceptor Output R\n(Log compression)', 
                             fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)
        
        # Horizontal layer
        im2 = axes[0, 2].imshow(self.H, cmap='gray')
        axes[0, 2].set_title(f'Horizontal Layer H\n(σ = {self.sigma})', 
                             fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)
        
        # Bipolar center-surround
        im3 = axes[1, 0].imshow(self.B, cmap='RdBu_r', 
                                vmin=-np.max(np.abs(self.B)), 
                                vmax=np.max(np.abs(self.B)))
        axes[1, 0].set_title('Bipolar Output B\n(Center - Surround)', 
                             fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)
        
        # ON pathway
        im4 = axes[1, 1].imshow(self.B_on, cmap='hot')
        axes[1, 1].set_title('ON Pathway\n(Brightness increases)', 
                             fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)
        
        # OFF pathway
        im5 = axes[1, 2].imshow(self.B_off, cmap='hot')
        axes[1, 2].set_title('OFF Pathway\n(Brightness decreases)', 
                             fontsize=12, fontweight='bold')
        axes[1, 2].axis('off')
        plt.colorbar(im5, ax=axes[1, 2], fraction=0.046)
        
        plt.tight_layout()
        return fig
    
    def plot_cross_section(self, row=None, figsize=(12, 6)):
        """
        Plot 1D cross-section through the image to show
        how signals transform through each processing stage.
        """
        if row is None:
            row = self.I.shape[0] // 2
        
        height, width = self.I.shape
        x = np.arange(width)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
        
        # Top plot: Input through bipolar
        ax1.plot(x, self.I[row, :], 'k-', linewidth=2, label='Input I', alpha=0.7)
        ax1.plot(x, self.R[row, :], 'b-', linewidth=1.5, label='Photoreceptor R', alpha=0.8)
        ax1.plot(x, self.H[row, :], 'g--', linewidth=1.5, label='Horizontal H', alpha=0.8)
        ax1.set_ylabel('Response', fontsize=11)
        ax1.set_title(f'Cross-section at row {row}', fontsize=12, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Bottom plot: Bipolar and ON/OFF
        B_row = self.B[row, :] - np.mean(self.B[row, :])
        ax2.plot(x, B_row, 'r-', linewidth=2, label='Bipolar B (centered)', alpha=0.7)
        ax2.plot(x, self.B_on[row, :], 'orange', linewidth=1.5, label='ON pathway', alpha=0.8)
        ax2.plot(x, self.B_off[row, :], 'purple', linewidth=1.5, label='OFF pathway', alpha=0.8)
        ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
        ax2.set_xlabel('Position (pixels)', fontsize=11)
        ax2.set_ylabel('Response', fontsize=11)
        ax2.legend(loc='upper right', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


def load_image(path, size=None):
    """Load and preprocess an image."""
    img = Image.open(path).convert('L')
    if size is not None:
        img = img.resize(size)
    I = np.array(img) / 255.0
    return I

def create_synthetic_edge(width=512, height=256):
    """Create a simple step edge for testing."""
    I = np.zeros((height, width))
    I[:, :width // 2] = 0.1
    I[:, width // 2:] = 1.0
    return I

def create_synthetic_bars(width=512, height=256, bar_width=40):
    """Create vertical bars pattern."""
    I = np.zeros((height, width))
    for i in range(0, width, bar_width * 2):
        I[:, i:i+bar_width] = 1.0
    return I

def parameter_sweep_sigma(retina, I, sigmas=[1, 5, 10, 20, 40]):
    """
    Sweep through different sigma values to show effect
    of horizontal layer strength on edge detection.
    """
    fig, axes = plt.subplots(2, len(sigmas), figsize=(15, 6))
    
    original_sigma = retina.sigma
    
    for i, sig in enumerate(sigmas):
        retina.sigma = sig
        results = retina.process(I)
        
        # Bipolar output
        axes[0, i].imshow(results['bipolar'], cmap='RdBu_r',
                         vmin=-np.max(np.abs(results['bipolar'])),
                         vmax=np.max(np.abs(results['bipolar'])))
        axes[0, i].set_title(f'σ = {sig}\nBipolar', fontsize=10)
        axes[0, i].axis('off')
        
        # ON pathway
        axes[1, i].imshow(results['on_pathway'], cmap='hot')
        axes[1, i].set_title(f'ON pathway', fontsize=10)
        axes[1, i].axis('off')
    
    # Restore original sigma
    retina.sigma = original_sigma
    
    plt.suptitle('Effect of Horizontal Layer Strength (σ) on Edge Detection', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig

def demonstrate_adaptation(retina, I, brightness_levels=[0.3, 1.0, 2.0]):
    """
    Demonstrate adaptation to different illumination levels.
    Shows that edges remain detectable across brightness changes.
    """
    fig, axes = plt.subplots(3, len(brightness_levels), figsize=(12, 9))
    
    for i, brightness in enumerate(brightness_levels):
        # Scale image brightness
        I_scaled = np.clip(I * brightness, 0, 1)
        results = retina.process(I_scaled)
        
        # Input
        axes[0, i].imshow(I_scaled, cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f'Brightness × {brightness}', fontsize=10)
        axes[0, i].axis('off')
        
        # Photoreceptor (shows compression)
        axes[1, i].imshow(results['photoreceptor'], cmap='gray')
        axes[1, i].set_title('Photoreceptor (log)', fontsize=10)
        axes[1, i].axis('off')
        
        # Bipolar (shows edge preservation)
        axes[2, i].imshow(results['bipolar'], cmap='RdBu_r',
                         vmin=-0.5, vmax=0.5)  # Fixed range for comparison
        axes[2, i].set_title('Bipolar (edges)', fontsize=10)
        axes[2, i].axis('off')
    
    axes[0, 0].set_ylabel('Input', fontsize=11, fontweight='bold')
    axes[1, 0].set_ylabel('After Log', fontsize=11, fontweight='bold')
    axes[2, 0].set_ylabel('Edge Detection', fontsize=11, fontweight='bold')
    
    plt.suptitle('Adaptation to Illumination: Edges Preserved Across Brightness Levels',
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    
    print("=" * 70)
    print("SILICON RETINA MODEL - Mead & Mahowald")
    print("=" * 70)
    
    # Choose input type
    USE_REAL_IMAGE = True  # Set to False for synthetic images
    
    if USE_REAL_IMAGE:
        print("\n[1] Loading real image...")
        try:
            I = load_image("Woods.png", size=(1200, 630)) # Adjust path as needed
            print(f"    Image loaded: {I.shape[0]} × {I.shape[1]} pixels")
        except FileNotFoundError:
            print("    Error: 'image.png' not found. Using synthetic edge instead.")
            I = create_synthetic_edge(512, 256)
            USE_REAL_IMAGE = False
    else:
        print("\n[1] Creating synthetic test image...")
        # I = create_synthetic_edge(512, 256)
        I = create_synthetic_bars(512, 256, bar_width=30)
        print(f"    Synthetic image created: {I.shape[0]} × {I.shape[1]} pixels")
    
    # Create retina model
    print("\n[2] Initializing silicon retina model...")
    retina = SiliconRetina(
        k_sensitivity=10,
        sigma_horizontal=15,
        w_surround=0.85
    )
    print(f"    k = {retina.k} (photoreceptor sensitivity)")
    print(f"    σ = {retina.sigma} (horizontal spread)")
    print(f"    w = {retina.w} (surround weight)")
    
    # Process image
    print("\n[3] Processing through retinal layers...")
    results = retina.process(I)
    print("    ✓ Photoreceptor layer")
    print("    ✓ Horizontal layer")
    print("    ✓ Bipolar center-surround")
    print("    ✓ ON/OFF pathway separation")
    
    # Visualize full pipeline
    print("\n[4] Generating visualizations...")
    fig1 = retina.visualize_pipeline(figsize=(16, 10))
    plt.savefig('retina_pipeline.png', dpi=150, bbox_inches='tight')
    print("    ✓ Full pipeline saved: retina_pipeline.png")
    plt.show()
    
    # Cross-section analysis
    fig2 = retina.plot_cross_section()
    plt.savefig('retina_cross_section.png', dpi=150, bbox_inches='tight')
    print("    ✓ Cross-section saved: retina_cross_section.png")
    plt.show()
    
    # Parameter sweep
    print("\n[5] Parameter exploration: sigma sweep...")
    fig3 = parameter_sweep_sigma(retina, I, sigmas=[1, 5, 15, 30, 50])
    plt.savefig('sigma_sweep.png', dpi=150, bbox_inches='tight')
    print("    ✓ Sigma sweep saved: sigma_sweep.png")
    plt.show()
    
    # Adaptation demonstration
    print("\n[6] Demonstrating adaptation to illumination...")
    fig4 = demonstrate_adaptation(retina, I, brightness_levels=[0.2, 1.0, 3.0])
    plt.savefig('adaptation_demo.png', dpi=150, bbox_inches='tight')
    print("    ✓ Adaptation demo saved: adaptation_demo.png")
    plt.show()
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("\nKey findings:")
    print("• Logarithmic compression enables adaptation across illumination levels")
    print("• Horizontal layer strength (σ) controls edge sharpness vs. noise rejection")
    print("• Center-surround computation emphasizes local contrast")
    print("• ON/OFF pathways separate brightening from darkening signals")
    print("\n" + "=" * 70)