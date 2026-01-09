"""
Parameter Sweep Analysis for Silicon Retina Model
Run this to generate parameter exploration figures for the report

This will create:
1. Sigma sweep comparison (5, 10, 15, 20, 30)
2. Surround weight sweep (0.5, 0.7, 0.85, 1.0)
3. Quantitative metrics table
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from PIL import Image


class SiliconRetina:
    def __init__(self, k_sensitivity=10, sigma_horizontal=15, w_surround=0.85):
        self.k_sensitivity = k_sensitivity
        self.sigma_horizontal = sigma_horizontal
        self.w_surround = w_surround
    
    def photoreceptor(self, image):
        """Logarithmic compression"""
        return np.log(1 + self.k_sensitivity * image)
    
    def horizontal_layer(self, photoreceptor_output):
        """Spatial smoothing"""
        return gaussian_filter(photoreceptor_output, sigma=self.sigma_horizontal)
    
    def bipolar_center_surround(self, R, H):
        """Center-surround computation"""
        return R - self.w_surround * H
    
    def on_off_split(self, bipolar_output):
        """Separate ON and OFF pathways"""
        B_on = np.maximum(bipolar_output, 0)
        B_off = np.maximum(-bipolar_output, 0)
        return B_on, B_off
    
    def process(self, image):
        """Full pipeline"""
        R = self.photoreceptor(image)
        H = self.horizontal_layer(R)
        B = self.bipolar_center_surround(R, H)
        B_on, B_off = self.on_off_split(B)
        return {
            'input': image,
            'photoreceptor': R,
            'horizontal': H,
            'bipolar': B,
            'on': B_on,
            'off': B_off
        }

def calculate_edge_width(bipolar_output, threshold=0.1):
    """
    Measure average edge width in pixels
    """
    # Find edges (where bipolar response is strong)
    edges = np.abs(bipolar_output) > threshold
    
    # Calculate edge width by measuring how many pixels are active
    edge_count = np.sum(edges)
    total_pixels = edges.size
    edge_fraction = edge_count / total_pixels
    
    # Estimate edge width (rough approximation)
    edge_width = np.sqrt(edge_count / np.sum(edges.any(axis=1)))
    
    return edge_width if not np.isnan(edge_width) else 0

def calculate_snr(bipolar_output, threshold=0.1):
    """
    Calculate signal-to-noise ratio
    SNR = std(edge regions) / std(flat regions)
    """
    # Classify regions
    edge_mask = np.abs(bipolar_output) > threshold
    
    if not edge_mask.any():
        return 0
    
    # Edge regions (signal)
    edge_values = bipolar_output[edge_mask]
    signal = np.std(edge_values)
    
    # Flat regions (noise)
    flat_values = bipolar_output[~edge_mask]
    noise = np.std(flat_values)
    
    # Avoid division by zero
    if noise < 1e-10:
        return float('inf')
    
    snr_ratio = signal / noise
    snr_db = 20 * np.log10(snr_ratio)
    
    return snr_db

def calculate_edge_strength(bipolar_output):
    """
    Calculate average edge strength (peak response)
    """
    return np.percentile(np.abs(bipolar_output), 95)  # 95th percentile

def sigma_sweep_analysis(image_path, sigmas=[5, 10, 15, 20, 30]):
    """
    Sweep through different sigma values and analyze results
    """
    # Load image
    img = Image.open(image_path).convert('L')
    img_array = np.array(img) / 255.0
    
    results = []
    outputs = []
    
    print("\n" + "="*60)
    print("SIGMA SWEEP ANALYSIS")
    print("="*60)
    
    for sigma in sigmas:
        print(f"\nProcessing sigma = {sigma}...")
        
        # Create model with this sigma
        retina = SiliconRetina(
            k_sensitivity=10,
            sigma_horizontal=sigma,
            w_surround=0.85
        )
        
        # Process image
        output = retina.process(img_array)
        outputs.append(output)
        
        # Calculate metrics
        edge_width = calculate_edge_width(output['bipolar'])
        snr = calculate_snr(output['bipolar'])
        edge_strength = calculate_edge_strength(output['bipolar'])
        
        results.append({
            'sigma': sigma,
            'edge_width': edge_width,
            'snr': snr,
            'edge_strength': edge_strength
        })
        
        print(f"  Edge Width: {edge_width:.2f} pixels")
        print(f"  SNR: {snr:.2f} dB")
        print(f"  Edge Strength: {edge_strength:.3f}")
    
    return results, outputs

def weight_sweep_analysis(image_path, weights=[0.5, 0.7, 0.85, 1.0]):
    """
    Sweep through different surround weight values
    """
    # Load image
    img = Image.open(image_path).convert('L')
    img_array = np.array(img) / 255.0
    
    results = []
    outputs = []
    
    print("\n" + "="*60)
    print("SURROUND WEIGHT SWEEP ANALYSIS")
    print("="*60)
    
    for w in weights:
        print(f"\nProcessing w = {w}...")
        
        # Create model with this weight
        retina = SiliconRetina(
            k_sensitivity=10,
            sigma_horizontal=15,
            w_surround=w
        )
        
        # Process image
        output = retina.process(img_array)
        outputs.append(output)
        
        # Calculate metrics
        snr = calculate_snr(output['bipolar'])
        edge_strength = calculate_edge_strength(output['bipolar'])
        
        results.append({
            'weight': w,
            'snr': snr,
            'edge_strength': edge_strength
        })
        
        print(f"  SNR: {snr:.2f} dB")
        print(f"  Edge Strength: {edge_strength:.3f}")
    
    return results, outputs


def plot_sigma_sweep(results, outputs, sigmas, save_path='sigma_sweep_comparison.png'):
    """
    Create comprehensive sigma sweep visualization
    """
    fig = plt.figure(figsize=(16, 10))
    
    # Plot 1: Bipolar outputs for each sigma
    for i, (sigma, output) in enumerate(zip(sigmas, outputs)):
        ax = plt.subplot(3, 5, i+1)
        im = ax.imshow(output['bipolar'], cmap='RdBu_r', vmin=-0.6, vmax=0.6)
        ax.set_title(f'σ = {sigma}', fontsize=12, fontweight='bold')
        ax.axis('off')
        if i == 0:
            plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Plot 2: ON pathway outputs
    for i, (sigma, output) in enumerate(zip(sigmas, outputs)):
        ax = plt.subplot(3, 5, i+6)
        ax.imshow(output['on'], cmap='hot', vmin=0, vmax=0.5)
        if i == 0:
            ax.set_ylabel('ON Pathway', fontsize=11, fontweight='bold')
        ax.axis('off')
    
    # Plot 3: OFF pathway outputs
    for i, (sigma, output) in enumerate(zip(sigmas, outputs)):
        ax = plt.subplot(3, 5, i+11)
        ax.imshow(output['off'], cmap='hot', vmin=0, vmax=0.5)
        if i == 0:
            ax.set_ylabel('OFF Pathway', fontsize=11, fontweight='bold')
        ax.axis('off')
    
    plt.suptitle('Effect of Horizontal Layer Sigma on Edge Detection', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved figure: {save_path}")
    plt.close()

def plot_metrics_vs_sigma(results, save_path='sigma_metrics.png'):
    """
    Plot metrics as function of sigma
    """
    sigmas = [r['sigma'] for r in results]
    edge_widths = [r['edge_width'] for r in results]
    snrs = [r['snr'] for r in results]
    edge_strengths = [r['edge_strength'] for r in results]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot 1: Edge Width
    axes[0].plot(sigmas, edge_widths, 'o-', linewidth=2, markersize=8, color='steelblue')
    axes[0].set_xlabel('Sigma (σ)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Edge Width (pixels)', fontsize=12, fontweight='bold')
    axes[0].set_title('Edge Localization vs. Blur Strength', fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: SNR
    axes[1].plot(sigmas, snrs, 'o-', linewidth=2, markersize=8, color='forestgreen')
    axes[1].set_xlabel('Sigma (σ)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('SNR (dB)', fontsize=12, fontweight='bold')
    axes[1].set_title('Signal-to-Noise Ratio vs. Blur Strength', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0, color='r', linestyle='--', alpha=0.3)
    
    # Plot 3: Edge Strength
    axes[2].plot(sigmas, edge_strengths, 'o-', linewidth=2, markersize=8, color='firebrick')
    axes[2].set_xlabel('Sigma (σ)', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('Edge Strength', fontsize=12, fontweight='bold')
    axes[2].set_title('Edge Response Strength vs. Blur Strength', fontsize=13, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved figure: {save_path}")
    plt.close()

def print_results_table(results, param_name='sigma'):
    """
    Print formatted results table
    """
    print("\n" + "="*70)
    print(f"QUANTITATIVE RESULTS TABLE - {param_name.upper()} SWEEP")
    print("="*70)
    print(f"{'Parameter':<12} {'Edge Width':<15} {'SNR (dB)':<12} {'Edge Strength':<15}")
    print("-"*70)
    
    for r in results:
        param_val = r.get(param_name, r.get('sigma', r.get('weight', 'N/A')))
        edge_width = r.get('edge_width', 'N/A')
        snr = r.get('snr', 'N/A')
        edge_strength = r.get('edge_strength', 'N/A')
        
        if edge_width != 'N/A':
            print(f"{param_val:<12.1f} {edge_width:<15.2f} {snr:<12.2f} {edge_strength:<15.3f}")
        else:
            print(f"{param_val:<12.2f} {'N/A':<15} {snr:<12.2f} {edge_strength:<15.3f}")
    
    print("="*70)


if __name__ == "__main__":
    print("\n" + "="*70)
    print("SILICON RETINA - PARAMETER SWEEP ANALYSIS")
    print("="*70)
    
    # ========== CONFIGURE THESE ==========
    # Path to your image
    IMAGE_PATH = 'Woods.png'  # CHANGE THIS to your image path
    
    # Parameters to sweep
    SIGMAS = [5, 10, 15, 20, 30]
    WEIGHTS = [0.5, 0.7, 0.85, 1.0]
    # ====================================
    
    print(f"\nUsing image: {IMAGE_PATH}")
    print(f"Sigma values: {SIGMAS}")
    print(f"Weight values: {WEIGHTS}")
    
    # Run sigma sweep
    print("\n" + "="*70)
    print("STARTING SIGMA SWEEP...")
    print("="*70)
    sigma_results, sigma_outputs = sigma_sweep_analysis(IMAGE_PATH, SIGMAS)
    
    # Create visualizations
    plot_sigma_sweep(sigma_results, sigma_outputs, SIGMAS)
    plot_metrics_vs_sigma(sigma_results)
    
    # Print results table
    print_results_table(sigma_results, 'sigma')
    
    # Run weight sweep
    print("\n" + "="*70)
    print("STARTING WEIGHT SWEEP...")
    print("="*70)
    weight_results, weight_outputs = weight_sweep_analysis(IMAGE_PATH, WEIGHTS)
    
    # Print results table
    print_results_table(weight_results, 'weight')
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  1. sigma_sweep_comparison.png")
    print("  2. sigma_metrics.png")
    print("="*70)