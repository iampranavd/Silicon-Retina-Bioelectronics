# Silicon Retina Functional Simulation

**Author:** Pranav Kishor Deshpande  
**Course:** ENGN 2912L - Topics in Bioelectronics  
**Institution:** Brown University  
**Date:** January 2026

## Based On

This implementation is based on the paper:

**"A Silicon Model of Early Visual Processing"**  
by Carver Mead and Misha Mahowald (1991)  
Published in Neural Networks, Vol. 1, Issue 1, pp. 91-97

## Overview

Functional simulation of the Mead-Mahowald silicon retina implementing four-layer edge detection: photoreceptor (log compression), horizontal (spatial smoothing), bipolar (center-surround), and ON/OFF pathways.

## Files

- `silicon_retina.py` - Main model implementation (~200 lines)
- `parameter_sweep.py` - Systematic parameter analysis and performance metrics

## Requirements
```bash
pip install numpy scipy matplotlib pillow
```

## Usage

### Basic Usage (silicon_retina.py)
```python
from silicon_retina import SiliconRetina

# Create model
retina = SiliconRetina(k_sensitivity=10, sigma_horizontal=15, w_surround=0.85)

# Process image
results = retina.process('image.jpg')
```

**Where to change image path:**
- Open `silicon_retina.py`
- Find the `if __name__ == "__main__":` section at the bottom
- Change the image path:
```python
  image_path = 'path/to/your/image.jpg'  # <- CHANGE THIS
```

### Parameter Sweep Analysis (parameter_sweep.py)

This script systematically tests different parameter values to analyze performance trade-offs.

**What it does:**
- Tests blur strength σ: [5, 10, 15, 20, 30]
- Tests surround weight w: [0.5, 0.7, 0.85, 1.0]
- Computes metrics: SNR, edge width, edge response strength
- Generates comparison plots and tables

**How to run:**
```bash
python parameter_sweep.py
```

**Where to change image path in parameter_sweep.py:**
- Open `parameter_sweep.py`
- Find the main section at bottom
- Change:
```python
  test_image = 'path/to/your/image.jpg'  # <- CHANGE THIS
```

**Output:**
- Saves metric plots: `sigma_sweep_metrics.png`, `weight_sweep_metrics.png`
- Prints performance tables to console
- Shows visual comparisons of edge detection across parameters

### Image Setup

**Supported formats:** JPG, PNG, BMP, GIF

**Recommended image size:**
- Tested with: 256×256 to 512×512 pixels
- Larger images work but process slower
- Images automatically converted to grayscale
- Very large images (>1024×1024) may require more memory

**Image requirements:**
- Any natural scene or test pattern
- Color images automatically converted to grayscale
- Normalized to [0,1] intensity range internally

## Key Parameters

- `k_sensitivity=10` - Photoreceptor gain (log compression strength)
- `sigma_horizontal=15` - Blur strength in pixels (spatial averaging extent)
- `w_surround=0.85` - Surround weight (center-surround antagonism)

**Parameter effects:**
- Larger σ → better noise rejection, less edge localization
- Smaller σ → sharper edges, more texture/noise
- Larger w → stronger center-surround contrast
- Smaller w → stronger overall responses, less selectivity

## Results

- SNR: 15-21 dB (clean images), 12-14 dB (textured images)
- Illumination invariance: ±20% across 15× brightness range
- Successfully detects edges across diverse natural scenes
- Optimal parameters depend on image characteristics

## Reference

Mead, C., & Mahowald, M. (1991). A silicon model of early visual processing. Neural Networks, 1(1), 91-97.