"""
GPU-accelerated spatial analysis for MALDI imaging data.

Provides feature matrix extraction, scaling, and visualization utilities
for multivariate spatial analysis (PCA, segmentation, co-localization).

GPU detection flag used by all modules in this package:
    from shared.lib.spatial import GPU_AVAILABLE
"""

try:
    import cupy as cp
    import cuml
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
