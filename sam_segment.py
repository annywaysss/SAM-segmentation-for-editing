import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import sys
import os
from ultralytics import SAM

# Suggested Tagline

# “Smart Object Segmentation and Visual Decomposition using SAM”
# An adaptive segmentation system that intelligently identifies, separates, and analyzes objects in an image with creative visualization.

class SAMSegmenter:
    def __init__(self, model_path='sam_b.pt'):
        print(f"Loading SAM model...")
        start = time.time()
        self.model = SAM(model_path)
        print(f"Model loaded in {time.time() - start:.2f}s\n")
    def segment_from_array(self, image_np):
        import cv2
        img_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        import time
        start_time = time.time()
        results = self.model(img_bgr, stream=False, retina_masks=True, imgsz=512)
        inference_time = time.time() - start_time

        if not results or results[0].masks is None:
            return None, inference_time

        masks = results[0].masks.data.cpu().numpy()
        return masks, inference_time

    def visualize_all_from_array(self, image_np, masks, save_path='visualization_all.png'):
        import cv2
        import matplotlib.pyplot as plt
        image = image_np.copy()
        num_masks = len(masks)
        cols = min(5, num_masks)
        rows = (num_masks + cols - 1) // cols + 1
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = np.array(axes, ndmin=2)
        axes[0, 0].imshow(image)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        colors = [
            [255, 0, 0], [0, 255, 0], [0, 0, 255],
            [255, 255, 0], [255, 0, 255], [0, 255, 255],
            [255, 128, 0], [128, 0, 255], [0, 255, 128],
            [128, 255, 0], [255, 64, 128], [64, 128, 255]
        ]
        overlay_all = image.copy()
        for i, mask in enumerate(masks):
            r, c = divmod(i + 1, cols)
            if r < rows and c < cols:
                axes[r, c].imshow(mask, cmap='gray')
                axes[r, c].set_title(f'Object {i + 1}')
                axes[r, c].axis('off')
            mask_colored = np.zeros_like(image)
            color = colors[i % len(colors)]
            mask_colored[mask > 0.5] = color
            overlay_all = cv2.addWeighted(overlay_all, 1.0, mask_colored, 0.3, 0)
        last_r, last_c = divmod(num_masks + 1, cols)
        if last_r < rows and last_c < cols:
            axes[last_r, last_c].imshow(overlay_all)
            axes[last_r, last_c].set_title('All Objects Combined')
            axes[last_r, last_c].axis('off')

        for i in range(num_masks + 2, rows * cols):
            r, c = divmod(i, cols)
            axes[r, c].axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)  




