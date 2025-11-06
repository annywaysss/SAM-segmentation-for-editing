import gradio as gr
import numpy as np
from PIL import Image
import zipfile
import os
import cv2
import time
from sam_segment import SAMSegmenter  

def generate_mask_animation(image_np, masks, save_path='mask_animation.mp4', fps=2):
    h, w, _ = image_np.shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, fps, (w, h))
    accumulated_mask = np.zeros((h, w), dtype=np.uint8)

    for mask in masks:
        mask_uint8 = (mask * 255).astype(np.uint8)
        accumulated_mask = np.maximum(accumulated_mask, mask_uint8)
        mask_rgb = np.stack([accumulated_mask]*3, axis=-1)  
        for _ in range(fps*2):  
            out.write(mask_rgb[:, :, ::-1]) 

   
    overlay = image_np.copy()
    combined_mask_rgb = np.stack([accumulated_mask]*3, axis=-1)
    overlay = cv2.addWeighted(overlay, 1.0, combined_mask_rgb, 0.3, 0)
    for _ in range(fps*3):  
        out.write(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    out.release()
    return save_path
start_model = time.time()
segmenter = SAMSegmenter('sam_b.pt')
model_load_time = time.time() - start_model

def run_gradio(image: Image.Image):
    image_np = np.array(image)

    masks, inference_time = segmenter.segment_from_array(image_np)
    if masks is None:
        return image_np, "No objects detected.", None, None

    segmenter.visualize_all_from_array(image_np, masks, save_path='gradio_vis.png')

    out_dir = 'gradio_masks'
 
    zip_path = 'masks.zip'
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for root, _, files in os.walk(out_dir):
            for file in files:
                zipf.write(os.path.join(root, file))

    anim_path = generate_mask_animation(image_np, masks, save_path='mask_animation.mp4', fps=2)

    vis_img = np.array(Image.open('gradio_vis.png'))
    info = f"Model Load Time: {model_load_time:.2f}s\nInference Time: {inference_time:.2f}s\nObjects Detected: {len(masks)}"

    return vis_img, info, zip_path, anim_path


iface = gr.Interface(
    fn=run_gradio,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Image(type="numpy", label="Segmentation Overlay"),
        gr.Textbox(label="Inference Info"),
        gr.File(label="Download Masks(ZIP)"),
        gr.Video(label="Mask Animation")
    ],
    title="SAM Object Segmentation with Animation",
    description="Upload an image to segment objects using SAM. Animation shows masks appearing one by one in grayscale, ending with overlay."
)

iface.launch(share=True)
