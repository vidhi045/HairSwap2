# ============================================================
# IMPORTANT: cpu_patch MUST be imported first before anything else
# It monkey-patches all CUDA calls to work on CPU
# ============================================================
import cpu_patch  # noqa: F401 - must be first import

import hashlib
import os
import sys
from io import BytesIO
from pathlib import Path

import gradio as gr
import torch
from PIL import Image
from cachetools import LRUCache
from torchvision.utils import save_image

from hair_swap import HairFast, get_parser
from utils.shape_predictor import align_face


# ============================================================
# Initialize HairFast model for CPU inference
# ============================================================
def init_model():
    """Initialize the HairFast model with CPU settings."""
    parser = get_parser()
    # Override defaults for CPU
    model_args = parser.parse_args(['--device', 'cpu'])
    print("[app] Initializing HairFast model on CPU... (this may take a minute)")
    hair_fast = HairFast(model_args)
    print("[app] Model loaded successfully!")
    return hair_fast


# ============================================================
# Helper functions
# ============================================================
def center_crop(img):
    width, height = img.size
    side = min(width, height)
    left = (width - side) / 2
    top = (height - side) / 2
    right = (width + side) / 2
    bottom = (height + side) / 2
    img = img.crop((left, top, right, bottom))
    return img


def resize(name):
    def resize_inner(img, align_choices):
        global align_cache

        if name in align_choices:
            img_bytes = get_bytes(img)
            if img_bytes is not None:
                img_hash = hashlib.md5(img_bytes).hexdigest()
                if img_hash not in align_cache:
                    img = align_face(img, return_tensors=False)[0]
                    align_cache[img_hash] = img
                else:
                    img = align_cache[img_hash]

        elif img.size != (1024, 1024):
            img = center_crop(img)
            img = img.resize((1024, 1024), Image.Resampling.LANCZOS)

        return img

    return resize_inner


def get_bytes(img):
    if img is None:
        return None
    buffered = BytesIO()
    img.save(buffered, format="JPEG")
    return buffered.getvalue()


# ============================================================
# Hair swap function using LOCAL model (no gRPC)
# ============================================================
def swap_hair(face, shape, color, blending, poisson_iters, poisson_erosion):
    global hair_fast_model

    if not face and not shape and not color:
        return gr.update(visible=False), gr.update(
            value="Need to upload a face and at least a shape or color ❗", visible=True)
    elif not face:
        return gr.update(visible=False), gr.update(value="Need to upload a face ❗", visible=True)
    elif not shape and not color:
        return gr.update(visible=False), gr.update(
            value="Need to upload at least a shape or color ❗", visible=True)

    try:
        # If shape or color is missing, use the other one
        if shape is None:
            shape = face
        if color is None:
            color = shape

        # Run inference locally on CPU
        with torch.no_grad():
            result = hair_fast_model.swap(face, shape, color)

        # Convert tensor result to PIL Image
        if isinstance(result, torch.Tensor):
            # result is [C, H, W] tensor in range [0, 1]
            result_np = result.permute(1, 2, 0).cpu().numpy()
            result_np = (result_np * 255).clip(0, 255).astype('uint8')
            output_image = Image.fromarray(result_np)
        else:
            output_image = result

        return gr.update(value=output_image, visible=True), gr.update(visible=False)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return gr.update(visible=False), gr.update(value=f"Error: {str(e)}", visible=True)


# ============================================================
# Gradio UI
# ============================================================
def get_demo():
    with gr.Blocks() as demo:
        gr.Markdown("## HairFastGAN - Local CPU Mode")
        gr.Markdown(
            '<div style="display: flex; align-items: center; gap: 10px;">'
            '<span>HairFastGAN running locally on CPU:</span>'
            '<a href="https://arxiv.org/abs/2404.01094"><img src="https://img.shields.io/badge/arXiv-2404.01094-b31b1b.svg" height=22.5></a>'
            '<a href="https://github.com/AIRI-Institute/HairFastGAN"><img src="https://img.shields.io/badge/github-%23121011.svg?style=for-the-badge&logo=github&logoColor=white" height=22.5></a>'
            '</div>'
        )
        with gr.Row():
            with gr.Column():
                source = gr.Image(label="Source photo to try on the hairstyle", type="pil")
                with gr.Row():
                    shape = gr.Image(label="Shape photo with desired hairstyle (optional)", type="pil")
                    color = gr.Image(label="Color photo with desired hair color (optional)", type="pil")
                with gr.Accordion("Advanced Options", open=False):
                    blending = gr.Radio(["Article", "Alternative_v1", "Alternative_v2"], value='Article',
                                        label="Color Encoder version",
                                        info="Selects a model for hair color transfer.")
                    poisson_iters = gr.Slider(0, 2500, value=0, step=1, label="Poisson iters",
                                              info="The power of blending with the original image.")
                    poisson_erosion = gr.Slider(1, 100, value=15, step=1, label="Poisson erosion",
                                                info="Smooths out the blending area.")
                    align = gr.CheckboxGroup(["Face", "Shape", "Color"], value=["Face", "Shape", "Color"],
                                             label="Image cropping [recommended]",
                                             info="Selects which images to crop by face")
                btn = gr.Button("Get the haircut ✂️")
            with gr.Column():
                output = gr.Image(label="Your result")
                error_message = gr.Textbox(label="⚠️ Error ⚠️", visible=False, elem_classes="error-message")

        gr.Examples(
            examples=[
                ["input/0.png", "input/1.png", "input/2.png"],
                ["input/6.png", "input/7.png", None],
                ["input/10.jpg", None, "input/11.jpg"]
            ],
            inputs=[source, shape, color],
            outputs=output
        )

        source.upload(fn=resize('Face'), inputs=[source, align], outputs=source)
        shape.upload(fn=resize('Shape'), inputs=[shape, align], outputs=shape)
        color.upload(fn=resize('Color'), inputs=[color, align], outputs=color)

        btn.click(fn=swap_hair, inputs=[source, shape, color, blending, poisson_iters, poisson_erosion],
                  outputs=[output, error_message])

        gr.Markdown('''
**Note:** Running on CPU is significantly slower than GPU. Please be patient — inference may take 30-60+ seconds per image.

To cite the paper:
```
@article{nikolaev2024hairfastgan,
  title={HairFastGAN: Realistic and Robust Hair Transfer with a Fast Encoder-Based Approach},
  author={Nikolaev, Maxim and Kuznetsov, Mikhail and Vetrov, Dmitry and Alanov, Aibek},
  journal={arXiv preprint arXiv:2404.01094},
  year={2024}
}
```
        ''')
    return demo


if __name__ == '__main__':
    align_cache = LRUCache(maxsize=10)

    # Initialize the model locally
    hair_fast_model = init_model()

    # Launch Gradio
    demo = get_demo()
    demo.launch(server_name="127.0.0.1", server_port=7860)
