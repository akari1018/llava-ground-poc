import os

# Fix for httpx InvalidURL error caused by malformed proxy env vars
print("DEBUG: Initial Proxy Env Vars:")
for k, v in os.environ.items():
    if "proxy" in k.lower():
        print(f"  {k}='{v}'")

# Aggressively clear ALL proxy-related variables
proxy_keys = [k for k in os.environ.keys() if "proxy" in k.lower()]
for k in proxy_keys:
    del os.environ[k]

# Explicitly set the proxy to the user's provided address
proxy_url = "http://127.0.0.1:10809"
os.environ["HTTP_PROXY"] = proxy_url
os.environ["HTTPS_PROXY"] = proxy_url
os.environ["http_proxy"] = proxy_url
os.environ["https_proxy"] = proxy_url

# Set a safe no_proxy to avoid issues with localhost
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

print(f"DEBUG: Enforced proxy settings: HTTP_PROXY={os.environ['HTTP_PROXY']}, NO_PROXY={os.environ['NO_PROXY']}")

import gradio as gr
import torch
from PIL import Image, ImageDraw
import numpy as np
from llava_ground_minimal import load_llava_ground_model

# Global model variables
MODEL = None
PROCESSOR = None

def load_model():
    global MODEL, PROCESSOR
    if MODEL is None:
        print("Loading LLaVA-Ground Model...")
        # Ensure this points to your trained adapter folder
        MODEL, PROCESSOR = load_llava_ground_model('./llava_ground_adapter')
        print("Model loaded!")

def inference(image, text_input, region_coords):
    """
    Args:
        image: PIL Image
        text_input: Text string
        region_coords: String like "0.1, 0.2, 0.5, 0.8"
    """
    if image is None:
        return "Please upload an image."
    
    # Parse Region
    try:
        # Expect input like "x1, y1, x2, y2"
        coords = [float(x.strip()) for x in region_coords.split(',')]
        if len(coords) != 4:
            return "Error: Region must have 4 coordinates (x1, y1, x2, y2)"
        
        # Normalize if coordinates are > 1 (assuming pixel values)
        w, h = image.size
        if any(c > 1.0 for c in coords):
            coords = [
                coords[0] / w,
                coords[1] / h,
                coords[2] / w,
                coords[3] / h
            ]
        
        # Clamp to 0-1
        coords = [max(0.0, min(1.0, c)) for c in coords]
        
    except ValueError:
        return "Error: Invalid coordinates format."

    # Prepare Prompt (Vicuna Format)
    prompt = f"USER: <image>\n{text_input}\nASSISTANT:"

    # Manual Processing (Robust to config bugs)
    # We use the tokenizer and image_processor separately to avoid LlavaProcessor.__call__ issues
    text_inputs = PROCESSOR.tokenizer(prompt, return_tensors='pt')
    image_inputs = PROCESSOR.image_processor(image, return_tensors='pt')
    
    # Create region tensor: [batch=1, num_regions=1, 4]
    region_tensor = torch.tensor([[coords]], dtype=torch.float32).to(MODEL.device)

    # Generate
    with torch.no_grad():
        output_ids = MODEL.generate(
            input_ids=text_inputs.input_ids.to(MODEL.device),
            pixel_values=image_inputs.pixel_values.to(MODEL.device).half(), # Cast to half for 4-bit
            region_boxes=region_tensor,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.2
        )

    response = PROCESSOR.decode(output_ids[0], skip_special_tokens=True)
    
    # Clean response
    if "ASSISTANT:" in response:
        response = response.split("ASSISTANT:")[-1].strip()
        
    return response

def draw_box(image, coords_str):
    """Helper to draw box on image for visualization"""
    if image is None: return None
    try:
        coords = [float(x.strip()) for x in coords_str.split(',')]
        w, h = image.size
        
        # Determine if pixels or normalized
        if any(c > 1.0 for c in coords):
            x1, y1, x2, y2 = coords
        else:
            x1, y1, x2, y2 = coords[0]*w, coords[1]*h, coords[2]*w, coords[3]*h
            
        img_copy = image.copy()
        draw = ImageDraw.Draw(img_copy)
        draw.rectangle([x1, y1, x2, y2], outline="#FF3333", width=4)
        return img_copy
    except:
        return image

# Build Interface
with gr.Blocks(title="LLaVA-Ground Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🌋 LLaVA-Ground Interactive Demo")
    gr.Markdown("Upload an image, define a region (x1, y1, x2, y2), and ask questions about it.")
    
    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="Upload Image")
            
            with gr.Group():
                region_input = gr.Textbox(
                    label="Region Coordinates (x1, y1, x2, y2)", 
                    value="0.1, 0.2, 0.5, 0.8",
                    placeholder="e.g., 0.0, 0.0, 0.5, 0.5 (Top Left)"
                )
                text_input = gr.Textbox(
                    label="Question", 
                    value="Describe precisely what is in this region."
                )
            
            btn = gr.Button("Generate Response", variant="primary")
            
        with gr.Column(scale=1):
            img_output = gr.Image(label="Visualized Region")
            text_output = gr.Textbox(label="Model Response", lines=4)

    # Event handlers
    def process(img, txt, reg):
        if MODEL is None: load_model()
        vis_img = draw_box(img, reg)
        resp = inference(img, txt, reg)
        return vis_img, resp

    btn.click(process, [img_input, text_input, region_input], [img_output, text_output])
    
    # Initialize model on launch
    demo.load(load_model)

if __name__ == "__main__":
    print("Launching demo at http://0.0.0.0:7860 ...")
    demo.queue().launch(server_name="0.0.0.0", share=True)