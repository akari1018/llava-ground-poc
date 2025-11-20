"""
LLaVA-Ground: Minimal implementation for Inference
Compatible with LoRA adapters trained via train_llava_ground.py
"""

import torch
import torch.nn as nn
import os
import types
import json
from transformers import (
    LlavaForConditionalGeneration, 
    LlavaConfig,
    AutoTokenizer,
    AutoImageProcessor,
    LlavaProcessor,
    BitsAndBytesConfig
)
from transformers.modeling_outputs import CausalLMOutputWithPast
from peft import PeftModel
from typing import Optional, List, Tuple, Union
import warnings

warnings.filterwarnings('ignore')


class SimpleSpatialSampler(nn.Module):
    """
    Simplified spatial sampler for region-aware features
    Matched to Training Architecture (No Dropout)
    """
    
    def __init__(self, input_dim=1024, output_dim=4096, num_queries=8):
        super().__init__()
        self.num_queries = num_queries
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Learnable region queries
        self.region_queries = nn.Parameter(torch.randn(1, num_queries, input_dim))
        
        # MLP to process region+coordinate features
        # FIX: Removed Dropout to match training architecture
        self.region_processor = nn.Sequential(
            nn.Linear(input_dim + 4, input_dim * 2),
            nn.GELU(),
            nn.Linear(input_dim * 2, output_dim),
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        nn.init.normal_(self.region_queries, std=0.02)
        for module in self.region_processor.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, image_features, region_boxes):
        batch_size, num_tokens, feat_dim = image_features.shape
        num_regions = region_boxes.shape[1]
        
        # Robust grid size calculation
        grid_size = int((num_tokens - 1) ** 0.5)
        if grid_size ** 2 == num_tokens - 1:
            patch_features = image_features[:, 1:, :]
        else:
            patch_features = image_features
            grid_size = int(num_tokens ** 0.5)
            
        image_features_2d = patch_features.view(
            batch_size, grid_size, grid_size, feat_dim
        )
        
        all_region_features = []
        
        for batch_idx in range(batch_size):
            batch_region_features = []
            
            for region_idx in range(num_regions):
                bbox = region_boxes[batch_idx, region_idx]
                
                # Convert normalized coords to grid coords
                x1 = int(bbox[0].item() * grid_size)
                y1 = int(bbox[1].item() * grid_size)
                x2 = int(bbox[2].item() * grid_size)
                y2 = int(bbox[3].item() * grid_size)
                
                # Clamp to valid range
                x1 = max(0, min(x1, grid_size - 1))
                y1 = max(0, min(y1, grid_size - 1))
                x2 = max(x1 + 1, min(x2, grid_size))
                y2 = max(y1 + 1, min(y2, grid_size))
                
                # Extract region features
                region_feats = image_features_2d[batch_idx, y1:y2, x1:x2, :]
                
                # Average pool
                if region_feats.numel() > 0:
                    pooled_region = region_feats.mean(dim=[0, 1])
                else:
                    pooled_region = patch_features[batch_idx].mean(dim=0)
                
                # FIX: Explicitly cast bbox to match features dtype
                bbox = bbox.to(dtype=pooled_region.dtype)
                
                # Concatenate with bbox coordinates
                region_with_coords = torch.cat([
                    pooled_region,
                    bbox
                ], dim=0)
                
                # Process through MLP
                region_feat = self.region_processor(
                    region_with_coords.unsqueeze(0)
                )
                
                # Expand with queries
                expanded = region_feat.expand(self.num_queries, -1)
                batch_region_features.append(expanded)
            
            # Stack all regions for this batch
            batch_region_features = torch.stack(batch_region_features)
            batch_region_features = batch_region_features.view(-1, self.output_dim)
            all_region_features.append(batch_region_features)
        
        # Stack all batches
        region_features = torch.stack(all_region_features)
        
        return region_features

# FIX: Added return_dict, inputs_embeds, image_sizes to signature to capture them from kwargs
def custom_forward(self, input_ids=None, pixel_values=None, attention_mask=None, region_boxes=None, labels=None, inputs_embeds=None, image_sizes=None, return_dict=None, **kwargs):
    """
    Injected forward method that handles spatial grounding
    """
    # 1. Standard Vision Forward
    vision_outputs = self.vision_tower(pixel_values, output_hidden_states=True)
    image_features = self.multi_modal_projector(vision_outputs.hidden_states[-1])
    
    # 2. Custom Spatial Sampling
    if region_boxes is not None:
        region_features = self.spatial_sampler(vision_outputs.hidden_states[-1], region_boxes)
        combined_features = torch.cat([image_features, region_features], dim=1)
    else:
        combined_features = image_features
        
    # 3. Text Embeddings
    # Recompute embeddings from input_ids to handle injection
    current_inputs_embeds = self.get_input_embeddings()(input_ids)
    
    # 4. Merge Logic
    new_inputs_embeds = []
    image_token_index = getattr(self.config, "image_token_index", 32000)
    
    for i in range(len(input_ids)):
        img_idx = (input_ids[i] == image_token_index).nonzero(as_tuple=True)[0]
        if len(img_idx) == 0:
            new_inputs_embeds.append(current_inputs_embeds[i])
            continue
            
        idx = img_idx[0]
        # Combine: Text_Pre + Image + Regions + Text_Post
        embed = torch.cat([current_inputs_embeds[i, :idx], combined_features[i], current_inputs_embeds[i, idx+1:]], dim=0)
        new_inputs_embeds.append(embed)
            
    # 5. Pad Batch
    max_len = max(x.shape[0] for x in new_inputs_embeds)
    padded_embeds = torch.stack([
        torch.cat([x, torch.zeros((max_len - x.shape[0], x.shape[1]), device=x.device, dtype=x.dtype)]) 
        for x in new_inputs_embeds
    ])
    
    # Create attention mask
    if attention_mask is not None:
        new_attention_mask = torch.ones((len(new_inputs_embeds), max_len), device=current_inputs_embeds.device)
        for i, emb in enumerate(new_inputs_embeds):
            new_attention_mask[i, emb.shape[0]:] = 0
        attention_mask = new_attention_mask

    # FIX: Remove position_ids if we expanded the inputs (e.g. image tokens injected)
    # The old position_ids correspond to the unexpanded input_ids and will cause shape mismatch
    if input_ids is not None:
        # Check if we are in decoding phase (input_ids is 1) or prefill
        is_decoding = input_ids.shape[1] == 1 and kwargs.get("past_key_values") is not None
        
        if "position_ids" in kwargs:
            pid = kwargs["position_ids"]
            # print(f"DEBUG: Step {'Decoding' if is_decoding else 'Prefill'} | Input shape: {input_ids.shape} | PosID shape: {pid.shape} | PosID vals: {pid[0, :5]}...")
            
            # CRITICAL FIX: Always remove position_ids if we have image context or history
            # generate() doesn't account for image token expansion in position_ids
            if is_decoding or max_len > input_ids.shape[1]:
                kwargs.pop("position_ids", None)
                
        if "cache_position" in kwargs:
            kwargs.pop("cache_position", None)
    
    # Ensure return_dict is set correctly
    use_return_dict = return_dict if return_dict is not None else True
    
    # 6. Language Model Forward
    outputs = self.language_model(
        inputs_embeds=padded_embeds,
        attention_mask=attention_mask,
        return_dict=True,
        output_hidden_states=True,
        **kwargs
    )

    # 7. Robust Logits Retrieval
    logits = getattr(outputs, "logits", None)
    
    if logits is None:
        hidden_states = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs.hidden_states[-1]
        
        if not hasattr(self, "_cached_lm_head"):
            if hasattr(self.language_model, "lm_head"):
                self._cached_lm_head = self.language_model.lm_head
            elif hasattr(self.language_model, "output_layer"):
                self._cached_lm_head = self.language_model.output_layer
            else:
                for name, module in self.named_modules():
                    if isinstance(module, (nn.Linear, type(None))) and hasattr(module, "out_features"):
                         if module.out_features in [32000, 32064]:
                             self._cached_lm_head = module
                             break
        
        if hasattr(self, "_cached_lm_head") and self._cached_lm_head is not None:
            logits = self._cached_lm_head(hidden_states)
        else:
             raise ValueError("Could not locate lm_head (Linear layer) to compute logits.")

    return CausalLMOutputWithPast(
        loss=None,
        logits=logits,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
    )

def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, pixel_values=None, region_boxes=None, **kwargs):
    """Helper to pass region_boxes through generation"""
    model_inputs = LlavaForConditionalGeneration.prepare_inputs_for_generation(
        self, input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
    )
    model_inputs["pixel_values"] = pixel_values
    model_inputs["region_boxes"] = region_boxes
    return model_inputs


def load_llava_ground_model(model_path, device='cuda', load_in_4bit=False):
    """
    Load LLaVA-Ground model.
    """
    print(f"Loading LLaVA-Ground from {model_path}...")
    
    base_model_id = "llava-hf/llava-1.5-7b-hf"
    is_adapter = False
    if os.path.exists(os.path.join(model_path, "adapter_config.json")):
        print("  (Detected LoRA adapter)")
        is_adapter = True
    else:
        base_model_id = model_path

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=False)
    image_processor = AutoImageProcessor.from_pretrained(base_model_id)
    
    # Patch size fix
    print(f"DEBUG: image_processor type: {type(image_processor)}")
    
    # 1. Try setting on config
    if hasattr(image_processor, "config"):
        if not hasattr(image_processor.config, "patch_size") or image_processor.config.patch_size is None:
            print("DEBUG: Setting patch_size=14 on image_processor.config")
            image_processor.config.patch_size = 14
            
    # 2. Try setting on instance (if it's a simple attribute or we can overwrite)
    if not hasattr(image_processor, "patch_size") or image_processor.patch_size is None:
        print("DEBUG: Setting patch_size=14 on image_processor instance")
        try:
            image_processor.patch_size = 14
        except Exception as e:
            print(f"DEBUG: Failed to set patch_size on instance: {e}")

    processor = LlavaProcessor(tokenizer=tokenizer, image_processor=image_processor)
    
    # 3. Verify
    print(f"DEBUG: processor.patch_size: {processor.patch_size}")
    
    # 4. Last resort: Force set on processor
    if processor.patch_size is None:
        print("DEBUG: processor.patch_size is still None. Force setting on processor...")
        try:
            processor.patch_size = 14
        except Exception:
            # If it's a property without a setter, we might need to overwrite it in __dict__
            # or it might be read-only.
            pass
            
        # If it's still None (property lookup took precedence), try __dict__
        if processor.patch_size is None:
             print("DEBUG: Force setting via __dict__...")
             processor.__dict__["patch_size"] = 14
             
    print(f"DEBUG: Final processor.patch_size: {processor.patch_size}")
                 
    if load_in_4bit or is_adapter:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = LlavaForConditionalGeneration.from_pretrained(
            base_model_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        model = LlavaForConditionalGeneration.from_pretrained(
            base_model_id,
            device_map=device,
            torch_dtype=torch.float16
        )
    
    print("Injecting spatial sampler...")
    spatial_sampler = SimpleSpatialSampler(
        input_dim=model.config.vision_config.hidden_size,
        output_dim=model.config.text_config.hidden_size
    ).to(model.device)
    
    if load_in_4bit or is_adapter:
        spatial_sampler = spatial_sampler.half()
        
    model.spatial_sampler = spatial_sampler
    model.forward = types.MethodType(custom_forward, model)
    model.prepare_inputs_for_generation = types.MethodType(prepare_inputs_for_generation, model)
    
    if is_adapter:
        print(f"Loading LoRA adapter weights from {model_path}...")
        model = PeftModel.from_pretrained(model, model_path)
        
    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"✓ Model loaded successfully")
    print(f"  - Total parameters: {total_params:.2f}B")
    
    return model, processor


def test_model():
    print("="*60)
    print("Testing LLaVA-Ground Model Loading")
    print("="*60)
    try:
        model, processor = load_llava_ground_model("llava-hf/llava-1.5-7b-hf", load_in_4bit=True)
        print("\n✓ Model loaded successfully!")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model()