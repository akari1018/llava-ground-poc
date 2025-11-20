"""
LLaVA-Ground: Robust Training Script
- FIX: Dynamically locates the 'lm_head' to ensure logits/loss can be computed
- FIX: Handles 'BaseModelOutput' return types from quantized models
- FIX: Explicit float32 casting for unfreezing parameters
- FIX: Manual data processing to bypass processor bugs
"""

import os
import json
import torch
import torch.nn as nn
import types
from torch.utils.data import Dataset
from transformers import (
    LlavaForConditionalGeneration, 
    LlavaConfig, 
    AutoTokenizer, 
    AutoImageProcessor,
    LlavaProcessor,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from transformers.modeling_outputs import CausalLMOutputWithPast
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from typing import Dict, List, Optional
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 1. Custom Modules
# ==========================================
class SimpleSpatialSampler(nn.Module):
    def __init__(self, input_dim=1024, output_dim=4096, num_queries=8):
        super().__init__()
        self.num_queries = num_queries
        self.region_queries = nn.Parameter(torch.randn(1, num_queries, input_dim))
        self.region_processor = nn.Sequential(
            nn.Linear(input_dim + 4, input_dim * 2),
            nn.GELU(),
            nn.Linear(input_dim * 2, output_dim),
        )
        nn.init.normal_(self.region_queries, std=0.02)

    def forward(self, image_features, region_boxes):
        batch_size, num_tokens, feat_dim = image_features.shape
        num_regions = region_boxes.shape[1]
        
        grid_size = int((num_tokens - 1) ** 0.5)
        if grid_size ** 2 == num_tokens - 1:
            patch_features = image_features[:, 1:, :]
        else:
            patch_features = image_features
            grid_size = int(num_tokens ** 0.5)
            
        image_features_2d = patch_features.view(batch_size, grid_size, grid_size, feat_dim)
        all_region_features = []
        
        for b in range(batch_size):
            batch_feats = []
            for r in range(num_regions):
                bbox = region_boxes[b, r]
                x1 = int(bbox[0] * grid_size); y1 = int(bbox[1] * grid_size)
                x2 = int(bbox[2] * grid_size); y2 = int(bbox[3] * grid_size)
                x1, y1 = max(0, min(x1, grid_size-1)), max(0, min(y1, grid_size-1))
                x2, y2 = max(x1+1, min(x2, grid_size)), max(y1+1, min(y2, grid_size))
                
                region_feats = image_features_2d[b, y1:y2, x1:x2, :]
                if region_feats.numel() > 0:
                    pooled = region_feats.mean(dim=[0, 1])
                else:
                    pooled = patch_features[b].mean(dim=0)
                
                feat_aug = torch.cat([pooled, bbox], dim=0)
                feat = self.region_processor(feat_aug.unsqueeze(0))
                batch_feats.append(feat.expand(self.num_queries, -1))
            all_region_features.append(torch.stack(batch_feats).view(-1, 4096))
        return torch.stack(all_region_features)

# ==========================================
# 2. Custom Forward Method (Injected)
# ==========================================
def custom_forward(self, input_ids=None, pixel_values=None, region_boxes=None, labels=None, **kwargs):
    # 1. Vision
    vision_outputs = self.vision_tower(pixel_values, output_hidden_states=True)
    image_features = self.multi_modal_projector(vision_outputs.hidden_states[-1])
    
    # 2. Spatial Sampling
    region_features = self.spatial_sampler(vision_outputs.hidden_states[-1], region_boxes)
    combined_features = torch.cat([image_features, region_features], dim=1)
    
    # 3. Text
    inputs_embeds = self.get_input_embeddings()(input_ids)
    
    # 4. Merge
    new_inputs_embeds = []
    new_labels = []
    image_token_index = getattr(self.config, "image_token_index", 32000)
    
    for i in range(len(input_ids)):
        img_idx = (input_ids[i] == image_token_index).nonzero(as_tuple=True)[0]
        if len(img_idx) == 0:
            new_inputs_embeds.append(inputs_embeds[i])
            new_labels.append(labels[i])
            continue
            
        idx = img_idx[0]
        embed = torch.cat([inputs_embeds[i, :idx], combined_features[i], inputs_embeds[i, idx+1:]], dim=0)
        new_inputs_embeds.append(embed)
        
        label = labels[i]
        vision_mask = torch.full((combined_features.shape[1],), -100, device=label.device, dtype=label.dtype)
        new_label = torch.cat([label[:idx], vision_mask, label[idx+1:]], dim=0)
        new_labels.append(new_label)
        
    # 5. Pad
    max_len = max(x.shape[0] for x in new_inputs_embeds)
    padded_embeds = torch.stack([
        torch.cat([x, torch.zeros((max_len - x.shape[0], x.shape[1]), device=x.device, dtype=x.dtype)]) 
        for x in new_inputs_embeds
    ])
    padded_labels = torch.stack([
        torch.cat([x, torch.full((max_len - x.shape[0],), -100, device=x.device, dtype=x.dtype)]) 
        for x in new_labels
    ])
    attention_mask = torch.ones_like(padded_labels)
    for i, emb in enumerate(new_inputs_embeds):
        attention_mask[i, emb.shape[0]:] = 0
        
    # 6. Language Model Forward
    outputs = self.language_model(
        inputs_embeds=padded_embeds,
        attention_mask=attention_mask,
        labels=padded_labels,
        output_hidden_states=True, # Needed if logits are missing
        return_dict=True
    )
    
    # 7. Robust Logits/Loss Retrieval
    logits = getattr(outputs, "logits", None)
    loss = getattr(outputs, "loss", None)
    
    # CRITICAL FIX: Locate the LM Head if logits are missing
    if logits is None:
        hidden_states = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs.hidden_states[-1]
        
        # Search for the head dynamically if we haven't stored it yet
        if not hasattr(self, "_cached_lm_head"):
            if hasattr(self.language_model, "lm_head"):
                self._cached_lm_head = self.language_model.lm_head
            elif hasattr(self.language_model, "output_layer"):
                self._cached_lm_head = self.language_model.output_layer
            else:
                # Iterate modules to find the output projection (vocab size)
                # vocab size is roughly 32000 or 32064
                for name, module in self.named_modules():
                    if isinstance(module, (nn.Linear, type(None))) and hasattr(module, "out_features"):
                         if module.out_features in [32000, 32064]:
                             self._cached_lm_head = module
                             break
        
        if hasattr(self, "_cached_lm_head") and self._cached_lm_head is not None:
            logits = self._cached_lm_head(hidden_states)
        else:
            # Last resort: check if the whole model *is* the head (unlikely)
             raise ValueError("Could not locate lm_head (Linear layer) to compute logits.")

    # 8. Calculate Loss if missing
    if loss is None and labels is not None:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = padded_labels[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
    return CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
    )

# ==========================================
# 3. Dataset & Training
# ==========================================
class GroundingDataset(Dataset):
    def __init__(self, json_path, image_dir, processor):
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        self.image_dir = image_dir
        self.processor = processor

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img_path = os.path.join(self.image_dir, item['image'])
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (336, 336), (0, 0, 0))
        
        q = item['conversations'][0]['value'].replace("<image>\n", "")
        a = item['conversations'][1]['value']
        prompt = f"USER: <image>\n{q}\nASSISTANT: {a}</s>"
        
        text_inputs = self.processor.tokenizer(prompt, return_tensors="pt", padding=False, truncation=True, max_length=512)
        image_inputs = self.processor.image_processor(image, return_tensors="pt")
        
        return {
            "input_ids": text_inputs.input_ids[0],
            "pixel_values": image_inputs.pixel_values[0],
            "region_boxes": torch.tensor(item['region_boxes']),
            "labels": text_inputs.input_ids[0]
        }

def collate_fn(batch):
    input_ids = torch.nn.utils.rnn.pad_sequence([x['input_ids'] for x in batch], batch_first=True, padding_value=0)
    pixel_values = torch.stack([x['pixel_values'] for x in batch])
    region_boxes = torch.stack([x['region_boxes'] for x in batch])
    labels = torch.nn.utils.rnn.pad_sequence([x['labels'] for x in batch], batch_first=True, padding_value=-100)
    return {"input_ids": input_ids, "pixel_values": pixel_values, "region_boxes": region_boxes, "labels": labels}

def train():
    model_id = "llava-hf/llava-1.5-7b-hf"
    
    print("Loading processor...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    tokenizer.pad_token = tokenizer.unk_token
    image_processor = AutoImageProcessor.from_pretrained(model_id)
    processor = LlavaProcessor(tokenizer=tokenizer, image_processor=image_processor)

    print("Loading model in 4-bit...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    
    # Inject Spatial Sampler
    print("Injecting spatial sampler...")
    spatial_sampler = SimpleSpatialSampler(
        input_dim=model.config.vision_config.hidden_size,
        output_dim=model.config.text_config.hidden_size
    ).to(model.device).half() 
    
    model.spatial_sampler = spatial_sampler
    # Monkey Patch forward method
    model.forward = types.MethodType(custom_forward, model)
    
    # Apply LoRA
    print("Applying LoRA...")
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=16, lora_alpha=32, 
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "region_processor.0", "region_processor.2"], 
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    
    # Unfreeze params (Explicit Float32 Cast)
    print("Unfreezing region queries...")
    for name, param in model.named_parameters():
        if "region_queries" in name:
            param.data = param.data.float() 
            param.requires_grad = True
            print(f"  - Unfroze {name} ({param.dtype})")

    model.print_trainable_parameters()
    
    dataset = GroundingDataset("data/train_grounding_1k.json", "data/coco/val2014", processor)
    print(f"Training on {len(dataset)} samples...")

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="./llava_ground_checkpoints",
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_train_epochs=3,
            learning_rate=2e-4,
            bf16=False,
            fp16=True,
            logging_steps=5,
            save_steps=50,
            save_total_limit=2,
            remove_unused_columns=False,
            report_to="none"
        ),
        train_dataset=dataset,
        data_collator=collate_fn
    )
    
    trainer.train()
    model.save_pretrained("./llava_ground_adapter")
    print("Adapter saved to ./llava_ground_adapter")

if __name__ == "__main__":
    train()