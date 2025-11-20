"""
Complete data preparation script for LLaVA-Ground training
Converts RefCOCO to training format and downloads COCO images
FIXED: Handles train2014/val2014 split detection for downloading
"""

import json
import os
from pathlib import Path
import random
import requests
from tqdm import tqdm
import pickle
import time


def download_coco_image_by_filename(filename, output_dir):
    """
    Download COCO image knowing its filename (which contains the split info)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    img_path = output_dir / filename
    
    if img_path.exists():
        return str(img_path)
    
    # Determine split from filename (COCO_train2014_000... or COCO_val2014_000...)
    if "train2014" in filename:
        split = "train2014"
    elif "val2014" in filename:
        split = "val2014"
    else:
        # Fallback: try both or assume train2014 (RefCOCO is mostly train)
        split = "train2014" 
    
    url = f"http://images.cocodataset.org/{split}/{filename}"
    
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            with open(img_path, 'wb') as f:
                f.write(response.content)
            return str(img_path)
        else:
            # If train failed, try val (or vice versa) for fallback
            alt_split = "val2014" if split == "train2014" else "train2014"
            alt_url = f"http://images.cocodataset.org/{alt_split}/{filename}"
            response = requests.get(alt_url, timeout=10)
            if response.status_code == 200:
                with open(img_path, 'wb') as f:
                    f.write(response.content)
                return str(img_path)
            
    except Exception as e:
        return None
        
    return None


def convert_refcoco_to_training_format(
    refcoco_dir,
    output_json,
    output_image_dir,
    num_samples=1000,
    max_images=200
):
    """
    Convert RefCOCO to LLaVA-Ground training format
    """
    print("="*60)
    print("RefCOCO to LLaVA-Ground Converter (Fixed)")
    print("="*60)
    
    # Check if RefCOCO data exists
    refs_file = Path(refcoco_dir) / "refs(unc).p"
    instances_file = Path(refcoco_dir) / "instances.json"
    
    if not refs_file.exists():
        print(f"\n✗ ERROR: {refs_file} not found!")
        return None
    
    if not instances_file.exists():
        print(f"\n✗ ERROR: {instances_file} not found!")
        print("  (instances.json is required to look up bounding boxes)")
        return None

    # 1. Load RefCOCO references
    print(f"\n[1/5] Loading RefCOCO data from {refs_file}...")
    with open(refs_file, 'rb') as f:
        refs_data = pickle.load(f)
    print(f"  ✓ Loaded {len(refs_data)} references")
    
    # 2. Load instances for image dimensions AND bounding boxes
    print(f"\n[2/5] Loading COCO instances/annotations...")
    image_info = {}
    ann_id_to_bbox = {}
    
    with open(instances_file, 'r') as f:
        instances_data = json.load(f)
        
        # Map Images
        for img in instances_data['images']:
            image_info[img['id']] = {
                'width': img['width'],
                'height': img['height'],
                'file_name': img['file_name']
            }
            
        # Map Annotations
        if 'annotations' in instances_data:
            for ann in instances_data['annotations']:
                ann_id_to_bbox[ann['id']] = ann['bbox']
                
    print(f"  ✓ Loaded info for {len(image_info)} images")
    print(f"  ✓ Loaded info for {len(ann_id_to_bbox)} annotations")
    
    # 3. Sample data
    print(f"\n[3/5] Sampling {num_samples} examples...")
    sampled_refs = random.sample(refs_data, min(num_samples, len(refs_data)))
    
    # 4. Convert to training format
    print(f"\n[4/5] Converting to training format...")
    dataset = []
    image_id_to_filename = {}
    
    for ref in tqdm(sampled_refs, desc="Converting"):
        try:
            ref_id = ref['ref_id']
            sent = ref['sentences'][0]['sent']
            img_id = ref['image_id']
            ann_id = ref['ann_id']
            
            # Look up bbox
            if ann_id not in ann_id_to_bbox:
                continue
            bbox = ann_id_to_bbox[ann_id]
            
            # Get image info
            if img_id in image_info:
                img_w = image_info[img_id]['width']
                img_h = image_info[img_id]['height']
                img_filename = image_info[img_id]['file_name']
            else:
                # Fallback (Assume train2014 for RefCOCO usually)
                img_w, img_h = 640, 480
                img_filename = f"COCO_train2014_{img_id:012d}.jpg"
            
            image_id_to_filename[img_id] = img_filename
            
            # Normalize bbox [x, y, w, h] -> [x1, y1, x2, y2] normalized
            x, y, w, h = bbox
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)
            
            norm_bbox = [
                x1 / img_w,
                y1 / img_h,
                x2 / img_w,
                y2 / img_h
            ]
            norm_bbox = [max(0.0, min(1.0, c)) for c in norm_bbox]
            
            # Create sample
            dataset.append({
                "id": f"refcoco_{ref_id}",
                "image": img_filename,
                "conversations": [
                    {
                        "from": "human",
                        "value": f"<image>\nDescribe what is in the region [{norm_bbox[0]:.3f}, {norm_bbox[1]:.3f}, {norm_bbox[2]:.3f}, {norm_bbox[3]:.3f}]."
                    },
                    {
                        "from": "gpt",
                        "value": sent
                    }
                ],
                "region_boxes": [norm_bbox]
            })
            
        except Exception:
            continue
    
    print(f"  ✓ Converted {len(dataset)} samples")
    print(f"  ✓ Need {len(image_id_to_filename)} unique images")
    
    if not dataset:
        print("\n✗ Error: 0 samples created. Check data source.")
        return []

    # 5. Download images
    print(f"\n[5/5] Downloading COCO images...")
    print(f"  Will download up to {max_images} images")
    
    unique_filenames = list(image_id_to_filename.values())
    # Shuffle to ensure we get a random subset if max_images < total
    random.shuffle(unique_filenames)
    filenames_to_download = unique_filenames[:max_images]
    
    successful_downloads = 0
    
    for filename in tqdm(filenames_to_download, desc="Downloading"):
        result = download_coco_image_by_filename(filename, output_image_dir)
        if result:
            successful_downloads += 1
            
    print(f"\n  ✓ Available images: {successful_downloads}")
    
    # 6. Filter dataset to match available images
    downloaded_filenames = set(os.listdir(output_image_dir))
    
    filtered_dataset = [
        sample for sample in dataset
        if sample['image'] in downloaded_filenames
    ]
    
    # Save final JSON
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_json, 'w') as f:
        json.dump(filtered_dataset, f, indent=2)
    
    print(f"  ✓ Saved {len(filtered_dataset)} valid samples to {output_json}")
    
    # Stats
    if filtered_dataset:
        print("\n" + "="*60)
        print("Dataset Statistics")
        print("="*60)
        print(f"Total samples: {len(filtered_dataset)}")
        print(f"Unique images: {len(set(s['image'] for s in filtered_dataset))}")
        
        print(f"\nSample example:")
        sample = filtered_dataset[0]
        print(f"  Image: {sample['image']}")
        print(f"  Q: {sample['conversations'][0]['value']}")
        print(f"  A: {sample['conversations'][1]['value']}")
    else:
        print("\n⚠ No samples remaining after filtering. Images failed to download.")

    return filtered_dataset


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--refcoco-dir", type=str, default="data/refcoco")
    parser.add_argument("--output-json", type=str, default="data/train_grounding_1k.json")
    parser.add_argument("--output-image-dir", type=str, default="data/coco/images")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--max-images", type=int, default=200)
    
    args = parser.parse_args()
    
    convert_refcoco_to_training_format(
        refcoco_dir=args.refcoco_dir,
        output_json=args.output_json,
        output_image_dir=args.output_image_dir,
        num_samples=args.num_samples,
        max_images=args.max_images
    )
    
    print("\n✓ Data preparation complete!")

if __name__ == "__main__":
    main()