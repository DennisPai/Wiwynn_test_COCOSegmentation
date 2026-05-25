"""Debug ViTPose++ keypoint output on a known image."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, VitPoseForPoseEstimation

from src.models.segmenter import AnimalSegmenter

IMAGE_PATH = "samples/validation_30/images/000000039769.jpg"  # 2 cats - known FAIL

# AP-10K keypoint names (17 keypoints)
AP10K_KEYPOINT_NAMES = [
    "L_Eye", "R_Eye", "Nose", "Neck", "Root_of_tail",
    "L_Shoulder", "L_Elbow", "L_F_Paw",
    "R_Shoulder", "R_Elbow", "R_F_Paw",
    "L_Hip", "L_Knee", "L_B_Paw",
    "R_Hip", "R_Knee", "R_B_Paw",
]

print("Loading YOLO...")
segmenter = AnimalSegmenter(device="cpu", confidence_threshold=0.25)

print(f"Reading {IMAGE_PATH}...")
detections = segmenter.infer(IMAGE_PATH)
print(f"YOLO detected {len(detections)} animals:")
for d in detections:
    print(f"  #{d.idx} {d.class_name} conf={d.confidence:.2f} bbox={[round(v,1) for v in d.bbox]}")

print("\nLoading ViTPose++...")
processor = AutoProcessor.from_pretrained("usyd-community/vitpose-plus-base")
model = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-plus-base")
model.eval()

pil = Image.open(IMAGE_PATH).convert("RGB")

for det in detections:
    print(f"\n=== Animal {det.idx} ({det.class_name}) bbox={[round(v,1) for v in det.bbox]} ===")
    animal_bbox = [det.bbox]
    dataset_index = torch.tensor([3])  # AP-10K MoE expert
    inputs = processor(pil, boxes=[animal_bbox], return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, dataset_index=dataset_index)

    pose_results = processor.post_process_pose_estimation(outputs, boxes=[animal_bbox])
    if not pose_results or not pose_results[0]:
        print("  No pose results!")
        continue

    person = pose_results[0][0]
    keypoints = person.get("keypoints")
    scores = person.get("scores")
    print(f"  keypoints shape: {keypoints.shape if hasattr(keypoints, 'shape') else type(keypoints)}")
    print(f"  scores shape: {scores.shape if hasattr(scores, 'shape') else type(scores)}")

    kp = keypoints.numpy() if hasattr(keypoints, 'numpy') else np.array(keypoints)
    sc = scores.numpy() if hasattr(scores, 'numpy') else np.array(scores)

    print("  All 17 keypoints (idx, name, x, y, score):")
    for i, name in enumerate(AP10K_KEYPOINT_NAMES):
        if i < len(kp):
            print(f"    [{i:2d}] {name:>15} ({kp[i][0]:7.1f}, {kp[i][1]:7.1f}) conf={sc[i]:.3f}")

    # check if all keypoints are at same location (suspicious)
    unique_xy = set((round(p[0], 1), round(p[1], 1)) for p in kp)
    print(f"  Unique (x,y) values: {len(unique_xy)} / {len(kp)}")
