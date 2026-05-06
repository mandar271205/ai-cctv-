"""
threat_analyzer.py — SecureVista Advanced Upgrade
Extracts assault logic from legacy CODEX and integrates it into the new pipeline.
Analyzes physical interaction between multiple tracked people.
"""

import numpy as np

class ThreatAnalyzer:
    def __init__(self, config):
        self.enabled = config.get("features", {}).get("threat_analyzer", True)

    def _center_and_diag(self, bbox):
        x1, y1, x2, y2 = bbox
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=float)
        diag = float(max(1.0, np.hypot(x2 - x1, y2 - y1)))
        return center, diag

    def _people_close(self, bbox_a, bbox_b):
        center_a, diag_a = self._center_and_diag(bbox_a)
        center_b, diag_b = self._center_and_diag(bbox_b)
        distance = float(np.linalg.norm(center_a - center_b))
        return distance < max(diag_a, diag_b) * 0.85
        
    def _arm_reaches_toward(self, pose, target_bbox):
        if not pose or "keypoints" not in pose:
            return False
        kpts = pose["keypoints"]
        if len(kpts) <= 10:
            return False
            
        left_wrist = kpts[9] if kpts[9][0] > 0 else None
        right_wrist = kpts[10] if len(kpts) > 10 and kpts[10][0] > 0 else None
        
        target_center, target_diag = self._center_and_diag(target_bbox)
        for wrist in (left_wrist, right_wrist):
            if wrist is not None and np.linalg.norm(wrist - target_center) < target_diag * 0.45:
                return True
        return False

    def _iou(self, box1, box2):
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        if x2_inter < x1_inter or y2_inter < y1_inter:
            return 0.0
        inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter_area / float(box1_area + box2_area - inter_area)

    def analyze(self, tracks, raw_poses, weapons):
        """
        tracks: dict of track_id -> bbox
        raw_poses: list of dict {"bbox": [...], "keypoints": [...]}
        weapons: list of dict {"bbox": np.ndarray, "label": str, "track_id": int}
        """
        if not self.enabled or not tracks:
            return []

        # Map tracks to their best matching pose keypoints via IoU
        poses = {}
        for tid, tbox in tracks.items():
            best_pose = None
            best_iou = 0.20
            for rp in raw_poses:
                iou = self._iou(tbox, rp["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_pose = rp
            if best_pose:
                poses[tid] = best_pose

        threats = []
        track_ids = list(tracks.keys())
        
        # Add GROUP_THREAT logic
        for index, t1 in enumerate(track_ids):
            close_neighbors = []
            for t2 in track_ids:
                if t1 == t2: continue
                if self._people_close(tracks[t1], tracks[t2]):
                    close_neighbors.append(t2)
            
            if len(close_neighbors) >= 3:
                threats.append({
                    "type": "PERSON_SURROUNDED_GROUP",
                    "tier": 2,
                    "track_ids": [t1] + close_neighbors,
                    "description": f"Person surrounded by {len(close_neighbors)} others"
                })
            
            # Pairwise checks
            for t2 in track_ids[index+1:]:
                if not self._people_close(tracks[t1], tracks[t2]):
                    continue
                
                weapon_involved = any(w.get("track_id") in (t1, t2) for w in weapons)
                reaching = self._arm_reaches_toward(poses.get(t1), tracks[t2]) or \
                           self._arm_reaches_toward(poses.get(t2), tracks[t1])
                           
                if weapon_involved:
                    threats.append({
                        "type": "ARMED_ASSAULT_RISK",
                        "tier": 1,
                        "track_ids": [t1, t2],
                        "description": "CRITICAL: Armed assault risk detected between individuals"
                    })
                elif reaching:
                    threats.append({
                        "type": "PHYSICAL_ASSAULT_RISK",
                        "tier": 2,
                        "track_ids": [t1, t2],
                        "description": "HIGH: Physical assault / fight risk detected"
                    })

        # Deduplicate
        unique = {}
        for t in threats:
            key = (t["type"], tuple(sorted(t["track_ids"])))
            unique[key] = t
            
        return list(unique.values())
