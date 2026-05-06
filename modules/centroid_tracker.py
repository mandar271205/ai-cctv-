import numpy as np
from scipy.spatial import distance as dist
from scipy.optimize import linear_sum_assignment
from collections import OrderedDict, defaultdict, deque
from datetime import datetime

class CentroidTracker:
    """Enhanced centroid tracker with stable dark-scene IDs and re-identification."""
    
    def __init__(self, max_disappeared=80, max_distance=120):
        # Re-ID buffer: recently deregistered objects for re-matching
        self._reid_buffer: list[dict] = []   # [{id, centroid, bbox, frames_lost}]
        self._reid_max_frames = 30           # frames to keep in re-ID buffer
        self._reid_max_dist   = 150          # max px distance to re-ID
        self.next_object_id = 0
        self.objects = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.object_bboxes = OrderedDict()  # Store bounding boxes
        self.object_positions_history = defaultdict(lambda: deque(maxlen=20))
        self.last_seen = OrderedDict()
        
    def register(self, centroid, bbox, reuse_id=None):
        """Register new object with centroid and bounding box. Optionally reuse a re-ID."""
        oid = reuse_id if reuse_id is not None else self.next_object_id
        self.objects[oid] = centroid
        self.object_bboxes[oid] = bbox
        self.disappeared[oid] = 0
        self.last_seen[oid] = datetime.now()
        self.object_positions_history[oid].append(centroid)
        if reuse_id is None:
            self.next_object_id += 1
        
    def deregister(self, object_id):
        """Remove object from tracking — save to re-ID buffer before deletion."""
        # Save to re-ID buffer so it can be reclaimed if person reappears
        if object_id in self.objects:
            self._reid_buffer.append({
                "id":         object_id,
                "centroid":   np.array(self.objects[object_id]),
                "bbox":       self.object_bboxes.get(object_id, [0,0,0,0]),
                "frames_lost": 0,
            })

        if object_id in self.objects:
            del self.objects[object_id]
        if object_id in self.object_bboxes:
            del self.object_bboxes[object_id]
        if object_id in self.disappeared:
            del self.disappeared[object_id]
        if object_id in self.last_seen:
            del self.last_seen[object_id]
        if object_id in self.object_positions_history:
            del self.object_positions_history[object_id]

        # Age + expire re-ID buffer
        self._reid_buffer = [
            e for e in self._reid_buffer
            if e["id"] != object_id or e["frames_lost"] < self._reid_max_frames
        ]
        for e in self._reid_buffer:
            e["frames_lost"] += 1
        self._reid_buffer = [e for e in self._reid_buffer if e["frames_lost"] <= self._reid_max_frames]
            
    def _try_reid(self, centroid, bbox):
        """Try to match a new detection against the re-ID buffer."""
        best    = None
        best_d  = self._reid_max_dist
        for entry in self._reid_buffer:
            d = float(np.linalg.norm(np.array(centroid) - entry["centroid"]))
            if d < best_d:
                best_d = d
                best   = entry
        if best is not None:
            self._reid_buffer.remove(best)
            return best["id"]
        return None

    def _predict_centroid(self, object_id):
        """Linear prediction of centroid position from history (helps in dark scenes)."""
        history = list(self.object_positions_history.get(object_id, []))
        if len(history) < 3:
            return np.array(self.objects[object_id])
        pts = np.array([h.tolist() if hasattr(h, 'tolist') else list(h) for h in history[-5:]])
        delta = pts[-1] - pts[-2]
        return pts[-1] + delta   # simple linear extrapolation

    def update(self, detections_data):
        """Update tracker with detection data (list of [x1, y1, x2, y2])"""
        if len(detections_data) == 0:
            # Mark all objects as disappeared
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.get_objects_with_info()
            
        # Convert detections to centroids
        input_centroids = []
        input_bboxes = []
        
        for detection in detections_data:
            x1, y1, x2, y2 = detection
            cx = int((x1 + x2) / 2.0)
            cy = int((y1 + y2) / 2.0)
            input_centroids.append([cx, cy])
            input_bboxes.append([x1, y1, x2, y2])
            
        input_centroids = np.array(input_centroids)
        
        if len(self.objects) == 0:
            # Register all detections as new objects
            for i in range(len(input_centroids)):
                self.register(input_centroids[i], input_bboxes[i])
        else:
            # Match existing objects with new detections
            object_centroids = np.array(list(self.objects.values()))
            D = dist.cdist(object_centroids, input_centroids)
            
            # Find minimum distance matches using Hungarian algorithm
            rows, cols = linear_sum_assignment(D)
            
            used_row_indexes = set()
            used_col_indexes = set()
            
            # Update matched objects
            for (row, col) in zip(rows, cols):
                if row >= len(self.objects) or col >= len(input_centroids):
                    continue
                    
                if D[row, col] > self.max_distance:
                    continue
                
                # Get object ID safely
                object_ids_list = list(self.objects.keys())
                if row < len(object_ids_list):
                    object_id = object_ids_list[row]
                    self.objects[object_id] = input_centroids[col]
                    self.object_bboxes[object_id] = input_bboxes[col]
                    self.disappeared[object_id] = 0
                    self.last_seen[object_id] = datetime.now()
                    self.object_positions_history[object_id].append(input_centroids[col])
                    
                    used_row_indexes.add(row)
                    used_col_indexes.add(col)
                
            # Handle unmatched objects and detections
            unused_row_indexes = set(range(0, D.shape[0])).difference(used_row_indexes)
            unused_col_indexes = set(range(0, D.shape[1])).difference(used_col_indexes)
            
            # Mark unmatched objects as disappeared
            if D.shape[0] >= D.shape[1]:
                for row in unused_row_indexes:
                    if row < len(list(self.objects.keys())):
                        object_id = list(self.objects.keys())[row]
                        self.disappeared[object_id] += 1
                        if self.disappeared[object_id] > self.max_disappeared:
                            self.deregister(object_id)
            else:
                # Try re-ID first, then register new
                for col in unused_col_indexes:
                    reuse_id = self._try_reid(input_centroids[col], input_bboxes[col])
                    self.register(input_centroids[col], input_bboxes[col], reuse_id=reuse_id)

        # Tick up re-ID buffer aging
        for e in self._reid_buffer:
            e["frames_lost"] += 1
        self._reid_buffer = [e for e in self._reid_buffer if e["frames_lost"] <= self._reid_max_frames]

        return self.get_objects_with_info()
    
    def get_objects_with_info(self):
        """Return objects with additional tracking information (JSON serializable)"""
        objects_info = {}
        for object_id, centroid in self.objects.items():
            # Convert numpy arrays to lists for JSON serialization
            positions_history = [pos.tolist() if hasattr(pos, 'tolist') else list(pos)
                               for pos in self.object_positions_history[object_id]]
            centroid_list = centroid.tolist() if hasattr(centroid, 'tolist') else list(centroid)

            objects_info[str(object_id)] = {
                'centroid':          centroid_list,
                'bbox':              self.object_bboxes[object_id],
                'last_seen':         self.last_seen[object_id].isoformat(),
                'positions_history': positions_history,
                'is_stationary':     self.is_object_stationary(object_id),
                'is_in_shadow':      False,   # set externally by NightWatch if needed
                'id':                object_id
            }
        return objects_info
    
    def is_object_stationary(self, object_id, threshold=30):
        """Check if object has been stationary"""
        if object_id not in self.object_positions_history:
            return False
        positions = list(self.object_positions_history[object_id])
        if len(positions) < 8:
            return False
        
        # Calculate movement variance
        positions = np.array(positions)
        variance = np.var(positions, axis=0)
        return np.all(variance < threshold)
