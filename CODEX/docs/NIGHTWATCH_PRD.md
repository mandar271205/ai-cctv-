# SecureVista NightWatch PRD

## Goal
Add low-light support to SecureVista without breaking realtime CCTV performance:

- Software night-vision enhancement for normal RGB cameras.
- Moving shadow detection for late-night movement cues.
- Optional IR/thermal person model hook for real infrared cameras or FLIR/LLVIP-trained weights.
- Green night overlay on the camera feed when a frame is dark.

## Important Reality Check
A normal RGB webcam cannot see true infrared or thermal heat signatures. True IR/thermal detection needs IR-capable hardware or a thermal camera. This module supports both:

- RGB-only mode: CLAHE + gamma enhancement + YOLO on enhanced frames.
- True IR mode: set `models.night_person` to a trained IR/thermal YOLO model.

## Research Basis
- Teledyne FLIR provides thermal ADAS datasets for object detection in darkness and difficult weather.
- LLVIP is a visible-infrared paired dataset designed for low-light vision, pedestrian detection, and image fusion.
- OpenCV MOG2 has built-in shadow detection; shadow pixels are marked separately from foreground.

References:
- FLIR thermal ADAS dataset: https://www.flir.com/oem/adas/dataset/
- LLVIP repository: https://github.com/bupt-ai-cz/LLVIP
- LLVIP paper: https://arxiv.org/abs/2108.10831
- OpenCV MOG2 shadow behavior: https://docs.opencv.org/3.4/javadoc/org/opencv/video/BackgroundSubtractorMOG2.html

## Pipeline
1. Read newest CCTV frame.
2. Estimate brightness.
3. If dark, apply CLAHE + gamma enhancement.
4. Run YOLO tracking on enhanced frame.
5. Run MOG2 shadow detector and draw yellow shadow-motion regions.
6. If optional IR model exists, run it and draw green `IR PERSON` boxes.
7. Feed detections into existing loitering, pose, weapon, SOS, and abandoned-object logic.

## Config
```yaml
features:
  night_vision: true
  shadow_detection: true

models:
  night_person: ""

thresholds:
  night_dark_brightness: 82

performance:
  night_interval: 1
```

## Test Plan
- N01: Dim room, person walking: green night overlay appears, person tracking continues.
- N02: Low light with visible moving shadow: yellow `SHADOW MOTION` box appears.
- N03: Bright daylight: night overlay stays off.
- N04: Optional IR model missing: system still runs with RGB enhancement mode.
- N05: All features enabled: no frame backlog; dashboard shows newest frame only.
