# SecureVista NOVA NightWatch

NightWatch is the low-light and shadow-motion stage in the unified NOVA frame
pipeline.

## Responsibilities

- Detect low-light frames using the configured brightness threshold.
- Apply CLAHE-based IR enhancement when night mode is active.
- Run MOG2 shadow/motion detection on the same frame.
- Emit Tier 4 `NIGHT_MODE` events and Tier 3 `SHADOW_MOTION` alerts through the
  shared alert bus.

## Config

See the root `config.yaml`:

- `features.night_vision`
- `features.shadow_motion`
- `thresholds.night_brightness`
- `thresholds.shadow_min_area`
