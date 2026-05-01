from modules.zone_analyzer import ZoneAnalyzer


class HeatmapEngine:
    def __init__(self, width, height):
        self.zone_analyzer = ZoneAnalyzer(width, height)

    def process(self, frame, tracks, draw=True):
        zones = self.zone_analyzer.update_zones(tracks)
        if draw:
            frame = self.zone_analyzer.get_heatmap_overlay(frame)
        return {"frame": frame, "zones": zones, "zone_counts": dict(self.zone_analyzer.zone_counts)}
