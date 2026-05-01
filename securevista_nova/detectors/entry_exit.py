import cv2

from modules.line_counter import LineCounter


class EntryExitCounter:
    def __init__(self, width, height):
        line_y = height // 2
        self.counter = LineCounter((100, line_y), (width - 100, line_y))

    def process(self, frame, tracks):
        self.counter.update(tracks)
        cv2.line(frame, self.counter.line_start, self.counter.line_end, (255, 255, 0), 2)
        cv2.putText(
            frame,
            f"Entry {self.counter.entry_count} | Exit {self.counter.exit_count}",
            (16, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )
        return {
            "frame": frame,
            "entry_count": self.counter.entry_count,
            "exit_count": self.counter.exit_count,
        }
