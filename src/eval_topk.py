"""Run the same ranking evaluation as section 2 of eval_feedback.py."""
import train_road as tr
from eval_feedback import DEVICE, part2


if __name__ == "__main__":
    part2(tr.load_split(tr.VAL_SPLIT, DEVICE), tr.load_split(tr.TEST_SPLIT, DEVICE))
