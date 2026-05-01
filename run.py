import argparse
import os
import cv2
from colorfusion import ColorFusionXL

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--fps", default="original")
parser.add_argument("--preset", default="pal")
parser.add_argument("--ref", default=None)
args = parser.parse_args()

model = ColorFusionXL(
    device="cuda",
    precision="fp16",
    preset=args.preset,
    reference=args.ref
)

cap = cv2.VideoCapture(args.input)
fps = cap.get(cv2.CAP_PROP_FPS)
if args.fps != "original":
    fps = float(args.fps)

frames = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)

colored = model.colorize_video(frames)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(args.output, fourcc, fps, (colored[0].shape[1], colored[0].shape[0]))

for f in colored:
    out.write(f)

out.release()
cap.release()
