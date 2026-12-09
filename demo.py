"""
跨平台推理示例
==============
不依赖硬编码绝对路径，可直接在本项目根目录运行。

示例：
    python demo.py --weights runs/detect/train14/weights/best.pt \
                   --source val_cat_image/1.jpg --mode image --conf 0.5

    python demo.py --weights best.pt --source val_cat_image --mode folder
    python demo.py --weights best.pt --source 0 --mode camera
    python demo.py --weights best.pt --source demo.mp4 --mode video
"""

import argparse
from pathlib import Path

from detect_cats import CatDetector


def parse_args():
    parser = argparse.ArgumentParser(description="CatDetector-YOLO 推理示例")
    parser.add_argument("--weights", type=str, required=True,
                        help="模型权重路径，例如 runs/detect/train14/weights/best.pt")
    parser.add_argument("--source", type=str, required=True,
                        help="输入源：图片路径 / 文件夹路径 / 视频路径 / 摄像头索引 0")
    parser.add_argument("--mode", type=str, default="image",
                        choices=["image", "folder", "camera", "video"],
                        help="推理模式，默认 image")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="置信度阈值，默认 0.5")
    parser.add_argument("--save-dir", type=str, default=None,
                        help="结果保存目录（image/folder 模式有效）")
    return parser.parse_args()


def main():
    args = parse_args()

    if not Path(args.weights).exists():
        raise FileNotFoundError(f"权重文件不存在：{args.weights}")

    detector = CatDetector(args.weights)

    if args.mode == "image":
        kwargs = {"conf": args.conf}
        if args.save_dir:
            kwargs["save_dir"] = args.save_dir
        detector.detect_image(args.source, **kwargs)

    elif args.mode == "folder":
        kwargs = {"conf": args.conf}
        if args.save_dir:
            kwargs["save_dir"] = args.save_dir
        detector.detect_folder(args.source, **kwargs)

    elif args.mode == "camera":
        detector.detect_video(0, conf=args.conf)

    elif args.mode == "video":
        save_path = args.save_dir or "val_cat_result/output_video.mp4"
        detector.detect_video(args.source, save_path=save_path, conf=args.conf)


if __name__ == "__main__":
    main()
