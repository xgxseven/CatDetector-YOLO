from ultralytics import YOLO
import cv2
import os


class CatDetector:
    def __init__(self, model_path):
        """初始化猫检测器"""
        self.model = YOLO(model_path)
        print(f"模型加载成功: {model_path}")

    def detect_image(self, image_path, save_dir=r'val_cat_result\detection_results', conf=0.5):
        """检测单张图片"""
        if not os.path.exists(image_path):
            print(f"错误: 图片文件不存在 - {image_path}")
            return

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        print(f"开始检测图片: {image_path}")

        # 进行检测
        results = self.model(image_path, conf=conf)

        # 显示和保存结果
        for i, result in enumerate(results):
            # 显示图片
            result.show()

            # 生成输出文件名
            base_name = os.path.basename(image_path)
            name_without_ext = os.path.splitext(base_name)[0]
            output_path = os.path.join(save_dir, f'detected_{name_without_ext}.jpg')

            # 保存结果图片
            result.save(filename=output_path)
            print(f"结果已保存到: {output_path}")

            # 打印检测信息
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                print(f"检测到 {len(boxes)} 只猫")
                for j, box in enumerate(boxes):
                    confidence = box.conf.item()
                    class_id = int(box.cls.item())
                    class_name = self.model.names[class_id]
                    print(f"目标 {j + 1}: {class_name}, 置信度 {confidence:.3f}")
            else:
                print("未检测到猫")

    def detect_video(self, video_path=0, save_path=r'val_cat_result\output_video.mp4', conf=0.5):
        """检测视频或摄像头"""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"错误: 无法打开视频源 {video_path}")
            return

        # 获取视频属性
        if video_path != 0:
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
            print(f"开始处理视频: {video_path}")
        else:
            print("启动摄像头检测...")

        print("开始检测，按 'q' 键退出...")

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                print("视频结束或读取失败")
                break

            # 进行检测
            results = self.model(frame, conf=conf)

            # 获取带标注的帧
            annotated_frame = results[0].plot()

            # 显示结果
            cv2.imshow('Cat Detection', annotated_frame)

            # 保存视频（如果是视频文件）
            if video_path != 0:
                out.write(annotated_frame)

            frame_count += 1
            if frame_count % 30 == 0:  # 每30帧打印一次进度
                print(f"已处理 {frame_count} 帧")

            # 按q退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("用户中断检测")
                break

        cap.release()
        if video_path != 0:
            out.release()
            print(f"视频已保存: {save_path}")
        cv2.destroyAllWindows()
        print(f"总共处理 {frame_count} 帧")

    def detect_folder(self, folder_path, save_dir=r'val_cat_result\batch_results', conf=0.5):
        """批量检测文件夹中的所有图片"""
        if not os.path.exists(folder_path):
            print(f"错误: 文件夹不存在 - {folder_path}")
            return

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        # 支持的图片格式
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

        image_files = [f for f in os.listdir(folder_path)
                       if any(f.lower().endswith(ext) for ext in image_extensions)]

        if not image_files:
            print(f"在文件夹 {folder_path} 中未找到图片文件")
            return

        print(f"找到 {len(image_files)} 张图片，开始批量检测...")

        success_count = 0
        for filename in image_files:
            image_path = os.path.join(folder_path, filename)
            print(f"处理: {filename}")

            try:
                # 进行检测
                results = self.model(image_path, conf=conf)

                # 保存结果
                for result in results:
                    output_path = os.path.join(save_dir, f'detected_{filename}')
                    result.save(filename=output_path)
                    success_count += 1

                    # 打印检测信息
                    boxes = result.boxes
                    if boxes is not None and len(boxes) > 0:
                        print(f"  检测到 {len(boxes)} 只猫")
                    else:
                        print("  未检测到猫")

            except Exception as e:
                print(f"处理 {filename} 时出错: {e}")

        print(f"批量检测完成！成功处理 {success_count}/{len(image_files)} 张图片")
        print(f"结果保存在: {save_dir}")


def main():
    """主函数 - 提供交互式选择"""
    # 初始化检测器
    model_path = 'D:/ultralytics-main/runs/detect/train14/weights/best.pt'

    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在 - {model_path}")
        print("请检查模型路径是否正确")
        return

    detector = CatDetector(model_path)

    while True:
        print("\n" + "=" * 50)
        print("猫检测系统")
        print("=" * 50)
        print("1. 检测单张图片")
        print("2. 批量检测文件夹")
        print("3. 摄像头实时检测")
        print("4. 检测视频文件")
        print("5. 退出")

        choice = input("请选择功能 (1-5): ").strip()

        if choice == '1':
            image_path = input("请输入图片路径: ").strip()
            conf = input("请输入置信度阈值 (默认: 0.5): ").strip()
            if not conf:
                conf = 0.5
            else:
                conf = float(conf)
            detector.detect_image(image_path, conf=conf)

        elif choice == '2':
            folder_path = input("请输入图片文件夹路径: ").strip()
            conf = input("请输入置信度阈值 (默认: 0.5): ").strip()
            if not conf:
                conf = 0.5
            else:
                conf = float(conf)
            detector.detect_folder(folder_path, conf=conf)

        elif choice == '3':
            print("启动摄像头检测...")
            detector.detect_video(0)  # 0表示默认摄像头

        elif choice == '4':
            video_path = input("请输入视频文件路径: ").strip()
            save_path = input("请输入输出视频路径 (默认: val_cat_result/output_video): ").strip()
            if not save_path:
                save_path = r'val_cat_result\output_video'
            conf = input("请输入置信度阈值 (默认: 0.5): ").strip()
            if not conf:
                conf = 0.5
            else:
                conf = float(conf)
            detector.detect_video(video_path, save_path, conf)

        elif choice == '5':
            print("退出系统")
            break

        else:
            print("无效选择，请重新输入")


# 使用示例
if __name__ == "__main__":
    # 直接运行主函数（交互式）
    main()

    # 或者直接调用特定功能（取消注释使用）
    # detector = CatDetector('D:/ultralytics-main/runs/detect/train14/weights/best.pt')
    # detector.detect_image('test_cat.jpg')  # 替换为您的测试图片路径