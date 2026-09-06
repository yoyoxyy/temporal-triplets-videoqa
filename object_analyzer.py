import os
import json
import torch
from tqdm import tqdm  # 进度条库
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# 设置目录路径
video_dir = r"/root/autodl-tmp/msvd_video"
output_json_path = "video_object.json"

# 加载模型和处理器
model_path = "/root/autodl-tmp/Qwen2.5-VL-7B-Instruct"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path, torch_dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_path)

# 提示词
PROMPTS = {
    "1": "The body of a video refers to the main character, object, or element in the video. Let's say you're a professional video analyst. Based on a given short video, locate the subject of the video and output the subject type of the short video in the following format: {Human subject/Other subject}",
    "1-1": "The short video is human-centered, identify main people who appear, and generate a detailed, hierarchical description of person.Please describe and comprehensively analyze the human subject's gender, hairstyle, clothing, accessories, emotions, and language in detail. Please output in the following format: Object x[distinct unique attribute] {Gender: ; Hairstyle and color:; Clothes:; Fittings:; Sentiment:}.\nObject x[distinct unique attribute], please summarize it with a unique feature",
    "1-2": "The subject of the short video is not a human, please give a detailed description and comprehensive analysis of the subject of the short video. Please output in the following format:Object x {Object Species/Species: ;Color:; }\nObject x {Object Species/Species: ;Color:; }",
    "2": "Describe in one sentence what is in the following picture, including the main object, scene, action, relationship, etc. Retain the object's modifiers or attribute information (such as color, quantity, state, and so on) when descripting.",

}

# 获取所有视频文件
def get_video_files(directory):
    """获取所有 MP4 格式的视频文件"""
    video_files = {}
    for filename in sorted(os.listdir(directory)):  # 确保顺序
        if filename.endswith(".avi"):
            video_id = os.path.splitext(filename)[0]  # 去掉后缀
            video_files[video_id] = os.path.join(directory, filename)
    return video_files

def query_qwen(video_path, prompt):
    """向 Qwen 提交请求，获取生成的文本"""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": f"file://{video_path}",
                    "max_pixels": 256 * 256,
                    "fps": 2,
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]

    # 预处理输入
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    ).to("cuda")

    # 生成结果
    generated_ids = model.generate(**inputs, max_new_tokens=256)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)[0]
    
    return output_text


def process_videos(video_files):
    """对每个视频进行完整的分析"""
    results = []
    total_videos = len(video_files)

    with tqdm(total=total_videos, desc="视频分析进度", unit="video") as pbar:
        for video_id, video_path in video_files.items():
            print(f"\nProcessing video: {video_id}")

            # 1. 识别主体类型
            subject_type = query_qwen(video_path, PROMPTS["1"]).strip()

            if "human subject" in subject_type.lower():
                subject_analysis = query_qwen(video_path, PROMPTS["1-1"])
            else:
                subject_analysis = query_qwen(video_path, PROMPTS["1-2"])

            # 2. 生成对象概括
            summary_prompt = (
                f"For a given host object {subject_analysis}, Please describe the character briefly,and describe the object with one words., e.g. Object1:[Male in dark suit] Object2:[Man in White Shirt]"
            )
            object_summary = query_qwen(video_path, summary_prompt).strip()

            # 3. 生成整体描述
            scene_description = query_qwen(video_path, PROMPTS["2"]).strip()

            # 4. 存储结果
            video_result = {
                "video_id": video_id,
                "描述": scene_description,
                "主体分析": subject_analysis,
                "对象概括": object_summary
            }
            results.append(video_result)

            print(f"Completed {video_id}")

            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=4)

            pbar.update(1)

    return results


if __name__ == "__main__":

    video_files = get_video_files(video_dir)
    analysis_results = process_videos(video_files)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(analysis_results, f, ensure_ascii=False, indent=4)
    print(f"\nAnalysis complete. Results saved to {output_json_path}")
