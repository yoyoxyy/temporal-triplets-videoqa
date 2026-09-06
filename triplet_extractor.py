# -*- coding: utf-8 -*-
import os
import json
import torch
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor,AutoTokenizer,AutoModel
from qwen_vl_utils import process_vision_info
import torch.nn.functional as F
import re
# =================== 配置 ===================
frames_root = "/root/autodl-tmp/msvd_frame"
output_json_path = "triplets_image.json"
failed_log_path = "failed_frames.txt"

model_path = "/root/autodl-tmp/Qwen2.5-VL-7B-Instruct"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path, torch_dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_path)


# 加载每个视频的对象概括
with open("video_object.json", "r", encoding="utf-8") as f:
    object_info_list = json.load(f)
video_object_map = {
    item["video_id"]: item.get("对象概括", "") for item in object_info_list
}

# ==== 加载 BGE-M3 模型 ====
bge_model_path = "/root/autodl-tmp/bge-m3"
bge_tokenizer = AutoTokenizer.from_pretrained(bge_model_path)
bge_model = AutoModel.from_pretrained(bge_model_path).eval().cuda()

def extract_frame_number(fname):
    """从文件名中提取 frame 编号（如 10001787725_frame_13.jpg → 13）"""
    match = re.search(r'_frame_(\d+)\.jpg', fname)
    return int(match.group(1)) if match else -1


def get_all_frame_paths(root_dir):
    """
    遍历 root_dir 下每个视频文件夹，按帧编号升序返回所有帧路径。
    输出格式：{video_id/frame_filename: full_path}
    """
    frame_files = {}

    for video_id in sorted(os.listdir(root_dir)):
        video_dir = os.path.join(root_dir, video_id)
        if not os.path.isdir(video_dir):
            continue
        # 获取所有帧图像文件并按编号排序
        frames = [
            fname for fname in os.listdir(video_dir)
            if fname.endswith(".jpg")
        ]
        frames.sort(key=extract_frame_number)

        for fname in frames:
            key = f"{video_id}/{fname}"
            full_path = os.path.join(video_dir, fname)
            frame_files[key] = full_path

    return frame_files
# 获取语义 embedding
def get_bge_embedding(text):
    inputs = bge_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = bge_model(**inputs.to("cuda"))
        emb = outputs.last_hidden_state[:, 0]  # 取 CLS 向量
    return emb
def is_semantically_similar(desc1, desc2, threshold=0.9):
    emb1 = get_bge_embedding(desc1)
    emb2 = get_bge_embedding(desc2)
    sim = F.cosine_similarity(emb1, emb2).item()
    return sim >= threshold, sim

# =================== PROMPTS ===================
PROMPTS = {
    # Step 1: 图像描述
    "frame_description": 
    """Describe the image in a few sentences,focusing on the main objects and their actions,quantities,scene, spatial or contact relationship,Positional relationship,direction of movement(Move towards the camera, move to the left, etc.), cause etc. Use neutral language to state what is visible, such as "A man is standing on a rock, looking at a woman." Avoid any irrelevant details or complex explanations.Provide only the observable details.Please describe it with the object provided. Let's take an example to understand how to use the object description: Object1: [Male in orange shirt] is playing the piano.""",

    # Step 2: 三元组提取
    "triplet_extraction": 
    """You're an expert at extracting structured knowledge from video descriptions. From the given sentence, the task is to extract meaningful triplets formed as <subject, predicate, object>. Note that the subject must be the concrete entity, and the object is the entity or noun that is affected by the action or is receiving the action. The predicate is a verb or adjective without auxiliary verb, and is represented without the tense (e.g., are, being). 
Rules:
- Use the format: (subject, predicate, object)
- Include spatial relations (e.g., behind, inside)
- Include interaction between objects and background (e.g., Person looks at polar bear through glass)
- Normalize object references where possible
- Avoid duplicate or vague triplets
Description:
{description}

Output:"""
}


def query_qwen_image(image_path, prompt):
    messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": f"file://{image_path}",
                "resized_height": 896,
                "resized_width": 504
            },
            {"type": "text", "text": prompt},
        ],
    }
]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    inputs = processor(
        text=[text], images=image_inputs, videos=None,
        padding=True, return_tensors="pt", **video_kwargs
    ).to("cuda")
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=256)
    out_ids_trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
    output = processor.batch_decode(out_ids_trimmed, skip_special_tokens=True)[0]
    return output.strip()

def query_qwen_from_text(prompt):
    messages = [{"role": "user", "content": prompt}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors="pt").to("cuda")
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=256)
    out_ids_trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
    output = processor.batch_decode(out_ids_trimmed, skip_special_tokens=True)[0]
    return output.strip()

# =================== 主流程 ===================
def process_frames(frame_paths):
    results = {}
    frame_analysis = {} 
    previous_description = None
    previous_frame_key = None
    similarity_threshold = 0.9

    # ====== 主循环 ======
    with open(failed_log_path, "w") as fail_log:
        with tqdm(total=len(frame_paths), desc="Extracting Triplets", unit="frame") as pbar:
            for frame_key, image_path in frame_paths.items():
                try:
                    video_id = frame_key.split("/")[0]
                    frame_name = frame_key.split("/")[1]
                    object_summary = video_object_map.get(video_id, "")

                    # 构造描述 prompt
                    prompt = (
                        f"The main objects in this video are:\n{object_summary}\n\n"
                        + PROMPTS["frame_description"]
                    )
                    if previous_frame_key is not None:
                        previous_video_id = previous_frame_key.split("/")[0]
                        if video_id != previous_video_id:
                            previous_description = None
                            previous_frame_key = None
                    # Step 1: 生成描述
                    description = query_qwen_image(image_path, prompt)

                    # Step 2: 判断是否为重复语义帧
                    analysis_entry = {
                        "skipped": False,
                        "reason": None,
                        "similarity": None,
                        "referenced_frame": None
                    }

                    need_extract_triplet = False
                    if previous_description is None:
                        need_extract_triplet = True
                        analysis_entry["reason"] = "first_frame"
                    else:
                        is_same, sim = is_semantically_similar(description, previous_description, similarity_threshold)
                        analysis_entry["similarity"] = sim
                        if not is_same:
                            need_extract_triplet = True
                            analysis_entry["reason"] = "different_enough"
                        else:
                            analysis_entry["skipped"] = True
                            analysis_entry["reason"] = "similar_to_previous"
                            analysis_entry["referenced_frame"] = previous_frame_key

                    if need_extract_triplet:
                        # Step 3: 提取三元组
                        triplet_prompt = PROMPTS["triplet_extraction"].replace("{description}", description)
                        triplets = query_qwen_from_text(triplet_prompt)

                        # Step 4: 存储三元组结果
                        if video_id not in results:
                            results[video_id] = []

                        results[video_id].append({
                            "frame": frame_name,
                            "description": description,
                            "triplets": triplets
                        })

                        # 更新参考帧
                        previous_description = description
                        previous_frame_key = frame_key

                    # 记录每帧分析信息
                    frame_analysis[frame_key] = analysis_entry

                except Exception as e:
                    print(f"Failed on {frame_key}: {e}")
                    fail_log.write(f"{frame_key}\n")
                with open("frame_analysis_log.json", "w", encoding="utf-8") as f:
                    json.dump(frame_analysis, f, ensure_ascii=False, indent=2)
                pbar.update(1)

    return results

if __name__ == "__main__":

    frame_paths = get_all_frame_paths(frames_root)
    results = process_frames(frame_paths)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nAll done! Saved to {output_json_path}")



    
