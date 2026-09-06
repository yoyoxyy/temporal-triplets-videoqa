import os
import re
import torch
import csv
import json
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForVision2Seq

# Qwen2.5-VL 模型路径（你提前下载好的本地路径）
model_path = "/root/autodl-tmp/Qwen2.5-VL-7B-Instruct"

# 检查路径是否存在
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model directory not found: {model_path}")


# 加载模型和处理器
try:
    model = AutoModelForVision2Seq.from_pretrained(
        model_path, torch_dtype="auto", device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path, use_fast=True)  # or use_fast=True
except Exception as e:
    raise RuntimeError(f"Failed to load model or processor: {e}")

# 加载三元组 JSON
with open("triplets_image.json", "r") as json_file:
    video_triplets_dict = json.load(json_file)

# 加载问题数据
questions = []
with open('test_qa.csv', 'r') as file:
    reader = csv.DictReader(file)
    for row in reader:
        questions.append(row)
    
# 加载每个视频的对象概括
with open("video_object.json", "r", encoding="utf-8") as f:
    object_info_list = json.load(f)
video_object_map = {
    item["video_id"]: item.get("主体分析", "") for item in object_info_list
}

# 开始推理
results = []
correct_count = 0
total_count = 0

for question in tqdm(questions, desc="Processing Questions"):
    video_name = os.path.splitext(question['video_id'])[0]
    correct_answer = question['answer']

    raw_triples = video_triplets_dict.get(video_name, [])
    if not raw_triples:
        continue
    object_summary = video_object_map.get(video_name, "")
    question_text = question['question']

    prompt = f"""You are given a list of temporal knowledge triples extracted from a video. Each triple is in the format (subject, predicate, object); [t1, t2], [t3, t4], ... indicating the time spans (in frame indices,There are a total of 8 frames.) during which the event occurs.Think about what the desired answer to the question is.Considering the temporal order and content of these triples to answer the question with the most likely word.
{{
"Description of the main object of the video":{object_summary},
"Temporal Knowledge Triples":{raw_triples},
Question: {question_text}}} 
Answer in just one word.
Output your final answer as: Answer: [answer]"""

    try:
        inputs = processor(text=prompt, return_tensors="pt").to("cuda")
        generated_ids = model.generate(**inputs, max_new_tokens=256)

        # 只保留生成部分：去除 prompt 部分的 token
        generated_ids_trimmed = [
            output[len(input_ids):]
            for input_ids, output in zip(inputs.input_ids, generated_ids)
        ]

        # 解码模型真正生成的回答
        output_texts = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)
        predicted_answer = output_texts[0].strip()

        # 取最后一行非空行作为最终回答
        # 使用正则表达式提取单词
        match = re.search(r'Answer[:：]\s*(?:\[)?([^\]\n]+)(?:\])?', predicted_answer)
        numeric_predicted_answer = match.group(1) if match else None
        results.append({
            'video': question['video_id'],
            'question': question['question'],
            'predicted': numeric_predicted_answer,
            'answer': correct_answer,
            'llm': predicted_answer,
            'object_summary':object_summary
        })
    except Exception as e:
        print(f"Failed to process question {question.get('qid', 'unknown')}: {e}")

with open('predicted.csv', mode='w', newline='') as file:
    fieldnames = ['video', 'question', 'predicted', 'answer','llm','object_summary']
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)


