import gradio as gr
import os
from PIL import Image
from transformers import pipeline

# 1. モデルのロード（Quick, Draw!で学習された軽量なモデル例）
classifier = pipeline("image-classification", model="kmewhort/beit-sketch-classifier")

def recognize_sketch(sketch_dict):
    if sketch_dict is None or "composite" not in sketch_dict:
        return "絵を描いてください"
    
    # 画像データを取り出し、PILに変換
    img = Image.fromarray(sketch_dict["composite"].astype('uint8'))
    
    # 2. 推論実行
    results = classifier(img)
    
    # 3. 結果の抽出（最も確信度が高いもの）
    top_result = results[0]['label']
    score = results[0]['score']
    
    return f"AIの判定: {top_result} (確信度: {score:.2f})"

with gr.Blocks() as demo:
    #gr.Markdown("### 絵しりとり：認識ステップ")
    sketchpad = gr.Sketchpad(
        height=400,width=400,
        brush=gr.Brush(default_size = 10,default_color="#000000"),
        label="絵を描いてね", type="numpy"
        )
    btn = gr.Button("判定する")
    output = gr.Textbox(label="AIの回答")
    
    btn.click(fn=recognize_sketch, inputs=sketchpad, outputs=output)

demo.launch(inbrowser=True)