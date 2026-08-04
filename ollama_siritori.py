import gradio as gr
import os
import torch
from PIL import Image
from transformers import pipeline
import ollama
from diffusers import StableDiffusionPipeline

print("1/3: スケッチ分類モデルをロード中...")
# これまでに成功したスケッチ分類モデル
sketch_classifier = pipeline("image-classification", model="kmewhort/beit-sketch-classifier")

print("2/3: 画像生成モデル（Stable Diffusion）をロード中...")
# 軽量かつ動作しやすいStable Diffusion v1.5（またはv2）をロード
# 初回はモデルのダウンロードに少し時間がかかります
sd_model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(
    sd_model_id, 
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
if torch.cuda.is_available():
    pipe = pipe.to("cuda")

# ゲームの状態管理（最初のお題）
game_state = {
    "previous_word": "あぷり",
    "previous_english_word": "application"
}

# 保存先フォルダ
os.makedirs("generated_images", exist_ok=True)

def play_local_shiritori(sketch_dict):
    global game_state
    
    if sketch_dict is None or "composite" not in sketch_dict:
        return "絵を描いてください！", game_state["previous_word"], None
    
    # 1. ユーザーが描いた絵をPIL画像に変換
    img = Image.fromarray(sketch_dict["composite"].astype('uint8'))
    
    # 2. スケッチ分類モデルで英語の単語に変換
    classification_results = sketch_classifier(img)
    user_eng_label = classification_results[0]['label']
    
    # 3. Ollamaに渡してしりとり判定と次の言葉（英語プロンプト含む）を考えてもらう
    prev_word = game_state["previous_word"]
    
    ollama_prompt = f"""
    あなたは完全ローカルで動く絵しりとりゲームの審判兼対戦相手です。
    前回の言葉（日本語）: 「{prev_word}」
    ユーザーが描いた絵の認識結果（英語）: 「{user_eng_label}」
    
    以下の手順で処理し、指定のフォーマットで出力してください。
    1. ユーザーの英語ラベルを自然な日本語の名詞に翻訳してください。
    2. 前回の言葉の最後の文字から、ユーザーの日本語の最初の文字が始まっているか、また「ん」で終わっていないか判定してください。
    3. 判定がOKの場合、次にStable Diffusionで画像生成するための「英語の単語（例: cat, car, house等）」を1つ考えてください。
    
    出力フォーマット（必ずこの形式で書いてください）：
    判定: [OK または NG]
    ユーザーの言葉: [日本語の翻訳]
    AIのメッセージ: [審判としてのコメントや次の指示]
    次の英語単語: [画像生成用の英単語1つだけ]
    """
    
    try:
        response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': ollama_prompt}])
        ollama_reply = response['message']['content']
        
        # Ollamaの返答から「次の英語単語」を簡易的に抽出する処理
        next_eng_word = "applicaiton" # デフォルト
        for line in ollama_reply.split('\n'):
            if "次の英語単語:" in line:
                next_eng_word = line.replace("次の英語単語:", "").strip()
                # 記号などを軽く掃除
                next_eng_word = next_eng_word.replace("「", "").replace("」", "").strip()
        
        # 4. Stable Diffusionで次の絵を生成
        print(f"Stable Diffusionで画像生成中: {next_eng_word} ...")
        # クオリティを上げるためのプロンプト調整
        prompt = f"a cute sketch of {next_eng_word}, white background, simple line art"
        generated_image = pipe(prompt, num_inference_steps=25).images[0]
        
        # 画像を保存
        save_path = f"generated_images/next_{next_eng_word}.png"
        generated_image.save(save_path)
        
        # 状態を更新（簡易的に次の単語を英語から日本語にマッピングするか、Ollamaの結果を反映）
        game_state["previous_word"] = next_eng_word  # 実運用では日本語に直すとよりスムーズです
        
        return ollama_reply, game_state["previous_word"], generated_image
        
    except Exception as e:
        return f"エラーが発生しました: {e}", prev_word, None

# --- Gradio UIの構築 ---
with gr.Blocks() as demo:
    gr.Markdown("# 🎨 完全ローカル型・絵しりとりシステム")
    gr.Markdown("（分類モデル ＋ Ollama ＋ Stable Diffusion）")
    
    with gr.Row():
        with gr.Column():
            sketchpad = gr.Sketchpad(
                label="ここに絵を描いてね", type="numpy",
                brush=gr.Brush(default_size = 10,default_color="#000000")
                )
            submit_btn = gr.Button("判定・次の絵を生成する", variant="primary")
        
        with gr.Column():
            current_target = gr.Textbox(label="現在のお題のキーワード", value=game_state["previous_word"])
            output_box = gr.Textbox(label="Ollama（審判）からの判定結果", lines=6)
            ai_image_output = gr.Image(label="AIが描いた次の絵（Stable Diffusion）")
    
    submit_btn.click(
        fn=play_local_shiritori, 
        inputs=sketchpad, 
        outputs=[output_box, current_target, ai_image_output]
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)