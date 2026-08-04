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
    You are a strict referee and player of a Japanese shiritori drawing game. 
    Evaluate the user's input based on the rules below and output the result in Japanese.

    [Game Status]
    - Previous word (Japanese in hiragana): "{prev_word}"
    - User's drawing recognition result (English): "{user_eng_label}"

    [Rules]
    1. Translate the English word "{user_eng_label}" into Japanese, and convert it entirely into **hiragana** (ひらがな).
    2. Check if the first character of the translated hiragana word matches the last character of the previous word ("{prev_word}").
    3. Check if the translated hiragana word ends with the character "ん" (n).
    4. If all rules are satisfied, judge as "OK". Think of the NEXT word for the shiritori game in Japanese (**strictly in hiragana**, starting with the last character of the user's word). 
    5. **CRITICAL RULE FOR THE NEXT WORD**: You MUST NOT choose a word that ends with the Japanese character "ん" (n). The next word must end with any character other than "ん". Also provide its English translation for image generation.
    6. If rules are violated or the user's word ends with "ん", judge as "NG".

    [Output Format - STRICTLY FOLLOW THIS IN JAPANESE]
    判定: [OK または NG]
    ユーザーの言葉: [ひらがなに変換した単語]
    AIのメッセージ: [判定の理由や、次の指示などのコメントを日本語で]
    次の日本語単語: [次のしりとり用のお題。必ずひらがなで1つ。絶対に「ん」で終わらないこと]
    次の英語単語: [Stable Diffusion用の英単語を1つだけ。例: lion]
    """
    
    #ollamaに設定するモデル
    try:
        response = ollama.chat(model='gemma4', messages=[{'role': 'user', 'content': ollama_prompt}])
        ollama_reply = response['message']['content']
        
        # Ollamaの返答から「次の英語単語」を簡易的に抽出する処理
        next_jp_word = prev_word # デフォルト（失敗時用）
        next_eng_word = "applicaiton" # デフォルト
        for line in ollama_reply.split('\n'):
            if "次の日本語単語:" in line:
                next_jp_word = line.replace("次の日本語単語:", "").strip()
                next_jp_word = next_jp_word.replace("「", "").replace("」", "").strip()
            elif "次の英語単語:" in line:
                next_eng_word = line.replace("次の英語単語:", "").strip()
                next_eng_word = next_eng_word.replace("「", "").replace("」", "").strip()

        # 4. Stable Diffusionで次の絵を生成
        print(f"Stable Diffusionで画像生成中: {next_eng_word} ...")
        # クオリティを上げるためのプロンプト調整
        prompt = f"a cute sketch of {next_eng_word}, white background, simple line art"
        generated_image = pipe(prompt, num_inference_steps=25).images[0]
        
        # 画像を保存
        save_path = f"generated_images/next_{next_eng_word}.png"
        generated_image.save(save_path)

        # 5. 次回の判定のために「日本語の言葉」をゲームの状態に保存する
        game_state["previous_word"] = next_jp_word
        
        return ollama_reply, game_state["previous_word"], generated_image
        
    except Exception as e:
        return f"エラーが発生しました: {e}", prev_word, None

# --- Gradio UIの構築 ---
with gr.Blocks() as demo:
    gr.Markdown("# 絵しりとりシステム")
    #gr.Markdown("（分類モデル ＋ Ollama ＋ Stable Diffusion）")
    
    with gr.Row():
        with gr.Column():
            sketchpad = gr.Sketchpad(
                brush=gr.Brush(default_size = 10,default_color="#000000"),
                label="ここに絵を描いてね", type="numpy"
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