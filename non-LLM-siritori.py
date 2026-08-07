import gradio as gr
import os
import random
import torch
from PIL import Image
from transformers import pipeline
from diffusers import StableDiffusionPipeline
from word_lists import word_database
import sys
import threading


print("1/2: スケッチ分類モデルをロード中...")
sketch_classifier = pipeline("image-classification", model="kmewhort/beit-sketch-classifier")


print("2/2: 画像生成モデル（Stable Diffusion）をロード中...")
sd_model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(
    sd_model_id, 
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
if torch.cuda.is_available():
    pipe = pipe.to("cuda")


# 英語ラベルから日本語データベースの項目を引くためのマッピング辞書
eng_to_word_info = {item["eng"]: item for item in word_database}

start_word = [
        item for item in word_database 
        if not item["hira"].endswith("ん") and not item['hira'].endswith("る")
    ]

#INITIAL_WORD = random.choise(start_word)

# ゲームの状態管理（最初のお題）
game_state = {
    "current_word": random.choice(start_word) # 最初のことばをここできめる
}

os.makedirs("generated_images", exist_ok=True)

# ==========================================
# 文字を正規化・調整するヘルパー関数
# ==========================================

def normalize_char(char):
    """
    小文字や伸ばし棒、余計な記号の正規化のみ行う（濁点は消さない）
    """
    # 小文字の変換マップ（っ→つ、ゃ→や 等）
    small_map = {
        'ぁ': 'あ', 'ぃ': 'い', 'ぅ': 'う', 'ぇ': 'え', 'ぉ': 'お',
        'っ': 'つ',
        'ゃ': 'や', 'ゅ': 'ゆ', 'ょ': 'よ',
        'ゎ': 'わ'
    }
    if char in small_map:
        char = small_map[char]
    return char

def get_effective_last_char(word):
    """
    言葉の最後の有効な文字を取得する
    """
    if not word:
        return ""
    
    last_char = word[-1]
    
    # 伸ばし棒「ー」なら1つ前の文字を見る
    if last_char == "ー" and len(word) >= 2:
        last_char = word[-2]
        
    return normalize_char(last_char)

def remove_dakuten(char):
    """ 比較のために一時的に濁点・半濁点を取る関数 """
    dakuten_map = {
        'が': 'か', 'ぎ': 'き', 'ぐ': 'く', 'げ': 'け', 'ご': 'こ',
        'ざ': 'さ', 'じ': 'し', 'ず': 'す', 'ぜ': 'せ', 'ぞ': 'そ',
        'だ': 'た', 'ぢ': 'ち', 'づ': 'つ', 'で': 'て', 'ど': 'と',
        'ば': 'は', 'び': 'ひ', 'ぶ': 'ふ', 'べ': 'へ', 'ぼ': 'ほ',
        'ぱ': 'は', 'ぴ': 'ひ', 'ぷ': 'ふ', 'ぺ': 'へ', 'ぽ': 'ほ'
    }
    return dakuten_map.get(char, char)

def play_shiritori(sketch_dict):
    global game_state
    
    if sketch_dict is None or "composite" not in sketch_dict:
        return "絵を描いてください！", game_state["current_word"]["hira"], None
    
    # 1. ユーザーの絵を分類
    img = Image.fromarray(sketch_dict["composite"].astype('uint8'))
    classification_results = sketch_classifier(img)
    user_eng_label = classification_results[0]['label'].lower()
    print(f"分類モデルの認識結果(英語): {user_eng_label}")
    
    # 2. 認識された英語がデータベースにあるか確認
    if user_eng_label not in eng_to_word_info:
        return f"判定: NG\nAIのメッセージ: 「{user_eng_label}」は辞書に登録されていないか、うまく認識できませんでした。別の絵を描いてみてください！", game_state["current_word"]["hira"], None
    
    user_word_info = eng_to_word_info[user_eng_label]
    user_hira = user_word_info["hira"]
    
    prev_info = game_state["current_word"]
    prev_hira = prev_info["hira"]
    
    # ==========================================
    # 3. Pythonによる厳格なしりとり判定
    # ==========================================
    
    #「ん」で終わっていないか
    if user_hira.endswith("ん"):
        return f"判定: NG\nユーザーの言葉: {user_hira}\nAIのメッセージ: 「ん」で終わる言葉（{user_hira}）なのでゲームオーバーです！別の絵を描いてね。", prev_hira, None

    #るで始まる言葉がないので
    
    if user_hira.endswith("る"):
            return f"判定: NG\nユーザーの言葉: {user_hira}\nAIのメッセージ: 「る」で終わる言葉（{user_hira}）が思いつかないので私の負けです！", prev_hira, None
    
    
    # 前回の最後の文字から始まっているか
    # 前回の有効な最後の文字
    required_char = get_effective_last_char(prev_hira)
    # ユーザーの最初の文字
    user_first_char = normalize_char(user_hira[0])

    #前回の実質的な最後の文字を取得
    # 厳密に一致するか、あるいは「濁点を無視した状態」で一致するかを判定
    is_match = (user_first_char == required_char) or (remove_dakuten(user_first_char) == remove_dakuten(required_char))
    
    if not is_match:
        return f"判定: NG\nユーザーの言葉: {user_hira}\nAIのメッセージ: 前回の最後の文字「{required_char}」から始まっていません！（「{user_first_char}」から始まっています）", prev_hira, None

    
    # ==========================================
    # 4. 判定OK！ 次のお題をデータベースから自動選出
    # ==========================================
    # ユーザーが答えた言葉の最後の文字
    user_last_char = user_hira[-1]
    
    # データベースの中から「次の文字から始まり、かつ『ん』で終わらないもの」を候補としてフィルタリング
    candidates = [
        item for item in word_database 
        if ((item["hira"].startswith(get_effective_last_char(user_last_char)) or item["hira"].startswith(remove_dakuten(get_effective_last_char(user_last_char)))) and not item["hira"].endswith("ん"))
    ]
    
    if not candidates:
        # もしつながる言葉がデータベースになかった場合（あるいはすべて使い切った場合など）
        # ダミーとして適当な言葉を選ぶか、ゲームクリアにする
        next_info = random.choice(start_word)
        ai_msg = f"判定: OK！\nユーザーの言葉: {user_hira}\nAIのメッセージ: もう思いつきません!あなたの勝ちです!"
    else:
        # 候補の中からランダムに1つ選ぶ
        next_info = random.choice(candidates)
        ai_msg = f"判定: OK！\nユーザーの言葉: {user_hira}\nAIのメッセージ: ばっちりつながりました！次は「{next_info['hira']}」です。"
    
    # 状態を更新
    game_state["current_word"] = next_info
    
    # ==========================================
    # 5. Stable Diffusionで次の絵を生成
    # ==========================================
    print(f"Stable Diffusionで画像生成中: {next_info['eng']} ...")
    prompt = f"a cute sketch of {next_info['eng']}, white background, simple line art"
    generated_image = pipe(prompt, num_inference_steps=25).images[0]
    
    save_path = f"generated_images/next_{next_info['eng']}.png"
    generated_image.save(save_path)
    
    return ai_msg, next_info["hira"], generated_image

# お題をリセットする関数
def reset_game():
    global game_state
    game_state["current_word"] = random.choice(start_word)
    msg = "お題をリセットしました！最初からもう一度しりとりをどうぞ。"

    hira_str = str( game_state["current_word"]["hira"])
    return msg, hira_str, None

# 終了ボタンが押されたときの処理
def stop_application():
    print("アプリケーションを終了します...")
    # ブラウザ向けにタブを閉じるスクリプトやメッセージを返しつつ、Pythonのプロセスを強制終了
    os._exit(0)


# --- Gradio UIの構築 ---
with gr.Blocks() as demo:
    gr.Markdown("# 絵しりとり")
    
    with gr.Row():
        with gr.Column():
            sketchpad = gr.Sketchpad(
                brush=gr.Brush(default_size = 10,default_color="#000000"),
                label="ここに絵を描いてね", type="numpy"
                )
            with gr.Row():
                submit_btn = gr.Button("判定・次のお題を生成する", variant="primary")
                reset_btn = gr.Button("お題をリセット", variant="secondary")

            # プログラム終了ボタン
            exit_btn = gr.Button("プログラムを終了する", variant="stop")
        
        with gr.Column():
            current_target = gr.Textbox(label="現在のお題のキーワード（ひらがな）", value=game_state["current_word"]["hira"])
            output_box = gr.Textbox(label="判定結果・AIのメッセージ", lines=6)
            #ai_image_output = gr.Image(label="AIが描いた次の絵（Stable Diffusion）")
            
    
    submit_btn.click(
        fn=play_shiritori, 
        inputs=sketchpad, 
        outputs=[output_box, current_target]#,ai_image_output]
    )

    # お題をリセットするボタン
    reset_btn.click(
        fn=reset_game,
        inputs=None,
        outputs=[output_box, current_target]
    )

    # プログラムを終了するボタン
    exit_btn.click(
        fn=stop_application,
        inputs=None,
        outputs=None
    )


if __name__ == "__main__":
    demo.launch(inbrowser=True,share = True)
    #demo.launch(server_name="0.0.0.0", server_port=7860)
