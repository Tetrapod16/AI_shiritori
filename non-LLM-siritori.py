import gradio as gr
import os
import random
import torch
from PIL import Image
from transformers import pipeline
from word_lists import word_database

print("スケッチ分類モデルをロード中...")
sketch_classifier = pipeline("image-classification", model="kmewhort/beit-sketch-classifier")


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

#os.makedirs("generated_images", exist_ok=True)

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


def next_candidates(word):
    """word の次に続けられる単語の一覧（「ん」で終わる単語は除く）"""
    last = remove_dakuten(get_effective_last_char(word))
    return [
        item for item in word_database
        if remove_dakuten(normalize_char(item["hira"][0])) == last
        and not item["hira"].endswith("ん")
    ]

WIN_COUNT = 3  # 正解数がこれを超えたら勝ち

# 最初のお題は、続く言葉があるものから選ぶ
start_word = [w for w in start_word if next_candidates(w["hira"])]
game_state = {"current_word": random.choice(start_word), "correct": 0, "win_reason": None}

def play_shiritori(sketch_dict):
    current = game_state["current_word"]["hira"]

    if sketch_dict is None or sketch_dict.get("composite") is None:
        return "絵を描いてください！", current

    img = Image.fromarray(sketch_dict["composite"].astype("uint8"))
    label = sketch_classifier(img)[0]["label"].lower()
    print(f"分類モデルの認識結果(英語): {label}")

    if label not in eng_to_word_info:
        return f"判定: NG\n「{label}」は辞書にありません。別の絵を描いてね。", current

    user_hira = eng_to_word_info[label]["hira"]

    if user_hira.endswith("ん"):
        return f"判定: NG\n「{user_hira}」は「ん」で終わります。別の絵を描いてね。", current

    required = get_effective_last_char(current)
    if remove_dakuten(normalize_char(user_hira[0])) != remove_dakuten(required):
        return f"判定: NG\n「{user_hira}」は「{required}」から始まっていません。", current

    # ここから正解
    game_state["correct"] += 1
    count = game_state["correct"]
    message = f"判定: OK！ あなたの言葉: {user_hira}（正解数: {count}）"

    candidates = next_candidates(user_hira)
    if candidates:
        next_word = random.choice(candidates)["hira"]
        game_state["current_word"] = {"hira": next_word}
        message += f"\n次は「{next_word}」です。"
    else:
        next_word = current
        game_state["win_reason"] = "AIは次の言葉を思いつきません！"

    if count > WIN_COUNT:
        game_state["win_reason"] = f"{count}回正解しました！"
    elif candidates and not next_candidates(next_word):
        game_state["win_reason"] = f"AIの「{next_word}」に続く言葉がありません！"

    return message, next_word

def reset_game():
    game_state["current_word"] = random.choice(start_word)
    game_state["correct"] = 0
    game_state["win_reason"] = None
    return "最初からスタート！", game_state["current_word"]["hira"]

def show_screen():
    """勝っていたら勝利画面、そうでなければゲーム画面を表示する"""
    reason = game_state["win_reason"]
    won = reason is not None
    text = f"# 🎉 あなたの勝ち！\n## {reason}" if won else ""
    return gr.update(visible=not won), gr.update(visible=won), text

# --- 画面 ---
with gr.Blocks() as demo:
    gr.Markdown("# 絵しりとり")

    with gr.Row() as game_area:
        with gr.Column():
            sketchpad = gr.Sketchpad(
                brush=gr.Brush(default_size=10, default_color="#000000"),
                label="ここに絵を描いてね", type="numpy"
            )
            with gr.Row():
                submit_btn = gr.Button("判定する", variant="primary")
                reset_btn = gr.Button("お題をリセット")
        with gr.Column():
            current_target = gr.Textbox(label="現在のお題", value=game_state["current_word"]["hira"])
            output_box = gr.Textbox(label="判定結果", lines=6)
            gr.Textbox(
                label="ルール",
                value="\n".join([
                    "・お題の最後の文字から始まるものを描いて「判定する」を押してね",
                    "・濁点・半濁点の違いはOK（例：「か」と「が」）",
                    "・小さい文字は大きい文字、「ー」で終わる言葉はその前の文字でつなぐよ",
                    "・「ん」で終わる言葉はNG（描き直せます）",
                    f"・{WIN_COUNT + 1}回正解するか、AIの言葉に続く言葉がなくなったら勝ち！",
                    "・お題をリセットすると正解数も0になります"
                ]),
                lines=6,
                interactive=False,  # 利用者は書き換えられない
            )

    with gr.Column(visible=False) as win_area:
        win_text = gr.Markdown()
        again_btn = gr.Button("もう一度遊ぶ", variant="primary")

    screens = [game_area, win_area, win_text]
    submit_btn.click(play_shiritori, sketchpad, [output_box, current_target]).then(show_screen, None, screens)
    reset_btn.click(reset_game, None, [output_box, current_target]).then(show_screen, None, screens)
    again_btn.click(reset_game, None, [output_box, current_target]).then(show_screen, None, screens)

if __name__ == "__main__":
    demo.launch()