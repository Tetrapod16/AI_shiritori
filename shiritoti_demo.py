import gradio as gr
import os
from PIL import Image
from google import genai
from google.genai import types

# Geminiクライアントの初期化（取得したAPIキーを設定）
client = genai.Client(api_key="APIキーを入力")

# ゲームの状態（最初のお題）
game_state = {
    "previous_word": "あぷり"
}

def play_shiritori_with_gemini(sketch_dict):
    global game_state
    
    if sketch_dict is None or "composite" not in sketch_dict:
        return "絵を描いてください！", game_state["previous_word"]
    
    # Gradioのキャンバスから画像（NumPy配列）を取り出し、PIL画像に変換
    img = Image.fromarray(sketch_dict["composite"].astype('uint8'))
    
    prev_word = game_state["previous_word"]
    
    # Geminiへのプロンプト（指示文）
    prompt = f"""
    あなたは絵しりとりゲームの審判兼対戦相手です。
    ユーザーがキャンバスに絵を描いて送信しました。
    
    - 前回の言葉: 「{prev_word}」
    
    【ルール】
    1. ユーザーが描いた絵が何かを判定してください。
    2. 前回の言葉（{prev_word}）の最後の文字から、ユーザーが描いた言葉の最初の文字が正しく始まっているか確認してください。（※ひらがな・カタカナは同一視し、濁点や小文字は柔軟にOKとしてください）
    3. 「ん」で終わっていないか確認してください。
    4. すべてクリアしていれば判定は「OK」とし、あなたが次に返す言葉（日本語の名詞で、ユーザーの言葉の最後の文字から始まるもの）を1つだけ考えてください。
    5. ルール違反や「ん」で終わった場合は判定を「NG」とし、その理由をやさしく伝えてください。
    
    出力は以下のフォーマットに沿ってわかりやすく返してください：
    【判定】OK または NG
    【あなたの描いたもの】判定した名詞
    【AIの返答】しりとりの継続メッセージや次の指定など
    """
    
    try:
        # Gemini 2.0 Flashなどのマルチモーダルモデルに画像とプロンプトを同時に送信
        response = client.models.generate_content(
            model='gemini-2.0-flash',
            contents=[img, prompt]
        )
        
        result_text = response.text
        
        # （簡易的ですが）判定がOKの場合、次の言葉を更新する処理などをここに挟むことができます。
        # ここではAIの返答全体をそのまま画面に出力します。
        
        return result_text, prev_word
        
    except Exception as e:
        return f"エラーが発生しました: {e}", prev_word

# --- Gradio UIの構築 ---
with gr.Blocks() as demo:
    gr.Markdown("# 🎨 Gemini API版 絵しりとり")
    gr.Markdown(f"現在の基準となる言葉からしりとりを始めましょう！")
    
    with gr.Row():
        with gr.Column():
            sketchpad = gr.Sketchpad(label="ここに絵を描いてね", type="numpy")
            submit_btn = gr.Button("判定・送信する", variant="primary")
        
        with gr.Column():
            current_target = gr.Textbox(label="現在のお題・状態", value=game_state["previous_word"])
            output_box = gr.Textbox(label="Geminiからの審判・返答", lines=10)
    
    submit_btn.click(fn=play_shiritori_with_gemini, inputs=sketchpad, outputs=[output_box, current_target]) if 'play_shiritori_using_gemini' else submit_btn.click(fn=play_shiritori_with_gemini, inputs=sketchpad, outputs=[output_box, current_target])

if __name__ == "__main__":
    demo.launch(inbrowser=True)