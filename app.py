import gradio as gr
import requests
import os
import datetime
import shutil
import json # For parsing speaker list
import logging

# --- ロギング設定 ---
LOG_FILE = "app.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler() # Also log to console
    ]
)
logger = logging.getLogger(__name__)

# Log Gradio version at startup
logger.info(f"Gradio version: {gr.__version__}")

# --- 設定項目 ---

# AIVIS Speech EngineのベースURL
AIVIS_BASE_URL = "http://127.0.0.1:10101"
AIVIS_TTS_ENDPOINT = f"{AIVIS_BASE_URL}/synthesis" # VOICEVOX互換の合成エンドポイント
AIVIS_SPEAKERS_ENDPOINT = f"{AIVIS_BASE_URL}/speakers"

# ITAコーパスのURLとキャッシュファイルのパス
ITA_CORPUS_URL = "https://raw.githubusercontent.com/mmorise/ita-corpus/master/recitation_transcript_utf8.txt"
CACHE_FILE = "ita_corpus_cache.txt"

# 生成されたWAVファイルの保存先ディレクトリ
OUTPUT_DIR = "output_wavs"

# --- グローバル変数 (GradioのStateで管理されるが、初期化時に使用) ---
corpus_sentences = []
aivis_speakers = {} # {speaker_name: speaker_uuid}

# --- アプリケーションのロジック ---

def get_ita_corpus():
    """ITAコーパスをダウンロードまたはキャッシュから読み込む"""
    if os.path.exists(CACHE_FILE):
        logger.info(f"キャッシュファイル '{CACHE_FILE}' からコーパスを読み込んでいます。")
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
    else:
        logger.info(f"キャッシュファイルが見つかりません。'{ITA_CORPUS_URL}' からダウンロードします。")
        try:
            response = requests.get(ITA_CORPUS_URL)
            response.raise_for_status()
            # UTF-8でデコード (requestsは通常自動で処理)
            text_content = response.text
            lines = text_content.splitlines(True)
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                f.writelines(lines)
            logger.info("コーパスをダウンロードし、キャッシュしました。")
        except requests.exceptions.RequestException as e:
            logger.error(f"コーパスのダウンロードに失敗しました: {e}")
            return []

    # 各行を文章と読みとして抽出し、"RECITATIONXXX_YYY:" の部分を除去
    corpus_data = [] # Changed from sentences = []
    for line in lines:
        stripped_line = line.strip()
        if stripped_line:
            if ':' in stripped_line:
                temp_text = stripped_line.split(':', 1)[1].strip()
                parts = temp_text.split(',', 1)
                if len(parts) > 1:
                    sentence_text = parts[0].strip()
                    reading_text = parts[1].split('/', 1)[0].strip() # Extract reading
                    if sentence_text:
                        corpus_data.append({'sentence': sentence_text, 'reading': reading_text}) # Store both
                else:
                    # コロンはあるがカンマがない場合（エラーケース）
                    corpus_data.append({'sentence': temp_text, 'reading': ''}) # Sentence is temp_text, no reading
            else:
                # コロンがない場合はそのまま追加（エラーを避けるため）
                corpus_data.append({'sentence': stripped_line, 'reading': ''}) # No reading
    return corpus_data # Return list of dicts

def get_aivis_speakers():
    """AIVIS Speech Engineから話者一覧を取得する"""
    try:
        response = requests.get(AIVIS_SPEAKERS_ENDPOINT)
        response.raise_for_status()
        speakers_data = response.json()
        logger.info(f"Raw speakers_data from AIVIS_SPEAKERS_ENDPOINT: {json.dumps(speakers_data, indent=2, ensure_ascii=False)}") # Log raw data
        speakers_dict = {}
        for speaker in speakers_data:
            speaker_name = speaker['name']
            for style in speaker['styles']:
                style_name = style['name']
                style_id = style['id']
                combined_name = f"{speaker_name} ({style_name})"
                speakers_dict[combined_name] = style_id
        logger.info(f"AIVIS話者一覧を取得しました: {list(speakers_dict.keys())}")
        return speakers_dict
    except requests.exceptions.RequestException as e:
        logger.error(f"AIVIS話者一覧の取得に失敗しました。エンジンが起動しているか確認してください: {e}")
        return {}
    except json.JSONDecodeError as e:
        logger.error(f"AIVIS話者一覧のJSONデコードに失敗しました: {e}")
        return {}

def batch_generate_aivis(selected_speaker_name, progress=gr.Progress()):
    """選択した話者で全文章を一括生成する"""
    if not selected_speaker_name or selected_speaker_name not in aivis_speakers:
        raise gr.Error("話者が選択されていないか、無効な話者です。")

    style_id = aivis_speakers[selected_speaker_name] # Get the integer style_id
    generated_files = []
    total_sentences = len(corpus_sentences)

    logger.info("batch_generate_aivis: Function entered.")
    progress(0, desc="音声生成を開始します...")

    last_error = "" # Initialize last_error before the loop

    for i, sentence in enumerate(corpus_sentences):
        progress((i + 1) / total_sentences, desc=f"文章 {i+1}/{total_sentences} を生成中...")
        try:
            # Step 1: Get audio query
            # Parameters for audio_query are sent as URL query parameters
            audio_query_params_for_url = {
                "text": sentence["sentence"],
                "speaker": style_id,
            }
            logger.info(f"batch_generate_aivis: Requesting audio_query for sentence {i+1}/{total_sentences} with speaker {style_id}")
            logger.info(f"  {sentence["sentence"]}")
            audio_query_response = requests.post(f"{AIVIS_BASE_URL}/audio_query", params=audio_query_params_for_url) # Send params as URL query parameters
            logger.info(f"batch_generate_aivis: Received audio_query response status {audio_query_response.status_code}")
            audio_query_response.raise_for_status()
            audio_query_data = audio_query_response.json()

            # Step 2: Synthesize speech using the audio query
            synthesis_query_params = {
                "speaker": style_id,
                "enable_interrogative_upspeak": True, # Re-add this parameter as it's expected
            }
            # ローカルエンジンは通常APIキー不要
            logger.info(f"batch_generate_aivis: Requesting synthesis for sentence {i+1}/{total_sentences} with speaker {style_id}")
            response = requests.post(AIVIS_TTS_ENDPOINT, params=synthesis_query_params, json=audio_query_data) # Send audio_query_data as JSON in request body
            logger.info(f"batch_generate_aivis: Received synthesis response status {response.status_code}")
            response.raise_for_status()

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"aivis_{selected_speaker_name}_{i:04d}_{timestamp}.wav"
            filepath = os.path.join(OUTPUT_DIR, filename)

            with open(filepath, "wb") as f:
                f.write(response.content)
            generated_files.append(filepath)

        except requests.exceptions.RequestException as e:
            last_error = f"{e.response.text if e.response else e}" # Store the last error
            logger.error(f"AIVIS APIリクエストに失敗しました (文章 {i+1}): {last_error}")
            # エラーが発生しても処理を続行
            continue

    if generated_files:
        message = f"全{len(generated_files)}個の音声を生成し、'{OUTPUT_DIR}' に保存しました。"
        logger.info(message)
        return gr.Audio(value=generated_files[0], label="生成された最初の音声"), message # 最初のファイルをプレビュー
    else:
        error_detail = f"詳細: {last_error}" # Always include last_error, even if empty
        message = f"音声の生成に失敗しました。{error_detail} ログを確認してください。"
        logger.error(message)
        raise gr.Error(message)

def load_sentence_and_audio(current_idx_state):
    """指定されたインデックスの文章と、もしあれば録音済み音声をロードする"""
    idx = current_idx_state
    if not (0 <= idx < len(corpus_sentences)):
        return "", None, "無効な文章番号です。", idx, None # エラーハンドリング

    corpus_entry = corpus_sentences[idx] # New
    sentence = corpus_entry['sentence']
    reading = corpus_entry['reading'] # Get the reading

    human_wav_path = os.path.join(OUTPUT_DIR, f"human_{idx:04d}.wav")

    audio_to_display = None
    if os.path.exists(human_wav_path):
        audio_to_display = human_wav_path
        status_msg = f"文章 {idx+1}/{len(corpus_sentences)}: 録音済みです。"
    else:
        status_msg = f"文章 {idx+1}/{len(corpus_sentences)}: 録音されていません。"

    # 録音コンポーネントをクリアするためにNoneを返す
    display_text = f"## {sentence}\n<span style=\"font-size: 0.8em; color: gray;\">{reading}</span>"
    return display_text, audio_to_display, status_msg, idx, None

def navigate_sentence(current_idx_state, direction):
    """文章を前後に移動する"""
    new_idx = current_idx_state + direction
    if new_idx < 0:
        new_idx = 0
    elif new_idx >= len(corpus_sentences):
        new_idx = len(corpus_sentences) - 1
    
    return new_idx # gr.Stateを更新するために新しい値を返す

def save_human_recording(current_idx_state, recorded_audio_path):
    """ユーザーの録音を永続的に保存する"""
    logger.debug("save_human_recording function entered.") # Debug log
    logger.info(f"save_human_recording called with recorded_audio_path: {recorded_audio_path} (type: {type(recorded_audio_path)})")
    idx = current_idx_state
    if recorded_audio_path is None:
        raise gr.Error("録音データがありません。")
    if not (0 <= idx < len(corpus_sentences)):
        raise gr.Error("無効な文章番号です。")

    filename = f"human_{idx:04d}.wav"
    filepath = os.path.join(OUTPUT_DIR, filename)

    shutil.copy(recorded_audio_path, filepath)

    message = f"文章 {idx+1}/{len(corpus_sentences)} の録音を '{filepath}' に保存しました。"
    logger.info(message)
    return filepath, message, f"文章 {idx+1}/{len(corpus_sentences)}: 録音済みです。", None # 録音済みステータスも更新

# --- Gradio UIの構築 ---

logger.info("Gradioアプリを初期化しています...")

# WAV保存ディレクトリを作成
os.makedirs(OUTPUT_DIR, exist_ok=True)

# コーパスを読み込み
corpus_sentences = get_ita_corpus()
if not corpus_sentences:
    logger.critical("コーパスが読み込めませんでした。アプリを終了します。")
    with gr.Blocks() as demo:
        gr.Markdown("# エラー: ITAコーパスの読み込み失敗")
        gr.Markdown("コンソールログを確認してください。")
else:
    # AIVIS話者一覧を取得
    aivis_speakers = {}
    speaker_choices = []
    aivis_connection_error_message = None
    try:
        aivis_speakers = get_aivis_speakers()
        speaker_choices = list(aivis_speakers.keys())
        if not speaker_choices:
            aivis_connection_error_message = "AIVIS Speech Engineから話者が見つかりませんでした。エンジンが起動しているか、話者が登録されているか確認してください。"
    except requests.exceptions.RequestException as e:
        aivis_connection_error_message = f"AIVIS Speech Engineへの接続に失敗しました。エンジンが起動しているか確認してください: {e}"
        logger.error(f"AIVIS接続エラー: {aivis_connection_error_message}")
    except json.JSONDecodeError as e:
        aivis_connection_error_message = f"AIVIS Speech Engineからの応答のJSONデコードに失敗しました: {e}"
        logger.error(f"AIVIS接続エラー: {aivis_connection_error_message}")
    except Exception as e: # Catch any other unexpected errors
        aivis_connection_error_message = f"AIVIS Speech Engineの初期化中に予期せぬエラーが発生しました: {e}"
        logger.error(f"AIVIS接続エラー: {aivis_connection_error_message}")


    with gr.Blocks(theme=gr.themes.Soft()) as demo:
        # 状態管理用の変数
        current_sentence_idx = gr.State(0)

        gr.Markdown("# ITAコーパス音声ファイルジェネレーター")
        gr.Markdown(
            "AIVIS Speech Engine (localhost) を利用して音声合成を行うか、"
            "マイクで自身の声を録音してください。"
        )

        if aivis_connection_error_message:
            gr.Markdown(f"<p style='color: red;'>エラー: {aivis_connection_error_message}</p>")
        
        with gr.Tabs():
            with gr.TabItem("1. AIVIS Speech Engineで一括生成"):
                with gr.Column():
                    gr.Markdown("### AIVIS Speech Engine (localhost) で音声生成")
                    gr.Markdown("利用可能な話者を選択し、ITAコーパスの全文章を一括で音声合成します。")
                    
                    speaker_dropdown = gr.Dropdown(
                        choices=speaker_choices,
                        label="話者を選択",
                        interactive=True,
                        value=speaker_choices[0] if speaker_choices else None # 最初の話者をデフォルト選択
                    )
                    batch_generate_btn = gr.Button("選択した話者で全文章を一括生成", variant="primary")
                    aivis_output_audio = gr.Audio(label="生成された音声 (最初のファイル)", type="filepath")
                    aivis_status_message = gr.Markdown("ここにAIVIS生成のステータスが表示されます。")

            with gr.TabItem("2. マイクで読み上げを録音"):
                with gr.Column():
                    gr.Markdown("### マイクで読み上げを録音")
                    gr.Markdown("ITAコーパスの文章を一つずつ表示し、マイクで録音します。")

                    with gr.Row():
                        prev_btn = gr.Button("前へ")
                        next_btn = gr.Button("次へ")
                        sentence_index_display = gr.Number(label="文章番号", interactive=False, value=1, scale=0) # 1始まりで表示

                    current_sentence_display = gr.Markdown(label="現在の文章")
                    human_output_audio = gr.Audio(label="録音済み音声", type="filepath")
                    human_status_message = gr.Markdown("ここに録音のステータスが表示されます。")

                    record_mic_input = gr.Audio(
                        type="filepath", # 一時ファイルのパスとして受け取る
                        label="ここに録音してください",
                        sources="microphone"
                    )
                    # record_btn = gr.Button("録音開始/停止", variant="primary") # GradioのAudioコンポーネントに内蔵

        # --- イベントハンドラ ---

        # AIVIS一括生成
        batch_generate_btn.click(
            fn=batch_generate_aivis,
            inputs=[speaker_dropdown],
            outputs=[aivis_output_audio, aivis_status_message]
        )

        # マイク録音タブの初期ロード
        demo.load(
            fn=load_sentence_and_audio,
            inputs=[current_sentence_idx],
            outputs=[current_sentence_display, human_output_audio, human_status_message, sentence_index_display, record_mic_input]
        )

        # 文章ナビゲーション
        prev_btn.click(
            fn=navigate_sentence,
            inputs=[current_sentence_idx, gr.State(-1)], # -1は「前へ」
            outputs=[current_sentence_idx]
        ).then( # 状態更新後に表示を更新
            fn=load_sentence_and_audio,
            inputs=[current_sentence_idx],
            outputs=[current_sentence_display, human_output_audio, human_status_message, sentence_index_display, record_mic_input]
        )

        next_btn.click(
            fn=navigate_sentence,
            inputs=[current_sentence_idx, gr.State(1)], # 1は「次へ」
            outputs=[current_sentence_idx]
        ).then( # 状態更新後に表示を更新
            fn=load_sentence_and_audio,
            inputs=[current_sentence_idx],
            outputs=[current_sentence_display, human_output_audio, human_status_message, sentence_index_display, record_mic_input]
        )

        # 録音が完了した（Stopボタンを押した）ときに実行
        record_mic_input.stop_recording(
            fn=save_human_recording,
            inputs=[current_sentence_idx, record_mic_input],
            outputs=[human_output_audio, human_status_message, human_status_message, record_mic_input] # Add record_mic_input to outputs
        ).then( # 録音保存後に表示を再ロードして最新の状態を反映
            fn=navigate_sentence, # Call navigate_sentence to move to next
            inputs=[current_sentence_idx, gr.State(1)], # 1 for next
            outputs=[current_sentence_idx] # Update the state
        ).then( # Then load the new sentence
            fn=load_sentence_and_audio,
            inputs=[current_sentence_idx],
            outputs=[current_sentence_display, human_output_audio, human_status_message, sentence_index_display, record_mic_input]
        )

if __name__ == "__main__":
    try:
        if 'demo' in locals():
            logger.info("Gradioアプリを起動します。")
            demo.launch(server_name="0.0.0.0")
        else:
            logger.critical("Gradioアプリの起動に失敗しました。")
    except Exception as e:
        logger.critical(f"Gradioアプリの起動中に予期せぬエラーが発生しました: {e}")
        import traceback
        traceback.print_exc() # Print full traceback for debugging