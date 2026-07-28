import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions
import os
# --- 1. 定義 Gemini 雲端向量生成器 (用於加速索引與節省記憶體，避免 CPU 卡死) ---
class GeminiEmbeddingFunction:
    def __init__(self, gemini_client):
        self.gemini_client = gemini_client

    def name(self) -> str:
        return "gemini-embedding-2"

    def _embed_with_retry(self, contents: list[str]) -> list[list[float]]:
        """單次 embed API 呼叫，僅對 429 限流重試（暫時性錯誤）；其餘錯誤大聲失敗。"""
        import time
        import sys
        for attempt in range(4):  # 最多重試 3 次
            try:
                response = self.gemini_client.models.embed_content(
                    model="gemini-embedding-2",
                    contents=contents
                )
                return [emb.values for emb in response.embeddings]
            except Exception as e:
                if "429" in str(e) and attempt < 3:
                    print(f"嵌入被限流，等 70 秒重試（第 {attempt+1} 次）", file=sys.stderr)
                    time.sleep(70)
                else:
                    # 永久性錯誤（如模型下架 404）或重試耗盡：大聲失敗，絕不寫入殭屍向量
                    print(f"Gemini embedding generation failed: {e}", file=sys.stderr)
                    st.error(f"❌ 嵌入 API 呼叫失敗，已中止建庫/查詢：{e}")
                    raise

    def __call__(self, input: list[str]) -> list[list[float]]:
        import time
        import sys
        results = []
        batch_size = 10  # 每批約 4 千 token，遠低於免費層 TPM 30K 上限
        for i in range(0, len(input), batch_size):
            batch_input = input[i : i + batch_size]
            embs = self._embed_with_retry(batch_input)

            # 防呆：部分模型對多筆輸入僅回傳部分結果——筆數不符時降級為逐筆嵌入
            if len(embs) != len(batch_input):
                print(f"批次回傳 {len(embs)}/{len(batch_input)} 筆，降級為逐筆嵌入", file=sys.stderr)
                embs = []
                for text in batch_input:
                    embs.extend(self._embed_with_retry([text]))
                    time.sleep(1)  # 逐筆節流，遠低於 RPM 100

            results.extend(embs)
            if i + batch_size < len(input):
                time.sleep(30)  # 批次間隔：每分鐘約 2 批 ≈ 8K token，僅用上限的 27%

        # 最終防線：筆數不符絕不交貨，避免 Chroma 寫入不一致資料
        if len(results) != len(input):
            st.error(f"❌ 嵌入筆數不符（{len(results)}/{len(input)}），已中止建庫/查詢。")
            raise RuntimeError(f"embedding count mismatch: {len(results)}/{len(input)}")
        return results

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)

# --- 1. 初始化網頁版面設定 ---
st.set_page_config(page_title="高科大公文法規 RAG 助手", layout="wide") # 使用寬版面以利對話呈現

# --- 2. 側邊欄設定 (控制面板) ---
st.sidebar.title("🛠️ RAG 知識庫控制面板")
st.sidebar.markdown("請在此處進行金鑰配置與文件管理：")

# --- 6. 主畫面 UI ---
st.title("UniDocs AI")
st.caption("實驗室公文與法規 RAG 檢索系統 -- 解決研究生報帳、採購、人事核銷痛點的智慧助手")

# 2.1 API 密鑰與模型設定
st.sidebar.markdown("---")
st.sidebar.subheader("🔑 API 設定")
# 從環境變數取得金鑰
env_api_key = os.environ.get("GEMINI_API_KEY", "")

# API Key 輸入框 (支援環境變數自動帶入，同時可手動輸入進行覆蓋)
api_key_input = st.sidebar.text_input(
    "輸入 Gemini API Key:",
    type="password",
    value=st.session_state.get("gemini_api_key_val", env_api_key),
    placeholder="已啟用環境變數金鑰" if env_api_key else "請輸入您的 API Key",
    help="系統會預設使用您在 Render 設定的環境變數。若您在此處輸入，則會以您輸入的金鑰為準。"
)

# 存回 session state
st.session_state.gemini_api_key_val = api_key_input

# 最終運作採用的 API Key
api_key = api_key_input if api_key_input else env_api_key

# 2.2 會員計劃與授權碼設定
st.sidebar.markdown("---")
st.sidebar.subheader("⭐ 會員計劃")
premium_key = st.sidebar.text_input(
    "輸入付費授權碼 (Premium Key):",
    type="password",
    help="輸入測試金鑰 VIP123 以啟用 Premium 多模態、自動檢核與範本生成功能。"
)

is_premium = False
if premium_key == "VIP123":
    is_premium = True
    st.sidebar.success("✨ 已解鎖 Premium 專業版功能")
else:
    st.sidebar.info("💡 目前使用免費版。僅支援檢索預載法規，不可上傳自訂檔案。")

if "is_premium" not in st.session_state:
    st.session_state.is_premium = is_premium
elif st.session_state.is_premium != is_premium:
    st.session_state.is_premium = is_premium
    # 清除快取以強制切換向量庫模式，並清空歷史對話防止交叉污染
    if "chroma_collection" in st.session_state:
        del st.session_state.chroma_collection
    if "indexed_files" in st.session_state:
        st.session_state.indexed_files = []
    if "pdf_pages" in st.session_state:
        st.session_state.pdf_pages = {}
    if "messages" in st.session_state:
        st.session_state.messages = []
    if "bm25" in st.session_state:
        del st.session_state.bm25
    if "bm25_data" in st.session_state:
        del st.session_state.bm25_data
    st.rerun()

# --- 2.5 偵測與選擇 Gemini 模型 ---
DEFAULT_MODELS = {
    "gemini-1.5-flash": "models/gemini-1.5-flash",
    "gemini-2.5-flash": "models/gemini-2.5-flash",
    "gemini-2.0-flash": "models/gemini-2.0-flash",
    "gemini-1.5-pro": "models/gemini-1.5-pro",
}

@st.cache_data(show_spinner=False)
def get_available_models(api_key):
    try:
        # 使用 v1 版本初始化以獲得最大穩定性，避免 v1beta 發生 404 問題
        temp_client = genai.Client(api_key=api_key, http_options={'api_version': 'v1'})
        models = {}
        for m in temp_client.models.list():
            if m.supported_actions and any("generateContent" in action for action in m.supported_actions):
                # 取得顯示名稱（去除 models/ 前綴）
                display_name = m.name.replace("models/", "")
                models[display_name] = m.name
        return models
    except Exception:
        return {}

selected_model = "models/gemini-1.5-flash"
gemini_client = None

if api_key:
    # 建立正式 client
    gemini_client = genai.Client(api_key=api_key, http_options={'api_version': 'v1'})

    # 取得可用模型
    with st.sidebar:
        with st.spinner("正在查詢此 API Key 支援的 Gemini 模型..."):
            available_models = get_available_models(api_key)

        if available_models:
            model_display_names = list(available_models.keys())
            # 決定預設選項的索引
            preferred_models = ["gemini-1.5-flash", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-pro"]
            default_idx = 0
            for pref in preferred_models:
                if pref in model_display_names:
                    default_idx = model_display_names.index(pref)
                    break

            selected_display = st.selectbox(
                "🤖 選擇 Gemini 模型:",
                options=model_display_names,
                index=default_idx,
                help="本清單是由您的 API Key 自動偵測。若原先的 gemini-1.5-flash 出現 404，您可在此切換至其他可用模型（例如 gemini-2.0-flash 等）。"
            )
            selected_model = available_models[selected_display]
        else:
            # 如果查詢失敗或沒有模型，顯示預設列表
            selected_display = st.selectbox(
                "🤖 選擇 Gemini 模型 (使用預設):",
                options=list(DEFAULT_MODELS.keys()),
                index=0,
                help="無法從您的 API Key 自動偵測可用模型，可能金鑰格式不完全或暫時無法連線。以下為系統預設清單。"
            )
            selected_model = DEFAULT_MODELS[selected_display]
else:
    selected_display = st.sidebar.selectbox(
        "🤖 選擇 Gemini 模型 (預設):",
        options=list(DEFAULT_MODELS.keys()),
        index=0
    )
    selected_model = DEFAULT_MODELS[selected_display]

# 2.6 效能與流量優化設定
st.sidebar.markdown("---")
st.sidebar.subheader("⚡ 效能與 API 流量優化")
enable_rerank = st.sidebar.toggle(
    "啟用二階段重排 (Rerank)",
    value=True,
    help="關閉後可減少背景 API 呼叫次數，避免免費版金鑰因每分鐘請求上限（RPM）而顯示用量過多。"
)
enable_condensation = st.sidebar.toggle(
    "歷史對話重寫 (Query Condensation)",
    value=True,
    help="關閉後可減少 API 呼叫次數。建議在有多輪連續對話時開啟。"
)

# 2.8 檔案管理與上傳
uploaded_files = None
if is_premium:
    st.sidebar.markdown("---")
    st.sidebar.subheader("📂 歷史核銷範例與自訂規章 (寫入知識庫)")
    uploaded_files = st.sidebar.file_uploader(
        "上傳自訂規章/簽呈 (寫入知識庫長久參考)：",
        type=["pdf"],
        accept_multiple_files=True
    )
else:
    st.sidebar.markdown("---")
    st.sidebar.subheader("📂 歷史核銷範例與自訂規章 (唯讀)")
    st.sidebar.info("🔒 鎖定中。請輸入付費金鑰以解鎖個人文件/範本公文上傳功能。")

# 顯示目前已載入的文件清單於側邊欄下半部
if "indexed_files" in st.session_state and st.session_state.indexed_files:
    st.sidebar.markdown("📚 **已載入文件：**")
    for f in st.session_state.indexed_files:
        st.sidebar.caption(f"✅ {f}")


# --- 3. 初始化快速字元切片器 ---
@st.cache_resource
def get_fast_splitter():
    # 使用快速遞歸字元切片器，大幅加快大型法規文件之載入速度，避免 CPU 卡死 timeout
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    return RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150)

# 取得全域快取物件
semantic_splitter = get_fast_splitter()

# 恢復核心檢索函式庫
from rank_bm25 import BM25Okapi
import re
import numpy as np

def get_standalone_query(gemini_client, model_name, history_text, latest_query):
    """
    結合對話歷史與最新問題，利用 Gemini 生成一個獨立、無雜音、最適合檢索的關鍵字查詢。
    若無對話歷史，則專注於去除最新問題的問候語與雜詞，僅提取核心檢索關鍵字。
    """
    model_id = model_name.replace("models/", "")

    prompt = f"""
你是一個搜尋引擎查詢關鍵字重寫與去雜訊專家。
請根據【對話歷史】（若有）與【使用者最新問題】，將最新問題重寫為一個「最適合向量與關鍵字檢索的獨立查詢字詞」（不包含對話式雜音，並能還原代名詞與脈絡）。

【重寫與去雜訊守則】
1. 去除所有對話式的開頭、問候語、情緒詞或結尾。例如：「請教一下」、「請告訴我」、「哪一份文件有提到」、「是否有相關規定」、「為什麼」、「怎麼辦」、「謝謝」等。
2. 提取核心實體、名詞與限制條件。例如將：「國科會計畫請購一台30萬的伺服器該怎麼報帳？」重寫為：「國科會 伺服器 30萬 報帳 核銷」。
3. 【金額級距自動推導（極重要）】：若問題中包含具體的採購金額（例如 11728元、8500元、25萬元），請在重寫關鍵字時，除了保留原金額數字外，**務必自動推導並加入對應的法規門檻級距關鍵字**：
   - 1萬元以下 ➡️ 補充：「1萬元以下」 或 「小額採購」
   - 1萬元以上且15萬元以下 ➡️ 補充：「1萬元以上」 「15萬元以下」
   - 15萬元以上且100萬元以下 ➡️ 補充：「15萬元以上」 「100萬元以下」
   - 10萬元以上（因十萬是許多採購門檻） ➡️ 依金額合理補充對應字詞（例如 30萬 ➡️ 補充「10萬元以上」）。
4. 【多重假設檢索與防污染平衡守則（極重要）】：
   - 當最新問題切換了購買對象（如滑鼠），但**經費來源語境模糊**時（例如：前文問『國科會經費買UPS』，接著問『那買實驗室一般設備/滑鼠也是一樣流程嗎？』，未說明滑鼠是否依然用國科會）：
     ➡️ **請同時保留前文經費關鍵字，並加入新物品關鍵字**（重寫為：`國科會 實驗室一般設備 滑鼠 核銷`），以利檢索系統同時召回「國科會經費核銷」與「一般經費核銷」兩類法規片段，交由後續 LLM 進行雙軌對照解答。
   - 但若最新問題**已明確指明新的經費來源**（例如：『那如果是用學校事業費買滑鼠...』），則**必須果斷捨棄**前文的『國科會』，避免無關的經費造成檢索污染。
5. 應對「臨時插話後回到主線」場景：忽略歷史對話中的臨時插話，回頭追溯並提取主線話題的名詞。
6. 【校園行政同義詞與術語對照擴展（極重要）】：校園行政核銷法規中常有通俗口語與法規專業術語的對應。若使用者在最新問題中提到以下通俗字詞，重寫時務必同時補充對應的法規與行政術語關鍵字，以防向量或關鍵字檢索漏掉條文：
   - 撥款/給錢/給薪水/付錢給 (研究生/助理/學生) ➡️ 擴展補充：「兼任人員 兼任助理 約用 支給 獎助生 獎助金 人力約用」
   - 買(設備/東西/耗材) ➡️ 擴展補充：「請購 採購 財物 估價單」
   - 出差/去(某地)/飛機票 ➡️ 擴展補充：「差旅費 國內出差 國外出差 交通費 結報」
   - 報帳/核銷/領錢/拿錢回來 ➡️ 擴展補充：「憑證 經費結報 支出憑證」
7. 【計畫結餘款檢索特化（極重要）】：若最新問題提及「結餘款」，重寫後的檢索詞必須保留並包含「結餘款」，以便精準召回《結餘款分配運用及管理要點》的法規片段。切勿將「結餘款」混淆重寫為執行中的「國科會」或「特定專案計畫」，除非使用者有明確指定。
8. 最終「只」輸出重寫後的關鍵字字詞（多個關鍵字請用空格隔開），不要有任何解釋、前綴、引號、說明或額外文字。

---
【對話歷史】：
{history_text if history_text else "(目前為首輪對話，無歷史紀錄)"}

---
【使用者最新問題】：
{latest_query}

---
【重寫後的獨立檢索字詞】：
"""
    try:
        response = gemini_client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0)
        )
        rewritten = response.text.strip()
        if rewritten:
            # 去除可能包含的引號或 Markdown 格式
            if (rewritten.startswith('"') and rewritten.endswith('"')) or (rewritten.startswith("'") and rewritten.endswith("'")):
                rewritten = rewritten[1:-1].strip()
            # 移除常見的 markdown code block 包裹
            if rewritten.startswith("`") and rewritten.endswith("`"):
                rewritten = rewritten.replace("`", "").strip()
            return rewritten
    except Exception as e:
        import sys
        print(f"Query condensation failed for model {model_name}: {e}", file=sys.stderr)
        st.sidebar.warning(f"⚠️ 關鍵字重寫失敗 (將使用原句檢索): {e}")

    return latest_query

def chinese_tokenizer(text):
    """
    雙軌聯合分詞器 (Hybrid Tokenizer):
    結合 jieba 切詞（中文語意與中/英/數專有名詞）以及單字元切分（中文字元防切碎與高容錯兜底）。
    這能保證在 BM25 檢索中兼顧精確度 (Precision) 與召回率 (Recall)。
    """
    import re
    import jieba

    text = text.lower()

    # 軌道一：使用 jieba 切詞，並去除空格
    jieba_words = [w.strip() for w in jieba.cut(text, cut_all=False) if w.strip()]

    # 軌道二：中文字元單字拆分 (提供模糊檢索與容錯兜底)
    char_words = re.findall(r'[\u4e00-\u9fff]', text)

    return jieba_words + char_words

def sanitize_streamlit_markup(text):
    """
    自動校正 Streamlit 標記格式，將誤用的全形冒號（如 ：blue[）或多餘空格（如 : blue[）
    修正為標準的半形冒號與緊貼格式（如 :blue[），確保顏色正確渲染。
    同時自動在引文區塊（> **:green[...]**）前後加入空行，避免 Markdown 解析器將普通內文誤判為引文的一部分。
    並修復顏色標籤內巢狀中括號（如 [專6]）導致 Streamlit 顏色渲染中斷、回退為預設顏色的問題。
    """
    if not text:
        return text
    # 1. 修正顏色標籤冒號與空格
    pattern_color = r'[：:]\s*(blue|orange|green|red)\s*\['
    text = re.sub(pattern_color, r':\1[', text)

    # 2. 修正顏色標籤內部的巢狀中括號，將內層中括號替換為全形［］，避免 Streamlit 提早關閉標籤
    colors = ['blue', 'orange', 'green', 'red']
    for color in colors:
        start_tag = f":{color}["
        start_idx = 0
        while True:
            start_idx = text.find(start_tag, start_idx)
            if start_idx == -1:
                break

            bracket_count = 1
            content_start = start_idx + len(start_tag)
            i = content_start
            while i < len(text) and bracket_count > 0:
                if text[i] == '[':
                    bracket_count += 1
                elif text[i] == ']':
                    bracket_count -= 1
                i += 1

            if bracket_count == 0:
                # 找到外層閉合 ]
                content = text[content_start : i - 1]
                sanitized_content = content.replace('[', '［').replace(']', '］')
                text = text[:content_start] + sanitized_content + text[i - 1:]
                start_idx = content_start + len(sanitized_content) + 1
            else:
                start_idx += len(start_tag)

    # 3. 修正引用區塊前後換行
    # 確保普通文字後面的引用區塊有空行隔開
    pattern_quote_start = r'([^\n])\r?\n(> \*\*:green\[)'
    text = re.sub(pattern_quote_start, r'\1\n\n\2', text)

    # 確保引用區塊結束後，與普通文字之間有空行隔開
    pattern_quote_end = r'(> \*\*:green\[.*?\]\*\*)\r?\n([^\r\n>])'
    text = re.sub(pattern_quote_end, r'\1\n\n\2', text)

    # 4. 移除被誤放在引用區塊（>）內的橘色/藍色來源標記的 > 前綴，以防止其被 Markdown 誤判渲染為引文
    text = re.sub(r'^>\s*(\*\*?:orange\[)', r'\1', text, flags=re.MULTILINE)
    text = re.sub(r'^>\s*(\*\*?:blue\[)', r'\1', text, flags=re.MULTILINE)

    return text

def reciprocal_rank_fusion(vector_results, bm25_results, k_rrf=60):
    """
    實作 RRF (Reciprocal Rank Fusion) 融合演算法，將向量與關鍵字檢索結果以最優權重進行合併重排。
    """
    rrf_scores = {}
    doc_map = {}

    for item in vector_results:
        doc_map[item["id"]] = (item["document"], item["metadata"])
    for item in bm25_results:
        doc_map[item["id"]] = (item["document"], item["metadata"])

    for rank, item in enumerate(vector_results):
        doc_id = item["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k_rrf + (rank + 1))

    for rank, item in enumerate(bm25_results):
        doc_id = item["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k_rrf + (rank + 1))

    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    merged_results = []
    for doc_id, score in sorted_docs:
        doc, meta = doc_map[doc_id]
        merged_results.append({
            "id": doc_id,
            "document": doc,
            "metadata": meta,
            "rrf_score": score
        })
    return merged_results

def gemini_rerank(gemini_client, model_name, query, candidates, top_n=4):
    """
    使用 Gemini API 對混合檢索的候選片段進行二階段相關度重排，
    回傳與使用者問題最精準相關的 top_n 個片段，節省 Token 並提升精確度。
    """
    if not candidates:
        return []
    if len(candidates) <= top_n:
        return candidates

    # 格式化候選清單
    candidate_prompts = []
    for idx, cand in enumerate(candidates):
        candidate_prompts.append(f"[ID: {idx}]\n內容: {cand['document']}")

    candidate_str = "\n\n".join(candidate_prompts)

    prompt = f"""
你是一個精準的資訊檢索與相關度排序專家。
請分析下方的【使用者問題】與【候選法規/公文片段清單】，並從中篩選出「最能回答使用者問題」且「最相關」的片段，依相關度從高到低排序，最多選擇 {top_n} 個。

【篩選守則】
1. 僅保留真正與問題相關的片段。若完全無關，請不要選。
2. 依相關程度由高到低排序。
3. 為了節省傳遞給後續 LLM 的 Token，請務必只挑選最精準的 top {top_n} 個以內。
4. **輸出格式限制**：你必須「只」輸出一個 JSON 格式的整數陣列（例如：`[1, 0, 5, 2]`），代表所選片段的 [ID] 排序。不要有任何說明、標題、前綴或引言。

---
【使用者問題】：
{query}

---
【候選法規/公文片段清單】：
{candidate_str}

---
【排序後的 JSON 陣列】：
"""
    try:
        response = gemini_client.models.generate_content(
            model=model_name.replace("models/", ""),
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0)
        )
        response_text = response.text.strip()

        # 使用正規表達式匹配最外層的 JSON 陣列 (例如 [0, 1, 2])
        match = re.search(r'\[\s*\d+\s*(?:,\s*\d+\s*)*\]', response_text)
        if match:
            import json
            chosen_ids = json.loads(match.group(0))
            # 確保 ID 有效且在範圍內
            valid_ids = [cid for cid in chosen_ids if isinstance(cid, int) and 0 <= cid < len(candidates)]
            reranked_candidates = [candidates[cid] for cid in valid_ids[:top_n]]
            if reranked_candidates:
                return reranked_candidates
    except Exception as e:
        import sys
        print(f"Gemini reranking failed for model {model_name}: {e}", file=sys.stderr)
        st.sidebar.warning(f"⚠️ 二階段重排失敗 (將直接使用混合檢索結果): {e}")

    return candidates[:top_n]

# --- RAG 優化輔助函數一：結構化切片器 ---
def layout_aware_split(text, chunk_size=800, chunk_overlap=150):
    """
    依據台灣法規公文常見的結構特徵（章、條、清單）進行結構化切分，
    確保切出來的片段語意完整，不會將單一法規限制從中斬斷。
    """
    import re
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    # 配對：\n 第一章、\n 第一條、\n 一、 等段落開頭
    pattern = r'(\n(?:第[一二三四五六七八九十百千]+章|[一二三四五六七八九十百千]+、|第[一二三四五六七八九十百千]+條)\s*)'
    parts = re.split(pattern, text)

    # 重新重組，若 re.split 分割出分隔字串，將其與後續文字拼接
    sections = []
    current_sec = ""
    i = 0
    while i < len(parts):
        part = parts[i]
        if re.match(pattern, part):
            if current_sec.strip():
                sections.append(current_sec)
            current_sec = part
            if i + 1 < len(parts):
                current_sec += parts[i+1]
                i += 1
        else:
            current_sec += part
        i += 1
    if current_sec.strip():
        sections.append(current_sec)

    chunks = []
    char_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    current_chunk = ""
    for sec in sections:
        sec_len = len(sec)
        # 如果單一條文/章節極大，超過 chunk_size，退回使用字數切片器
        if sec_len > chunk_size:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
                current_chunk = ""
            sub_chunks = char_splitter.split_text(sec)
            chunks.extend(sub_chunks)
        else:
            # 如果合併此條文後仍在 chunk_size 範圍內，則進行合併
            if len(current_chunk) + sec_len <= chunk_size:
                current_chunk += sec
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = sec

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks

# --- RAG 優化輔助函數二：脈絡注入器 ---
def enrich_chunk_context(chunk_text, filename, page, level_desc, page_text):
    """
    在切片前端注入文件來源、實體頁碼、法規層級以及最近的上層章節脈絡，
    確保 Embedding 向量與 BM25 檢索字詞具有全局語意，防止 Lost in the Middle 效應。
    """
    import re

    # 尋找此切片在此頁面文字中，上方最近的「第X章」標題作為上層章節脈絡
    chunk_start_idx = page_text.find(chunk_text[:30])
    parent_chapter = ""
    if chunk_start_idx != -1:
        text_before_chunk = page_text[:chunk_start_idx]
        # 配對例如：第一章 計畫申請、第十章 附則
        chapters = re.findall(r'(第[一二三四五六七八九十]+章\s*[^\n\r]+)', text_before_chunk)
        if chapters:
            parent_chapter = chapters[-1].strip()

    header = f"【來源文件：{filename} | 頁碼：第 {page} 頁 | 類別：{level_desc}】\n"
    if parent_chapter:
        header += f"上層章節：{parent_chapter}\n"
    header += "---\n"

    return header + chunk_text

# --- RAG 優化輔助函數三：多模態 PDF 智慧解析器 ---
def multimodal_parse_page(gemini_client, model_name, pdf_reader, page_num, raw_text):
    """
    智慧判斷該頁面是否包含表格或複雜格式。
    若是，呼叫 Gemini 多模態 API 解析單一頁面為高品質 Markdown 表格與文字；
    若否，直接回傳本地已讀取的 NFKC 文字，以將 API 消耗降到最低。
    """
    import io
    import re
    from pypdf import PdfWriter
    from google.genai import types

    # 1. 表格/圖片型頁面偵測邏輯
    has_table = False
    clean_raw = raw_text.strip()

    # A. 頁面無數位文字（如掃描型 PDF / 圖片 PDF 頁面）
    # 對於已有數位文字的數位 PDF（即使含表格），local PdfReader 提取出的排版通常已能做基本檢索。
    # 為避免在啟動載入 21 份法規時，因為過度調用 Gemini 多模態 API 而觸發免費版 5/15 RPM 的限流限制，
    # 這裡我們將多模態解析嚴格限制在「完全沒有或極少數位文字」的掃描頁面。
    if len(clean_raw) < 50:
        has_table = True

    if not has_table or not gemini_client:
        return raw_text

    # 2. 單頁 PDF 提取與多模態解析 (加入指數退避重試機制，提高對 503/429 錯誤的容錯度)
    import time
    max_retries = 3
    retry_delay = 20.0  # 429 多為每分鐘限流，2 秒重試必失敗；20→40 秒能跨過窗口

    for attempt in range(max_retries):
        try:
            writer = PdfWriter()
            writer.add_page(pdf_reader.pages[page_num - 1])
            page_bytes_io = io.BytesIO()
            writer.write(page_bytes_io)
            page_bytes = page_bytes_io.getvalue()

            prompt = (
                f"你是一個專業的公文與法規解析專家。請分析這頁 PDF 內容（第 {page_num} 頁），"
                "將其轉換為格式正確、結構清晰的中文 Markdown。\n\n"
                "【格式規範】：\n"
                "1. 必須將當中的表格完整轉換為標準的 Markdown Table 格式，確保欄位對齊與數據完整。\n"
                "2. 如果包含流程圖或多層級清單，請將流程步驟或層級整理為結構化列表。\n"
                "3. 保持文字與原意 100% 相同。直接輸出解析後的 Markdown 內容，不要包含 any markdown code block（如 ```markdown）或額外的前言或解釋。"
            )

            response = gemini_client.models.generate_content(
                model=model_name.replace("models/", ""),
                contents=[
                    types.Part.from_bytes(data=page_bytes, mime_type="application/pdf"),
                    prompt
                ]
            )
            # 防呆：安全過濾或空回應時 response.text 可能為 None，不可直接 .strip()
            markdown_text = (response.text or "").strip()
            if markdown_text:
                return markdown_text
        except Exception as e:
            err_str = str(e)
            # 若為 503 (高負載) 或 429 (超載限流) 錯誤，進行等待重試
            if attempt < max_retries - 1 and any(code in err_str for code in ["503", "429", "RESOURCE_EXHAUSTED", "UNAVAILABLE"]):
                import sys
                print(f"Page {page_num} parse attempt {attempt+1} failed ({err_str.strip()}), retrying in {retry_delay}s...", file=sys.stderr)
                time.sleep(retry_delay)
                retry_delay *= 2.0  # 指數退避 (Exponential Backoff)
            else:
                import sys
                print(f"Multimodal parse failed for page {page_num} after {attempt+1} attempts: {e}", file=sys.stderr)
                break

    return raw_text


def batch_index_pdfs(pdf_paths_with_levels, collection, semantic_splitter):
    """
    批次處理多個 PDF 檔案，將所有切片合併後一次性寫入向量資料庫，
    以將 API 呼叫次數降到最低（如原本 21 次呼叫降為 1~2 次），徹底避免 429 流量限制。
    """
    import os
    from pypdf import PdfReader
    import sys
    import unicodedata

    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []
    if "pdf_pages" not in st.session_state:
        st.session_state.pdf_pages = {}

    all_documents = []
    all_metadatas = []
    all_ids = []
    files_indexed_this_run = []

    # 1. 第一階段：篩選出真正需要索引的檔案，並預先載入 PDF 頁面文字
    for pdf_path, level in pdf_paths_with_levels:
        filename = os.path.basename(pdf_path)
        # 對檔名進行 Unicode NFKC 標準化，以相容相容字元（如 理 -> 理）
        filename = unicodedata.normalize('NFKC', filename)

        # 檢查是否已載入過快取
        if filename in st.session_state.indexed_files:
            continue

        # 檢查是否已存在於 Chroma 向量資料庫中
        try:
            existing = collection.get(where={"source": filename}, limit=1)
            if existing and existing.get("ids"):
                st.session_state.indexed_files.append(filename)
                # 從本地檔案快速載入頁面文字至快取，供對照閱讀器使用 (本地端 CPU 運作，不呼叫 API)
                reader = PdfReader(pdf_path)
                st.session_state.pdf_pages[filename] = {}
                for page_num, page in enumerate(reader.pages):
                    raw_text = page.extract_text() or ""
                    st.session_state.pdf_pages[filename][page_num + 1] = unicodedata.normalize('NFKC', raw_text)
                continue
        except Exception:
            pass

        # 讀取並準備切片
        try:
            reader = PdfReader(pdf_path)
            st.session_state.pdf_pages[filename] = {}

            # 決定法規描述層級
            level_desc = "國家級法規" if level == "national" else "校內規範" if level == "school" else "自訂資料"

            # 使用全域/預載模型（如果可行的話，或降級）
            cur_bg_model = bg_model if 'bg_model' in locals() else selected_model

            # 逐頁讀取、智慧判斷是否呼叫多模態解析、並進行結構化分詞與脈絡注入
            page_docs = []
            page_metadatas = []
            page_ids = []
            chunk_idx = 0

            for page_num in range(1, len(reader.pages) + 1):
                raw_text = reader.pages[page_num - 1].extract_text() or ""
                # NFKC 標準化處理
                raw_text = unicodedata.normalize('NFKC', raw_text)

                # 呼叫多模態解析（針對表格、流程圖、或掃描型頁面進行智慧辨識與轉 Markdown）
                parsed_text = multimodal_parse_page(gemini_client, cur_bg_model, reader, page_num, raw_text)

                # 快取網頁對照閱讀器所需要的純文字/Markdown
                st.session_state.pdf_pages[filename][page_num] = parsed_text

                if parsed_text.strip():
                    # 採用結構化切片器進行分割 (依據章節、條文邊界切割)
                    chunks = layout_aware_split(parsed_text)
                    for chunk in chunks:
                        clean_chunk = chunk.strip()
                        if len(clean_chunk) > 10:
                            # 注入全域脈絡
                            enriched_chunk = enrich_chunk_context(clean_chunk, filename, page_num, level_desc, parsed_text)

                            all_documents.append(enriched_chunk)
                            all_metadatas.append({
                                "source": filename,
                                "page": page_num,
                                "level": level
                            })
                            all_ids.append(f"default_{level}_{filename}_semantic_{chunk_idx}")
                            chunk_idx += 1

            files_indexed_this_run.append(filename)
        except Exception as e:
            print(f"Failed to read/prepare PDF {pdf_path}: {e}", file=sys.stderr)

    # 2. 第二階段：將收集到的所有切片分批（每批最多 1000 個，安全限額）寫入 Chroma
    # 這樣一來，21 個檔案最多只會產生 1~2 次的 Embedding API 呼叫！
    if all_documents:
        batch_size = 1000
        for i in range(0, len(all_documents), batch_size):
            batch_docs = all_documents[i : i + batch_size]
            batch_meta = all_metadatas[i : i + batch_size]
            batch_ids = all_ids[i : i + batch_size]
            try:
                collection.add(documents=batch_docs, metadatas=batch_meta, ids=batch_ids)
            except Exception as e:
                print(f"Failed to add batch {i//batch_size} to Chroma: {e}", file=sys.stderr)

        # 成功寫入後，將檔案標記為已載入
        for filename in files_indexed_this_run:
            st.session_state.indexed_files.append(filename)

        # 清除 BM25 快取，確保加入新文件後重建
        if "bm25" in st.session_state:
            st.session_state.bm25 = None
        if "bm25_data" in st.session_state:
            st.session_state.bm25_data = None

# 在 session_state 中初始化每個 Session 獨立的 ChromaDB 向量庫，確保多會話安全隔離
if api_key and gemini_client:
    if "chroma_collection" not in st.session_state:
        # 建立與此用戶 API 金鑰關聯的 Gemini 向量生成器
        emb_fn = GeminiEmbeddingFunction(gemini_client)

        if is_premium:
            # 付費版使用本地持久化儲存客戶端
            os.makedirs(os.path.join("premium_user_data", "chromadb"), exist_ok=True)
            chroma_client = chromadb.PersistentClient(path=os.path.join("premium_user_data", "chromadb"))
        else:
            # 免費版也使用本地持久化儲存客戶端，避免每次重置或重新整理時都需要重新對 21 份預設法規調用 Embedding API
            os.makedirs(os.path.join("free_user_data", "chromadb"), exist_ok=True)
            chroma_client = chromadb.PersistentClient(path=os.path.join("free_user_data", "chromadb"))

        st.session_state.chroma_collection = chroma_client.get_or_create_collection(
            name="school_regs_gemini",
            embedding_function=emb_fn
        )

collection = st.session_state.chroma_collection if "chroma_collection" in st.session_state else None

# 確保快取與索引狀態變數在 Session 中已初始化
if "pdf_pages" not in st.session_state:
    st.session_state.pdf_pages = {}
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

# 預載預設法規子目錄 (national / school) ── 移至 if 區塊外，以防 Session 快取建立後才放入檔案導致未被讀取
if api_key and gemini_client and collection is not None:
    import glob
    # 讀取 national 與 school 規章
    national_pdfs = glob.glob(os.path.join("default_regs", "national", "*.pdf"))
    school_pdfs = glob.glob(os.path.join("default_regs", "school", "*.pdf"))

    # 合併為 list 進行批次處理，降低 API 呼叫次數
    pdfs_to_process = [(p, "national") for p in national_pdfs] + [(p, "school") for p in school_pdfs]
    batch_index_pdfs(pdfs_to_process, collection, semantic_splitter)

def render_checklist_tabs(checklist_data, msg_idx):
    if not checklist_data:
        return
    st.markdown("📋 **智慧報帳執行清單與用途建議**")
    funds = list(checklist_data.keys())
    if not funds:
        return
    tabs = st.tabs(funds)
    for idx, fund_name in enumerate(funds):
        with tabs[idx]:
            data = checklist_data[fund_name]

            # 1. 步驟清單
            st.markdown("🛠️ **執行步驟：**")
            for step_idx, step in enumerate(data.get("checklist", [])):
                st.checkbox(step, key=f"check_{msg_idx}_{idx}_{step_idx}")

            # 2. 經費用途建議
            st.markdown("📝 **經費用途說明建議（一鍵複製）：**")
            for draft_idx, draft in enumerate(data.get("purpose_drafts", [])):
                st.code(draft, language="markdown")


# --- 4. 定義彈出式對照閱讀器 (Modal Dialog) ---
@st.dialog("📖 原始文件對照閱讀器", width="large")
def show_reference_dialog(source, page_num, chunk_text):
    # 初始化/覆寫對話視窗內的翻頁快取與定位
    if "dialog_page" not in st.session_state or st.session_state.get("dialog_source") != source:
        st.session_state.dialog_page = page_num
        st.session_state.dialog_source = source
        st.session_state.dialog_chunk = chunk_text

    page = st.session_state.dialog_page
    chunk = st.session_state.dialog_chunk

    if "pdf_pages" in st.session_state and source in st.session_state.pdf_pages:
        pages_dict = st.session_state.pdf_pages[source]
        max_page = max(pages_dict.keys()) if pages_dict else 1

        # 防呆
        page = max(1, min(page, max_page))
        st.session_state.dialog_page = page

        # 導覽控制列
        col1, col2, col3 = st.columns([1, 2, 1])
        if col1.button("◀ 上一頁", disabled=(page <= 1), use_container_width=True, key="dlg_prev_btn"):
            st.session_state.dialog_page = page - 1
            st.session_state.dialog_chunk = ""  # 翻頁時清除高亮，方便閱讀全頁
            st.rerun()

        col2.markdown(f"<h5 style='text-align: center; margin-top: 5px; color: #0284c7;'>第 {page} / {max_page} 頁</h5>", unsafe_allow_html=True)

        if col3.button("下一頁 ▶", disabled=(page >= max_page), use_container_width=True, key="dlg_next_btn"):
            st.session_state.dialog_page = page + 1
            st.session_state.dialog_chunk = ""  # 翻頁時清除高亮
            st.rerun()

        # 取得本頁完整文字
        full_text = pages_dict.get(page, "（此頁無文字內容）")

        # 進行高亮標記
        highlighted_html = full_text
        if chunk:
            def highlight_text(full, target):
                if not target:
                    return full
                if target in full:
                    return full.replace(
                        target,
                        f'<mark style="background-color: #ffeb3b; color: #1e293b; padding: 2px 4px; border-radius: 4px; font-weight: bold;">{target}</mark>'
                    )
                # 段落切片局部對齊
                sentences = [s.strip() for s in target.split('\n') if len(s.strip()) > 8]
                result = full
                for sentence in sentences:
                    if sentence in result:
                        result = result.replace(
                            sentence,
                            f'<mark style="background-color: #ffeb3b; color: #1e293b; padding: 2px 4px; border-radius: 4px; font-weight: bold;">{sentence}</mark>'
                        )
                return result
            highlighted_html = highlight_text(full_text, chunk)

        st.markdown(f"📄 **當前文件：** `{source}`")
        st.markdown(
            f'<div class="document-viewer" style="height: 480px; max-height: 480px;">{highlighted_html}</div>',
            unsafe_allow_html=True
        )
    else:
        st.error("找不到該文件的快取內容。")


# --- 5. PDF 檔案上傳、切片建庫與同步邏輯 ---
if api_key and gemini_client:
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []
    if "pdf_pages" not in st.session_state:
        st.session_state.pdf_pages = {}

    # --- A. 偵測與同步刪除：若檔案已被使用者移除，則從快取與向量庫中刪除 ---
    # 取得預載的預設法規名稱清單，避免誤刪這些系統內建規章
    import glob
    import unicodedata
    default_filenames = [unicodedata.normalize('NFKC', os.path.basename(p)) for p in glob.glob(os.path.join("default_regs", "*", "*.pdf"))]

    uploaded_file_names = [unicodedata.normalize('NFKC', f.name) for f in uploaded_files] if uploaded_files else []

    files_to_remove = []
    for f_name in st.session_state.indexed_files:
        # 只對「非預載法規」且「不再使用者上傳清單中」的檔案進行刪除同步
        if f_name not in default_filenames and f_name not in uploaded_file_names:
            files_to_remove.append(f_name)

    if files_to_remove:
        for f_name in files_to_remove:
            with st.spinner(f"正在從 RAG 知識庫中移除【{f_name}】..."):
                # 從此對話會話的向量資料庫中移除該文檔的所有向量
                collection.delete(where={"source": f_name})
                # 清除頁碼快取
                if f_name in st.session_state.pdf_pages:
                    del st.session_state.pdf_pages[f_name]
                st.session_state.indexed_files.remove(f_name)
            st.toast(f"🗑️ 已從知識庫移除【{f_name}】")
        # 清除 BM25 快取，強迫下次查詢時重建
        if "bm25" in st.session_state:
            st.session_state.bm25 = None
        if "bm25_data" in st.session_state:
            st.session_state.bm25_data = None
        st.rerun()

    # --- B. 偵測與同步新增：將新上傳的檔案切片建庫 ---
    if uploaded_files and is_premium:
        new_files_indexed = False
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.indexed_files:
                new_files_indexed = True

                # 重設檔案讀取位置以防讀過
                uploaded_file.seek(0)
                file_bytes = uploaded_file.read()
                filename = uploaded_file.name
                import unicodedata
                filename = unicodedata.normalize('NFKC', filename)
                lower_name = filename.lower()

                with st.spinner(f"正在分析並處理【{filename}】..."):
                    # 1. 處理圖片類檔案 (png, jpg, jpeg)
                    if lower_name.endswith(('.png', '.jpg', '.jpeg')):
                        try:
                            # 呼叫 Gemini 進行多模態 OCR
                            mime_type = "image/png" if lower_name.endswith('.png') else "image/jpeg"
                            response = gemini_client.models.generate_content(
                                model=selected_model.replace("models/", ""),
                                contents=[
                                    types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
                                    "你是一個專業的 OCR 文字辨識與公文處理助手。請辨識這張圖片中的所有文字，並以結構化、易讀的排版完整輸出所有內容（包含品項、金額、抬頭、統編、公文內容等）。不要遺漏任何資訊。"
                                ]
                            )
                            extracted_text = response.text.strip()
                            extracted_text = unicodedata.normalize('NFKC', extracted_text)
                            if extracted_text:
                                # 寫入頁碼快取，模擬第 1 頁
                                st.session_state.pdf_pages[filename] = {1: extracted_text}
                                # 語意切片
                                lc_docs = semantic_splitter.create_documents([extracted_text])
                                documents = [doc.page_content for doc in lc_docs if len(doc.page_content.strip()) > 10]
                                if documents:
                                    metadatas = [{"source": filename, "page": 1, "level": "custom"} for _ in documents]
                                    ids = [f"{filename}_img_semantic_{i}" for i in range(len(documents))]
                                    collection.add(documents=documents, metadatas=metadatas, ids=ids)
                                    st.session_state.indexed_files.append(filename)
                                    st.toast(f"📸 成功完成圖片【{filename}】的 OCR 辨識與建庫！")
                        except Exception as e:
                            st.sidebar.error(f"圖片【{filename}】OCR 辨識失敗: {e}")

                    # 2. 處理 PDF 類檔案
                    elif lower_name.endswith('.pdf'):
                        reader = PdfReader(uploaded_file)
                        st.session_state.pdf_pages[filename] = {}

                        documents = []
                        metadatas = []
                        ids = []
                        chunk_idx = 0

                        # 決定背景處理所採用的模型
                        cur_bg_model = bg_model if 'bg_model' in locals() else selected_model

                        # 逐頁處理與切片
                        for page_num in range(1, len(reader.pages) + 1):
                            raw_text = reader.pages[page_num - 1].extract_text() or ""
                            # NFKC 標準化處理
                            raw_text = unicodedata.normalize('NFKC', raw_text)

                            # 智慧多模態分析判定與處理
                            parsed_text = multimodal_parse_page(gemini_client, cur_bg_model, reader, page_num, raw_text)

                            # 快取閱讀器文本
                            st.session_state.pdf_pages[filename][page_num] = parsed_text

                            if parsed_text.strip():
                                chunks = layout_aware_split(parsed_text)
                                for chunk in chunks:
                                    clean_chunk = chunk.strip()
                                    if len(clean_chunk) > 10:
                                        # 注入脈絡前綴
                                        enriched_chunk = enrich_chunk_context(clean_chunk, filename, page_num, "自訂資料", parsed_text)

                                        documents.append(enriched_chunk)
                                        metadatas.append({
                                            "source": filename,
                                            "page": page_num,
                                            "level": "custom"
                                        })
                                        ids.append(f"{filename}_semantic_{chunk_idx}")
                                        chunk_idx += 1

                        if documents:
                            collection.add(documents=documents, metadatas=metadatas, ids=ids)
                            st.session_state.indexed_files.append(filename)
                            st.toast(f"📄 成功完成【{filename}】的智慧切片與建庫！")

        if new_files_indexed:
            # 清除 BM25 快取，強迫下次查詢時重建
            if "bm25" in st.session_state:
                st.session_state.bm25 = None
            if "bm25_data" in st.session_state:
                st.session_state.bm25_data = None
            st.rerun()




# 注入自訂 CSS 樣式以提升介面美感
st.markdown(
    """
    <style>
    /* Chat bubble aesthetics */
    .stChatMessage {
        border-radius: 12px !important;
        border: 1px solid rgba(0, 0, 0, 0.05) !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.03), 0 2px 4px -1px rgba(0, 0, 0, 0.02) !important;
        margin-bottom: 12px !important;
    }

    /* Document Viewer styling */
    .document-viewer {
        background-color: #f8fafc;
        color: #0f172a;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #e2e8f0;
        overflow-y: auto;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
        line-height: 1.8;
        white-space: pre-wrap;
        font-size: 14px;
        box-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.03);
    }

    /* 整合上傳按鈕至對話框樣式 (Gemini 風格) */

    /* 確保 stChatInput 內部輸入框容器為相對定位，且溢出可見以防預覽卡片被剪裁 */
    div[data-testid="stChatInput"] [role="presentation"],
    div[data-testid="stChatInput"] div:has(> textarea) {
        position: relative !important;
        overflow: visible !important;
    }

    /* 調整 chat input 的左側 padding，為 + 按鈕留出空間 */
    div[data-testid="stChatInput"] textarea {
        padding-left: 46px !important;
    }

    /* 預設在主畫面的 stFileUploader，尚未被移入 stChatInput 時，將其隱藏 (防閃爍) */
    div[data-testid="block-container"] div[data-testid="stFileUploader"]:not(div[data-testid="stChatInput"] div[data-testid="stFileUploader"]) {
        position: fixed !important;
        bottom: -200px !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }

    /* 當上傳器被移到 stChatInput 內部時的樣式 */
    div[data-testid="stChatInput"] div[data-testid="stFileUploader"] {
        position: absolute !important;
        left: 0 !important;
        right: 0 !important;
        bottom: 0 !important;
        width: auto !important;
        height: 0 !important;
        background: transparent !important;
        border: none !important;
        margin: 0 !important;
        padding: 0 !important;
        z-index: 99999 !important;
        pointer-events: none !important;
    }

    /* 清除 stFileUploader 內部所有包裝層的邊框、背景與間距 (排除已上傳檔案清單 section) */
    div[data-testid="stChatInput"] div[data-testid="stFileUploader"] *:not(section):not(section *) {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    /* 將上傳拖曳區縮小為一個圓形的 + 按鈕 */
    div[data-testid="stChatInput"] div[data-testid="stFileUploader"] div[data-testid="stFileUploaderDropzone"] {
        position: absolute !important;
        left: 8px !important;
        bottom: 8px !important;
        width: 32px !important;
        height: 32px !important;
        min-height: 32px !important;
        padding: 0 !important;
        border: none !important;
        background: transparent !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        pointer-events: auto !important;
        cursor: pointer !important;
    }

    /* 隱藏拖曳區內部的所有預設子元素 (按鈕、文字、圖示等)，只保留隱藏的 file input */
    div[data-testid="stChatInput"] div[data-testid="stFileUploader"] div[data-testid="stFileUploaderDropzone"] > *:not(input) {
        display: none !important;
    }

    /* 繪製 + 按鈕圖示 (仿 Gemini 透明圓形與灰字，Hover 時呈現淺灰背景) */
    div[data-testid="stChatInput"] div[data-testid="stFileUploader"] div[data-testid="stFileUploaderDropzone"]::before {
        content: "＋" !important;
        font-weight: bold !important;
        font-size: 16px !important;
        color: #64748b !important;
        background-color: transparent !important;
        border: none !important;
        border-radius: 50% !important;
        width: 28px !important;
        height: 28px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        cursor: pointer !important;
        transition: background-color 0.2s, color 0.2s !important;
    }
    div[data-testid="stChatInput"] div[data-testid="stFileUploader"] div[data-testid="stFileUploaderDropzone"]:hover::before {
        background-color: #e2e8f0 !important;
        color: #0f172a !important;
    }

    /* 讓已上傳的檔案清單以浮動卡片形式呈呈現現在 chat input 正上方 */
    div[data-testid="stChatInput"] div[data-testid="stFileUploader"] > section {
        position: absolute !important;
        bottom: 100% !important;
        margin-bottom: 12px !important;
        left: 0 !important;
        right: 0 !important;
        width: auto !important;
        z-index: 99998 !important;
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05) !important;
        border-radius: 12px !important;
        padding: 10px 16px !important;
        pointer-events: auto !important;
    }

    /* 網頁底部固定免責聲明 */
    .footer-disclaimer {
        position: fixed;
        bottom: 6px;
        left: 0;
        width: 100%;
        text-align: center;
        color: #64748b;
        font-size: 11px;
        z-index: 99999;
        pointer-events: none;
    }
    </style>
    """,
    unsafe_allow_html=True
)

if not api_key:
    st.info("💡 請先在左側邊欄輸入您的 Gemini API Key 以啟動 RAG 助手服務。")
elif not st.session_state.get("indexed_files"):
    st.info("💡 目前知識庫無文件。請確認 default_regs/ 目錄下有法規 PDF，或者解鎖付費版上傳自訂文件。")
else:
    # 呈現對話紀錄
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg_idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.write(sanitize_streamlit_markup(msg["content"]))

            # 如果是助手的回答且包含 Premium 步驟檢核表，且當前為 Premium 用戶
            if is_premium and msg["role"] == "assistant" and "checklist_data" in msg and msg["checklist_data"]:
                render_checklist_tabs(msg["checklist_data"], msg_idx)

            # 如果是助手的回答且有參考資料，提供彈出對照視窗按鈕
            if msg["role"] == "assistant" and "references" in msg and msg["references"]:
                st.markdown("📍 **原始文件對照**")
                btn_cols = st.columns(len(msg["references"]))
                for idx, ref in enumerate(msg["references"]):
                    btn_label = f"📄 來源 {idx+1}: {ref['source'].split('/')[-1]} (P.{ref['page']})"
                    if btn_cols[idx].button(btn_label, key=f"hist_ref_{msg_idx}_{idx}", use_container_width=True):
                        # 手動設定狀態，並直接開啟 Dialog 視窗
                        st.session_state.dialog_page = ref["page"]
                        st.session_state.dialog_source = ref["source"]
                        st.session_state.dialog_chunk = ref["text"]
                        show_reference_dialog(ref["source"], ref["page"], ref["text"])

    # 呈現對話隨信附加檔案 (僅限 Premium 用戶)
    attachment_text = ""
    attachment_name = ""

    if is_premium:
        # 整合於輸入框左方的隱藏標籤上傳器
        uploaded_attachment = st.file_uploader(
            "上傳隨信附件",
            type=["png", "jpg", "jpeg", "pdf", "txt"],
            key="chat_attachment_uploader",
            label_visibility="collapsed"
        )

        # JavaScript DOM 搬移元件 (僅限 Premium 用戶)
        import streamlit.components.v1 as components
        components.html(
            """
            <script>
            const runMover = () => {
                try {
                    const doc = window.parent.document;
                    const chatInput = doc.querySelector('div[data-testid="stChatInput"]');
                    // Target ONLY the main section/block-container uploader to avoid touching the sidebar uploader
                    const fileUploader = doc.querySelector('section.main div[data-testid="stFileUploader"]') || doc.querySelector('div[data-testid="block-container"] div[data-testid="stFileUploader"]');

                    if (chatInput && fileUploader) {
                        const textarea = chatInput.querySelector('textarea');
                        // Find the styled wrapper box (presentation role) or fallback to textarea parent
                        const container = chatInput.querySelector('[role="presentation"]') || (textarea ? textarea.parentElement : chatInput);
                        if (container && !container.contains(fileUploader)) {
                            container.insertBefore(fileUploader, container.firstChild);
                            console.log("Moved file uploader inside chat input styled container");
                        }
                    }
                } catch (e) {
                    console.error("Error in runMover:", e);
                }
            };
            setInterval(runMover, 100);
            </script>
            """,
            height=0,
            width=0
        )

        if uploaded_attachment is not None:
            # 判斷是否需要重新解析
            if st.session_state.get("last_attachment_name") != uploaded_attachment.name:
                with st.spinner(f"正在智慧解析附件【{uploaded_attachment.name}】..."):
                    try:
                        file_ext = uploaded_attachment.name.split(".")[-1].lower()
                        extracted_text = ""

                        if file_ext == "txt":
                            extracted_text = uploaded_attachment.read().decode("utf-8", errors="ignore")
                        elif file_ext == "pdf":
                            # 本地解析 PDF 以節省 Token 與防止限流
                            from pypdf import PdfReader
                            pdf_r = PdfReader(uploaded_attachment)
                            for page_idx in range(len(pdf_r.pages)):
                                page_txt = pdf_r.pages[page_idx].extract_text() or ""
                                extracted_text += f"\n[PAGE_{page_idx+1}]\n" + page_txt
                        elif file_ext in ["png", "jpg", "jpeg"]:
                            # 影像類調用 Gemini Vision 進行結構化 OCR
                            mime_type = "image/png" if file_ext == "png" else "image/jpeg"
                            # 重設讀取點
                            uploaded_attachment.seek(0)
                            img_bytes = uploaded_attachment.read()

                            response = gemini_client.models.generate_content(
                                model=selected_model.replace("models/", ""),
                                contents=[
                                    types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                                    "你是一個專業的 OCR 文字辨識與公文處理助手。請辨識這張圖片中的所有文字，並以結構化、易讀的排版完整輸出所有內容（包含品項、金額、抬頭、統編、公文內容等）。不要遺漏任何資訊。"
                                ]
                            )
                            extracted_text = response.text.strip()

                        # 進行 NFKC 標準化，避免編碼 mismatch
                        import unicodedata
                        st.session_state.current_attachment_text = unicodedata.normalize('NFKC', extracted_text)
                        st.session_state.current_attachment_name = uploaded_attachment.name
                        st.session_state.last_attachment_name = uploaded_attachment.name
                        st.toast(f"✅ 附件【{uploaded_attachment.name}】解析完成！已載入對話暫存中。")
                    except Exception as err:
                        st.error(f"附件解析失敗: {err}")
                        st.session_state.current_attachment_text = ""
                        st.session_state.current_attachment_name = ""
                        st.session_state.last_attachment_name = ""

            # 取得目前的快取內容
            attachment_text = st.session_state.get("current_attachment_text", "")
            attachment_name = st.session_state.get("current_attachment_name", "")
        else:
            # 清除狀態
            st.session_state.current_attachment_text = ""
            st.session_state.current_attachment_name = ""
            st.session_state.last_attachment_name = ""

    # 使用者發問
    if user_query := st.chat_input("請輸入您的問題..."):
        with st.chat_message("user"):
            st.write(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})

        # 【RAG 核心步驟 1：二階段混合檢索與重排 (Two-Stage Hybrid Search & Gemini Rerank)】
        with st.spinner("正在進行混合檢索並計算最相關的法規條文..."):
            # 第一階段：檢索較多候選片段 (Top 15)
            k_num = 15

            # 取得對話歷史文本 (最近 3 回合，排除最新剛加入的 user_query)
            history_text = ""
            recent_history_messages = st.session_state.messages[-7:-1] if len(st.session_state.messages) >= 2 else []
            if recent_history_messages:
                history_text = "\n".join([
                    f"{'使用者' if m['role']=='user' else '助手'}: {m['content']}"
                    for m in recent_history_messages
                ])

            # 確定背景處理所採用的模型 (完全跟隨使用者所選定的模型，避免因硬編碼的背景模型每日額度太低而爆量)
            bg_model = selected_model

            # 呼叫 Query Condensation 進行查詢重寫
            if enable_condensation:
                search_query = get_standalone_query(gemini_client, bg_model, history_text, user_query)
            else:
                search_query = user_query

            # 對檢索詞進行 Unicode NFKC 標準化以相容相容字元 (如 理 -> 理)
            import unicodedata
            search_query = unicodedata.normalize('NFKC', search_query)

            # 在 UI 呈現檢索關鍵字，提高系統透明度
            st.caption(f"🔍 檢索關鍵字：`{search_query}`")

            # A. 向量檢索 (Dense Vector Search)
            results = collection.query(query_texts=[search_query], n_results=k_num)
            retrieved_chunks = results['documents'][0]
            retrieved_metadata = results['metadatas'][0]
            retrieved_ids = results['ids'][0]

            vector_results = []
            for doc_id, doc, meta in zip(retrieved_ids, retrieved_chunks, retrieved_metadata):
                vector_results.append({
                    "id": doc_id,
                    "document": doc,
                    "metadata": meta
                })

            # 【實驗儀表】向量通道獨立輸出（RRF 之前）
            st.caption("🔬 向量通道：" + " | ".join(
                f"[{i+1}] {r['metadata'].get('source', '?')} P.{r['metadata'].get('page', '?')}"
                for i, r in enumerate(vector_results)
            ))

            # B. 關鍵字檢索 (Sparse BM25 Search)
            bm25_results = []
            try:
                # 僅在快取不存在或已被清除時重建 BM25 索引
                if "bm25" not in st.session_state or st.session_state.bm25 is None or "bm25_data" not in st.session_state or st.session_state.bm25_data is None:
                    all_data = collection.get(include=["documents", "metadatas"])
                    if all_data and all_data.get("documents"):
                        all_docs = all_data["documents"]
                        all_metadatas = all_data["metadatas"]
                        all_ids = all_data["ids"]

                        tokenized_corpus = [chinese_tokenizer(doc) for doc in all_docs]
                        st.session_state.bm25 = BM25Okapi(tokenized_corpus)
                        st.session_state.bm25_data = {
                            "documents": all_docs,
                            "metadatas": all_metadatas,
                            "ids": all_ids
                        }
                    else:
                        st.session_state.bm25 = None
                        st.session_state.bm25_data = None

                if st.session_state.bm25 is not None:
                    bm25 = st.session_state.bm25
                    bm25_data = st.session_state.bm25_data
                    all_docs = bm25_data["documents"]
                    all_metadatas = bm25_data["metadatas"]
                    all_ids = bm25_data["ids"]

                    tokenized_query = chinese_tokenizer(search_query)
                    doc_scores = bm25.get_scores(tokenized_query)

                    top_indices = np.argsort(doc_scores)[::-1]
                    for idx in top_indices:
                        score = doc_scores[idx]
                        if score > 0:
                            bm25_results.append({
                                "id": all_ids[idx],
                                "document": all_docs[idx],
                                "metadata": all_metadatas[idx],
                                "score": score
                            })
            except Exception as e:
                st.warning(f"關鍵字檢索異常: {e}")

            # 【實驗儀表】BM25 通道獨立輸出（RRF 之前，取前 15）
            st.caption("🔬 BM25通道：" + " | ".join(
                f"[{i+1}] {r['metadata'].get('source', '?')} P.{r['metadata'].get('page', '?')}"
                for i, r in enumerate(bm25_results[:15])
            ))

            # 混合重排 (Reciprocal Rank Fusion - RRF)
            rrf_k = 60
            rrf_scores = {}
            for i, res in enumerate(vector_results):
                rrf_scores[res["id"]] = rrf_scores.get(res["id"], 0) + 1 / (rrf_k + i + 1)
            for i, res in enumerate(bm25_results):
                rrf_scores[res["id"]] = rrf_scores.get(res["id"], 0) + 1 / (rrf_k + i + 1)

            sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

            # 候選池大小：啟用 rerank 時先取 15 個候選交給 LLM 重排，未啟用時直接取 5 個
            candidate_pool_size = 15 if enable_rerank else 5
            top_k_ids = sorted_ids[:candidate_pool_size]

            # 依 ID 取得內容，組裝成候選片段清單（gemini_rerank 期待的格式：含 document 與 metadata 的 dict）
            candidates = []
            if top_k_ids:
                all_data = collection.get(ids=top_k_ids, include=["documents", "metadatas"])
                for doc_id in top_k_ids:
                    doc_idx = all_data['ids'].index(doc_id)
                    candidates.append({
                        "id": doc_id,
                        "document": all_data['documents'][doc_idx],
                        "metadata": all_data['metadatas'][doc_idx]
                    })

            if enable_rerank and candidates:
                # 【實驗儀表】RRF 完整候選池（rerank 前）——用來判斷 GT 片段是「沒進候選池」還是「被重排器淘汰」
                st.caption("🧺 RRF 候選池：" + " | ".join(
                    f"[{i+1}] {c['metadata'].get('source', '?')} P.{c['metadata'].get('page', '?')}"
                    for i, c in enumerate(candidates)
                ))

                # 先存下 RRF 原始名次（id -> 名次），必須在 rerank 覆蓋 candidates 之前做
                rrf_rank_map = {c["id"]: i + 1 for i, c in enumerate(candidates)}

                # 二階段重排：top_n=5 與未啟用組對齊以控制變因；LLM 可能自行少選（過濾行為），記錄於備註欄
                candidates = gemini_rerank(gemini_client, bg_model, search_query, candidates, top_n=5)
                st.caption(f"🔄 已執行二階段重排 (Rerank)：{candidate_pool_size} 個候選 → {len(candidates)} 個片段")

                # 【實驗儀表】重排後順序 + 每個片段的 RRF 原始名次
                st.caption("↕️ 重排變化：" + " | ".join(
                    f"[{i+1}] {c['metadata'].get('source', '?')} P.{c['metadata'].get('page', '?')}（RRF第{rrf_rank_map.get(c['id'], '?')}名）"
                    for i, c in enumerate(candidates)
                ))

            combined_context = []
            references = []
            for idx, cand in enumerate(candidates):
                chunk_text = cand["document"]
                meta = cand["metadata"]
                combined_context.append(f"【來源 {idx+1}】({meta.get('source', 'unknown')} - P.{meta.get('page', 'unknown')}):\n{chunk_text}")
                references.append({
                    "source": meta.get('source'),
                    "page": meta.get('page'),
                    "text": chunk_text
                })

            context_text = "\n\n".join(combined_context)

            # 【實驗儀表】最終送入生成器的片段來源（RRF 版與 Rerank 版皆顯示）
            st.caption("📋 最終片段來源：" + " | ".join(
                f"[{i+1}] {r['source']} P.{r['page']}" for i, r in enumerate(references)
            ))

        # 【RAG 核心步驟 2：Gemini 生成回答】
        with st.chat_message("assistant"):
            with st.spinner("正在為您分析法規與產生回答..."):
                # 整理最近 3 回合的對話歷史，作為上下文記憶傳給模型（共 6 條訊息，排除最新剛加入的 user_query）
                history_context = ""
                recent_messages = st.session_state.messages[-7:-1] if "messages" in st.session_state else []
                if recent_messages:
                    history_context = "\n".join([
                        f"{'使用者' if m['role']=='user' else '專家'}: {m['content']}"
                        for m in recent_messages
                    ])

                # 取得對話隨信附件暫存資訊 (僅限 Premium 用戶)
                attachment_text_val = st.session_state.get("current_attachment_text", "") if is_premium else ""
                attachment_name_val = st.session_state.get("current_attachment_name", "") if is_premium else ""

                attachment_instruction = ""
                if attachment_name_val and attachment_text_val:
                    attachment_instruction = f"""
                ---
                【使用者隨信附加之對話參考文件/憑證內容 ({attachment_name_val})】：
                {attachment_text_val}

                ⚠️ 【憑證審查與智慧稽核特定指示】：
                當使用者附加以上憑證或文件時，你必須主動比對並審核此憑證內容是否符合核銷規範。請進行以下稽核：
                1. 抬頭與統編檢查：如果是發票、收據或交易憑證，檢查買受人抬頭是否為「國立高雄科技大學」，統一編號是否為「76014406」。若字樣不符（如寫成舊校名、抬頭空白）或統編錯誤，請明確以紅字加粗提醒：`⚠️ **:red[【警告】發票之抬頭/統編不符/有漏誤，可能無法直接報銷！]**`。
                2. 憑證合理性與品項分析：分析發票中的品項與金額。如果發現有餐點、飲料、禮品、個人用品等易遭退件品項，請提醒核銷時需檢附對應佐證（例如餐費需檢附「會議簽到簿/簽到表」與「會議記錄」，且限於會議/活動期間內）。
                3. 大額採購限制：若單筆憑證金額超過 10,000 元，提醒動支前應檢附估價單辦理請購。
                4. 財產與物品分類：若憑證品項包含硬體設備、電器、儀器或耐用年限兩年以上且金額超過 10,000 元之物品，提醒需填寫「財物增加單」辦理財產登錄或物品登記。
                5. 結合上述分析與【法規參考條文】，給出該憑證是否能順利核銷的稽核結論與具體建議。
                """

                prompt = f"""
                你是一位親切、專業、極其熟悉大學校園行政與核銷流程的「大學校園法規與核銷實務專家」。
                你的任務是幫助實驗室的研究生 or 助理，解答有關採購、核銷、財產登錄等疑難雜症。

                請結合【對話歷史脈絡】與下方提供的【法規參考條文】來回答使用者的最新問題。為了確保回答的精確度與實用性，請嚴格遵守以下規則：

                1. 凡是回答內容能從【法規參考條文】中找到對應依據者，必須明確標示來源。
                2. 若參考條文為「校內規範」請標註 `**:blue[根據校內規範《檔名》(P.X)]**`；若為「國家級法規」請標註 `**:orange[根據國家級法規《檔名》(P.X)]**`。
                3. 引用法規原文時，請使用引用區塊（行首 `> `）並以綠色字體加粗：`> **:green[「...」]**`。
                4. 若流程在法規中無記載，但屬實務慣例，請於段落前加標籤：`⚠️ **:red[【實務補充提示（上傳文件中查無此具體規定）】]**`。
                5. 嚴格區分分工：學生可進行線上系統請購登錄，但紙本單據的「經辦人/申請人」欄位簽章必須由教授、行政職員或專任助理簽名蓋章。

                {attachment_instruction}

                ---
                【對話歷史脈絡】：
                {history_context if history_context else "(目前為首輪對話，無前文)"}

                ---
                {context_text}

                ---
                【使用者最新問題】：
                {user_query}

                ---
                【你的回答】：
                """

                response_stream = gemini_client.models.generate_content_stream(
                    model=selected_model.replace("models/", ""),
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.7)
                )

                # 使用 Streamlit empty 容器動態更新顯示
                message_placeholder = st.empty()
                full_text = ""

                try:
                    for chunk in response_stream:
                        if chunk.text:
                            full_text += chunk.text
                            message_placeholder.markdown(sanitize_streamlit_markup(full_text))
                except Exception as stream_err:
                    error_msg = str(stream_err)
                    custom_error = f"⚠️ Gemini API 串流生成中斷。\n\n錯誤資訊: {error_msg}"
                    if "gemini-3.5-flash" in error_msg.lower() and "quota" in error_msg.lower():
                        custom_error = (
                            "⚠️ **[額度用盡提示]** 您選取了最新版的 **Gemini 3.5 Flash** 模型，"
                            "但該模型在 Google 免費版 API 金鑰中每天有極為嚴格的額度限制（每日僅限 20 次請求）。\n\n"
                            "👉 **解決方案**：請在左側邊欄將模型切換至 **gemini-1.5-flash** or **gemini-2.0-flash**（每日高達 1,500 次請求），即可立刻恢復正常使用！"
                        )
                    st.error(custom_error)
                    st.session_state.messages.pop()  # 移除最後剛加入的 user 訊息以防歷史記錄污染
                    st.stop()

                # 重新用清洗後的純文字渲染最終回答
                message_placeholder.markdown(sanitize_streamlit_markup(full_text))

                # 【付費版特有功能：雙階段 API 背景生成 Checklist JSON】
                checklist_data = None
                if is_premium:
                    with st.spinner("正在為您規劃智慧步驟檢核與用途草稿..."):
                        try:
                            # 呼叫第二階段非串流生成，產出 Checklist JSON
                            second_prompt = f"""
                            你是一個專業的公文核銷與專案管理助理。
                            請根據使用者的最新問題以及專家給出的法規回覆，為其生成對應的經費來源核銷檢核表與用途說明草稿。
                            你必須依照規定輸出符合格式的 JSON 資料，且必須用特定的 <checklist>...</checklist> 標籤包裹它。

                            注意：
                            1. 輸出 JSON 的格式規範必須嚴格如下，不可有任何偏差，不要用 markdown code block (例如 ```json) 包裹，否則 JSON 解析會失敗。
                            2. JSON 中必須包含 2~3 個與本問題或發票品項最相關的經費來源情境。如果使用者已經在問題中明確指定了經費來源（例如：『國科會』），則你只需輸出該特定經費來源的 JSON 情境即可。
                            3. 在生成 checklist 的步驟時，若是小額採購/核銷情境，請規劃確認「紙本簽章經辦人」的步驟，明確引導『紙本單據的經辦人欄位必須由教授、行政職員或專任助理簽名蓋章（不可由學生/兼任助理簽章）』；但線上請購與登錄系統步驟，則允許學生/研究生自行登入操作。

                            格式範本：
                            <checklist>
                            {{
                              "經費來源名稱 1 (例如：🧪 國科會專案)": {{
                                "checklist": [
                                  "確認計畫有業務費餘額",
                                  "金額超過1萬元，採購前需附至少1張估價單",
                                  "UPS屬於設備，需填寫財物增加單進行保管組登帳"
                                ],
                                "purpose_drafts": [
                                  "執行國科會計畫，購置專案實驗室用不斷電系統(UPS)共2台，以維護伺服器電力穩定。",
                                  "購置國科會計畫專用之不斷電系統，供伺服器設備防護使用。",
                                  "因實驗室電力不穩，採購UPS設備以確保國科會計畫專用伺服器運作穩定與數據安全。"
                                ]
                              }},
                              "經費來源名稱 2 (例如：🏫 學校業務/校務基金)": {{
                                "checklist": [
                                  "核銷步驟 1",
                                  "核銷步驟 2"
                                ],
                                "purpose_drafts": [
                                  "用途說明建議 1",
                                  "用途說明建議 2"
                                ]
                              }}
                            }}
                            </checklist>

                            【使用者最新問題】：
                            {user_query}

                            【專家的法規回覆】：
                            {full_text}
                            """

                            # 第二階段使用 selected_model 非串流生成 (強制 temperature=0.0 以獲得絕對確定性)
                            second_response = gemini_client.models.generate_content(
                                model=selected_model.replace("models/", ""),
                                contents=second_prompt,
                                config=types.GenerateContentConfig(temperature=0.0)
                            )
                            second_text = second_response.text.strip()

                            checklist_match = re.search(r'<checklist>(.*?)</checklist>', second_text, re.DOTALL)
                            if checklist_match:
                                import json
                                checklist_data = json.loads(checklist_match.group(1).strip())
                        except Exception as e:
                            import sys
                            print(f"Failed to generate checklist in second pass: {e}", file=sys.stderr)

                # 如果有檢核表資料且為 Premium 權限，動態在下方渲染
                if is_premium and checklist_data:
                    render_checklist_tabs(checklist_data, len(st.session_state.messages))

                # 回應完成後，直接顯示來源按鈕
                if references:
                    st.markdown("📍 **原始文件對照**")
                    btn_cols = st.columns(len(references))
                    for idx, ref in enumerate(references):
                        btn_label = f"📄 來源 {idx+1}: {ref['source'].split('/')[-1]} (P.{ref['page']})"
                        if btn_cols[idx].button(btn_label, key=f"new_ref_btn_{idx}", use_container_width=True):
                            st.session_state.dialog_page = ref["page"]
                            st.session_state.dialog_source = ref["source"]
                            st.session_state.dialog_chunk = ref["text"]
                            show_reference_dialog(ref["source"], ref["page"], ref["text"])

                # 儲存到 Session State 保持對話狀態（僅在 Premium 時記錄 checklist 資料）
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": sanitize_streamlit_markup(full_text),
                    "references": references,
                    "checklist_data": checklist_data if is_premium else None
                })

        # 發問結束後，重刷頁面將新回應加入歷史流中
        st.rerun()

# --- 7. 網頁底部免責聲明 ---
st.markdown(
    '<div class="footer-disclaimer">'
    'UniDocs AI 已盡力熟讀法規，但仍有可能會出錯。'
    '</div>',
    unsafe_allow_html=True
)