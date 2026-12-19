# ============================================================
# Multilingual chatbot demo (EN / EGY / MSA)
# Models: BiLSTM+Attention, Transformer from scratch, mT5 stage 1, mT5 stage 2 (+re-ranking)
# Colab: Runtime > T4 GPU.   First cell:   !pip -q install gradio transformers sentencepiece
# Then paste this whole file in ONE cell and run it. NO TRAINING happens here.
# ============================================================
import os, re, gc, math
import numpy as np
import torch, torch.nn as nn
from pathlib import Path
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import sentencepiece as spm

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    pass

ROOT = Path(os.environ.get('NLP_ROOT', '/content/drive/MyDrive/NLP_Final_Project'))
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PAD, UNK, BOS, EOS = 0, 1, 2, 3
LANG_IDS = {'EN': 4, 'EGY': 5, 'MSA': 6}
LANG_TOKENS = {'EN': '<lang_en>', 'EGY': '<lang_egy>', 'MSA': '<lang_msa>'}

LSTM_PATH = ROOT / '03_Models/Seq2Seq_LSTM/best_lstm_attention.pt'
TRANS_PATH = ROOT / '03_Models/Transformer_Scratch/best_transformer.pt'
MT5_DIR = ROOT / '03_Models/mT5_FineTuned'
MT5_S1 = MT5_DIR / 'best_mt5_checkpoint.pt'
MT5_S2 = ROOT / '05_Stage2/mT5_stage2/mt5_stage2_best.pt'
SP_PATH = ROOT / '01_Datasets/Processed/Custom_Tokenizer/multilingual_bpe.model'

sp = spm.SentencePieceProcessor(model_file=str(SP_PATH))
VOCAB = sp.get_piece_size()
print('device:', DEV, '| custom tokenizer vocab:', VOCAB)


# ============================================================
# 1. BiLSTM + Bahdanau attention (same architecture as training; 29,320,320 params)
# ============================================================
class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim=512, decoder_dim=512):
        super().__init__()
        self.encoder_projection = nn.Linear(encoder_dim, decoder_dim, bias=False)
        self.decoder_projection = nn.Linear(decoder_dim, decoder_dim, bias=False)
        self.energy = nn.Linear(decoder_dim, 1, bias=False)

    def forward(self, encoder_outputs, decoder_hidden, mask=None):
        enc = self.encoder_projection(encoder_outputs)
        dec = self.decoder_projection(decoder_hidden).unsqueeze(1)
        scores = self.energy(torch.tanh(enc + dec)).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class Seq2SeqLSTM(nn.Module):
    def __init__(self, vocab_size=16000, embedding_dim=256, encoder_hidden=256,
                 decoder_hidden=512, dropout=0.2, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.encoder = nn.LSTM(embedding_dim, encoder_hidden, batch_first=True, bidirectional=True)
        self.hidden_projection = nn.Linear(512, decoder_hidden)
        self.cell_projection = nn.Linear(512, decoder_hidden)
        self.attention = BahdanauAttention(512, decoder_hidden)
        self.decoder = nn.LSTMCell(embedding_dim + 512, decoder_hidden)
        self.output_layer = nn.Linear(embedding_dim + decoder_hidden + 512, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, src):
        mask = src.ne(self.pad_id)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        embedded = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        packed_out, (hidden, cell) = self.encoder(packed)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=src.size(1))
        hidden_cat = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        cell_cat = torch.cat([cell[-2], cell[-1]], dim=-1)
        return outputs, torch.tanh(self.hidden_projection(hidden_cat)), \
            torch.tanh(self.cell_projection(cell_cat)), mask

    def decode_step(self, input_token, hidden, cell, encoder_outputs, mask):
        embedded = self.dropout(self.embedding(input_token))
        context, weights = self.attention(encoder_outputs, hidden, mask)
        hidden, cell = self.decoder(torch.cat([embedded, context], dim=1), (hidden, cell))
        logits = self.output_layer(torch.cat([hidden, context, embedded], dim=1))
        return logits, hidden, cell, weights


# ============================================================
# 2. Transformer from scratch (same architecture as training; 13,738,624 params)
# ============================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model=256, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)].to(x.dtype))


class MultiHeadAttention(nn.Module):
    """Same as the training code: boolean KEEP masks, scores in fp32."""
    def __init__(self, d_model=256, num_heads=8, dropout=0.1):
        super().__init__()
        self.d_model, self.num_heads = d_model, num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attention_dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query, key, value, key_padding_mask=None, causal_mask=None):
        Q, K, V = self.split_heads(self.q_proj(query)), self.split_heads(self.k_proj(key)), self.split_heads(self.v_proj(value))
        scores = torch.matmul(Q.float(), K.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if key_padding_mask is not None:
            scores = scores.masked_fill(~key_padding_mask[:, None, None, :], torch.finfo(scores.dtype).min)
        if causal_mask is not None:
            scores = scores.masked_fill(~causal_mask[None, None, :, :], torch.finfo(scores.dtype).min)
        w = self.attention_dropout(torch.softmax(scores, dim=-1).to(V.dtype))
        ctx = torch.matmul(w, V).transpose(1, 2).contiguous().view(query.size(0), query.size(1), self.d_model)
        return self.out_proj(ctx)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.network(x)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        n = self.norm1(x)
        x = x + self.dropout1(self.self_attention(n, n, n, key_padding_mask=src_mask))
        return x + self.dropout2(self.feed_forward(self.norm2(x)))


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, encoder_output, tgt_mask, src_mask, causal_mask):
        n = self.norm1(x)
        x = x + self.dropout1(self.self_attention(n, n, n, key_padding_mask=tgt_mask, causal_mask=causal_mask))
        n = self.norm2(x)
        x = x + self.dropout2(self.cross_attention(n, encoder_output, encoder_output, key_padding_mask=src_mask))
        return x + self.dropout3(self.feed_forward(self.norm3(x)))


class TransformerFromScratch(nn.Module):
    def __init__(self, vocab_size=16000, d_model=256, num_heads=8, num_encoder_layers=3,
                 num_decoder_layers=3, d_ff=1024, dropout=0.1, max_len=512, pad_id=0):
        super().__init__()
        self.pad_id, self.d_model = pad_id, d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.encoder_layers = nn.ModuleList(
            [TransformerEncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_encoder_layers)])
        self.decoder_layers = nn.ModuleList(
            [TransformerDecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_decoder_layers)])
        self.encoder_norm = nn.LayerNorm(d_model)
        self.decoder_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size)
        self.embedding_dropout = nn.Dropout(dropout)

    def encode(self, src):
        src_mask = src.ne(self.pad_id)                                   # B x S (True = real token)
        x = self.embedding(src) * math.sqrt(self.d_model)                # embedding scaling (as in training)
        x = self.embedding_dropout(self.position_encoding(x))
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return self.encoder_norm(x), src_mask

    def decode(self, tgt, encoder_output, src_mask):
        tgt_mask = tgt.ne(self.pad_id)
        T = tgt.size(1)
        causal_mask = torch.tril(torch.ones(T, T, device=tgt.device, dtype=torch.bool))
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        x = self.embedding_dropout(self.position_encoding(x))
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, tgt_mask, src_mask, causal_mask)
        return self.output_projection(self.decoder_norm(x))              # vocabulary logits

    def forward(self, src, tgt):
        enc, sm = self.encode(src)
        return self.decode(tgt, enc, sm)


# ============================================================
# 3. Load LSTM + Transformer checkpoints (strict)
# ============================================================
def load_lstm():
    ck = torch.load(LSTM_PATH, map_location='cpu', weights_only=False)
    sd = {k.replace('output_projection', 'output_layer'): v for k, v in ck['model_state_dict'].items()}
    m = Seq2SeqLSTM(vocab_size=VOCAB)
    m.load_state_dict(sd, strict=True)
    print('LSTM loaded | epoch', ck.get('epoch'), '| best val loss', ck.get('best_val_loss'))
    return m.to(DEV).eval()


def load_transformer():
    ck = torch.load(TRANS_PATH, map_location='cpu', weights_only=False)
    c = ck.get('model_config', {})
    m = TransformerFromScratch(
        vocab_size=c.get('vocab_size', VOCAB), d_model=c.get('d_model', 256),
        num_heads=c.get('num_heads', 8), num_encoder_layers=c.get('encoder_layers', 3),
        num_decoder_layers=c.get('decoder_layers', 3), d_ff=c.get('feed_forward_dimension', 1024),
        dropout=c.get('dropout', 0.1), max_len=c.get('max_position', 512), pad_id=0)
    m.load_state_dict(ck['model_state_dict'], strict=True)
    print('Transformer loaded | epoch', ck.get('epoch'), '| best val loss', ck.get('best_val_loss'))
    return m.to(DEV).eval()


_models = {}
def get_model(name):
    if name not in _models:
        _models[name] = {'lstm': load_lstm, 'transformer': load_transformer}[name]()
    return _models[name]


# ============================================================
# 4. Shared text helpers
# ============================================================
_AR = re.compile(r'[\u0600-\u06FF]'); _LA = re.compile(r'[A-Za-z]')
def is_arabic(t): return len(_AR.findall(t)) > len(_LA.findall(t))
def right_script(lang, t): return is_arabic(t) == (lang != 'EN') and len(t.strip()) > 0

def prep(text, lang):
    t = text.strip()
    if lang == 'EN':
        t = t.lower() if t.isupper() else t
        t = re.sub(r'\s*([.,!?])', r' \1', t)          # dataset style: "hi !"
    return t

def build_context(turns, lang, keep_prev=2):
    """Only earlier turns in the selected language's script, last `keep_prev` of them + the new message."""
    prev = [t for t in turns[:-1] if is_arabic(t) == (lang != 'EN')][-keep_prev:]
    return '\n'.join(prep(t, lang) for t in prev + [turns[-1]])

def custom_source(context, lang):
    ids = sp.encode(LANG_TOKENS[lang] + ' ' + context, out_type=int)[:384]
    return torch.tensor([ids or [UNK]], dtype=torch.long, device=DEV)

def pick_token(logits, generated, lang_id, no_repeat=3):
    logits = logits.clone()
    for i in (PAD, UNK, BOS, 4, 5, 6):
        logits[i] = float('-inf')
    if len(generated) >= no_repeat - 1:                  # block repeated trigrams
        pre = tuple(generated[-(no_repeat - 1):])
        for i in range(len(generated) - no_repeat + 1):
            if tuple(generated[i:i + no_repeat - 1]) == pre:
                logits[generated[i + no_repeat - 1]] = float('-inf')
    return int(logits.argmax().item())

def clean(ids):
    return sp.decode([i for i in ids if i not in (PAD, UNK, BOS, EOS, 4, 5, 6)]).strip()


# ============================================================
# 5. LSTM / Transformer generation (greedy; decoder input is BOS, <lang>, response... as in training)
# ============================================================
@torch.inference_mode()
def lstm_reply(turns, lang, max_new=60):
    m = get_model('lstm'); lang_id = LANG_IDS[lang]
    src = custom_source(build_context(turns, lang), lang)
    enc, h, c, mask = m.encode(src)
    _, h, c, _ = m.decode_step(torch.tensor([BOS], device=DEV), h, c, enc, mask)   # BOS -> <lang> (forced)
    cur = torch.tensor([lang_id], device=DEV); out = []
    for _ in range(max_new):
        logits, h, c, _ = m.decode_step(cur, h, c, enc, mask)
        nxt = pick_token(logits[0], out, lang_id)
        if nxt == EOS: break
        out.append(nxt); cur = torch.tensor([nxt], device=DEV)
    return clean(out)

@torch.inference_mode()
def transformer_reply(turns, lang, max_new=60):
    m = get_model('transformer'); lang_id = LANG_IDS[lang]
    src = custom_source(build_context(turns, lang), lang)
    memory, src_mask = m.encode(src)
    seq, out = [BOS, lang_id], []
    for _ in range(max_new):
        tgt = torch.tensor([seq], dtype=torch.long, device=DEV)
        logits = m.decode(tgt, memory, src_mask)
        nxt = pick_token(logits[0, -1], out, lang_id)
        if nxt == EOS: break
        out.append(nxt); seq.append(nxt)
    return clean(out)


# ============================================================
# 6. mT5 (stage 1 / stage 2) with candidate re-ranking
# ============================================================
MT5_PROMPTS = {
    'EN':  'Generate a natural conversational reply in English. Conversation: ',
    'EGY': 'Generate a natural conversational reply in Egyptian Arabic (Masri). Conversation: ',
    'MSA': 'Generate a natural conversational reply in Modern Standard Arabic. Conversation: ',
}
N_CAND, LAMBDA = 8, 0.5
_mt5_tok = None
def mt5_load(path):
    global _mt5_tok
    from transformers import AutoTokenizer, MT5ForConditionalGeneration
    if _mt5_tok is None:
        _mt5_tok = AutoTokenizer.from_pretrained(str(MT5_DIR / 'tokenizer'))
    m = MT5ForConditionalGeneration.from_pretrained('google/mt5-small', tie_word_embeddings=False)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m.load_state_dict(ck['model_state_dict'])
    print('mT5 loaded:', Path(path).name)
    return m.to(DEV).eval()

def get_mt5(stage):
    key = 'mt5_' + stage
    if key not in _models:
        _models[key] = mt5_load(MT5_S1 if stage == 's1' else (MT5_S2 if MT5_S2.exists() else MT5_S1))
    return _models[key]

@torch.no_grad()
def _logprob(m, src, cand_ids):
    x = _mt5_tok([src], return_tensors='pt', truncation=True, max_length=320).to(DEV)
    n = cand_ids.size(0); lab = cand_ids[:, 1:]; mask = lab != 0
    out = m(input_ids=x['input_ids'].expand(n, -1), attention_mask=x['attention_mask'].expand(n, -1),
            decoder_input_ids=cand_ids[:, :-1])
    lp = torch.log_softmax(out.logits.float(), -1).gather(-1, lab.unsqueeze(-1)).squeeze(-1) * mask
    return lp.sum(1)

@torch.no_grad()
def mt5_reply_generic(stage, turns, lang):
    m = get_mt5(stage)
    src = MT5_PROMPTS[lang] + build_context(turns, lang)
    x = _mt5_tok(src, return_tensors='pt', truncation=True, max_length=320).to(DEV)
    cands = m.generate(**x, max_new_tokens=60, do_sample=True, top_p=0.9, temperature=0.8,
                       repetition_penalty=1.2, num_return_sequences=N_CAND)
    texts = [_mt5_tok.decode(c, skip_special_tokens=True) for c in cands]
    s_cond = _logprob(m, src, cands); s_unc = _logprob(m, MT5_PROMPTS[lang], cands)
    ok = [i for i, t in enumerate(texts) if len(t.split()) >= 4 and right_script(lang, t)] or list(range(len(texts)))
    best = max(ok, key=lambda i: (s_cond[i] - LAMBDA * s_unc[i]).item())
    return texts[best]

def mt5_stage1_reply(turns, lang): return mt5_reply_generic('s1', turns, lang)
def mt5_stage2_reply(turns, lang): return mt5_reply_generic('s2', turns, lang)


# ============================================================
# 7. Gradio app
# ============================================================
MODELS = {
    'mT5 Stage 2 (best)': mt5_stage2_reply,
    'mT5 Stage 1': mt5_stage1_reply,
    'Transformer from scratch': transformer_reply,
    'BiLSTM + Attention': lstm_reply,
}
EXAMPLES = [
    ['Can I help you ?', 'EN'],
    ["I don't believe we've met .", 'EN'],
    ['سمعت عن الفنان خوان ميرو؟ فنان تجريدي مشهور.', 'EGY'],
    ['سمعت عن جامعة اسمها تمبل في أمريكا.', 'EGY'],
    ['هل قرأت شيئًا عن العفاريت مؤخرًا؟', 'MSA'],
    ['هل سمعت عن الكاتبة البرازيلية كلاريسي ليسبكتور؟', 'MSA'],
]

def _text(c):
    if isinstance(c, str): return c
    if isinstance(c, list): return ' '.join(_text(x) for x in c)
    if isinstance(c, dict): return _text(c.get('text') or c.get('content') or '')
    return str(c or '')

def flatten(history):
    out = []
    for h in history or []:
        if isinstance(h, dict): out.append(_text(h.get('content')))
        else: out += [_text(x) for x in h if x]
    return [t for t in out if t.strip()]

def safe_call(name, turns, lang):
    try:
        return MODELS[name](turns, lang) or '(empty reply)'
    except Exception as e:
        return f'(error: {type(e).__name__}: {e})'

def respond(message, history, lang, model_name):
    return safe_call(model_name, flatten(history) + [message], lang)

def compare(message, lang):
    return [safe_call(n, [message], lang) for n in MODELS]

# ============================================================
# 7. Documentation chatbot (RAG)  -- bonus 5.2
#    Knowledge base = APP_DOCUMENTATION (below, also saved as APP_DOCUMENTATION.md)
#    Pipeline: question -> TF-IDF retrieval over doc passages -> answer built ONLY from the retrieved text
#    (extractive: no generation, so every answer is grounded in the documentation).
# ============================================================
APP_DOCS = [
 dict(id='overview',
  en=('What is this app', 'This is a multilingual conversational chatbot demo for English (EN), Egyptian Arabic (EGY) and Modern Standard Arabic (MSA). It lets you chat with four trained models, compare their replies side by side, and ask this documentation assistant questions about the app. The models were trained for the NLP final project (Option 2: Neural Dialogue Generation). No answers are pre-written: every chat reply is generated by a model.'),
  ar=('ما هو هذا التطبيق', 'ده تطبيق شات بوت متعدد اللغات (إنجليزي، مصري، فصحى). تقدر تتكلم مع أربع موديلات متدربة، وتقارن ردودها جنب بعض، وتسأل مساعد التوثيق عن التطبيق. الموديلات اتدربت في مشروع NLP النهائي (Option 2: Neural Dialogue Generation). مفيش ردود جاهزة، كل رد في الشات بيتولد من موديل.')),
 dict(id='chat',
  en=('How to chat', 'Open the Chat tab. First choose the language (EN, EGY or MSA) with the language selector, then choose a model from the Model dropdown, then type your message and send it. The reply language is controlled by the selected language, not by the language you type, so switch the selector before writing in another language. Press Clear whenever you change the topic, because the chat keeps the last turns as context.'),
  ar=('إزاي أتكلم مع الشات بوت', 'افتح تاب Chat. اختار اللغة الأول (EN أو EGY أو MSA) من الاختيار اللي فوق، وبعدين اختار الموديل من قائمة Model، واكتب رسالتك وابعتها. لغة الرد بتتحدد من اللغة المختارة مش من اللغة اللي بتكتب بيها، فغيّر اللغة قبل ما تكتب بلغة تانية. دوس Clear كل ما تغيّر الموضوع لأن الشات بيحتفظ بآخر كلام كسياق.')),
 dict(id='compare',
  en=('Compare models tab', 'The Compare models tab sends one message to all four models at the same time and shows each reply in its own box. Choose the language, type the message and press Compare. Each comparison starts with no history, so it is a fair side by side test of the models on the same input.'),
  ar=('تاب مقارنة الموديلات', 'تاب Compare models بيبعت رسالة واحدة للأربع موديلات مع بعض ويعرض رد كل موديل في صندوق لوحده. اختار اللغة، اكتب الرسالة، ودوس Compare. كل مقارنة بتبدأ من غير تاريخ محادثة، فهي اختبار عادل للموديلات على نفس المدخل.')),
 dict(id='models',
  en=('The four models', 'The app has four models. 1) BiLSTM with Bahdanau attention (seq2seq, 29,320,320 parameters). 2) A Transformer encoder-decoder implemented from scratch in PyTorch (3 encoder and 3 decoder layers, d_model 256, 8 heads, 13,738,624 parameters). 3) mT5 Stage 1: google/mt5-small fine-tuned on the dialogue data. 4) mT5 Stage 2: the same mT5 after continued fine-tuning on 15,000 additional examples. The BiLSTM and the Transformer use a custom SentencePiece tokenizer; mT5 uses its own tokenizer.'),
  ar=('الموديلات الموجودة في التطبيق', 'الموديلات الموجودة في التطبيق أربعة. الموديلات هي:  1) BiLSTM مع Bahdanau attention (seq2seq، عدد البارامترات 29,320,320). 2) Transformer encoder-decoder مكتوب من الصفر بـ PyTorch (3 طبقات encoder و3 decoder، حجم d_model 256، و8 heads، عدد البارامترات 13,738,624). 3) mT5 Stage 1: موديل google/mt5-small متعمله fine-tuning على بيانات الحوار. 4) mT5 Stage 2: نفس موديل mT5 بعد تكملة التدريب على 15,000 مثال إضافي. الـ BiLSTM والـ Transformer بيستخدموا tokenizer مخصص من نوع SentencePiece، وmT5 بيستخدم الـ tokenizer بتاعه.')),
 dict(id='languages',
  en=('Supported languages', 'Three languages are supported: English (EN), Egyptian Arabic (EGY) and Modern Standard Arabic (MSA). For the BiLSTM and the Transformer a language token is added to the input and the reply starts with the same token. For mT5 the language is given in the text prompt, for example Generate a natural conversational reply in Egyptian Arabic.'),
  ar=('اللغات المدعومة', 'التطبيق بيدعم تلات لغات: الإنجليزي (EN) والمصري (EGY) والفصحى (MSA). في BiLSTM والـ Transformer بيتضاف توكن اللغة للمدخل والرد بيبدأ بنفس التوكن. في mT5 اللغة بتتحدد داخل الـ prompt النصي، مثلا Generate a natural conversational reply in Egyptian Arabic.')),
 dict(id='decoding',
  en=('How replies are generated', 'The BiLSTM and the Transformer generate the reply token by token with greedy decoding and a block on repeating the same three-word sequence. The mT5 models sample 8 candidate replies and re-rank them: the score is the log-probability of the reply given the conversation minus half of its log-probability given only the prompt (a mutual-information style score), and candidates that are too short or in the wrong script are removed. The best candidate is shown.'),
  ar=('إزاي الردود بتتولد', 'الـ BiLSTM والـ Transformer بيولدوا الرد توكن توكن بطريقة greedy مع منع تكرار نفس تتابع تلات كلمات. موديلات mT5 بتولد 8 ردود مرشحة (sampling) وبترتبها من جديد: الدرجة هي log-probability للرد مع المحادثة ناقص نصف log-probability للرد مع الـ prompt بس (نوع من mutual information)، وبيتشال أي مرشح قصير قوي أو بكتابة لغة غلط. وبيتعرض أحسن مرشح.')),
 dict(id='data',
  en=('Training data', 'The models were trained on three conversational datasets: DailyDialog for English, AEConvs for Modern Standard Arabic, and ShawarmaChats for Egyptian Arabic and MSA. After cleaning and removing leakage the splits are 144,057 training, 17,522 validation and 27,235 test examples. A context holds the previous turns separated by new lines and the response is the next turn. Note: the models were trained before the last cleanup step that removed 121 additional rows, so they were not retrained on the very latest cleaned files.'),
  ar=('بيانات التدريب', 'الموديلات اتدربت على تلات داتا حوار: DailyDialog للإنجليزي، وAEConvs للفصحى، وShawarmaChats للمصري والفصحى. بعد التنضيف وإزالة الـ leakage التقسيم بقى 144,057 تدريب و17,522 validation و27,235 test. الـ context فيه الأدوار السابقة مفصولة بسطر جديد، والـ response هو الدور اللي بعده. ملحوظة: التدريب حصل قبل آخر خطوة تنضيف شالت 121 صف إضافي، يعني الموديلات ما اتعاد تدريبها على آخر نسخة نضيفة.')),
 dict(id='results',
  en=('Evaluation results', 'Each model was evaluated on 300 test examples (the BiLSTM and the Transformer share the same 300; the mT5 evaluation used a different 300). BLEU and ROUGE-L: BiLSTM 0.0145 and 0.099, Transformer 0.0095 and 0.101, mT5 Stage 1 0.0065 and 0.080. All scores are low. BLEU and ROUGE-L reward word overlap with one reference and are poor metrics for open-ended dialogue, where many different replies are acceptable. Perplexity of mT5 cannot be compared with the other two because the tokenizers differ.'),
  ar=('نتايج التقييم', 'كل موديل اتقيّم على 300 مثال من الـ test (الـ BiLSTM والـ Transformer على نفس الـ 300، وتقييم mT5 كان على 300 مختلفين). BLEU وROUGE-L: الـ BiLSTM ‏0.0145 و0.099، والـ Transformer ‏0.0095 و0.101، وmT5 Stage 1 ‏0.0065 و0.080. كل الدرجات منخفضة. BLEU وROUGE-L بيقيسوا تشابه الكلمات مع رد مرجعي واحد وهما مقياس ضعيف للحوار المفتوح اللي فيه ردود كتير مقبولة. وperplexity بتاعة mT5 ما تتقارنش بالاتنين التانيين لأن الـ tokenizer مختلف.')),
 dict(id='stage2',
  en=('mT5 Stage 2', 'Stage 1 fine-tuned mT5-small on 10,000 examples per language for 3 epochs (best epoch 2, validation loss 3.0437). Stage 2 continued training on 15,000 new examples (5,000 per language) with learning rate 1e-4. The validation loss on a 3,000-example subset moved from 3.0811 to 3.0332, a small improvement of about 1.6 percent.'),
  ar=('مرحلة Stage 2 في mT5', 'في Stage 1 اتعمل fine-tuning لـ mT5-small على 10,000 مثال لكل لغة لمدة 3 epochs (أحسن epoch كان 2، وvalidation loss ‏3.0437). في Stage 2 اتكمل التدريب على 15,000 مثال جديد (5,000 لكل لغة) بمعدل تعلم 1e-4. الـ validation loss على مجموعة 3,000 مثال نزل من 3.0811 إلى 3.0332، يعني تحسن صغير حوالي 1.6 في المية.')),
 dict(id='limits',
  en=('Limitations and known problems', 'The models are small and were trained on limited, partly scripted conversations, so replies are often generic, off-topic or factually wrong; they can invent facts, especially for general knowledge questions. Egyptian Arabic replies are the weakest. The chat only remembers the last turns, and the reply language follows the selector. Use everyday small talk for the best results.'),
  ar=('حدود التطبيق ومشاكل معروفة', 'الموديلات صغيرة واتدربت على محادثات محدودة وجزء منها سيناريوهات مكتوبة، فالردود كتير بتبقى عامة أو بعيدة عن السؤال أو غلط في المعلومات، وممكن تألف معلومات خصوصا في أسئلة المعرفة العامة. أضعف ردود في المصري. الشات بيفتكر آخر أدوار بس، ولغة الرد بتتبع الاختيار. جرّب كلام يومي بسيط لأحسن نتيجة.')),
 dict(id='run',
  en=('How to run the app', 'Open the notebook in Google Colab with a T4 GPU, install the packages with pip install gradio transformers sentencepiece, mount Google Drive, and run the demo file. The model files are read from the project folder NLP_Final_Project on Drive (or from the NLP_ROOT environment variable). No training happens when the app starts. Gradio prints a public link you can open in the browser.'),
  ar=('إزاي أشغل التطبيق', 'افتح النوتبوك في Google Colab على GPU من نوع T4، وثبّت الحزم بـ pip install gradio transformers sentencepiece، واعمل mount للـ Google Drive، وشغّل ملف الديمو. ملفات الموديلات بتتقرا من فولدر المشروع NLP_Final_Project على الدرايف (أو من متغير البيئة NLP_ROOT). مفيش تدريب بيحصل وقت تشغيل التطبيق. Gradio بيطبع لينك عام تفتحه من المتصفح.')),
 dict(id='ai_use',
  en=('Use of AI assistants', 'AI assistants (Claude and ChatGPT) were used for parts of the coding, debugging, evaluation scripts and documentation of this project. The team reviewed this work and is responsible for everything submitted. The Transformer architecture itself does not use nn.Transformer or nn.MultiheadAttention.'),
  ar=('استخدام مساعدات الذكاء الاصطناعي', 'اتستخدمت مساعدات ذكاء اصطناعي (Claude وChatGPT) في جزء من كتابة الكود والـ debugging وسكريبتات التقييم والتوثيق في المشروع. الفريق راجع الشغل ومسؤول عن كل اللي اتسلّم. ومعمارية الـ Transformer نفسها مش بتستخدم nn.Transformer ولا nn.MultiheadAttention.')),
 dict(id='help',
  en=('Documentation assistant', 'The Help tab is a retrieval-augmented (RAG) assistant. It splits this documentation into passages, finds the passages most similar to your question with TF-IDF and cosine similarity, and answers using only the retrieved text, showing the sources and similarity scores. If nothing relevant is found it says so instead of guessing. You can ask in English or Arabic.'),
  ar=('مساعد التوثيق', 'تاب Help ده مساعد بنظام RAG (توليد معزز بالاسترجاع). بيقسم التوثيق ده لفقرات، ويدور على أقرب فقرات لسؤالك بـ TF-IDF وcosine similarity، ويجاوب من النص المسترجع بس، ويعرض المصادر ودرجات التشابه. لو ما لقاش حاجة مناسبة بيقول كده بدل ما يخمّن. تقدر تسأل بالإنجليزي أو العربي.')),
]

HELP_EXAMPLES = ['How do I chat with the bot?', 'ما هي الموديلات الموجودة في التطبيق؟', 'What is the Compare tab?',
                 'إزاي أشغل التطبيق؟', 'What data were the models trained on?', 'ليه الردود أحيانا غلط؟',
                 'How does mT5 generate replies?', 'ايه نتايج التقييم؟']

def docs_markdown():
    """The documentation as a Markdown file (this text is the RAG knowledge base)."""
    out = ['# Multilingual Chatbot App - Documentation\n']
    for d in APP_DOCS:
        out.append(f"## {d['en'][0]}\n{d['en'][1]}\n")
    out.append('\n---\n\n# توثيق التطبيق بالعربي\n')
    for d in APP_DOCS:
        out.append(f"## {d['ar'][0]}\n{d['ar'][1]}\n")
    return '\n'.join(out)

try:
    (ROOT / 'APP_DOCUMENTATION.md').write_text(docs_markdown(), encoding='utf-8')
except Exception:
    pass

_STOP = set('a an the is are was were be been of to in on for and or it this that with as at by from how what which who do does did i you my your can me about tell there their its into than then so if'.split()) | \
        set('في من على الى الي عن ما ماذا هل هو هي هذا هذه ده دي دا و او ان انا انت اي ايه ايش كيف ازاي ليه لماذا يا مع كل لو'.split())
_TASHKEEL = re.compile(r'[\u064B-\u0652\u0640]')

def rag_tokens(text):
    t = _TASHKEEL.sub('', text.lower())
    t = re.sub('[أإآ]', 'ا', t).replace('ى', 'ي').replace('ة', 'ه')
    toks = []
    for w in re.findall(r'[\w]+', t):
        if w in _STOP or len(w) < 2: continue
        if re.match(r'[\u0600-\u06FF]', w):
            for p in ('وال', 'بال', 'كال', 'فال', 'لل', 'ال'):
                if w.startswith(p) and len(w) - len(p) >= 3:
                    w = w[len(p):]; break
        elif len(w) > 3 and w.endswith('s') and not w.endswith('ss'):
            w = w[:-1]
        toks.append(w)
    return toks

class DocIndex:
    def __init__(self, lang):
        self.lang = lang
        self.items = [(d['id'], d[lang][0], d[lang][1]) for d in APP_DOCS]
        self.docs = [rag_tokens(t + ' ' + b) for _, t, b in self.items]
        n = len(self.docs); df = {}
        for toks in self.docs:
            for w in set(toks): df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self.vecs = [self._vec(toks) for toks in self.docs]

    def _vec(self, toks):
        tf = {}
        for w in toks: tf[w] = tf.get(w, 0) + 1
        v = {w: (1 + math.log(c)) * self.idf.get(w, 0.0) for w, c in tf.items() if w in self.idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    def search(self, query, k=3):
        q = self._vec(rag_tokens(query))
        scored = [(sum(x * dv.get(w, 0.0) for w, x in q.items()), i) for i, dv in enumerate(self.vecs)]
        scored.sort(reverse=True)
        return [(s, self.items[i]) for s, i in scored[:k]]

_idx = {}
RAG_MIN_SCORE = 0.12

def rag_answer(question):
    """-> (answer, retrieved-passages text). Answer is built only from retrieved documentation."""
    q = (question or '').strip()
    if not q: return '', ''
    lang = 'ar' if is_arabic(q) else 'en'
    if lang not in _idx: _idx[lang] = DocIndex(lang)
    hits = _idx[lang].search(q, k=3)
    shown = '\n\n'.join(f'[{i + 1}] score={s:.3f}  |  {it[1]}\n{it[2]}' for i, (s, it) in enumerate(hits))
    best_s, best = hits[0]
    if best_s < RAG_MIN_SCORE:
        msg = ('I could not find this in the documentation. Try asking about: chatting, the models, languages, '
               'training data, evaluation results, limitations or running the app.') if lang == 'en' else \
              ('ما لقيتش الإجابة دي في التوثيق. جرّب تسأل عن: الشات، الموديلات، اللغات، بيانات التدريب، نتايج التقييم، الحدود، أو التشغيل.')
        return msg, shown
    ans = f'**{best[1]}**\n\n{best[2]}'
    if len(hits) > 1 and hits[1][0] >= max(RAG_MIN_SCORE, 0.6 * best_s):
        ans += f'\n\n**{hits[1][1][1]}**\n\n{hits[1][1][2]}'
        src = f'{best[1]} + {hits[1][1][1]}'
    else:
        src = best[1]
    ans += f'\n\n_Source: APP_DOCUMENTATION.md › {src}_' if lang == 'en' else f'\n\n_المصدر: APP_DOCUMENTATION.md › {src}_'
    return ans, shown


def build_ui():
    import gradio as gr
    theme = gr.themes.Soft(primary_hue='indigo', secondary_hue='teal', neutral_hue='slate')
    new = int(gr.__version__.split('.')[0]) >= 6
    with gr.Blocks(title='Multilingual Chatbot', **({} if new else {'theme': theme})) as demo:
        gr.Markdown('# 💬 Multilingual Chatbot\n**English · مصري · فصحى** — four models trained on conversational '
                    'data. Replies are generated by the models (no canned answers). Pick the language first, '
                    'then chat. Press **Clear** when you change topic.')
        with gr.Row():
            lang = gr.Radio(['EN', 'EGY', 'MSA'], value='EN', label='Language / اللغة')
            model = gr.Dropdown(list(MODELS), value='mT5 Stage 2 (best)', label='Model')
        with gr.Tab('Chat'):
            gr.ChatInterface(respond, additional_inputs=[lang, model],
                             examples=[[e[0], e[1], 'mT5 Stage 2 (best)'] for e in EXAMPLES])
        with gr.Tab('Compare models'):
            msg = gr.Textbox(label='Message', placeholder='Type a message in the selected language')
            btn = gr.Button('Compare', variant='primary')
            with gr.Row():
                outs = [gr.Textbox(label=n, lines=4) for n in MODELS]
            btn.click(compare, [msg, lang], outs)
            msg.submit(compare, [msg, lang], outs)
            gr.Examples([[e[0]] for e in EXAMPLES], inputs=[msg])
        with gr.Tab('Help (documentation assistant)'):
            gr.Markdown('Ask about the app (English or Arabic). Answers come **only** from the documentation '
                        '(retrieval-augmented, no generation). The retrieved passages and scores are shown below.')
            q = gr.Textbox(label='Question / سؤالك', placeholder='How do I compare the models?')
            ask = gr.Button('Ask', variant='primary')
            a = gr.Markdown(label='Answer')
            ret = gr.Textbox(label='Retrieved passages (TF-IDF cosine similarity)', lines=10)
            ask.click(rag_answer, [q], [a, ret]); q.submit(rag_answer, [q], [a, ret])
            gr.Examples([[e] for e in HELP_EXAMPLES], inputs=[q])
        gr.Markdown('_Small models trained on limited data: answers can be generic or factually wrong._')
    return demo, (theme if new else None)

if __name__ == '__main__':
    demo, theme = build_ui()
    demo.queue().launch(share=True, debug=True, **({'theme': theme} if theme else {}))

if __name__ == '__main__':
    demo, theme = build_ui()
    demo.queue().launch(share=True, debug=True, **({'theme': theme} if theme else {}))
