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
        gr.Markdown('_Small models trained on limited data: answers can be generic or factually wrong._')
    return demo, (theme if new else None)

if __name__ == '__main__':
    demo, theme = build_ui()
    demo.queue().launch(share=True, debug=True, **({'theme': theme} if theme else {}))
