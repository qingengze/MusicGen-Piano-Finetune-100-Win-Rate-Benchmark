import os
import json
import random
import math
import torch
import torchaudio
import torch.nn.functional as F
from audiocraft.models import MusicGen

# ==========================================
# 1. 考场配置
# ==========================================
VALID_JSONL = '/mnt/data/piano_processed/dumb_valid.jsonl'
NUM_TEST_SONGS = 50  

print(f"🎵 正在解析考题: {VALID_JSONL} ...")
all_audio_paths = []
with open(VALID_JSONL, 'r', encoding='utf-8') as f:
    for line in f:
        all_audio_paths.append(json.loads(line.strip())['path'])

actual_test_num = min(NUM_TEST_SONGS, len(all_audio_paths))
test_files = random.sample(all_audio_paths, actual_test_num)
print(f"✅ 成功抽取 {actual_test_num} 首未见过的钢琴曲作为最终压测考卷！\n")

# ==========================================
# 2. 考生进场 (纯血 32 位)
# ==========================================
print("🤖 考生 A 进场：官方原版空壳模型")
model_base = MusicGen.get_pretrained('facebook/musicgen-small')
model_base.lm.eval()

print("🎹 考生 B 进场：你的 150 轮特训模型")
xp_path = '/mnt/data/audiocraft/xps/63d329f0/checkpoint.th'
model_finetuned = MusicGen.get_pretrained('facebook/musicgen-small')
lm_weights = torch.load(xp_path, map_location='cpu')['best_state']['model']
lm_weights_fp32 = {k: v.float() for k, v in lm_weights.items()}
model_finetuned.lm.load_state_dict(lm_weights_fp32)
model_finetuned.lm.eval()

# ==========================================
# 3. 核心测试引擎 (Delay Pattern Masking)
# ==========================================
def calculate_loss_for_audio(model, audio_path):
    wav, sr = torchaudio.load(audio_path)
    if sr != model.sample_rate:
        wav = torchaudio.functional.resample(wav, sr, model.sample_rate)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    max_frames = int(10 * model.sample_rate)
    if wav.shape[-1] > max_frames:
        wav = wav[:, :max_frames]

    wav = wav.unsqueeze(0).to('cuda') 

    with torch.no_grad():
        with torch.autocast(device_type='cuda', dtype=torch.float32):
            tokens, scale = model.compression_model.encode(wav)
            
            attributes, _ = model._prepare_tokens_and_attributes([''], None)
            tokenized = model.lm.condition_provider.tokenize(attributes)
            condition_tensors = model.lm.condition_provider(tokenized)
            
            clean_conditions = {}
            for k, v in condition_tensors.items():
                if isinstance(v, tuple):
                    clean_conditions[k] = tuple(
                        t.float() if isinstance(t, torch.Tensor) and t.is_floating_point() else t 
                        for t in v
                    )
                elif isinstance(v, torch.Tensor) and v.is_floating_point():
                    clean_conditions[k] = v.float()
                else:
                    clean_conditions[k] = v
            
            lm_output = model.lm.compute_predictions(
                codes=tokens, 
                conditions=[], 
                condition_tensors=clean_conditions
            )
            
            logits = lm_output.logits
            mask = lm_output.mask     
            
            valid_logits = logits[mask] 
            valid_tokens = tokens[mask]
            
            loss = F.cross_entropy(valid_logits, valid_tokens)
            return loss.item()

# ==========================================
# 4. 开始双指标联合稳健压测
# ==========================================
total_loss_base = 0.0
total_loss_finetuned = 0.0
win_count = 0  

print("🚀 稳健压测正式开始，Loss 与 PPL 同步计算中...")
print("-" * 100)
print(f"{'进度':<8} | {'原版 Loss / PPL':<25} | {'微调 Loss / PPL':<25} | {'单局胜负'}")
print("-" * 100)

for i, file_path in enumerate(test_files):
    loss_b = calculate_loss_for_audio(model_base, file_path)
    loss_f = calculate_loss_for_audio(model_finetuned, file_path)
    
    # 同步计算 PPL
    ppl_b = math.exp(loss_b)
    ppl_f = math.exp(loss_f)
    
    total_loss_base += loss_b
    total_loss_finetuned += loss_f
    
    if loss_f < loss_b:
        win_count += 1
        status = "✅ 微调胜"
    else:
        status = "❌ 原版胜"
        
    print(f"[{i+1:>2d}/{actual_test_num:<2d}] | CE: {loss_b:<6.4f} (PPL: {ppl_b:<7.2f}) | CE: {loss_f:<6.4f} (PPL: {ppl_f:<7.2f}) | {status}")

avg_loss_base = total_loss_base / actual_test_num
avg_loss_finetuned = total_loss_finetuned / actual_test_num

# 整体的困惑度通常是平均 Loss 的指数
avg_ppl_base = math.exp(avg_loss_base)
avg_ppl_finetuned = math.exp(avg_loss_finetuned)

print("-" * 100)
print("🏆 Cross-Entropy & Perplexity 最终硬核战报 🏆")
print("-" * 100)
print(f"🤖 官方空壳 50 首平均 Loss : {avg_loss_base:.4f}  |  平均 PPL (困惑度): {avg_ppl_base:.2f}")
print(f"🎹 你的微调 50 首平均 Loss : {avg_loss_finetuned:.4f}  |  平均 PPL (困惑度): {avg_ppl_finetuned:.2f}")

loss_improvement = ((avg_loss_base - avg_loss_finetuned) / avg_loss_base) * 100
ppl_improvement = ((avg_ppl_base - avg_ppl_finetuned) / avg_ppl_base) * 100
win_rate = (win_count / actual_test_num) * 100

print(f"\n🌟 终极结论：")
print(f"1. 交叉熵损失 (CE Loss) 降低了 【{loss_improvement:.2f}%】！")
print(f"2. 模型的生成困惑度 (PPL) 大幅暴降了 【{ppl_improvement:.2f}%】！")
print(f"3. 在 {actual_test_num} 首验证曲目中，微调模型的胜率为 【{win_rate:.1f}%】 ({win_count}/{actual_test_num})！")
print("=" * 100)