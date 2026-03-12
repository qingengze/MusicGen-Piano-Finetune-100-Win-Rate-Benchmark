import torch
import os
from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write

# 创建一个专门放对比音频的文件夹
output_dir = '/mnt/data/audiocraft/comparison_output'
os.makedirs(output_dir, exist_ok=True)

# ==========================================
# 第一场：官方原版空壳模型表演
# ==========================================
print("🎵 正在加载官方基础空壳模型 (Base Model)...")
model_base = MusicGen.get_pretrained('facebook/musicgen-small')

# 设定古典钢琴的黄金参数（无条件盲弹）
model_base.set_generation_params(
    duration=30,
    temperature=0.8,
    top_k=250,
    top_p=0.0,
    cfg_coef=1.0
)

print("🎹 官方空壳模型正在构思 30 秒随机曲目...")
wav_base = model_base.generate_unconditional(1)

# 物理阉割电音尖刺，安全输出纯净音质
wav_base_clamped = torch.clamp(wav_base[0].cpu(), min=-1.0, max=1.0)
out_path_base = os.path.join(output_dir, '01_base_model_random')
audio_write(out_path_base, wav_base_clamped, model_base.sample_rate, strategy="clip", loudness_compressor=False)
print(f"✅ 官方原版生成完毕，已保存至: {out_path_base}.wav")

# 🧹 打扫战场，释放 4090 显存，准备迎接大轴戏
del model_base
torch.cuda.empty_cache()

# ==========================================
# 第二场：你的 150 轮特训模型表演
# ==========================================
print("\n🧠 正在加载你的 150 轮满级钢琴模型 (Fine-tuned Model)...")
model_finetuned = MusicGen.get_pretrained('facebook/musicgen-small')
xp_path = '/mnt/data/audiocraft/xps/63d329f0/checkpoint.th'
pkg = torch.load(xp_path, map_location='cpu')

# 提取最强权重的标准流程
best_state = pkg.get('best_state', pkg.get('model', {}))
lm_weights = best_state.get('model', best_state)
model_finetuned.lm.load_state_dict(lm_weights)

# 必须使用一模一样的参数，保证考试绝对公平
model_finetuned.set_generation_params(
    duration=30,
    temperature=0.8,
    top_k=250,
    top_p=0.0,
    cfg_coef=1.0
)

print("🎹 你的微调模型正在构思 30 秒随机钢琴曲...")
wav_finetuned = model_finetuned.generate_unconditional(1)

# 物理阉割电音尖刺，安全输出纯净音质
wav_finetuned_clamped = torch.clamp(wav_finetuned[0].cpu(), min=-1.0, max=1.0)
out_path_finetuned = os.path.join(output_dir, '02_finetuned_model_random')
audio_write(out_path_finetuned, wav_finetuned_clamped, model_finetuned.sample_rate, strategy="clip", loudness_compressor=False)
print(f"✅ 微调模型生成完毕，已保存至: {out_path_finetuned}.wav")

print("\n🎉 盲测音频双双生成完成！请去 /mnt/data/audiocraft/comparison_output/ 目录下下载试听！")