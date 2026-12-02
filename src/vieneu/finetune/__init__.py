"""Huấn luyện LoRA một giọng cho VieNeu-TTS v3 Turbo (VietVoice Studio).

Dựa trên bộ fine-tune chính thức của VieNeu-TTS (pnnbao97/VieNeu-TTS, thư mục
``finetune/vieneu_lora``, Apache-2.0). Cần torch + peft + GPU CUDA; import module
này không kéo torch vào bản cài CPU vì app chỉ import khi bắt đầu huấn luyện.
"""
