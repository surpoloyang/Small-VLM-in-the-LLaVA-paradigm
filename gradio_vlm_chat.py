import argparse
import os
from typing import List, Tuple, Optional

import gradio as gr
import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer

from pretrain import VLM, VLMConfig

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
IMAGE_PAD_NUM = 49
IMAGE_SPECIAL_TOKEN = "<|image_pad|>" * IMAGE_PAD_NUM
SYSTEM_PROMPT = "You are a helpful assistant."


def build_base_vlm(llm_path: str, vision_encoder_path: str, tokenizer):
    llm_model = AutoModelForCausalLM.from_pretrained(llm_path)
    vision_encoder = AutoModel.from_pretrained(vision_encoder_path, local_files_only=True)

    for p in vision_encoder.parameters():
        p.requires_grad = False
    vision_encoder.eval()

    for p in llm_model.parameters():
        p.requires_grad = False
    llm_model.eval()

    model = VLM(VLMConfig(), llm_model, vision_encoder, tokenizer)
    return model


def load_pretrain_model(args, tokenizer):
    # 优先加载完整保存目录；否则回退到 base llm + project_layer
    if args.pretrain_model_path and os.path.isdir(args.pretrain_model_path):
        try:
            model = AutoModelForCausalLM.from_pretrained(args.pretrain_model_path)
            return model.to(DEVICE).eval()
        except Exception:
            pass

    model = build_base_vlm(args.llm_path, args.vision_encoder_path, tokenizer)
    if args.pretrain_project_layer_path and os.path.exists(args.pretrain_project_layer_path):
        state_dict = torch.load(args.pretrain_project_layer_path, map_location="cpu")
        model.project_layer.load_state_dict(state_dict, strict=True)
    return model.to(DEVICE).eval()


def load_sft_model(args, tokenizer):
    base_llm = AutoModelForCausalLM.from_pretrained(args.llm_path)
    if args.sft_lora_path and os.path.isdir(args.sft_lora_path):
        base_llm = PeftModel.from_pretrained(base_llm, args.sft_lora_path)

    vision_encoder = AutoModel.from_pretrained(args.vision_encoder_path, local_files_only=True)
    for p in vision_encoder.parameters():
        p.requires_grad = False
    vision_encoder.eval()

    for p in base_llm.parameters():
        p.requires_grad = False
    base_llm.eval()

    model = VLM(VLMConfig(), base_llm, vision_encoder, tokenizer)
    if args.sft_project_layer_path and os.path.exists(args.sft_project_layer_path):
        state_dict = torch.load(args.sft_project_layer_path, map_location="cpu")
        model.project_layer.load_state_dict(state_dict, strict=True)
    return model.to(DEVICE).eval()


@torch.inference_mode()
def generate_reply(
    model,
    tokenizer,
    processor,
    image: Image.Image,
    message: str,
    history: List[Tuple[str, str]],
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
):
    if image is None:
        return "请先上传图片。"

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_text, assistant_text in history:
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": assistant_text})

    messages.append({"role": "user", "content": f"{message}\n<image>"})
    q_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    ).replace("<image>", IMAGE_SPECIAL_TOKEN)

    input_ids = tokenizer(q_text, return_tensors="pt")["input_ids"].to(DEVICE)
    attention_mask = torch.ones_like(input_ids, device=DEVICE)

    pixel_values = processor(text=None, images=image, return_tensors="pt")["pixel_values"].to(DEVICE)

    prompt_len = input_ids.shape[1]
    eos_id = tokenizer.eos_token_id

    for _ in range(max_new_tokens):
        outputs = model(
            input_ids=input_ids,
            labels=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
        )
        logits = outputs.logits[:, -1, :]

        if temperature == 0.0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat([input_ids, next_token], dim=1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones_like(next_token, device=DEVICE)], dim=1
        )

        if eos_id is not None and next_token.item() == eos_id:
            break

    return tokenizer.decode(input_ids[0, prompt_len:], skip_special_tokens=True).strip()


def build_app(args):
    tokenizer = AutoTokenizer.from_pretrained(args.llm_path)
    processor = AutoProcessor.from_pretrained(args.vision_encoder_path)

    AutoConfig.register("vlm_model", VLMConfig)
    AutoModelForCausalLM.register(VLMConfig, VLM)

    pretrain_model = load_pretrain_model(args, tokenizer)
    sft_model = load_sft_model(args, tokenizer)

    def respond(mode, image, text, history):
        history = history or []
        model = pretrain_model if mode == "pretrain" else sft_model
        reply = generate_reply(
            model=model,
            tokenizer=tokenizer,
            processor=processor,
            image=image,
            message=text,
            history=history,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        history.append((text, reply))
        return history, ""

    with gr.Blocks() as demo:
        gr.Markdown("# VLM 可视化对话")

        chatbot = gr.Chatbot(label="对话")
        state = gr.State([])

        with gr.Row():
            image_input = gr.Image(type="pil", label="图片")
            with gr.Column():
                mode = gr.Radio(["pretrain", "sft"], value="pretrain", label="模型")
                text_input = gr.Textbox(label="输入文本", placeholder="输入你的问题")
                send_btn = gr.Button("发送")
                clear_btn = gr.Button("清空")

        send_btn.click(
            respond,
            inputs=[mode, image_input, text_input, state],
            outputs=[chatbot, text_input],
        ).then(lambda h: h, inputs=chatbot, outputs=state)

        clear_btn.click(lambda: ([], []), outputs=[chatbot, state])

    return demo


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm_path", type=str, default="path/to/Qwen3-0.6B")
    parser.add_argument(
        "--vision_encoder_path",
        type=str,
        default="path/to/siglip2-base-patch16-224",
    )

    parser.add_argument(
        "--pretrain_model_path",
        type=str,
        default="",
        help="预训练完整模型目录；如果为空，则使用 pretrain_project_layer_path + base 模型加载",
    )
    parser.add_argument(
        "--pretrain_project_layer_path",
        type=str,
        default="path/to/save/pretrain/ckpt/project_layer.pt",
    )
    parser.add_argument(
        "--sft_lora_path",
        type=str,
        default="path/to/save/sft/ckpt/llm_lora",
    )
    parser.add_argument(
        "--sft_project_layer_path",
        type=str,
        default="path/to/save/sft/ckpt/project_layer.pt",
    )

    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--server_name", type=str, default="0.0.0.0")
    parser.add_argument("--server_port", type=int, default=7891)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    demo = build_app(args)
    demo.launch(share=False, server_name=args.server_name, server_port=args.server_port)