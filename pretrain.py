from transformers import PreTrainedModel, PretrainedConfig, AutoTokenizer, AutoModelForCausalLM
from PIL import Image
from transformers import AutoProcessor, AutoModel
import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast
from PIL import Image
import io
import os
import json
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments, TrainerCallback
from typing import List, Dict, Any, Optional
import argparse
import pyarrow as pa
import pyarrow.parquet as pq
import math
from transformers import EvalPrediction
from swanlab.integration.transformers import SwanLabCallback
import swanlab

from dataclasses import dataclass, field
from transformers import TrainingArguments

@dataclass
class CustomTrainingArguments(TrainingArguments):
    save_project_layer: bool = field(
        default=True,
        metadata={"help": "Whether to save the projection layer weights"}
    )
    project_layer_save_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to save the projection layer weights"}
    )

class SaveProjectLayerCallback(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        if not getattr(args, "save_project_layer", False):
            return control
        
        if not getattr(state, "is_world_process_zero", True):
            return control

        model = kwargs.get("model", None)
        if model is None:
            return control

        base_model = model
        while hasattr(base_model, "module"):
            base_model = base_model.module

        project_layer = getattr(base_model, "project_layer", None)
        if project_layer is None:
            return control

        save_path = args.project_layer_save_path
        if save_path:
            base_dir, filename = os.path.split(save_path)
            name, ext = os.path.splitext(filename)
            ext = ext or ".pt"
            save_path = os.path.join(base_dir, f"{name}{ext}")
        else:
            save_path = os.path.join(args.output_dir, f"project_layer.pt")

        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        try:
            torch.save(project_layer.state_dict(), save_path)
        except Exception as exc:
            print(f"[SaveProjectLayerCallback] save failed at step {state.global_step}: {exc}")

        return control

class VLMDataset(Dataset):
    def __init__(self, data_path, tokenizer, processor, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.processor = processor
        self.table = pa.Table.from_batches(pq.ParquetFile(data_path).iter_batches())
        self.max_length = max_length
        self.image_special_token = '<|image_pad|>'*49
            
    def __len__(self):
        return len(self.table)
    
    def __getitem__(self, index):
        conversations = json.loads(self.table['conversations'][index].as_py())
        image_bytes = self.table['image_bytes'][index].as_py()[0]
        q_text = self.tokenizer.apply_chat_template([{"role":"system", "content":'You are a helpful assistant.'}, conversations[0]], \
                tokenize=False, \
                add_generation_prompt=True).replace('<image>', self.image_special_token)
        # print('q_text :', q_text)
        a_text = conversations[1]['content'] + self.tokenizer.eos_token
        q_input_ids = self.tokenizer(q_text)['input_ids']
        a_input_ids = self.tokenizer(a_text)['input_ids']
        # print('q_input_ids :', q_input_ids)
        # print('a_input_ids :', a_input_ids)
        input_ids = q_input_ids + a_input_ids
        labels = [self.tokenizer.pad_token_id] * len(q_input_ids) + a_input_ids
        input_ids = input_ids[:-1]
        labels = labels[1:]
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode in ['RGBA', 'LA']: image = image.convert('RGB')
        pixel_values = self.processor(text=None, images=image, return_tensors='pt')['pixel_values']
        return {
            'input_ids': input_ids,
            'labels': labels,
            'pixel_values': pixel_values
        } 
class VLMDataCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(feature['input_ids']) for feature in features)
        input_ids = []
        labels = []
        pixel_values = []
        attention_mask = []
        for feature in features:
            input_ids.append(feature['input_ids'] + [self.pad_token_id] * (max_len - len(feature['input_ids'])))
            labels.append(feature['labels'] + [self.pad_token_id] * (max_len - len(feature['labels'])))
            attention_mask.append([1]*len(feature['input_ids']) + [0]*(max_len-len(feature['input_ids'])))
            pixel_values.append(feature['pixel_values'])
        pixel_values_tensor = torch.cat(pixel_values, dim=0)
            # print('pixel_values_tensor shape :', pixel_values_tensor.shape)
        return {'input_ids': torch.tensor(input_ids, dtype=torch.long),
                'labels': torch.tensor(labels, dtype=torch.long),
                'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
                'pixel_values': pixel_values_tensor}


class VLMConfig(PretrainedConfig):
    model_type = "vlm_model"
    def __init__(self,
                 image_pad_num = 49,
                **kwargs):
        self.image_pad_num = image_pad_num
        super().__init__(**kwargs)
        
        
        
class VLM(PreTrainedModel):
    config_class = VLMConfig
    def __init__(self, config, llm_model, vision_encoder, tokenizer):
        super().__init__(config)
        self.config = config
        self.vision_encoder = vision_encoder
        self.llm_model = llm_model
        self.tokenizer = tokenizer
        self.llm_model.config.use_cache = False
        self.project_layer = nn.Sequential(
            nn.Linear(self.vision_encoder.config.vision_config.hidden_size*4, self.llm_model.config.hidden_size),
            nn.SiLU(),
            nn.Linear(self.llm_model.config.hidden_size, self.llm_model.config.hidden_size)
        )
        
    def forward(self, input_ids, labels, pixel_values, attention_mask=None):
        text_embeds = self.llm_model.get_input_embeddings()(input_ids)
        
        with torch.no_grad():
            image_embeds = self.vision_encoder.vision_model(pixel_values).last_hidden_state
        b, s, d = image_embeds.shape
        image_embeds = image_embeds.view(b, -1, d*4)  # (b, 196, d) --> (b, 49, d*4)
        image_features = self.project_layer(image_embeds)   # (b, 49, d*4) --> (b, 49, llm_d)
        
        text_embeds = text_embeds.to(image_features.dtype)
        
        inputs_embeds = self.merge_input_ids_with_image_features(image_features, text_embeds, input_ids)
        outputs = self.llm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        logits = outputs[0]
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_token_id)
            loss = loss_fct(
                logits.view(-1, logits.size(-1)), labels.view(-1).to(logits.device)
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)
        
    def merge_input_ids_with_image_features(self, image_features, inputs_embeds, input_ids):
        
        B, L, D = image_features.shape  #  (b, 49, llm_d)
        batch_indices, image_indices = torch.where(input_ids == self.tokenizer('<|image_pad|>')['input_ids'][0])
        # print('batch_indices :', batch_indices, len(batch_indices))
        # print('image_indices :', image_indices, len(image_indices))
        inputs_embeds[batch_indices, image_indices] = image_features.view(-1, D)
        
        return inputs_embeds

    @torch.no_grad()
    def generate(self, input_ids=None, attention_mask=None, pixel_values=None, **generate_kwargs):

        if input_ids is None or pixel_values is None:
            raise ValueError("Both input_ids and pixel_values are required for multimodal generation.")

        text_embeddings = self.llm_model.get_input_embeddings()(input_ids)
        image_embeddings = self.vision_encoder.vision_model(pixel_values).last_hidden_state
        b, s, d = image_embeddings.shape
        image_embeddings = image_embeddings.view(b, -1, d * 4)
        image_features = self.project_layer(image_embeddings)
        text_embeddings = text_embeddings.to(image_features.dtype)
        input_embeddings = self.merge_image_features_to_text_embeddings(input_ids, text_embeddings, image_features)

        if attention_mask is None:
            attention_mask = torch.ones(input_embeddings.shape[:2], dtype=torch.long, device=input_embeddings.device)

        outputs = self.llm_model.generate(
            inputs_embeds=input_embeddings,
            attention_mask=attention_mask,
            **generate_kwargs
        )
        return outputs

     


            
        
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    train_data_path = 'path/to/minimind-v_dataset/pretrain_train_i2t.parquet'
    test_data_path = 'path/to/minimind-v_dataset/pretrain_test_i2t.parquet'
    llm_path = 'path/to/Qwen3-0.6B'
    vision_encoder_path = 'path/to/siglip2-base-patch16-224'
    tokenizer = AutoTokenizer.from_pretrained(llm_path)
    pad_token_id = tokenizer.pad_token_id
    processor = AutoProcessor.from_pretrained(vision_encoder_path)

    train_dataset = VLMDataset(train_data_path, tokenizer, processor)
    test_dataset = VLMDataset(test_data_path, tokenizer, processor)

    llm_model = AutoModelForCausalLM.from_pretrained(llm_path)
    vision_encoder = AutoModel.from_pretrained(vision_encoder_path, local_files_only=True)
    for param in vision_encoder.parameters():
            param.requires_grad = False
    vision_encoder.eval()
    for param in llm_model.parameters():
            param.requires_grad = False
    llm_model.eval()

    vlm_config = VLMConfig()

    model = VLM(vlm_config, llm_model, vision_encoder, tokenizer)
    
    output_dir = 'path/to/save/pretrain'
    os.makedirs(output_dir, exist_ok=True)
    ckpt_dir = f"{output_dir}/ckpt"
    os.makedirs(ckpt_dir, exist_ok=True)

    args = CustomTrainingArguments(
        output_dir=output_dir,
        # do_train=True,
        per_device_train_batch_size=8,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        # warmup_ratio=0.01,
        # warmup_steps=1400,
        num_train_epochs=2,
        save_steps=2000,
        save_strategy="steps",
        save_total_limit=1,
        bf16=True,
        gradient_accumulation_steps=2,
        logging_steps=100,
        report_to="swanlab",
        dataloader_pin_memory=True,
        dataloader_num_workers=8,
        # eval_strategy="steps",
        # eval_steps=30,
        # per_device_eval_batch_size=8,
        # eval_accumulation_steps=10,
        save_project_layer=True,
        project_layer_save_path=f"{output_dir}/ckpt/project_layer.pt"
    )

    def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
        """
        Compute metrics for VLM: Accuracy & Perplexity
        """
        labels = eval_pred.label_ids
        logits = eval_pred.predictions[0] if isinstance(eval_pred.predictions, tuple) else eval_pred.predictions
        # logits shape: (batch_size, seq_len, vocab_size)
        # labels shape: (batch_size, seq_len)

        # mask the pad token
        mask = labels != tokenizer.pad_token_id
        preds = logits.argmax(-1)

        correct = (preds == labels) & mask
        accuracy = correct.sum() / mask.sum()

        # compute cross-entropy loss (for perplexity)
        logits_flat = torch.tensor(logits).view(-1, logits.shape[-1])
        labels_flat = torch.tensor(labels).view(-1)
        loss_fct = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id, reduction='mean')
        loss = loss_fct(logits_flat, labels_flat)
        perplexity = math.exp(loss.item())

        return {
            "accuracy": accuracy.item(),
            "perplexity": perplexity
        }

    swanlab.init(
        project="SmallVLM-pretrain",
        # project="SmallVLM-pretrain",
        experiment_name="siglip2-MLP-Qwen3-0.6B",
        config={
            # "github": "your github repository link",
            "learning_rate": 1e-4,
            "batch_size": 16,
            "num_epochs": 2,
        }
    )

    # create callback instance
    swanlab_callback = SwanLabCallback()


    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=VLMDataCollator(pad_token_id),
        compute_metrics=compute_metrics,
        callbacks=[swanlab_callback, SaveProjectLayerCallback()]
    )
    trainer.train(resume_from_checkpoint=False)
