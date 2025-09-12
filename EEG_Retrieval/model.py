import os
import torch
import torch.nn as nn
import logging
import torch.nn.functional as F
from torch.autograd import Function
from transformers import (
    AutoModelForCausalLM,
    AutoConfig,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.configuration_utils import PretrainedConfig
from config import EEGEncoderConfig, EEGModelForCausalLMConfig
from typing import Optional, Tuple
from peft import LoraConfig, get_peft_model

logger = logging.getLogger(__name__)
IGNORE_INDEX = -100


class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


class EEGModelForCausalLM(PreTrainedModel):
    config_class = EEGModelForCausalLMConfig
    base_model_prefix = "eegllm"
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config: Optional[PretrainedConfig] = None,
        eeg_encoder: Optional[PreTrainedModel] = None,
        llm: Optional[PreTrainedModel] = None,
        use_lora=False,
    ):
        if config is None and (eeg_encoder is None or llm is None):
            raise ValueError(
                "Either a configuration or an eeg_encoder and an LLM model has to be provided."
            )
        if config is None:
            config = EEGModelForCausalLMConfig.from_separate_configs(
                eeg_encoder.config, llm.config
            )

        else:
            if not isinstance(config, self.config_class):
                raise ValueError(
                    f"Config: {config} has to be of type {self.config_class}"
                )
        super().__init__(config)
        
        if eeg_encoder is None:
            # 延迟导入以避免循环依赖
            from channelnet.model import ChannelNetModel
            eeg_encoder = ChannelNetModel(config=config.eeg_encoder)

        if llm is None:
            llm = AutoModelForCausalLM.from_config(
                config.llm,
                attn_implementation=config._attn_implementation,
            )

        self.eeg_encoder = eeg_encoder
        self.llm = llm
        self.padding_token_id = self.llm.config.eos_token_id
        self.bos_token_id = self.llm.config.bos_token_id
        self.use_lora = use_lora

        if self.eeg_encoder.config.to_dict() != self.config.eeg_encoder.to_dict():
            logger.warning(
                f"Config of the encoder: {self.eeg_encoder.__class__} is overwritten by shared encoder config:"
                f" {self.config.eeg_encoder}"
            )
        if self.llm.config.to_dict() != self.config.llm.to_dict():
            logger.warning(
                f"Config of the decoder: {self.llm.__class__} is overwritten by shared decoder config:"
                f" {self.config.llm}"
            )

        self.eeg_encoder.config = self.config.eeg_encoder
        self.llm.config = self.config.llm

        if self.eeg_encoder.config.embedding_size != self.llm.config.hidden_size:
            self.mm_proj = nn.Linear(
                self.eeg_encoder.config.embedding_size,
                self.llm.config.hidden_size,
            )
        else:
            self.mm_proj = nn.Linear(
                self.eeg_encoder.config.embedding_size,
                self.eeg_encoder.config.embedding_size,
            )

        # 添加域分类器
        self.domain_classifier = nn.Sequential(
            nn.Linear(self.llm.config.hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2)  # EEG=0, Image=1
        )
        
        # 冻结的CLIP文本嵌入（用于生成对抗样本）
        from transformers import GPT2LMHeadModel
        gpt2_model = GPT2LMHeadModel.from_pretrained('gpt2')
        self.frozen_text_embedding = nn.Embedding.from_pretrained(
            gpt2_model.transformer.wte.weight, 
            freeze=True
        )

    def get_eeg_encoder(self):
        return self.eeg_encoder

    def get_llm(self):
        return self.llm

    def save_pretrained(self, output_dir, *model_args, **kwargs):
        """修复保存方法以支持自定义EEG编码器"""
        import os
        import torch
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存EEG编码器
        eeg_encoder_dir = os.path.join(output_dir, "eeg_encoder")
        os.makedirs(eeg_encoder_dir, exist_ok=True)
        
        # 检查EEG编码器是否有save_pretrained方法
        if hasattr(self.eeg_encoder, 'save_pretrained'):
            # 如果有，使用Hugging Face标准方法
            self.eeg_encoder.save_pretrained(eeg_encoder_dir, *model_args, **kwargs)
        else:
            # 如果没有，使用torch.save保存状态字典和配置
            torch.save(
                self.eeg_encoder.state_dict(),
                os.path.join(eeg_encoder_dir, "pytorch_model.bin")
            )
            
            # 保存配置文件
            if hasattr(self.eeg_encoder, 'config'):
                if hasattr(self.eeg_encoder.config, 'save_pretrained'):
                    self.eeg_encoder.config.save_pretrained(eeg_encoder_dir)
                else:
                    # 手动保存配置
                    import json
                    config_dict = {
                        "model_type": "eeg_encoder",
                        "num_channels": getattr(self.eeg_encoder, 'num_channels', 63),
                        "sequence_length": getattr(self.eeg_encoder, 'sequence_length', 250),
                        "embedding_size": getattr(self.eeg_encoder.config, 'embedding_size', 512),
                        "num_classes": getattr(self.eeg_encoder, 'num_classes', 200),
                        "d_model": getattr(self.eeg_encoder, 'd_model', 512),
                        "dropout": getattr(self.eeg_encoder, 'dropout', 0.5),
                    }
                    with open(os.path.join(eeg_encoder_dir, "config.json"), "w") as f:
                        json.dump(config_dict, f, indent=2)
        
        # 保存投影层
        torch.save(
            self.mm_proj.state_dict(),
            os.path.join(output_dir, "projector.pth"),
        )
        
        # 保存总体配置
        if hasattr(self, 'config'):
            try:
                self.config.save_pretrained(output_dir)
            except:
                # 如果配置保存失败，创建基本配置
                import json
                config_dict = {
                    "model_type": "eeg_llm",
                    "eeg_encoder": {
                        "embedding_size": self.eeg_encoder.config.embedding_size if hasattr(self.eeg_encoder, 'config') else 512
                    },
                    "llm": {
                        "hidden_size": self.llm.config.hidden_size
                    }
                }
                with open(os.path.join(output_dir, "config.json"), "w") as f:
                    json.dump(config_dict, f, indent=2)
        
        print(f"✅ 模型已保存到: {output_dir}")

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        use_lora=False,
        *model_args,
        **kwargs,
    ):
        # TODO: Implement Download From Hub Functionality
        eeg_encoder_path = os.path.join(pretrained_model_name_or_path, "eeg_encoder")
        projector_path = os.path.join(pretrained_model_name_or_path, "projector.pth")
        llm_path = os.path.join(pretrained_model_name_or_path, "llm")
        if use_lora:
            model = None
        else:
            model = cls.from_separate_pretrained(
                eeg_encoder_path=eeg_encoder_path,
                llm_path=llm_path,
                *model_args,
                **kwargs,
            )

        model.mm_proj.load_state_dict(torch.load(projector_path))
        return model

    @classmethod
    def from_separate_pretrained(
        cls,
        eeg_encoder_path: str = None,
        llm_path: str = None,
        use_lora=False,
        *model_args,
        **kwargs,
    ) -> PreTrainedModel:

        kwargs_eeg_encoder = {
            argument[len("eeg_encoder_") :]: value
            for argument, value in kwargs.items()
            if argument.startswith("eeg_encoder_")
        }

        kwargs_llm = {
            argument[len("llm_") :]: value
            for argument, value in kwargs.items()
            if argument.startswith("llm_")
        }
        for key in kwargs_eeg_encoder.keys():
            del kwargs["eeg_encoder_" + key]
        for key in kwargs_llm.keys():
            del kwargs["llm_" + key]

        eeg_encoder = kwargs_eeg_encoder.pop("model", None)

        if eeg_encoder is None:
            if eeg_encoder_path is None:
                raise ValueError("eeg_encoder_path must be specified")

            if "config" not in kwargs_eeg_encoder:
                from channelnet.config import EEGModelConfig
                kwargs_eeg_encoder["config"] = EEGModelConfig.from_pretrained(eeg_encoder_path)

            from channelnet.model import ChannelNetModel
            eeg_encoder = ChannelNetModel.from_pretrained(
                eeg_encoder_path, *model_args, **kwargs_eeg_encoder
            )
            
        llm = kwargs_llm.pop("model", None)
        if llm is None:
            if llm_path is None:
                raise ValueError("llm_path must be specified")

            if "config" not in kwargs_llm:
                kwargs_llm["config"] = AutoConfig.from_pretrained(llm_path)

            llm = AutoModelForCausalLM.from_pretrained(
                llm_path, device_map="auto", **kwargs_llm
            )

        if use_lora:
            lora_config = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            llm = get_peft_model(llm, lora_config)
            
        config = EEGModelForCausalLMConfig.from_separate_configs(
            eeg_encoder_config=eeg_encoder.config, llm_config=llm.config, **kwargs
        )
        return cls(eeg_encoder=eeg_encoder, llm=llm, config=config, use_lora=use_lora)

    def prepare_inputs(self, input_ids1, input_ids2, mm_emb, type="train"):
        batch_size, max_length = input_ids1.shape
        hidden_dim = mm_emb.shape[-1]
        mm_seq_len = mm_emb.shape[1]

        # Compute token embeddings
        if self.use_lora:
            try:
                input_embeds1 = self.llm.base_model.model.embed_tokens(input_ids1)
                input_embeds2 = self.llm.base_model.model.embed_tokens(input_ids2)
            except:
                input_embeds1 = self.llm.base_model.model.model.embed_tokens(input_ids1)
                input_embeds2 = self.llm.base_model.model.model.embed_tokens(input_ids2)
        else:
            try:
                input_embeds1 = self.llm.model.embed_tokens(input_ids1)
                input_embeds2 = self.llm.model.embed_tokens(input_ids2)
            except:
                input_embeds1 = self.llm.embed_tokens(input_ids1)
                input_embeds2 = self.llm.embed_tokens(input_ids2)

        # Create attention masks (1 for non-padding tokens, 0 for padding tokens)
        attention_masks1 = (input_ids1 != self.padding_token_id).float()
        attention_masks2 = (input_ids2 != self.padding_token_id).float()

        # Compute the effective length for each input
        effective_lengths1 = attention_masks1.sum(dim=1).long()
        effective_lengths2 = attention_masks2.sum(dim=1).long()

        # Calculate the maximum effective lengths for positioning
        max_effective_length1 = max(effective_lengths1).item()
        max_effective_length2 = max(effective_lengths2).item()

        # Initialize final embeddings and labels
        final_max_length = mm_seq_len + max_effective_length1 + max_effective_length2

        final_input_embeds = torch.zeros(
            batch_size, final_max_length, hidden_dim, device=input_embeds1.device
        )
        attention_masks = torch.zeros(
            batch_size, final_max_length, device=input_embeds1.device
        )
        labels = torch.full(
            (batch_size, final_max_length),
            IGNORE_INDEX,
            device=input_ids1.device,
        )

        for i in range(batch_size):
            effective_length1 = effective_lengths1[i].item()
            effective_length2 = effective_lengths2[i].item()

            total_len = mm_seq_len + effective_length1 + effective_length2
            start_idx = final_max_length - total_len
            
            final_input_embeds[
                i,
                start_idx: start_idx + effective_length1,
                :,
            ] = input_embeds1[i, -effective_length1:, :]

            final_input_embeds[i, start_idx+ effective_length1 : start_idx + effective_length1+ mm_seq_len, :] = mm_emb[
                i, :, :
            ]

            final_input_embeds[
                i, start_idx + effective_length1 + mm_seq_len : final_max_length, :
            ] = input_embeds2[i, -effective_length2:, :]

            attention_masks[i, start_idx:] = 1
            labels[
                i, start_idx: start_idx + effective_length1
            ] = input_ids1[i, -effective_length1:]
            
            labels[i, start_idx + effective_length1 + mm_seq_len : final_max_length] = (
                input_ids2[i, -effective_length2:]
            )

        # Create position ids
        final_input_embeds = final_input_embeds.to(input_embeds1.dtype)

        if type != "train":
            attention_masks = None

        return final_input_embeds, attention_masks, labels

    def forward(
        self,
        input_ids1,
        input_ids2,
        mm_embeds=None,
        past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ):
        mm_embeds = self.mm_proj(mm_embeds)

        if len(mm_embeds.shape) == 2:
            mm_embeds = mm_embeds.unsqueeze(1)
            
        final_input_embeds, attention_masks, labels = self.prepare_inputs(
            input_ids1=input_ids1,
            input_ids2=input_ids2,
            mm_emb=mm_embeds,
        )

        try:
            llm_outputs = self.llm(
                input_ids=None,
                attention_mask=attention_masks,
                inputs_embeds=final_input_embeds,
                labels=labels,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                use_cache=use_cache,
                past_key_values=past_key_values,
                return_dict=return_dict,
                **kwargs,
            )
        except:
            # decoder only models like OPT
            llm_outputs = self.llm(
                input_ids=None,
                inputs_embeds=final_input_embeds,
                labels=labels,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                use_cache=use_cache,
                past_key_values=past_key_values,
                return_dict=return_dict,
                **kwargs,
            )

        return llm_outputs, labels

    def forward_with_domain_adversarial(self, input_ids1, input_ids2, mm_embeds=None, 
                                       alpha=0.1, return_domain_loss=False):
        """带域对抗训练的前向传播"""
        
        # 1. 正常的前向传播
        mm_embeds_projected = self.mm_proj(mm_embeds)
        
        if return_domain_loss:
            batch_size = mm_embeds_projected.size(0)
            seq_len = mm_embeds_projected.size(1)
            
            # 2. 应用反向梯度层
            eeg_features_adv = ReverseLayerF.apply(mm_embeds_projected, alpha)
            
            # 3. 生成随机文本特征作为对抗样本
            random_token_ids = torch.randint(0, 50257, (batch_size, seq_len), 
                                           device=mm_embeds_projected.device)
            text_features = self.frozen_text_embedding(random_token_ids)
            
            # 将文本特征投影到LLM空间（假设需要）
            if text_features.size(-1) != mm_embeds_projected.size(-1):
                text_proj = nn.Linear(text_features.size(-1), mm_embeds_projected.size(-1))
                text_proj = text_proj.to(mm_embeds_projected.device)
                text_features = text_proj(text_features)
            
            text_features_adv = ReverseLayerF.apply(text_features, alpha)
            
            # 4. 域分类
            eeg_domain_logits = self.domain_classifier(eeg_features_adv.view(-1, eeg_features_adv.size(-1)))
            text_domain_logits = self.domain_classifier(text_features_adv.view(-1, text_features_adv.size(-1)))
            
            # 5. 域标签
            eeg_labels = torch.zeros(batch_size * seq_len, dtype=torch.long, device=mm_embeds_projected.device)
            text_labels = torch.ones(batch_size * seq_len, dtype=torch.long, device=mm_embeds_projected.device)
            
            # 6. 域损失
            domain_loss = (F.cross_entropy(eeg_domain_logits, eeg_labels) + 
                          F.cross_entropy(text_domain_logits, text_labels)) / 2
            
            # 7. 继续正常的语言模型前向传播
            llm_outputs, labels = super().forward(input_ids1, input_ids2, mm_embeds_projected)
            
            return llm_outputs, labels, domain_loss
        else:
            # 正常推理模式
            return super().forward(input_ids1, input_ids2, mm_embeds_projected)

    def generate(
        self,
        input_ids1,
        input_ids2,
        mm_embeds=None,
        **kwargs,
    ):
        mm_embeds = self.mm_proj(mm_embeds)
        if len(mm_embeds.shape) == 2:
            mm_embeds = mm_embeds.unsqueeze(1)

        final_input_embeds, attention_masks, labels = self.prepare_inputs(
            input_ids1=input_ids1,
            input_ids2=input_ids2,
            mm_emb=mm_embeds,
            type="inference",
        )
        output_ids = self.llm.generate(
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            inputs_embeds=final_input_embeds,
            **kwargs,
        )
        return output_ids, labels
