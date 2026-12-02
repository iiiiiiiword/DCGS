import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DiffusionModel:
    def __init__(
        self,
        pretrained_model_path="pre_models/stable-diffusion-v1-5",
        weight_dtype=torch.float16,
        mixed_precision="fp16",
    ):
        self.device = device
        self.tokenizer = CLIPTokenizer.from_pretrained(pretrained_model_path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(pretrained_model_path, subfolder="text_encoder").requires_grad_(False)
        self.vae = AutoencoderKL.from_pretrained(pretrained_model_path, subfolder="vae").requires_grad_(False)
        self.scheduler = DDIMScheduler.from_pretrained(pretrained_model_path, subfolder="scheduler", device=self.device)
        self.unet = UNet2DConditionModel.from_pretrained(pretrained_model_path, subfolder="unet").requires_grad_(False)

        self.vae = self.vae.to(weight_dtype).to(device)
        self.unet = self.unet.to(weight_dtype).to(device)
        self.text_encoder = self.text_encoder.to(weight_dtype).to(device)

    def release(self):
        self.text_encoder = self.vae = self.unet = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def image2latent(self, image):
        dtype = next(self.vae.parameters()).dtype
        dev = self.device
        image = torch.clamp(image, 0, 1).to(device=dev, dtype=dtype) * 2.0 - 1.0
        dist = self.vae.encode(image)["latent_dist"]
        latent = dist.mean 
        latent = latent * self.vae.config.scaling_factor
        return latent

    def forward_process(self, feature, text_embeds, steps=15, target_size=(512, 512)):
        feature = F.interpolate(feature, size=target_size, mode="area")
        latent = self.image2latent(feature)

        unet_feature = []

        def capture_feature(module, inputs, output):
            feature_map = output[0] if isinstance(output, tuple) else output
            unet_feature.append(feature_map.detach())

        self.scheduler.set_timesteps(steps)
        timesteps = list(reversed(self.scheduler.timesteps))
        cur_latent = latent.clone()
        self.unet.eval()
        with torch.no_grad(), self.unet.up_blocks[2].register_forward_hook(capture_feature):
            for i in range(0, steps):
                t = timesteps[i]
                noise_pred = self.unet(
                    cur_latent,
                    t.to(self.device),
                    text_embeds
                ).sample

                current_t = max(0, t.item() - (1000 // steps))
                next_t = t
                alpha_t = self.scheduler.alphas_cumprod[torch.tensor(current_t, dtype=torch.long)]
                alpha_t_next = self.scheduler.alphas_cumprod[torch.as_tensor(next_t, dtype=torch.long).clone().detach()]
                cur_latent = (cur_latent - (1 - alpha_t).sqrt() * noise_pred) * (alpha_t_next.sqrt() / alpha_t.sqrt()) + (1 - alpha_t_next).sqrt() * noise_pred

        unet_up_block_feature2 = torch.stack(unet_feature).mean(dim=0)
        return unet_up_block_feature2, None, timesteps
    
    def encode_prompt(
        self,
        prompt,                     
        device,
        num_images_per_prompt=1,     
        max_length=77,              
    ):
        if isinstance(prompt, str):
            prompt = [prompt]
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids.to(device)
        attention_mask = text_inputs.attention_mask.to(device) if "attention_mask" in text_inputs else None

        with torch.no_grad():
            text_outputs = self.text_encoder(input_ids=text_input_ids, attention_mask=attention_mask)
            text_embeds = text_outputs[0] 

        if num_images_per_prompt != 1:
            text_embeds = text_embeds.repeat_interleave(num_images_per_prompt, dim=0)

        return (text_embeds, None)
    
    def get_text_embeds(self, prompt):
        null_embeds = self.encode_prompt(prompt, self.device, 1, 77)[0]
        return null_embeds
    
