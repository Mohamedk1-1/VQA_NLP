import csv
import io
import zipfile
from pathlib import Path
 
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from transformers import DistilBertModel, DistilBertTokenizerFast, T5ForConditionalGeneration, T5TokenizerFast


class VQAModelT5(nn.Module):
    def __init__(self, t5_model_name: str):
        super().__init__()
        self.t5 = T5ForConditionalGeneration.from_pretrained(t5_model_name)

        self.img_proj = nn.Sequential(
            nn.Linear(768, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Linear(768, 768),
            nn.LayerNorm(768),
        )
        self.q_proj = nn.Sequential(
            nn.Linear(768, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Linear(768, 768),
            nn.LayerNorm(768),
        )
        self.prefix = nn.Parameter(torch.randn(1, 8, 768) * 0.02)

    def _build_encoder_context(self, input_ids, attn_mask, img_feat, q_emb):
        batch_size = img_feat.size(0)

        enc_out = self.t5.encoder(
            input_ids=input_ids,
            attention_mask=attn_mask,
        ).last_hidden_state

        img_tok = self.img_proj(img_feat).unsqueeze(1)
        q_tok = self.q_proj(q_emb).unsqueeze(1)
        prefix = self.prefix.expand(batch_size, -1, -1)

        combined = torch.cat([enc_out, prefix, img_tok, q_tok], dim=1)
        visual_mask = torch.ones(batch_size, 10, device=attn_mask.device, dtype=attn_mask.dtype)
        comb_mask = torch.cat([attn_mask, visual_mask], dim=1)
        return combined, comb_mask

    @torch.no_grad()
    def generate_answer(self, img_feat, q_emb, input_ids, attn_mask, tokenizer, max_new_tokens=12):
        from transformers.modeling_outputs import BaseModelOutput

        enc_hidden, enc_mask = self._build_encoder_context(input_ids, attn_mask, img_feat, q_emb)
        encoder_outputs = BaseModelOutput(last_hidden_state=enc_hidden)

        out_ids = self.t5.generate(
            encoder_outputs=encoder_outputs,
            attention_mask=enc_mask,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=2,
            length_penalty=0.8,
        )
        return [answer.strip() for answer in tokenizer.batch_decode(out_ids, skip_special_tokens=True)]


class VQABackend:
    def __init__(self, weights_path, device):
        self.device = device
        self.data_dir = Path(__file__).resolve().parent / "data"

        self.precomputed_q_by_pair = {}
        self.precomputed_q_by_question = {}
        self.precomputed_img_by_id = {}

        self.t5_tokenizer = T5TokenizerFast.from_pretrained("google/flan-t5-base")
        self.question_tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
        self.question_encoder = DistilBertModel.from_pretrained("distilbert-base-uncased").to(device).eval()

        for param in self.question_encoder.parameters():
            param.requires_grad = False

        self.image_encoder = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        self.image_encoder.heads = nn.Identity()
        self.image_encoder = self.image_encoder.to(device).eval()

        for param in self.image_encoder.parameters():
            param.requires_grad = False

        self.model = VQAModelT5("google/flan-t5-base")
        state_dict = torch.load(weights_path, map_location="cpu")
        if isinstance(state_dict, dict):
            state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=False)
        self.model.to(device).eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self._load_precomputed_question_embeddings()
        self._load_precomputed_image_features()

    @staticmethod
    def _normalize_question(question_text):
        return str(question_text).strip().lower().rstrip("?")

    @staticmethod
    def _normalize_image_id(image_name):
        if not image_name:
            return None
        return Path(str(image_name)).stem.strip().lower()

    def _load_npz_from_zip(self, zip_path):
        arrays = {}
        with zipfile.ZipFile(zip_path, "r") as archive:
            for name in archive.namelist():
                if not name.endswith(".npy"):
                    continue
                with archive.open(name) as member:
                    arrays[Path(name).stem] = np.load(io.BytesIO(member.read()), allow_pickle=True)
        return arrays

    def _load_precomputed_question_embeddings(self):
        if not self.data_dir.exists():
            return

        files = [
            self.data_dir / "test_question_embeddings_DistilBERT.npz.zip",
            self.data_dir / "train_question_embeddings_DistilBERT.npz.zip",
        ]

        for file_path in files:
            if not file_path.exists():
                continue
            try:
                arrays = self._load_npz_from_zip(file_path)
                image_ids = arrays.get("image_ids")
                questions = arrays.get("questions")
                q_embs = arrays.get("q_embs")

                if image_ids is None or questions is None or q_embs is None:
                    continue

                question_buckets = {}
                for img_id, question, embedding in zip(image_ids, questions, q_embs):
                    norm_img_id = self._normalize_image_id(img_id)
                    norm_question = self._normalize_question(question)

                    self.precomputed_q_by_pair[(norm_img_id, norm_question)] = embedding.astype(np.float32)
                    question_buckets.setdefault(norm_question, []).append(embedding.astype(np.float32))

                for question, vectors in question_buckets.items():
                    if question not in self.precomputed_q_by_question:
                        self.precomputed_q_by_question[question] = np.mean(np.stack(vectors), axis=0).astype(np.float32)
            except Exception:
                continue

    def _load_precomputed_image_features(self):
        expected_dim = int(self.model.img_proj[0].in_features)

        for csv_name in ["test_image_features (1).csv", "image_features (1).csv"]:
            csv_path = self.data_dir / csv_name
            if not csv_path.exists():
                continue
            try:
                with csv_path.open("r", newline="", encoding="utf-8") as file_obj:
                    reader = csv.DictReader(file_obj)
                    feature_cols = [col for col in reader.fieldnames if col != "image_id"] if reader.fieldnames else []
                    if len(feature_cols) != expected_dim:
                        continue

                    for row in reader:
                        raw_id = row.get("image_id")
                        if not raw_id:
                            continue
                        norm_id = self._normalize_image_id(raw_id)
                        vector = np.array([float(row[col]) for col in feature_cols], dtype=np.float32)
                        self.precomputed_img_by_id[norm_id] = vector
            except Exception:
                continue

    def _encode_question(self, question_text, image_name=None):
        prompt = f"Answer the question about the image. Question: {str(question_text)}"
        t5_encoded = self.t5_tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            max_length=32,
            return_tensors="pt",
        ).to(self.device)

        norm_question = self._normalize_question(question_text)
        norm_image_id = self._normalize_image_id(image_name)

        precomputed = None
        if norm_image_id is not None:
            precomputed = self.precomputed_q_by_pair.get((norm_image_id, norm_question))
        if precomputed is None:
            precomputed = self.precomputed_q_by_question.get(norm_question)

        if precomputed is not None:
            q_emb = torch.from_numpy(precomputed).unsqueeze(0).to(self.device)
            return t5_encoded["input_ids"], t5_encoded["attention_mask"], q_emb

        distil_encoded = self.question_tokenizer(
            question_text,
            padding="max_length",
            truncation=True,
            max_length=32,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.question_encoder(**distil_encoded)
            q_emb = outputs.last_hidden_state[:, 0, :]
        return t5_encoded["input_ids"], t5_encoded["attention_mask"], q_emb

    def _encode_image(self, pil_image, image_name=None):
        norm_image_id = self._normalize_image_id(image_name)
        if norm_image_id is not None and norm_image_id in self.precomputed_img_by_id:
            return torch.from_numpy(self.precomputed_img_by_id[norm_image_id]).unsqueeze(0).to(self.device)

        image_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            img_feat = self.image_encoder(image_tensor)
        return img_feat

    def answer_question(self, pil_image, question_text, image_name=None):
        input_ids, attn_mask, q_emb = self._encode_question(question_text, image_name=image_name)
        img_feat = self._encode_image(pil_image, image_name=image_name)

        return self.model.generate_answer(
            img_feat=img_feat,
            q_emb=q_emb,
            input_ids=input_ids,
            attn_mask=attn_mask,
            tokenizer=self.t5_tokenizer,
        )[0]