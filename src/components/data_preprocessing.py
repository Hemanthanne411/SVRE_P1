import re
import json
import os
import pandas as pd
import contractions
import emoji
import torch
from transformers import MarianMTModel, MarianTokenizer
from typing import Dict, List

class TextPreprocessor:
    """
    Complete text preprocessing pipeline for comments.
    Handles:
    1. Slang & abbreviation expansion
    2. Contraction expansion
    3. Emoji & emoticon expansion
    4. Translation to English
    5. Normalization techniques (HTML, lowercase, punctuation, URLs, mentions, emails,
       whitespace, repeated characters)
    """

    def __init__(self, slang_file_path: str, emoticons_json_path: str):
        # Load slang map
        self.SLANG_MAP = self._load_slang_map(slang_file_path)

        # Load emoticon map
        self.EMOTICON_MAP = self._load_emoticons_map(emoticons_json_path)

        # Translator
        # Device for MarianMT (GPU if available)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # MarianMT model and tokenizer for all→English
        model_name = "Helsinki-NLP/opus-mt-mul-en"
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name).to(self.device)

    # -------------------- SLANG --------------------
    def _load_slang_map(self, file_path: str) -> Dict[str, str]:
        FALLBACK_SLANG_MAP: Dict[str, str] = {
            "brb": "be right back",
            "imo": "in my opinion",
            "imho": "in my humble opinion",
            "ty": "thank you",
            "tldr": "too long didn't read",
            "ikr": "i know, right",
            "fomo": "fear of missing out",
            "smh": "shaking my head",
            "wtf": "what the hell",
            "lmao": "laughing my a** off",
            "np": "no problem",
            "afk": "away from keyboard",
            "gg": "good game",
            "gtg": "got to go",
            "rofl": "rolling on the floor laughing",
        }
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return {k.lower(): v for k, v in data.items()}
        except Exception as e:
            print(f"WARNING: Could not load slang file ({e}). Using fallback map.")
            return FALLBACK_SLANG_MAP

    def expand_slang_and_abbreviations(self, text: str) -> str:
        if not text:
            return text
        words = text.split()
        expanded_words: List[str] = []

        for word in words:
            match = re.match(r"(\w+)(\W*)", word)
            if match:
                core_word, trailing_punc = match.groups()
            else:
                core_word, trailing_punc = word, ''

            expansion = self.SLANG_MAP.get(core_word.lower())
            if expansion:
                expansion_words = expansion.split()
                if trailing_punc:
                    expansion_words[-1] += trailing_punc
                expanded_words.extend(expansion_words)
            else:
                expanded_words.append(word)

        return ' '.join(expanded_words)

    # -------------------- CONTRACTIONS --------------------
    def expand_contractions(self, text: str) -> str:
        if pd.isna(text) or not text:
            return text
        return contractions.fix(text)

    # -------------------- EMOJIS & EMOTICONS --------------------
    def _load_emoticons_map(self, file_path: str) -> Dict[str, str]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                emot_map = json.load(f)
            return emot_map
        except Exception as e:
            print(f"WARNING: Could not load emoticons map ({e}). No expansion will occur.")
            return {}

    def expand_emoticons(self, text: str) -> str:
        if pd.isna(text) or not text:
            return text
        for emoticon in sorted(self.EMOTICON_MAP.keys(), key=len, reverse=True):
            text = re.sub(re.escape(emoticon), self.EMOTICON_MAP[emoticon], text)
        return text

    def expand_emojis(self, text: str) -> str:
        if pd.isna(text) or not text:
            return text
        return emoji.demojize(text, delimiters=(" ", " "))

    def expand_emojis_and_emoticons(self, text: str) -> str:
        text = self.expand_emoticons(text)
        text = self.expand_emojis(text)
        return text

    # -------------------- TRANSLATION --------------------
    def translate_text(self, texts: List[str], batch_size: int = 32) -> List[str]:
        """
        Translate a list of texts to English using offline MarianMT in batches.
        Maintains the same order of texts.

        Args:
            texts (List[str]): List of strings to translate.
            batch_size (int): Number of texts per batch.

        Returns:
            List[str]: Translated texts.
        """
        if not texts:
            return texts

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model.to(device)
        self.model.eval()

        translated_texts = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            try:
                encoded = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(device)
                translated_tokens = self.model.generate(**encoded)
                batch_translated = self.tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)
                translated_texts.extend(batch_translated)
            except Exception as e:
                print(f"WARNING: Translation failed for batch starting at index {i} ({e})")
                # fallback: keep original batch
                translated_texts.extend(batch)

        return translated_texts

    # -------------------- NORMALIZATION TECHNIQUES --------------------
    def normalization_techniques(self, text: str) -> str:
        if pd.isna(text) or not text:
            return text

        # 1. Remove HTML tags
        text = re.sub(r'<.*?>', '', text)

        # 2. Lowercasing
        text = text.lower()

        # 3. Punctuation normalization (reduce repeated punctuation 3+ → 1)
        text = re.sub(r'([!?.]){2,}', r'\1', text)

        # 4. Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)

        # 5. Remove mentions (@username)
        text = re.sub(r'@\w+', '', text)

        # 6. Remove emails
        text = re.sub(r'\S+@\S+', '', text)

        # 7. Whitespace normalization
        text = re.sub(r'\s+', ' ', text).strip()

        # 8. Repeated-character normalization (more than 2 repeats → 2)
        text = re.sub(r'(.)\1{2,}', r'\1\1', text)

        return text

    # -------------------- INITIATE PREPROCESSING --------------------
    def initiate_preprocessing(self, df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
        """
        Applies all preprocessing steps in order on the specified text column.
        Returns a DataFrame with the same columns intact.
        """
        df_copy = df.copy()

        # Step 1: Expand slang, contractions, emojis & emoticons ().apply works row by row)
        df_copy[text_column] = df_copy[text_column].astype(str)\
            .apply(self.expand_slang_and_abbreviations)\
            .apply(self.expand_contractions)\
            .apply(self.expand_emojis_and_emoticons)

        # Step 2: Batch translation (entire list of text)
        df_copy[text_column] = self.translate_text(df_copy[text_column].tolist(), batch_size=32)

        # Step 3: Normalization
        df_copy[text_column] = df_copy[text_column].apply(self.normalization_techniques)

        return df_copy