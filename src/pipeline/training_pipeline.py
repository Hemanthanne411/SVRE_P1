# src/pipeline/training_pipeline.py
import pandas as pd
from src.components.data_preprocessing import TextPreprocessor
from src.constants import DATA_PATH, OUTPUT_PATH
class TrainingPipeline:
    def __init__(self, slang_path: str, emoticon_path: str):
        self.text_preprocessor = TextPreprocessor(
            slang_file_path=slang_path,
            emoticons_json_path=emoticon_path
        )

    def data_preprocessing(self, DATA_PATH: str, OUTPUT_PATH: str = None) -> pd.DataFrame:
        # Step 1: Read raw data
        df = pd.read_csv(DATA_PATH)

        # Step 2: Run preprocessing
        df_processed = self.text_preprocessor.initiate_preprocessing(df, text_column='text')

        # Step 3: Save preprocessed data (optional)
        if OUTPUT_PATH:
            df_processed.to_csv(OUTPUT_PATH, index=False)

        return df_processed

    def run(self):
        """
        Master pipeline runner: in the future, call other steps here.
        For now, just runs preprocessing.
        """
        print("Starting data preprocessing...")
        processed_df = self.data_preprocessing(
            DATA_PATH,
            OUTPUT_PATH
        )
        print("✅ Data preprocessing complete.")