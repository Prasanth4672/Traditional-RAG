from __future__ import annotations

from pathlib import Path
from typing import List

from sentence_transformers import SentenceTransformer
from sentence_transformers.losses import TripletLoss
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments


class DenseRetrieverTrainer:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def train_triplet(
        self,
        train_examples: List,
        output_dir: str | Path,
        num_epochs: int = 1,
        batch_size: int = 32,
        learning_rate: float = 2e-5,
    ) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        args = SentenceTransformerTrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_ratio=0.1,
            save_strategy="epoch",
            logging_steps=100,
            save_total_limit=2,
            fp16=False,
            bf16=False,
            report_to=[],
        )

        loss = TripletLoss(self.model)

        trainer = SentenceTransformerTrainer(
            model=self.model,
            args=args,
            train_dataset=train_examples,
            loss=loss,
        )
        trainer.train()
        self.model.save(str(output_dir / "final"))