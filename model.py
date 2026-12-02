from transformers import (
    AutoImageProcessor,
    SegformerForSemanticSegmentation,
    Pipeline,
    Trainer,
    TrainingArguments
)
from datasets import load_dataset, Image
# Load training images and their RLEs in batches, then process each batch.

from utils import (
    TiledSegmentationDataset, make_padding_collator,
    score_loss,
)
from functools import partial

import os
import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
# from PIL import Image
# from utils import *
from itertools import islice
# import cv2

import torch
from predict_test_images import predict_test_images
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False

# Processes the images
processor = AutoImageProcessor.from_pretrained("nvidia/segformer-b5-finetuned-ade-640-640")


model = SegformerForSemanticSegmentation.from_pretrained(
    "./public/oandersso2/outputs/checkpoint-1260"
)


#model = SegformerForSemanticSegmentation.from_pretrained(
#    "nvidia/segformer-b5-finetuned-ade-640-640",
#    num_labels=2,
#    id2label={0: "photographic", 1: "AI"},
#    label2id={"photographic": 0, "AI": 1},
#    ignore_mismatched_sizes=True,
#    )

images_dir = Path("/public/oandersso2/student_package_webp/train/images")
_DATASET_PERCENTAGE = 1  # Set to 0.1 to use 10% of the training data.

# def add_mask(row):
#     return {
#         "mask": _rle_to_mask(
#             row["annotation"], int(row["height"]), int(row["width"])
#         )
#     }

if not 0 < _DATASET_PERCENTAGE <= 1:
    raise ValueError("_DATASET_PERCENTAGE must be greater than 0 and at most 1")

def add_image(row):
    image_path = images_dir / f"{str(row['ID']).zfill(6)}.webp"
    if not image_path.is_file():
        raise FileNotFoundError(f"No image for ID {row['ID']}: {image_path}")
    return {"image": str(image_path)}

dataset = load_dataset("csv", data_files="/public/oandersso2/student_package_webp/train.csv", split="train")
dataset = dataset.map(add_image, writer_batch_size=32).cast_column("image", Image())
split = dataset.train_test_split(test_size=0.2, seed=42)

def subset(split):
    if _DATASET_PERCENTAGE == 1:
        return split
    count = int(len(split) * _DATASET_PERCENTAGE)
    if count < 1:
        raise ValueError("_DATASET_PERCENTAGE selects no images from a dataset split")
    return split.shuffle(seed=42).select(range(count))
    #return split.shuffle(seed=42, keep_in_memory=True).select(
    #    range(count), keep_in_memory=True
    #)

train_dataset = TiledSegmentationDataset(
    subset(split["train"]), processor, model.config.semantic_loss_ignore_index
)
validation_dataset = TiledSegmentationDataset(
    subset(split["test"]), processor, model.config.semantic_loss_ignore_index
)


# train_dataset = split["train"]  # 80%
# test_dataset = split["test"]    # 20%


training_args = TrainingArguments(
    output_dir="./public/oandersso2/outputs",
    per_device_train_batch_size=5,
    per_device_eval_batch_size=5,
    gradient_accumulation_steps=8,
    num_train_epochs=3,  # Adjust based on 100% dataset size and step timing
    logging_steps=25,
    fp16=True,
    save_strategy="epoch",  # Or "epoch" if you want checkpoints on a long full-data run
    remove_unused_columns=False,
    dataloader_num_workers=4,
)

#model.gradient_checkpointing_enable()

trainer = Trainer(
    model = model,
    train_dataset = train_dataset,
    eval_dataset = validation_dataset,
    args = training_args,
    data_collator = make_padding_collator(
        processor, ignore_index=model.config.semantic_loss_ignore_index
    ),
    compute_loss_func = partial(
        score_loss, ignore_index=model.config.semantic_loss_ignore_index
    ),
)
trainer.loss_is_scaled_for_ga = False

torch.cuda.empty_cache()
#trainer.train()

print("Training done")
validation_errors = pd.read_csv("validation_errors.csv", dtype={"ID": str})
print(f"Loaded {len(validation_errors)} validation rows from validation_errors.csv")

#from old.predict_test_images import predict_test_images

print("Predicting test images...")
predict_test_images(trainer, processor, dataset_percentage=_DATASET_PERCENTAGE)





# train_x_dataset = load_dataset("/whatever/train/images")
# train_y_dataset = load_dataset("csv", "/whatever/train.csv")

# batches = zip(*load_train(100))

# test_batches = islice(batches, 10)
# train_batches = islice(batches, 10, None)

# processed = processor(batch_x, return_tensors="pt")
# predictions = model(**processed)

# print(predictions.logits.shape)



# print(processed)

# train_Y =
# train_images = list(train_batches)
# print(train_images[0:5])

# processor.




# extractor = SegformerFeatureExtractor.from_pretrained(model_mapper[args.model])
# model = SegformerForSemanticSegmentation.from_pretrained(model_mapper[args.model])
# model.to(args.device).eval()



out_dir = 'outputs'
os.makedirs(out_dir, exist_ok=True)








# import segmentation_models_pytorch as smp

# #model = smp.Unet()
# help(smp.Segformer)
# model = smp.SegFormer(
#     "backbone"
# )
# #model = smp.Segformer()
# # model = smp.Unet('resnet34', encoder_weights='imagenet')

# #feature_extraction =