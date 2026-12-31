from pathlib import Path


PROJECT_ROOT = Path("..")

WEIGHTS_DIR = PROJECT_ROOT/"weights"
GOAL_PREDICTOR_CHECKPOINT_DIR = PROJECT_ROOT/"checkpoints/multi"

CITYREFER_DATA_DIR = PROJECT_ROOT/"data/cityrefer"
OBJECTS_PATH = CITYREFER_DATA_DIR/"objects.json"
PROCESSED_DECRIPTIONS_PATH = CITYREFER_DATA_DIR/"processed_descriptions.json"
MTURK_TRAJECTORY_DIR = PROJECT_ROOT/"data/processed_citynav"

ORTHO_IMAGE_DIR = PROJECT_ROOT/"data/rgbd"
SUBBLOCKS_DIR = PROJECT_ROOT/"data/subblocks"

# Local HuggingFace snapshot used by CustomBERTModel / tokenizer.
BERT_DIR = "/home/my123/.cache/huggingface/hub/models--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594"
