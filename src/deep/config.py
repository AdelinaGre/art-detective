from dataclasses import dataclass


@dataclass
class CNNConfig:

    seed: int = 42

    # CNN architecture
    model_name: str = "convnext_tiny"
    weights_name: str = "IMAGENET1K_V1"

    # Model input
    image_size: int = 224
    embedding_dim: int = 768
    min_valid_ratio: float = 0.50

    # ImageNet normalization
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)

    # Inference
    batch_size: int = 64
    use_amp: bool = True

    # Index
    storage_dtype: str = "float16"
    include_full_painting: bool = True
    index_batch_size: int = 8192

    # Retrieval
    tile_top_k: int = 200
    candidate_top_k: int = 20
    top_k: int = 5