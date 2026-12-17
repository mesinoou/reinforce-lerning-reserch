"""Serializable observation schema shared by the experiment plan and workers."""

OBJECT_CHANNELS = ("Player", "Shield", "Bullet", "Satellite", "Alien")
OBJECT_CHANNEL_SCREEN = (160, 210)  # width, height
SPACE_INVADERS = "ALE/SpaceInvaders-v5"
GALAXIAN = "ALE/Galaxian-v5"
GALAXIAN_CHANNELS = {"Player": 0, "PlayerMissile": 2, "EnemyMissile": 2,
                     "EnemyShip": 4, "DivingEnemy": 4}
CHANNEL_INDICES = {
    SPACE_INVADERS: {name.lower(): i for i, name in enumerate(OBJECT_CHANNELS)},
    GALAXIAN: {name.lower(): i for name, i in GALAXIAN_CHANNELS.items()},
}


def target_extraction_spec():
    import hashlib
    from importlib.metadata import version
    from pathlib import Path
    from ocatari.ram import galaxian

    return {"version": 1, "environment": GALAXIAN, "mode": "ram",
            "mapping": dict(GALAXIAN_CHANNELS), "zero_channels": [1, 3],
            "vision_supplement": False, "ocatari": version("ocatari"),
            "ram_sha256": hashlib.sha256(Path(galaxian.__file__).read_bytes()).hexdigest()}


def channel_metadata_for(env_id, pixels):
    metadata = {"object_channel_spec": object_channel_spec(
        pixels.width, pixels.height, pixels.stack_size)}
    if env_id == GALAXIAN:
        metadata["target_extraction_spec"] = target_extraction_spec()
    return metadata


def object_channel_spec(width, height, stack_size):
    return {
        "version": 1,
        "channels": list(OBJECT_CHANNELS),
        "source_size": list(OBJECT_CHANNEL_SCREEN),
        "map_size": [width, height],
        "stack_size": stack_size,
        "stack_order": "oldest_first",
        "rasterization": "binary_union_clip_floor_start_ceil_end",
    }
