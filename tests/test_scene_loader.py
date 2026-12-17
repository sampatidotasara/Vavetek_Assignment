from core.scene_loader import load_scene


def test_load_all_scenes():
    for case in ["a", "b", "c"]:
        scene = load_scene(f"datasets/case_{case}.json")
        assert scene["id"].lower() == case
