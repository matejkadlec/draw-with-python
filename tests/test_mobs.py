import json

import numpy as np
import pytest

import dwp
from dwp.__main__ import main
from dwp.minecraft import mobs

COLORS = {
    "front": "#ff0000",
    "back": "#00ff00",
    "right": "#0000ff",
    "left": "#ffff00",
    "top": "#ffffff",
    "bottom": "#ff00ff",
}


def dice(**options):
    """A box of 4 x 6 x 2 on the ground, and a texture with one colour for each of its faces."""
    model = mobs.Model((32, 32), "geometry.dice")
    box = model.bone("body").box((-2, 0, -1), (4, 6, 2), uv=(3, 5), **options)
    texture = dwp.blank(32, 32)
    wide, tall, deep = 4, 6, 2
    places = {
        "right": (0, deep, deep, tall),
        "front": (deep, deep, wide, tall),
        "left": (deep + wide, deep, deep, tall),
        "back": (2 * deep + wide, deep, wide, tall),
        "top": (deep, 0, wide, deep),
        "bottom": (deep + wide, 0, wide, deep),
    }
    for name, (x, y, w, h) in places.items():
        texture[5 + y : 5 + y + h, 3 + x : 3 + x + w] = (*dwp.rgb(COLORS[name]), 255)
    return model, texture, box


def seen_from(model, texture, turn, tilt=0, pose=None):
    """The colour in the middle of the view, without its shade."""
    drawn = mobs.view(model, texture, turn=turn, tilt=tilt, pose=pose)
    color = drawn[drawn.shape[0] // 2, drawn.shape[1] // 2, :3]
    return next(
        (name for name, c in COLORS.items() if (color > 0).tolist() == [v > 0 for v in dwp.rgb(c)]), None
    )


def test_every_face_shows_its_part_of_the_texture():
    model, texture, _ = dice()
    assert [seen_from(model, texture, turn) for turn in (0, 90, 180, 270)] == [
        "front",
        "left",
        "back",
        "right",
    ]
    assert seen_from(model, texture, 0, tilt=89) == "top"
    assert seen_from(model, texture, 0, tilt=-89) == "bottom"


def test_mirrored_boxes_swap_their_sides():
    model, texture, _ = dice(mirror=True)
    assert [seen_from(model, texture, turn) for turn in (0, 90, 180, 270)] == [
        "front",
        "right",
        "back",
        "left",
    ]


def marked(**options):
    """The dice with a white pixel in the upper left corner of the front's texture."""
    model, texture, _ = dice(**options)
    texture[7, 5] = 255
    return mobs.view(model, texture, turn=0, tilt=0, scale=8, detail=1)


def white_side(drawn):
    x = np.nonzero((drawn[..., :3] > 90).all(-1))[1]
    return "left" if x.mean() < drawn.shape[1] / 2 else "right"


def test_the_front_is_not_mirrored_unless_asked_for():
    assert white_side(marked()) == "left"
    assert white_side(marked(mirror=True)) == "right"


def test_the_bone_mirrors_boxes_that_do_not_say():
    model, texture, box = dice()
    model.bones["body"].mirror = True
    assert seen_from(model, texture, 90) == "right"
    box.mirror = False
    assert seen_from(model, texture, 90) == "left"


def test_single_faces_have_their_own_places():
    model, texture, box = dice()
    whole = mobs.view(model, texture, turn=40, tilt=20)
    box.uv = {
        "north": {"uv": [5, 7], "uv_size": [4, 6]},
        "south": {"uv": [11, 7], "uv_size": [4, 6]},
        "east": {"uv": [3, 7], "uv_size": [2, 6]},
        "west": {"uv": [9, 7]},
        "up": {"uv": [5, 5], "uv_size": [4, 2]},
    }
    assert np.array_equal(mobs.view(model, texture, turn=40, tilt=20), whole)
    assert [side.name for side in model.sides()] == ["front", "back", "right", "left", "top"]


def test_single_upper_and_lower_faces_lie_as_in_the_game():
    """The upper left of ``up`` lies at the mob's right back, that of ``down`` at its right front."""
    model, _, box = dice()
    box.uv = {name: {"uv": [0, 0], "uv_size": [4, 2]} for name in ("up", "down")}
    for side in model.sides():
        first = side.corners[(side.uv == 0).all(1)][0]
        assert first[[0, 2]].tolist() == [2, 1 if side.name == "top" else -1]


def test_single_faces_can_be_turned():
    model, texture, box = dice()
    texture[7, 5] = 255
    places = {}
    for turned in (0, 90, 180, 270):
        box.uv = {"north": {"uv": [5, 7], "uv_size": [4, 6], "uv_rotation": turned}}
        drawn = mobs.view(model, texture, turn=0, tilt=0, scale=8, detail=1)
        y, x = np.nonzero((drawn[..., :3] > 90).all(-1))
        places[turned] = (x.mean() > drawn.shape[1] / 2, y.mean() > drawn.shape[0] / 2)
    assert places == {0: (False, False), 90: (True, False), 180: (True, True), 270: (False, True)}


def test_normals_look_outward():
    for options in ({}, {"mirror": True}, {"rotation": (30, 50, -20)}, {"inflate": 0.5}):
        model, _, _ = dice(**options)
        quads = model.quads()
        middle = quads.corners.reshape(-1, 3).mean(0)
        assert ((quads.corners.mean(1) - middle) * quads.normals).sum(1).min() > 0.5


@pytest.mark.parametrize(
    ("rotation", "ends"),
    [
        ((-90, 0, 0), (0, 10, -4)),  # a hanging arm is stretched out in front, as a zombie's
        ((0, 0, 90), (4, 10, 0)),  # to the mob's right
        ((0, 90, 0), (0, 6, 0)),
        ((90, 0, 90), (0, 10, 4)),  # x comes before z, which then changes nothing
    ],
)
def test_which_way_rotations_turn(rotation, ends):
    hanging = np.array([[0.0, 6, 0]])
    assert np.allclose(mobs._turn(hanging, rotation, (0, 10, 0)), [ends])


def test_bones_move_with_their_parents():
    model = mobs.Model()
    model.bone("body", (0, 10, 0))
    model.bone("arm", (-5, 10, 0), parent="body").box((-6, 0, -1), (2, 10, 2), uv=(0, 0))
    still = model.quads().corners
    turned = model.quads({"body": (0, 180, 0)}).corners
    assert np.allclose(turned, still * (-1, 1, -1))
    lifted = model.quads({"arm": (-90, 0, 0)}).corners.reshape(-1, 3)
    assert np.allclose(lifted.min(0), (4, 9, -10))  # straight ahead, on the mob's right
    assert np.allclose(lifted.max(0), (6, 11, 0))


def test_inflated_boxes_keep_their_texture():
    model, _, box = dice()
    before = model.quads()
    box.inflate = 0.25
    after = model.quads()
    assert np.array_equal(before.uv, after.uv)
    assert np.isclose(np.ptp(after.corners[..., 1]), np.ptp(before.corners[..., 1]) + 0.5)


def test_pack_finds_places_that_do_not_overlap():
    model = mobs.Model((64, 64))
    bone = model.bone("body")
    bone.box((0, 0, 0), (4, 4, 4), uv=(20, 10))
    for size in ((8, 8, 8), (4, 12, 4), (4, 12, 4), (8, 12, 4), (1, 1, 1), (0, 6, 6), (3, 5, 2)):
        bone.box((0, 0, 0), size)
    model.pack()
    taken = np.zeros((64, 64), int)
    for box in model.boxes:
        (left, top), (wide, tall) = box.uv, box.footprint
        assert left + wide <= 64
        assert top + tall <= 64
        taken[top : top + tall, left : left + wide] += 1
    assert taken.max() == 1
    assert model.boxes[0].uv == (20, 10)


def test_a_full_texture_is_named():
    model = mobs.Model((32, 32))
    body = model.bone("body")
    for _ in range(3):
        body.box((0, 0, 0), (8, 8, 8))
    with pytest.raises(ValueError, match=r"no room for a box of 8 x 8 x 8 on a texture of 32 x 32"):
        model.pack()


FILE = {
    "format_version": "1.16.0",
    "minecraft:geometry": [
        {
            "description": {
                "identifier": "geometry.cart",
                "texture_width": 64,
                "texture_height": 32,
                "visible_bounds_width": 3,
                "visible_bounds_offset": [0, 0.75, 0],
            },
            "bones": [
                {"name": "root", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
                {
                    "name": "bed",
                    "parent": "root",
                    "pivot": [0, 4.5, 0],
                    "rotation": [0, -12.5, 0],
                    "mirror": True,
                    "locators": {"seat": [0, 9, 2]},
                    "cubes": [
                        {"origin": [-6, 4, -8], "size": [12, 6, 16], "uv": [0, 0], "inflate": -0.1},
                        {
                            "origin": [-7, 0.5, -5],
                            "size": [1, 5, 5],
                            "pivot": [0, 3, -2.5],
                            "rotation": [45, 0, 0],
                            "uv": {"north": {"uv": [0, 22], "uv_size": [1, 5], "material_instance": "wood"}},
                            "mirror": False,
                            "note": "kept",
                        },
                    ],
                },
            ],
            "cape": "kept too",
        }
    ],
}


def test_reading_and_writing_keeps_everything(tmp_path):
    path = tmp_path / "cart.geo.json"
    path.write_text(json.dumps(FILE), encoding="utf-8-sig")
    model = mobs.load_model(path)
    assert model.bones["bed"].boxes[1].pivot == (0, 3, -2.5)
    assert model.to_json() == FILE
    written = model.save(tmp_path / "new" / "cart.geo.json")
    text = written.read_bytes().decode("utf-8")
    assert json.loads(text) == FILE
    assert '"pivot": [0, 4.5, 0]' in text
    assert "\r" not in text


def test_other_models_of_a_file_are_kept(tmp_path):
    two = json.loads(json.dumps(FILE)) | {"debug": True}
    two["minecraft:geometry"].insert(0, {"description": {"identifier": "geometry.other"}, "bones": []})
    path = tmp_path / "two.geo.json"
    path.write_text(json.dumps(two), encoding="utf-8")
    model = mobs.load_model(path, identifier="geometry.cart")
    model.bones["bed"].boxes[0].origin = (-6, 5, -8)
    written = json.loads(model.save(path).read_text(encoding="utf-8"))
    two["minecraft:geometry"][1]["bones"][1]["cubes"][0]["origin"] = [-6, 5, -8]
    assert written == two


def test_what_a_file_leaves_out(tmp_path):
    file = {
        "format_version": "1.12.0",
        "minecraft:geometry": [
            {
                "description": {"identifier": "geometry.short"},
                "bones": [
                    {
                        "name": "body",
                        "cubes": [{"origin": [2, 0, 0], "size": [2, 2, 2], "rotation": [0, 0, 90]}],
                    }
                ],
            }
        ],
    }
    path = tmp_path / "short.geo.json"
    path.write_text(json.dumps(file), encoding="utf-8")
    model = mobs.load_model(path)
    assert model.texture == (16, 16)
    model.boxes[0].uv = (0, 0)
    assert np.allclose(model.quads().corners.reshape(-1, 3).min(0), (-2, -4, 0))  # turned round 0, 0, 0
    del file["minecraft:geometry"][0]["description"]["identifier"]
    path.write_text(json.dumps(file), encoding="utf-8")
    with pytest.raises(ValueError, match="without an identifier"):
        mobs.load_model(path)


def test_files_that_cannot_be_read(tmp_path):
    path = tmp_path / "model.geo.json"
    path.write_text('{"geometry.old": {"bones": []}}', encoding="utf-8")
    with pytest.raises(ValueError, match="older formats"):
        mobs.load_model(path)
    two = json.loads(json.dumps(FILE))
    two["minecraft:geometry"].append(json.loads(json.dumps(FILE["minecraft:geometry"][0])))
    two["minecraft:geometry"][1]["description"]["identifier"] = "geometry.other"
    path.write_text(json.dumps(two), encoding="utf-8")
    with pytest.raises(ValueError, match="several models"):
        mobs.load_model(path)
    with pytest.raises(ValueError, match=r"no geometry\.third"):
        mobs.load_model(path, identifier="geometry.third")
    assert mobs.load_model(path, identifier="geometry.other").identifier == "geometry.other"


def test_mistakes_are_named():
    model = mobs.Model()
    model.bone("body", parent="missing").box((0, 0, 0), (2, 2, 2), uv=(0, 0))
    with pytest.raises(ValueError, match="'missing', which is missing"):
        model.quads()
    assert "missing" in mobs.check(model)[0]
    model.bones["body"].parent = "arm"
    model.bone("arm", parent="body")
    with pytest.raises(ValueError, match="each other's parents"):
        model.quads()
    with pytest.raises(ValueError, match="already"):
        model.bone("arm")
    model.bones["body"].parent = None
    with pytest.raises(ValueError, match="no bones named head; there are body, arm"):
        model.quads({"head": (0, 0, 0)})
    with pytest.raises(ValueError, match="the texture is 32 x 32, but the model wants 64 x 64"):
        mobs.view(model, dwp.blank(32, 32))


def test_check_finds_nothing_in_a_good_model():
    model, texture, _ = dice()
    assert mobs.check(model, texture) == []
    model.bones["body"].box((-2, 7, -1), (4, 6, 2), uv=(3, 5))  # shares its place, which is fine
    assert mobs.check(model, texture) == []


def test_check_names_every_problem():
    model, texture, _ = dice()
    bone = model.bones["body"]
    bone.box((-1, -2, -1), (2, 4, 1), uv=(5, 5))
    bone.box((5, 0, 0), (2, 2.5, 2), uv=(28, 20))
    bone.box((9, 0, 0), (2, 2, 2))
    bone.box((12, 0, 0), (1, 1, 1), uv={"north": {"uv": [0, 0]}}, mirror=True)
    texture[16, 8] = (9, 9, 9, 90)
    assert mobs.check(model, texture) == [
        "box 2 of body and box 1 of body overlap on the texture",
        "box 3 of body has the size 2 x 2.5 x 2, but pixels for 2 x 2 x 2: they get stretched",
        "box 3 of body reaches out of the texture: it takes 28, 20 to 36, 24",
        "box 4 of body has no place on the texture yet: call pack()",
        "box 5 of body is mirrored and has a place for each face; programs differ on that",
        "it reaches 2.0 pixels into the ground",
        "the front of box 1 of body lies in one plane with box 2 of body and will flicker",
        "the front, right and top of box 3 of body are empty on the texture",
        "the front of box 5 of body is empty on the texture",
        "some pixels are half see-through; the game shows them solid or not at all",
    ]
    assert mobs.check(model, dwp.blank(16, 16))[-1] == "the texture is 16 x 16, but the model wants 32 x 32"


def test_boxes_may_use_the_empty_corners_of_others():
    """An unfolded box leaves two corners of its rectangle free, and small boxes often lie there."""
    model = mobs.Model((64, 32))
    head = model.bone("head")
    head.box((-4, 0, -4), (8, 10, 8), uv=(0, 0))
    head.box((-1, 3, -6), (2, 4, 2), uv=(24, 0))
    assert mobs.check(model) == []
    flat = mobs.Model((64, 32))
    flat.bone("carpet").box((-8, 0, -8), (16, 0, 16), uv=(-16, 0))  # only its upper and lower face are drawn
    assert mobs.check(flat) == []


def test_boxes_may_share_the_place_of_a_single_face():
    def boxes(*south):
        model = mobs.Model((32, 32))
        for index, place in enumerate(south):
            faces = {"north": {"uv": [0, 0], "uv_size": [4, 4]}, "south": {"uv": place, "uv_size": [4, 4]}}
            model.bone(f"b{index}").box((6 * index, 0, 0), (4, 4, 4), uv=faces)
        return mobs.check(model)

    assert boxes([4, 0], [8, 0]) == []
    assert boxes([4, 0], [6, 0]) == ["box 1 of b1 and box 1 of b0 overlap on the texture"]


def test_check_names_sides_that_have_no_pixels():
    model = mobs.Model((32, 32))
    model.bone("lid").box((0, 0, 0), (3, 0.5, 3), uv=(0, 0))
    assert mobs.check(model) == [
        "box 1 of lid has the size 3 x 0.5 x 3, but pixels for 3 x 0 x 3: they get stretched,"
        " and the sides without pixels are missing in the pictures here"
    ]


@pytest.mark.parametrize("rotation", [(0, 0, 0), (10, 0, 0), (0, 10, 0), (13, -27, 41)])
def test_flicker_is_found_on_turned_bones_too(rotation):
    model = mobs.Model((64, 64))
    head = model.bone("head", (0, 8, 0), rotation=rotation)
    head.box((-4, 8, -4), (8, 8, 8))
    head.box((-2, 9, -4), (4, 3, 8))
    model.pack()
    assert mobs.check(model) == [
        "the front and back of box 1 of head lie in one plane with box 2 of head and will flicker"
    ]


def test_faces_that_only_seem_to_overlap():
    model = mobs.Model((64, 64))
    body = model.bone("body")
    body.box((-4, 6, 0), (8, 8, 2), rotation=(0, 0, 45))
    body.box((4.2, 14.5, 0), (2, 2, 2))  # beside a corner of the turned one, inside its outer rectangle
    model.pack()
    assert mobs.check(model) == []


def test_parts_of_pixels_are_laid_out_as_in_the_game():
    """GeckoLib and Blockbench lay a box 3.5 wide out as if it was 3 wide."""
    model = mobs.Model((32, 32))
    model.bone("body").box((0, 0, 0), (3.5, 4.9, 2.2), uv=(1, 2))
    uv = {side.name: (*side.uv.min(0), *side.uv.max(0)) for side in model.sides()}
    assert uv == {
        "right": (1, 4, 3, 8),
        "front": (3, 4, 6, 8),
        "left": (6, 4, 8, 8),
        "back": (8, 4, 11, 8),
        "top": (3, 2, 6, 4),
        "bottom": (6, 2, 9, 4),
    }
    assert np.ptp(model.quads().corners.reshape(-1, 3), 0).tolist() == pytest.approx([3.5, 4.9, 2.2])


def test_flat_boxes_have_two_faces_at_most():
    for size, names in (((0, 4, 4), {"left", "right"}), ((4, 0, 4), {"top", "bottom"}), ((0, 4, 0), set())):
        model = mobs.Model((32, 32))
        box = model.bone("body").box((0, 0, 0), size)
        model.pack()
        assert {side.name for side in model.sides()} == names
        box.uv = {name: {"uv": [0, 0], "uv_size": [1, 1]} for name in mobs.FACES.values()}
        assert {side.name for side in model.sides()} == names


def test_poses_add_to_the_rotation_of_a_bone():
    model = mobs.Model()
    model.bone("arm", (0, 10, 0), rotation=(-30, 0, 0)).box((-1, 0, -1), (2, 10, 2), uv=(0, 0))
    straight = mobs.Model()
    straight.bone("arm", (0, 10, 0), rotation=(-90, 0, 0)).box((-1, 0, -1), (2, 10, 2), uv=(0, 0))
    assert np.allclose(model.quads({"arm": (-60, 0, 0)}).corners, straight.quads().corners)


def test_a_bone_inflates_boxes_that_do_not_say():
    model, _, box = dice()
    model.bones["body"].inflate = 0.5
    assert np.ptp(model.quads().corners[..., 1]) == 7
    box.inflate = 0
    assert np.ptp(model.quads().corners[..., 1]) == 6


def test_a_box_turned_later_turns_round_its_middle():
    model, _, box = dice()
    middle = model.quads().corners.reshape(-1, 3).mean(0)
    box.rotation = (20, 30, 40)
    assert np.allclose(model.quads().corners.reshape(-1, 3).mean(0), middle)
    assert mobs._box_json(box)["pivot"] == [0, 3, 0]


def test_finer_textures_fit_too():
    model, texture, _ = dice()
    fine = dwp.scale(texture, 2)
    assert np.array_equal(mobs.view(model, fine), mobs.view(model, texture))
    assert mobs.check(model, fine) == []


@pytest.mark.parametrize("size", [(24, 2, 20), (30, 1, 20), (2, 40, 2), (1, 1, 1)])
def test_sheets_of_low_and_tall_mobs_stay_small(size):
    model = mobs.Model((128, 64))
    model.bone("body").box((-size[0] / 2, 0, -size[2] / 2), size)
    model.pack()
    drawn = mobs.sheet(model, dwp.blank(128, 64, "#808080"))
    assert max(drawn.shape) < 2200


def test_views_of_one_model_have_one_size():
    model, texture, _ = dice()
    assert len({mobs.view(model, texture, turn=turn).shape for turn in range(0, 360, 45)}) == 1
    drawn = mobs.view(model, texture, turn=33, tilt=25)
    rows, columns = np.nonzero(drawn[..., 3])
    assert min(rows.min(), columns.min()) >= 1
    assert rows.max() < drawn.shape[0] - 1
    assert columns.max() < drawn.shape[1] - 1


def test_sheet_and_command(tmp_path, capsys):
    model, texture, _ = dice()
    drawn = mobs.sheet(
        model, texture, tmp_path / "sheet.png", poses={"bows": {"body": (30, 0, 0)}}, large=120
    )
    assert np.array_equal(dwp.load(tmp_path / "sheet.png"), drawn)
    files = [str(model.save(tmp_path / "dice.geo.json")), str(dwp.save(texture, tmp_path / "dice.png"))]
    out = tmp_path / "mob.png"
    assert main(["mob", *files, "-o", str(out)]) == 0
    assert out.exists()
    model.bones["body"].box((0, -4, 0), (1, 1, 1), uv=(0, 0))
    model.save(tmp_path / "dice.geo.json")
    assert main(["mob", *files, "-o", str(out)]) == 1
    assert "into the ground" in capsys.readouterr().out
    assert main(["mob", files[1], files[1]]) == 2
