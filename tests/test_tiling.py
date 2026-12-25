from __future__ import annotations

import pytest

from src.tiling import (
    box_iou,
    clip_box_to_tile,
    clip_boxes_to_tile,
    generate_tiles,
    global_nms,
    restore_box_to_frame,
    xyxy_to_yolo,
    yolo_to_xyxy,
)


def test_tile_generation_4096x1080_20pct_overlap():
    tiles = generate_tiles(4096, 1080, tile_width=1024, tile_height=1080, horizontal_overlap=0.20)
    assert len(tiles) == 5
    assert all(t.row == 0 for t in tiles)
    assert tiles[0].x1 == 0 and tiles[0].x2 == 1024
    assert tiles[1].x1 == 819 and tiles[1].x2 == 1843
    assert tiles[-1].x1 == 3072 and tiles[-1].x2 == 4096  # boundary tile shifted left
    assert all(t.y1 == 0 and t.y2 == 1080 for t in tiles)
    assert all(t.width == 1024 and t.height == 1080 for t in tiles)
    for a, b in zip(tiles, tiles[1:]):
        assert b.x1 < a.x2  # overlapping tiles


def test_tile_generation_vertical_rows_and_validation():
    tiles = generate_tiles(2048, 2160, tile_width=1024, tile_height=1080, horizontal_overlap=0.20)
    assert len(tiles) == 6
    assert {t.row for t in tiles} == {0, 1}
    with pytest.raises(ValueError):
        generate_tiles(0, 100)
    with pytest.raises(ValueError):
        generate_tiles(100, 100, horizontal_overlap=1.0)


def test_bbox_clipping_and_boundary_cases():
    tiles = generate_tiles(4096, 1080, tile_width=1024, tile_height=1080, horizontal_overlap=0.20)
    # box straddling tile0 right edge (1024) and tile1 left edge (819)
    box = (900, 100, 1100, 200)
    assert clip_box_to_tile(box, tiles[0]) == (900.0, 100.0, 1024.0, 200.0)
    assert clip_box_to_tile(box, tiles[1]) == (81.0, 100.0, 281.0, 200.0)
    assert clip_boxes_to_tile([box, (5000, 10, 5100, 20)], tiles[0]) == [(900.0, 100.0, 1024.0, 200.0)]
    assert clip_box_to_tile((5000, 10, 5100, 20), tiles[0]) is None
    assert clip_box_to_tile((1023.0, 10, 1024.5, 20), tiles[0]) is None  # <2px fragment


def test_yolo_normalization_roundtrip():
    tile = generate_tiles(4096, 1080, 1024, 1080, 0.20)[2]
    line = xyxy_to_yolo((100, 200, 180, 380), tile.width, tile.height, class_id=0)
    vals = list(map(float, line.split()))
    assert vals[0] == 0
    assert all(0.0 <= v <= 1.0 for v in vals[1:])
    assert vals[1] == pytest.approx(140 / 1024, abs=1e-5)
    assert vals[2] == pytest.approx(290 / 1080, abs=1e-5)
    assert vals[3] == pytest.approx(80 / 1024, abs=1e-5)
    assert vals[4] == pytest.approx(180 / 1080, abs=1e-5)
    restored = yolo_to_xyxy(line, tile.width, tile.height)
    assert restored == pytest.approx((100, 200, 180, 380), abs=1e-3)
    with pytest.raises(ValueError):
        xyxy_to_yolo((10, 10, 5, 20), tile.width, tile.height)


def test_coordinate_restoration():
    tiles = generate_tiles(4096, 1080, 1024, 1080, 0.20)
    for tile in tiles:
        local = (10.0, 20.0, 110.0, 220.0)
        global_ = restore_box_to_frame(local, tile)
        assert global_ == (tile.x1 + 10, tile.y1 + 20, tile.x1 + 110, tile.y1 + 220)
        assert clip_box_to_tile(global_, tile) == local


def test_duplicate_suppression_global_nms():
    # two overlapping boxes from adjacent tiles + one distinct box
    boxes = [(900, 100, 1000, 200), (905, 102, 1003, 201), (3000, 400, 3100, 500)]
    assert box_iou(boxes[0], boxes[1]) > 0.8
    kept = global_nms(boxes, [0.9, 0.85, 0.7], iou_threshold=0.45)
    assert kept == [0, 2]
