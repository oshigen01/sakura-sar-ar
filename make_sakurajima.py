#!/usr/bin/env python3
"""
Sakura-SAR AR表示：桜島の立体模型に、InSAR解析結果（変動量・干渉縞）を重ねた
AR用3Dモデル（.glb / .usdz）を、解析ごとにまとめて作るスクリプト

  1. 国土地理院の標高タイルから、桜島周辺の地形を作る（初回だけダウンロード）
  2. ダッシュボードの data/analyses.json を読み、解析ごとに
     変動量（disp）と干渉縞（fringe）の画像を地形に重ねる
  3. models/ フォルダに .glb（Android・PC用）と .usdz（iPhone用）を書き出す
  4. models.json（一覧）と、確認用の ar.html を書き出す

使い方:
  python3 -m pip install --user numpy pillow
  python3 make_sakurajima.py

解析結果を入れ替えたとき:
  ダッシュボード側の analyses.json と画像を更新してから、もう一度実行する。

出典: 国土地理院 標高タイル（https://maps.gsi.go.jp/development/ichiran.html）
"""
import io
import json
import math
import struct
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

# ===== 設定 =====
WEST, EAST = 130.57, 130.73     # 経度の範囲（ダッシュボードの imageBounds と同じ）
SOUTH, NORTH = 31.52, 31.65     # 緯度の範囲
ZOOM = 14                       # 標高タイルのズームレベル（14 = 約10mメッシュ）
MESH_COLS = 180                 # 地形の横方向の頂点数
MODEL_WIDTH_M = 0.5             # ARで置いたときの横幅（メートル）
EXAGGERATION = 1.0             # 高さの倍率（1.0 = 横と同じ縮尺。強調するなら1.5などに）
BASE_M = 0.01                   # 土台の厚さ（メートル）
TEXTURE_SIZE = 1536             # 重ねる画像の大きさ（ピクセル）
OVERLAY_OPACITY = 0.9           # 解析画像の濃さ（0〜1）

# ダッシュボードのデータの場所
#   同じフォルダに Sakura-SAR-dashboard（git clone したもの）があればそれを使い、
#   なければGitHubから直接ダウンロードする
DASHBOARD_DIR = "Sakura-SAR-dashboard"
DASHBOARD_RAW = "https://raw.githubusercontent.com/akio1214/Sakura-SAR-dashboard/main/"

# 地図上のラベル（名前, 経度, 緯度）
LABELS = [
    ("昭和火口", 130.665, 31.578),
    ("桜島港", 130.5628, 31.5965),
    ("黒神埋没鳥居", 130.7063, 31.5846),
]

TILE_URL = "https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png"
OUT_DIR = Path(__file__).resolve().parent
MODEL_DIR = OUT_DIR / "models"


# ===== 1. 標高タイルを集める =====
def lonlat_to_pixel(lon, lat, z):
    """経度・緯度を、ズームzの世界全体のピクセル座標に変換する（Webメルカトル）"""
    n = 256 * 2 ** z
    x = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(lat)
    y = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n
    return x, y


def fetch_tile(z, x, y):
    """標高タイル1枚をダウンロードして、標高（メートル）の配列にする。海はNaN。"""
    url = TILE_URL.format(z=z, x=x, y=y)
    req = urllib.request.Request(url, headers={"User-Agent": "sakura-sar-ar"})
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            img = Image.open(io.BytesIO(res.read())).convert("RGB")
    except urllib.error.HTTPError as e:
        if e.code == 404:  # 海だけのタイルは存在しない
            return np.full((256, 256), np.nan, dtype=np.float32)
        raise
    rgb = np.asarray(img).astype(np.int64)
    v = (rgb[..., 0] << 16) + (rgb[..., 1] << 8) + rgb[..., 2]
    h = np.where(v < 2 ** 23, v, v - 2 ** 24).astype(np.float32) * 0.01
    h[v == 2 ** 23] = np.nan  # 2^23 は「データなし」（海など）
    return h


def load_elevation():
    """範囲内のタイルを集めて、範囲ちょうどに切り抜いた標高マップを返す
    一度ダウンロードしたら elevation_cache.npz に保存して、次からはそれを使う"""
    cache = OUT_DIR / "sakurajima_elevation.npz"
    key = np.array([WEST, EAST, SOUTH, NORTH, ZOOM], dtype=np.float64)
    if cache.exists():
        c = np.load(cache)
        if np.array_equal(c["key"], key):
            print("  保存済みの標高データを使います")
            return c["h"], (int(c["origin"][0]), int(c["origin"][1]))
    px0, py0 = lonlat_to_pixel(WEST, NORTH, ZOOM)
    px1, py1 = lonlat_to_pixel(EAST, SOUTH, ZOOM)
    px0, py0, px1, py1 = int(px0), int(py0), int(math.ceil(px1)), int(math.ceil(py1))
    tx0, ty0, tx1, ty1 = px0 // 256, py0 // 256, (px1 - 1) // 256, (py1 - 1) // 256

    total = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
    big = np.full(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256), np.nan, dtype=np.float32)
    count = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            count += 1
            print("  タイル {}/{} を取得中 ({}/{}/{})".format(count, total, ZOOM, tx, ty))
            big[(ty - ty0) * 256:(ty - ty0 + 1) * 256,
                (tx - tx0) * 256:(tx - tx0 + 1) * 256] = fetch_tile(ZOOM, tx, ty)
            time.sleep(0.2)  # サーバーに負担をかけないよう少し待つ

    ox, oy = tx0 * 256, ty0 * 256
    h = big[py0 - oy:py1 - oy, px0 - ox:px1 - ox]
    np.savez_compressed(cache, h=h, origin=np.array([px0, py0]), key=key)
    return h, (px0, py0)


# ===== 2. 色を塗る =====
COLOR_STOPS = [  # 解析画像の色が目立つよう、地形は淡い灰色にする (標高m, (R, G, B))
    (0, (196, 196, 188)),
    (600, (214, 212, 204)),
    (1200, (236, 235, 230)),
]
SEA_COLOR = (150, 180, 205)


def make_texture(h, meters_per_px):
    sea = np.isnan(h) | (h <= 0)
    land = np.where(sea, 0, h)

    # 標高に応じた色（段階の間はなめらかにつなぐ）
    elev = [s[0] for s in COLOR_STOPS]
    color = np.zeros(h.shape + (3,), dtype=np.float32)
    for c in range(3):
        color[..., c] = np.interp(land, elev, [s[1][c] for s in COLOR_STOPS])

    # 陰影（北西から光が当たっているように見せる）
    dy, dx = np.gradient(land * EXAGGERATION, meters_per_px)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az, alt = math.radians(315), math.radians(45)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    color *= (0.55 + 0.45 * np.clip(shade, 0, 1))[..., None]

    color[sea] = SEA_COLOR
    img = Image.fromarray(np.clip(color, 0, 255).astype(np.uint8), "RGB")
    return img.resize((TEXTURE_SIZE, TEXTURE_SIZE), Image.LANCZOS)


# ===== 3. 立体を作る =====
def make_terrain(h, scale):
    """地形の上面のメッシュ（頂点・法線・UV・三角形）を作る"""
    H, W = h.shape
    cols = MESH_COLS
    rows = max(2, round(cols * H / W))
    hs = np.asarray(Image.fromarray(np.nan_to_num(h, nan=0.0).astype(np.float32), "F")
                    .resize((cols, rows), Image.BILINEAR))
    hs = np.maximum(hs, 0)

    depth = MODEL_WIDTH_M * H / W
    u = np.linspace(0, 1, cols, dtype=np.float32)
    v = np.linspace(0, 1, rows, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    x = (uu - 0.5) * MODEL_WIDTH_M
    z = (vv - 0.5) * depth              # 北が奥（-Z）、南が手前（+Z）
    y = hs * scale * EXAGGERATION + BASE_M

    pos = np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([uu, vv], -1).reshape(-1, 2).astype(np.float32)

    # 法線（面の向き。光の当たり方の計算に使う）
    gz, gx = np.gradient(y, depth / (rows - 1), MODEL_WIDTH_M / (cols - 1))
    n = np.stack([-gx, np.ones_like(y), -gz], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    nrm = n.reshape(-1, 3).astype(np.float32)

    idx = np.arange(rows * cols).reshape(rows, cols)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tri = np.stack([a, c, b, b, c, d], -1).reshape(-1).astype(np.uint32)
    return pos, nrm, uv, tri, y, (rows, cols)


def make_walls(y, rows, cols, depth):
    """模型の周りの側面を作る"""
    xs = (np.linspace(0, 1, cols) - 0.5) * MODEL_WIDTH_M
    zs = (np.linspace(0, 1, rows) - 0.5) * depth
    sides = [  # (上端の点の列, 外向きの法線)
        ([(xs[i], y[0, i], zs[0]) for i in range(cols)], (0, 0, -1)),             # 北
        ([(xs[-1], y[j, -1], zs[j]) for j in range(rows)], (1, 0, 0)),            # 東
        ([(xs[i], y[-1, i], zs[-1]) for i in range(cols - 1, -1, -1)], (0, 0, 1)),  # 南
        ([(xs[0], y[j, 0], zs[j]) for j in range(rows - 1, -1, -1)], (-1, 0, 0)),   # 西
    ]
    pos, nrm, tri = [], [], []
    for top, normal in sides:
        for k in range(len(top) - 1):
            (x0, y0, z0), (x1, y1, z1) = top[k], top[k + 1]
            base = len(pos)
            pos += [(x0, y0, z0), (x1, y1, z1), (x0, 0, z0), (x1, 0, z1)]
            nrm += [normal] * 4
            tri += [base, base + 1, base + 2, base + 1, base + 3, base + 2]
    return (np.array(pos, np.float32), np.array(nrm, np.float32), np.array(tri, np.uint32))


# ===== 4. .glb に書き出す =====
def write_glb(path, terrain, walls, texture_png, mime="image/png"):
    blob = bytearray()
    views, accessors = [], []

    def add_view(data, target=None):
        while len(blob) % 4:
            blob.append(0)
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        blob.extend(data)
        views.append(view)
        return len(views) - 1

    def add_accessor(arr, kind, comp, target, minmax=False):
        acc = {"bufferView": add_view(arr.tobytes(), target), "componentType": comp,
               "count": int(arr.shape[0]), "type": kind}
        if minmax:
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    FLOAT, UINT = 5126, 5125
    ARRAY, ELEMENT = 34962, 34963
    t_pos, t_nrm, t_uv, t_tri = terrain
    w_pos, w_nrm, w_tri = walls
    prim_terrain = {
        "attributes": {
            "POSITION": add_accessor(t_pos, "VEC3", FLOAT, ARRAY, True),
            "NORMAL": add_accessor(t_nrm, "VEC3", FLOAT, ARRAY),
            "TEXCOORD_0": add_accessor(t_uv, "VEC2", FLOAT, ARRAY),
        },
        "indices": add_accessor(t_tri, "SCALAR", UINT, ELEMENT),
        "material": 0,
    }
    prim_walls = {
        "attributes": {
            "POSITION": add_accessor(w_pos, "VEC3", FLOAT, ARRAY, True),
            "NORMAL": add_accessor(w_nrm, "VEC3", FLOAT, ARRAY),
        },
        "indices": add_accessor(w_tri, "SCALAR", UINT, ELEMENT),
        "material": 1,
    }
    image_view = add_view(texture_png)
    while len(blob) % 4:
        blob.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "Sakura-SAR make_sakurajima.py",
                  "copyright": "地形：国土地理院 標高タイルを加工して作成／解析：Sakura-SAR"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Sakurajima"}],
        "meshes": [{"primitives": [prim_terrain, prim_walls]}],
        "materials": [
            {"name": "terrain", "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 1}},
            {"name": "base", "pbrMetallicRoughness": {
                "baseColorFactor": [0.36, 0.28, 0.22, 1], "metallicFactor": 0, "roughnessFactor": 1}},
        ],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": image_view, "mimeType": mime}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    js = json.dumps(gltf, ensure_ascii=False).encode("utf-8")
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))


# ===== 4b. iPhone用の .usdz に書き出す =====
def _fmt(arr, paren=True):
    if paren:
        return ", ".join("(" + ", ".join("%.5g" % v for v in row) + ")" for row in arr)
    return ", ".join(str(int(v)) for v in arr)


def _mesh_usda(name, pos, nrm, tri, material, uv=None):
    lines = [
        '    def Mesh "{}" (prepend apiSchemas = ["MaterialBindingAPI"])'.format(name),
        "    {",
        "        float3[] extent = [{}]".format(_fmt([pos.min(0), pos.max(0)])),
        "        int[] faceVertexCounts = [{}]".format(", ".join(["3"] * (len(tri) // 3))),
        "        int[] faceVertexIndices = [{}]".format(_fmt(tri, False)),
        "        point3f[] points = [{}]".format(_fmt(pos)),
        "        normal3f[] normals = [{}] (interpolation = \"vertex\")".format(_fmt(nrm)),
    ]
    if uv is not None:
        st = np.stack([uv[:, 0], 1.0 - uv[:, 1]], -1)  # USDは画像の下が0なので上下を反転
        lines.append("        texCoord2f[] primvars:st = [{}] (interpolation = \"vertex\")".format(_fmt(st)))
    lines += [
        '        uniform token subdivisionScheme = "none"',
        "        rel material:binding = </Root/Materials/{}>".format(material),
        "    }",
    ]
    return "\n".join(lines)


def write_usdz(path, terrain, walls, texture_png, tex_name="texture.png"):
    t_pos, t_nrm, t_uv, t_tri = terrain
    w_pos, w_nrm, w_tri = walls
    usda = "\n".join([
        "#usda 1.0",
        "(",
        '    defaultPrim = "Root"',
        "    metersPerUnit = 1",
        '    upAxis = "Y"',
        ")",
        "",
        'def Xform "Root" (kind = "component")',
        "{",
        _mesh_usda("Terrain", t_pos, t_nrm, t_tri, "TerrainMat", t_uv),
        _mesh_usda("Base", w_pos, w_nrm, w_tri, "BaseMat"),
        '    def Scope "Materials"',
        "    {",
        '        def Material "TerrainMat"',
        "        {",
        "            token outputs:surface.connect = </Root/Materials/TerrainMat/Surface.outputs:surface>",
        '            def Shader "Surface"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        "                color3f inputs:diffuseColor.connect = </Root/Materials/TerrainMat/Tex.outputs:rgb>",
        "                float inputs:metallic = 0",
        "                float inputs:roughness = 1",
        "                token outputs:surface",
        "            }",
        '            def Shader "Tex"',
        "            {",
        '                uniform token info:id = "UsdUVTexture"',
        "                asset inputs:file = @" + tex_name + "@",
        "                float2 inputs:st.connect = </Root/Materials/TerrainMat/Reader.outputs:result>",
        '                token inputs:wrapS = "clamp"',
        '                token inputs:wrapT = "clamp"',
        "                float3 outputs:rgb",
        "            }",
        '            def Shader "Reader"',
        "            {",
        '                uniform token info:id = "UsdPrimvarReader_float2"',
        '                string inputs:varname = "st"',
        "                float2 outputs:result",
        "            }",
        "        }",
        '        def Material "BaseMat"',
        "        {",
        "            token outputs:surface.connect = </Root/Materials/BaseMat/Surface.outputs:surface>",
        '            def Shader "Surface"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        "                color3f inputs:diffuseColor = (0.36, 0.28, 0.22)",
        "                float inputs:metallic = 0",
        "                float inputs:roughness = 1",
        "                token outputs:surface",
        "            }",
        "        }",
        "    }",
        "}",
        "",
    ]).encode("utf-8")

    # usdz は「圧縮なしのzip」で、中身の各ファイルが64バイト境界から始まる決まり
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name, data in [("model.usda", usda), (tex_name, texture_png)]:
            offset = zf.fp.tell() + 30 + len(name) + 4
            pad = (64 - offset % 64) % 64
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.extra = struct.pack("<HH", 0x1986, pad) + b"\0" * pad
            zf.writestr(info, data)




# ===== 5. 解析結果を読み込んで重ねる =====
def read_dashboard_file(rel):
    """ダッシュボードのファイルを、手元のフォルダかGitHubから読む"""
    local = OUT_DIR / DASHBOARD_DIR / rel
    if local.exists():
        return local.read_bytes()
    cache = OUT_DIR / "sar_cache" / rel
    # 一覧（analyses.json）は毎回最新を取る。画像は名前が変わらない限り保存分を使う
    if cache.exists() and not rel.endswith(".json"):
        return cache.read_bytes()
    req = urllib.request.Request(DASHBOARD_RAW + rel, headers={"User-Agent": "sakura-sar-ar"})
    with urllib.request.urlopen(req, timeout=60) as res:
        data = res.read()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(data)
    return data


def overlay_image(base, png_bytes, bounds, origin, crop_w, crop_h):
    """解析画像（透明部分あり）を、imageBounds の位置に合わせて地形の画像に重ねる"""
    (s, w), (n, e) = bounds
    x0, y0 = lonlat_to_pixel(w, n, ZOOM)
    x1, y1 = lonlat_to_pixel(e, s, ZOOM)
    sx, sy = base.size[0] / crop_w, base.size[1] / crop_h
    left, top = (x0 - origin[0]) * sx, (y0 - origin[1]) * sy
    width, height = (x1 - x0) * sx, (y1 - y0) * sy
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    img = img.resize((max(1, round(width)), max(1, round(height))), Image.LANCZOS)
    alpha = np.asarray(img)[..., 3].astype(np.float32) * OVERLAY_OPACITY
    img.putalpha(Image.fromarray(alpha.astype(np.uint8), "L"))
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    layer.paste(img, (round(left), round(top)), img)
    return Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")


def label_positions(h, origin, scale):
    H, W = h.shape
    depth = MODEL_WIDTH_M * H / W
    result = []
    for name, lon, lat in LABELS:
        px, py = lonlat_to_pixel(lon, lat, ZOOM)
        fx, fy = (px - origin[0]) / W, (py - origin[1]) / H
        if not (0 <= fx <= 1 and 0 <= fy <= 1):
            continue
        r, c = min(H - 1, int(fy * H)), min(W - 1, int(fx * W))
        win = h[max(0, r - 3):r + 4, max(0, c - 3):c + 4]
        elev = 0.0 if np.all(np.isnan(win)) else float(np.nanmax(win))
        result.append({"name": name,
                       "position": "{:.4f}m {:.4f}m {:.4f}m".format(
                           (fx - 0.5) * MODEL_WIDTH_M,
                           max(elev, 0) * scale * EXAGGERATION + BASE_M + 0.004,
                           (fy - 0.5) * depth)})
    return result


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    print("1/3 地形を作っています")
    h, origin = load_elevation()
    H, W = h.shape
    lat_c = (NORTH + SOUTH) / 2
    meters_per_px = 156543.03392 * math.cos(math.radians(lat_c)) / 2 ** ZOOM
    scale = MODEL_WIDTH_M / (W * meters_per_px)
    base = make_texture(h, meters_per_px)
    pos, nrm, uv, tri, y, (rows, cols) = make_terrain(h, scale)
    walls = make_walls(y, rows, cols, MODEL_WIDTH_M * H / W)
    print("  {} x {} ピクセル、最高 {:.0f} m".format(W, H, np.nanmax(h)))

    print("2/3 解析結果を読み込んでいます")
    analyses = json.loads(read_dashboard_file("data/analyses.json").decode("utf-8"))
    done = [a for a in analyses if a.get("status") == "done" and a.get("imageBounds")]
    print("  解析 {} 件".format(len(done)))

    print("3/3 モデルを書き出しています")
    manifest = []
    for a in done:
        key = "{}_{}".format(a.get("track", "x"), a["date"])
        item = {"key": key, "date": a["date"], "dateTo": a.get("dateTo", ""),
                "pairLabel": a.get("pairLabel", a["date"]), "satellite": a.get("satellite", ""),
                "colorRangeCm": a.get("colorRangeCm", 10), "models": {}}
        for kind, url_key in [("disp", "imageUrl"), ("fringe", "wrappedImageUrl")]:
            rel = a.get(url_key)
            if not rel:
                continue
            tex = overlay_image(base, read_dashboard_file(rel), a["imageBounds"], origin, W, H)
            buf = io.BytesIO()
            tex.save(buf, "JPEG", quality=88)  # JPEGにして軽くする
            name = "{}_{}".format(key, kind)
            write_glb(MODEL_DIR / (name + ".glb"), (pos, nrm, uv, tri), walls, buf.getvalue(), "image/jpeg")
            write_usdz(MODEL_DIR / (name + ".usdz"), (pos, nrm, uv, tri), walls, buf.getvalue(), "texture.jpg")
            item["models"][kind] = {"glb": "models/{}.glb".format(name), "usdz": "models/{}.usdz".format(name)}
            print("  {} を作りました".format(name))
        manifest.append(item)

    info = {"labels": label_positions(h, origin, scale), "exaggeration": EXAGGERATION,
            "fringeCycleCm": 11.9, "analyses": manifest}
    (OUT_DIR / "models.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(f.stat().st_size for f in MODEL_DIR.iterdir()) / 1e6
    print("完了！ models/ に {} 個（合計 {:.0f} MB）、models.json を作りました".format(
        len(list(MODEL_DIR.iterdir())), total))


if __name__ == "__main__":
    main()
